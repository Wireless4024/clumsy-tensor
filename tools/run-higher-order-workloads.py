#!/usr/bin/env python3
"""Sequential CPU F64 workload registry with immutable, input-bound receipts.

Execution identity is independent of the semantic reader. --inspect-only never
launches an application. Optional legacy closeouts supply explicitly historical
coverage; they do not acquire a newly asserted environment or resource policy.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import pathlib
import platform
import resource
import select
import signal
import struct
import subprocess
import sys
import time

ROOT=pathlib.Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("checkpoint_checks",ROOT/"tools/verify-application-checkpoints.py")
checks=importlib.util.module_from_spec(spec);spec.loader.exec_module(checks)
sha=checks.sha;digest=checks.digest;write=checks.write;check=checks.check
ENV={"PATH":os.defpath,"LANG":"C","LC_ALL":"C","RAYON_NUM_THREADS":"1",
    "OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
MEMORY_SCOPE="wait4 peak includes launcher lifetime; sampled RSS can miss peaks; application VmHWM is reported separately"

def option(argv,key,default=None):
    check(argv.count(key)<=1,"duplicate option: "+key)
    if key not in argv:return default
    index=argv.index(key);check(index+1<len(argv),"missing option value: "+key)
    return argv[index+1]

def inside(path):
    path=(ROOT/path).resolve()
    check(path.is_relative_to(ROOT),"path outside repository: "+str(path))
    return path

def load_catalog(path):
    value=json.loads(path.read_text())
    check(value["schema"]=="higher-order-workloads-v1","catalog schema")
    rows={};ordered=[]
    for raw in value["cases"]:
        key=raw["id"];check(key not in rows and key,"duplicate/empty case id")
        if "extends" in raw:
            check(raw["extends"] in rows,"scaling parent must precede child")
            parent=rows[raw["extends"]];row={**parent,**raw}
            argv=parent["argv"].copy();vary=raw["vary"];flag=vary["option"]
            check(option(argv,flag)==vary["from"] and vary["from"]!=vary["to"],key+" variation")
            argv[argv.index(flag)+1]=vary["to"];row["argv"]=argv
            check(sum(a!=b for a,b in zip(argv,parent["argv"]))==1,key+" must change one argument")
        else:row=raw.copy()
        row["argv"]=[a.replace("{root}",str(ROOT)) for a in row["argv"]]
        check(row["program"] in value["programs"] and row["family"],key+" program/family")
        check(not any(x in row["argv"] for x in ["--output","--checkpoint"]),key+" owns output flags")
        check(option(row["argv"],"--iterations") is not None,key+" requires explicit iterations")
        dataset=value["datasets"].get(row.get("dataset"))
        check((dataset is not None)==("--data" in row["argv"]),key+" dataset inventory")
        if dataset:check(option(row["argv"],"--data")==str(inside(dataset["root"])),key+" data root")
        check(set(row["profiles"])<=set(value["profiles"]),key+" unknown profile")
        rows[key]=row;ordered.append(row)
    return value,ordered

def context(catalog,case,limits):
    program=catalog["programs"][case["program"]];binary=inside(program["binary"])
    sources={name:sha(checks.source_path(name)) for name in program["sources"]}
    dataset=catalog["datasets"].get(case.get("dataset"));data={}
    if dataset:
        for name,expected in dataset["files"].items():
            actual=sha(inside(name));check(actual==expected,"dataset changed: "+name);data[name]=actual
    argv=case["argv"].copy();resume=option(argv,"--resume");contents=None;inputs={}
    if resume is not None:
        contents=pathlib.Path(resume).read_bytes();inputs["resume"]=hashlib.sha256(contents).hexdigest()
        argv[argv.index("--resume")+1]="<resume-sha256:"+inputs["resume"]+">"
    identity={"schema":"higher-order-execution-inputs-v1","binary":{"path":str(binary),"sha256":sha(binary)},
        "argv":argv,"cwd":str(ROOT),"application_sources":sources,"datasets":data,"inputs":inputs,
        "environment":ENV.copy(),"platform":{"system":platform.system(),"machine":platform.machine(),"kernel":platform.release()},
        "limits":limits.copy()}
    return {"identity":identity,"key":digest(identity),"resume_bytes":contents,"requested_argv":case["argv"]}

def bounded_process(command,log,limits):
    check(platform.system()=="Linux" and hasattr(os,"pidfd_open"),"Linux pidfd and /proc are required")
    def child_limits():
        size=limits["address_space_mib"]*1024*1024
        resource.setrlimit(resource.RLIMIT_AS,(size,size))
        resource.setrlimit(resource.RLIMIT_CORE,(0,0))
        size=limits["file_mib"]*1024*1024
        resource.setrlimit(resource.RLIMIT_FSIZE,(size,size))
    start=time.monotonic();peak=0;reason=None;fd=None;proc=None;usage=None
    try:
        with log.open("xb") as stream:
            proc=subprocess.Popen(command,cwd=ROOT,env=ENV,stdout=stream,stderr=subprocess.STDOUT,
                start_new_session=True,preexec_fn=child_limits)
            fd=os.pidfd_open(proc.pid)
            while True:
                pid,status,usage=os.wait4(proc.pid,os.WNOHANG)
                if pid:break
                try:
                    for line in pathlib.Path("/proc",str(proc.pid),"status").read_text().splitlines():
                        if line.startswith("VmRSS:"):peak=max(peak,int(line.split()[1]))
                except FileNotFoundError:pass
                elapsed=time.monotonic()-start
                if elapsed>=limits["seconds"]:reason="wall_seconds"
                elif peak>limits["rss_mib"]*1024:reason="rss_mib"
                if reason:
                    try:os.killpg(proc.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                    _,status,usage=os.wait4(proc.pid,0);break
                select.select([fd],[],[],min(.02,max(0,limits["seconds"]-elapsed)))
            proc.returncode=os.waitstatus_to_exitcode(status)
    finally:
        if fd is not None:os.close(fd)
        if proc is not None and proc.returncode is None:
            try:os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            try:
                _,status,usage=os.wait4(proc.pid,0);proc.returncode=os.waitstatus_to_exitcode(status)
            except ChildProcessError:pass
    elapsed=time.monotonic()-start
    if elapsed>limits["seconds"]:reason=reason or "wall_seconds"
    if usage.ru_maxrss>limits["rss_mib"]*1024:reason=reason or "rss_mib"
    return {"exit_code":proc.returncode,"seconds":elapsed,"sampled_rss_kib":peak,"wait4_peak_rss_kib":usage.ru_maxrss,
        "budget_exceeded":reason,"memory_scope":MEMORY_SCOPE,"limits":limits}

def artifact(path):
    return {"path":str(path),"sha256":sha(path)} if path.exists() else None

def read_artifacts(record):
    found={};cmd=record["command"];artifacts=record["artifacts"]
    check(set(artifacts)=={"report","checkpoint","log"},"artifact inventory")
    expected={"report":pathlib.Path(option(cmd,"--output")),"checkpoint":pathlib.Path(option(cmd,"--checkpoint"))}
    check(artifacts["log"] is not None,"missing process log")
    expected["log"]=pathlib.Path(artifacts["log"]["path"])
    for kind,item in artifacts.items():
        check(expected[kind].exists()==(item is not None),kind+" artifact presence changed")
        if item is not None:
            path=pathlib.Path(item["path"]);check(path==expected[kind] and sha(path)==item["sha256"],kind+" artifact changed");found[kind]=path
    return found

def checkpoint(path):
    value=json.loads(path.read_text())
    check(value["schema"]=="clumsy-experiment-checkpoint-v1","checkpoint schema")
    check(checks.pretty(value)==path.read_bytes(),"noncanonical checkpoint")
    check(digest(value["payload"])==value["payload_sha256"],"checkpoint payload hash")
    check((value["payload"]["backend"],value["payload"]["dtype"])==("CPU","F64"),"checkpoint CPU F64")
    return value

def bits(value):return struct.unpack("<Q",struct.pack("<d",value))[0]

def validate_settings(report,payload,case):
    argv=case["argv"];maml=case["program"]=="maml";cfg=report if maml else report["configuration"]
    protocol=payload["protocol"]
    tasks={"sinusoid":"Sinusoid","omniglot":"Omniglot","navier-stokes":"NavierStokes","cylinder":"Cylinder",
        "neural-ode":"NeuralOde","neural-dynamics":"NeuralDynamics","inverse-dynamics":"InverseDynamics"}
    check(cfg["task"]==protocol["task"]==tasks[argv[0]],"requested task")
    integers=["seed","iterations","meta_batch","inner_steps","shots","queries","eval_episodes","channels"] if maml else [
        "seed","iterations","width","batch","steps","order","regularization_order","integration_substeps"]
    floats=["inner_lr","outer_lr"] if maml else ["learning_rate","damping_raw","rotation_rate","start_time",
        "step_size","terminal_time","regularization_weight"]
    arrays=[] if maml else ["observation_times","step_sizes","mesh_weights"]
    allowed={"--resume","--evaluate-only","--data"}
    for field in integers+floats+arrays:
        flag="--"+field.replace("_","-");allowed.add(flag);raw=option(argv,flag)
        if raw is None:continue
        expected=int(raw) if field in integers else ([float(x) for x in raw.split(",")] if field in arrays else float(raw))
        actual=cfg[field]
        if field in floats:check(bits(actual)==bits(expected),"requested setting: "+field)
        elif field in arrays:check([bits(x) for x in actual]==[bits(x) for x in expected],"requested setting: "+field)
        else:check(actual==expected,"requested setting: "+field)
        if field in protocol:check(protocol[field]==expected,"protocol setting: "+field)
        if field+"_bits" in protocol:check(protocol[field+"_bits"]==bits(expected),"protocol setting bits: "+field)
        solver=protocol.get("solver",{})
        if field in solver:check(solver[field]==expected,"solver setting: "+field)
        if field+"_bits" in solver:check(solver[field+"_bits"]==bits(expected),"solver setting bits: "+field)
    if maml:
        allowed.add("--first-order");first="--first-order" in argv
        check(protocol["first_order"]==first and report["method"]==("FOMAML" if first else "exact MAML"),"requested MAML method")
    else:
        allowed|={"--coefficient-engine","--learn-initial-state","--quiet-stages"}
        for field in ["learn_initial_state","quiet_stages"]:check(cfg[field]==("--"+field.replace("_","-") in argv),"requested flag: "+field)
        engine=option(argv,"--coefficient-engine")
        if engine:
            expected={"graph-jvp":"GraphJvp","recurrence":"Recurrence"}[engine]
            check(cfg["coefficient_engine"]==expected,"requested coefficient engine")
            if "solver" in protocol:check(protocol["solver"]["coefficient_engine"]==expected,"protocol coefficient engine")
        if argv[0]=="inverse-dynamics":
            substeps=int(option(argv,"--integration-substeps","1"))
            check(cfg.get("integration_substeps",1)==protocol["solver"].get("integration_substeps",1)==substeps,"inverse integration subdivision")
            check(protocol["initial_state"]["learned"]==cfg["learn_initial_state"],"protocol learned state")
            for field,key in [("damping_raw","raw_damping_bits"),("rotation_rate","rotation_rate_bits")]:
                check(protocol["initialization"][key]==bits(cfg[field]),"protocol inverse initialization")
            check(protocol["fixed"]["observation_grids"]["train"]["requested_time_bits"]==
                [bits(x) for x in cfg["observation_times"]],"protocol observation times")
    check({arg for arg in argv if arg.startswith("--")}<=allowed,"unsupported catalog setting")

def validate_report(report,state_path,case,ctx,resume_path=None):
    checks.finite(report);saved=checkpoint(state_path);payload=saved["payload"];segment=report["segment"]
    identity=ctx["identity"];producer=report["producer"];argv=case["argv"]
    check(report["status"]=="completed" and (report["backend"],report["dtype"])==("CPU","F64"),"report completion/backend/dtype")
    check(producer==payload["producer"]==segment["producer"],"report/checkpoint producer")
    check(producer["executable_sha256"]==identity["binary"]["sha256"],"actual executable identity")
    check(producer["application_source_files"]==identity["application_sources"],"compiled application source identity")
    check(digest(producer["application_source_files"])==producer["application_source_sha256"],"source digest")
    start=0;parent=None
    if resume_path:
        parent=checkpoint(resume_path);start=parent["payload"]["completed_updates"]
        check(segment["parent_checkpoint_sha256"]==identity["inputs"]["resume"],"resume input lineage")
        initial=report["initial_parameters"].copy()
        if case["argv"][0]=="navier-stokes":initial.append({"shape":[],"values":[report["viscosity_initial"]]})
        check(checks.gradient_digest(initial)==digest(parent["payload"]["parameters"]),"resume initial parameter bits")
        check(payload["protocol"]==parent["payload"]["protocol"],"resume fixed protocol")
    else:check(segment["parent_checkpoint_sha256"] is None,"unexpected resume parent")
    end=start if "--evaluate-only" in argv else int(option(argv,"--iterations"))
    check(end>=start and (segment["start_updates"],segment["completed_updates"],segment["executed_updates"])==(start,end,end-start),"segment counts")
    check(payload["completed_updates"]==end and len(report["trace"])==end-start,"checkpoint/trace count")
    check([x["iteration"] for x in report["trace"]]==list(range(start+1,end+1)),"absolute trace indices")
    check(segment["saved_checkpoint_sha256"]==sha(state_path) and segment["state_payload_sha256"]==saved["payload_sha256"],"saved lineage")
    check(segment["fixed_experiment"]==payload["protocol"] and segment["protocol_sha256"]==digest(payload["protocol"]),"fixed protocol")
    validate_settings(report,payload,case)
    parameters=report["parameters"].copy()
    if argv[0]=="navier-stokes":
        parameters.append({"shape":[],"values":[report["viscosity_final"]]})
        check(len(report["viscosity_trace"])==end-start,"viscosity update count")
    check(checks.gradient_digest(parameters)==digest(payload["parameters"]),"reported/checkpoint parameter bits")
    witness=report.get("first_update_gradient_sum",report.get("first_update_gradient"))
    if end>start:check(witness is not None and checks.gradient_digest(witness)==report["trace"][0]["gradient_sha256"],"gradient witness bits")
    else:check(witness is None,"zero-update gradient witness")
    if case["program"]=="maml":
        for split in ["validation_final","test_final"]:
            w=report[split]["prediction_witness"];check(w["before"] and w["after"] and w["episode"],"MAML prediction witness")
        check(payload["training_rng"] is not None,"MAML sampler state")
        check(len(report["training_episodes"])==(end-start)*int(option(argv,"--meta-batch")),"MAML episode count")
    elif argv[0]=="inverse-dynamics":
        check(report["predictions"],"inverse prediction witness")
        check(len(parameters)==(3 if "--learn-initial-state" in argv else 2),"inverse parameter blocks")
        if "--learn-initial-state" in argv:check(parameters[2]["shape"]==[2,int(option(argv,"--batch"))],"inverse state shape")
    elif "test_predictions" in report:check(report["test_predictions"],"trajectory prediction witness")
    else:
        for split in ["validation_final","test_final"]:check(report[split]["prediction_witness"],"field prediction witness")
    if case.get("dataset"):
        manifest=next(h for p,h in identity["datasets"].items() if p.endswith("/manifest.json"))
        check(report["dataset_manifest_sha256"]==manifest,"reported dataset manifest")
    return report

def inspect(record,case,ctx):
    check(record["schema"]=="higher-order-execution-receipt-v1","execution receipt schema")
    check(record["identity"]==ctx["identity"] and record["identity_sha256"]==ctx["key"],"execution identity changed")
    check(digest(record["identity"])==record["identity_sha256"],"execution identity digest")
    paths=read_artifacts(record);runtime=record["runtime"];snapshots=record["input_snapshots"]
    command=record["command"];argv=command[1:].copy()
    for flag in ["--output","--checkpoint"]:
        position=argv.index(flag);del argv[position:position+2]
    if "resume" in snapshots:
        check(option(argv,"--resume")==snapshots["resume"]["path"],"consumed input snapshot path")
        argv[argv.index("--resume")+1]="<resume-sha256:"+snapshots["resume"]["sha256"]+">"
    check(command[0]==ctx["identity"]["binary"]["path"] and argv==ctx["identity"]["argv"],"recorded execution command")
    check(runtime["limits"]==ctx["identity"]["limits"],"recorded execution limits")
    check(runtime["budget_exceeded"] is None,"application budget exceeded: "+str(runtime["budget_exceeded"]))
    check(0<=runtime["seconds"]<=runtime["limits"]["seconds"] and
        0<=runtime["wait4_peak_rss_kib"]<=runtime["limits"]["rss_mib"]*1024,"saved runtime exceeds budget")
    for name,item in snapshots.items():
        check(item["sha256"]==ctx["identity"]["inputs"][name] and sha(pathlib.Path(item["path"]))==item["sha256"],"input snapshot changed")
    check(set(snapshots)==set(ctx["identity"]["inputs"]),"input snapshot inventory")
    expected=case.get("expect",{"success":True})
    if "reject" in expected:
        check(runtime["exit_code"]!=0 and "report" not in paths and "checkpoint" not in paths,"expected clean rejection")
        check(expected["reject"] in paths["log"].read_text(),"wrong rejection diagnostic")
        return None
    check(runtime["exit_code"]==0 and "report" in paths and "checkpoint" in paths,"application failed or missing outputs")
    resume=pathlib.Path(snapshots["resume"]["path"]) if "resume" in snapshots else None
    return validate_report(json.loads(paths["report"].read_text()),paths["checkpoint"],case,ctx,resume)

def execute(case,ctx,out,catalog,inspect_only=False):
    directory=out/"objects"/ctx["key"];receipt_path=directory/"receipt.json"
    if receipt_path.exists():
        record=json.loads(receipt_path.read_text());report=inspect(record,case,ctx)
        record["receipt"]=artifact(receipt_path)
        return record,report,"reused"
    check(not inspect_only,"missing execution for "+case["id"])
    directory.mkdir(parents=True,exist_ok=False)
    snapshots={};argv=case["argv"].copy()
    if ctx["resume_bytes"] is not None:
        path=directory/"resume-input.json"
        with path.open("xb") as stream:stream.write(ctx["resume_bytes"])
        snapshots["resume"]=artifact(path);argv[argv.index("--resume")+1]=str(path)
    report_path=directory/"report.json";state_path=directory/"checkpoint.json";log=directory/"process.log"
    cmd=[ctx["identity"]["binary"]["path"],*argv,"--output",str(report_path),"--checkpoint",str(state_path)]
    write(directory/"request.json",{"identity":ctx["identity"],"identity_sha256":ctx["key"],"command":cmd,
        "input_snapshots":snapshots,"executor_sha256":sha(pathlib.Path(__file__))})
    runtime=bounded_process(cmd,log,ctx["identity"]["limits"])
    record={"schema":"higher-order-execution-receipt-v1","identity":ctx["identity"],"identity_sha256":ctx["key"],
        "command":cmd,"input_snapshots":snapshots,"runtime":runtime,"executor_sha256":sha(pathlib.Path(__file__)),
        "artifacts":{"report":artifact(report_path),"checkpoint":artifact(state_path),"log":artifact(log)}}
    write(receipt_path,record)
    check(context(catalog,case,ctx["identity"]["limits"])["identity"]==ctx["identity"],"execution inputs changed while child ran")
    report=inspect(record,case,ctx)
    record["receipt"]=artifact(receipt_path)
    return record,report,"executed"

def legacy_index(path):
    if path is None:return None
    value=json.loads(path.read_text());known={**value["historical_evidence"],**value["artifacts"]}
    receipts=[]
    for name,h in known.items():
        if name.endswith(".receipt.json"):
            item=inside(name);raw=item.read_bytes();receipt=json.loads(raw)
            if receipt.get("exit_code")==0 and "--resume" not in receipt.get("command",[]):
                receipts.append((item,h,receipt))
    return {"path":str(path),"sha256":sha(path),"source":value["source"],"data":value["data"],"known":known,"receipts":receipts}

def legacy_match(index,case,ctx):
    if index is None or ctx["identity"]["inputs"] or "reject" in case.get("expect",{}):return None
    binary=ctx["identity"]["binary"]
    for path,expected,receipt in index["receipts"]:
        cmd=receipt["command"];args=cmd[1:].copy()
        if "--output" not in args or "--checkpoint" not in args:continue
        rp=pathlib.Path(option(args,"--output"));sp=pathlib.Path(option(args,"--checkpoint"))
        for flag in ["--output","--checkpoint"]:
            position=args.index(flag);del args[position:position+2]
        if cmd[0]!=binary["path"] or args!=case["argv"] or receipt["binary_sha256"]!=binary["sha256"]:continue
        check(sha(path)==expected,"historical receipt changed")
        for name,h in ctx["identity"]["application_sources"].items():
            relative=str(checks.source_path(name).relative_to(ROOT))
            check(index["source"].get(relative)==h,"historical source attestation: "+name)
        for name,h in ctx["identity"]["datasets"].items():check(index["data"].get(name)==h,"historical dataset attestation")
        log=path.with_name(path.name.removesuffix(".receipt.json")+".log");artifacts={}
        for kind,p in [("report",rp),("checkpoint",sp),("log",log)]:
            relative=str(p.relative_to(ROOT));actual=sha(p)
            check(receipt[kind+"_sha256"]==actual==index["known"].get(relative),"historical artifact changed: "+kind)
            artifacts[kind]=artifact(p)
        value=validate_report(json.loads(rp.read_text()),sp,case,ctx)
        result={"origin":"historical-closeout","receipt":artifact(path),"command":cmd,"closeout":{"path":index["path"],"sha256":index["sha256"]},
            "artifacts":artifacts,"runtime":{"seconds":receipt["seconds"],"wait4_peak_rss_kib":None,"sampled_rss_kib":None},
            "scope":"Exact command, executable, embedded source, dataset attestation and output hashes; no resume input. Environment and enforced resource limits were not recorded."}
        return result,value
    return None

def report_row(case,ctx,record,report,origin):
    runtime=record["runtime"];memory=report.get("process_memory") if report else None
    return {"id":case["id"],"family":case["family"],"parent":case.get("extends"),"vary":case.get("vary"),
        "contract":case["contract"],"status":"passed","origin":origin,"execution_identity_sha256":None if origin=="historical" else ctx["key"],
        "seconds":runtime["seconds"],"wait4_peak_rss_kib":runtime.get("wait4_peak_rss_kib"),
        "sampled_rss_kib":runtime.get("sampled_rss_kib"),"application_memory":memory,
        "historical_scope":record.get("scope"),"artifacts":record["artifacts"],"receipt":record["receipt"],
        "command":record["command"],"binary_sha256":ctx["identity"]["binary"]["sha256"],
        "checkpoint_input_sha256":ctx["identity"]["inputs"].get("resume"),
        "coefficient_work":report.get("coefficient_work",report.get("training_work")) if report else None,
        "training_parameter_series":report.get("training_parameter_series") if report else None}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog",type=pathlib.Path,default=ROOT/"tools/higher-order-workloads.json")
    parser.add_argument("--profile",choices=["smoke","scaling"],default="smoke")
    parser.add_argument("--output",type=pathlib.Path,required=True)
    parser.add_argument("--legacy-closeout",type=pathlib.Path)
    parser.add_argument("--inspect-only",action="store_true")
    args=parser.parse_args();start=time.monotonic()
    check(not subprocess.check_output(["git","status","--porcelain"],cwd=ROOT,text=True).strip(),"freeze a clean candidate before running")
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    catalog,cases=load_catalog(args.catalog);profile=catalog["profiles"][args.profile]
    limits={**catalog["limits"],"seconds":profile["case_seconds"]}
    check(all(isinstance(v,(int,float)) and math.isfinite(v) and v>0 for v in limits.values()),"positive finite resource limits")
    check(all(isinstance(limits[k],int) for k in ["rss_mib","address_space_mib","file_mib"]),"integer memory/file limits")
    check(limits["address_space_mib"]>=limits["rss_mib"],"address-space limit below RSS limit")
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    index=legacy_index(args.legacy_closeout.resolve() if args.legacy_closeout else None)
    selected=[case for case in cases if args.profile in case["profiles"]];check(selected,"empty profile")
    rows=[];counts={"executed":0,"reused":0,"historical":0};failure=None;fresh_seconds=0.0
    for case in selected:
        ctx=None;cached=False
        try:
            ctx=context(catalog,case,limits)
            cached=(out/"objects"/ctx["key"]/"receipt.json").exists()
            old=None if cached else legacy_match(index,case,ctx)
            if old:
                record,report=old;origin="historical"
            else:
                if not cached:
                    check(fresh_seconds+limits["seconds"]<=profile["fresh_process_seconds"],"remaining profile budget below one full case allowance")
                record,report,origin=execute(case,ctx,out,catalog,args.inspect_only)
            counts[origin]+=1
            if origin=="executed":fresh_seconds+=record["runtime"]["seconds"]
            row=report_row(case,ctx,record,report,origin);rows.append(row)
            print(json.dumps({"case":case["id"],"origin":origin,"seconds":row["seconds"],"status":"passed"}),flush=True)
        except (AssertionError,KeyError,ValueError,OSError) as error:
            failure={"case":case["id"],"error":str(error)}
            if ctx is not None:
                rp=out/"objects"/ctx["key"]/"receipt.json"
                if rp.exists():
                    failure["receipt"]=artifact(rp)
                    try:failure["runtime"]=json.loads(rp.read_text())["runtime"]
                    except (ValueError,KeyError):pass
                    if not cached:
                        counts["executed"]+=1;fresh_seconds+=failure.get("runtime",{}).get("seconds",0)
            rows.append({"id":case["id"],"family":case["family"],"status":"failed","failure":failure});break
    summary={"schema":"higher-order-workload-summary-v1","profile":args.profile,"status":"failed" if failure else "passed",
        "candidate":head,"catalog_sha256":sha(args.catalog),"inspector_sha256":sha(pathlib.Path(__file__)),
        "checker_dependency_sha256":sha(ROOT/"tools/verify-application-checkpoints.py"),
        "inspect_only":args.inspect_only,"counts":counts,"cases":rows,"failure":failure,
        "selected_cases":[case["id"] for case in selected],
        "not_completed":[case["id"] for case in selected if case["id"] not in {row["id"] for row in rows if row["status"]=="passed"}],
        "fresh_process_seconds":fresh_seconds,"inspection_seconds":time.monotonic()-start,"limits":limits,
        "profile_budget_seconds":profile["fresh_process_seconds"],"memory_scope":MEMORY_SCOPE,
        "historical_closeout":None if index is None else {"path":index["path"],"sha256":index["sha256"]},
        "coverage_boundary":catalog["coverage_boundary"],"deferred":catalog["deferred"]}
    path=out/("summary-"+args.profile+"-"+str(time.time_ns())+".json");write(path,summary)
    print(json.dumps({"summary":str(path),"status":summary["status"],"counts":counts,"failure":failure}),flush=True)
    return 1 if failure else 0

if __name__=="__main__":sys.exit(main())
