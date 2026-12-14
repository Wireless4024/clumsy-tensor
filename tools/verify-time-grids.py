#!/usr/bin/env python3
"""Grouped nonuniform-grid compatibility, checkpoint replay and protocol qualification."""
import argparse
import importlib.util
import json
import math
import pathlib
import struct
import subprocess
import time

ROOT=pathlib.Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("checkpoint_checks",ROOT/"tools/verify-application-checkpoints.py")
checks=importlib.util.module_from_spec(spec);spec.loader.exec_module(checks)
sha,write,check=checks.sha,checks.write,checks.check
bits=lambda x:struct.unpack("<Q",struct.pack("<d",x))[0]

def expected_grid(mode):
    start=0. if mode=="uniform" else 0.25
    h=[0.05]*3 if mode=="uniform" else [0.03125,0.0625,0.03125]
    points=[start];elapsed=[]
    if mode=="uniform":
        points=[start+n*0.05 for n in range(4)];elapsed=[n*0.05 for n in range(1,4)]
    else:
        for step in h:points.append(points[-1]+step);elapsed.append((elapsed[-1] if elapsed else 0.)+step)
    terminal=0.375 if mode=="normalized" else None;weights=[1.,2.,1.] if mode=="normalized" else []
    name={"uniform":"uniform-v1","explicit":"explicit-intervals-v1","normalized":"normalized-positive-weights-v1"}[mode]
    identity={"mode":name,"start_time_bits":bits(start),"interval_bits":list(map(bits,h)),"point_bits":list(map(bits,points)),
        "elapsed_bits":list(map(bits,elapsed)),"terminal_time_bits":None if terminal is None else bits(terminal),"mesh_weight_bits":list(map(bits,weights))}
    report={"mode":name,"step_sizes":h,"expansion_times":points[:-1],"observation_elapsed_times":elapsed,"realized_terminal_time":points[-1],
        "requested_terminal_time":terminal,"terminal_residual":None if terminal is None else points[-1]-terminal,"mesh_weights":weights,
        "data_loss_weighting":"equal mean over fixed observation indices"}
    return identity,report

def targets(initial,elapsed):
    result=[]
    for t in elapsed:
        decay=math.exp(-0.1*t);s,c=math.sin(t),math.cos(t);target=[]
        for a,b in zip(initial[::2],initial[1::2]):target.extend([decay*(c*a-s*b),decay*(s*a+c*b)])
        result.append(target)
    return result

def near(a,b,label):
    check(math.isfinite(a) and math.isfinite(b) and abs(a-b)<=1e-13*max(1.,abs(b)),label)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=pathlib.Path,required=True)
    parser.add_argument("--baseline-dir",type=pathlib.Path,required=True)
    parser.add_argument("--baseline-binary",type=pathlib.Path,required=True)
    parser.add_argument("--baseline-manifest",type=pathlib.Path,required=True)
    parser.add_argument("--reuse-artifacts",action="store_true")
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=args.reuse_artifacts)
    binary=ROOT/"target/release/examples/scientific";baseline_binary=args.baseline_binary.resolve();baseline_dir=args.baseline_dir.resolve()
    hashes={"candidate":sha(binary),"baseline":sha(baseline_binary)}
    baseline=json.loads(args.baseline_manifest.read_text())
    check(hashes["baseline"]==baseline["archived_scientific_sha256"],"archived executable identity")
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip();inspection=head+"-"+str(time.time_ns())
    receipts=[];counts={"executed":0,"reused":0};results=[];archived=[]
    def archived_default(label,base):
        stem=label+"-new-default";rp=baseline_dir/(stem+".receipt.json");receipt=json.loads(rp.read_text())
        paths={kind:baseline_dir/(stem+suffix) for kind,suffix in [("report",".json"),("checkpoint",".checkpoint.json"),("log",".log")]}
        check(receipt["exit_code"]==0 and receipt["binary_sha256"]==hashes["baseline"],label+" archived execution identity")
        expected=[str(binary),*base,"--iterations","2","--output",str(paths["report"]),"--checkpoint",str(paths["checkpoint"])]
        check(receipt["command"]==expected,label+" archived command identity")
        for key,path in paths.items():check(receipt[key+"_sha256"]==sha(path),label+" archived "+key+" changed")
        value=json.loads(paths["report"].read_text());producer=value["producer"]
        check(producer["executable_sha256"]==hashes["baseline"],label+" archived producer")
        check(checks.digest(producer["application_source_files"])==producer["application_source_sha256"],label+" archived source digest")
        for p,h in producer["application_source_files"].items():
            check(baseline["source"][str(checks.source_path(p).relative_to(ROOT))]==h,label+" archived source "+p)
        archived.append({"receipt":str(rp),"receipt_sha256":sha(rp),"report_sha256":receipt["report_sha256"]})
        checks.finite(value);return value
    def execute(label,argv,ok=True,error=None):
        report=out/(label+".json");state=out/(label+".checkpoint.json");log=out/(label+".log");rp=out/(label+".receipt.json")
        cmd=[str(binary),*map(str,argv),"--output",str(report),"--checkpoint",str(state)]
        if args.reuse_artifacts and rp.exists():
            receipt=json.loads(rp.read_text())
            check(receipt["command"]==cmd and receipt["binary_sha256"]==hashes["candidate"],label+" execution identity changed")
            check(receipt["log_sha256"]==sha(log),label+" log changed")
            for key,path in [("report",report),("checkpoint",state)]:
                check(receipt.get(key+"_sha256")==(sha(path) if path.exists() else None),label+" artifact changed")
            counts["reused"]+=1
        else:
            check(not report.exists() and not state.exists(),label+" output already exists without receipt")
            start=time.monotonic()
            with log.open("xb") as stream:p=subprocess.run(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=240)
            receipt={"label":label,"command":cmd,"binary_sha256":hashes["candidate"],"candidate":head,"exit_code":p.returncode,
                "seconds":time.monotonic()-start,"log_sha256":sha(log)}
            for key,path in [("report",report),("checkpoint",state)]:
                if path.exists():receipt[key+"_sha256"]=sha(path)
            write(rp,receipt);counts["executed"]+=1
        receipts.append(receipt);check((receipt["exit_code"]==0)==ok,label+" unexpected exit; see "+str(log))
        if not ok:
            check(not report.exists() and not state.exists(),label+" published on rejection")
            check(error in log.read_text(),label+" rejection reason changed");return None
        value=json.loads(report.read_text());checks.finite(value);return value,state
    def verify(report,path,start,end,mode):
        saved=json.loads(path.read_text());payload=saved["payload"];segment=report["segment"];producer=report["producer"]
        check(saved["schema"]=="clumsy-experiment-checkpoint-v1" and checks.digest(payload)==saved["payload_sha256"],"checkpoint integrity")
        check(checks.pretty(saved)==path.read_bytes(),"canonical checkpoint bytes")
        check(producer==payload["producer"]==segment["producer"],"producer binding")
        check(producer["executable_sha256"]==hashes["candidate"],"actual executable binding")
        check(checks.digest(producer["application_source_files"])==producer["application_source_sha256"],"source digest")
        for p,h in producer["application_source_files"].items():check(sha(checks.source_path(p))==h,"source binding: "+p)
        for name in ["time_grid","grid"]:check("examples/scientific/"+name+".rs" in producer["application_source_files"],"missing grid source binding")
        check((segment["start_updates"],segment["completed_updates"],segment["executed_updates"])==(start,end,end-start),"segment counts")
        check(payload["completed_updates"]==end and len(report["trace"])==end-start,"update counts")
        check(segment["saved_checkpoint_sha256"]==sha(path) and segment["state_payload_sha256"]==saved["payload_sha256"],"saved lineage")
        check(segment["protocol_sha256"]==checks.digest(payload["protocol"]),"protocol digest")
        identity,expected=expected_grid(mode);cfg=report["configuration"]
        check(payload["protocol"]["fixed"]["time_grid"]==identity,"exact grid protocol")
        check(report["time_grid"]==expected,"actual grid report")
        check(payload["protocol"]["solver"]["start_time_bits"]==identity["start_time_bits"],"start protocol")
        check(payload["protocol"]["solver"]["step_size_bits"]==bits(0.05),"legacy uniform step protocol")
        check(cfg["start_time"]==(0. if mode=="uniform" else 0.25) and cfg["step_size"]==0.05 and cfg["steps"]==3,"configuration clock")
        check(cfg["step_sizes"]==(expected["step_sizes"] if mode=="explicit" else []) and cfg["mesh_weights"]==expected["mesh_weights"]
            and cfg["terminal_time"]==expected["requested_terminal_time"],"configuration grid inputs")
        if end>start:check(checks.gradient_digest(report["first_update_gradient"])==report["trace"][0]["gradient_sha256"],"gradient witness")
        else:check(report["first_update_gradient"] is None and report["trace"]==[],"zero update replay")
        # Nominal targets are independent of absolute start time and remain equally weighted.
        observed=targets(report["training_samples"],expected["observation_elapsed_times"])
        check(len(report["observations"])==len(observed),"observation count")
        for a,b in zip(report["observations"],observed):
            check(len(a)==len(b),"observation shape")
            for a,b in zip(a,b):near(a,b,"nominal observation values")
        initial=report["test_samples"];predictions=report["test_predictions"];loss=0.
        check(len(predictions)==4 and predictions[0]==initial,"prediction trajectory layout")
        for prediction,target in zip(predictions[1:],targets(initial,expected["observation_elapsed_times"])):
            check(len(prediction)==len(target),"prediction shape");loss+=sum((a-b)**2 for a,b in zip(prediction,target))*0.5/len(target)/3
        actual=report.get("test_final_half_mse",report.get("test_final",{}).get("data_half_mse"))
        near(loss,actual,"prediction/data metric consistency")
        if "test_total_derivatives" in report:
            derivatives=report["test_total_derivatives"];check(len(derivatives)==3,"derivative trajectory layout")
            penalty=sum(h*sum(d*d for d in ds)/cfg["batch"] for h,ds in zip(expected["step_sizes"],derivatives))
            near(penalty,report["test_final"]["trajectory_penalty"],"nonuniform quadrature consistency")
            near(loss+cfg["regularization_weight"]*penalty,report["test_final"]["total"],"objective consistency")
        return saved
    write(out/("protocol-"+inspection+".json"),{"candidate":head,"binaries":hashes,"split":1,"total":3,
        "modes":["explicit","normalized"],"intervals":[0.03125,0.0625,0.03125],"start_time":0.25,"terminal_time":0.375,"weights":[1.,2.,1.],
        "default_parity":"four existing hash-checked reports; archived binary is never executed","accuracy":"deferred",
        "runner_sha256":sha(pathlib.Path(__file__)),"shared_checks_sha256":sha(ROOT/"tools/verify-application-checkpoints.py"),
        "baseline_manifest_sha256":sha(args.baseline_manifest)})
    comparable=["initial_parameters","parameters","first_update_gradient","trace","training_samples","validation_samples","test_samples","observations","test_predictions",
        "test_total_derivatives","validation_initial","validation_final","test_final","validation_initial_half_mse","validation_final_half_mse","test_final_half_mse",
        "training_rhs_evaluations","training_jvp_sweeps","training_parameter_series","coefficient_work"]
    fixtures={}
    for task in ["neural-ode","neural-dynamics"]:
        for engine in ["graph-jvp","recurrence"]:
            label=task+"-"+engine
            base=[task,"--width","2","--batch","3","--steps","3","--seed","73","--order","4" if task=="neural-ode" else "2",
                "--regularization-order","4","--coefficient-engine",engine]
            old=archived_default(label,base)
            default,dp=execute(label+"-default",[*base,"--iterations","2"])
            checks.baseline_subset(old,default);verify(default,dp,0,2,"uniform")
            mode_reports={}
            for mode in ["explicit","normalized"]:
                controlled=[*base,"--start-time","0.25",*(["--step-sizes","0.03125,0.0625,0.03125"] if mode=="explicit"
                    else ["--terminal-time","0.375","--mesh-weights","1,2,1"])]
                name=label+"-"+mode
                full,fp=execute(name+"-full",[*controlled,"--iterations","3"])
                first,sp=execute(name+"-split",[*controlled,"--iterations","1"])
                resumed,rp=execute(name+"-resumed",[*controlled,"--iterations","3","--resume",sp])
                replay,ep=execute(name+"-replay",[*controlled,"--iterations","1","--resume",rp,"--evaluate-only"])
                f=verify(full,fp,0,3,mode);verify(first,sp,0,1,mode);verify(resumed,rp,1,3,mode);verify(replay,ep,3,3,mode)
                check(fp.read_bytes()==rp.read_bytes()==ep.read_bytes(),name+" exact checkpoint replay")
                check(first["trace"]==full["trace"][:1] and resumed["trace"]==full["trace"][1:],name+" trace/gradient continuation")
                check(resumed["initial_parameters"]==first["parameters"] and replay["initial_parameters"]==full["parameters"],name+" restored model state")
                check(resumed["segment"]["parent_checkpoint_sha256"]==sha(sp) and replay["segment"]["parent_checkpoint_sha256"]==sha(rp),"parent lineage")
                for key in comparable:
                    if key in full and key not in ["initial_parameters","first_update_gradient","trace","validation_initial","validation_initial_half_mse",
                            "training_rhs_evaluations","training_jvp_sweeps","training_parameter_series","coefficient_work"]:
                        check(full[key]==resumed[key]==replay[key],name+" "+key)
                for initial,final in [("validation_initial","validation_final"),("validation_initial_half_mse","validation_final_half_mse")]:
                    if initial in full:check(resumed[initial]==first[final] and replay[initial]==full[final],name+" initial evaluation phase")
                check(full["initial_parameters"]==default["initial_parameters"] and full["observations"]!=default["observations"],name+" grid observation witness")
                changed=checks.replace_option(controlled,"--step-sizes","0.0625,0.03125,0.03125") if mode=="explicit" else checks.replace_option(controlled,"--mesh-weights","2,4,2")
                execute(name+"-changed-grid",[*changed,"--iterations","4","--resume",fp],ok=False,error="numerical protocol/data/evaluation mismatch")
                mode_reports[mode]=full;fixtures[name]=(controlled,fp)
                results.append({"case":name,"status":"passed","checkpoint_sha256":sha(fp),"checkpoint_bytes":fp.stat().st_size,"default_parity":"exact archived report"})
            for key in comparable:
                if key in mode_reports["explicit"]:check(mode_reports["explicit"][key]==mode_reports["normalized"][key],label+" equivalent-mode "+key)
            check(mode_reports["explicit"]["segment"]["protocol_sha256"]!=mode_reports["normalized"]["segment"]["protocol_sha256"],"mode identity collapsed")
            print(label+": archived-default parity and both grid modes split/resume/replay passed",flush=True)
    controlled,fp=fixtures["neural-dynamics-recurrence-normalized"]
    execute("changed-terminal",[*checks.replace_option(controlled,"--terminal-time","0.5"),"--iterations","4","--resume",fp],
        ok=False,error="numerical protocol/data/evaluation mismatch")
    explicit,_=fixtures["neural-dynamics-recurrence-explicit"]
    execute("changed-mode-same-grid",[*explicit,"--iterations","4","--resume",fp],ok=False,error="numerical protocol/data/evaluation mismatch")
    negative_base=["neural-ode","--iterations","1","--width","2","--batch","3","--steps","3","--start-time","0.25"]
    bad=[
        ("interval-count",["--step-sizes","0.0625,0.0625"],"step-sizes length must equal steps"),
        ("weight-count",["--terminal-time","0.375","--mesh-weights","1,1"],"mesh-weights length must equal steps"),
        ("missing-terminal",["--mesh-weights","1,2,1"],"--terminal-time"),
        ("missing-weights",["--terminal-time","0.375"],"--mesh-weights"),
        ("mixed-modes",["--step-sizes","0.03125,0.0625,0.03125","--terminal-time","0.375","--mesh-weights","1,2,1"],"cannot be used with"),
        ("legacy-step-conflict",["--step-size","0.05","--step-sizes","0.03125,0.0625,0.03125"],"cannot be used with"),
        ("zero-interval",["--step-sizes","0.03125,0,0.09375"],"time grid intervals must be positive"),
        ("nonfinite-weight",["--terminal-time","0.375","--mesh-weights","1,NaN,1"],"nonfinite scalar"),
        ("nonpositive-horizon",["--terminal-time","0.25","--mesh-weights","1,2,1"],"terminal time must exceed start time"),
    ]
    for label,extra,error in bad:execute("invalid-"+label,[*negative_base,*extra],ok=False,error=error)
    execute("invalid-task",["grid-verify","--step-sizes","0.1,0.1,0.1,0.1"],ok=False,error="time-grid options require a neural rollout workload")
    check(hashes=={"candidate":sha(binary),"baseline":sha(baseline_binary)},"binaries changed during qualification")
    result={"status":"passed","candidate":head,"binary_sha256":hashes,"cases":results,"process_receipts":counts,"archived_baselines_reused":archived,
        "successful_processes":sum(r["exit_code"]==0 for r in receipts),"rejected_processes":sum(r["exit_code"]!=0 for r in receipts),
        "application_seconds":sum(r["seconds"] for r in receipts),"accuracy":"deferred"}
    name="summary-"+inspection+".json";write(out/name,result);print(json.dumps({"summary":str(out/name),**result},indent=2),flush=True)
if __name__=="__main__":main()
