#!/usr/bin/env python3
"""Bounded, sequential CPU F64 checkpoint qualification; no accuracy tuning.

Each application --resume continues SGD. This tool creates a fresh evidence
directory; it does not use the dynamics suite's receipt-reuse --resume option.
"""
import argparse
import copy
import hashlib
import json
import math
import pathlib
import struct
import subprocess
import time

ROOT=pathlib.Path(__file__).resolve().parents[1]
def sha(path):
    with path.open("rb") as stream: return hashlib.file_digest(stream,"sha256").hexdigest()
def compact(value):
    return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()
def pretty(value):
    return json.dumps(value,sort_keys=True,ensure_ascii=False,indent=2).encode()
def digest(value): return hashlib.sha256(compact(value)).hexdigest()
def write(path,value):
    with path.open("xb") as stream: stream.write(pretty(value)+b"\n")
def check(condition,message):
    if not condition: raise AssertionError(message)
def strip_diagnostics(value):
    if isinstance(value,dict):
        return {k:strip_diagnostics(v) for k,v in value.items() if k not in {"schema","producer","segment","process_memory"}
            and not k.endswith("_seconds") and k!="seconds"}
    if isinstance(value,list): return [strip_diagnostics(v) for v in value]
    return value
def baseline_subset(old,new,path="report"):
    if isinstance(old,dict):
        for key,value in old.items():
            if key in {"schema","producer","segment","process_memory"} or key.endswith("_seconds") or key=="seconds": continue
            check(key in new,path+"."+key+" missing")
            baseline_subset(value,new[key],path+"."+key)
    elif isinstance(old,list):
        check(len(old)==len(new),path+" length")
        for i,(a,b) in enumerate(zip(old,new)): baseline_subset(a,b,path+"["+str(i)+"]")
    else: check(old==new,path+" differs from archived binary")
def finite(value):
    if isinstance(value,float): check(math.isfinite(value),"nonfinite report value")
    elif isinstance(value,dict):
        for v in value.values(): finite(v)
    elif isinstance(value,list):
        for v in value: finite(v)
def gradient_digest(blocks):
    return digest([{"index":i,"shape":b["shape"],"bits":[struct.unpack("<Q",struct.pack("<d",x))[0] for x in b["values"]]}
        for i,b in enumerate(blocks)])
def replace_option(args,key,value):
    args=args.copy()
    if key in args: args[args.index(key)+1]=str(value)
    else: args += [key,str(value)]
    return args
def source_path(name):
    if name.startswith("examples/"): return ROOT/"clumsy-tensor"/name
    if name=="package/Cargo.toml": return ROOT/"clumsy-tensor/Cargo.toml"
    if name=="workspace/Cargo.toml": return ROOT/"Cargo.toml"
    if name=="Cargo.lock": return ROOT/name
    raise AssertionError("unexpected embedded source: "+name)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=pathlib.Path,required=True)
    parser.add_argument("--baseline-dir",type=pathlib.Path)
    parser.add_argument("--reuse-artifacts",action="store_true",help="verify matching saved execution receipts; execute only missing cases")
    parser.add_argument("--split",type=int,default=2)
    parser.add_argument("--total",type=int,default=5)
    args=parser.parse_args()
    check(0<args.split<args.total,"require 0 < split < total")
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=args.reuse_artifacts)
    binaries={name:ROOT/"target/release/examples"/name for name in ("maml","scientific")}
    hashes={name:sha(path) for name,path in binaries.items()}
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    inspection=head+"-"+str(time.time_ns())
    receipts=[];results=[];counts={"reused":0,"executed":0}
    def generated(path,contents):
        if path.exists(): check(args.reuse_artifacts and path.read_bytes()==contents,"existing generated artifact differs: "+str(path))
        else:
            with path.open("xb") as stream: stream.write(contents)
    def execute(label,binary,argv,ok=True,error=None,report=True,checkpoint=True):
        report_path=out/(label+".json");state_path=out/(label+".checkpoint.json")
        cmd=[str(binary),*map(str,argv)]
        if report: cmd+=["--output",str(report_path)]
        if checkpoint: cmd+=["--checkpoint",str(state_path)]
        log=out/(label+".log");receipt_path=out/(label+".receipt.json")
        if args.reuse_artifacts and receipt_path.exists():
            receipt=json.loads(receipt_path.read_text())
            check(receipt["command"]==cmd and receipt["binary_sha256"]==sha(binary),label+" saved execution identity differs")
            check(receipt["log_sha256"]==sha(log),label+" saved log differs")
            for kind,path in (("report",report_path),("checkpoint",state_path)):
                check(receipt.get(kind+"_sha256")==(sha(path) if path.exists() else None),label+" saved artifact differs")
            counts["reused"]+=1
        else:
            start=time.monotonic()
            with log.open("xb") as stream: proc=subprocess.run(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=240)
            receipt={"label":label,"command":cmd,"exit_code":proc.returncode,"seconds":time.monotonic()-start,
                "binary_sha256":sha(binary),"log_sha256":sha(log),"candidate":head}
            for kind,path in (("report",report_path),("checkpoint",state_path)):
                if path.exists(): receipt[kind+"_sha256"]=sha(path)
            write(receipt_path,receipt);counts["executed"]+=1
        receipts.append(receipt)
        check((receipt["exit_code"]==0)==ok,label+" unexpected exit; see "+str(log))
        if not ok:
            check(not report_path.exists() and not state_path.exists(),label+" wrote final outputs on rejection")
            if error: check(error in log.read_text(),label+" wrong rejection reason")
            return None
        if report:
            value=json.loads(report_path.read_text());finite(value)
            return value,state_path
        return None
    def state(path):
        value=json.loads(path.read_text())
        check(value["schema"]=="clumsy-experiment-checkpoint-v1","schema")
        check(digest(value["payload"])==value["payload_sha256"],"payload digest")
        check(pretty(value)==path.read_bytes(),"canonical checkpoint bytes")
        return value
    def verify_report(report,path,name,start,end):
        saved=state(path);segment=report["segment"];producer=report["producer"]
        check(segment["producer"]==producer==saved["payload"]["producer"],"report/checkpoint producer mismatch")
        check(producer["executable_sha256"]==hashes[name],"executable identity")
        check(digest(producer["application_source_files"])==producer["application_source_sha256"],"application digest")
        for p,h in producer["application_source_files"].items(): check(sha(source_path(p))==h,"compiled source identity: "+p)
        check((segment["start_updates"],segment["completed_updates"],segment["executed_updates"])==(start,end,end-start),"segment counts")
        check(saved["payload"]["completed_updates"]==end,"state count")
        check(segment["saved_checkpoint_sha256"]==sha(path),"saved lineage")
        check(segment["state_payload_sha256"]==saved["payload_sha256"],"reported payload identity")
        check(segment["protocol_sha256"]==digest(saved["payload"]["protocol"]),"protocol identity")
        check(len(report["trace"])==end-start,"trace count")
        if name=="maml":
            for split in ["validation_final","test_final"]:
                witness=report[split]["prediction_witness"]
                check(witness["before"] and witness["after"] and witness["episode"],"missing MAML prediction witness")
        elif "test_predictions" not in report:
            for split in ["validation_final","test_final"]:
                check(report[split]["prediction_witness"],"missing scientific prediction witness")
        witness=report.get("first_update_gradient_sum",report.get("first_update_gradient"))
        if end>start:
            check(witness is not None,"missing gradient witness")
            check(gradient_digest(witness)==report["trace"][0]["gradient_sha256"],"full gradient witness bits")
        else: check(witness is None and report["trace"]==[],"zero-update witness")
        return saved
    maml=["--meta-batch","2","--inner-steps","2","--queries","2","--eval-episodes","2","--seed","42"]
    omni=["omniglot",*maml,"--channels","1","--data",str(ROOT/"data/higher-order/omniglot")]
    scientific=["--width","3","--batch","4","--steps","2","--seed","73"]
    cases=[
        ("sinusoid","maml",["sinusoid",*maml,"--shots","5"]),
        ("omniglot-1shot","maml",[*omni,"--shots","1"]),
        ("omniglot-5shot","maml",[*omni,"--shots","5"]),
        ("omniglot-fomaml","maml",[*omni,"--shots","1","--first-order"]),
        ("taylor-green","scientific",["navier-stokes",*scientific]),
        ("cylinder","scientific",["cylinder",*scientific,"--data",str(ROOT/"data/higher-order/cylinder/prepared")]),
        ("ode-graph","scientific",["neural-ode",*scientific,"--order","4","--coefficient-engine","graph-jvp"]),
        ("ode-recurrence","scientific",["neural-ode",*scientific,"--order","4","--coefficient-engine","recurrence"]),
        ("dynamics-graph","scientific",["neural-dynamics",*scientific,"--order","2","--regularization-order","4","--coefficient-engine","graph-jvp"]),
        ("dynamics-recurrence","scientific",["neural-dynamics",*scientific,"--order","2","--regularization-order","4","--coefficient-engine","recurrence"]),
    ]
    write(out/(("protocol-"+inspection+".json") if args.reuse_artifacts else "protocol.json"),{"candidate":head,"binary_sha256":hashes,"split":args.split,"total":args.total,
        "cases":cases,"comparison":"exact state words, sampler, traces, gradient digests, held-out metrics/predictions; times/memory excluded",
        "boundary":"completed invocation; fixed SGD; same executable/environment"})
    saved={}
    for label,name,base in cases:
        binary=binaries[name]
        full,fp=execute(label+"-full",binary,[*base,"--iterations",args.total])
        first,sp=execute(label+"-split",binary,[*base,"--iterations",args.split])
        resumed,rp=execute(label+"-resumed",binary,[*base,"--iterations",args.total,"--resume",sp])
        replay,ep=execute(label+"-replay",binary,[*base,"--iterations","1","--resume",rp,"--evaluate-only"])
        f=verify_report(full,fp,name,0,args.total);verify_report(first,sp,name,0,args.split)
        r=verify_report(resumed,rp,name,args.split,args.total);e=verify_report(replay,ep,name,args.total,args.total)
        check(f["payload"]==r["payload"]==e["payload"],label+" bitwise checkpoint state differs")
        check(fp.read_bytes()==rp.read_bytes()==ep.read_bytes(),label+" serialized state differs")
        check(resumed["segment"]["parent_checkpoint_sha256"]==sha(sp),"resume parent")
        check(replay["segment"]["parent_checkpoint_sha256"]==sha(rp),"replay parent")
        check(strip_diagnostics(full["trace"][args.split:])==strip_diagnostics(resumed["trace"]),label+" trace/gradient suffix")
        check(strip_diagnostics(full["trace"][:args.split])==strip_diagnostics(first["trace"]),label+" trace prefix")
        check(resumed["initial_parameters"]==first["parameters"],label+" resume initialization")
        check(replay["initial_parameters"]==full["parameters"],label+" replay initialization")
        for key in ["parameters","validation_final","test_final","validation_final_half_mse","test_final_half_mse",
                    "test_predictions","test_total_derivatives","viscosity_final","validation_samples","test_samples",
                    "observations","validation_episodes","test_episodes"]:
            if key in full: check(full[key]==resumed[key]==replay[key],label+" "+key)
        for initial,final in [("validation_initial","validation_final"),("validation_initial_half_mse","validation_final_half_mse"),("viscosity_initial","viscosity_final")]:
            if initial in full:
                check(resumed[initial]==first[final],label+" segment-start metric")
                check(replay[initial]==full[final],label+" replay initial metric")
        if name=="maml":
            check(resumed["training_episodes"]==full["training_episodes"][args.split*2:],label+" episode suffix")
            check(replay["training_episodes"]==[],label+" replay sampled training episodes")
        elif label=="cylinder":
            check(resumed["training_samples"]==full["training_samples"][args.split:],label+" sample suffix")
            check(replay["training_samples"]==[],label+" replay sampled training data")
        else: check(full["training_samples"]==resumed["training_samples"]==replay["training_samples"],label+" fixed training data")
        if label=="taylor-green":
            check(resumed["viscosity_trace"]==full["viscosity_trace"][args.split:],"viscosity trace/gradient suffix")
            check(replay["viscosity_trace"]==[],"viscosity replay update")
        if args.baseline_dir:
            old,_=execute(label+"-baseline",args.baseline_dir.resolve()/(name+"-before-checkpoint"),
                [*base,"--iterations",args.total],checkpoint=False)
            baseline_subset(old,full)
        saved[label]=(name,base,full,fp)
        results.append({"case":label,"status":"passed","state_sha256":sha(fp),
            "payload_sha256":f["payload_sha256"],"checkpoint_bytes":fp.stat().st_size,
            "parameter_words":sum(len(b["bits"]) for b in f["payload"]["parameters"])})
        print(label+": exact split/resume/replay passed",flush=True)

    name,base,full,fp=saved["sinusoid"];original=state(fp)
    failures=[]
    mutations=[
        ("schema",lambda v:v.update(schema="future"),"unsupported checkpoint schema"),
        ("unknown-key",lambda v:v.update(unexpected=1),"unexpected or missing"),
        ("dtype",lambda v:v["payload"].update(dtype="F32"),"backend/dtype"),
        ("task",lambda v:v["payload"]["protocol"].update(task="Omniglot"),"protocol/data"),
        ("shape",lambda v:v["payload"]["parameters"][0].update(shape=[16,1]),"parameter shape"),
        ("missing-block",lambda v:v["payload"]["parameters"].pop(),"parameter count"),
        ("missing-element",lambda v:v["payload"]["parameters"][0]["bits"].pop(),"element count"),
        ("fractional-word",lambda v:v["payload"]["parameters"][0]["bits"].__setitem__(0,1.5),"u64 integers"),
        ("negative-word",lambda v:v["payload"]["parameters"][0]["bits"].__setitem__(0,-1),"u64 integers"),
        ("overflow-word",lambda v:v["payload"]["parameters"][0]["bits"].__setitem__(0,2**64),"canonical producer format"),
        ("infinity",lambda v:v["payload"]["parameters"][0]["bits"].__setitem__(0,0x7ff0000000000000),"nonfinite checkpoint"),
        ("nan",lambda v:v["payload"]["parameters"][0]["bits"].__setitem__(0,0x7ff8000000000001),"nonfinite checkpoint"),
        ("bad-rng",lambda v:v["payload"]["training_rng"].update(state=-1),"sampler state must"),
        ("bad-rng-algorithm",lambda v:v["payload"]["training_rng"].update(algorithm="other"),"unsupported sampler"),
        ("bad-count",lambda v:v["payload"].update(completed_updates=-1),"completed updates must"),
        ("zero-count",lambda v:v["payload"].update(completed_updates=0),"completed update"),
        ("wrong-executable",lambda v:v["payload"]["producer"].update(executable_sha256="0"*64),"executable/application"),
        ("wrong-source",lambda v:v["payload"]["producer"].update(application_source_sha256="0"*64),"executable/application"),
        ("evaluation-identity",lambda v:v["payload"]["protocol"].update(evaluation_sha256="0"*64),"protocol/data"),
    ]
    malformed=out/"malformed";malformed.mkdir(exist_ok=args.reuse_artifacts)
    for label,mutate,expected in mutations:
        value=copy.deepcopy(original);mutate(value);value["payload_sha256"]=digest(value["payload"])
        path=malformed/(label+".json");generated(path,pretty(value))
        execute("reject-"+label,binaries[name],[*base,"--iterations",args.total,"--resume",path],ok=False,error=expected)
        failures.append(label)
    for label,contents,expected in [
        ("truncated",fp.read_bytes()[:100],"checkpoint JSON"),
        ("checksum",fp.read_bytes().replace(original["payload_sha256"].encode(),b"0"*64),"integrity mismatch"),
        ("duplicate-key",fp.read_bytes().replace(b"{\n",b'{\n  "schema": "duplicate",\n',1),"canonical producer format"),
        ("reformatted",compact(original),"canonical producer format"),
    ]:
        path=malformed/(label+".json");generated(path,contents)
        execute("reject-"+label,binaries[name],[*base,"--iterations",args.total,"--resume",path],ok=False,error=expected)
        failures.append(label)
    for label,argv,expected in [
        ("target-before-state",[*base,"--iterations",args.total-1,"--resume",fp],"target iterations"),
        ("changed-learning-rate",[*base,"--outer-lr","0.02","--iterations",args.total,"--resume",fp],"protocol/data"),
        ("verify-task",["verify","--resume",fp],"require a training workload"),
        ("replay-without-input",[*base,"--evaluate-only"],"--resume"),
    ]:
        execute("reject-"+label,binaries[name],argv,ok=False,error=expected);failures.append(label)
    equal,eq=execute("equal-target",binaries[name],[*base,"--iterations",args.total,"--resume",fp])
    verify_report(equal,eq,name,args.total,args.total);check(eq.read_bytes()==fp.read_bytes(),"equal-target state")
    protected={p:sha(p) for p in [fp,out/"sinusoid-full.json"]}
    for label,extra in [
        ("existing-report",["--output",out/"sinusoid-full.json"]),
        ("existing-checkpoint",["--checkpoint",fp]),
        ("same-destination",["--output",out/"collision.json","--checkpoint",out/"collision.json"]),
    ]:
        execute("reject-"+label,binaries[name],[*base,"--iterations",args.total,"--resume",fp,*extra],
            ok=False,error="destination",report=False,checkpoint=False);failures.append(label)
    for p,h in protected.items(): check(sha(p)==h,"collision replaced existing bytes")
    check(not (out/"collision.json").exists(),"collision rejection left a final output")
    for label,key,value in [("ode-graph","--coefficient-engine","recurrence"),("dynamics-recurrence","--regularization-order","3")]:
        n,b,_,path=saved[label]
        execute("reject-"+label+"-config",binaries[n],[*replace_option(b,key,value),"--iterations",args.total,"--resume",path],
            ok=False,error="protocol/data");failures.append(label+"-config")
    n,b,_,path=saved["omniglot-1shot"];value=state(path)
    value["payload"]["protocol"]["dataset_manifest_sha256"]="0"*64;value["payload_sha256"]=digest(value["payload"])
    mismatch=malformed/"dataset-identity.json";generated(mismatch,pretty(value))
    execute("reject-dataset-identity",binaries[n],[*b,"--iterations",args.total,"--resume",mismatch],ok=False,error="protocol/data")
    failures.append("dataset-identity")
    relocated=out/"relocated-omniglot";relocated.mkdir(exist_ok=args.reuse_artifacts)
    for p in (ROOT/"data/higher-order/omniglot").iterdir():
        if p.is_file():
            target=relocated/p.name
            if target.exists(): check(args.reuse_artifacts and sha(target)==sha(p),"relocated data changed")
            else: target.hardlink_to(p)
    moved,mp=execute("relocated-data-replay",binaries[n],[*replace_option(b,"--data",relocated),"--resume",path,"--evaluate-only"])
    check(mp.read_bytes()==path.read_bytes(),"identical relocated data rejected/changed state")
    verify_report(moved,mp,n,args.total,args.total)
    for key in ["validation_final","test_final","validation_episodes","test_episodes"]:
        check(moved[key]==saved["omniglot-1shot"][2][key],"relocated evaluation differs")
    for case,label in [("sinusoid","one-evaluation-episode"),("omniglot-1shot","one-evaluation-episode-omniglot")]:
        n,b,_,_=saved[case]
        one,_=execute(label,binaries[n],[*replace_option(b,"--eval-episodes",1),"--iterations","1"],checkpoint=False)
        for split in ["validation_initial","validation_final","test_final"]:
            for field in ["before_adaptation_loss","after_adaptation_loss","before_adaptation_accuracy","after_adaptation_accuracy"]:
                statistic=one[split][field]
                if statistic is not None:
                    check(statistic["episodes"]==1 and statistic["standard_error"] is None,"one-episode uncertainty must be null")
    check({n:sha(p) for n,p in binaries.items()}==hashes,"executable changed during qualification")
    summary={"status":"passed","candidate":head,"binary_sha256":hashes,"cases":results,"negative_cases":failures,
        "successful_processes":sum(r["exit_code"]==0 for r in receipts),"rejected_processes":sum(r["exit_code"]!=0 for r in receipts),
        "checks":["bitwise state and serialized bytes","actual sampler continuation","global trace/gradient suffix",
            "full first-gradient witness","held-out metrics and predictions","viscosity continuation",
            "zero-update replay and equal target","no-overwrite artifacts","identical relocated data","unavailable uncertainty"],
        "accuracy":"deferred","baseline_comparison":bool(args.baseline_dir),"process_receipts":counts}
    write(out/(("summary-"+inspection+".json") if args.reuse_artifacts else "summary.json"),summary);print(json.dumps(summary,indent=2),flush=True)
if __name__=="__main__": main()
