#!/usr/bin/env python3
"""Bounded solver-controls compatibility and replay; completed receipts can be reused."""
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

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=pathlib.Path,required=True)
    parser.add_argument("--baseline-binary",type=pathlib.Path,required=True)
    parser.add_argument("--reuse-artifacts",action="store_true")
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=args.reuse_artifacts)
    binary=ROOT/"target/release/examples/scientific";baseline=args.baseline_binary.resolve()
    hashes={"candidate":sha(binary),"baseline":sha(baseline)}
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip();inspection=head+"-"+str(time.time_ns())
    receipts=[];counts={"executed":0,"reused":0};results=[]
    def execute(label,exe,argv,ok=True,error=None,checkpoint=True):
        report=out/(label+".json");state=out/(label+".checkpoint.json");log=out/(label+".log");rp=out/(label+".receipt.json")
        cmd=[str(exe),*map(str,argv),"--output",str(report)]
        if checkpoint:cmd += ["--checkpoint",str(state)]
        if args.reuse_artifacts and rp.exists():
            receipt=json.loads(rp.read_text())
            check(receipt["command"]==cmd and receipt["binary_sha256"]==sha(exe),label+" execution identity changed")
            check(receipt["log_sha256"]==sha(log),label+" log changed")
            for key,path in [("report",report),("checkpoint",state)]:check(receipt.get(key+"_sha256")== (sha(path) if path.exists() else None),label+" artifact changed")
            counts["reused"]+=1
        else:
            check(not report.exists() and not state.exists(),label+" output already exists without reusable receipt")
            start=time.monotonic()
            with log.open("xb") as stream:p=subprocess.run(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=240)
            receipt={"label":label,"command":cmd,"binary_sha256":sha(exe),"candidate":head,"exit_code":p.returncode,
                "seconds":time.monotonic()-start,"log_sha256":sha(log)}
            for key,path in [("report",report),("checkpoint",state)]:
                if path.exists():receipt[key+"_sha256"]=sha(path)
            write(rp,receipt);counts["executed"]+=1
        receipts.append(receipt);check((receipt["exit_code"]==0)==ok,label+" unexpected exit; see "+str(log))
        if not ok:
            check(not report.exists() and not state.exists(),label+" published on rejection")
            check(error in log.read_text(),label+" rejection reason changed");return None
        value=json.loads(report.read_text());checks.finite(value);return value,state
    def verify(report,path,start,end,time_value):
        saved=json.loads(path.read_text());payload=saved["payload"];segment=report["segment"];producer=report["producer"]
        check(saved["schema"]=="clumsy-experiment-checkpoint-v1" and checks.digest(payload)==saved["payload_sha256"],"checkpoint integrity")
        check(checks.pretty(saved)==path.read_bytes(),"canonical checkpoint bytes")
        check(producer==payload["producer"]==segment["producer"],"producer binding")
        check(producer["executable_sha256"]==hashes["candidate"],"actual executable binding")
        check(checks.digest(producer["application_source_files"])==producer["application_source_sha256"],"source digest")
        for p,h in producer["application_source_files"].items():check(sha(checks.source_path(p))==h,"source binding: "+p)
        check("examples/scientific/controls.rs" in producer["application_source_files"],"missing controls source binding")
        check((segment["start_updates"],segment["completed_updates"],segment["executed_updates"])==(start,end,end-start),"segment counts")
        check(payload["completed_updates"]==end and len(report["trace"])==end-start,"update counts")
        check(segment["saved_checkpoint_sha256"]==sha(path) and segment["state_payload_sha256"]==saved["payload_sha256"],"saved lineage")
        check(segment["protocol_sha256"]==checks.digest(payload["protocol"]),"protocol digest")
        bits=lambda x:struct.unpack("<Q",struct.pack("<d",x))[0]
        check(payload["protocol"]["solver"]["start_time_bits"]==bits(time_value),"start time protocol")
        check(payload["protocol"]["solver"]["step_size_bits"]==bits(0.05),"step size protocol")
        check(report["configuration"]["start_time"]==time_value,"start time report")
        if end>start:check(checks.gradient_digest(report["first_update_gradient"])==report["trace"][0]["gradient_sha256"],"gradient witness")
        else:check(report["first_update_gradient"] is None and report["trace"]==[],"zero update replay")
        # Independent consistency of held-out predictions with the reported data loss.
        initial=report["test_samples"];predictions=report["test_predictions"];loss=0.
        check(len(predictions)==4 and predictions[0]==initial,"prediction trajectory layout")
        for n,prediction in enumerate(predictions[1:],1):
            t=n*0.05;decay=math.exp(-0.1*t);s,c=math.sin(t),math.cos(t);target=[]
            for a,b in zip(initial[::2],initial[1::2]):target.extend([decay*(c*a-s*b),decay*(s*a+c*b)])
            loss+=sum((a-b)**2 for a,b in zip(prediction,target))*0.5/len(target)/3
        actual=report.get("test_final_half_mse",report.get("test_final",{}).get("data_half_mse"))
        check(abs(loss-actual)<=1e-13*max(1.,abs(actual)),"prediction/data metric consistency")
        return saved
    write(out/("protocol-"+inspection+".json"),{"candidate":head,"binaries":hashes,"split":1,"total":3,"start_time":0.4,
        "default_parity":"exact deterministic fields, batch3; timing/memory/producer/segment excluded","accuracy":"deferred",
        "runner_sha256":sha(pathlib.Path(__file__)),"shared_checks_sha256":sha(ROOT/"tools/verify-application-checkpoints.py")})
    for task in ["neural-ode","neural-dynamics"]:
        for engine in ["graph-jvp","recurrence"]:
            label=task+"-"+engine
            base=[task,"--width","2","--batch","3","--steps","3","--seed","73","--order","4" if task=="neural-ode" else "2",
                "--regularization-order","4","--coefficient-engine",engine]
            old,_=execute(label+"-old-default",baseline,[*base,"--iterations","2"],checkpoint=False)
            default,dp=execute(label+"-new-default",binary,[*base,"--iterations","2"])
            checks.baseline_subset(old,default);verify(default,dp,0,2,0.)
            controlled=[*base,"--start-time","0.4"]
            full,fp=execute(label+"-full",binary,[*controlled,"--iterations","3"])
            first,sp=execute(label+"-split",binary,[*controlled,"--iterations","1"])
            resumed,rp=execute(label+"-resumed",binary,[*controlled,"--iterations","3","--resume",sp])
            replay,ep=execute(label+"-replay",binary,[*controlled,"--iterations","1","--resume",rp,"--evaluate-only"])
            verify(full,fp,0,3,0.4);verify(first,sp,0,1,0.4);verify(resumed,rp,1,3,0.4);verify(replay,ep,3,3,0.4)
            check(fp.read_bytes()==rp.read_bytes()==ep.read_bytes(),label+" exact final checkpoint replay")
            check(first["trace"]==full["trace"][:1] and resumed["trace"]==full["trace"][1:],label+" trace/gradient continuation")
            check(resumed["initial_parameters"]==first["parameters"] and replay["initial_parameters"]==full["parameters"],label+" restored state")
            check(resumed["segment"]["parent_checkpoint_sha256"]==sha(sp) and replay["segment"]["parent_checkpoint_sha256"]==sha(rp),"parent lineage")
            for key in ["parameters","training_samples","validation_samples","test_samples","observations","test_predictions","test_total_derivatives",
                        "validation_final","test_final","validation_final_half_mse","test_final_half_mse"]:
                if key in full:check(full[key]==resumed[key]==replay[key],label+" "+key)
            for initial,final in [("validation_initial","validation_final"),("validation_initial_half_mse","validation_final_half_mse")]:
                if initial in full:check(resumed[initial]==first[final] and replay[initial]==full[final],label+" initial evaluation phase")
            check(full["observations"]==default["observations"] and full["initial_parameters"]==default["initial_parameters"],"start time changed fixed data/initial model")
            initial_key="validation_initial_half_mse" if task=="neural-ode" else "validation_initial"
            check(full[initial_key]!=default[initial_key],"nonzero start time did not affect time-dependent field")
            execute(label+"-changed-start",binary,[*base,"--start-time","0.5","--iterations","4","--resume",fp],ok=False,error="numerical protocol/data/evaluation mismatch")
            results.append({"case":label,"status":"passed","default_parity":"exact","nonzero_start":0.4,"checkpoint_sha256":sha(fp),"checkpoint_bytes":fp.stat().st_size})
            print(label+": exact archived-default parity and nonzero-start split/resume/replay passed",flush=True)
    for value in ["NaN","inf"]:
        execute("invalid-start-"+value,binary,["neural-ode","--start-time",value,"--iterations","1"],ok=False,error="invalid start time")
    check(hashes=={"candidate":sha(binary),"baseline":sha(baseline)},"binaries changed during qualification")
    result={"status":"passed","candidate":head,"binary_sha256":hashes,"cases":results,"process_receipts":counts,
        "successful_processes":sum(r["exit_code"]==0 for r in receipts),"rejected_processes":sum(r["exit_code"]!=0 for r in receipts),
        "application_seconds":sum(r["seconds"] for r in receipts),"accuracy":"deferred"}
    name="summary-"+inspection+".json";write(out/name,result);print(json.dumps({"summary":str(out/name),**result},indent=2),flush=True)
if __name__=="__main__":main()
