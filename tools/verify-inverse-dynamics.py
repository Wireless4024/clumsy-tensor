#!/usr/bin/env python3
"""Grouped constrained inverse-dynamics qualification; completed receipts are reusable."""
import argparse
import copy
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
TIMES=[0.125,0.3125,0.5]

def near(a,b,label):
    check(math.isfinite(a) and math.isfinite(b) and abs(a-b)<=1e-13*max(1.,abs(b)),label)
def vector(a,b,label):
    check(len(a)==len(b),label+" length")
    for x,y in zip(a,b):near(x,y,label)
def generated_initial(batch,seed):
    state=seed^0x696e7665727365;mask=(1<<64)-1;values=[]
    for _ in range(2*batch):
        state=(state+0x9e3779b97f4a7c15)&mask;z=state
        z=((z^(z>>30))*0xbf58476d1ce4e5b9)&mask;z=((z^(z>>27))*0x94d049bb133111eb)&mask;z^=z>>31
        values.append(2.*((z>>11)/(1<<53))-1.)
    return values
def targets(z,times):
    batch=len(z)//2;result=[]
    for t in times:
        decay=math.exp(-0.1*t);s,c=math.sin(t),math.cos(t)
        result.append([decay*(c*z[b]-s*z[batch+b]) for b in range(batch)]+[decay*(s*z[b]+c*z[batch+b]) for b in range(batch)])
    return result
def grids():
    train_h=[TIMES[0],*[b-a for a,b in zip(TIMES,TIMES[1:])]]
    midpoints=[(a+b)/2 for a,b in zip([0.,*TIMES[:-1]],TIMES)]
    result={}
    for name,times,start,h in [("train",TIMES,0.,train_h),
        ("validation",midpoints,0.,[midpoints[0],*[b-a for a,b in zip(midpoints,midpoints[1:])]]),
        ("forecast",[TIMES[-1]+t for t in TIMES],TIMES[-1],train_h)]:
        points=[start]
        for step in h:points.append(points[-1]+step)
        identity={"mode":"fixed-observation-times-v1","requested_time_bits":list(map(bits,times)),
            "interval_bits":list(map(bits,h)),"point_bits":list(map(bits,points))}
        report={"requested_times":times,"realized_points":points,"intervals":h,"clock_residuals":[a-b for a,b in zip(points[1:],times)]}
        result[name]=(identity,report)
    return result
def trajectory(z,r,w,h,order):
    d=r*r+0.01;batch=len(z)//2;states=[z.copy()]
    for step in h:
        u=1.-d*step+(d*d-w*w)*step**2/2.;v=w*step-d*w*step**2
        if order==4:
            u+=(-d**3+3*d*w*w)*step**3/6.+(d**4-6*d*d*w*w+w**4)*step**4/24.
            v+=(3*d*d*w-w**3)*step**3/6.+(-4*d**3*w+4*d*w**3)*step**4/24.
        z=[u*z[b]-v*z[batch+b] for b in range(batch)]+[v*z[b]+u*z[batch+b] for b in range(batch)]
        states.append(z)
    return states
def loss(states,observed):
    return sum(sum((a-b)**2 for a,b in zip(z,t))*0.5/len(t)/len(observed) for z,t in zip(states[1:],observed))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=pathlib.Path,required=True)
    parser.add_argument("--baseline-dir",type=pathlib.Path,required=True)
    parser.add_argument("--baseline-binary",type=pathlib.Path,required=True)
    parser.add_argument("--baseline-manifest",type=pathlib.Path,required=True)
    parser.add_argument("--reuse-artifacts",action="store_true")
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=args.reuse_artifacts)
    binary=ROOT/"target/release/examples/scientific";baseline_binary=args.baseline_binary.resolve();baseline_dir=args.baseline_dir.resolve()
    hashes={"candidate":sha(binary),"baseline":sha(baseline_binary)};baseline=json.loads(args.baseline_manifest.read_text())
    check(hashes["baseline"]==baseline["archived_scientific_sha256"],"archived executable identity")
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip();inspection=head+"-"+str(time.time_ns())
    receipts=[];counts={"executed":0,"reused":0};results=[];archived=[]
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
    def checkpoint(report,path,start,end):
        saved=json.loads(path.read_text());payload=saved["payload"];segment=report["segment"];producer=report["producer"]
        check(saved["schema"]=="clumsy-experiment-checkpoint-v1" and checks.digest(payload)==saved["payload_sha256"],"checkpoint integrity")
        check(checks.pretty(saved)==path.read_bytes(),"canonical checkpoint bytes")
        check(producer==payload["producer"]==segment["producer"],"producer binding")
        check(producer["executable_sha256"]==hashes["candidate"],"actual executable binding")
        check(checks.digest(producer["application_source_files"])==producer["application_source_sha256"],"source digest")
        for p,h in producer["application_source_files"].items():check(sha(checks.source_path(p))==h,"source binding: "+p)
        for name in ["inverse","inverse_verify"]:check("examples/scientific/"+name+".rs" in producer["application_source_files"],"inverse source omitted")
        check((segment["start_updates"],segment["completed_updates"],segment["executed_updates"])==(start,end,end-start),"segment counts")
        check(payload["completed_updates"]==end and len(report["trace"])==end-start,"update counts")
        check(segment["saved_checkpoint_sha256"]==sha(path) and segment["state_payload_sha256"]==saved["payload_sha256"],"saved lineage")
        check(segment["fixed_experiment"]==payload["protocol"] and segment["protocol_sha256"]==checks.digest(payload["protocol"]),"protocol binding")
        check(checks.gradient_digest(report["parameters"])==checks.digest(payload["parameters"]),"reported/checkpoint parameter blocks")
        if end>start:check(checks.gradient_digest(report["first_update_gradient"])==report["trace"][0]["gradient_sha256"],"gradient witness")
        else:check(report["first_update_gradient"] is None and report["trace"]==[],"zero update replay")
        return saved
    def archived_default(label,base):
        stem=label+"-default";rp=baseline_dir/(stem+".receipt.json");receipt=json.loads(rp.read_text())
        paths={kind:baseline_dir/(stem+suffix) for kind,suffix in [("report",".json"),("checkpoint",".checkpoint.json"),("log",".log")]}
        expected=[str(binary),*base,"--iterations","2","--output",str(paths["report"]),"--checkpoint",str(paths["checkpoint"])]
        check(receipt["command"]==expected and receipt["exit_code"]==0 and receipt["binary_sha256"]==hashes["baseline"],label+" archived execution identity")
        for key,path in paths.items():check(receipt[key+"_sha256"]==sha(path),label+" archived "+key+" changed")
        value=json.loads(paths["report"].read_text());producer=value["producer"]
        check(producer["executable_sha256"]==hashes["baseline"],label+" archived producer")
        check(checks.digest(producer["application_source_files"])==producer["application_source_sha256"],label+" archived source digest")
        for p,h in producer["application_source_files"].items():
            check(baseline["source"][str(checks.source_path(p).relative_to(ROOT))]==h,label+" archived source "+p)
        archived.append({"receipt":str(rp),"receipt_sha256":sha(rp),"report_sha256":receipt["report_sha256"]})
        checks.finite(value);return value
    def verify_inverse(report,path,start,end,learn,engine):
        saved=checkpoint(report,path,start,end);payload=saved["payload"];protocol=payload["protocol"];cfg=report["configuration"]
        shape=[2,3];roles=["raw_damping","rotation_rate"]+(["initial_state"] if learn else []);shapes=[[],[]]+([shape] if learn else [])
        check(report["parameter_roles"]==protocol["parameter_roles"]==roles,"ordered physical/state roles")
        check(protocol["model"]=="constrained-damped-rotation-v1" and protocol["parameter_shapes"]==shapes,"inverse model/layout protocol")
        check([b["shape"] for b in report["parameters"]]==[b["shape"] for b in report["initial_parameters"]]==shapes,"reported block layout")
        check(protocol["constraint"]=={"damping":"raw_damping^2+floor","floor_bits":bits(0.01),"rotation":"signed unconstrained scalar"},"constraint identity")
        check(protocol["initial_state"]=={"learned":learn,"initializer":"first training observation" if learn else "known generator initial state"},"initial-state policy")
        check(protocol["solver"]=={"order":2,"coefficient_engine":"GraphJvp" if engine=="graph-jvp" else "Recurrence"},"solver protocol")
        check(protocol["batch"]==3 and protocol["seed"]==73 and protocol["learning_rate_bits"]==bits(0.01) and protocol["optimizer"]=="fixed-sgd-v1","optimizer/data protocol")
        check(cfg["steps"]==3 and cfg["observation_times"]==TIMES and cfg["learn_initial_state"]==learn and cfg["start_time"]==0.,"effective observation configuration")
        known=generated_initial(3,73);check(report["known_initial_state"]==known and report["state_shape"]==shape,"independent data generator/layout")
        expected_grids=grids();fixed=[{"shape":shape,"values":known}];observed={}
        for name,(identity,expected) in expected_grids.items():
            actual=report["observations"][name];check({k:actual[k] for k in expected}==expected,name+" requested/realized observation clock")
            check(protocol["fixed"]["observation_grids"][name]==identity,name+" exact grid identity")
            observed[name]=targets(known,expected["requested_times"])
            check(len(actual["targets"])==len(observed[name]),name+" target count")
            for a,b in zip(actual["targets"],observed[name]):vector(a,b,name+" independent analytic targets")
            fixed.extend({"shape":shape,"values":v} for v in actual["targets"])
        check(checks.gradient_digest(fixed)==report["fixed_data_sha256"]==protocol["fixed"]["samples_targets_sha256"],"fixed-data identity")
        check(protocol["fixed"]["true_damping_bits"]==bits(0.1) and protocol["fixed"]["true_rotation_bits"]==bits(1.),"truth identity")
        templates=[{"shape":[],"values":[0.6]},{"shape":[],"values":[0.7]}]+([{"shape":shape,"values":report["observations"]["train"]["targets"][0]}] if learn else [])
        check(protocol["initialization"]=={"raw_damping_bits":bits(0.6),"rotation_rate_bits":bits(0.7),"templates_sha256":checks.gradient_digest(templates)},"initializer/raw-sign identity")
        if start==0:check(report["initial_parameters"]==templates,"fresh model/state initialization")
        p=copy.deepcopy(report["initial_parameters"])
        h=expected_grids["train"][1]["intervals"]
        for iteration,point in enumerate(report["trace"],start+1):
            check(point["iteration"]==iteration,"absolute update index")
            check(checks.gradient_digest(point["gradient"])==point["gradient_sha256"],"trace gradient digest")
            check([g["shape"] for g in point["gradient"]]==shapes,"gradient block layout")
            z=p[2]["values"] if learn else known
            near(point["data_half_mse"],loss(trajectory(z,p[0]["values"][0],p[1]["values"][0],h,2),observed["train"]),"independent update objective")
            for block,g in zip(p,point["gradient"]):
                check(len(block["values"])==len(g["values"]),"gradient element count")
                block["values"]=[a-0.01*b for a,b in zip(block["values"],g["values"])]
        check(p==report["parameters"],"all-block fixed-SGD state transition")
        p=report["parameters"];r=p[0]["values"][0];w=p[1]["values"][0];z=p[2]["values"] if learn else known
        check(report["inferred_initial_state"]==z,"restored inferred initial state")
        check(report["physical_parameters"]=={"raw_damping":r,"damping":r*r+0.01,"rotation_rate":w},"raw/physical parameter reporting")
        predictions=report["predictions"];check(predictions["train"][0]==predictions["validation"][0]==z,"same inferred initial state across phases")
        check(predictions["forecast"][0]==predictions["train"][-1],"forecast retains fitted training prefix")
        for name in ["train","validation","forecast"]:
            initial=predictions["train"][-1] if name=="forecast" else z
            expected=trajectory(initial,r,w,expected_grids[name][1]["intervals"],2)
            check(len(predictions[name])==len(expected),name+" prediction count")
            for a,b in zip(predictions[name],expected):vector(a,b,name+" independent finite Taylor predictions")
            key={"train":"training_final_half_mse","validation":"validation_final_half_mse","forecast":"forecast_final_half_mse"}[name]
            near(report[key],loss(expected,observed[name]),name+" objective")
        starting=report["initial_parameters"];z0=starting[2]["values"] if learn else known
        near(report["validation_initial_half_mse"],loss(trajectory(z0,starting[0]["values"][0],starting[1]["values"][0],
            expected_grids["validation"][1]["intervals"],2),observed["validation"]),"segment-start validation")
        if start==0 and end>start:
            for role,a,b,g in zip(roles,report["initial_parameters"],p,report["first_update_gradient"]):
                check(a!=b and any(abs(x)>1e-8 for x in g["values"]),role+" nonvacuous movement/gradient")
        n=end-start;expected_work={"rhs_evaluations":6*n if engine=="graph-jvp" else 0,"jvp_sweeps":3*n if engine=="graph-jvp" else 0,
            "parameter_series":n if engine=="recurrence" else 0,"coefficient_work":{"coefficient_steps":6*n if engine=="recurrence" else 0,
                "matmul_terms":6*n if engine=="recurrence" else 0,"product_terms":0,"tanh_primals":0}}
        check(report["training_work"]==expected_work,"inverse training coefficient work")
        return saved
    write(out/("protocol-"+inspection+".json"),{"candidate":head,"binaries":hashes,"total":3,"split":1,"times":TIMES,
        "modes":["known-initial-state","learned-initial-state"],"engines":["graph-jvp","recurrence"],"accuracy":"deferred",
        "runner_sha256":sha(pathlib.Path(__file__)),"shared_checks_sha256":sha(ROOT/"tools/verify-application-checkpoints.py"),
        "baseline_manifest_sha256":sha(args.baseline_manifest),"default_parity":"four saved hash-bound reports; archived executable is never run"})
    for task in ["neural-ode","neural-dynamics"]:
        for engine in ["graph-jvp","recurrence"]:
            label=task+"-"+engine
            base=[task,"--width","2","--batch","3","--steps","3","--seed","73","--order","4" if task=="neural-ode" else "2",
                "--regularization-order","4","--coefficient-engine",engine]
            old=archived_default(label,base);new,path=execute(label+"-default",[*base,"--iterations","2"])
            checks.baseline_subset(old,new);checkpoint(new,path,0,2)
            print(label+": exact archived-default parity passed",flush=True)
    fixtures={}
    for engine in ["graph-jvp","recurrence"]:
        for learn in [False,True]:
            label=engine+("-learned" if learn else "-known")
            base=["inverse-dynamics","--batch","3","--seed","73","--order","2","--coefficient-engine",engine,
                "--observation-times",",".join(map(str,TIMES)),"--learning-rate","0.01","--damping-raw","0.6","--rotation-rate","0.7"]
            if learn:base+=["--learn-initial-state"]
            full,fp=execute(label+"-full",[*base,"--iterations","3"]);first,sp=execute(label+"-split",[*base,"--iterations","1"])
            resumed,rp=execute(label+"-resumed",[*base,"--iterations","3","--resume",sp])
            replay,ep=execute(label+"-replay",[*base,"--iterations","1","--resume",rp,"--evaluate-only"])
            for report,path,start,end in [(full,fp,0,3),(first,sp,0,1),(resumed,rp,1,3),(replay,ep,3,3)]:
                verify_inverse(report,path,start,end,learn,engine)
            check(fp.read_bytes()==rp.read_bytes()==ep.read_bytes(),label+" exact all-block checkpoint replay")
            check(first["trace"]==full["trace"][:1] and resumed["trace"]==full["trace"][1:],label+" trace/gradient continuation")
            check(resumed["initial_parameters"]==first["parameters"] and replay["initial_parameters"]==full["parameters"],label+" complete state restoration")
            check(resumed["segment"]["parent_checkpoint_sha256"]==sha(sp) and replay["segment"]["parent_checkpoint_sha256"]==sha(rp),"parent lineage")
            check(resumed["validation_initial_half_mse"]==first["validation_final_half_mse"] and replay["validation_initial_half_mse"]==full["validation_final_half_mse"],"restored evaluation phase")
            for key in ["parameters","physical_parameters","known_initial_state","inferred_initial_state","fixed_data_sha256","observations","predictions",
                "training_final_half_mse","validation_final_half_mse","forecast_final_half_mse"]:
                check(full[key]==resumed[key]==replay[key],label+" exact final "+key)
            fixtures[label]=(base,fp);results.append({"case":label,"status":"passed","checkpoint_sha256":sha(fp),"checkpoint_bytes":fp.stat().st_size})
            print(label+": all-block updates, independent predictions and exact split/resume/replay passed",flush=True)
    base,fp=fixtures["recurrence-learned"]
    changed=[("initial-mode",[x for x in base if x!="--learn-initial-state"]),
        ("observation-times",checks.replace_option(base,"--observation-times","0.125,0.25,0.5")),
        ("raw-sign",checks.replace_option(base,"--damping-raw","-0.6")),
        ("solver",checks.replace_option(base,"--coefficient-engine","graph-jvp"))]
    for label,argv in changed:
        execute("changed-"+label,[*argv,"--iterations","4","--resume",fp],False,"numerical protocol/data/evaluation mismatch")
    for label,error in [("missing-state","checkpoint parameter count"),("transposed-state","checkpoint parameter shape"),("block-index","checkpoint parameter order")]:
        corrupted=json.loads(fp.read_text())
        if label=="missing-state":corrupted["payload"]["parameters"].pop()
        elif label=="transposed-state":corrupted["payload"]["parameters"][2]["shape"]=[3,2]
        else:corrupted["payload"]["parameters"][2]["index"]=3
        corrupted["payload_sha256"]=checks.digest(corrupted["payload"]);path=out/("corrupt-"+label+".json");content=checks.pretty(corrupted)
        if path.exists():check(args.reuse_artifacts and path.read_bytes()==content,"corruption fixture changed")
        else:
            with path.open("xb") as stream:stream.write(content)
        execute("reject-"+label,[*base,"--iterations","4","--resume",path],False,error)
    small=["inverse-dynamics","--iterations","1","--batch","3","--order","2"]
    bad=[
        ("zero-time",["--observation-times","0"],"observation times must be finite and strictly increasing"),
        ("duplicate-time",["--observation-times","0.125,0.125"],"observation times must be finite and strictly increasing"),
        ("reversed-time",["--observation-times","0.25,0.125"],"observation times must be finite and strictly increasing"),
        ("nonfinite-time",["--observation-times","NaN"],"observation times must be finite and strictly increasing"),
        ("forecast-overflow",["--observation-times","1e308"],"observation times must be finite and strictly increasing"),
        ("damping-overflow",["--damping-raw","1e308"],"nonfinite transformed damping"),
        ("rotation-nan",["--rotation-rate","NaN"],"nonfinite scalar"),
        ("nonzero-start",["--start-time","0.25"],"inverse observations use elapsed times from zero"),
        ("generic-mesh",["--step-sizes","0.1,0.2,0.3,0.4"],"time-grid options require a neural rollout workload"),
    ]
    for label,extra,error in bad:execute("invalid-"+label,[*small,*extra],False,error)
    for label,extra in [("steps",["--steps","3"]),("step-size",["--step-size","0.1"]),("start",["--start-time","0"]),
        ("intervals",["--step-sizes","0.1,0.1,0.1"]),("normalized",["--terminal-time","0.5","--mesh-weights","1,1,1"])]:
        execute("conflict-"+label,[*small,"--observation-times","0.125,0.3125,0.5",*extra],False,"cannot be used with")
    execute("invalid-task",["grid-verify","--learn-initial-state"],False,"inverse options require inverse-dynamics")
    check(hashes=={"candidate":sha(binary),"baseline":sha(baseline_binary)},"binaries changed during qualification")
    result={"status":"passed","candidate":head,"binary_sha256":hashes,"cases":results,"process_receipts":counts,"archived_baselines_reused":archived,
        "successful_processes":sum(r["exit_code"]==0 for r in receipts),"rejected_processes":sum(r["exit_code"]!=0 for r in receipts),
        "application_seconds":sum(r["seconds"] for r in receipts),"accuracy":"deferred"}
    name="summary-"+inspection+".json";write(out/name,result);print(json.dumps({"summary":str(out/name),**result},indent=2),flush=True)
if __name__=="__main__":main()
