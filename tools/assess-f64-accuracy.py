#!/usr/bin/env python3
"""Bounded F64 accuracy/recovery assessment with 80-digit independent references.

Keep observation times and data fixed. Application executions use the shared
content-bound receipts; --inspect-only checks saved evidence without training.
"""
import argparse
import copy
from decimal import Decimal,localcontext,getcontext
import importlib.util
import json
import math
import pathlib
import subprocess
import time

ROOT=pathlib.Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("workloads",ROOT/"tools/run-higher-order-workloads.py")
suite=importlib.util.module_from_spec(spec);spec.loader.exec_module(suite)
check,sha,write=suite.check,suite.sha,suite.write
getcontext().prec=80
LIMITS={"seconds":30,"rss_mib":512,"address_space_mib":2048,"file_mib":32}
TIMES=[0.125,0.3125,0.5]

def dec(x):return Decimal.from_float(x) if isinstance(x,float) else Decimal(x)
class Dual:
    def __init__(self,value,gradient):self.v=dec(value);self.g=tuple(map(dec,gradient))
    def const(self,value):return Dual(value,[0]*len(self.g))
    def coerce(self,x):return x if isinstance(x,Dual) else self.const(x)
    def __add__(self,x):
        x=self.coerce(x);return Dual(self.v+x.v,[a+b for a,b in zip(self.g,x.g)])
    __radd__=__add__
    def __neg__(self):return Dual(-self.v,[-x for x in self.g])
    def __sub__(self,x):return self+-self.coerce(x)
    def __rsub__(self,x):return self.coerce(x)+-self
    def __mul__(self,x):
        x=self.coerce(x);return Dual(self.v*x.v,[a*x.v+self.v*b for a,b in zip(self.g,x.g)])
    __rmul__=__mul__
    def __truediv__(self,x):
        x=self.coerce(x);return Dual(self.v/x.v,[(a*x.v-self.v*b)/(x.v*x.v) for a,b in zip(self.g,x.g)])
    def __pow__(self,n):
        check(isinstance(n,int) and n>=0,"nonnegative integer reference power")
        value=self.const(1)
        for _ in range(n):value=value*self
        return value
    def exp(self):
        value=self.v.exp();return Dual(value,[value*x for x in self.g])
    def sin_cos(self):
        # The measured angles have magnitude <= 2; no argument reduction needed.
        s=self.v;c=Decimal(1);ts=s;tc=c
        for k in range(1,180):
            ts*=-(self.v*self.v)/((2*k)*(2*k+1));tc*=-(self.v*self.v)/((2*k-1)*(2*k))
            old=(s,c);s+=ts;c+=tc
            if (s,c)==old:break
        else:raise AssertionError("reference trigonometric series did not converge")
        return Dual(s,[c*x for x in self.g]),Dual(c,[-s*x for x in self.g])

def variables(values):return [Dual(x,[int(i==j) for j in range(len(values))]) for i,x in enumerate(values)]
def rotation_polynomial(d,w,h,order):
    # Complex scalar polynomial, independent of the production matrix recurrence.
    u=d.const(1);v=d.const(0);tr=u;ti=v
    for k in range(1,order+1):
        tr,ti=(tr*-d-ti*w)*(h/dec(k)),(tr*w-ti*d)*(h/dec(k))
        u=u+tr;v=v+ti
    return u,v

def finite_map(problem,inputs,start,h,steps,order):
    p=variables(inputs);h=dec(h);start=dec(start);z=[p[-1]] if len(p)==2 else p[2:];states=[z]
    if problem=="damped-rotation":u,v=rotation_polynomial(p[0],p[1],h,order)
    for step in range(steps):
        if problem=="riccati":z=[sum((p[0]**k)*(z[0]**(k+1))*(h**k) for k in range(order+1))]
        elif problem=="timed-linear":
            t=start+step*h
            scale=sum(sum((p[0]*t)**(k-2*j)*(p[0]/2)**j/ (math.factorial(k-2*j)*math.factorial(j))
                for j in range(k//2+1))*(h**k) for k in range(order+1))
            z=[z[0]*scale]
        else:z=[u*z[0]-v*z[1],v*z[0]+u*z[1]]
        states.append(z)
    return states

def continuous(problem,inputs,start,elapsed):
    p=variables(inputs);t=dec(elapsed)
    if problem=="riccati":return [p[1]/(1-p[0]*p[1]*t)]
    if problem=="timed-linear":return [p[1]*(p[0]*(dec(start)*t+t*t/2)).exp()]
    s,c=(p[1]*t).sin_cos();e=(-p[0]*t).exp()
    return [e*(c*p[2]-s*p[3]),e*(s*p[2]+c*p[3])]

def maximum_error(actual,expected):
    check(len(actual)==len(expected),"reference vector length")
    return max((abs(dec(a)-dec(b)) for a,b in zip(actual,expected)),default=Decimal(0))

def assess_solver(report):
    expected_inputs={"riccati":[0.4,0.8],"timed-linear":[0.3,0.7],"damped-rotation":[0.1,1.,1.,0.3]}
    expected={(name,p,n) for name in expected_inputs for p in [2,4,8] for n in [2,4,8]};seen=set();rows=[]
    check(report["status"]=="measured" and report["engine"]=="Recurrence","solver probe contract")
    for case in report["cases"]:
        name,p,n=case["problem"],case["order"],case["steps"];key=(name,p,n)
        check(key in expected and key not in seen,"solver case inventory");seen.add(key)
        check(case["inputs"]==expected_inputs[name] and case["horizon"]==1. and case["step_size"]==1./n,"fixed solver inputs/horizon")
        check(case["start_time"]==(0.5 if name=="timed-linear" else 0.),"fixed initial clock")
        check(case["observation_indices"]==[n//2,n] and case["observation_elapsed_times"]==[0.5,1.],"fixed solver observations")
        check(len(case["trajectory"])==n+1 and len(case["parameter_and_initial_state_jacobians"])==2,"solver trajectory/Jacobian count")
        args=(name,case["inputs"],case["start_time"],case["step_size"],n,p)
        ideal=finite_map(*args);errors={k:Decimal(0) for k in ["state_continuous","state_truncation","state_evaluation","sensitivity_continuous","sensitivity_truncation","sensitivity_evaluation"]}
        for i,row in enumerate(case["trajectory"]):
            errors["state_evaluation"]=max(errors["state_evaluation"],maximum_error(row,[v.v for v in ideal[i]]))
        for slot,(index,t) in enumerate(zip([n//2,n],[0.5,1.])):
            exact=continuous(name,case["inputs"],case["start_time"],t);actual=case["trajectory"][index]
            errors["state_continuous"]=max(errors["state_continuous"],maximum_error(actual,[v.v for v in exact]))
            errors["state_truncation"]=max(errors["state_truncation"],maximum_error([v.v for v in ideal[index]],[v.v for v in exact]))
            jac=case["parameter_and_initial_state_jacobians"][slot];check(len(jac)==len(exact),"state Jacobian rows")
            for a,finite,true in zip(jac,ideal[index],exact):
                errors["sensitivity_continuous"]=max(errors["sensitivity_continuous"],maximum_error(a,true.g))
                errors["sensitivity_truncation"]=max(errors["sensitivity_truncation"],maximum_error(finite.g,true.g))
                errors["sensitivity_evaluation"]=max(errors["sensitivity_evaluation"],maximum_error(a,finite.g))
        check(errors["state_evaluation"]<dec("5e-13") and errors["sensitivity_evaluation"]<dec("5e-12"),"F64 finite-map evaluation discrepancy")
        if p==8 and n==8:
            with localcontext() as context:
                context.prec=100;higher=finite_map(*args)
            check(maximum_error([v.v for v in ideal[-1]],[v.v for v in higher[-1]])<dec("1e-70"),"80/100-digit oracle qualification")
        rows.append({"problem":name,"order":p,"steps":n,"seconds":case["seconds"],**{k+"_max_abs_error":float(v) for k,v in errors.items()}})
    check(seen==expected,"complete solver inventory")
    for row in rows:
        old=next((x for x in rows if (x["problem"],x["order"],x["steps"])==(row["problem"],row["order"],row["steps"]//2)),None)
        if old:
            for metric in ["state_continuous","sensitivity_continuous"]:
                field=metric+"_max_abs_error";row[metric+"_observed_order"]=math.log2(old[field]/row[field]) if row[field]>0 and old[field]>0 else None
    return rows

def inverse_map(blocks,known,intervals,order,substeps):
    flat=[x for b in blocks for x in b["values"]];p=variables(flat);d=p[0]*p[0]+0.01;w=p[1]
    z=p[2:] if len(blocks)==3 else [p[0].const(x) for x in known];batch=len(z)//2;states=[z]
    for interval in intervals:
        # The production subdivision is one F64 division, then fixed repeated steps.
        u,v=rotation_polynomial(d,w,dec(interval/substeps),order)
        for _ in range(substeps):z=[u*z[i]-v*z[batch+i] for i in range(batch)]+[v*z[i]+u*z[batch+i] for i in range(batch)]
        states.append(z)
    return states

def objective(states,targets):
    return sum(((x if isinstance(x,Dual) else dec(x))-dec(t))**2
        for row,target in zip(states[1:],targets) for x,t in zip(row,target))/(2*len(targets[0])*len(targets))

def near(a,b,tolerance,label):check(abs(dec(a)-dec(b))<=dec(tolerance),label)

def assess_recovery(report,label):
    cfg=report["configuration"];substeps=cfg["integration_substeps"];order=cfg["order"];observations=report["observations"]
    check(observations["train"]["requested_times"]==TIMES,"fixed recovery observations")
    known=report["known_initial_state"];p=copy.deepcopy(report["initial_parameters"]);rate=cfg["learning_rate"]
    check(len(known)==6 and report["state_shape"]==[2,3],"fixed recovery state batch")
    fixed=[{"shape":[2,3],"values":known}]
    for name,times,start in [("train",TIMES,0.),("validation",[0.0625,0.21875,0.40625],0.),("forecast",[0.625,0.8125,1.],0.5)]:
        obs=observations[name];check(obs["requested_times"]==times and len(obs["targets"])==3,"fixed held-out observations")
        intervals=[t-previous for previous,t in zip([start]+times[:-1],times)];points=[start]
        for h in intervals:points.append(points[-1]+h)
        check(obs["intervals"]==intervals,"fixed observation intervals: "+name)
        check(obs["realized_points"]==points and obs["clock_residuals"]==[a-b for a,b in zip(points[1:],times)],"observation clock witness: "+name)
        if substeps>1:
            integration=obs["integration"];fine=[h/substeps for h in intervals for _ in range(substeps)];fine_points=[start]
            for h in fine:fine_points.append(fine_points[-1]+h)
            selected=fine_points[::substeps]
            check(integration["substeps_per_observation"]==substeps and integration["observation_indices"]==[i*substeps for i in range(4)],"refined observation selection")
            check(integration["intervals"]==fine,"refined intervals")
            check(integration["observation_points"]==selected and integration["clock_residuals"]==[a-b for a,b in zip(selected[1:],times)],"refined observation clock: "+name)
        check(len(report["predictions"][name])==4,"observation endpoint prediction count")
        for t,target in zip(times,obs["targets"]):
            e=math.exp(-0.1*t);s,c=math.sin(t),math.cos(t)
            exact=[e*(c*known[i]-s*known[3+i]) for i in range(3)]+[e*(s*known[i]+c*known[3+i]) for i in range(3)]
            check(maximum_error(target,exact)<dec("2e-15"),"independent continuous data targets")
            fixed.append({"shape":[2,3],"values":target})
    check(suite.checks.gradient_digest(fixed)==report["fixed_data_sha256"],"independent fixed-data digest")
    samples={0,len(report["trace"])//2,len(report["trace"])-1};max_gradient_error=Decimal(0);max_prediction_error=Decimal(0)
    for index,point in enumerate(report["trace"]):
        gradient=point["gradient"];check(suite.checks.gradient_digest(gradient)==point["gradient_sha256"],"trace gradient identity")
        flat=[x for b in gradient for x in b["values"]];norm=math.hypot(*flat)
        check(point["gradient_l2"] is not None and abs(point["gradient_l2"]-norm)<=1e-14*norm,"stable finite trace norm")
        if index in samples:
            states=inverse_map(p,known,observations["train"]["intervals"],order,substeps)
            loss=objective([[v for v in row] for row in states],observations["train"]["targets"])
            near(point["data_half_mse"],loss.v,"2e-14","independent finite objective")
            error=maximum_error(flat,loss.g);max_gradient_error=max(max_gradient_error,error)
            check(error<dec("2e-12"),"independent finite gradient")
        check([x["shape"] for x in p]==[x["shape"] for x in gradient],"gradient block shapes")
        for block,g in zip(p,gradient):block["values"]=[x-rate*y for x,y in zip(block["values"],g["values"])]
    check(p==report["parameters"],"all recorded SGD transitions")
    initial=report["inferred_initial_state"];raw=report["physical_parameters"]["raw_damping"];d=raw*raw+0.01;w=report["physical_parameters"]["rotation_rate"]
    check(raw==p[0]["values"][0] and w==p[1]["values"][0],"physical scalar parameter witness")
    check(initial==(p[2]["values"] if cfg["learn_initial_state"] else known),"inferred initial state parameter witness")
    check(report["predictions"]["train"][0]==initial and report["predictions"]["validation"][0]==initial,"initial prediction witness")
    check(report["predictions"]["forecast"][0]==report["predictions"]["train"][-1],"forecast prefix witness")
    check(report["physical_parameters"]["damping"]==d,"physical damping transform")
    for name in ["train","validation","forecast"]:
        seed=report["predictions"]["train"][-1] if name=="forecast" else initial
        physical=p[:2]+([{"shape":[2,len(seed)//2],"values":seed}] if len(p)==3 else [])
        states=inverse_map(physical,seed,observations[name]["intervals"],order,substeps)
        for a,b in zip(report["predictions"][name],states):
            error=maximum_error(a,[x.v for x in b]);max_prediction_error=max(max_prediction_error,error)
            check(error<dec("3e-14"),"independent finite predictions")
        metric={"train":"training_final_half_mse","validation":"validation_final_half_mse","forecast":"forecast_final_half_mse"}[name]
        loss=objective(report["predictions"][name],observations[name]["targets"])
        near(report[metric],loss,dec("1e-30")+abs(loss)*dec("2e-12"),"reported loss from prediction witness")
    batch=len(known)//2;continuous_states=[initial]
    for t in TIMES:
        e=math.exp(-d*t);s,c=math.sin(w*t),math.cos(w*t)
        continuous_states.append([e*(c*initial[i]-s*initial[batch+i]) for i in range(batch)]+[e*(s*initial[i]+c*initial[batch+i]) for i in range(batch)])
    return {"id":label,"order":order,"integration_substeps":substeps,"learn_initial_state":cfg["learn_initial_state"],
        "updates":report["segment"]["completed_updates"],"segment_updates":len(report["trace"]),"raw_damping":raw,"damping":d,"rotation_rate":w,"damping_abs_error":abs(d-0.1),"rotation_abs_error":abs(w-1.),
        "initial_state_rmse":math.dist(initial,known)/math.sqrt(len(known)),"training_half_mse":report["training_final_half_mse"],
        "validation_half_mse":report["validation_final_half_mse"],"forecast_half_mse":report["forecast_final_half_mse"],
        "continuous_training_half_mse":float(objective(continuous_states,observations["train"]["targets"])),
        "last_gradient_l2":report["trace"][-1]["gradient_l2"],"training_seconds":report["training_seconds"],
        "independent_gradient_max_abs_error":float(max_gradient_error),"independent_prediction_max_abs_error":float(max_prediction_error)}

def conditioning(known):
    batch=len(known)//2;energy=sum(x*x for x in known);weights=[math.exp(-0.2*t) for t in TIMES]
    s0=sum(weights);s1=sum(w*t for w,t in zip(weights,TIMES));s2=sum(w*t*t for w,t in zip(weights,TIMES))
    known_h=energy*s2/(2*batch*len(TIMES));learned_h=energy*(s2-s1*s1/s0)/(2*batch*len(TIMES))
    return {"scope":"local continuous noiseless least-squares Hessian at truth in physical damping/rotation coordinates",
        "known_state_physical_eigenvalues":[known_h,known_h],"learned_state_profiled_physical_eigenvalues":[learned_h,learned_h],
        "physical_information_ratio":learned_h/known_h,"raw_damping_curvature_factor_at_truth":0.36,
        "raw_zero_damping_gradient":"identically zero because d=r^2+0.01",
        "global_rotation_alias_period_known_state":32*math.pi,"global_rotation_alias_period_learned_state":32*math.pi/3,
        "alias_scope":"continuous observation problem only; timestamps are 2/16,5/16,8/16; finite low-order solver can break these aliases spuriously"}

def validate_probe_runtime(runtime,limits):
    check(runtime["limits"]==limits,"probe runtime limits")
    check(runtime["exit_code"]==0 and runtime["budget_exceeded"] is None,"probe successful bounded exit")
    check(0<=runtime["seconds"]<=limits["seconds"] and 0<=runtime["wait4_peak_rss_kib"]<=limits["rss_mib"]*1024,"probe saved runtime bounds")

def validate_default_trace(before,after):
    check(len(before)==len(after),"baseline trace length")
    for a,b in zip(before,after):
        check({k:v for k,v in a.items() if k!="gradient_l2"}=={k:v for k,v in b.items() if k!="gradient_l2"},"baseline gradient/update trace")

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--output",type=pathlib.Path,required=True)
    parser.add_argument("--baseline-pilot",type=pathlib.Path,required=True);parser.add_argument("--inspect-only",action="store_true")
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    check(not subprocess.check_output(["git","status","--porcelain"],cwd=ROOT,text=True).strip(),"freeze a clean candidate")
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    catalog,_=suite.load_catalog(ROOT/"tools/higher-order-workloads.json");counts={"executed":0,"reused":0};receipts=[];reports={};executions={};probe_records=[]
    def invoke(label,argv,reject=None):
        case={"id":label,"program":"scientific","family":"f64-accuracy","argv":argv}
        if reject:case["expect"]={"reject":reject}
        ctx=suite.context(catalog,case,LIMITS);record,report,origin=suite.execute(case,ctx,out,catalog,args.inspect_only)
        counts[origin]+=1;receipts.append(record["receipt"]);reports[label]=report;executions[label]=record;return record,report
    def probe(task):
        case={"id":task,"program":"scientific","argv":[task]};ctx=suite.context(catalog,case,LIMITS)
        directory=out/"probes"/ctx["key"];rp=directory/"receipt.json";path=directory/"report.json";log=directory/"process.log"
        cmd=[ctx["identity"]["binary"]["path"],task,"--output",str(path)]
        if rp.exists():
            record=json.loads(rp.read_text());check(record["identity"]==ctx["identity"] and record["command"]==cmd,"probe identity")
            check(record["report_sha256"]==sha(path) and record["log_sha256"]==sha(log),"probe content identity");counts["reused"]+=1
        else:
            check(not args.inspect_only,"missing probe");directory.mkdir(parents=True,exist_ok=False)
            runtime=suite.bounded_process(cmd,log,LIMITS)
            check(runtime["exit_code"]==0 and runtime["budget_exceeded"] is None,"probe failed: "+log.read_text()[-3000:])
            record={"identity":ctx["identity"],"command":cmd,"runtime":runtime,"report_sha256":sha(path),"log_sha256":sha(log)}
            write(rp,record);counts["executed"]+=1
        validate_probe_runtime(record["runtime"],ctx["identity"]["limits"]);probe_records.append(record)
        report=json.loads(path.read_text());suite.checks.finite(report)
        check(report["producer"]["executable_sha256"]==ctx["identity"]["binary"]["sha256"] and report["producer"]["application_source_files"]==ctx["identity"]["application_sources"],"probe compiled identity")
        check(suite.context(catalog,case,LIMITS)["identity"]==ctx["identity"],"probe inputs changed")
        receipts.append(suite.artifact(rp));return report
    diagnostics=probe("diagnostics-verify");solver=assess_solver(probe("accuracy-probe"))
    base=["inverse-dynamics","--coefficient-engine","recurrence","--order","4","--batch","3","--seed","73",
        "--observation-times",",".join(map(str,TIMES)),"--iterations","2000","--learning-rate","1","--damping-raw","0.6","--rotation-rate","0.7"]
    change=suite.checks.replace_option;rows=[];fixed=None
    for learn in [False,True]:
        for name,r,w in [("positive",0.6,0.7),("negative",-0.6,0.7),("alternate",0.2,1.3)]:
            label=("learned" if learn else "known")+"-"+name;argv=change(change(base,"--damping-raw",r),"--rotation-rate",w)
            if learn:argv+=["--learn-initial-state"]
            _,report=invoke(label,argv);rows.append(assess_recovery(report,label))
            fixed=fixed or report["fixed_data_sha256"];check(report["fixed_data_sha256"]==fixed,"recovery data changed")
    for name,order,substeps,raw in [("known-p2",2,1,0.6),("known-p2-sub2",2,2,0.6),("known-p2-sub4",2,4,0.6),("known-p8",8,1,0.6),("known-raw-zero",4,1,0.)]:
        argv=change(change(base,"--order",order),"--damping-raw",raw)
        if substeps!=1:argv+=["--integration-substeps",str(substeps)]
        _,report=invoke(name,argv);check(report["fixed_data_sha256"]==fixed,"control observations changed");rows.append(assess_recovery(report,name))
    # Measured residual gradients justified these three continuations. Only the
    # update target changes; each run resumes its exact accepted checkpoint.
    for name,target in [("learned-positive",10000),("learned-alternate",10000),("known-p8",4000)]:
        record=executions[name];argv=record["identity"]["argv"]
        argv=change(argv,"--iterations",target)+["--resume",record["artifacts"]["checkpoint"]["path"]]
        label=name+"-continued";_,report=invoke(label,argv)
        check(report["fixed_data_sha256"]==fixed,"continuation observations changed");rows.append(assess_recovery(report,label))
    for mode in ["known","learned"]:
        positive,negative=reports[mode+"-positive"],reports[mode+"-negative"]
        check(positive["physical_parameters"]["damping"]==negative["physical_parameters"]["damping"] and
            positive["physical_parameters"]["raw_damping"]==-negative["physical_parameters"]["raw_damping"],"raw sign symmetry")
        check(positive["predictions"]==negative["predictions"],"physical sign-symmetric predictions")
    # Default refinement and stable diagnostics must preserve the old update path.
    _,parity=invoke("default-parity",change(base,"--iterations",100));old=json.loads(args.baseline_pilot.read_text())
    for key in ["initial_parameters","parameters","predictions","observations","physical_parameters","first_update_gradient"]:
        check(old[key]==parity[key],"baseline bit-preserving default: "+key)
    validate_default_trace(old["trace"],parity["trace"])
    replay=change(base,"--iterations",5)+["--learn-initial-state","--integration-substeps","2"]
    _,full=invoke("refined-full",replay);first,_=invoke("refined-first",change(replay,"--iterations",2))
    checkpoint=first["artifacts"]["checkpoint"]["path"]
    _,continued=invoke("refined-resume",replay+["--resume",checkpoint])
    for key in ["parameters","predictions","physical_parameters"]:check(full[key]==continued[key],"refined strict replay: "+key)
    invoke("reject-changed-substeps",change(replay,"--integration-substeps",4)+["--resume",checkpoint],"checkpoint numerical protocol/data/evaluation mismatch")
    for value in ["0","17","18446744073709551615"]:
        invoke("reject-substeps-"+value,change(replay,"--integration-substeps",value),"inverse refinement supports")
    invoke("reject-refined-length",change(change(replay,"--observation-times",",".join(str(i/32) for i in range(1,18))),"--integration-substeps",4),"inverse refinement supports")
    # Reader rejects altered subdivision settings independently of process hashes.
    case={"program":"scientific","argv":replay};payload=suite.checkpoint(pathlib.Path(first["artifacts"]["checkpoint"]["path"]))["payload"]
    for target in ["report","protocol"]:
        r=copy.deepcopy(reports["refined-first"]);p=copy.deepcopy(payload);case_first={"program":"scientific","argv":change(replay,"--iterations",2)}
        if target=="report":r["configuration"]["integration_substeps"]=4
        else:p["protocol"]["solver"]["integration_substeps"]=4
        try:suite.validate_settings(r,p,case_first)
        except AssertionError:pass
        else:raise AssertionError("reader accepted changed "+target+" subdivision")
    # Bind summary fields and trajectory origins to the verified parameter path.
    binding_mutations=[("raw_damping","physical scalar parameter witness"),("rotation_rate","physical scalar parameter witness"),
        ("learned_initial_state","inferred initial state parameter witness"),("known_initial_state","inferred initial state parameter witness"),
        ("train_origin","initial prediction witness"),("validation_origin","initial prediction witness"),("forecast_prefix","forecast prefix witness")]
    for target,reason in binding_mutations:
        r=copy.deepcopy(reports["known-positive" if target=="known_initial_state" else "learned-positive"])
        if target=="raw_damping":
            r["physical_parameters"]["raw_damping"]+=0.125;raw=r["physical_parameters"]["raw_damping"];r["physical_parameters"]["damping"]=raw*raw+0.01
        elif target=="rotation_rate":r["physical_parameters"]["rotation_rate"]+=0.25
        elif target.endswith("initial_state"):r["inferred_initial_state"][0]=math.nextafter(r["inferred_initial_state"][0],math.inf)
        else:
            split=target.split("_")[0];r["predictions"][split][0][0]=math.nextafter(r["predictions"][split][0][0],math.inf)
        try:assess_recovery(r,"mutation-"+target)
        except AssertionError as error:check(str(error)==reason,"wrong binding rejection: "+target)
        else:raise AssertionError("reader accepted changed "+target)
    grid_mutations=[]
    for split in ["train","validation","forecast"]:
        for field in ["intervals","realized_points","clock_residuals","integration.observation_points","integration.clock_residuals"]:
            r=copy.deepcopy(reports["known-p2-sub2" if field.startswith("integration.") else "known-positive"]);target=r["observations"][split]
            for key in field.split(".")[:-1]:target=target[key]
            key=field.split(".")[-1];target[key][0]=math.nextafter(target[key][0],math.inf)
            reason=("fixed observation intervals: " if field=="intervals" else "refined observation clock: " if field.startswith("integration.") else "observation clock witness: ")+split
            try:assess_recovery(r,"mutation-"+split+"."+field)
            except AssertionError as error:check(str(error)==reason,"wrong grid rejection: "+split+"."+field)
            else:raise AssertionError("reader accepted changed grid "+split+"."+field)
            grid_mutations.append(split+"."+field)
    runtime_mutations=[("exit_code",1,"probe successful bounded exit"),("budget_exceeded","wall time","probe successful bounded exit"),
        ("limits",{**LIMITS,"seconds":1},"probe runtime limits"),("seconds",31,"probe saved runtime bounds"),("wait4_peak_rss_kib",513*1024,"probe saved runtime bounds")]
    for field,value,reason in runtime_mutations:
        runtime=copy.deepcopy(probe_records[0]["runtime"]);runtime[field]=value
        try:validate_probe_runtime(runtime,LIMITS)
        except AssertionError as error:check(str(error)==reason,"wrong probe runtime rejection: "+field)
        else:raise AssertionError("reader accepted changed probe runtime "+field)
    try:validate_default_trace(old["trace"][:-1],parity["trace"])
    except AssertionError as error:check(str(error)=="baseline trace length","wrong truncated trace rejection")
    else:raise AssertionError("reader accepted truncated baseline trace")
    summary={"schema":"f64-accuracy-assessment-v1","candidate":head,"reader_sha256":sha(pathlib.Path(__file__)),"status":"passed",
        "counts":counts,"receipts":receipts,"baseline_pilot":{"path":str(args.baseline_pilot.resolve()),"sha256":sha(args.baseline_pilot)},
        "diagnostics":diagnostics,"solver":solver,"recovery":rows,"conditioning":conditioning(reports["known-positive"]["known_initial_state"]),
        "fixed_data_sha256":fixed,"limits":LIMITS,"oracle_precision_digits":80,"scope":"bounded noiseless F64 scientific workloads; local recovery only",
        "checks":{"default_parameter_and_gradient_parity":True,"fixed_observation_subdivision":True,"strict_refined_replay":True,"changed_subdivision_rejected":True,
            "physical_fields_bound":True,"fixed_grids_bound":True,"probe_runtime_rechecked":True,
            "reader_mutations_rejected":3+len(binding_mutations)+len(grid_mutations)+len(runtime_mutations),
            "physical_field_mutations_rejected":[target for target,_ in binding_mutations],"grid_mutations_rejected":grid_mutations,
            "probe_runtime_mutations_rejected":[field for field,_,_ in runtime_mutations],"truncated_baseline_trace_rejected":True}}
    path=out/("assessment-"+str(time.time_ns())+".json");write(path,summary)
    print(json.dumps({"report":str(path),"status":"passed","counts":counts,"solver_cases":len(solver),"recovery_cases":len(rows)},indent=2))

if __name__=="__main__":main()
