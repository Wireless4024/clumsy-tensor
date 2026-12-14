#!/usr/bin/env python3
"""Independent CPU F64 neural-dynamics learning/forecast assessment.

Native training uses four P4 Taylor steps through T=.2. Evaluation separates
that finite map from continuous learned-field RK4 and analytic damped rotation.
It never changes the training data, model, optimizer, precision or penalty.
"""
import argparse
import copy
import gc
import hashlib
import importlib.util
import json
import math
import pathlib
import struct
import subprocess
import time

import numpy as np

ROOT=pathlib.Path(__file__).resolve().parents[1]
EVIDENCE=ROOT/".codex/scratchpad/dynamics-application-20261023"
spec=importlib.util.spec_from_file_location("suite",ROOT/"tools/run-higher-order-workloads.py")
suite=importlib.util.module_from_spec(spec);spec.loader.exec_module(suite)
check=suite.check;sha=suite.sha;digest=suite.digest
BITS=lambda v:struct.unpack("<Q",struct.pack("<d",v))[0]
SALT={"training":0x747261696e,"validation":0x76616c,"test":0x74657374}
SHAPES=[[3,8],[8],[8,2],[2]]
H=.05;STEPS=4;ORDER=4
TIMES=[.2,.5,1.,2.];FIELD_TIMES=[0.,.1,.2,.5,1.]

class Random:
    def __init__(self,seed):self.state=seed
    def unit(self):
        mask=(1<<64)-1;self.state=(self.state+0x9e3779b97f4a7c15)&mask
        z=self.state;z=((z^(z>>30))*0xbf58476d1ce4e5b9)&mask
        z=((z^(z>>27))*0x94d049bb133111eb)&mask;z^=z>>31
        return (z>>11)/(1<<53)

def initial_bank(n,seed):
    rng=Random(seed)
    return np.asarray([2*rng.unit()-1 for _ in range(n*2)]).reshape(n,2)

def initial_parameters(seed):
    rng=Random(seed);blocks=[]
    for shape,fan in zip(SHAPES,[3,0,8,0]):
        scale=math.sqrt(3/fan) if fan else 0.
        blocks.append({"shape":shape,"values":[(2*rng.unit()-1)*scale for _ in range(math.prod(shape))]})
    return blocks

def arrays(blocks):
    check(len(blocks)==4 and [b["shape"] for b in blocks]==SHAPES,"four neural parameter blocks")
    out=[]
    for b in blocks:
        a=np.asarray(b["values"],dtype=np.float64)
        check(a.size==math.prod(b["shape"]) and np.isfinite(a).all(),"finite block/shape")
        out.append(a.reshape(b["shape"]))
    return out

def close(actual,expected,label,atol=3e-11,rtol=3e-11):
    a=np.asarray(actual);b=np.asarray(expected)
    check(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),label+" shape/finite")
    delta=float(np.max(np.abs(a-b))) if a.size else 0.
    check(np.all(np.abs(a-b)<=atol+rtol*np.abs(b)),label+" max="+str(delta))
    return delta

def true_states(z,t):
    c=math.cos(t);s=math.sin(t);factor=math.exp(-.1*t)
    return factor*(z@np.asarray([[c,s],[-s,c]]))

def observations(z,elapsed):
    return np.asarray([true_states(z,t) for t in elapsed])

def neural_rhs(p,t,z):
    w,b,v,c=p
    inp=np.concatenate([np.full((len(z),1),t,dtype=np.result_type(z,*p)),z],axis=1)
    return np.tanh(inp@w+b)@v+c

def true_rhs(z):return np.column_stack([-.1*z[:,0]-z[:,1],z[:,0]-.1*z[:,1]])

def neural_coefficients(p,z,t,order):
    w,b,v,c=p;dtype=np.result_type(z,*p)
    a=[np.asarray(z,dtype=dtype)];pre=[];hidden=[]
    for n in range(order):
        tt=t if n==0 else (1. if n==1 else 0.)
        x=np.concatenate((np.full((len(z),1),tt,dtype=dtype),a[n]),axis=1)
        pre.append(x@w+(b if n==0 else 0.))
        if n==0:hidden.append(np.tanh(pre[0]))
        else:
            term=np.zeros_like(pre[0])
            for j in range(n):
                slope=(1. if j==0 else 0.)-sum(hidden[l]*hidden[j-l] for l in range(j+1))
                term+=slope*(n-j)*pre[n-j]
            hidden.append(term/n)
        a.append((hidden[n]@v+(c if n==0 else 0.))/(n+1))
    return a

def taylor_trajectory(p,z,t0,h,steps,order,k):
    states=[z];derivatives=[];current=z
    for i in range(steps):
        a=neural_coefficients(p,current,t0+i*h,max(order,k))
        derivatives.append(math.factorial(k)*a[k])
        current=a[order]
        for coefficient in a[:order][::-1]:current=current*h+coefficient
        states.append(current)
    return np.asarray(states),np.asarray(derivatives)

def objective(p,z,target,order,k,weight,step_size=H,steps=STEPS):
    states,derivatives=taylor_trajectory(p,z,0.,step_size,steps,order,k)
    loss=.5*np.mean((states[1:]-target)**2)
    penalty=step_size*np.sum(derivatives*derivatives)/len(z)
    return np.asarray([loss,penalty,loss+weight*penalty]),states,derivatives

def objective_gradient(p,z,target,k,weight):
    grads=[]
    for block,a in enumerate(p):
        g=np.zeros(a.shape)
        for index in np.ndindex(a.shape):
            perturbed=[v.astype(np.complex128) for v in p]
            perturbed[block][index]+=1e-30j
            value=objective(perturbed,z,target,ORDER,k,weight)[0][2]
            g[index]=float(np.imag(value)/1e-30)
        grads.append(g)
    return grads

def rk4_forecasts(p,z,dt=.0025,max_t=2.):
    check(all(abs(round(t/dt)*dt-t)<2e-14 for t in TIMES),"RK4 exact evaluation grid")
    steps=int(round(max_t/dt));state=z.copy();out={}
    for i in range(steps):
        t=i*dt;k1=neural_rhs(p,t,state)
        k2=neural_rhs(p,t+.5*dt,state+.5*dt*k1)
        k3=neural_rhs(p,t+.5*dt,state+.5*dt*k2)
        k4=neural_rhs(p,t+dt,state+dt*k3)
        state=state+dt*(k1+2*k2+2*k3+k4)/6
        moment=round((i+1)*dt,12)
        if any(abs(moment-t)<1e-12 for t in TIMES):out[str(moment)]=state.copy()
    check(len(out)==len(TIMES),"all RK4 forecast horizons")
    return out

def relative_metric(pred,target):
    p=np.asarray(pred);r=np.asarray(target)
    den=float(np.sum(r*r));check(den>0.,"reference energy positive")
    err=p-r
    return {"relative_l2":math.sqrt(float(np.sum(err*err))/den),
            "rmse":math.sqrt(float(np.mean(err*err)))}

def forecast_metrics(p,z,k):
    cont=rk4_forecasts(p,z);finite,der=taylor_trajectory(p,z,0.,H,40,ORDER,k)
    out={};true={}
    for t in TIMES:
        key=str(t);target=true_states(z,t);true[key]=target
        finite_index=int(round(t/H));p4=finite[finite_index]
        out[key]={"continuous_learned":relative_metric(cont[key],target),
                  "finite_p4":relative_metric(p4,target),
                  "p4_vs_learned_rk4":relative_metric(p4,cont[key])}
    fields={}
    for t in FIELD_TIMES:
        state=true_states(z,t);learned=neural_rhs(p,t,state);fields[str(t)]=relative_metric(learned,true_rhs(state))
    return {"forecasts":out,"rhs_on_true_state":fields,
        "rk4_step":.0025,"fixed_p4_interval":.05,
        "scope":"RK4 of learned continuous vector field vs analytic continuous damped rotation; P4 finite map compared separately"}

def validate_protocol(report,seed,arm):
    cfg=report["configuration"];reg=report["regularizer"];grid=report["time_grid"]
    check(cfg["task"]=="NeuralDynamics" and cfg["seed"]==seed and cfg["width"]==8 and cfg["batch"]==32,"basic fixed config")
    check(cfg["order"]==ORDER and cfg["steps"]==STEPS and cfg["step_size"]==H and cfg["learning_rate"]==.01,"solver and optimizer fixed")
    check(cfg["coefficient_engine"]=="Recurrence" and cfg["regularization_order"]==arm["order"] and cfg["regularization_weight"]==arm["weight"],"arm settings")
    check(reg["order"]==arm["order"] and BITS(reg["weight"])==BITS(arm["weight"]) and reg["coefficient_order"]==ORDER,"regularizer coefficient scope")
    check(reg["norm"]=="sum of squared state components, mean over batch; no division by duration" and reg["coefficient_to_derivative"]=="K! * a[K]","penalty definition")
    check(grid["mode"]=="uniform-v1" and grid["observation_elapsed_times"]==[H,2*H,3*H,4*H] and grid["step_sizes"]==[H]*4,"fixed time grid")
    check(abs(grid["realized_terminal_time"]-.2)<1e-14,"physical endpoint .2")
    check(report["target"]=="two-dimensional damped rotation, damping 0.1 and angular speed 1; analytic observations","analytic target contract")
    sample_banks={}
    for name,salt in SALT.items():
        data=initial_bank(32,seed^salt)
        actual={"shape":[32,2],"values":report[name+"_samples"]}
        expected={"shape":[32,2],"values":data.reshape(-1).tolist()}
        check(suite.checks.gradient_digest([actual])==suite.checks.gradient_digest([expected]),"initial bank exact: "+name)
        sample_banks[name]=data
    train_target=observations(sample_banks["training"],[H,2*H,3*H,4*H])
    error=close(np.asarray(report["observations"]).reshape(STEPS,32,2),train_target,"analytic observation reference",2e-14,2e-14)
    if report["segment"]["start_updates"]==0:
        check(suite.checks.gradient_digest(report["initial_parameters"])==suite.checks.gradient_digest(initial_parameters(seed)),"initial parameters exact")
    proto=report["segment"]["fixed_experiment"]
    check(proto["task"]=="NeuralDynamics" and proto["model"]=="tanh-mlp-v1" and proto["optimizer"]=="fixed-sgd-v1","protocol architecture")
    check(proto["solver"]["order"]==ORDER and proto["solver"]["steps"]==STEPS and proto["solver"]["coefficient_engine"]=="Recurrence","protocol solver")
    check(proto["regularizer"]["order"]==arm["order"] and proto["regularizer"]["weight_bits"]==BITS(arm["weight"]),"protocol penalty")
    check(proto["fixed"]["generator"]=="damped-rotation-v1" and len(proto["fixed"]["samples_targets_sha256"])==64,"fixed samples/targets provenance")
    check(proto["fixed"]["time_grid"]["mode"]=="uniform-v1" and len(proto["fixed"]["time_grid"]["point_bits"])==5,"fixed solver clock")
    return sample_banks,error

def evaluate_native(report,banks,arm):
    p0=arrays(report["initial_parameters"]);pf=arrays(report["parameters"])
    residuals=[];obs_times=[H,2*H,3*H,4*H]
    for key,param,bank in [("validation_initial",p0,"validation"),("validation_final",pf,"validation"),("test_final",pf,"test")]:
        target=observations(banks[bank],obs_times)
        predicted,states,derivatives=objective(param,banks[bank],target,ORDER,arm["order"],arm["weight"])
        actual=report[key]
        for n,v in zip(["data_half_mse","trajectory_penalty","total"],predicted):
            residuals.append(close(actual[n],v,"native "+key+" "+n,atol=1e-13,rtol=1e-13))
        if key=="test_final":
            saved=np.asarray(report["test_predictions"]).reshape(5,32,2)
            d=np.asarray(report["test_total_derivatives"]).reshape(4,32,2)
            residuals.append(close(saved,states,"native test states",2e-12,2e-12))
            residuals.append(close(d,derivatives,"native test derivatives",2e-11,2e-11))
    return {"comparisons":len(residuals),"maximum_absolute_error":max(residuals),"individual_errors":residuals}

def validate_trace(report,banks,arm):
    p=arrays(report["initial_parameters"]);training=banks["training"]
    targets=observations(training,[H,2*H,3*H,4*H]);trace=report["trace"]
    start=report["segment"]["start_updates"]
    check(len(trace)==report["segment"]["executed_updates"],"trace segment count")
    selected={0,(len(trace)-1)//2,len(trace)-1};checks=[];gradient_checks=[];maximum_step_delta=0.
    for index,row in enumerate(trace):
        check(row["iteration"]==start+index+1,"absolute update index")
        check(row["gradient_sha256"]==suite.checks.gradient_digest(row["gradient"]),"every update's gradient hash")
        g=arrays(row["gradient"])
        close(row["gradient_l2"],math.sqrt(sum(float(np.sum(v*v)) for v in g)),"saved gradient norm",1e-12,1e-12)
        if index in selected:
            native=objective(p,training,targets,ORDER,arm["order"],arm["weight"])[0]
            checks.append(close([row[k] for k in ["data_half_mse","trajectory_penalty","total"]],native,
                                "selected trace objective",atol=1e-12,rtol=1e-12))
            indep=objective_gradient(p,training,targets,arm["order"],arm["weight"])
            for grad,ref in zip(g,indep):gradient_checks.append(close(grad,ref,"independent complex-step SGD gradient",atol=4e-10,rtol=3e-8))
        p=[x-.01*v for x,v in zip(p,g)]
    actual=arrays(report["parameters"])
    for a,b in zip(p,actual):maximum_step_delta=max(maximum_step_delta,close(a,b,"saved exact SGD replay",atol=2e-12,rtol=2e-12))
    check(report["first_update_gradient"]==trace[0]["gradient"],"first gradient witness exactly matches trace")
    return {"all_updates_gradient_bits_and_sgd_replayed":len(trace),"independent_objective_starts_mid_ends":len(checks),
        "independent_complex_gradient_blocks":len(gradient_checks),"complex_gradient_coordinates":len(selected)*50,
        "maximum_objective_difference":max(checks),"maximum_independent_gradient_difference":max(gradient_checks),
        "max_final_parameter_replay_difference":maximum_step_delta,
        "scope":"every update's saved gradient applied and hashed; independent gradients at first/mid/last of each segment, no claim of independent gradient for every step"}

def continuation(before,after):
    check(after["start_updates"]==before["updates"],"consecutive updates")
    check(after["initial_parameters_digest"]==before["final_parameters_digest"],"parameter continuation exact")
    check(after["fixed_protocol_sha256"]==before["fixed_protocol_sha256"],"unchanged fixed experiment")
    check(after["native_validation_initial"]==before["native_validation_final"],"validation metrics at checkpoint boundary")

def case_for(plan,seed,arm,updates,parent):
    argv=plan["base_argv"].copy()
    for flag,value in [("--seed",seed),("--regularization-order",arm["order"]),("--regularization-weight",arm["weight"]),("--iterations",updates)]:
        argv=suite.checks.replace_option(argv,flag,value)
    if parent is not None:argv+=['--resume',parent['checkpoint']['path']]
    return {"id":f"neural-learning-{arm['id']}-{seed}-{updates}","program":"scientific","family":"neural-learning","dataset":None,"argv":argv}

def assessment_row(report,record,case,origin,plan,arm,parent,extra_bank):
    seed=report["configuration"]["seed"]
    banks,reference_error=validate_protocol(report,seed,arm)
    native=evaluate_native(report,banks,arm)
    trace=validate_trace(report,banks,arm)
    parameters_final=arrays(report["parameters"])
    row={"case":case["id"],"seed":seed,"arm":arm["id"],"updates":report["segment"]["completed_updates"],
         "start_updates":report["segment"]["start_updates"],"origin":origin,
         "reference_max_observation_error":reference_error,
         "initial_parameters_digest":suite.checks.gradient_digest(report["initial_parameters"]),
         "final_parameters_digest":suite.checks.gradient_digest(report["parameters"]),
         "fixed_protocol_sha256":digest(report["segment"]["fixed_experiment"]),
         "native_validation_initial":report["validation_initial"],"native_validation_final":report["validation_final"],
         "native_qualification":native,"trace_qualification":trace,
         "test":forecast_metrics(parameters_final,banks["test"],arm["order"]),
         "common_bank":forecast_metrics(parameters_final,extra_bank,arm["order"]),
         "validation_fit":report["validation_final"],"test_fit":report["test_final"],
         "runtime":record["runtime"],"report":record["artifacts"]["report"],
         "checkpoint":record["artifacts"]["checkpoint"],"receipt":record["receipt"],
         "report_bytes":pathlib.Path(record["artifacts"]["report"]["path"]).stat().st_size}
    if parent is None:
        row["untrained_test"]=forecast_metrics(arrays(report["initial_parameters"]),banks["test"],arm["order"])
    if row["updates"]==plan["primary_endpoint_updates"]:
        row["stress_bank"]=forecast_metrics(parameters_final,extra_bank*1.5,arm["order"])
    return row

def describe(nums):
    check(len(nums)==3 and all(math.isfinite(x) for x in nums),"complete seed triple")
    return {"mean":math.fsum(nums)/3,"min":min(nums),"max":max(nums),"seed_values":nums}

def curves(rows,plan):
    result=[]
    for arm in plan["arms"]:
        for updates in plan["updates"]:
            batch=[r for r in rows if r["arm"]==arm["id"] and r["updates"]==updates]
            check(len(batch)==3,"full learning curve grid")
            result.append({"arm":arm["id"],"updates":updates,"primary":updates==plan["primary_endpoint_updates"],
                "test_finite_data_half_mse":describe([r["test_fit"]["data_half_mse"] for r in batch]),
                "test_trajectory_penalty":describe([r["test_fit"]["trajectory_penalty"] for r in batch]),
                "test_rk4_relative_l2_t02":describe([r["test"]["forecasts"]["0.2"]["continuous_learned"]["relative_l2"] for r in batch]),
                "test_rk4_relative_l2_t1":describe([r["test"]["forecasts"]["1.0"]["continuous_learned"]["relative_l2"] for r in batch]),
                "test_rk4_relative_l2_t2":describe([r["test"]["forecasts"]["2.0"]["continuous_learned"]["relative_l2"] for r in batch]),
                "rhs_relative_l2_t0":describe([r["test"]["rhs_on_true_state"]["0.0"]["relative_l2"] for r in batch]),
                "rhs_relative_l2_t1":describe([r["test"]["rhs_on_true_state"]["1.0"]["relative_l2"] for r in batch])})
    return result

def paired(rows,plan):
    result=[]
    for arm in ["k3","k4"]:
        for updates in plan["updates"]:
            paired=[]
            for seed in plan["seeds"]:
                control=next(r for r in rows if r["seed"]==seed and r["arm"]=="control" and r["updates"]==updates)
                item=next(r for r in rows if r["seed"]==seed and r["arm"]==arm and r["updates"]==updates)
                paired.append({"seed":seed,
                    "finite_data_difference":item["test_fit"]["data_half_mse"]-control["test_fit"]["data_half_mse"],
                    "rk4_t1_difference":item["test"]["forecasts"]["1.0"]["continuous_learned"]["relative_l2"]-control["test"]["forecasts"]["1.0"]["continuous_learned"]["relative_l2"],
                    "rk4_t2_difference":item["test"]["forecasts"]["2.0"]["continuous_learned"]["relative_l2"]-control["test"]["forecasts"]["2.0"]["continuous_learned"]["relative_l2"]})
            result.append({"arm":arm,"updates":updates,"primary":updates==plan["primary_endpoint_updates"],"per_seed":paired,
                "mean_delta_vs_unregularized":{key:math.fsum(r[key] for r in paired)/3 for key in ["finite_data_difference","rk4_t1_difference","rk4_t2_difference"]}})
    return result

def mutation_checks(sample,plan,protocol,anterior,posterior):
    arm=next(a for a in plan["arms"] if a["id"]=="k3");rejected=[]
    def reject(name,fn):
        try:fn()
        except (AssertionError,KeyError,IndexError,ValueError):rejected.append(name)
        else:raise AssertionError("reader accepted: "+name)
    sample_bank={name:initial_bank(32,sample["configuration"]["seed"]^salt) for name,salt in SALT.items()}
    altered=copy.deepcopy(sample);altered["regularizer"]["weight"]+=.01
    reject("altered penalty weight",lambda:validate_protocol(altered,sample["configuration"]["seed"],arm))
    altered=copy.deepcopy(sample);altered["time_grid"]["realized_terminal_time"]+=.1
    reject("altered physical horizon",lambda:validate_protocol(altered,sample["configuration"]["seed"],arm))
    altered=copy.deepcopy(sample);altered["training_samples"][0]+=.01
    reject("altered sample",lambda:validate_protocol(altered,sample["configuration"]["seed"],arm))
    altered=copy.deepcopy(sample);altered["test_predictions"][1][0]+=.1
    reject("altered prediction",lambda:evaluate_native(altered,sample_bank,arm))
    altered=copy.deepcopy(sample);altered["test_total_derivatives"][0][0]+=.1
    reject("altered high derivative",lambda:evaluate_native(altered,sample_bank,arm))
    altered=copy.deepcopy(sample);altered["trace"][0]["gradient"][0]["values"][0]+=.1
    reject("altered training gradient",lambda:validate_trace(altered,sample_bank,arm))
    altered=copy.deepcopy(sample);altered["trace"][0]["data_half_mse"]+=.1
    reject("altered trace objective",lambda:validate_trace(altered,sample_bank,arm))
    altered=copy.deepcopy(posterior);altered["initial_parameters_digest"]="altered"
    reject("bad continuation parameters",lambda:continuation(anterior,altered))
    altered=copy.deepcopy(posterior);altered["fixed_protocol_sha256"]="altered"
    reject("bad continuation protocol",lambda:continuation(anterior,altered))
    altered=copy.deepcopy(sample);altered["trace"].pop()
    reject("truncated trace",lambda:validate_trace(altered,sample_bank,arm))
    return rejected

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--inspect-only",action="store_true")
    parser.add_argument("--output",type=pathlib.Path,required=True);args=parser.parse_args();start=time.monotonic()
    check(not args.output.exists(),"assessment output must be new")
    check(not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip(),"clean committed reader")
    candidate=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    plan_path=EVIDENCE/'neural-learning-plan.json';plan=json.loads(plan_path.read_text());plan_id=suite.artifact(plan_path)
    check(plan['seeds']==[73,74,75] and plan['primary_endpoint_updates']==20000 and
          plan['updates']==[20,1000,5000,10000,15000,20000] and len(plan['arms'])==3,"original experiment grid")
    check(plan['forecast']['time_horizons']==TIMES and plan['forecast']['vector_field_times']==FIELD_TIMES,"fixed forecast clocks")
    check(sha(ROOT/'target/release/examples/scientific')==plan['binary_sha256'],"qualified app binary")
    check(suite.artifact(pathlib.Path(plan['archived_binary']['path']))==plan['archived_binary'],"archived app hash")
    for name,h in plan['application_sources'].items():
        path=str(suite.checks.source_path(name).relative_to(ROOT))
        check(hashlib.sha256(subprocess.check_output(['git','show',plan['source_candidate']+':'+path],cwd=ROOT)).hexdigest()==h,"frozen native source")
    catalog,_=suite.load_catalog(ROOT/'tools/higher-order-workloads.json')
    extra=initial_bank(plan['forecast']['additional_bank']['size'],plan['forecast']['additional_bank']['seed'])
    counts={"executed":0,"reused":0};total_time=0.;rows=[];sample=None;sample_protocol=None;before_sample=None;after_sample=None
    for seed in plan['seeds']:
        initial_digest=[];initial_banks=[]
        for arm in plan['arms']:
            parent=None
            for updates in plan['updates']:
                case=case_for(plan,seed,arm,updates,parent)
                ctx=suite.context(catalog,case,plan['limits'])
                check(ctx['identity']['binary']['sha256']==plan['binary_sha256'] and ctx['identity']['application_sources']==plan['application_sources'],"application input identity")
                if not (pathlib.Path(plan['execution_store'])/'objects'/ctx['key']/'receipt.json').exists():
                    check(total_time+plan['limits']['seconds']<=plan['total_fresh_process_seconds_budget'],"total runtime bound")
                record,report,origin=suite.execute(case,ctx,pathlib.Path(plan['execution_store']),catalog,args.inspect_only)
                counts[origin]+=1;total_time+=record['runtime']['seconds']
                row=assessment_row(report,record,case,origin,plan,arm,parent,extra)
                if parent is not None:continuation(parent,row)
                else:
                    initial_digest.append(row['initial_parameters_digest'])
                    initial_banks.append({name:report[name+'_samples'] for name in SALT})
                if seed==73 and arm['id']=='k3' and updates==20:
                    sample=copy.deepcopy(report);sample_protocol=copy.deepcopy(report['segment']['fixed_experiment']);before_sample=copy.deepcopy(row)
                if seed==73 and arm['id']=='k3' and updates==1000:after_sample=copy.deepcopy(row)
                if seed==73 and updates==20 and arm['id'] in ['k3','k4']:
                    old=json.loads(pathlib.Path(plan['old_graph_jvp_baselines'][str(arm['order'])]['report']['path']).read_text())
                    for key in ['validation_initial','validation_final','test_final']:
                        for item in ['data_half_mse','trajectory_penalty','total']:
                            close(report[key][item],old[key][item],"recurrence vs original graph-JVP",2e-12,2e-12)
                print(json.dumps({"case":case['id'],"origin":origin,
                    "test_fit":row['test_fit']['data_half_mse'],
                    "test_forecast_relative_t1":row['test']['forecasts']['1.0']['continuous_learned']['relative_l2'],
                    "test_forecast_relative_t2":row['test']['forecasts']['2.0']['continuous_learned']['relative_l2']}),flush=True)
                rows.append(row);parent=row
                del report;gc.collect()
        check(len(set(initial_digest))==1 and initial_banks[0]==initial_banks[1]==initial_banks[2],"matched initial conditions and data per seed")
    check(len(rows)==54 and sample is not None and after_sample is not None,"full learning grid")
    rejected=mutation_checks(sample,plan,sample_protocol,before_sample,after_sample)
    check(len(rejected)==10,"10 reader mutation rejects")
    curves_out=curves(rows,plan);paired_out=paired(rows,plan)
    check(total_time<=plan['total_fresh_process_seconds_budget'],"time budget")
    check(suite.artifact(plan_path)==plan_id,"unchanged plan")
    check(candidate==subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip() and not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip(),"reader frozen")
    for row in rows:del row['native_validation_initial'];del row['native_validation_final']
    report={"schema":"neural-dynamics-learning-assessment-v1","status":"passed","candidate":candidate,
         "application_source_candidate":plan['source_candidate'],"reader_sha256":sha(pathlib.Path(__file__)),
         "plan":plan_id,"binary":suite.artifact(ROOT/'target/release/examples/scientific'),
         "counts":counts,"inspect_only":args.inspect_only,"process_seconds":total_time,
         "assessment_seconds":time.monotonic()-start,"curves":curves_out,"paired_comparisons":paired_out,
         "mutation_rejections":rejected,"cases":rows,
         "maximum_native_difference":max(r['native_qualification']['maximum_absolute_error'] for r in rows),
         "maximum_gradient_difference":max(r['trace_qualification']['maximum_independent_gradient_difference'] for r in rows),
         "total_trace_updates_replayed":sum(r['trace_qualification']['all_updates_gradient_bits_and_sgd_replayed'] for r in rows),
         "independent_gradient_coordinates":sum(r['trace_qualification']['complex_gradient_coordinates'] for r in rows),
         "max_report_bytes":max(r['report_bytes'] for r in rows),
         "peak_wait4_rss_kib":max(r['runtime']['wait4_peak_rss_kib'] for r in rows),
         "qualifications":"Full native P4 and high derivatives checked on saved 32 test states; every reported SGD step replayed from saved gradients, first/mid/last gradients per segment checked independently. Continuous RK4 learned-field predictions compared with analytic rotation and separate finite P4 map; physical field error on true trajectories. RK4 h=.0025 is a numerical reference, not a certified exact flow. Train horizon .2, forecast T up to2; no automatic selection; three seeds and one fixed model/penalty rate, no population CI."}
    suite.checks.finite(report);suite.write(args.output,report)
    print(json.dumps({"status":"passed","counts":counts,"process_seconds":total_time,
        "primary":[x for x in curves_out if x['primary']],
        "paired_primary":[x for x in paired_out if x['primary']]}),flush=True)

if __name__=='__main__':main()
