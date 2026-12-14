#!/usr/bin/env python3
"""Bounded Taylor-Green learning assessment with independent explicit derivatives.

The neural field uses known viscosity 0.1. The application's scalar fit uses
the exact analytic field. Residual projection on a frozen learned field is a
separate diagnostic, not joint parameter recovery. All spatial-grid metrics
equally weight five fixed time slices; they are not continuous-time integrals.
"""
import argparse
import copy
import gc
import hashlib
import importlib.util
import json
import math
import pathlib
import subprocess
import time

import numpy as np

ROOT=pathlib.Path(__file__).resolve().parents[1]
EVIDENCE=ROOT/".codex/scratchpad/scientific-application-20261023"
spec=importlib.util.spec_from_file_location("workload_suite",ROOT/"tools/run-higher-order-workloads.py")
suite=importlib.util.module_from_spec(spec);spec.loader.exec_module(suite)
check=suite.check;sha=suite.sha;digest=suite.digest
CENTER=np.array([.5,math.pi,math.pi]);SCALE=np.array([2.,1/math.pi,1/math.pi])
TIMES=[0.,.25,.5,.75,1.];NU=.1
SHAPES=[[3,8],[8],[8,3],[3]]

def close(actual,expected,label,atol=2e-11,rtol=2e-11):
    a=np.asarray(actual);b=np.asarray(expected)
    check(a.shape==b.shape and np.all(np.isfinite(a)) and np.all(np.isfinite(b)),label+" shape/finite")
    error=float(np.max(np.abs(a-b))) if a.size else 0.
    check(np.all(np.abs(a-b)<=atol+rtol*np.abs(b)),label+": max error "+str(error))
    return error

def arrays(blocks):
    check(len(blocks)==4 and [b["shape"] for b in blocks]==SHAPES,"four 59-parameter model blocks")
    result=[]
    for b in blocks:
        check(len(b["values"])==math.prod(b["shape"]),"parameter count")
        a=np.array(b["values"],dtype=float).reshape(b["shape"])
        check(np.all(np.isfinite(a)),"finite parameters");result.append(a)
    return result

def blocks(arrays):
    return [{"shape":list(a.shape),"values":a.reshape(-1).tolist()} for a in arrays]

class Random:
    def __init__(self,seed):self.state=seed
    def unit(self):
        mask=(1<<64)-1;self.state=(self.state+0x9e3779b97f4a7c15)&mask
        z=self.state;z=((z^(z>>30))*0xbf58476d1ce4e5b9)&mask
        z=((z^(z>>27))*0x94d049bb133111eb)&mask;z^=z>>31
        return (z>>11)/(1<<53)

def initial_parameters(seed):
    rng=Random(seed);result=[]
    for shape,fan in zip(SHAPES,[3,0,8,0]):
        scale=math.sqrt(3/fan) if fan else 0.
        result.append({"shape":shape,"values":[(2*rng.unit()-1)*scale for _ in range(math.prod(shape))]})
    return result

def sample_points(n,seed,initial_boundary):
    rng=Random(seed);rows=[]
    for i in range(n):
        q=[rng.unit(),math.tau*rng.unit(),math.tau*rng.unit()]
        if initial_boundary:
            if i%4==0:q[0]=0.
            elif i%4==1:q[1]=0. if i%8==1 else math.tau
            elif i%4==2:q[2]=0. if i%8==2 else math.tau
        rows.append(q)
    return np.array(rows)

def neural(p,q):
    w,b,v,c=p;h=np.tanh(((q-CENTER)*SCALE)@w+b);d=1-h*h
    first=[(d*(SCALE[i]*w[i]))@v for i in range(3)]
    second=[((-2*h*d)*(SCALE[i]*w[i])**2)@v for i in [1,2]]
    return {"value":h@v+c,"dt":first[0],"dx":first[1],"dy":first[2],"dxx":second[0],"dyy":second[1]}

def reference(q):
    t,x,y=q.T;e=np.exp(-2*NU*t);u=-np.cos(x)*np.sin(y)*e;v=np.sin(x)*np.cos(y)*e
    p=-.25*(np.cos(2*x)+np.cos(2*y))*e*e
    return {"value":np.column_stack([u,v,p]),"dt":np.column_stack([-2*NU*u,-2*NU*v,-4*NU*p]),
        "dx":np.column_stack([np.sin(x)*np.sin(y)*e,np.cos(x)*np.cos(y)*e,.5*np.sin(2*x)*e*e]),
        "dy":np.column_stack([-np.cos(x)*np.cos(y)*e,-np.sin(x)*np.sin(y)*e,.5*np.sin(2*y)*e*e]),
        "dxx":np.column_stack([-u,-v,np.cos(2*x)*e*e]),
        "dyy":np.column_stack([-u,-v,np.cos(2*y)*e*e])}

def physical_parts(j):
    u=j["value"][:,0:1];v=j["value"][:,1:2]
    a=j["dt"][:,:2]+u*j["dx"][:,:2]+v*j["dy"][:,:2]+np.column_stack([j["dx"][:,2],j["dy"][:,2]])
    lap=j["dxx"][:,:2]+j["dyy"][:,:2]
    div=j["dx"][:,0]+j["dy"][:,1]
    return a,lap,div

def residual_summary(j,nu=NU):
    a,lap,div=physical_parts(j);r=a-nu*lap
    mse=np.mean(r*r,axis=0);dm=float(np.mean(div*div))
    return {"momentum_u_mse":float(mse[0]),"momentum_v_mse":float(mse[1]),"divergence_mse":dm}

def native_metrics(p,q):
    j=neural(p,q);err=j["value"]-reference(q)["value"]
    return {"field_mse":float(np.mean(err*err)),"velocity_mse":float(np.mean(err[:,:2]**2)),
        "pressure_mse":float(np.mean(err[:,2]**2)),"residual":residual_summary(j),
        "prediction_witness":j["value"].reshape(-1).tolist()}

def objective(p,q):
    j=neural(p,q);err=j["value"]-reference(q)["value"];a,lap,div=physical_parts(j);r=a-NU*lap
    return float(np.mean(err*err)+.05*np.mean(np.sum(r*r,axis=1)+div*div))

def validate_fields(report,seed,n,expected_protocol):
    check(report["reference_viscosity"]==NU and report["physics_weight"]==.1,"physical constants")
    check(report["pressure_gauge"]=="analytic pressure observations fix the Taylor-Green gauge","absolute pressure gauge")
    check(report["viscosity_scope"]=="known field fixed at nu=0.1; fit residual coefficient only; separate from neural field fit","known-field scope")
    expected_norm={"center_txy":CENTER.tolist(),"scale_txy":SCALE.tolist(),"formula":"(physical-center)*scale"}
    check(report["normalization"]==expected_norm,"physical normalization")
    samples={}
    for name,salt,boundary in [("training",0x747261696e,True),("validation",0x76616c,False),("test",0x74657374,False)]:
        q=sample_points(n,seed^salt,boundary)
        actual={"shape":[n,3],"values":report[name+"_samples"]};expected={"shape":[n,3],"values":q.reshape(-1).tolist()}
        check(suite.checks.gradient_digest([actual])==suite.checks.gradient_digest([expected]),"prescribed "+name+" sample words")
        samples[name]=q
    protocol=report["segment"]["fixed_experiment"]
    check(protocol==expected_protocol,"reported/checkpoint fixed-data protocol")
    check(protocol["task"]=="NavierStokes" and protocol["model"]=="tanh-mlp-v1" and protocol["optimizer"]=="fixed-sgd-v1","prescribed field model/optimizer")
    fixed=protocol["fixed"];data_hash=fixed.get("samples_targets_sha256")
    check(isinstance(data_hash,str) and len(data_hash)==64 and all(c in "0123456789abcdef" for c in data_hash),"native target-word digest")
    check(fixed=={"generator":"taylor-green-v1","samples_targets_sha256":data_hash,
        "normalization_sha256":digest(expected_norm),"viscosity_fit":"known field, rate=0.1; state slot 4"},"fixed generator/normalization/scope")
    # Exact sample/initialization words are reconstructed. Native target words
    # are receipt/checkpoint provenance: its transcendental implementation
    # differs from Python libm. Independent references use numerical tolerances.
    if report["segment"]["start_updates"]==0:
        check(suite.checks.gradient_digest(report["initial_parameters"])==suite.checks.gradient_digest(initial_parameters(seed)),"prescribed initialization words")
        check(report["viscosity_initial"]==.2,"prescribed initial known-field viscosity")
    return samples

def validate_native(report,samples):
    errors={}
    for name,parameter,split in [("validation_initial","initial_parameters","validation"),("validation_final","parameters","validation"),("test_final","parameters","test")]:
        independent=native_metrics(arrays(report[parameter]),samples[split]);actual=report[name]
        for key in ["field_mse","velocity_mse","pressure_mse","prediction_witness"]:
            errors[name+"."+key]=close(actual[key],independent[key],"native "+name+"."+key)
        for key,value in independent["residual"].items():
            errors[name+"."+key]=close(actual["residual"][key],value,"native "+name+"."+key)
    return {"comparisons":len(errors),"max_absolute_error":max(errors.values()),"errors":errors,
        "scope":"every saved field prediction and scalar residual metric; Rust per-point derivative arrays are not in these reports"}

def validate_gradient(report,q):
    p=arrays(report["initial_parameters"]);g=arrays(report["first_update_gradient"])
    close(report["trace"][0]["loss"],objective(p,q),"initial full objective")
    errors=[];refinement=[]
    # All 59 coordinates, two central-difference scales; no tensor AD is used.
    for a,gradient in zip(p,g):
        for index in np.ndindex(a.shape):
            old=a[index];h=1e-5*max(1.,abs(old));fd=[]
            for step in [h,h/2]:
                a[index]=old+step;plus=objective(p,q)
                a[index]=old-step;minus=objective(p,q);a[index]=old
                fd.append((plus-minus)/(2*step))
            errors.append(close(float(gradient[index]),fd[1],"first-update gradient",atol=3e-8,rtol=3e-7))
            refinement.append(abs(fd[0]-fd[1]))
    return {"coordinates":len(errors),"steps":"1e-5*max(1,abs(parameter)) and half","max_absolute_error":max(errors),
        "max_step_refinement_difference":max(refinement),"gradient_l2":float(np.linalg.norm(np.concatenate([a.reshape(-1) for a in g]))),
        "scope":"first update of each continued segment; intermediate neural SGD steps have receipt/hash checks, not independent replay"}

def validate_viscosity(report,q):
    known=reference(q)["value"];moment=float(np.mean(np.sum(known[:,:2]**2,axis=1)))
    nu=report["viscosity_initial"];start=report["segment"]["start_updates"];end=report["segment"]["completed_updates"]
    check(len(report["viscosity_trace"])==end-start,"known-field viscosity trace count")
    errors={"nu":0.,"loss":0.,"gradient":0.,"update":0.}
    predicted=nu;actual_previous=nu
    for i,row in enumerate(report["viscosity_trace"],start+1):
        check(row["iteration"]==i,"absolute viscosity iteration")
        errors["nu"]=max(errors["nu"],close(row["nu"],predicted,"known-field recurrence",atol=3e-14,rtol=3e-13))
        if i==start+1:check(row["nu"]==nu,"viscosity trace initial state")
        else:errors["update"]=max(errors["update"],close(row["nu"],actual_previous,"scalar SGD update",atol=3e-16,rtol=3e-15))
        e=row["nu"]-NU
        errors["loss"]=max(errors["loss"],close(row["loss"],2*moment*e*e,"known-field scalar loss",atol=3e-14,rtol=3e-13))
        errors["gradient"]=max(errors["gradient"],close(row["gradient"],4*moment*e,"known-field scalar gradient",atol=3e-14,rtol=3e-13))
        actual_previous=row["nu"]-.1*row["gradient"];predicted=NU+(1-.4*moment)*(predicted-NU)
    errors["nu"]=max(errors["nu"],close(report["viscosity_final"],predicted,"final known-field recurrence",atol=3e-14,rtol=3e-13))
    errors["update"]=max(errors["update"],close(report["viscosity_final"],actual_previous,"final scalar SGD update",atol=3e-16,rtol=3e-15))
    return {"scope":"coefficient-only fit with exact analytic field","moment_mean_velocity_squared":moment,"contraction_factor":1-.4*moment,
        "initial":nu,"final":report["viscosity_final"],"absolute_error":abs(report["viscosity_final"]-NU),"independent_max_errors":errors}

def error_metrics(actual,expected):
    error=actual-expected;energy=float(np.mean(np.sum(expected*expected,axis=-1)))
    mse=float(np.mean(error*error))
    check(energy>0,"positive reference energy")
    return {"rmse":math.sqrt(mse),"relative_l2":math.sqrt(float(np.mean(np.sum(error*error,axis=-1)))/energy)}

def coefficient(j):
    a,lap,div=physical_parts(j);den=float(np.sum(lap*lap));num=float(np.sum(a*lap))
    energy=den/len(a);true=float(np.mean(np.sum((a-NU*lap)**2,axis=1)))
    # Absolute diagnostic threshold relative to the dimensionless reference's O(1) Laplacian energy.
    threshold=1e-12;available=energy>threshold
    value=num/den if available else None;positive=max(0.,value) if available else None
    return {"scope":"residual-optimal coefficient of a frozen field trained with known nu=0.1; not joint recovery",
        "available":available,"mean_laplacian_vector_energy":energy,"minimum_energy_threshold":threshold,"numerator":num,"denominator":den,
        "unconstrained":value,"nonnegative":positive,"absolute_error":abs(value-NU) if available else None,
        "momentum_vector_mse_at_reference":true,
        "momentum_vector_mse_at_unconstrained":float(np.mean(np.sum((a-value*lap)**2,axis=1))) if available else None,
        "momentum_vector_mse_at_nonnegative":float(np.mean(np.sum((a-positive*lap)**2,axis=1))) if available else None}

def field_assessment(p,q):
    j=neural(p,q);ref=reference(q);r=residual_summary(j)
    result={"points":len(q),"field_mse":float(np.mean((j["value"]-ref["value"])**2)),
        "velocity":error_metrics(j["value"][:,:2],ref["value"][:,:2]),
        "components":{name:error_metrics(j["value"][:,k:k+1],ref["value"][:,k:k+1]) for k,name in enumerate(["u","v","p"])},
        "derivatives":{},"residual_mse":r,"residual_rms":{k.removesuffix("_mse"):math.sqrt(v) for k,v in r.items()},
        "physics_loss":.5*sum(r.values()),"frozen_field_viscosity":coefficient(j)}
    for key in ["dt","dx","dy"]:
        result["derivatives"][key]={name:error_metrics(j[key][:,k:k+1],ref[key][:,k:k+1]) for k,name in enumerate(["u","v","p"])}
    result["derivatives"]["velocity_laplacian"]=error_metrics((j["dxx"]+j["dyy"])[:,:2],(ref["dxx"]+ref["dyy"])[:,:2])
    result["objective"]=result["field_mse"]+.1*result["physics_loss"]
    result["pressure_mean_error"]=float(np.mean(j["value"][:,2]-ref["value"][:,2]))
    return result

def grid(side):
    xy=(np.arange(side)+.5)*(math.tau/side)
    return np.array(np.meshgrid(TIMES,xy,xy,indexing="ij")).reshape(3,-1).T

def grid_assessment(p,side):
    q=grid(side);result=field_assessment(p,q);result["spatial_side"]=side;result["times"]=TIMES
    predicted=neural(p,q)["value"].reshape(len(TIMES),side*side,3)
    truth=reference(q)["value"].reshape(len(TIMES),side*side,3)
    result["per_time"]=[{"time":t,"velocity":error_metrics(a[:,:2],b[:,:2]),"pressure":error_metrics(a[:,2:3],b[:,2:3]),
        "pressure_mean_error":float(np.mean(a[:,2]-b[:,2]))} for t,a,b in zip(TIMES,predicted,truth)]
    transverse=(np.arange(side)+.5)*(math.tau/side);faces={}
    for axis in [1,2]:
        other=3-axis;q0=np.zeros((len(TIMES)*side,3));q0[:,0]=np.repeat(TIMES,side);q0[:,other]=np.tile(transverse,len(TIMES))
        q1=q0.copy();q1[:,axis]=math.tau;difference=neural(p,q1)["value"]-neural(p,q0)["value"]
        faces["x" if axis==1 else "y"]={"component_rms":dict(zip(["u","v","p"],np.sqrt(np.mean(difference*difference,axis=0)).tolist())),
            "max_absolute":float(np.max(np.abs(difference)))}
    result["periodic_face_value_mismatch"]=faces
    return result

def continuation(parent,child):
    check(child["start_updates"]==parent["updates"],"continuation update count")
    check(child["initial_parameters_sha256"]==parent["final_parameters_sha256"],"continuation parameter identity")
    check(child["known_field_viscosity"]["initial"]==parent["known_field_viscosity"]["final"],"continuation viscosity")
    check(child["fixed_protocol_sha256"]==parent["fixed_protocol_sha256"],"continuation fixed protocol")
    check(child["native_validation_initial"]==parent["native_validation_final"],"continuation validation identity")

def case_for(plan,seed,n,updates,parent):
    argv=plan["base_argv"].copy()
    for flag,value in [("--seed",seed),("--batch",n),("--iterations",updates)]:argv=suite.checks.replace_option(argv,flag,value)
    if parent is not None:argv+=["--resume",parent["checkpoint"]["path"]]
    return {"id":f"taylor-green-learning-{seed}-{n}-{updates}","program":"scientific","family":"taylor-green-learning","dataset":None,"argv":argv}

def summarize(report,record,case,origin,plan):
    cfg=report["configuration"];seed=cfg["seed"];n=cfg["batch"]
    protocol=suite.checkpoint(pathlib.Path(record["artifacts"]["checkpoint"]["path"]))["payload"]["protocol"]
    samples=validate_fields(report,seed,n,protocol)
    p=arrays(report["parameters"]);start=report["segment"]["start_updates"];end=report["segment"]["completed_updates"]
    row={"id":case["id"],"seed":seed,"training_points":n,"start_updates":start,"updates":end,"origin":origin,
        "initial_parameters_sha256":suite.checks.gradient_digest(report["initial_parameters"]),
        "final_parameters_sha256":suite.checks.gradient_digest(report["parameters"]),
        "fixed_protocol_sha256":digest(report["segment"]["fixed_experiment"]),
        "native_validation_initial":report["validation_initial"],"native_validation_final":report["validation_final"],
        "independent_native_checks":validate_native(report,samples),"first_gradient_checks":validate_gradient(report,samples["training"]),
        "known_field_viscosity":validate_viscosity(report,samples["validation"]),
        "training_final":field_assessment(p,samples["training"]),"curve_grid":grid_assessment(p,32),
        "trace_first_loss":report["trace"][0]["loss"],"trace_last_preupdate_loss":report["trace"][-1]["loss"],
        "neural_training_seconds":report["training_seconds"],"runtime":record["runtime"],"receipt":record["receipt"],
        "checkpoint":record["artifacts"]["checkpoint"],"report":record["artifacts"]["report"],
        "report_bytes":pathlib.Path(record["artifacts"]["report"]["path"]).stat().st_size,
        "log_bytes":pathlib.Path(record["artifacts"]["log"]["path"]).stat().st_size}
    if start==0:row["untrained_curve_grid"]=grid_assessment(arrays(report["initial_parameters"]),32)
    if end==plan["primary_endpoint_updates"]:
        row["primary_grid"]=grid_assessment(p,64)
        row["spatial_grid_sensitivity"]={key:row["primary_grid"][key]-row["curve_grid"][key] for key in ["field_mse","physics_loss"]}
        for key in ["velocity","pressure"]:
            def value(g):return g["velocity"]["relative_l2"] if key=="velocity" else g["components"]["p"]["relative_l2"]
            row["spatial_grid_sensitivity"][key+"_relative_l2_change"]=value(row["primary_grid"])-value(row["curve_grid"])
    return row

def descriptive(values):
    check(values and all(math.isfinite(v) for v in values),"finite descriptive seed values")
    return {"mean":math.fsum(values)/len(values),"minimum":min(values),"maximum":max(values),"count":len(values)}

def curves(rows):
    result=[]
    for n in [32,256]:
        for updates in sorted({r["updates"] for r in rows if r["training_points"]==n}):
            selected=[r for r in rows if r["training_points"]==n and r["updates"]==updates]
            check(len(selected)==3,"three seed results")
            primary=updates==50000;key="primary_grid" if primary else "curve_grid"
            result.append({"training_points":n,"updates":updates,"primary":primary,"spatial_side":64 if primary else 32,
                "field_mse":descriptive([r[key]["field_mse"] for r in selected]),
                "velocity_relative_l2":descriptive([r[key]["velocity"]["relative_l2"] for r in selected]),
                "pressure_relative_l2":descriptive([r[key]["components"]["p"]["relative_l2"] for r in selected]),
                "divergence_rms":descriptive([r[key]["residual_rms"]["divergence"] for r in selected]),
                "momentum_vector_rms":descriptive([math.sqrt(r[key]["residual_mse"]["momentum_u_mse"]+r[key]["residual_mse"]["momentum_v_mse"]) for r in selected]),
                "training_field_mse":descriptive([r["training_final"]["field_mse"] for r in selected]),
                "training_objective":descriptive([r["training_final"]["objective"] for r in selected]),
                "frozen_field_nu":descriptive([r[key]["frozen_field_viscosity"]["unconstrained"] for r in selected]) if all(r[key]["frozen_field_viscosity"]["available"] for r in selected) else None})
    return result

def mutation_checks(report,parent,child,protocol):
    rejected=[]
    def expect(name,operation):
        try:operation()
        except AssertionError:rejected.append(name)
        else:raise AssertionError("mutation accepted: "+name)
    seed=report["configuration"]["seed"];n=report["configuration"]["batch"];samples=validate_fields(report,seed,n,protocol)
    bad=copy.deepcopy(report);bad["test_samples"][0]+=.01
    expect("changed physical sample",lambda:validate_fields(bad,seed,n,protocol))
    bad=copy.deepcopy(report);bad["reference_viscosity"]=.2
    expect("changed physical viscosity",lambda:validate_fields(bad,seed,n,protocol))
    bad=copy.deepcopy(report);bad["normalization"]["scale_txy"][0]=1.
    expect("changed physical normalization",lambda:validate_fields(bad,seed,n,protocol))
    bad=copy.deepcopy(report);bad["segment"]["fixed_experiment"]["fixed"]["samples_targets_sha256"]="changed"
    expect("sample/target protocol mismatch",lambda:validate_fields(bad,seed,n,protocol))
    bad=copy.deepcopy(report);bad["test_final"]["prediction_witness"][0]+=.01
    expect("changed prediction witness",lambda:validate_native(bad,samples))
    bad=copy.deepcopy(report);bad["test_final"]["residual"]["momentum_u_mse"]+=.01
    expect("changed residual metric",lambda:validate_native(bad,samples))
    bad=copy.deepcopy(report);bad["viscosity_trace"][1]["nu"]+=.01
    expect("changed scalar viscosity transition",lambda:validate_viscosity(bad,samples["validation"]))
    bad=copy.deepcopy(report);bad["first_update_gradient"][0]["values"][0]+=.01
    expect("changed first gradient",lambda:validate_gradient(bad,samples["training"]))
    bad=copy.deepcopy(child);bad["initial_parameters_sha256"]="changed"
    expect("discontinuous checkpoint parameters",lambda:continuation(parent,bad))
    bad=copy.deepcopy(report);bad["viscosity_trace"].pop()
    expect("truncated scalar trace",lambda:validate_viscosity(bad,samples["validation"]))
    return rejected

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect-only",action="store_true")
    parser.add_argument("--output",type=pathlib.Path,required=True)
    args=parser.parse_args();started=time.monotonic()
    check(not args.output.exists(),"assessment output already exists")
    check(not subprocess.check_output(["git","status","--porcelain"],cwd=ROOT,text=True).strip(),"freeze a clean candidate before running")
    candidate=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    plan_path=EVIDENCE/"taylor-green-learning-plan.json";raw=plan_path.read_bytes();plan=json.loads(raw)
    plan_id={"path":str(plan_path),"sha256":hashlib.sha256(raw).hexdigest()}
    check(plan["seeds"]==[73,74,75] and plan["training_points"]==[32,256],"prescribed seeds/sample counts")
    check(plan["updates"]=={"32":[20,1000,10000,50000],"256":[1000,10000,50000]} and plan["primary_endpoint_updates"]==50000,"prescribed endpoint/grid")
    check(plan["evaluation"]["times"]==TIMES and plan["evaluation"]["curve_spatial_side"]==32 and plan["evaluation"]["primary_spatial_side"]==64,"prescribed evaluation")
    check(suite.option(plan["base_argv"],"--width")=="8" and suite.option(plan["base_argv"],"--learning-rate")=="0.01","prescribed model/rate")
    check(np.__version__==plan["numpy_version"],"NumPy version")
    for item in [plan["historical_report"],plan["historical_receipt"],plan["archived_binary"]]:
        check(suite.artifact(pathlib.Path(item["path"]))==item,"pinned historical artifact")
    historical=json.loads(pathlib.Path(plan["historical_receipt"]["path"]).read_text())
    check(historical["result_sha256"]==plan["historical_report"]["sha256"],"historical report/receipt binding")
    check(plan["archived_binary"]["sha256"]==plan["binary_sha256"],"qualified binary")
    for name,h in plan["application_sources"].items():
        contents=subprocess.check_output(["git","show",plan["source_candidate"]+":"+str(suite.checks.source_path(name).relative_to(ROOT))],cwd=ROOT)
        check(hashlib.sha256(contents).hexdigest()==h,"frozen application source "+name)
    catalog,_=suite.load_catalog(ROOT/"tools/higher-order-workloads.json")
    rows=[];counts={"executed":0,"reused":0};fresh=0.;all_seconds=0.;sample=None;sample_protocol=None;parity=None
    for seed in plan["seeds"]:
        initial_ids=[];first_training=[]
        for n in plan["training_points"]:
            parent=None
            for updates in plan["updates"][str(n)]:
                case=case_for(plan,seed,n,updates,parent);ctx=suite.context(catalog,case,plan["limits"]);out=pathlib.Path(plan["execution_store"])
                check(ctx["identity"]["binary"]["sha256"]==plan["binary_sha256"] and ctx["identity"]["application_sources"]==plan["application_sources"],"application identity")
                if not (out/"objects"/ctx["key"]/"receipt.json").exists():
                    check(all_seconds+plan["limits"]["seconds"]<=plan["fresh_process_budget_seconds"],"remaining total process budget")
                record,report,origin=suite.execute(case,ctx,out,catalog,args.inspect_only);counts[origin]+=1
                all_seconds+=record["runtime"]["seconds"]
                if origin=="executed":fresh+=record["runtime"]["seconds"]
                row=summarize(report,record,case,origin,plan)
                if parent is not None:continuation(parent,row)
                else:
                    initial_ids.append(row["initial_parameters_sha256"]);first_training.append(report["training_samples"][:32*3])
                if seed==73 and n==32 and updates==20:
                    suite.checks.baseline_subset(json.loads(pathlib.Path(plan["historical_report"]["path"]).read_text()),report)
                    parity="passed exact numerical subset";sample=copy.deepcopy(report)
                    sample_protocol=suite.checkpoint(pathlib.Path(record["artifacts"]["checkpoint"]["path"]))["payload"]["protocol"]
                rows.append(row);parent=row
                print(json.dumps({"case":case["id"],"origin":origin,"seconds":record["runtime"]["seconds"],
                    "grid_velocity_relative_l2":row["curve_grid"]["velocity"]["relative_l2"],"grid_pressure_relative_l2":row["curve_grid"]["components"]["p"]["relative_l2"]}),flush=True)
                del report;gc.collect()
            del parent
        check(initial_ids[0]==initial_ids[1] and first_training[0]==first_training[1],"paired initial weights/nested training prefix")
    check(len(rows)==21 and parity is not None,"complete assessment grid")
    rejects=mutation_checks(sample,rows[0],rows[1],sample_protocol);check(len(rejects)==10,"reader mutation coverage")
    ref=reference(grid(64));ref_residual=residual_summary(ref);ref_coefficient=coefficient(ref)
    check(max(ref_residual.values())<1e-28,"analytic PDE reference")
    close(ref_coefficient["unconstrained"],NU,"analytic viscosity projection",atol=3e-15,rtol=3e-15)
    zero={k:np.zeros_like(v) for k,v in ref.items()}
    check(not coefficient(zero)["available"],"constant-field coefficient must be unidentified")
    check(all_seconds<=plan["fresh_process_budget_seconds"],"total application process budget")
    check(candidate==subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip() and
        not subprocess.check_output(["git","status","--porcelain"],cwd=ROOT,text=True).strip(),"candidate changed during assessment")
    check(suite.artifact(plan_path)==plan_id,"plan changed during assessment")
    for row in rows:
        del row["native_validation_initial"];del row["native_validation_final"]
    result={"schema":"taylor-green-learning-assessment-v1","status":"passed","candidate":candidate,"plan":plan_id,
        "reader_sha256":sha(pathlib.Path(__file__)),"suite_sha256":sha(ROOT/"tools/run-higher-order-workloads.py"),
        "checkpoint_reader_sha256":sha(ROOT/"tools/verify-application-checkpoints.py"),"binary":suite.artifact(ROOT/"target/release/examples/scientific"),
        "numpy":{"version":np.__version__,"module":suite.artifact(pathlib.Path(np.__file__))},
        "inspect_only":args.inspect_only,"counts":counts,"fresh_process_seconds":fresh,"all_process_seconds":all_seconds,
        "assessment_seconds":time.monotonic()-started,"baseline_parity":parity,"mutation_rejections":rejects,
        "reference":{"residual_mse":ref_residual,"viscosity_projection":ref_coefficient,"constant_field_unidentified":True},
        "curves":curves(rows),"cases":rows,"peak_wait4_rss_kib":max(r["runtime"]["wait4_peak_rss_kib"] for r in rows),
        "memory_scope":suite.MEMORY_SCOPE,
        "scope":"Fixed width8 SGD model, three paired seeds, 50000 updates primary. Absolute pressure gauge. Spatial midpoint metrics at five equally weighted times. Native residual summaries and every saved prediction checked; each segment's first gradient independently differenced; no full neural SGD replay. Known-field scalar fit and frozen learned-field projection are not joint recovery.",
        "fixed_data_binding":"Samples and fresh initialization reconstructed exactly; native target-word digest bound to receipts/checkpoints and frozen generator source. Independent analytic targets checked numerically through all native metrics and each segment-start objective/gradient; no claim of identical transcendental words.",
        "uncertainty":"Mean and range over three seeds on the same deterministic grid; no pointwise-independence or population-confidence claim."}
    suite.checks.finite(result);suite.write(args.output,result)
    print(json.dumps({"status":"passed","output":str(args.output),"counts":counts,"all_process_seconds":all_seconds,"curves":result["curves"]}),flush=True)

if __name__=="__main__":main()
