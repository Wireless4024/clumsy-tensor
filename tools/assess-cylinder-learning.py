#!/usr/bin/env python3
"""Independent cylinder-wake learning assessment from immutable CPU F64 receipts.

Use held-out *whole frames* to measure temporal extrapolation. Raw cylinder
pressure is never training supervision: evaluate its shape after centering
reference and prediction separately within each complete spatial frame.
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
EVIDENCE=ROOT/".codex/scratchpad/scientific-application-20261023"
spec=importlib.util.spec_from_file_location("workload_suite",ROOT/"tools/run-higher-order-workloads.py")
suite=importlib.util.module_from_spec(spec);spec.loader.exec_module(suite)
check=suite.check;sha=suite.sha;digest=suite.digest
SHAPES=[[3,8],[8],[8,3],[3]]
SALT=0x747261696e
MASK=(1<<64)-1

def close(a,b,label,atol=3e-10,rtol=3e-10):
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
    check(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),label+" shape/finite")
    delta=float(np.max(np.abs(a-b))) if a.size else 0.
    check(np.all(np.abs(a-b)<=atol+rtol*np.abs(b)),label+" difference="+str(delta))
    return delta

class Random:
    def __init__(self,state):self.state=state
    def next(self):
        self.state=(self.state+0x9e3779b97f4a7c15)&MASK
        z=self.state;z=((z^(z>>30))*0xbf58476d1ce4e5b9)&MASK
        z=((z^(z>>27))*0x94d049bb133111eb)&MASK
        return z^(z>>31)
    def unit(self):return (self.next()>>11)/(1<<53)
    def index(self,n):
        check(n>0,"positive sampler domain")
        threshold=((1<<64)-n)%n
        while True:
            x=self.next()
            if x>=threshold:return x%n

def initial_parameters(seed):
    rng=Random(seed);result=[]
    for shape,fan in zip(SHAPES,[3,0,8,0]):
        scale=math.sqrt(3/fan) if fan else 0.
        result.append({"shape":shape,"values":[(2*rng.unit()-1)*scale for _ in range(math.prod(shape))]})
    return result

def parameters(blocks):
    check(len(blocks)==4 and [b["shape"] for b in blocks]==SHAPES,"59 parameter model")
    p=[]
    for b in blocks:
        a=np.array(b["values"],dtype=np.float64)
        check(a.size==math.prod(b["shape"]) and np.isfinite(a).all(),"parameter shape/finite")
        p.append(a.reshape(b["shape"]))
    return p

def load_data(plan):
    files=plan["dataset"];root=ROOT/"data/higher-order/cylinder/prepared"
    for relative,expected in files.items():check(sha(ROOT/relative)==expected,"original cylinder dataset "+relative)
    manifest=json.loads((root/"manifest.json").read_text())
    check(manifest["protocol"]=="cylinder-time-block-140-30-30-v1" and manifest["viscosity"]==.01,"fixed cylinder physics")
    b=(root/"fields.bin").read_bytes()
    check(len(b)==24081624 and b[:24]==b"CYLWKF64"+struct.pack("<IIII",5000,200,2,3),"cylinder binary layout")
    data=np.frombuffer(b,dtype="<f8",offset=24)
    check(data.size==3010200 and np.isfinite(data).all(),"cylinder finite floats")
    xy=data[:10000].reshape(5000,2);times=data[10000:10200];fields=data[10200:].reshape(200,5000,3)
    check(np.all(np.diff(times)>0) and times[0]==0. and abs(times[139]-13.9)<1e-12,"cylinder chronology")
    check(manifest["splits"]=={"train":list(range(140)),"validation":list(range(140,170)),"test":list(range(170,200))},"whole-frame split")
    norm={"center_txy":[float((times[0]+times[139])/2),4.5,0.],
          "scale_txy":[float(2./(times[139]-times[0])),2./7.,.5],"formula":"(physical-center)*scale"}
    return {"xy":xy,"times":times,"fields":fields,"norm":norm,"raw":b}

def inputs(data,ids):
    ids=np.asarray(ids,dtype=np.int64).reshape(-1,2)
    check(len(ids)>0 and np.all((ids[:,0]>=0)&(ids[:,0]<200)) and
          np.all((ids[:,1]>=0)&(ids[:,1]<5000)),"cylinder ids in range")
    q=np.column_stack([data["times"][ids[:,0]],data["xy"][ids[:,1]]])
    y=data["fields"][ids[:,0],ids[:,1]]
    return q,y

def field(p,q,norm,derivatives=False):
    w,b,v,c=p
    center=np.asarray(norm["center_txy"]);scale=np.asarray(norm["scale_txy"])
    h=np.tanh(((q-center)*scale)@w+b);output=h@v+c
    if not derivatives:return {"value":output}
    d=1-h*h
    first=[(d*(scale[k]*w[k]))@v for k in range(3)]
    second=[(-2*h*d*(scale[k]*w[k])**2)@v for k in (1,2)]
    return {"value":output,"dt":first[0],"dx":first[1],"dy":first[2],
            "dxx":second[0],"dyy":second[1]}

def physics_parts(j,nu=.01):
    output=j["value"];u=output[:,0:1];v=output[:,1:2]
    a=j["dt"][:,:2]+u*j["dx"][:,:2]+v*j["dy"][:,:2]+np.column_stack([j["dx"][:,2],j["dy"][:,2]])
    lap=j["dxx"][:,:2]+j["dyy"][:,:2];div=j["dx"][:,0]+j["dy"][:,1]
    return a,lap,div

def residual(j,nu=.01):
    a,lap,div=physics_parts(j,nu)
    momentum=a-nu*lap
    return {"momentum_u_mse":float(np.mean(momentum[:,0]**2)),
            "momentum_v_mse":float(np.mean(momentum[:,1]**2)),
            "divergence_mse":float(np.mean(div**2))}

def sample_ids(split,n):
    bounds={"validation":(140,170),"test":(170,200)}
    start,end=bounds[split];rng=Random(97)
    return [[start+rng.index(end-start),rng.index(5000)] for _ in range(n)]

def validate_data_contract(report,data,plan,protocol):
    cfg=report["configuration"];seed=cfg["seed"];batch=cfg["batch"]
    check(report["dataset_manifest_sha256"]==plan["dataset"]["data/higher-order/cylinder/prepared/manifest.json"],"manifest hash in report")
    check(report["protocol"]=="cylinder-time-block-140-30-30-v1" and report["viscosity"]==.01
          and report["convection"]==1. and report["physics_weight"]==.1 and report["gauge_weight"]==.01,"cylinder loss constants")
    check(report["pressure_training"]=="no pressure observations; per-time anchor p(t,1,-2)=0","pressure never used as labels")
    check(report["pressure_evaluation"]=="prediction and reference independently centered over the same complete spatial frame","pressure gauge policy")
    check(report["split_interpretation"]=="temporal extrapolation within one simulation; training data and collocation use training frames only","time split")
    check(report["normalization"]==data["norm"],"fixed training-only normalization")
    expected_fixed={"manifest_sha256":report["dataset_manifest_sha256"],"protocol":report["protocol"],
        "normalization_sha256":digest(data["norm"]),
        "validation_residual_ids":sample_ids("validation",batch),
        "test_residual_ids":sample_ids("test",batch)}
    actual=report["segment"]["fixed_experiment"]
    check(actual==protocol,"checkpoint/report protocol")
    check(actual["fixed"]==expected_fixed and actual["task"]=="Cylinder" and actual["seed"]==seed
          and actual["batch"]==batch and actual["width"]==8 and actual["model"]=="tanh-mlp-v1"
          and actual["optimizer"]=="fixed-sgd-v1"
          and actual["learning_rate_bits"]==struct.unpack("<Q",struct.pack("<d",.01))[0],"frozen cylinder protocol")
    if report["segment"]["start_updates"]==0:
        check(suite.checks.gradient_digest(report["initial_parameters"])==
              suite.checks.gradient_digest(initial_parameters(seed)),"exact seeded initialization")
    return expected_fixed

def replay_sampler(report,checkpoint,start_state):
    rng=Random(start_state);n=report["configuration"]["batch"];start=report["segment"]["start_updates"]
    end=report["segment"]["completed_updates"];rows=report["training_samples"]
    check(len(rows)==end-start and len(report["trace"])==end-start,"trace/ids length")
    for i,row in enumerate(rows,start+1):
        check(len(row)==n and report["trace"][i-start-1]["iteration"]==i,"training iteration and batch count")
        for actual in row:
            expected=[rng.index(140),rng.index(5000)]
            check(actual==expected,"training sampler identities at update "+str(i))
    check(checkpoint["training_rng"]=={"algorithm":"splitmix64-v1","state":rng.state},"checkpoint sampler state")
    return rng.state

def native_metrics(report,data,initial=False):
    norm=data["norm"];n=report["configuration"]["batch"];p0=parameters(report["initial_parameters"])
    pf=parameters(report["parameters"]);err=0.;checks=0
    for key,p,split in [("validation_initial",p0,"validation"),("validation_final",pf,"validation"),("test_final",pf,"test")]:
        block=report[key]
        for frame in ([140,169] if split=="validation" else [170,199]):
            saved=next(x for x in block["frames"] if x["frame"]==frame)
            q=np.column_stack([np.full(5000,data["times"][frame]),data["xy"]])
            pred=field(p,q,norm)["value"];truth=data["fields"][frame]
            rmse=math.sqrt(float(np.mean((pred[:,:2]-truth[:,:2])**2)))
            centered=pred[:,2]-np.mean(pred[:,2])-(truth[:,2]-np.mean(truth[:,2]))
            prms=math.sqrt(float(np.mean(centered**2)))
            err=max(err,close(saved["velocity_rmse"],rmse,"native frame velocity"))
            err=max(err,close(saved["centered_pressure_rmse"],prms,"native frame pressure"))
            err=max(err,close(saved["time"],data["times"][frame],"native frame clock"));checks+=3
        ids=sample_ids(split,n)
        check(block["residual_sample_ids"]==ids,"native residual fixed identity")
        q,y=inputs(data,ids);j=field(p,q,norm,True)
        err=max(err,close(block["prediction_witness"],j["value"].reshape(-1),"native prediction witness"))
        for name,value in residual(j).items():
            err=max(err,close(block["residual"][name],value,"native residual "+name));checks+=1
        checks+=1
        den=sum(float(np.sum(data["fields"][f,:,:2]**2)) for f in ([140,169] if split=="validation" else [170,199]))
        ve=sum(float(np.sum((field(p,np.column_stack([np.full(5000,data["times"][f]),data["xy"]]),norm)["value"][:,:2]-
                     data["fields"][f,:,:2])**2)) for f in ([140,169] if split=="validation" else [170,199]))
        err=max(err,close(block["velocity_relative_l2"],math.sqrt(ve/den),"native two-frame velocity aggregate"));checks+=1
        pnum=0.;pden=0.
        for f in ([140,169] if split=="validation" else [170,199]):
            q=np.column_stack([np.full(5000,data["times"][f]),data["xy"]]);p=field(pf if key!="validation_initial" else p0,q,norm)["value"][:,2]
            y=data["fields"][f,:,2];pnum+=float(np.sum(((p-p.mean())-(y-y.mean()))**2));pden+=float(np.sum((y-y.mean())**2))
        err=max(err,close(block["centered_pressure_relative_l2"],math.sqrt(pnum/pden),"native two-frame pressure aggregate"));checks+=1
    return {"checks":checks,"maximum_absolute_discrepancy":err}

def objective(p,q,y,norm):
    j=field(p,q,norm,True);err=j["value"][:,:2]-y[:,:2]
    a,lap,div=physics_parts(j);mom=a-.01*lap
    anchor=np.column_stack([q[:,0],np.ones(len(q)),-2*np.ones(len(q))])
    pressure=field(p,anchor,norm)["value"][:,2]
    return float(np.mean(err*err)+.05*np.mean(np.sum(mom*mom,axis=1)+div*div)+.01*np.mean(pressure*pressure))

def first_gradient(report,data):
    p=parameters(report["initial_parameters"]);g=parameters(report["first_update_gradient"])
    q,y=inputs(data,report["training_samples"][0]);norm=data["norm"]
    close(report["trace"][0]["loss"],objective(p,q,y,norm),"initial full objective")
    discrepancy=0.;refinement=0.;coordinates=0
    for a,grad in zip(p,g):
        for ix in np.ndindex(a.shape):
            old=float(a[ix]);step=1e-5*max(1.,abs(old));numeric=[]
            for h in [step,step/2]:
                a[ix]=old+h;plus=objective(p,q,y,norm)
                a[ix]=old-h;minus=objective(p,q,y,norm);a[ix]=old
                numeric.append((plus-minus)/(2*h))
            discrepancy=max(discrepancy,close(grad[ix],numeric[-1],"first cylinder neural gradient",atol=3e-8,rtol=3e-7))
            refinement=max(refinement,abs(numeric[0]-numeric[1]));coordinates+=1
    check(coordinates==59,"full gradient coordinates")
    return {"coordinates":coordinates,"maximum_absolute_discrepancy":discrepancy,
            "maximum_h_vs_half_h_difference":refinement,
            "scope":"one full 59-parameter gradient at each segment start; not every SGD step independently replayed"}

def full_split(data,p,split):
    norm=data["norm"];frames=list(range(140,170)) if split=="validation" else list(range(170,200))
    sums={"velocity_error":0.,"velocity_energy":0.,"pressure_error":0.,"pressure_energy":0.}
    per=[]
    for frame in frames:
        q=np.column_stack([np.full(5000,data["times"][frame]),data["xy"]])
        pred=field(p,q,norm)["value"];target=data["fields"][frame]
        ve=float(np.sum((pred[:,:2]-target[:,:2])**2));energy=float(np.sum(target[:,:2]**2))
        pp=pred[:,2]-np.mean(pred[:,2]);rp=target[:,2]-np.mean(target[:,2])
        pe=float(np.sum((pp-rp)**2));penergy=float(np.sum(rp**2))
        sums["velocity_error"]+=ve;sums["velocity_energy"]+=energy
        sums["pressure_error"]+=pe;sums["pressure_energy"]+=penergy
        per.append({"frame":frame,"time":float(data["times"][frame]),
                    "velocity_relative_l2":math.sqrt(ve/energy),
                    "centered_pressure_relative_l2":math.sqrt(pe/penergy),
                    "velocity_rmse":math.sqrt(ve/10000),
                    "centered_pressure_rmse":math.sqrt(pe/5000)})
    return {"frames":per,"points":len(frames)*5000,
            "velocity_relative_l2":math.sqrt(sums["velocity_error"]/sums["velocity_energy"]),
            "centered_pressure_relative_l2":math.sqrt(sums["pressure_error"]/sums["pressure_energy"]),
            "first_last_velocity_relative_l2":[per[0]["velocity_relative_l2"],per[-1]["velocity_relative_l2"]],
            "first_last_pressure_relative_l2":[per[0]["centered_pressure_relative_l2"],per[-1]["centered_pressure_relative_l2"]]}

def heldout_controls(data,split):
    expected=data["fields"][140:170,:,:2] if split=="validation" else data["fields"][170:200,:,:2]
    mean=np.mean(data["fields"][:140,:,:2],axis=(0,1))
    persist=data["fields"][139,:,:2]
    energy=float(np.sum(expected**2))
    return {"zero_velocity":1.,
            "training_mean_velocity":math.sqrt(float(np.sum((expected-mean)**2))/energy),
            "last_training_frame_persistence":math.sqrt(float(np.sum((expected-persist[None,:,:])**2))/energy),
            "training_mean":mean.tolist(),"training_frame":139}

def residual_probe(data,p,split,plan):
    frames=plan["physics_evaluation"]["frames"][split]
    points=np.arange(256)*19
    check(len(points)==256 and max(points)<5000 and len(set(points.tolist()))==256,"probe site count")
    ids=[[int(f),int(idx)] for f in frames for idx in points]
    q,_=inputs(data,ids);j=field(p,q,data["norm"],True);a,lap,div=physics_parts(j)
    den=float(np.sum(lap*lap));num=float(np.sum(a*lap));energy=den/len(q)
    available=energy>1e-12
    unconstrained=num/den if available else None
    constrained=max(0.,unconstrained) if available else None
    anchor_q=np.column_stack([data["times"][frames],np.ones(len(frames)),-2*np.ones(len(frames))])
    gauge=field(p,anchor_q,data["norm"])["value"][:,2]
    return {"frame_ids":frames,"sites_per_frame":256,"points":len(q),
        "momentum_mse":residual(j),"pressure_anchor_rms":float(np.sqrt(np.mean(gauge*gauge))),
        "pressure_anchor_max":float(np.max(np.abs(gauge))),
        "viscosity_projection":{"scope":"minimize momentum residual on frozen network only; known viscosity fixed at 0.01 during training",
            "available":available,"laplacian_energy_per_point":energy,"minimum_energy":1e-12,
            "unconstrained":unconstrained,"nonnegative":constrained,
            "absolute_error":abs(unconstrained-.01) if available else None,
            "residual_mse_at_reference":float(np.mean(np.sum((a-.01*lap)**2,axis=1))),
            "residual_mse_at_optimum":float(np.mean(np.sum((a-unconstrained*lap)**2,axis=1))) if available else None}}

def continuation(parent,child):
    check(child["start_updates"]==parent["updates"],"contiguous update counts")
    check(child["initial_parameters_sha256"]==parent["final_parameters_sha256"],"exact parameter continuation")
    check(child["start_rng_state"]==parent["end_rng_state"],"exact sampler continuation")
    check(child["fixed_protocol_sha256"]==parent["fixed_protocol_sha256"],"fixed split/protocol continuation")
    check(child["native_validation_initial"]==parent["native_validation_final"],"exact boundary validation")

def case_for(plan,seed,batch,updates,parent):
    argv=plan["base_argv"].copy()
    for flag,value in [("--seed",seed),("--batch",batch),("--iterations",updates)]:
        argv=suite.checks.replace_option(argv,flag,value)
    if parent is not None:argv+=["--resume",parent["checkpoint"]["path"]]
    return {"id":f"cylinder-learning-{seed}-{batch}-{updates}","program":"scientific",
            "family":"cylinder-learning","dataset":"cylinder","argv":argv}

def summarize(report,record,case,origin,data,plan,parent):
    seed=report["configuration"]["seed"];batch=report["configuration"]["batch"]
    checkpoint_path=pathlib.Path(record["artifacts"]["checkpoint"]["path"])
    checkpoint=suite.checkpoint(checkpoint_path)["payload"]
    protocol=checkpoint["protocol"];validate_data_contract(report,data,plan,protocol)
    start=report["segment"]["start_updates"];updates=report["segment"]["completed_updates"]
    initial_state=parent["end_rng_state"] if parent else seed^SALT
    final_state=replay_sampler(report,checkpoint,initial_state)
    p=parameters(report["parameters"])
    baseline_checks=native_metrics(report,data)
    gradient_checks=first_gradient(report,data)
    check(record["runtime"]["budget_exceeded"] is None,"runner budget")
    row={"id":case["id"],"seed":seed,"batch":batch,"start_updates":start,"updates":updates,"origin":origin,
         "initial_parameters_sha256":suite.checks.gradient_digest(report["initial_parameters"]),
         "final_parameters_sha256":suite.checks.gradient_digest(report["parameters"]),
         "fixed_protocol_sha256":digest(report["segment"]["fixed_experiment"]),
         "start_rng_state":initial_state,"end_rng_state":final_state,
         "native_validation_initial":report["validation_initial"],
         "native_validation_final":report["validation_final"],
         "independent_native":baseline_checks,"independent_first_gradient":gradient_checks,
         "validation":full_split(data,p,"validation"),"test":full_split(data,p,"test"),
         "train_residual":residual_probe(data,p,"train",plan),
         "validation_residual":residual_probe(data,p,"validation",plan),
         "test_residual":residual_probe(data,p,"test",plan),
         "training_loss_first":report["trace"][0]["loss"],
         "training_loss_last_before_update":report["trace"][-1]["loss"],
         "training_seconds":report["training_seconds"],"runtime":record["runtime"],
         "receipt":record["receipt"],"checkpoint":record["artifacts"]["checkpoint"],
         "report":record["artifacts"]["report"],
         "report_bytes":pathlib.Path(record["artifacts"]["report"]["path"]).stat().st_size}
    if parent is None:
        initial=parameters(report["initial_parameters"])
        row["untrained_validation"]=full_split(data,initial,"validation")
        row["untrained_test"]=full_split(data,initial,"test")
    return row

def describe(nums):
    check(len(nums)==3 and all(math.isfinite(x) for x in nums),"three finite seeds")
    return {"mean":math.fsum(nums)/3,"minimum":min(nums),"maximum":max(nums),"seed_values":nums}

def aggregate(rows,plan):
    curves=[];pairs=[]
    for batch in plan["batch_sizes"]:
        for updates in plan["updates"][str(batch)]:
            subset=[r for r in rows if r["batch"]==batch and r["updates"]==updates]
            check(len(subset)==3,"three seeds per expected update")
            curves.append({"batch":batch,"updates":updates,"primary":updates==plan["primary_endpoint_updates"],
                "validation_velocity_relative_l2":describe([r["validation"]["velocity_relative_l2"] for r in subset]),
                "test_velocity_relative_l2":describe([r["test"]["velocity_relative_l2"] for r in subset]),
                "validation_centered_pressure_relative_l2":describe([r["validation"]["centered_pressure_relative_l2"] for r in subset]),
                "test_centered_pressure_relative_l2":describe([r["test"]["centered_pressure_relative_l2"] for r in subset]),
                "test_momentum_vector_rms":describe([math.sqrt(r["test_residual"]["momentum_mse"]["momentum_u_mse"]+
                    r["test_residual"]["momentum_mse"]["momentum_v_mse"]) for r in subset]),
                "test_divergence_rms":describe([math.sqrt(r["test_residual"]["momentum_mse"]["divergence_mse"]) for r in subset])})
    for updates in plan["updates"]["128"]:
        p32={r["seed"]:r for r in rows if r["batch"]==32 and r["updates"]==updates}
        p128={r["seed"]:r for r in rows if r["batch"]==128 and r["updates"]==updates}
        if len(p32)!=3 or len(p128)!=3:continue
        pairs.append({"updates":updates,"primary":updates==plan["primary_endpoint_updates"],
            "test_velocity_batch128_minus_batch32":describe([p128[s]["test"]["velocity_relative_l2"]-p32[s]["test"]["velocity_relative_l2"] for s in plan["seeds"]]),
            "test_pressure_batch128_minus_batch32":describe([p128[s]["test"]["centered_pressure_relative_l2"]-p32[s]["test"]["centered_pressure_relative_l2"] for s in plan["seeds"]])})
    return curves,pairs

def mutation_checks(report,row,data,plan,protocol,parent,child):
    rejected=[]
    def reject(name,fn):
        try:fn()
        except AssertionError:rejected.append(name)
        else:raise AssertionError("mutation accepted: "+name)
    bad=copy.deepcopy(report);bad["pressure_training"]="pressure supervised"
    reject("pressure training scope",lambda:validate_data_contract(bad,data,plan,protocol))
    bad=copy.deepcopy(report);bad["normalization"]["scale_txy"][0]*=2
    reject("normalization modification",lambda:validate_data_contract(bad,data,plan,protocol))
    bad=copy.deepcopy(report);bad["segment"]["fixed_experiment"]["fixed"]["test_residual_ids"][0][0]+=1
    reject("fixed evaluation ids",lambda:validate_data_contract(bad,data,plan,protocol))
    bad=copy.deepcopy(report);bad["training_samples"][0][0][0]+=1
    check_obj={"training_rng":{"algorithm":"splitmix64-v1","state":row["end_rng_state"]}}
    reject("training identity changed",lambda:replay_sampler(bad,check_obj,row["start_rng_state"]))
    bad=copy.deepcopy(report);bad["first_update_gradient"][0]["values"][0]+=.1
    reject("changed first gradient",lambda:first_gradient(bad,data))
    bad=copy.deepcopy(report);bad["test_final"]["prediction_witness"][0]+=.1
    reject("changed native witness",lambda:native_metrics(bad,data))
    bad=copy.deepcopy(report);bad["validation_final"]["frames"][0]["centered_pressure_rmse"]+=.1
    reject("changed centered pressure metric",lambda:native_metrics(bad,data))
    bad=copy.deepcopy(child);bad["start_rng_state"]=0
    reject("discontinuous RNG",lambda:continuation(parent,bad))
    bad=copy.deepcopy(child);bad["initial_parameters_sha256"]="modified"
    reject("discontinuous parameters",lambda:continuation(parent,bad))
    bad=copy.deepcopy(report);bad["training_samples"].pop()
    reject("truncated training record",lambda:replay_sampler(bad,check_obj,row["start_rng_state"]))
    return rejected

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect-only",action="store_true")
    parser.add_argument("--output",type=pathlib.Path,required=True)
    args=parser.parse_args();begin=time.monotonic()
    check(not args.output.exists(),"do not overwrite an assessment")
    check(not subprocess.check_output(["git","status","--porcelain"],cwd=ROOT,text=True).strip(),"clean reader candidate")
    candidate=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    plan_path=EVIDENCE/"cylinder-learning-plan.json";part_path=EVIDENCE/"cylinder-learning-partitions.json"
    plan=json.loads(plan_path.read_text());part=json.loads(part_path.read_text())
    plan_id=suite.artifact(plan_path);part_id=suite.artifact(part_path)
    check(part["original_plan"]==plan_id,"sealed original plan")
    check(plan["seeds"]==[73,74,75] and plan["batch_sizes"]==[32,128] and plan["primary_endpoint_updates"]==50000,"fixed experiment")
    check(np.__version__==plan["numpy_version"],"independent NumPy version")
    check(suite.artifact(pathlib.Path(plan["archived_binary"]["path"]))==plan["archived_binary"],"qualified baseline binary unchanged")
    check(sha(ROOT/"target/release/examples/scientific")==plan["binary_sha256"],"application executable unchanged")
    for name,h in plan["application_sources"].items():
        path=str(suite.checks.source_path(name).relative_to(ROOT))
        contents=subprocess.check_output(["git","show",plan["source_candidate"]+":"+path],cwd=ROOT)
        check(hashlib.sha256(contents).hexdigest()==h,"frozen application source")
    data=load_data(plan)
    catalog,_=suite.load_catalog(ROOT/"tools/higher-order-workloads.json")
    controls={split:heldout_controls(data,split) for split in ["validation","test"]}
    counts={"executed":0,"reused":0};rows=[];total=0.;sample=None;sample_row=None;sample_protocol=None;baseline_parity=None
    for seed in plan["seeds"]:
        initial_by_batch=[]
        for batch in plan["batch_sizes"]:
            parent=None
            for updates in part["checkpoints"][str(batch)]:
                case=case_for(plan,seed,batch,updates,parent)
                ctx=suite.context(catalog,case,plan["limits"])
                check(ctx["identity"]["binary"]["sha256"]==plan["binary_sha256"] and
                      ctx["identity"]["application_sources"]==plan["application_sources"] and
                      ctx["identity"]["datasets"]==plan["dataset"],"frozen application/data inputs")
                if not (pathlib.Path(plan["execution_store"])/"objects"/ctx["key"]/"receipt.json").exists():
                    check(total+plan["limits"]["seconds"]<=plan["fresh_process_budget_seconds"],"remaining process budget")
                record,report,origin=suite.execute(case,ctx,pathlib.Path(plan["execution_store"]),catalog,args.inspect_only)
                counts[origin]+=1;total+=record["runtime"]["seconds"]
                row=summarize(report,record,case,origin,data,plan,parent)
                if parent is not None:continuation(parent,row)
                else:initial_by_batch.append(row["initial_parameters_sha256"])
                if seed==73 and batch==32 and updates==20:
                    old=json.loads(pathlib.Path(plan["historical_report"]["path"]).read_text())
                    suite.checks.baseline_subset(old,report);baseline_parity="exact numerical subset matched"
                    sample=copy.deepcopy(report);sample_row=copy.deepcopy(row);sample_protocol=copy.deepcopy(report["segment"]["fixed_experiment"])
                parent=row;rows.append(row)
                print(json.dumps({"case":case["id"],"origin":origin,
                    "validation_full30_velocity":row["validation"]["velocity_relative_l2"],
                    "test_full30_velocity":row["test"]["velocity_relative_l2"],
                    "test_full30_centered_pressure":row["test"]["centered_pressure_relative_l2"]}),flush=True)
                del report;gc.collect()
        check(len(initial_by_batch)==2 and initial_by_batch[0]==initial_by_batch[1],"seed-paired initialization")
    check(len(rows)==57 and baseline_parity is not None,"complete execution grid")
    # A fresh 20-update row and the next 1,000-update row provide a valid continuation pair.
    reject=mutation_checks(sample,sample_row,data,plan,sample_protocol,rows[0],rows[1]);check(len(reject)==10,"reader mutation coverage")
    curves,pairs=aggregate(rows,plan)
    check(total<=plan["fresh_process_budget_seconds"],"whole experiment budget")
    check(candidate==subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip() and
          not subprocess.check_output(["git","status","--porcelain"],cwd=ROOT,text=True).strip(),"source changed")
    check(suite.artifact(plan_path)==plan_id and suite.artifact(part_path)==part_id,"plan/partition changed")
    for row in rows:del row["native_validation_initial"];del row["native_validation_final"]
    result={"schema":"cylinder-learning-assessment-v1","status":"passed","candidate":candidate,
        "plan":plan_id,"partitions":part_id,"reader_sha256":sha(pathlib.Path(__file__)),
        "suite_sha256":sha(ROOT/"tools/run-higher-order-workloads.py"),"binary":suite.artifact(ROOT/"target/release/examples/scientific"),
        "counts":counts,"inspect_only":args.inspect_only,"source_candidate":plan["source_candidate"],
        "numpy_version":np.__version__,"baseline_parity":baseline_parity,
        "controls":controls,"curves":curves,"batch_comparisons":pairs,"cases":rows,
        "mutation_rejections":reject,"all_process_seconds":total,
        "peak_wait4_rss_kib":max(r["runtime"]["wait4_peak_rss_kib"] for r in rows),
        "max_report_bytes":max(r["report_bytes"] for r in rows),
        "assessment_seconds":time.monotonic()-begin,
        "limits":"CPU F64 width8, one cylinder simulation, train 0..139, validation 140..169, test 170..199; temporal extrapolation only. Fixed viscosity 0.01; no learned viscosity, no pressure observation training, per-frame centered evaluation. Frozen-field viscosity projection does not constitute joint recovery. Each native frame/witness and first gradient independently checked, but intermediate neural SGD transitions only have immutable receipt and checkpoint continuity, not numerical replay.",
        "uncertainty":"Three seeds, descriptive mean/range; all 30 frames correlated within one cylinder simulation, no independent-frame CI."}
    suite.checks.finite(result);suite.write(args.output,result)
    print(json.dumps({"status":"passed","cases":len(rows),"counts":counts,"all_seconds":total,
                       "control_test":controls["test"],"primary":[x for x in curves if x["primary"]]}),flush=True)

if __name__=="__main__":main()
