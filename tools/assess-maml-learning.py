#!/usr/bin/env python3
"""Paired, bounded Omniglot learning curves using the shared execution store.

The primary endpoint is 5,000 updates. Earlier checkpoints are descriptive;
test episodes never select a checkpoint or tune the fixed protocol. Episode
intervals are conditional on one trained model. Three-seed intervals describe
the combined training/evaluation-bank variation and are necessarily imprecise.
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

ROOT=pathlib.Path(__file__).resolve().parents[1]
EVIDENCE=ROOT/".codex/scratchpad/maml-application-20261023"
spec=importlib.util.spec_from_file_location("workload_suite",ROOT/"tools/run-higher-order-workloads.py")
suite=importlib.util.module_from_spec(spec);spec.loader.exec_module(suite)
check=suite.check;digest=suite.digest;sha=suite.sha

def statistics(values,critical=1.959963984540054):
    check(len(values)>1 and all(isinstance(x,(int,float)) and math.isfinite(x) for x in values),"finite replicated measurements")
    n=len(values);mean=math.fsum(values)/n
    se=math.sqrt(math.fsum((x-mean)**2 for x in values)/(n*(n-1)))
    return {"mean":mean,"standard_error":se,"count":n,"interval_95":[mean-critical*se,mean+critical*se],
        "minimum":min(values),"maximum":max(values)}

def close(a,b,label):
    check(isinstance(a,(int,float)) and math.isfinite(a) and math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12),label)

def training_window(values):
    # Different, sequentially updated models: descriptive losses, not an SE/CI sample.
    check(values and all(math.isfinite(x) for x in values),"finite training-loss window")
    return {"mean":math.fsum(values)/len(values),"count":len(values),"minimum":min(values),"maximum":max(values)}

def evaluation(block,episodes,n,queries):
    check(len(episodes)==n,"evaluation episode count")
    witness=block["prediction_witness"]
    check(witness["episode"]==episodes[0],"prediction witness episode identity")
    labels=[row[3] for row in episodes[0]["query"]]
    check(len(labels)==5*queries and all(type(x)==int and 0<=x<5 for x in labels),"query labels")
    for metric,field in [("loss","episode_losses"),("accuracy","episode_accuracies")]:
        for phase in ["before","after"]:
            values=block[field][phase]
            check(len(values)==n,"per-episode array length")
            check(all(isinstance(x,(int,float)) and math.isfinite(x) and x>=0 for x in values),"finite nonnegative episode metric")
            if metric=="accuracy":
                check(all(x<=1 and abs(x*5*queries-round(x*5*queries))<1e-10 for x in values),"accuracy query-count lattice")
            actual=statistics(values);reported=block[phase+"_adaptation_"+metric]
            check(reported["episodes"]==n,"statistics episode count")
            for key in ["mean","standard_error"]:close(reported[key],actual[key],"episode statistics: "+metric+" "+key)
    for phase in ["before","after"]:
        scores=witness[phase];check(len(scores)==5*len(labels) and all(math.isfinite(x) for x in scores),"prediction witness logits")
        losses=[];correct=0
        for i,label in enumerate(labels):
            row=scores[5*i:5*i+5];maximum=max(row)
            losses.append(maximum+math.log(math.fsum(math.exp(x-maximum) for x in row))-row[label])
            correct+=max(range(5),key=lambda j:(row[j],j))==label
        close(block["episode_losses"][phase][0],math.fsum(losses)/len(labels),"prediction witness cross entropy")
        close(block["episode_accuracies"][phase][0],correct/len(labels),"prediction witness accuracy")
    return {"loss":{p:statistics(block["episode_losses"][p]) for p in ["before","after"]},
        "accuracy":{p:statistics(block["episode_accuracies"][p]) for p in ["before","after"]},
        "adaptation_accuracy_gain":statistics([a-b for a,b in zip(block["episode_accuracies"]["after"],block["episode_accuracies"]["before"])]),
        "adaptation_loss_reduction":statistics([b-a for a,b in zip(block["episode_losses"]["after"],block["episode_losses"]["before"])])}

def case_for(plan,seed,method,updates,parent):
    argv=suite.checks.replace_option(plan["base_argv"],"--seed",seed)
    argv=suite.checks.replace_option(argv,"--iterations",updates)
    if method=="FOMAML":argv.append("--first-order")
    if parent is not None:argv += ["--resume",parent["checkpoint"]["path"]]
    return {"id":f"maml-learning-{seed}-{'fo' if method=='FOMAML' else 'exact'}-{updates}",
        "program":"maml","family":"maml-learning","dataset":"omniglot","argv":argv}

def bind_evaluation(report,protocol):
    banks={name:report[name+"_episodes"] for name in ["validation","test"]}
    check(digest(banks)==protocol["evaluation_sha256"],"reported evaluation banks differ from checkpoint protocol")

def summarize(report,record,case,origin):
    n=report["eval_episodes"];queries=report["queries"];metrics={}
    for split,bank in [("validation_initial","validation"),("validation_final","validation"),("test_final","test")]:
        metrics[split]=evaluation(report[split],report[bank+"_episodes"],n,queries)
    check(report["parameter_count"]==1025,"fixed four-channel model size")
    state=suite.checkpoint(pathlib.Path(record["artifacts"]["checkpoint"]["path"]))["payload"]
    bind_evaluation(report,state["protocol"])
    return {"id":case["id"],"seed":report["seed"],"method":report["method"],"updates":report["iterations"],
        "start_updates":report["segment"]["start_updates"],"executed_updates":report["segment"]["executed_updates"],
        "initial_parameters_sha256":suite.checks.gradient_digest(report["initial_parameters"]),
        "final_parameters_sha256":suite.checks.gradient_digest(report["parameters"]),
        "training_episodes_sha256":digest(report["training_episodes"]),"training_rng":state["training_rng"],
        "evaluation_banks_sha256":{s:digest(report[s+"_episodes"]) for s in ["validation","test"]},
        "evaluation_values":{s:report[s] for s in metrics},"metrics":metrics,
        "training_query_loss_first_100":training_window([x["query_loss"] for x in report["trace"][:100]]),
        "training_query_loss_last_100":training_window([x["query_loss"] for x in report["trace"][-100:]]),
        "training_seconds":report["training_seconds"],"adapt_and_query_gradient_seconds":report["adapt_and_query_gradient_seconds"],
        "reverse_hessian_seconds":report["reverse_hessian_seconds"],"runtime":record["runtime"],"origin":origin,
        "receipt":record["receipt"],"checkpoint":record["artifacts"]["checkpoint"],"report":record["artifacts"]["report"]}

def continuation(parent,child):
    check(child["start_updates"]==parent["updates"],"continuation update count")
    check(child["initial_parameters_sha256"]==parent["final_parameters_sha256"],"continuation parameter identity")
    check(child["evaluation_banks_sha256"]==parent["evaluation_banks_sha256"],"continuation evaluation bank")
    check(child["evaluation_values"]["validation_initial"]==parent["evaluation_values"]["validation_final"],"continuation validation identity")

def pair(exact,first):
    check((exact["seed"],exact["updates"],exact["start_updates"])==(first["seed"],first["updates"],first["start_updates"]),"paired seed/update coordinates")
    check((exact["method"],first["method"])==("exact MAML","FOMAML"),"paired method order")
    for key in ["training_episodes_sha256","training_rng","evaluation_banks_sha256"]:
        check(exact[key]==first[key],"paired "+key)
    if exact["start_updates"]==0:
        check(exact["initial_parameters_sha256"]==first["initial_parameters_sha256"],"paired initialization")
        check(exact["evaluation_values"]["validation_initial"]==first["evaluation_values"]["validation_initial"],"paired untrained validation")
    result={"seed":exact["seed"],"updates":exact["updates"]}
    for split in ["validation_final","test_final"]:
        result[split]={}
        for metric,field in [("accuracy","episode_accuracies"),("loss","episode_losses")]:
            a=exact["evaluation_values"][split][field]["after"];b=first["evaluation_values"][split][field]["after"]
            check(len(a)==len(b),"paired metric length")
            result[split][metric+"_exact_minus_fo"]=statistics([x-y for x,y in zip(a,b)])
    return result

def baseline(plan):
    proof_path=EVIDENCE/"learning-baseline-validation.json";proof=json.loads(proof_path.read_text())
    receipt_path=pathlib.Path(plan["baseline_receipt"])
    check(proof["status"]=="passed" and proof["reinspection_passes"]==2,"baseline validation")
    check(proof["receipt"]==suite.artifact(receipt_path),"baseline receipt identity")
    record=json.loads(receipt_path.read_text());identity=record["identity"]
    check(identity["argv"]==plan["base_argv"] and identity["limits"]==plan["limits"],"baseline protocol")
    check(identity["binary"]["sha256"]==plan["baseline_binary_sha256"]==sha(ROOT/".codex/scratchpad/checkpoint-replay-20261023/maml-qualified"),"archived baseline binary")
    check(proof["application_sources"]==identity["application_sources"],"baseline source attestation")
    for name,expected in identity["application_sources"].items():
        path=str(suite.checks.source_path(name).relative_to(ROOT))
        contents=subprocess.check_output(["git","show",proof["candidate"]+":"+path],cwd=ROOT)
        check(hashlib.sha256(contents).hexdigest()==expected,"baseline frozen source: "+name)
    case={"id":"maml-learning-baseline","program":"maml","family":"maml-learning","dataset":"omniglot","argv":plan["base_argv"]}
    report=suite.inspect(record,case,{"identity":identity,"key":record["identity_sha256"]})
    return report,{"validation":suite.artifact(proof_path),"receipt":suite.artifact(receipt_path),"status":"pending parity"}

def mutation_checks(sample,bank,exact,first,parent,child,banks,protocol):
    rejected=[]
    def expect(name,operation):
        try:operation()
        except AssertionError:rejected.append(name)
        else:raise AssertionError("mutation accepted: "+name)
    bad=copy.deepcopy(sample);bad["episode_accuracies"]["after"][0]+=1/75
    expect("changed per-episode accuracy",lambda:evaluation(bad,bank,100,15))
    bad=copy.deepcopy(sample);bad["episode_losses"]["after"].pop()
    expect("truncated episode array",lambda:evaluation(bad,bank,100,15))
    bad=copy.deepcopy(sample);bad["prediction_witness"]["after"][0]+=10
    expect("changed prediction witness",lambda:evaluation(bad,bank,100,15))
    bad=copy.deepcopy(first);bad["evaluation_banks_sha256"]["test"]="changed"
    expect("unpaired evaluation bank",lambda:pair(exact,bad))
    bad=copy.deepcopy(child);bad["initial_parameters_sha256"]="changed"
    expect("discontinuous parameters",lambda:continuation(parent,bad))
    bad=copy.deepcopy(banks);bad["validation_episodes"][1]["classes"][0]+=1
    expect("non-witness bank differs from checkpoint protocol",lambda:bind_evaluation(bad,protocol))
    return rejected

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect-only",action="store_true")
    parser.add_argument("--output",type=pathlib.Path,required=True)
    args=parser.parse_args();started=time.monotonic()
    check(not args.output.exists(),"assessment output already exists")
    check(not subprocess.check_output(["git","status","--porcelain"],cwd=ROOT,text=True).strip(),"freeze a clean candidate before running")
    candidate=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    plan_path=EVIDENCE/"learning-plan.json";plan_bytes=plan_path.read_bytes();plan=json.loads(plan_bytes);limits=plan["limits"]
    plan_identity={"path":str(plan_path),"sha256":hashlib.sha256(plan_bytes).hexdigest()}
    check(plan["seeds"]==[42,43,44] and plan["updates"]==[0,100,1000,5000] and plan["primary_endpoint_updates"]==5000,"prescribed learning grid")
    check(plan["methods"]==["exact MAML","FOMAML"] and plan["eval_episodes_per_split"]==100,"prescribed paired methods")
    for key,value in {"--meta-batch":"2","--inner-steps":"3","--inner-lr":"0.1","--outer-lr":"0.01","--shots":"1","--queries":"15","--channels":"4","--eval-episodes":"100"}.items():
        check(suite.option(plan["base_argv"],key)==value,"prescribed learning protocol: "+key)
    catalog,_=suite.load_catalog(ROOT/"tools/higher-order-workloads.json")
    old,parity=baseline(plan);rows=[];pairs=[];zero=[];counts={"executed":0,"reused":0};fresh_seconds=0.;sample=None;sample_bank=None;sample_banks=None;sample_protocol=None
    for seed in plan["seeds"]:
        parents={method:None for method in plan["methods"]}
        for updates in plan["updates"][1:]:
            current=[]
            for method in plan["methods"]:
                parent=parents[method];case=case_for(plan,seed,method,updates,parent)
                ctx=suite.context(catalog,case,limits);out=pathlib.Path(plan["execution_store"])
                if not (out/"objects"/ctx["key"]/"receipt.json").exists():
                    check(fresh_seconds+limits["seconds"]<=plan["fresh_process_budget_seconds"],"remaining fresh-process budget")
                record,report,origin=suite.execute(case,ctx,out,catalog,args.inspect_only)
                counts[origin]+=1
                if origin=="executed":fresh_seconds+=record["runtime"]["seconds"]
                row=summarize(report,record,case,origin)
                if parent is not None:continuation(parent,row)
                if updates==100 and method=="exact MAML":
                    zero.append({"seed":seed,"updates":0,"scope":"shared untrained validation; test not evaluated at zero updates", "validation":row["metrics"]["validation_initial"]})
                if seed==42 and updates==100 and method=="exact MAML":
                    suite.checks.baseline_subset(old,report);parity["status"]="passed exact numerical subset"
                    sample=copy.deepcopy(report["test_final"]);sample_bank=copy.deepcopy(report["test_episodes"])
                    sample_banks={s+"_episodes":copy.deepcopy(report[s+"_episodes"]) for s in ["validation","test"]}
                    sample_protocol=copy.deepcopy(report["segment"]["fixed_experiment"])
                    del old
                rows.append(row);current.append(row);parents[method]=row
                print(json.dumps({"case":case["id"],"origin":origin,"seconds":record["runtime"]["seconds"],
                    "rss_kib":record["runtime"]["wait4_peak_rss_kib"],"test_adapted_accuracy":row["metrics"]["test_final"]["accuracy"]["after"]["mean"]}),flush=True)
                del report;gc.collect()
            pairs.append(pair(*current))
    # df=2 Student critical value, from P(|T_2| <= t)=t/sqrt(t*t+2).
    t2=math.sqrt(2*.95**2/(1-.95**2));across_seeds=[]
    for updates in plan["updates"][1:]:
        selected=[p for p in pairs if p["updates"]==updates]
        check(len(selected)==3,"three paired seed results")
        across_seeds.append({"updates":updates,"primary":updates==plan["primary_endpoint_updates"],
            **{split:{metric:statistics([p[split][metric]["mean"] for p in selected],t2)
                for metric in ["accuracy_exact_minus_fo","loss_exact_minus_fo"]} for split in ["validation_final","test_final"]}})
    curve=[]
    for updates in plan["updates"][1:]:
        for method in plan["methods"]:
            selected=[r for r in rows if r["updates"]==updates and r["method"]==method]
            curve.append({"updates":updates,"method":method,
                **{split:{metric:statistics([r["metrics"][split][metric][phase]["mean"] for r in selected],t2)
                    for metric,phase in [("accuracy","after"),("loss","after")]} for split in ["validation_final","test_final"]}})
    rejects=mutation_checks(sample,sample_bank,rows[0],rows[1],rows[0],rows[2],sample_banks,sample_protocol)
    check(len(rejects)==6 and len(rows)==18 and len(pairs)==9 and len(zero)==3,"complete assessment grid")
    check(candidate==subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip() and
        not subprocess.check_output(["git","status","--porcelain"],cwd=ROOT,text=True).strip(),"candidate changed during assessment")
    check(suite.artifact(plan_path)==plan_identity,"plan changed during assessment")
    # Raw prediction witnesses remain in the content-bound reports; keep this assessment compact.
    for row in rows:del row["evaluation_values"]
    summary={"schema":"maml-learning-assessment-v1","status":"passed","candidate":candidate,"plan":plan_identity,
        "reader_sha256":sha(pathlib.Path(__file__)),"suite_sha256":sha(ROOT/"tools/run-higher-order-workloads.py"),
        "checkpoint_reader_sha256":sha(ROOT/"tools/verify-application-checkpoints.py"),"binary":suite.artifact(ROOT/"target/release/examples/maml"),
        "inspect_only":args.inspect_only,"counts":counts,"fresh_process_seconds":fresh_seconds,"assessment_seconds":time.monotonic()-started,
        "baseline_parity":parity,"zero_update_validation":zero,"curves":curve,"paired_episodes":pairs,
        "paired_seeds":across_seeds,"cases":rows,"mutation_rejections":rejects,
        "all_case_seconds":math.fsum(r["runtime"]["seconds"] for r in rows),
        "peak_wait4_rss_kib":max(r["runtime"]["wait4_peak_rss_kib"] for r in rows),"memory_scope":suite.MEMORY_SCOPE,
        "uncertainty":"Episode normal intervals condition on the trained model. Three paired seeds use descriptive t(2) intervals; training and evaluation-bank variation are combined. No query-level independence assumption.",
        "scope":"5-way 1-shot, four-channel model, fixed SGD/episodes. 5000 updates primary; earlier checkpoints descriptive. Zero-update baseline is validation only. No test-based selection or claim of universal exact-MAML superiority."}
    suite.write(args.output,summary)
    print(json.dumps({"summary":str(args.output),"status":"passed","counts":counts,"all_case_seconds":summary["all_case_seconds"],"primary":across_seeds[-1]}),flush=True)

if __name__=="__main__":main()
