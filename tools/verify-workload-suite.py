#!/usr/bin/env python3
"""Regression gate for suite receipt inputs, corruption rejection and watchdogs.

Uses exactly two fresh application invocations plus two tiny resource probes.
The caller supplies a qualified learned-state recurrence inverse checkpoint.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import pathlib
import shutil
import subprocess
import sys

ROOT=pathlib.Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("workload_suite",ROOT/"tools/run-higher-order-workloads.py")
suite=importlib.util.module_from_spec(spec);spec.loader.exec_module(suite)
check=suite.check;write=suite.write;sha=suite.sha

def inspect_reports(paths,out):
    catalog,cases=suite.load_catalog(ROOT/"tools/higher-order-workloads.json");by_id={c["id"]:c for c in cases}
    accepted=[];rejections=[];inputs={}
    def rejected(name,action,diagnostic):
        try:action()
        except AssertionError as error:
            check(diagnostic in str(error),name+" wrong rejection")
            rejections.append({"check":name,"diagnostic":str(error)});return
        raise AssertionError(name+" unexpectedly accepted")
    for path in paths:
        summary=json.loads(path.read_text());check(summary["status"]=="passed","input summary did not pass")
        inputs[str(path)]=sha(path)
        for row in summary["cases"]:
            case=by_id[row["id"]];check(case["id"] not in accepted,"duplicate inspected case")
            for item in [row["receipt"],*row["artifacts"].values()]:
                check(item is not None and sha(pathlib.Path(item["path"]))==item["sha256"],"saved artifact hash")
            limits={**catalog["limits"],"seconds":catalog["profiles"][summary["profile"]]["case_seconds"]}
            ctx=suite.context(catalog,case,limits);state=pathlib.Path(row["artifacts"]["checkpoint"]["path"])
            report=json.loads(pathlib.Path(row["artifacts"]["report"]["path"]).read_text())
            suite.validate_report(report,state,case,ctx);payload=suite.checkpoint(state)["payload"]
            accepted.append(case["id"])
            if case.get("vary"):
                bad=copy.deepcopy(report);field=case["vary"]["option"][2:].replace("-","_")
                cfg=bad if case["program"]=="maml" else bad["configuration"];cfg[field]=int(case["vary"]["from"])
                rejected(case["id"]+"-wrong-setting",lambda:suite.validate_settings(bad,payload,case),"requested setting: "+field)
            if case["id"] in ["omniglot-5shot","omniglot-fomaml"]:
                bad=copy.deepcopy(report);bad["method"]="exact MAML" if report["method"]=="FOMAML" else "FOMAML"
                rejected(case["id"]+"-wrong-method",lambda:suite.validate_settings(bad,payload,case),"requested MAML method")
    check(set(accepted)==set(by_id) and len(rejections)==12,"all registered settings and controls inspected")
    result={"status":"passed","application_processes":0,"accepted_cases":accepted,"rejected_mutations":rejections,
        "inputs":inputs,"runner_sha256":sha(ROOT/"tools/run-higher-order-workloads.py"),"gate_sha256":sha(pathlib.Path(__file__)),
        "candidate":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()}
    write(out/"inspection.json",result)
    print(json.dumps({"status":"passed","accepted_cases":len(accepted),"rejected_mutations":len(rejections),"application_processes":0}))
    return 0

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=pathlib.Path,required=True)
    parser.add_argument("--checkpoint",type=pathlib.Path)
    parser.add_argument("--inspect-reports",type=pathlib.Path,nargs="+",help="reinspect all saved cases and reject setting mutations; no child processes")
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    check(not subprocess.check_output(["git","status","--porcelain"],cwd=ROOT,text=True).strip(),"freeze clean candidate")
    if args.inspect_reports:return inspect_reports(args.inspect_reports,out)
    check(args.checkpoint is not None,"--checkpoint is required for the receipt/watchdog gate")
    catalog,cases=suite.load_catalog(ROOT/"tools/higher-order-workloads.json")
    check(sum("smoke" in c["profiles"] for c in cases)==14 and sum("scaling" in c["profiles"] for c in cases)==10,"finite registry")
    base=next(c for c in cases if c["id"]=="inverse-recurrence-learned")
    limits={**catalog["limits"],"seconds":catalog["profiles"]["smoke"]["case_seconds"]}
    original=args.checkpoint.read_bytes();state=suite.checkpoint(args.checkpoint)
    check(state["payload"]["completed_updates"]==3 and len(state["payload"]["parameters"])==3,"qualified learned-state fixture")
    corrupted=copy.deepcopy(state);corrupted["payload"]["parameters"].pop()
    corrupted["payload_sha256"]=suite.digest(corrupted["payload"]);bad_bytes=suite.checks.pretty(corrupted)
    immutable=out/"inputs";immutable.mkdir()
    for name,contents in [("valid.json",original),("invalid.json",bad_bytes),("mutable.json",bad_bytes)]:
        with (immutable/name).open("xb") as stream:stream.write(contents)
    case=copy.deepcopy(base);case["id"]="same-path-input-regression"
    case["argv"]=suite.checks.replace_option(case["argv"],"--iterations",4)+["--resume",str(immutable/"mutable.json")]
    case["expect"]={"reject":"checkpoint parameter count"};bad_ctx=suite.context(catalog,case,limits)
    negative,_,a=suite.execute(case,bad_ctx,out,catalog)
    _,_,b=suite.execute(case,bad_ctx,out,catalog,inspect_only=True)
    check((a,b)==("executed","reused"),"unchanged negative input reuse")
    (immutable/"mutable.json").write_bytes(original)
    case["expect"]={"success":True};good_ctx=suite.context(catalog,case,limits)
    check(good_ctx["key"]!=bad_ctx["key"],"same-path content change must change identity")
    positive,report,c=suite.execute(case,good_ctx,out,catalog)
    check(c=="executed" and positive["runtime"]["exit_code"]==0,"changed valid input must execute")
    check(negative["runtime"]["exit_code"]!=0,"invalid input should reject")
    alias=copy.deepcopy(case);alias["argv"]=suite.checks.replace_option(alias["argv"],"--resume",immutable/"valid.json")
    alias_ctx=suite.context(catalog,alias,limits);check(alias_ctx["key"]==good_ctx["key"],"identical bytes at another path")
    _,_,d=suite.execute(alias,alias_ctx,out,catalog,inspect_only=True);check(d=="reused","content identity reuse")
    check(sha(pathlib.Path(negative["input_snapshots"]["resume"]["path"]))==hashlib.sha256(bad_bytes).hexdigest(),"immutable rejected input")
    check(sha(pathlib.Path(positive["input_snapshots"]["resume"]["path"]))==hashlib.sha256(original).hexdigest(),"immutable valid input")
    results=[{"check":"resume-content-change-and-snapshot","status":"passed","negative_identity":bad_ctx["key"],"positive_identity":good_ctx["key"],
        "application_processes":2,"unchanged_reuses":2}]
    def rejected(name,action,diagnostic):
        try:action()
        except AssertionError as error:
            check(diagnostic in str(error),name+" wrong diagnostic: "+str(error))
            results.append({"check":name,"status":"passed","diagnostic":str(error)});return
        raise AssertionError(name+" unexpectedly accepted")
    fault=out/"corrupt-output";fault.mkdir();shadow=copy.deepcopy(positive)
    for kind,item in shadow["artifacts"].items():
        destination=fault/pathlib.Path(item["path"]).name;shutil.copyfile(item["path"],destination);item["path"]=str(destination)
    for flag,kind in [("--output","report"),("--checkpoint","checkpoint")]:
        shadow["command"]=suite.checks.replace_option(shadow["command"],flag,shadow["artifacts"][kind]["path"])
    tampered=pathlib.Path(shadow["artifacts"]["report"]["path"])
    with tampered.open("ab") as stream:stream.write(b" ")
    write(fault/"receipt.json",shadow)
    rejected("corrupted-output-hash",lambda:suite.inspect(shadow,case,good_ctx),"report artifact changed")
    fault=out/"unexpected-output";fault.mkdir();shadow=copy.deepcopy(negative)
    for flag,name in [("--output","report.json"),("--checkpoint","checkpoint.json")]:
        shadow["command"]=suite.checks.replace_option(shadow["command"],flag,fault/name)
    (fault/"report.json").write_text("{}\n")
    write(fault/"receipt.json",shadow)
    negative_case=copy.deepcopy(case);negative_case["expect"]={"reject":"checkpoint parameter count"}
    rejected("negative-output-presence",lambda:suite.inspect(shadow,negative_case,bad_ctx),"report artifact presence changed")
    changed=copy.deepcopy(good_ctx);changed["identity"]["application_sources"]["examples/scientific/inverse.rs"]="0"*64
    changed["key"]=suite.digest(changed["identity"])
    rejected("changed-source-identity",lambda:suite.inspect(positive,case,changed),"execution identity changed")
    changed=copy.deepcopy(good_ctx);changed["identity"]["binary"]["sha256"]="0"*64
    changed["key"]=suite.digest(changed["identity"])
    rejected("changed-binary-identity",lambda:suite.inspect(positive,case,changed),"execution identity changed")
    fixture=out/"dataset-input";fixture.mkdir();data=fixture/"data.bin";data.write_bytes(b"original-data")
    tiny=copy.deepcopy(catalog);relative=str(data.relative_to(ROOT))
    tiny["datasets"]["fixture"]={"root":str(fixture.relative_to(ROOT)),"files":{relative:sha(data)}}
    data_case=copy.deepcopy(case);data_case["dataset"]="fixture"
    suite.context(tiny,data_case,limits);data.write_bytes(b"changed-data")
    rejected("changed-dataset-content",lambda:suite.context(tiny,data_case,limits),"dataset changed")
    missing=copy.deepcopy(case);missing["argv"]=suite.checks.replace_option(missing["argv"],"--iterations",5)
    missing_ctx=suite.context(catalog,missing,limits)
    rejected("inspect-only-missing-case",lambda:suite.execute(missing,missing_ctx,out,catalog,inspect_only=True),"missing execution")
    wall_limits={**limits,"seconds":.15}
    wall=suite.bounded_process([sys.executable,"-c","import time; time.sleep(5)"],out/"wall-limit.log",wall_limits)
    check(wall["budget_exceeded"]=="wall_seconds" and wall["exit_code"]!=0,"wall watchdog termination")
    results.append({"check":"wall-limit","status":"passed","runtime":wall})
    rss_limits={**limits,"seconds":2,"rss_mib":8,"address_space_mib":128}
    rss=suite.bounded_process([sys.executable,"-c","import time; data=bytearray(32*1024*1024); time.sleep(5)"],out/"rss-limit.log",rss_limits)
    check(rss["budget_exceeded"]=="rss_mib" and rss["exit_code"]!=0,"RSS watchdog termination")
    results.append({"check":"rss-limit","status":"passed","runtime":rss})
    artifacts={str(p.relative_to(ROOT)):sha(p) for p in sorted(out.rglob("*")) if p.is_file()}
    result={"status":"passed","candidate":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        "runner_sha256":sha(ROOT/"tools/run-higher-order-workloads.py"),"gate_sha256":sha(pathlib.Path(__file__)),
        "application_processes":2,"resource_probe_processes":2,"checks":results,"artifacts":artifacts,
        "boundary":"Only suite behavior is tested here; prior mathematical and replay gates are not rerun."}
    write(out/"verification.json",result)
    print(json.dumps({"status":"passed","checks":len(results),"application_processes":2,"resource_probe_processes":2,
        "result":str(out/"verification.json")}))
    return 0

if __name__=="__main__":sys.exit(main())
