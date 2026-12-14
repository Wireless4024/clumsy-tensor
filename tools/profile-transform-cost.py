#!/usr/bin/env python3
"""Uncomment cpu_profile's test attribute in an otherwise clean checkout. Leave the edit unstaged."""
import argparse,hashlib,json,os,platform,shutil,statistics,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
CONFIGS=[
    ("cpu-f64","","cpu_profile"),
]
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT).decode().rstrip("\n")
def identity():
    return {"head":git("rev-parse","HEAD"),"tree":git("rev-parse","HEAD^{tree}"),
        "status":git("status","--porcelain","--untracked-files=normal"),"diff_sha256":hashlib.sha256(subprocess.check_output(["git","diff","HEAD","--binary"],cwd=ROOT)).hexdigest()}

def check_registration(candidate):
    path = "clumsy-tensor/tests/transform_cost.rs"
    if candidate["status"] != f" M {path}" or git("diff", "--summary", "HEAD"):
        raise SystemExit(f"Expected only the unstaged cpu_profile registration edit in {path}")

    # The registration and the measured workload live in the same file.
    original = subprocess.check_output(["git", "show", f"{candidate['head']}:{path}"], cwd=ROOT)
    disabled = b"// #[clumsy_compute_macros::test]\n#[allow(dead_code)]\nasync fn cpu_profile("
    expected = original.replace(disabled, disabled.removeprefix(b"// "))
    if original.count(disabled) != 1 or (ROOT / path).read_bytes() != expected:
        raise SystemExit(f"Uncomment only the test attribute above cpu_profile in {path}")

def write(path,value):
    path.write_text(json.dumps(value,indent=2)+"\n")
def summarize(paths):
    output=[]
    for path in paths:
        records=[json.loads(line) for line in path.read_text().splitlines()]
        rows=[r for r in records if r["event"]=="request"]
        assert all(r["valid"] for r in rows),"invalid request; performance evidence rejected"
        for case in sorted({r["case"] for r in rows}):
            selected=[r for r in rows if r["case"]==case]
            sample=[r for r in selected if r["phase"]=="sample"]
            pairs={}
            for row in sample:
                arms=pairs.setdefault(row["phase_index"],{})
                assert row["variant_index"] not in arms
                arms[row["variant_index"]]=row
            complete=[v for _,v in sorted(pairs.items()) if set(v)=={0,1}]
            ratios=[p[0]["completed_ns"]/p[1]["completed_ns"] for p in complete]
            arm_stats={}
            for arm in (0,1):
                records_for_arm=[p[arm] for p in complete]
                arm_stats[str(arm)]={metric:{"median":statistics.median(values),"min":min(values),"max":max(values),"raw":values}
                    for metric in ("api_ns","drain_ns","completed_ns")
                    if (values:=[r[metric] for r in records_for_arm])}
            row=selected[0]
            outcome="inconclusive"
            if len(complete)==5:
                a=arm_stats["0"]["completed_ns"];b=arm_stats["1"]["completed_ns"];median=statistics.median(ratios)
                if max(a["raw"])<min(b["raw"]) and median<=1/1.1:outcome="variant_0_consistent"
                if max(b["raw"])<min(a["raw"]) and median>=1.1:outcome="variant_1_consistent"
            output.append({**{k:row[k] for k in ("domain","case","kind","n","k","nested","graph")},
                "paired_samples":len(complete),"paired_ratios_0_over_1":ratios,
                "median_paired_ratio":statistics.median(ratios) if ratios else None,
                "variant_0_wins":sum(x<1 for x in ratios),"variant_1_wins":sum(x>1 for x in ratios),
                "arms":arm_stats,"outcome":outcome})
    return output
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path,help="new ignored directory, e.g. target/transform-cost-run")
    parser.add_argument("--budget-seconds",type=float,default=480)
    args=parser.parse_args()
    assert 0<args.budget_seconds<=480,"the fixed measurement group is capped at 480 execution seconds"
    before=identity()
    check_registration(before)
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy()
    for key in ("CLUMSY_CONFIG","CLUMSY_CONFIG_GENERATE","CLUMSY_EXPECT_APPROX_DEFAULTS"):env.pop(key,None)
    env.update(CARGO_BUILD_JOBS="2",CARGO_NET_OFFLINE="true")
    state={"candidate":before,"budget_seconds":args.budget_seconds,"execution_seconds":0.,
        "platform":platform.platform(),"machine":platform.machine(),"processor":platform.processor(),
        "rustc":subprocess.check_output(["rustc","-Vv"],cwd=ROOT,env=env).decode(),"runs":[]}
    write(out/"receipt.json",state);raw_paths=[]
    for domain,features,test in CONFIGS:
        remaining=args.budget_seconds-state["execution_seconds"]
        if remaining<=0:
            state["runs"].append({"domain":domain,"status":"unmeasured-budget"});continue
        command=["cargo","test","--release","--locked","--offline","-p","clumsy-tensor",
            *(["--features",features] if features else []),
            "--test","transform_cost","--no-run","--message-format=json"]
        build_log=out/(domain+"-build.log");started=time.monotonic()
        with build_log.open("x") as stream:build=subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        run={"domain":domain,"features":features,"build_command":command,"build_seconds":time.monotonic()-started,
            "build_exit_code":build.returncode,"build_log_sha256":digest(build_log)}
        state["runs"].append(run);write(out/"receipt.json",state)
        assert build.returncode==0,build_log
        assert identity()==before,"source changed during build"
        executables=[]
        for line in build_log.read_text().splitlines():
            if not line.startswith("{"):continue
            item=json.loads(line)
            if item.get("reason")=="compiler-artifact" and item["target"]["name"]=="transform_cost" and item.get("executable"):
                executables.append(Path(item["executable"]))
        assert len(executables)==1,executables
        binary=out/(domain+"-binary");shutil.copy2(executables[0],binary)
        raw=out/(domain+".jsonl");log=out/(domain+"-run.log")
        run.update(binary_sha256=digest(binary),binary=str(binary),raw=str(raw),status="running")
        env.update(CLUMSY_TRANSFORM_COST_OUTPUT=str(raw),CLUMSY_TRANSFORM_COST_CANDIDATE=before["head"],
            CLUMSY_TRANSFORM_COST_BUDGET_MS=str(max(1,int(remaining*1000))))
        command=[str(binary),"--exact",test,"--nocapture","--test-threads=1"]
        run["execution_command"]=command;write(out/"receipt.json",state)
        print("TRANSFORM_COST_START",domain,"remaining_seconds",round(remaining,3),flush=True)
        started=time.monotonic()
        with log.open("x") as stream:execution=subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        elapsed=time.monotonic()-started;state["execution_seconds"]+=elapsed
        run.update(execution_seconds=elapsed,exit_code=execution.returncode,status="complete",log_sha256=digest(log),
            raw_sha256=digest(raw) if raw.exists() else None,source_unchanged=identity()==before)
        write(out/"receipt.json",state)
        assert execution.returncode==0,log
        assert run["source_unchanged"],"identity changed during execution"
        records=[json.loads(line) for line in raw.read_text().splitlines()]
        finish=records[-1];assert finish["event"]=="finish" and finish["ok"]
        run["finish"]=finish;raw_paths.append(raw);write(out/"receipt.json",state)
        print("TRANSFORM_COST_DONE",domain,"seconds",round(elapsed,3),"budget_expired",finish["budget_expired"],flush=True)
    state.update(source_after=identity(),overrun_seconds=max(0.,state["execution_seconds"]-args.budget_seconds))
    write(out/"receipt.json",state);write(out/"summary.json",summarize(raw_paths))
    print(json.dumps({"execution_seconds":state["execution_seconds"],"overrun_seconds":state["overrun_seconds"],"output":str(out)}),flush=True)
if __name__=="__main__":main()
