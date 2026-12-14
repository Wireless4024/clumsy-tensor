#!/usr/bin/env python3
"""Run dynamics and coefficient batches sequentially with immutable-source receipts."""
import argparse
import datetime
import hashlib
import json
import os
import pathlib
import resource
import select
import signal
import subprocess
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCES = [
    "clumsy-tensor/examples/scientific.rs", "clumsy-tensor/examples/scientific/ode.rs",
    "clumsy-tensor/examples/scientific/dynamics.rs", "clumsy-tensor/examples/scientific/coefficients.rs",
    "clumsy-tensor/examples/scientific/rollout.rs",
    "clumsy-tensor/src/autograd/jet.rs",
    "clumsy-tensor/src/autograd.rs", "clumsy-tensor/src/autograd/series.rs",
    "clumsy-tensor/tests/series.rs",
    "clumsy-tensor/src/autograd/jvp.rs", "tools/run-dynamics-workloads.py",
    "clumsy-tensor/Cargo.toml", "Cargo.lock", "rust-toolchain.toml",
]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
git = lambda *args: subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--suite", choices=["all", "verify", "train", "ladder", "coefficients", "rollout"], default="all")
    parser.add_argument("--probe-seconds", type=float, default=15.)
    parser.add_argument("--rss-mib", type=int, default=512)
    parser.add_argument("--address-space-mib", type=int, default=2048)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    assert args.probe_seconds > 0 and 0 < args.rss_mib < args.address_space_mib
    assert os.name == "posix" and pathlib.Path("/proc/self/status").is_file(), "Linux process accounting required"
    assert git("status", "--porcelain") == "", "freeze a clean candidate before execution"
    candidate = git("rev-parse", "HEAD")
    binary = ROOT / "target/release/examples/scientific"
    binary_hash = sha(binary)
    source_hashes = {p: sha(ROOT / p) for p in SOURCES}
    for p in SOURCES:
        assert (ROOT / p).read_bytes() == subprocess.check_output(["git", "-C", str(ROOT), "show", candidate + ":" + p])
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = []
    if args.suite in ["all", "verify"]:
        jobs += [
            ("verify", ["dynamics-verify"], 180., False, None),
            ("reject-regularization-order", ["neural-dynamics", "--regularization-order", "2"], 15., False, "invalid trajectory regularizer"),
            ("reject-regularization-weight", ["neural-dynamics", "--regularization-weight=NaN"], 15., False, "invalid trajectory regularizer"),
        ]
    if args.suite in ["all", "train"]:
        jobs += [("regularized-k" + str(k), ["neural-dynamics", "--regularization-order", str(k),
            "--regularization-weight", "0.001", "--order", "4", "--steps", "4", "--step-size", "0.05",
            "--width", "8", "--batch", "32", "--iterations", "20", "--seed", "73"], 180., False, None) for k in [3, 4]]
    if args.suite in ["all", "ladder"]:
        jobs += [("probe-" + case + "-order" + str(order), ["order-probe", "--probe-case", case, "--order", str(order),
            "--width", "2", "--batch", "1", "--iterations", "1", "--steps", "1", "--seed", "73"],
            args.probe_seconds, True, None) for case in ["riccati", "matrix", "neural"] for order in [1, 2, 3, 4, 6, 8]]
    if args.suite == "coefficients":
        jobs += [("coefficient-rules", ["coefficient-verify"], 180., False, None),
                 ("coefficient-dynamics", ["dynamics-verify", "--coefficient-engine", "recurrence"], 180., False, None)]
        for engine in ["graph-jvp", "recurrence"]:
            jobs += [(engine + "-regularized-k" + str(k), ["neural-dynamics", "--regularization-order", str(k),
                "--regularization-weight", "0.001", "--order", "4", "--steps", "4", "--step-size", "0.05",
                "--width", "8", "--batch", "32", "--iterations", "20", "--seed", "73",
                "--coefficient-engine", engine], 180., False, None) for k in [3, 4]]
        # Alternate engine order between configurations to reduce a fixed ordering bias.
        for case_index, case in enumerate(["riccati", "matrix", "neural"]):
            for order_index, order in enumerate([1, 2, 3, 4, 6, 8]):
                engines = ["graph-jvp", "recurrence"] if (case_index + order_index) % 2 == 0 else ["recurrence", "graph-jvp"]
                for engine in engines:
                    jobs.append((engine + "-probe-" + case + "-order" + str(order), ["order-probe", "--probe-case", case,
                        "--order", str(order), "--width", "2", "--batch", "1", "--iterations", "1", "--steps", "1",
                        "--seed", "73", "--coefficient-engine", engine, "--probe-repeats", "5", "--quiet-stages"],
                        args.probe_seconds, False, None))
    if args.suite == "rollout":
        jobs.append(("rollout-boundaries", ["rollout-verify"], 180., False, None))
        for engine in ["graph-jvp", "recurrence"]:
            jobs.append((engine + "-dynamics", ["dynamics-verify", "--coefficient-engine", engine], 180., False, None))
            for order in [2, 4]:
                jobs.append((engine + "-neural-ode-p" + str(order), ["neural-ode", "--order", str(order),
                    "--steps", "4", "--step-size", "0.05", "--width", "8", "--batch", "32",
                    "--iterations", "20", "--seed", "73", "--coefficient-engine", engine], 180., False, None))
            for k in [3, 4]:
                jobs.append((engine + "-regularized-k" + str(k), ["neural-dynamics", "--order", "4",
                    "--regularization-order", str(k), "--regularization-weight", "0.001",
                    "--steps", "4", "--step-size", "0.05", "--width", "8", "--batch", "32",
                    "--iterations", "20", "--seed", "73", "--coefficient-engine", engine], 180., False, None))
    results = []
    for name, command_args, seconds, allow_budget, expected_rejection in jobs:
        output = args.output / (name + ".json")
        log_path = args.output / (name + ".log")
        receipt_path = args.output / (name + "-execution.json")
        command = [str(binary), *command_args, "--output", str(output.resolve())]
        limits = {"wall_seconds": seconds, "rss_mib": args.rss_mib,
                  "address_space_mib": args.address_space_mib, "rss_poll_seconds": 0.02,
                  "completion_wait": "Linux pidfd readiness"}
        if args.resume and receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            assert receipt["candidate"] == candidate and receipt["binary_sha256"] == binary_hash
            assert receipt["command"] == command and receipt["limits"] == limits
            assert receipt["source_sha256"] == source_hashes and receipt["log_sha256"] == sha(log_path)
            assert receipt["result_sha256"] == (sha(output) if output.exists() else None)
            assert receipt["status"] in ["passed", "expected_rejection", "budget_exceeded"]
            results.append(receipt)
            print(json.dumps({"name": name, "status": "reused-completed-receipt"}), flush=True)
            continue
        assert not any(p.exists() for p in [output, log_path, receipt_path]), "use a new output directory or --resume"
        assert git("rev-parse", "HEAD") == candidate and git("status", "--porcelain") == ""
        assert sha(binary) == binary_hash
        env = os.environ.copy()
        for key in ["CLUMSY_CONFIG", "CLUMSY_CONFIG_GENERATE", "CLUMSY_EXPECT_APPROX_DEFAULTS"]:
            env.pop(key, None)
        def child_limits():
            maximum = args.address_space_mib * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (maximum, maximum))
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        started = datetime.datetime.now(datetime.timezone.utc).isoformat()
        start = time.monotonic()
        reason = None
        observed_rss = 0
        with log_path.open("x") as log:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, preexec_fn=child_limits)
            pidfd = os.pidfd_open(child.pid, 0)
            while True:
                pid, wait_status, usage = os.wait4(child.pid, os.WNOHANG)
                if pid:
                    break
                try:
                    status = pathlib.Path("/proc") / str(child.pid) / "status"
                    for line in status.read_text().splitlines():
                        if line.startswith("VmRSS:"):
                            observed_rss = max(observed_rss, int(line.split()[1]))
                except (FileNotFoundError, ProcessLookupError):
                    pass
                if time.monotonic() - start > seconds:
                    reason = "wall_time"
                elif observed_rss > args.rss_mib * 1024:
                    reason = "resident_memory"
                if reason:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    _, wait_status, usage = os.wait4(child.pid, 0)
                    break
                select.select([pidfd], [], [], min(0.02, max(0., seconds - (time.monotonic() - start))))
            os.close(pidfd)
            child.returncode = os.waitstatus_to_exitcode(wait_status)
        elapsed = time.monotonic() - start
        log_text = log_path.read_text()
        if reason is None and child.returncode != 0 and "memory allocation of" in log_text and "failed" in log_text:
            reason = "address_space_limit"
        report = None
        if reason:
            status = "budget_exceeded"
        elif expected_rejection and child.returncode != 0 and expected_rejection in log_text and not output.exists():
            status = "expected_rejection"
        elif not expected_rejection and child.returncode == 0 and output.exists():
            report = json.loads(output.read_text())
            status = "passed" if report["status"] in ["verified", "completed"] else "failed"
        else:
            status = "failed"
        receipt = {
            "name": name, "status": status, "candidate": candidate, "command": command, "started_at": started,
            "limits": limits, "budget_reason": reason, "exit_code": child.returncode, "elapsed_seconds": elapsed,
            "peak_rss_kib": usage.ru_maxrss, "sampled_peak_rss_kib": observed_rss,
            "rss_scope": "Linux wait4 includes pre-exec lifetime; sampled watchdog; use in-application VmHWM for post-exec address space",
            "post_exec_peak_rss_kib": report["process_memory"]["final"]["peak_rss_kib"] if report else None,
            "post_exec_rss_scope": "Application /proc/self/status VmHWM before final JSON serialization; whole address space, not graph allocation",
            "user_seconds": usage.ru_utime, "system_seconds": usage.ru_stime,
            "binary_sha256": binary_hash, "source_sha256": source_hashes,
            "log_sha256": sha(log_path), "result_sha256": sha(output) if output.exists() else None,
            "expected_rejection": expected_rejection,
        }
        assert git("rev-parse", "HEAD") == candidate and git("status", "--porcelain") == ""
        assert sha(binary) == binary_hash and {p: sha(ROOT / p) for p in SOURCES} == source_hashes
        with receipt_path.open("x") as file:
            json.dump(receipt, file, indent=2)
            file.write("\n")
        results.append(receipt)
        print(json.dumps({k: receipt[k] for k in ["name", "status", "elapsed_seconds", "peak_rss_kib", "budget_reason"]}), flush=True)
        if status == "failed" or (status == "budget_exceeded" and not allow_budget):
            print(log_text[-6000:], flush=True)
            raise SystemExit(1)
    summary = {"candidate": candidate, "binary_sha256": binary_hash, "suite": args.suite,
               "runs": [{k: r[k] for k in ["name", "status", "elapsed_seconds", "peak_rss_kib", "budget_reason"]} for r in results]}
    summary_path = args.output / ("suite-" + args.suite + ".json")
    assert not summary_path.exists(), "suite summary already complete"
    with summary_path.open("x") as file:
        json.dump(summary, file, indent=2)
        file.write("\n")
    print(json.dumps({"status": "suite_complete", "runs": len(results), "summary": str(summary_path)}), flush=True)

if __name__ == "__main__":
    main()
