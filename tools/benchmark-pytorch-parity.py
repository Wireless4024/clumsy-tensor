"""Time PyTorch non-GEMM operations on the standalone parity suite's saved inputs."""
import argparse
import json
from pathlib import Path
import runpy
import statistics
import time

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda", "both"], default="cpu")
    parser.add_argument("--case")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--iterations", type=int, default=50)
    args = parser.parse_args()
    if min(args.threads, args.samples, args.iterations) < 1 or args.warmup < 0:
        parser.error("threads/samples/iterations must be positive; warmup nonnegative")
    devices = ["cpu", "cuda"] if args.device == "both" else [args.device]
    if "cuda" in devices and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    torch.set_num_threads(args.threads)
    torch.set_default_dtype(torch.float32)
    torch.backends.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    forward = runpy.run_path(str(Path(__file__).with_name("generate-pytorch-parity.py")))["forward"]
    suite = json.loads((args.suite / "manifest.json").read_text())
    if suite["version"] != 1:
        parser.error("unsupported suite version")
    cases = [case for case in suite["cases"] if case["op"] != "matmul"
             and (args.case is None or case["name"] == args.case)]
    if not cases:
        parser.error("no non-GEMM cases selected")
    print("PYTORCH_BENCH_REFERENCE " + json.dumps({
        "torch": torch.__version__, "git": torch.version.git_version,
        "threads": torch.get_num_threads(), "devices": devices,
        "cuda_device": torch.cuda.get_device_name(0) if "cuda" in devices else None,
        "suite": str(args.suite), "cases": len(cases)}))
    with torch.inference_mode():
        for device in devices:
            for case in cases:
                values = {name: torch.from_numpy(np.load(args.suite / file, allow_pickle=False)).to(device)
                          for name, file in case["inputs"].items()}
                if any(value.dtype not in ((torch.int64,) if name in ("indices", "targets")
                                           else (torch.float32, torch.float64)) for name, value in values.items()):
                    raise ValueError("benchmark inputs must be F32/F64 with I64 indices/targets")
                expected = np.load(args.suite / case["expected"][device], allow_pickle=False)

                def check():
                    actual = forward(case, values).cpu().numpy()
                    if actual.dtype != expected.dtype or actual.shape != expected.shape or not np.allclose(
                            actual, expected, atol=case["atol"], rtol=case["rtol"],
                            equal_nan=case.get("allow_nonfinite", False)):
                        raise ValueError(f"reference correctness changed: {case['name']} on {device}")

                check()
                for _ in range(args.warmup):
                    forward(case, values)
                events = None
                if device == "cuda":
                    torch.cuda.synchronize()
                    events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                wall, gpu = [], []
                for _ in range(args.samples):
                    if events:
                        torch.cuda.nvtx.range_push("parity/" + case["name"])
                    start = time.perf_counter_ns()
                    if events:
                        events[0].record()
                    for _ in range(args.iterations):
                        forward(case, values)
                    if events:
                        events[1].record()
                        torch.cuda.synchronize()
                    wall.append((time.perf_counter_ns() - start) / (1000 * args.iterations))
                    if events:
                        gpu.append(events[0].elapsed_time(events[1]) * 1000 / args.iterations)
                        torch.cuda.nvtx.range_pop()
                check()
                print("PYTORCH_BENCH " + json.dumps({
                    "framework": "pytorch", "case": case["name"], "device": device,
                    "input_dtype": str(values["input"].dtype),
                    "shape": list(expected.shape), "warmup": args.warmup,
                    "samples": args.samples, "iterations": args.iterations,
                    "wall_us": statistics.median(wall), "wall_samples_us": wall,
                    "event_us": statistics.median(gpu) if gpu else None, "event_samples_us": gpu,
                    "scope": "tensor-call; inputs resident; output allocation included; CUDA events may include host submission gaps"}))


if __name__ == "__main__":
    main()
