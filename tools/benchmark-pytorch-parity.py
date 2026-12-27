"""Time PyTorch operations on the standalone parity suite's saved inputs."""
import argparse
import json
from pathlib import Path
import runpy
import statistics
import sys
import time

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda", "hip", "both"], default="cpu")
    parser.add_argument("--ordinal", type=int)
    parser.add_argument("--case")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--iterations", type=int, default=50)
    args = parser.parse_args()
    if min(args.threads, args.samples, args.iterations) < 1 or args.warmup < 0:
        parser.error("threads/samples/iterations must be positive; warmup nonnegative")
    devices = ["cpu", "cuda"] if args.device == "both" else [args.device]
    if args.device == "cpu" and args.ordinal is not None:
        parser.error("--ordinal requires a GPU benchmark")
    if args.device != "cpu":
        # ROCm also uses torch.cuda. Don't let a CUDA build stand in for a HIP row.
        backend = "hip" if torch.version.hip else "cuda"
        if backend not in devices or not torch.cuda.is_available():
            parser.error(f"no matching PyTorch GPU for {args.device}")
        ordinal = args.ordinal if args.ordinal is not None else 0
        if not 0 <= ordinal < torch.cuda.device_count():
            parser.error("invalid GPU ordinal")
        torch.cuda.set_device(ordinal)
    torch.set_num_threads(args.threads)
    torch.set_default_dtype(torch.float32)
    torch.backends.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    forward = runpy.run_path(str(Path(__file__).with_name("generate-pytorch-parity.py")))["forward"]
    suite = json.loads((args.suite / "manifest.json").read_text())
    if suite["version"] != 1:
        parser.error("unsupported suite version")
    cases = [case for case in suite["cases"] if args.case is None or case["name"] == args.case]
    if not cases:
        parser.error("no cases selected")
    print("PYTORCH_BENCH_REFERENCE " + json.dumps({
        "torch": torch.__version__, "git": torch.version.git_version,
        "threads": torch.get_num_threads(), "devices": devices,
        "cuda_device": torch.cuda.get_device_name() if args.device != "cpu" else None,
        "suite": str(args.suite), "cases": len(cases)}))
    with torch.inference_mode():
        for device in devices:
            target = "cuda" if device == "hip" else device
            eligible = False
            for case in cases:
                def load(file):
                    tensor = torch.from_numpy(np.load(args.suite / file, allow_pickle=False))
                    if case.get("bf16_bits"):
                        if tensor.dtype != torch.uint16:
                            raise ValueError(f"expected BF16 bits in {file}")
                        return tensor.view(torch.bfloat16)
                    return tensor

                values = {name: load(file).to(target) for name, file in case["inputs"].items()}
                if case["op"] == "matmul":
                    rank = values["input"].ndim
                    if rank not in (2, 3) or values["rhs"].ndim != rank:
                        print(f"SKIP {case['name']}: matmul timing requires two matrices or two rank-three tensors",
                              file=sys.stderr)
                        continue
                eligible = True
                if "input_columns" in case:
                    values["input"] = values["input"].narrow(1, *case["input_columns"])
                if case.get("transpose_rhs"):
                    values["rhs"] = values["rhs"].transpose(-2, -1)
                for name, value in values.items():
                    if name == "mask" and value.dtype == torch.uint8:
                        # The NPY reader uses U8; PyTorch wants bool. Convert once, outside the timer.
                        values[name] = value.bool()
                    elif name in ("indices", "targets") and value.dtype == torch.int64:
                        continue
                    elif name in ("indices", "targets", "mask") or not value.is_floating_point():
                        raise ValueError(f"unexpected dtype {value.dtype} for {name}")
                expected = load(case["expected"][device])
                dtype = values["input"].dtype
                reduced = dtype in (torch.float16, torch.bfloat16)
                precision = {}
                if reduced:
                    if expected.dtype != dtype or any(v.dtype != dtype for v in values.values()):
                        raise ValueError(f"mixed storage types: {case['name']}")
                    if target == "cuda" and case["op"] == "matmul":
                        # F32 accumulators. Only BF16 may reduce split-K partials in storage precision.
                        matmul = torch.backends.cuda.matmul
                        matmul.allow_fp16_accumulation = False
                        matmul.allow_fp16_reduced_precision_reduction = False
                        matmul.allow_bf16_reduced_precision_reduction = True
                        precision = dict(fp16_accumulation=matmul.allow_fp16_accumulation,
                                         reduced_precision_reduction=matmul.allow_fp16_reduced_precision_reduction
                                         if dtype == torch.float16 else matmul.allow_bf16_reduced_precision_reduction)

                def array(tensor):
                    return (tensor.float() if reduced else tensor).numpy()

                reference = array(expected)

                def check():
                    actual = forward(case, values).cpu()
                    if actual.dtype != expected.dtype or actual.shape != expected.shape or not np.allclose(
                            array(actual), reference, atol=case["atol"], rtol=case["rtol"],
                            equal_nan=case.get("allow_nonfinite", False)):
                        raise ValueError(f"reference correctness changed: {case['name']} on {device}")
                    return actual.dtype

                output_dtype = check()
                for _ in range(args.warmup):
                    forward(case, values)
                events = None
                if target == "cuda":
                    torch.cuda.synchronize()
                    events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                wall, gpu = [], []
                for _ in range(args.samples):
                    if events and device == "cuda":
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
                        if device == "cuda":
                            torch.cuda.nvtx.range_pop()
                check()
                print("PYTORCH_BENCH " + json.dumps({
                    "framework": "pytorch", "case": case["name"], "device": device,
                    "ordinal": torch.cuda.current_device() if target == "cuda" else None,
                    "strides": {name: list(value.stride()) for name, value in values.items()},
                    "input_shapes": {name: list(value.shape) for name, value in values.items()},
                    "input_offset": values["input"].storage_offset(),
                    "fp32_precision": torch.backends.cuda.matmul.fp32_precision,
                    "input_dtype": str(dtype), "output_dtype": str(output_dtype), **precision,
                    "shape": list(expected.shape), "warmup": args.warmup,
                    "samples": args.samples, "iterations": args.iterations,
                    "wall_us": statistics.median(wall), "wall_samples_us": wall,
                    "event_us": statistics.median(gpu) if gpu else None, "event_samples_us": gpu,
                    "scope": "tensor-call; inputs resident; output allocation included; GPU events may include host submission gaps"}))
            if not eligible:
                parser.error("no benchmark cases selected")


if __name__ == "__main__":
    main()
