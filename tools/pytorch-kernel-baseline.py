"""Collect immutable PyTorch references from suite assets; compare without PyTorch.

The suite owns workloads and exact input generation. This adapter owns the
PyTorch invocation, not a CUDA/HIP loader. Add reference recipes explicitly;
never infer an operation or argument ABI from an exported symbol's spelling.
"""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import time


SCHEMA = 1
KIND = "pytorch-kernel-baseline"
DTYPES = {"f32": "<f4", "f64": "<f8"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def identity(value):
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def read_json(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as source:
        return [json.loads(line) for line in source if line.strip()]


def emit(output, value):
    output.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
    output.flush()


def new_run(path, manifest):
    path.mkdir(parents=True, exist_ok=False)
    with (path / "run.json").open("x") as output:
        emit(output, manifest)


def suite_run(path, mode):
    manifest = read_json(path / "run.json")
    require(manifest.get("schema_version") == SCHEMA and
            manifest.get("package") == "clumsy-tensor-benchmark", "not a supported kernel-suite run")
    require(manifest.get("mode") == mode, f"expected a {mode} suite run: {path}")
    data = rows(path / ("timings.jsonl" if mode == "timing" else "correctness.jsonl"))
    require(len(data) == manifest["planned_cases"], f"incomplete suite run: {path}")
    return manifest, data


def workload(row):
    """No Clumsy executable, export variant or output bits enter reference identity."""
    require(row["recipe"] == "add-v1" and row["numerical_contract"] == "native_add",
            "no PyTorch reference recipe for this workload")
    require(row["case"]["dtype"] in DTYPES, "unsupported add dtype")
    require(len(row["inputs"]) == 2, "add needs two input layouts")
    check = row["correctness"]
    return {"recipe": "add-v1", "reference_recipe": "torch-add-out-v1",
            "dtype": row["case"]["dtype"], "inputs": row["inputs"],
            "input_sha256": [check["lhs_backing_sha256"], check["rhs_backing_sha256"]],
            "output_shape": row["output_shape"], "numerical_contract": "native_add"}


def source_groups(data):
    groups, excluded = {}, []
    for row in data:
        if row["status"] not in ("passed", "failed") or row["recipe"] != "add-v1":
            excluded.append({"status": "unsupported", "source_case_id": row["case_id"],
                             "entrypoint": row["entrypoint"], "source_status": row["status"],
                             "reason": row.get("reason", "no exported assets/reference recipe")})
            continue
        spec = workload(row)
        key = identity(spec)
        group = groups.setdefault(key, {"workload_id": key, "workload": spec, "source": row, "members": []})
        group["members"].append({"case_id": row["case_id"], "module": row["module"],
                                 "entrypoint": row["entrypoint"]})
    return list(groups.values()), excluded


def baseline_index(paths):
    index = {}
    for path in paths:
        manifest = read_json(path / "run.json")
        require(manifest.get("kind") == KIND and manifest.get("schema_version") == SCHEMA,
                f"not a supported PyTorch baseline: {path}")
        mode = manifest["mode"]
        require(mode in ("timing", "correctness"), "unsupported baseline mode")
        data = rows(path / ("timings.jsonl" if mode == "timing" else "correctness.jsonl"))
        require(len(data) == manifest["planned_results"], f"incomplete baseline: {path}")
        for row in data:
            if row["status"] != ("measured" if mode == "timing" else "generated"):
                continue
            key = (manifest["reference_id"], row["workload_id"], mode)
            require(key not in index, f"duplicate baseline workload; select one run: {key}")
            index[key] = (row, manifest, path)
    return index


def asset_bytes(root, record):
    relative = Path(record["path"])
    require(not relative.is_absolute() and ".." not in relative.parts, "asset path must be run-relative")
    data = (root / relative).read_bytes()
    require(len(data) == record["bytes"] and digest(data) == record["sha256"],
            f"asset size/hash mismatch: {relative}")
    return data


def save_asset(root, data):
    sha256 = digest(data)
    directory = root / "assets"
    directory.mkdir(exist_ok=True)
    relative = f"assets/{sha256}.bin"
    path = root / relative
    if path.exists():
        require(digest(path.read_bytes()) == sha256, "existing reference asset differs")
    else:
        with path.open("xb") as output:
            output.write(data)
    return {"path": relative, "sha256": sha256, "bytes": len(data)}


def reference_execution(torch, backend, ordinal):
    require(("hip" if torch.version.hip else "cuda") == backend,
            f"this PyTorch build is not the requested {backend} backend")
    require(torch.cuda.is_available(), f"PyTorch {backend} device execution is unavailable")
    torch.set_num_threads(1)
    torch.backends.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    properties = torch.cuda.get_device_properties(ordinal)
    driver_inventory = None
    if backend == "cuda" and shutil.which("nvidia-smi"):
        result = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv"],
                                check=True, capture_output=True, text=True, timeout=10)
        driver_inventory = [{k.strip(): v.strip() for k, v in row.items()}
                            for row in csv.DictReader(io.StringIO(result.stdout))]
    environment = {name: value for name in (
        "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL",
        "CUDA_LAUNCH_BLOCKING", "HIP_LAUNCH_BLOCKING", "AMD_SERIALIZE_KERNEL", "AMD_SERIALIZE_COPY",
        "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "DEBUG_HIP_MEM_POOL_VMHEAP")
        if (value := os.environ.get(name)) is not None}
    return {"backend": backend, "torch": torch.__version__, "torch_git": torch.version.git_version,
            "cuda_runtime": torch.version.cuda, "hip_runtime": torch.version.hip,
            "device": {"name": properties.name, "ordinal": ordinal,
                       "uuid": str(properties.uuid) if hasattr(properties, "uuid") else None,
                       "total_memory": properties.total_memory},
            "driver_inventory": driver_inventory, "platform": platform.platform(),
            "environment": environment, "fp32_precision": "ieee", "autocast": False,
            "grad_enabled": False, "threads": 1}


def collect_case(torch, np, group, source, destination, mode, ordinal, protocol, backend):
    row, spec = group["source"], group["workload"]
    assets = row.get("assets", {})
    require(assets.get("format") == "raw-le-v1", "rerun suite correctness with --export-assets")
    dtype = np.dtype(DTYPES[spec["dtype"]])
    host = []
    for name, sha256 in zip(("lhs", "rhs"), spec["input_sha256"]):
        require(assets[name]["sha256"] == sha256, "asset differs from suite correctness identity")
        host.append(np.frombuffer(asset_bytes(source, assets[name]), dtype=dtype).copy())
    stream = torch.cuda.Stream(device=ordinal)
    with torch.inference_mode(), torch.cuda.device(ordinal), torch.cuda.stream(stream):
        backings = [torch.from_numpy(value).to(device=f"cuda:{ordinal}") for value in host]
        inputs = [value.as_strided(layout["shape"], layout["strides"], layout["offset"])
                  for value, layout in zip(backings, spec["inputs"])]
        output = torch.empty(spec["output_shape"], dtype=inputs[0].dtype, device=f"cuda:{ordinal}")

        def invoke():
            torch.add(inputs[0], inputs[1], out=output)

        if mode == "correctness":
            invoke()
            stream.synchronize()
            actual = output.cpu().numpy().reshape(-1)
            require(assets["output"]["sha256"] == row["correctness"]["output_sha256"],
                    "source output asset differs from correctness identity")
            expected = np.frombuffer(asset_bytes(source, assets["output"]), dtype=dtype)
            require(actual.shape == expected.shape, "reference output extent differs")
            bits = np.dtype("<u4" if spec["dtype"] == "f32" else "<u8")
            different = actual.view(bits) != expected.view(bits)
            mismatches = int(np.count_nonzero(different))
            return {"status": "generated", "output": save_asset(destination, actual.tobytes()),
                    "criterion": "bit_exact", "source_comparison": {"case_id": row["case_id"], "passed": mismatches == 0,
                    "mismatches": mismatches, "checked": int(actual.size)}}
        for _ in range(protocol["warmup"]):
            invoke()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(protocol["repetitions"]):
                invoke()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(stream)
        graph.replay()
        end.record(stream)
        end.synchronize()
        samples = []
        for _ in range(protocol["samples"]):
            start.record(stream)
            graph.replay()
            end.record(stream)
            end.synchronize()
            samples.append(start.elapsed_time(end) * 1000 / protocol["repetitions"])
        require(all(math.isfinite(value) and value > 0 for value in samples), "invalid device timing")
        return {"status": "measured", "timing": {**protocol, "method": f"{backend}_graph_device_time",
                "sample_mean_us": samples, "median_us": statistics.median(samples),
                "min_us": min(samples), "max_us": max(samples),
                "correctness": "unqualified; join separate reference correctness",
                "scope": "device interval around serial graph replay; allocation, preparation and readback excluded"}}


def collect(args):
    import numpy as np
    import torch

    source = args.suite.resolve()
    manifest, data = suite_run(source, "correctness")
    groups, excluded = source_groups(data)
    execution = reference_execution(torch, args.backend, args.ordinal)
    reference_id = identity(execution)
    protocol = {name: getattr(args, name) if getattr(args, name) is not None else manifest["protocol"][name]
                for name in ("warmup", "repetitions", "samples")}
    require(protocol["warmup"] >= 0 and protocol["repetitions"] > 0 and protocol["samples"] > 0,
            "warmup must be nonnegative; repetitions and samples must be positive")
    protocol["priming_batches"] = 1
    previous = baseline_index(args.reuse)
    pending, reused = [], []
    for group in groups:
        prior = previous.get((reference_id, group["workload_id"], args.mode))
        if prior:
            if args.mode == "timing":
                require(prior[0]["timing"]["repetitions"] == protocol["repetitions"],
                        "reused baseline has a different graph batch size")
            reused.append({"workload_id": group["workload_id"], "baseline": str(prior[2].resolve())})
        else:
            pending.append(group)
    metadata = {"schema_version": SCHEMA, "kind": KIND, "mode": args.mode,
                "run_id": str(time.time_ns()), "reference_id": reference_id, "execution": execution,
                "tool_sha256": digest(Path(__file__).read_bytes()), "python": sys.version,
                "numpy": np.__version__, "source_run": str(source),
                "source_manifest_sha256": digest((source / "run.json").read_bytes()),
                "protocol": protocol, "planned_results": len(pending) + len(excluded), "reused": reused,
                "max_allocation_bytes": args.max_allocation_bytes,
                "gpu_concurrency": "operator must reserve the physical GPU; no overlapping measurements"}
    new_run(args.output, metadata)
    with (args.output / "inventory.jsonl").open("x") as output:
        for entry in rows(source / "inventory.jsonl"):
            selected = [group["workload_id"] for group in groups if any(
                member["module"] == entry["module"] and member["entrypoint"] == entry["entrypoint"]
                for member in group["members"])]
            emit(output, {**entry, "reference_workloads": selected,
                          "reference_coverage": "recipe_mapped" if selected else "pending"})
    counts = Counter()
    filename = "timings.jsonl" if args.mode == "timing" else "correctness.jsonl"
    failed = False
    with (args.output / filename).open("x") as output:
        for record in excluded:
            emit(output, record)
            counts[record["status"]] += 1
        for group in pending:
            record = {key: group[key] for key in ("workload_id", "workload", "members")}
            record["reference_id"] = reference_id
            try:
                allocation = group["source"]["allocation_bytes"]
                if args.max_allocation_bytes is not None and allocation > args.max_allocation_bytes:
                    result = {"status": "blocked", "reason": f"payload {allocation} exceeds explicit limit"}
                else:
                    result = collect_case(torch, np, group, source, args.output, args.mode,
                                          args.ordinal, protocol, args.backend)
            except Exception as error:
                emit(output, {**record, "status": "error", "reason": str(error)})
                raise
            record.update(result)
            emit(output, record)
            counts[record["status"]] += 1
            failed |= record.get("source_comparison", {}).get("passed") is False
            print(f"{record['status']} {group['workload_id'][:12]}", file=sys.stderr)
    print(json.dumps({"output": str(args.output), "results": dict(counts), "reused": len(reused)}))
    return int(failed)


def compare(args):
    timing, measured = suite_run(args.timing, "timing")
    correctness, checked = suite_run(args.correctness, "correctness")
    require(timing["execution_id"] == correctness["execution_id"], "Clumsy execution identities differ")
    checks = {}
    for row in checked:
        if "validation_key" in row:
            require(row["validation_key"] not in checks, "duplicate Clumsy correctness identity")
            checks[row["validation_key"]] = row
    baseline = baseline_index(args.baseline)
    references = {key[0] for key in baseline}
    require(len(references) == 1, "select baselines from exactly one PyTorch execution identity")
    reference_id = next(iter(references))
    new_run(args.output, {"schema_version": SCHEMA, "kind": "kernel-baseline-comparison",
                         "timing": str(args.timing.resolve()), "correctness": str(args.correctness.resolve()),
                         "baselines": [str(path.resolve()) for path in args.baseline],
                         "reference_id": reference_id,
                         "device_match": "backend and device name; Clumsy does not attest UUID/driver version"})
    counts = Counter()
    with (args.output / "comparisons.jsonl").open("x") as output:
        for row in measured:
            result = {key: row[key] for key in ("case_id", "case", "module", "entrypoint")}
            result["status"] = row["status"]
            if row["status"] == "measured":
                check = checks.get(row.get("validation_key"))
                if check is None or check["status"] != "passed":
                    result.update(status="unqualified", reason="missing/passing matching Clumsy correctness required")
                else:
                    key = identity(workload(check))
                    result["workload_id"] = key
                    reference = baseline.get((reference_id, key, "timing"))
                    expected = baseline.get((reference_id, key, "correctness"))
                    if reference is None or expected is None:
                        result.update(status="unqualified", reason="missing PyTorch timing or correctness workload")
                    elif (reference[1]["execution"]["backend"] != timing["backend"] or
                          reference[1]["execution"]["device"]["name"] != timing["execution"]["name"]):
                        result.update(status="unqualified", reason="GPU backend/name differs")
                    elif (reference[0]["timing"]["method"] != row["timing"]["method"] or
                          reference[0]["timing"]["repetitions"] != row["timing"]["repetitions"]):
                        result.update(status="unqualified", reason="device timing method or graph batch size differs")
                    elif expected[0]["output"]["sha256"] != check["correctness"]["output_sha256"]:
                        result.update(status="parity_failed", reason="Clumsy output differs from actual PyTorch bits")
                    else:
                        ours, theirs = row["timing"]["median_us"], reference[0]["timing"]["median_us"]
                        require(all(math.isfinite(v) and v > 0 for v in (ours, theirs)), "invalid median")
                        result.update(status="compared", correctness="bit_exact", clumsy_median_us=ours,
                                      pytorch_median_us=theirs, pytorch_over_clumsy=theirs / ours,
                                      validation_key=row["validation_key"])
            counts[result["status"]] += 1
            emit(output, result)
    summary = {"output": str(args.output), "results": dict(counts)}
    print(json.dumps(summary))
    return int(any(counts[status] for status in ("unqualified", "parity_failed", "failed", "error")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collector = commands.add_parser("collect", help="collect one independent PyTorch timing/correctness run")
    collector.add_argument("suite", type=Path, help="suite correctness run created with --export-assets")
    collector.add_argument("--backend", choices=("cuda", "hip"), required=True)
    collector.add_argument("--ordinal", type=int, default=0)
    collector.add_argument("--mode", choices=("timing", "correctness"), required=True)
    collector.add_argument("--output", type=Path, required=True, help="new scratchpad run directory")
    collector.add_argument("--reuse", type=Path, action="append", default=[], help="skip compatible completed workloads")
    collector.add_argument("--max-allocation-bytes", type=int)
    for name in ("warmup", "repetitions", "samples"):
        collector.add_argument("--" + name, type=int, help="default: source suite protocol")
    comparison = commands.add_parser("compare", help="join immutable runs; needs only the Python standard library")
    comparison.add_argument("--timing", type=Path, required=True)
    comparison.add_argument("--correctness", type=Path, required=True)
    comparison.add_argument("--baseline", type=Path, action="append", required=True,
                            help="timing/correctness baseline directory; repeat for incremental additions")
    comparison.add_argument("--output", type=Path, required=True, help="new scratchpad comparison directory")
    args = parser.parse_args()
    try:
        return collect(args) if args.command == "collect" else compare(args)
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
