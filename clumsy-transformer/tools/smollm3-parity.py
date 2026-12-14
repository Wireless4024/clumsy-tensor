"""Standalone HF F32/BF16 capture, outlier-first comparison, and F32 same-input replay."""
import argparse
import json
from pathlib import Path

import numpy as np


ATOL = np.float32(3e-5)
RTOL = np.float32(3e-5)


def new_output(path):
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError(f"{path}: output must be a new or empty directory")
    path.mkdir(parents=True, exist_ok=True)
    (path / ".gitignore").write_text("*\n")


def save_tensor(directory, name, tensor):
    import torch
    if tensor.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"{name}: expected F32 or BF16, got {tensor.dtype}")
    filename = name + ".npy"
    np.save(directory / filename, tensor.detach().cpu().float().numpy(), allow_pickle=False)
    return {"name": name, "file": filename}


def load_model(path, selection, use_bf16=False):
    import torch
    import transformers
    from transformers import SmolLM3ForCausalLM

    devices = ["cpu", "cuda"] if selection == "both" else [selection]
    if "cuda" in devices and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    if not use_bf16:
        torch.backends.cuda.preferred_blas_library("cublaslt")
    print(f"HF_TRACE_LOADING checkpoint={path} devices={devices}", flush=True)
    model = SmolLM3ForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16 if use_bf16 else torch.float32, attn_implementation="sdpa" if use_bf16 else "eager", local_files_only=True).eval()
    if use_bf16:
        import runpy
        generator = Path(__file__).parents[1] / "tests" / "fixture_generators" / "smollm3.py"
        runpy.run_path(str(generator))["bf16_attention"](model)
    settings = {"torch": torch.__version__, "transformers": transformers.__version__,
                "threads": torch.get_num_threads(), "cuda_runtime": torch.version.cuda,
                "cuda_matmul_precision": torch.backends.cuda.matmul.fp32_precision,
                "preferred_blas": str(torch.backends.cuda.preferred_blas_library()),
                "autocast": False, "use_cache": False}
    return model, devices, settings


def capture(args):
    import torch

    new_output(args.output)
    model, devices, settings = load_model(args.model, args.device, args.bf16_attention)
    if args.layer is not None and not 0 <= args.layer < len(model.model.layers):
        raise ValueError("selected layer is outside the model")
    for device in devices:
        model = model.to(device)
        directory = args.output / device
        new_output(directory)
        points = []
        handles = []

        def hook(name, last=False):
            def record(module, inputs, output):
                value = output[0]
                if last:
                    value = value[-1:]
                points.append(save_tensor(directory, name, value))
            return record

        handles.append(model.model.embed_tokens.register_forward_hook(hook("embedding")))
        for index, layer in enumerate(model.model.layers):
            handles.append(layer.register_forward_hook(hook(f"layer-{index:02}")))
        handles.append(model.model.norm.register_forward_hook(hook("final_norm", last=True)))
        if args.layer is not None:
            def operation_hook(name):
                def record(module, inputs, output):
                    points.append(save_tensor(directory, name + ".input", inputs[0][0]))
                    points.append(save_tensor(directory, name + ".output", output[0]))
                return record
            for relative in ["input_layernorm", "self_attn.q_proj", "self_attn.k_proj",
                             "self_attn.v_proj", "self_attn.o_proj", "post_attention_layernorm",
                             "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]:
                name = f"model.layers.{args.layer}.{relative}"
                handles.append(model.get_submodule(name).register_forward_hook(operation_hook(name)))
        try:
            with torch.inference_mode(), torch.autocast(device_type=device, enabled=False):
                logits = model(input_ids=torch.tensor([args.tokens], device=device),
                               use_cache=False, logits_to_keep=1).logits[0, -1:]
                points.append(save_tensor(directory, "logits", logits))
        finally:
            for handle in handles:
                handle.remove()
        manifest = {
            "version": 1, "framework": "transformers", "device": device,
            "backend": "hip" if device == "cuda" and torch.version.hip else device,
            "checkpoint": str(args.model.resolve()), "tokens": args.tokens, "chunks": [len(args.tokens)],
            "dtype": "bfloat16" if args.bf16_attention else "float32", "attention": "bf16_flash" if args.bf16_attention else "eager",
            "settings": {**settings, "observed_layer": args.layer},
            "points": points,
        }
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"HF_TRACE_SAVED device={device} points={len(points)} output={directory}", flush=True)


def replay(args):
    import torch
    from transformers.models.smollm3.modeling_smollm3 import SmolLM3RMSNorm

    source = json.loads((args.trace / "manifest.json").read_text())
    if source["version"] != 1 or source["framework"] != "transformers" or source["dtype"] != "float32":
        raise ValueError("replay requires a version 1 F32 HF trace")
    if source["device"] not in ("cpu", "cuda") or args.device not in ("both", source["device"]):
        raise ValueError("replay must include the source device to verify the captured output")
    input_name = args.input_point or args.module + ".input"
    output_name = args.output_point or args.module + ".output"
    points = {point["name"]: point["file"] for point in source["points"]}
    x = np.load(args.trace / points[input_name], allow_pickle=False)
    observed = np.load(args.trace / points[output_name], allow_pickle=False)
    if x.dtype != np.float32 or x.ndim != 2 or observed.dtype != np.float32:
        raise ValueError("expected F32 input [tokens, width] and F32 observed output")
    new_output(args.output)
    # Linear/RMS replay follows the trace's F32 storage, not its attention arithmetic.
    model, devices, settings = load_model(Path(source["checkpoint"]), args.device)
    module = model.get_submodule(args.module)
    del model
    weight = module.weight.detach().cpu()
    if isinstance(module, torch.nn.Linear) and module.bias is None:
        op, parameter, value = "matmul", "rhs", weight.t()
        eps = None
    elif isinstance(module, SmolLM3RMSNorm):
        op, parameter, value = "rms_norm", "weight", weight
        eps = module.variance_epsilon
    else:
        raise ValueError("replay supports bias-free Linear and the actual HF SmolLM3RMSNorm")
    np.save(args.output / "input.npy", x, allow_pickle=False)
    save_tensor(args.output, parameter, value)
    expected = {}
    for device in devices:
        module = module.to(device)
        # Restore the leading batch-one axis used by the captured HF forward.
        with torch.inference_mode(), torch.autocast(device_type=device, enabled=False):
            output = module(torch.from_numpy(x).unsqueeze(0).to(device))[0]
        if device == source["device"]:
            result = output.cpu().numpy()
            if result.shape != observed.shape or not np.array_equal(result.view(np.uint32), observed.view(np.uint32)):
                raise ValueError("source-device replay is not bit-identical to the captured output")
            print(f"HF_REPLAY_CAPTURE_MATCH module={args.module} device={device} bit_identical=true", flush=True)
        expected[device] = save_tensor(args.output, "expected-" + device, output)["file"]
    case = {"name": args.module, "op": op, "inputs": {"input": "input.npy", parameter: parameter + ".npy"},
            "expected": expected, "eps": eps, "atol": float(ATOL), "rtol": float(RTOL)}
    manifest = {
        "version": 1,
        "provenance": {"checkpoint": source["checkpoint"], "tokens": source["tokens"],
                       "source_trace": str(args.trace.resolve()), "source_device": source["device"],
                       "module": args.module, "input_point": input_name, "output_point": output_name,
                       "source_output_bit_identical": True, "dtype": "float32", "settings": settings},
        "cases": [case],
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"HF_REPLAY_SAVED module={args.module} op={op} devices={devices} output={args.output}", flush=True)


def number(value):
    value = float(value)
    return value if np.isfinite(value) else str(value)


def tensor_range(value):
    finite = value[np.isfinite(value)]
    return {"min": number(finite.min()) if finite.size else None,
            "max": number(finite.max()) if finite.size else None,
            "nan": int(np.isnan(value).sum()), "inf": int(np.isinf(value).sum())}


def differences(name, actual, expected, atol=ATOL, rtol=RTOL):
    if actual.dtype != np.float32 or expected.dtype != np.float32 or actual.shape != expected.shape:
        raise ValueError(f"{name}: incompatible shape/dtype: "
                         f"{actual.shape}/{actual.dtype} vs {expected.shape}/{expected.dtype}")
    if not actual.size:
        raise ValueError(f"{name}: empty model observation")
    a, b = actual.reshape(-1), expected.reshape(-1)
    finite = np.isfinite(a) & np.isfinite(b)
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        error = np.where(finite, np.abs(a - b), np.float32(np.inf))
        bound = atol + rtol * np.abs(b)
        scaled = np.where(finite, error / bound, np.float32(np.inf))
        failed = (~finite) | (error > bound)
        rms = np.sqrt(np.mean(error * error))
    worst_abs, worst_scaled = int(error.argmax()), int(scaled.argmax())
    return {
        "name": name, "shape": list(actual.shape), "elements": int(actual.size),
        "actual_range": tensor_range(actual), "reference_range": tensor_range(expected),
        "different_bits": int(np.count_nonzero(a.view(np.uint32) != b.view(np.uint32))),
        "failed": int(failed.sum()), "max_abs": number(error[worst_abs]), "rms": number(rms),
        "max_scaled": number(scaled[worst_scaled]),
        "worst_abs": {"index": [int(v) for v in np.unravel_index(worst_abs, actual.shape)],
                      "actual": number(a[worst_abs]), "reference": number(b[worst_abs])},
        "worst_scaled": {"index": [int(v) for v in np.unravel_index(worst_scaled, actual.shape)],
                         "actual": number(a[worst_scaled]), "reference": number(b[worst_scaled])},
    }


def compare(args):
    actual = json.loads((args.actual / "manifest.json").read_text())
    expected = json.loads((args.reference / "manifest.json").read_text())
    for field in ["version", "checkpoint", "tokens", "dtype", "attention"]:
        if actual[field] != expected[field]:
            raise ValueError(f"trace {field} differs: {actual[field]} vs {expected[field]}")
    if actual.get("chunks", [len(actual["tokens"])]) != expected.get("chunks", [len(expected["tokens"])]):
        raise ValueError("trace cache schedules differ; a fresh prefix is not a cached-chunk reference")
    if actual["version"] != 1 or actual["dtype"] not in ("float32", "bfloat16"):
        raise ValueError("expected version 1 F32 or BF16 traces")
    names = [point["name"] for point in actual["points"]]
    if names != [point["name"] for point in expected["points"]] or len(names) != len(set(names)) or "logits" not in names:
        raise ValueError("observation points differ, repeat, or lack logits")
    atol, rtol = ATOL, RTOL
    if actual["dtype"] == "bfloat16" and {actual.get("backend"), expected.get("backend")} == {"hip", "cuda"}:
        atol = rtol = np.float32(1e-2)
    rows = []
    for left, right in zip(actual["points"], expected["points"]):
        a = np.load(args.actual / left["file"], allow_pickle=False)
        b = np.load(args.reference / right["file"], allow_pickle=False)
        row = differences(left["name"], a, b, atol, rtol)
        rows.append(row)
        print("HF_TRACE_POINT " + json.dumps(row, allow_nan=False), flush=True)
    logits = next(row for row in rows if row["name"] == "logits")
    bad_finite = any(row[side]["nan"] or row[side]["inf"]
                     for row in rows for side in ["actual_range", "reference_range"])
    summary = {
        "points": len(rows), "first_bit_difference": next((row["name"] for row in rows if row["different_bits"]), None),
        "first_out_of_tolerance": next((row["name"] for row in rows if row["failed"]), None),
        "logit_failures": logits["failed"], "nonfinite": bad_finite,
        "actual": str(args.actual), "reference": str(args.reference),
        "actual_backend": actual.get("backend"), "reference_backend": expected.get("backend"),
        "atol": float(atol), "rtol": float(rtol),
    }
    if args.report:
        args.report.write_text(json.dumps({"summary": summary, "points": rows}, indent=2, allow_nan=False) + "\n")
    print("HF_TRACE_SUMMARY " + json.dumps(summary, allow_nan=False))
    # Intermediate counts localize error; they are not a new model acceptance gate.
    return int(bool(logits["failed"] or bad_finite))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    reference = commands.add_parser("capture", help="capture the actual HF model forward on CPU/CUDA")
    reference.add_argument("model", type=Path)
    reference.add_argument("--output", type=Path, required=True)
    reference.add_argument("--tokens", type=lambda text: [int(v) for v in text.split(",")], required=True)
    reference.add_argument("--device", choices=["cpu", "cuda", "both"], default="both")
    reference.add_argument("--layer", type=int, help="also capture this block's norm/projection inputs and outputs")
    reference.add_argument("--bf16-attention", action="store_true", help="match the stock BF16 FlashAttention reference")
    comparison = commands.add_parser("compare", help="compare any two compatible model traces")
    comparison.add_argument("actual", type=Path)
    comparison.add_argument("reference", type=Path)
    comparison.add_argument("--report", type=Path)
    operation = commands.add_parser("replay", help="export one actual HF norm/linear on identical saved input")
    operation.add_argument("trace", type=Path)
    operation.add_argument("module", help="HF module path, e.g. model.layers.1.mlp.down_proj")
    operation.add_argument("--output", type=Path, required=True)
    operation.add_argument("--device", choices=["cpu", "cuda", "both"], default="both")
    operation.add_argument("--input-point", help="override the default <module>.input observation")
    operation.add_argument("--output-point", help="override the default <module>.output observation")
    args = parser.parse_args()
    if args.command == "capture":
        capture(args)
        return 0
    if args.command == "replay":
        replay(args)
        return 0
    return compare(args)


if __name__ == "__main__":
    raise SystemExit(main())
