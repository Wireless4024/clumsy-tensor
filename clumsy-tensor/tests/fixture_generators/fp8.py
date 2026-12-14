"""Generate a pinned PyTorch CUDA reference for scaled-FP8 matmul and its STE.

Called by clumsy-tensor/tests/fixture.py using the documented reference environment.
The output directory must not exist. F32
primals and cotangents deliberately avoid any intermediate BF16 rounding.
"""
import argparse
import json
import math
import subprocess
from pathlib import Path

import safetensors
import torch
from safetensors.torch import save_file


TORCH_VERSION = "2.13.0+cu130"
SAFETENSORS_VERSION = "0.8.0"
SCHEMA = "clumsy.fp8.tensor-reference.v1"
FORMATS = {
    "e4m3fn": (torch.float8_e4m3fn, 448.0),
    "e5m2": (torch.float8_e5m2, 57344.0),
}


def finite(value, name):
    if not bool(torch.isfinite(value).all().item()):
        raise ValueError(f"{name} contains a nonfinite value")


def encode(value, format_name, policy):
    if value.dtype != torch.float32 or value.device.type != "cuda":
        raise ValueError("encoding requires CUDA F32 primals")
    finite(value, "encoding input")
    dtype, maximum = FORMATS[format_name]
    if policy["kind"] == "fixed":
        scale = torch.tensor(policy["value"], dtype=torch.float32, device=value.device)
    elif policy["kind"] == "absmax":
        peak = value.abs().amax() if value.numel() else value.new_tensor(0.0)
        # A CUDA tensor divisor retains F32 division. The Python-scalar path
        # multiplies by a rounded reciprocal: pytorch/pytorch#191495.
        maximum_tensor = value.new_tensor(maximum)
        scale = torch.where(peak == 0, value.new_tensor(1.0),
                            (peak / maximum_tensor).clamp_min(2.0 ** -149))
    else:
        raise ValueError(f"unknown scaling policy {policy}")
    finite(scale, "scale")
    if not bool((scale > 0).item()):
        raise ValueError("scale must be positive")
    # The explicit F32 division and finite saturation precede PyTorch's FP8
    # round-to-nearest-even cast. No reciprocal multiplication or BF16 staging.
    normalized = value / scale
    codes = normalized.clamp(-maximum, maximum).to(dtype)
    raw = codes.to(torch.float32)
    finite(raw, "raw FP8 values")
    return codes.view(torch.uint8), scale, raw


def pattern(shape, phase, denominator, device):
    index = torch.arange(math.prod(shape), dtype=torch.float32, device=device)
    return (((index * 13 + phase).remainder(67) - 33) / denominator).reshape(shape)


def case_inputs(geometry, device):
    if geometry == "integer":
        return (torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device),
                torch.tensor([[1.0, 2.0], [-1.0, 1.0]], device=device),
                torch.tensor([[1.0, -1.0], [2.0, 1.0]], device=device))
    shapes = {
        "aligned": ((16, 32), (32, 16), (16, 16)),
        "tail": ((3, 17), (17, 5), (3, 5)),
        "broadcast": ((2, 1, 2, 7), (1, 3, 7, 3), (2, 3, 2, 3)),
    }
    a_shape, w_shape, g_shape = shapes[geometry]
    return (pattern(a_shape, 1, 17, device), pattern(w_shape, 5, 19, device),
            pattern(g_shape, 9, 23, device))


def make_case(format_name, geometry, policy_name, device):
    a, w, g = case_inputs(geometry, device)
    if geometry == "integer":
        activation_policy = weight_policy = {"kind": "fixed", "value": 1.0}
    elif policy_name == "fixed":
        activation_policy = {"kind": "fixed", "value": 0.7}
        weight_policy = {"kind": "fixed", "value": 0.3}
    else:
        activation_policy = weight_policy = {"kind": "absmax"}
    a_codes, a_scale, a_raw = encode(a, format_name, activation_policy)
    w_codes, w_scale, w_raw = encode(w, format_name, weight_policy)
    finite(g, "output cotangent")
    raw_sum_f32 = a_raw @ w_raw
    output = (raw_sum_f32 * a_scale) * w_scale
    # These small FP8 inputs have exact F64 products and sums. Keep the raw
    # reference and condition separately for the Rust test's existing interval.
    raw_sum = a_raw.to(torch.float64) @ w_raw.to(torch.float64)
    raw_sum_abs = a_raw.abs().to(torch.float64) @ w_raw.abs().to(torch.float64)
    aq, wq = a_raw * a_scale, w_raw * w_scale
    da = (g @ wq.transpose(-2, -1)).sum_to_size(a.shape)
    dw = (aq.transpose(-2, -1) @ g).sum_to_size(w.shape)
    values = {
        "a": a, "w": w, "g": g,
        "a_codes": a_codes, "w_codes": w_codes,
        "a_scale": a_scale, "w_scale": w_scale,
        "raw_sum": raw_sum, "raw_sum_abs": raw_sum_abs,
        "raw_sum_f32": raw_sum_f32, "output": output, "da": da, "dw": dw,
    }
    for name, value in values.items():
        if value.is_floating_point():
            finite(value, name)
    if geometry == "integer":
        for name, expected in {
            "output": [[-1.0, 4.0], [-1.0, 10.0]],
            "da": [[-1.0, -2.0], [4.0, -1.0]],
            "dw": [[7.0, 2.0], [10.0, 2.0]],
        }.items():
            if not torch.equal(values[name], torch.tensor(expected, device=device)):
                raise ValueError(f"exact integer {name} disagrees with its literal oracle")
    identifier = f"{format_name}_{geometry}_{policy_name}"
    descriptor = {
        "id": identifier, "format": format_name, "geometry": geometry,
        "activation_scale": activation_policy, "weight_scale": weight_policy,
        "a_shape": list(a.shape), "w_shape": list(w.shape), "output_shape": list(g.shape),
        "exact": geometry == "integer",
    }
    tensors = {f"{identifier}.{name}": value.detach().cpu().contiguous()
               for name, value in values.items()}
    return descriptor, tensors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"refusing to replace existing output {args.output}")
    if torch.__version__ != TORCH_VERSION or safetensors.__version__ != SAFETENSORS_VERSION:
        parser.error(f"requires torch=={TORCH_VERSION} and safetensors=={SAFETENSORS_VERSION}; "
                     f"found {torch.__version__} and {safetensors.__version__}")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available() or torch.version.cuda != "13.0":
        parser.error("requires a CUDA device and the pinned CUDA 13.0 PyTorch build")
    # Use only the precision API introduced after PyTorch 2.9; mixing it with
    # legacy allow_tf32 switches is unsupported by PyTorch.
    # https://docs.pytorch.org/docs/stable/notes/cuda.html
    torch.backends.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.fp32_precision = "ieee"
    torch.set_default_dtype(torch.float32)
    torch.cuda.set_device(device)
    device = torch.device("cuda", torch.cuda.current_device())
    cases, tensors = [], {}
    with torch.no_grad():
        for format_name in FORMATS:
            for geometry in ("aligned", "tail", "broadcast"):
                for policy in ("fixed", "absmax"):
                    descriptor, values = make_case(format_name, geometry, policy, device)
                    cases.append(descriptor)
                    tensors.update(values)
            descriptor, values = make_case(format_name, "integer", "fixed", device)
            cases.append(descriptor)
            tensors.update(values)
    properties = torch.cuda.get_device_properties(device)
    repository = Path(__file__).resolve().parents[3]
    revision = subprocess.run(["git", "-C", str(repository), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    generator_status = subprocess.run(
        ["git", "-C", str(repository), "status", "--porcelain", "--untracked-files=normal", "--", str(Path(__file__).resolve().relative_to(repository))],
        capture_output=True, text=True, check=True).stdout.strip()
    metadata = {
        "schema": SCHEMA,
        "torch": torch.__version__, "torch_git_revision": torch.version.git_version,
        "cuda": torch.version.cuda, "safetensors": safetensors.__version__,
        "repository_revision": revision,
        "generator_has_uncommitted_changes": bool(generator_status),
        "device": {"selector": str(device), "name": properties.name,
                   "capability": list(torch.cuda.get_device_capability(device)),
                   "total_memory": properties.total_memory},
        "fp32_precision": torch.backends.cuda.matmul.fp32_precision,
        "contract": {
            "primals": "F32", "output": "F32", "cotangents": "F32",
            "encoding": "reject nonfinite; F32 divide by positive scale; clamp to format finite maximum; FP8 RNE cast",
            "absmax": "F32 max(abs(input))/format_max; all-zero scale 1; floor at smallest positive F32",
            "forward": "F32 dot of raw FP8 codepoints; multiply activation scale then weight scale",
            "raw_sum": "F64 dot of raw codepoints; exact for these bounded fixtures",
            "raw_sum_abs": "F64 sum(abs(raw activation * raw weight)) before scales",
            "da": "F32 G @ (rawW * weight_scale).T, then F32 sum_to_size(A.shape)",
            "dw": "F32 (rawA * activation_scale).T @ G, then F32 sum_to_size(W.shape)",
            "quantizer_vjp": "identity STE; scales and FP8 rounding are not differentiated",
        },
        "tensors": "fp8.safetensors", "cases": cases,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    save_file(tensors, str(args.output / "fp8.safetensors"),
              metadata={"schema": SCHEMA, "torch": TORCH_VERSION, "cuda": torch.version.cuda})
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"FP8_TENSOR_REFERENCE_WRITTEN {args.output}: {len(cases)} cases on {properties.name}")


if __name__ == "__main__":
    main()
