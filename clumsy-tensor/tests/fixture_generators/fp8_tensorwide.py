"""Save the actual Hugging Face tensorwide FP8 CUDA operation as a reference.

Called by clumsy-tensor/tests/fixture.py fp8 using the documented reference environment.
The output directory must not exist. This calls the installed HF activation helper
and fp8_linear; it does not substitute a Python quantizer or run a model.
Sparse integer weights isolate quantization and scale application from dot
accumulation order. There is no throughput or full-model quality claim.
"""

import argparse
import importlib
import importlib.metadata
import inspect
import json
from pathlib import Path

import safetensors
import torch
import transformers
import triton
from safetensors.torch import save_file
from transformers.integrations.finegrained_fp8 import (
    fp8_linear,
    load_finegrained_fp8_kernel,
)


SCHEMA = "clumsy.fp8.tensorwide-reference.v1"
KERNEL_REVISION = "03ae31933313f38fae2b050dbe2731024386c369"
VERSIONS = {
    "torch": "2.13.0+cu130",
    "transformers": "5.20.1",
    "safetensors": "0.8.0",
    "triton": "3.7.1",
    "kernels": "0.17.3",
}
ROWS, OUTPUTS = 7, 129
F32, F8 = torch.float32, torch.float8_e4m3fn


def source_file(function):
    path = inspect.getsourcefile(inspect.unwrap(function))
    if path is None:
        raise ValueError(f"cannot identify loaded source for {function}")
    return str(Path(path).absolute())


def finite(value, label):
    if not bool(torch.isfinite(value).all().item()):
        raise ValueError(f"{label}: nonfinite reference")


def bit_differences(left, right):
    if left.dtype != right.dtype or left.shape != right.shape:
        raise ValueError("bit comparison requires identical dtype and shape")
    width = left.element_size()
    different = (
        left.contiguous().view(torch.uint8).reshape(-1, width)
        != right.contiguous().view(torch.uint8).reshape(-1, width)
    ).any(dim=1)
    return int(different.sum().item())


def scale_bits(value):
    return [int(x) & 0xffffffff for x in value.cpu().contiguous().view(torch.int32).flatten().tolist()]


def activations(k, dtype, device):
    # Build in CPU F32, then save the actual cast values consumed on CUDA.
    pattern = (torch.arange(k, dtype=F32).remainder(31) - 15) / 16
    value = torch.zeros((ROWS, k), dtype=F32)
    value[0] = pattern * 0.01
    value[1] = pattern * 100
    value[2, 0], value[2, 1], value[2, -1] = 0.5, 0.38671875, 163
    value[3, 0], value[3, 1] = 163, 0.38671875
    value[4, 1] = -0.0
    value[5, 0], value[5, 1] = 1e-12, 5e-13
    generator = torch.Generator(device="cpu").manual_seed(20261116 + k)
    value[6] = torch.randn(k, generator=generator, dtype=F32) * 0.125
    return value.to(device=device, dtype=dtype)


def weights(k, device):
    value = torch.zeros((OUTPUTS, k), dtype=F32, device=device)
    # At most four nonzero terms, each a small integer times an E4M3 value.
    # Their raw sums are exactly representable in F32, including cancellation.
    for row in range(OUTPUTS):
        if row % 4 == 0:
            value[row, 1] = 1
        elif row % 4 == 1:
            value[row, -1] = 1
        elif row % 4 == 2:
            value[row, 0], value[row, 1] = 1, -2
        else:
            value[row, 0], value[row, 1] = 1, -1
            value[row, k // 2], value[row, -1] = 2, -2
    return value.to(F8), torch.tensor([[0.125]], dtype=F32, device=device)


def make_case(k, dtype, dtype_name, device, quantize):
    identifier = f"{dtype_name.lower()}_k{k}"
    a = activations(k, dtype, device)
    w, ws = weights(k, device)
    ac, scales = quantize(a, k)
    output = fp8_linear(a, w, ws, block_size=None, allow_deepgemm=False)
    # Reordered rows give the second batch a distinct logical scale sequence.
    a_batch = torch.stack((a, a.flip(0)))
    ac_batch, scales_batch = quantize(a_batch, k)
    output_batch = fp8_linear(a_batch, w, ws, block_size=None, allow_deepgemm=False)
    torch.cuda.synchronize(device)

    peak = a.float().abs().amax(-1, keepdim=True)
    ieee_scale = peak / torch.full_like(peak, 448.0)
    whole_scale = a.float().abs().amax() / a.new_tensor(448.0, dtype=F32)
    whole_codes = (a.float() / whole_scale).to(F8)
    direct_codes = (a.float() / scales.clamp_min(1e-12)).to(F8)
    # Only an arithmetic cross-check: saved output remains the actual HF call.
    raw32 = ac.float() @ w.float().T
    raw64 = ac.double() @ w.double().T
    if not torch.equal(raw32.double(), raw64):
        raise ValueError(f"{identifier}: sparse controls did not produce exact F32 raw dots")
    formula = ((raw32 * scales) * ws.reshape(())).to(dtype)
    error = (output.float() - formula.float()).abs()
    diagnostics = {
        "scale_bits": scale_bits(scales),
        "ieee_divide_scale_bits": scale_bits(ieee_scale),
        "ieee_divide_scale_mismatches": bit_differences(scales, ieee_scale),
        "different_from_global_absmax_codes": bit_differences(ac, whole_codes),
        "different_from_direct_f32_rne_codes": bit_differences(ac, direct_codes),
        "conversion_codes": ac[3, :2].view(torch.uint8).cpu().tolist(),
        "zero_codes": ac[4, :2].view(torch.uint8).cpu().tolist(),
        "tiny_codes": ac[5, :2].view(torch.uint8).cpu().tolist(),
        "tail_peak_codes": ac.view(torch.uint8)[2, [0, 1, k - 1]].cpu().tolist(),
        "raw_f32_dot_equals_f64": True,
        "formula_output_bit_mismatches": bit_differences(output, formula),
        "formula_output_max_absolute_error": float(error.max().item()),
        "formula_output_outside_tolerance": int((error > 3e-5 * (1 + formula.float().abs())).sum().item()),
    }
    if diagnostics["different_from_global_absmax_codes"] == 0:
        raise ValueError(f"{identifier}: fixture does not distinguish global activation scaling")
    values = {
        "a": a,
        "a_codes": ac.view(torch.uint8),
        "a_scale": scales,
        "a_scale_ieee": ieee_scale,
        "w_codes": w.view(torch.uint8),
        "w_scale": ws,
        "output": output,
        "a_batch": a_batch,
        "a_batch_codes": ac_batch.view(torch.uint8),
        "a_batch_scale": scales_batch,
        "output_batch": output_batch,
    }
    for name, value in values.items():
        if value.is_floating_point():
            finite(value, f"{identifier}.{name}")
    descriptor = {
        "id": identifier,
        "source_dtype": dtype_name,
        "a_shape": list(a.shape),
        "w_shape": list(w.shape),
        "output_shape": list(output.shape),
        "batch_shape": list(a_batch.shape),
        "batch_output_shape": list(output_batch.shape),
        "diagnostics": diagnostics,
    }
    return descriptor, {
        f"{identifier}.{name}": value.detach().cpu().contiguous()
        for name, value in values.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"refusing to replace existing output {args.output}")
    versions = {
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "safetensors": safetensors.__version__,
        "triton": triton.__version__,
        "kernels": importlib.metadata.version("kernels"),
    }
    if versions != VERSIONS:
        parser.error(f"requires {VERSIONS}; installed {versions}")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available() or torch.version.cuda != "13.0":
        parser.error("requires the pinned CUDA 13.0 PyTorch build and a CUDA device")
    torch.cuda.set_device(device)
    torch.backends.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.fp32_precision = "ieee"
    bundle = load_finegrained_fp8_kernel()
    matmul = inspect.unwrap(bundle.matmul)
    module = importlib.import_module(matmul.__module__)
    quantize = module.fp8_act_quant
    sources = {
        "matmul": source_file(matmul),
        "activation_quantizer": source_file(quantize),
        "transformers_linear": source_file(fp8_linear),
    }
    for name in ("matmul", "activation_quantizer"):
        if KERNEL_REVISION not in Path(sources[name]).parts:
            parser.error(f"{name}: loaded kernel is not snapshot {KERNEL_REVISION}: {sources[name]}")
    cases, tensors = [], {}
    with torch.inference_mode():
        for dtype, name in ((F32, "F32"), (torch.float16, "F16"), (torch.bfloat16, "BF16")):
            for k in (128, 257):
                descriptor, values = make_case(k, dtype, name, device, quantize)
                cases.append(descriptor)
                tensors.update(values)
                print(json.dumps({"case": descriptor["id"], "diagnostics": descriptor["diagnostics"]}))
    metadata = {
        "schema": SCHEMA,
        "versions": versions,
        "torch_git_revision": torch.version.git_version,
        "cuda": torch.version.cuda,
        "kernel_revision": KERNEL_REVISION,
        "kernel_module": matmul.__module__,
        "loaded_source_files": sources,
        "kernel_source": f"https://huggingface.co/kernels-community/finegrained-fp8/tree/{KERNEL_REVISION}",
        "device": {
            "selector": str(device),
            "name": torch.cuda.get_device_name(device),
            "capability": list(torch.cuda.get_device_capability(device)),
        },
        "fp32_precision": torch.backends.cuda.matmul.fp32_precision,
        "contract": {
            "activation": "actual HF fp8_act_quant(A, K), one F32 decode scale per row over full K",
            "forward": "actual HF fp8_linear with block_size=None and allow_deepgemm=False",
            "weight": "retained E4M3FN codes and one positive F32 decode scale",
            "output": "same dtype as the saved cast input",
            "quantization_gate": "exact activation code bytes and F32 scale bits",
            "output_atol": 3e-5,
            "output_rtol": 3e-5,
            "dot_controls": "at most four small integer weights per output, raw F32 dot checked against F64",
            "boundary": "single linear and quantizer only; no model, training, or performance qualification",
        },
        "row_roles": [
            "small magnitude pattern", "large magnitude pattern", "peak at final K column",
            "F16-toward-zero conversion witness", "signed zeros", "denominator-clamped tiny values",
            "seeded random values with an unconstrained F32 peak",
        ],
        "tensors": "fp8-tensorwide.safetensors",
        "cases": cases,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    save_file(tensors, str(args.output / metadata["tensors"]), metadata={"schema": SCHEMA})
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"FP8_TENSORWIDE_REFERENCE_WRITTEN {args.output}: {len(cases)} cases")


if __name__ == "__main__":
    main()
