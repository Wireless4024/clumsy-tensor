"""Generate an independent CUDA arithmetic oracle for block-scaled FP8.

Called by clumsy-tensor/tests/fixture.py using the documented reference environment.

The HF v5.3.0 weight encoder operation sequence is implemented independently.
This does not claim execution of a matched HF model or its Triton activation
kernel. The activation oracle uses explicit F32 division, and the forward oracle
uses one raw F32 dot per K128 group with ordered F32 scale application.
"""
import argparse
import importlib.metadata
import json
from pathlib import Path

import safetensors
import torch
from safetensors.torch import save_file


B = 128
F32, F64, F8 = torch.float32, torch.float64, torch.float8_e4m3fn
SCHEMA = "clumsy.fp8.block-reference.v1"


def code(value):
    return value.clamp(-448.0, 448.0).to(F8)


def bits(value):
    return int(value.detach().cpu().contiguous().view(torch.int32).item()) & 0xffffffff


def mismatch(left, right):
    return int((left.contiguous().view(torch.uint8) !=
                right.contiguous().view(torch.uint8)).sum().item())


def witnesses(device):
    peak = torch.linspace(0.25, 4.0, 1024, device=device)
    # Tensor.__rtruediv__ evaluates reciprocal() * other. This order is part of
    # the HF v5.3.0 weight encoder contract, and differs from F32 tensor divide.
    multiplier = 448.0 / peak
    direct = torch.full_like(peak, 448.0) / peak
    scale = 1.0 / multiplier
    positive = torch.arange(127, device=device, dtype=torch.int32).to(torch.uint8).view(F8).to(F32)
    midpoint = (positive[:-1] + positive[1:]) * 0.5
    value = midpoint[None, :] / multiplier[:, None]
    value = torch.stack((torch.nextafter(value, torch.full_like(value, -float("inf"))),
                         value,
                         torch.nextafter(value, torch.full_like(value, float("inf")))), dim=-1)
    primary = code(value * multiplier[:, None, None])
    alternatives = {
        "scalar_reverse_divide": code(value * direct[:, None, None]),
        "divide_by_saved_scale": code(value / scale[:, None, None]),
    }
    result = []
    for name, alternative in alternatives.items():
        locations = (primary.view(torch.uint8) != alternative.view(torch.uint8)).nonzero()
        if not locations.numel():
            raise ValueError(f"no discriminating witness for {name}")
        i, j, t = locations[0].tolist()
        info = {
            "alternative": name, "peak_bits": bits(peak[i]),
            "source_bits": bits(value[i, j, t]),
            "hf_multiplier_bits": bits(multiplier[i]),
            "direct_divide_multiplier_bits": bits(direct[i]),
            "stored_scale_bits": bits(scale[i]),
            "hf_code": int(primary.view(torch.uint8)[i, j, t].item()),
            "alternative_code": int(alternative.view(torch.uint8)[i, j, t].item()),
        }
        result.append((peak[i], value[i, j, t], info))
    return result


def weight_encode(weight):
    n, k = weight.shape
    blocks = weight.float().reshape(n // B, B, k // B, B)
    peak = blocks.abs().amax(dim=(1, 3))
    safe = torch.where(peak == 0, torch.ones_like(peak), peak)
    multiplier = 448.0 / safe
    multiplier = torch.where(peak == 0, torch.ones_like(multiplier), multiplier)
    scale = (1.0 / multiplier).float()
    encoded = code(blocks * multiplier[:, None, :, None]).reshape(n, k)
    direct = torch.full_like(safe, 448.0) / safe
    direct = torch.where(peak == 0, torch.ones_like(direct), direct)
    diagnostics = {
        "direct_divide_code_bytes": mismatch(encoded, code(blocks * direct[:, None, :, None]).reshape(n, k)),
        "saved_scale_divide_code_bytes": mismatch(encoded, code(blocks / scale[:, None, :, None]).reshape(n, k)),
        "direct_divide_scale_bytes": mismatch(scale, 1.0 / direct),
    }
    return encoded, scale, diagnostics


def activation_encode(activation):
    groups = activation.float().reshape(*activation.shape[:-1], activation.shape[-1] // B, B)
    peak = groups.abs().amax(dim=-1)
    # A tensor divisor retains F32 divide instead of Python-scalar reciprocal
    # multiplication. The HF Triton kernel's target rounding is a separate gate.
    scale = peak / peak.new_tensor(448.0)
    scale = torch.where(peak == 0, torch.ones_like(scale), scale)
    encoded = code(groups / scale.unsqueeze(-1)).reshape(activation.shape)
    return encoded, scale


def make_case(identifier, a_shape, n, dtype, witness, device):
    k = a_shape[-1]
    generator = torch.Generator().manual_seed(20261115 + n + len(a_shape))
    a = torch.randn(a_shape, generator=generator, dtype=F32).to(device) * 0.7
    a[..., B:] *= 2.3
    w = (torch.rand((n, k), generator=generator, dtype=F32).to(device) * 1.6) - 0.8
    for row in range(n // B):
        for column in range(k // B):
            peak = 0.57 + 0.31 * (1 + row * (k // B) + column)
            special = None
            if witness is not None:
                peak, special, _ = witness[column]
            block = w[row * B:(row + 1) * B, column * B:(column + 1) * B]
            block *= peak
            block[0, 0] = peak
            if special is not None:
                block[0, 1] = special
    a, w = a.to(dtype), w.to(dtype)
    g = torch.randn((*a_shape[:-1], n), generator=generator, dtype=F32).to(device) * 0.2
    ac, sa = activation_encode(a)
    wc, sw, diagnostics = weight_encode(w)
    ar, wr = ac.float(), wc.float()
    raw32, raw64, raw_abs = [], [], []
    output = torch.zeros_like(g)
    for group in range(k // B):
        start, end = group * B, (group + 1) * B
        aa, ww = ar[..., start:end], wr[:, start:end]
        partial = aa @ ww.T
        raw32.append(partial)
        raw64.append(aa.to(F64) @ ww.to(F64).T)
        raw_abs.append(aa.abs().to(F64) @ ww.abs().to(F64).T)
        contribution = (partial * sa[..., group, None]) * sw[:, group].repeat_interleave(B)
        output = output + contribution
    aq = ar * sa.repeat_interleave(B, dim=-1)
    wq = wr * sw.repeat_interleave(B, dim=0).repeat_interleave(B, dim=1)
    da = (g @ wq).sum_to_size(a.shape)
    dw = (g.transpose(-2, -1) @ aq).sum_to_size(w.shape)
    values = {
        "a": a, "w": w, "g": g, "a_codes": ac.view(torch.uint8),
        "w_codes": wc.view(torch.uint8), "a_scale": sa, "w_scale": sw,
        "raw_sum_f32": torch.stack(raw32), "raw_sum": torch.stack(raw64),
        "raw_sum_abs": torch.stack(raw_abs), "output": output, "da": da, "dw": dw,
    }
    for name, value in values.items():
        if value.is_floating_point() and not bool(torch.isfinite(value).all().item()):
            raise ValueError(f"{identifier}.{name}: nonfinite reference")
    descriptor = {
        "id": identifier, "a_shape": list(a.shape), "w_shape": list(w.shape),
        "output_shape": list(g.shape), "source_dtype": str(dtype),
        "diagnostics": diagnostics,
    }
    return descriptor, {f"{identifier}.{name}": value.detach().cpu().contiguous()
                        for name, value in values.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--witness-only", action="store_true")
    args = parser.parse_args()
    if not args.witness_only and args.output is None:
        parser.error("--output is required unless --witness-only is selected")
    if args.output is not None and args.output.exists():
        parser.error(f"refusing to replace existing output {args.output}")
    if torch.__version__ != "2.13.0+cu130" or safetensors.__version__ != "0.8.0":
        parser.error("requires torch==2.13.0+cu130 and safetensors==0.8.0")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available() or torch.version.cuda != "13.0":
        parser.error("requires the pinned CUDA 13.0 PyTorch build and a CUDA device")
    torch.backends.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.fp32_precision = "ieee"
    torch.set_default_dtype(F32)
    torch.cuda.set_device(device)
    with torch.no_grad():
        witness = witnesses(device)
        print(json.dumps({"witnesses": [x[2] for x in witness]}, indent=2))
        if args.witness_only:
            return
        cases, tensors = [], {}
        for identifier, a_shape, n, dtype, special in (
            ("f32_encoder_witness", (3, 256), 128, F32, witness),
            ("bf16_sources", (5, 256), 128, torch.bfloat16, None),
            ("f32_broadcast", (2, 3, 256), 256, F32, None),
        ):
            descriptor, values = make_case(identifier, a_shape, n, dtype, special, device)
            cases.append(descriptor)
            tensors.update(values)
    metadata = {
        "schema": SCHEMA, "torch": torch.__version__, "torch_git_revision": torch.version.git_version,
        "cuda": torch.version.cuda, "safetensors": safetensors.__version__,
        "transformers_installed": importlib.metadata.version("transformers"),
        "hf_contract_version": "5.3.0", "matched_hf_runtime_executed": False,
        "hf_source": "https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/integrations/finegrained_fp8.py",
        "device": {"selector": str(device), "name": torch.cuda.get_device_name(device),
                   "capability": list(torch.cuda.get_device_capability(device))},
        "fp32_precision": torch.backends.cuda.matmul.fp32_precision,
        "contract": {
            "weight": "F32 amax; multiplier=reciprocal(amax)*448; scale=reciprocal(multiplier); RNE(saturate(value*multiplier))",
            "activation": "F32 amax/448 via tensor divide; RNE(saturate(value/scale)); HF Triton target rounding unverified",
            "zero": "scale and multiplier one, signed zero preserved",
            "forward": "per-K128 raw F32 dot; multiply activation then weight scale; ordered F32 sum; F32 output",
            "gradient": "F32 GEMM using saved FP8 codes times F32 scales; sum broadcast axes; identity STE to original source",
        },
        "witnesses": [x[2] for x in witness], "tensors": "fp8-block.safetensors", "cases": cases,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    save_file(tensors, str(args.output / "fp8-block.safetensors"), metadata={"schema": SCHEMA})
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"FP8_BLOCK_REFERENCE_WRITTEN {args.output}: {len(cases)} cases on {torch.cuda.get_device_name(device)}")


if __name__ == "__main__":
    main()
