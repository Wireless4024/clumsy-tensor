"""Produce compressed-tensors MXFP8 weight-only fixtures and CUDA linear references.

Called by clumsy-nn/tests/fixture.py fp8 using the documented reference environment.

The output directory must be new. Reference inputs remain unquantized. F16 and
BF16 cases exercise W8A16; F32 cases are arithmetic controls. Optional model
export uses local weights without training, downloading, or running the model.

The producer calls the Apache-2.0 compressed-tensors API at release 0.20.0,
revision fa640332e577c3e127d6e3c0fe92b416c48f6754. Fixture construction and the
separate exponent-decoding check are original; no upstream implementation is
embedded here. API and format references:
https://github.com/vllm-project/compressed-tensors/blob/fa640332e577c3e127d6e3c0fe92b416c48f6754/src/compressed_tensors/compressors/mxfp8/base.py
https://github.com/vllm-project/compressed-tensors/blob/fa640332e577c3e127d6e3c0fe92b416c48f6754/src/compressed_tensors/quantization/quant_scheme.py
https://github.com/vllm-project/compressed-tensors/blob/fa640332e577c3e127d6e3c0fe92b416c48f6754/tests/test_compressors/test_mxfp8_quant.py
"""

import argparse
from collections import Counter
import importlib.metadata
import inspect
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from compressed_tensors.compressors.mx_utils import decompress_mx_scale
from compressed_tensors.compressors.mxfp8 import MXFP8QuantizationCompressor
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationConfig,
    QuantizationScheme,
    QuantizationStatus,
)
from compressed_tensors.quantization.utils.helpers import calculate_qparams


SCHEMA = "clumsy.fp8.mxfp8-reference.v1"
REVISION = "fa640332e577c3e127d6e3c0fe92b416c48f6754"
SEED = 20261116
GROUP = 32
FORMAT = "mxfp8-quantized"
DTYPES = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}
PINNED = {"compressed-tensors": "0.20.0", "torch": "2.13.0+cu130", "safetensors": "0.8.0"}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def finite(value, label):
    if not bool(torch.isfinite(value).all().item()):
        raise ValueError(f"{label}: nonfinite values")


def scheme_for(targets):
    return QuantizationScheme(
        targets=targets,
        weights=QuantizationArgs(
            num_bits=8, type="float", strategy="group", group_size=GROUP,
            symmetric=True, dynamic=False, scale_dtype=torch.uint8,
            zp_dtype=torch.uint8,
        ),
        input_activations=None,
        output_activations=None,
        format=FORMAT,
    )


def config_for(targets, ignore=()):
    return QuantizationConfig(
        config_groups={"mxfp8_weights": scheme_for(targets)},
        format=FORMAT,
        quantization_status=QuantizationStatus.COMPRESSED,
        ignore=list(ignore),
    ).model_dump(mode="json")


def compress(weight, scheme):
    if weight.ndim != 2 or weight.shape[1] % GROUP:
        raise ValueError("MXFP8 fixture weights must be matrices with K divisible by 32")
    finite(weight, "source weight")
    groups = weight.reshape(weight.shape[0], weight.shape[1] // GROUP, GROUP)
    scale, zero_point = calculate_qparams(
        groups.amin(dim=-1), groups.amax(dim=-1), scheme.weights,
    )
    result = MXFP8QuantizationCompressor.compress(
        {"weight": weight, "weight_scale": scale, "weight_zero_point": zero_point},
        scheme=scheme,
    )
    expected_shape = (weight.shape[0], weight.shape[1] // GROUP)
    if set(result) != {"weight", "weight_scale"}:
        raise ValueError(f"unexpected compressed-tensors output names: {sorted(result)}")
    if result["weight"].dtype != torch.float8_e4m3fn or result["weight"].shape != weight.shape:
        raise ValueError("upstream compressor changed the FP8 payload contract")
    if result["weight_scale"].dtype != torch.uint8 or result["weight_scale"].shape != expected_shape:
        raise ValueError("upstream compressor changed the E8M0 scale contract")
    if bool((result["weight_scale"] == 255).any().item()):
        raise ValueError("upstream compressor emitted a nonfinite E8M0 scale")
    finite(result["weight"].float(), "compressed weight")
    return result


def decode_f32(compressed):
    codes = compressed["weight_scale"]
    # Integer powers of two are exact. CUDA exp2 can be one F32 ULP below 2^-127,
    # so use host ldexp for this independent check of the stored exponent bytes.
    scales = torch.tensor(
        [math.ldexp(1.0, int(code) - 127) for code in codes.cpu().flatten()],
        dtype=torch.float32, device=codes.device,
    ).reshape(codes.shape)
    return compressed["weight"].float() * scales.repeat_interleave(GROUP, dim=-1), scales


def inventory(directory):
    tensors = {}
    files = sorted(directory.glob("*.safetensors"))
    for path in files:
        with safe_open(path, framework="pt", device="cpu") as saved:
            for name in saved.keys():
                if name in tensors:
                    raise ValueError(f"duplicate exported tensor: {name}")
                value = saved.get_tensor(name)
                tensors[name] = {"dtype": str(value.dtype), "shape": list(value.shape)}
    if not files:
        raise ValueError(f"no safetensors exported in {directory}")
    return {"files": [p.name for p in files], "bytes": sum(p.stat().st_size for p in files),
            "dtypes": dict(Counter(v["dtype"] for v in tensors.values())), "tensors": tensors}


def source_weight(n, k, kind):
    groups = k // GROUP
    if kind == "sparse":
        weight = torch.zeros((n, k), dtype=torch.float32)
        for row in range(n):
            for group in range(groups):
                offset = (3 * row + 7 * group) % GROUP
                magnitude = 2.0 ** (row % 3 - 1 + group - groups // 2)
                sign = -1 if (row + group) % 2 else 1
                weight[row, group * GROUP + offset] = sign * magnitude
                weight[row, group * GROUP + (offset + 1) % GROUP] = -sign * magnitude / 2
    else:
        generator = torch.Generator(device="cpu").manual_seed(SEED + n * 1000 + k)
        weight = torch.randn((n, groups, GROUP), generator=generator)
        row_power = torch.arange(n).remainder(5).float()[:, None, None] - 2
        group_power = torch.arange(groups).float()[None, :, None] - groups // 2
        weight = (weight * torch.exp2(row_power + group_power) * 0.25).reshape(n, k)
    # A zero group exercises the producer's zero-scale convention separately
    # from the nonzero groups whose magnitudes distinguish scale locations.
    weight[-1, -GROUP:] = 0
    return weight


def source_input(m, k, kind):
    if kind == "sparse":
        rows = torch.arange(m)[:, None]
        columns = torch.arange(k)[None, :]
        return ((3 * rows + columns) % 7 - 3).float()
    generator = torch.Generator(device="cpu").manual_seed(SEED + m * 10000 + k)
    value = torch.randn((m, k), generator=generator)
    power = torch.arange(k).div(GROUP, rounding_mode="floor").remainder(5).float() - 2
    return value * torch.exp2(power)[None, :] * 0.375


def linear_fixture(output, n, k, kind, device, references):
    identifier = f"{kind}_n{n}_k{k}"
    directory = output / identifier
    directory.mkdir()
    scheme = scheme_for(["proj"])
    compressed = compress(source_weight(n, k, kind).to(device), scheme)
    source = {f"proj.{name}": value.detach().cpu().contiguous() for name, value in compressed.items()}
    save_file(source, directory / "model.safetensors")
    write_json(directory / "config.json", {"quantization_config": config_for(["proj"])})
    with safe_open(directory / "model.safetensors", framework="pt", device="cpu") as saved:
        for name, value in source.items():
            if not torch.equal(saved.get_tensor(name).view(torch.uint8), value.view(torch.uint8)):
                raise ValueError(f"{identifier}: source tensor changed during serialization")

    decoded, expected_scales = decode_f32(compressed)
    upstream_scales = decompress_mx_scale(compressed["weight_scale"]).float()
    upstream = MXFP8QuantizationCompressor.decompress(compressed, scheme=scheme)["weight"]
    finite(decoded, identifier)
    if not torch.equal(expected_scales, upstream_scales):
        raise ValueError(f"{identifier}: independent F32 scale decoding disagrees with CT")
    if not torch.equal(decoded, upstream.float()):
        raise ValueError(f"{identifier}: independent F32 decoding disagrees with CT decompression")
    decoded_name = f"{identifier}.decoded_weight_f32"
    scale_name = f"{identifier}.scale_f32"
    references[decoded_name] = decoded.cpu().contiguous()
    references[scale_name] = upstream_scales.cpu().contiguous()
    cases = []
    for dtype_name, dtype in DTYPES.items():
        working_weight = upstream.to(dtype=dtype).contiguous()
        weight_name = f"{identifier}.working_weight_{dtype_name.lower()}"
        references[weight_name] = working_weight.cpu()
        for m in (1, 7, 33):
            case_id = f"{identifier}_{dtype_name.lower()}_m{m}"
            inputs = source_input(m, k, kind).to(device=device, dtype=dtype)
            result = F.linear(inputs, working_weight)
            finite(result, case_id)
            exact = None
            if kind == "sparse":
                expected = F.linear(inputs.double(), working_weight.double()).to(dtype)
                exact = bool(torch.equal(result, expected))
                if not exact:
                    raise ValueError(f"{case_id}: sparse control differs from exact F64 arithmetic")
            names = {"input": f"{case_id}.input", "working_weight": weight_name,
                     "output": f"{case_id}.output", "decoded_weight_f32": decoded_name,
                     "scale_f32": scale_name}
            references[names["input"]] = inputs.cpu().contiguous()
            references[names["output"]] = result.cpu().contiguous()
            cases.append({"id": case_id, "fixture": identifier, "source_dtype": dtype_name,
                          "kind": kind, "a_shape": [m, k], "w_shape": [n, k],
                          "output_shape": [m, n], "tensor_names": names,
                          "sparse_output_matches_f64": exact})
    return {"id": identifier, "path": identifier, "kind": kind, "shape": [n, k],
            "scale_shape": [n, k // GROUP], "inventory": inventory(directory),
            "ct_decompressed_dtype": str(upstream.dtype),
            "ct_decompressed_equals_full_f32_decode": True}, cases


def export_model(dense_directory, output, device):
    from transformers import AutoModelForCausalLM

    original_config = json.loads((dense_directory / "config.json").read_text())
    if original_config.get("quantization_config") is not None:
        raise ValueError("--dense-model must contain an unquantized local model")
    model = AutoModelForCausalLM.from_pretrained(
        dense_directory, dtype=torch.bfloat16, device_map="cpu", local_files_only=True,
        trust_remote_code=False,
    )
    state = {name: value.detach().cpu().contiguous() for name, value in model.state_dict().items()}
    targets, ignored = [], []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if (name.rsplit(".", 1)[-1] in {"lm_head", "in_proj_a", "in_proj_b"}
                or module.weight.shape[1] % GROUP):
            ignored.append(name)
            continue
        encoded = compress(module.weight.detach().to(device).contiguous(), scheme_for([name]))
        for suffix, value in encoded.items():
            state[f"{name}.{suffix}"] = value.cpu().contiguous()
        targets.append(name)
    if not targets:
        raise ValueError("--dense-model contains no supported linear weights")
    config = config_for(targets, ignored)
    model.config.quantization_config = config
    exports = []
    for name, shard_size in (("dense-model-mxfp8", "5GB"),
                             ("dense-model-mxfp8-sharded", "200KB")):
        directory = output / name
        model.save_pretrained(directory, state_dict=state, safe_serialization=True,
                              max_shard_size=shard_size)
        saved_config = json.loads((directory / "config.json").read_text())
        if saved_config.get("quantization_config") != config:
            raise ValueError(f"{name}: save_pretrained changed the quantization configuration")
        exports.append({"name": name, "path": name, "expected_load": True,
                        "quantization_config": config, "inventory": inventory(directory)})
    return {"source": str(dense_directory.absolute()), "quantized_modules": targets,
            "ignored_linear_modules": ignored, "model_forward_executed": False,
            "exports": exports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dense-model", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"refusing to reuse existing output {args.output}")
    versions = {name: importlib.metadata.version(name) for name in PINNED}
    if versions != PINNED:
        parser.error(f"requires {PINNED}; installed {versions}")
    if args.dense_model is not None:
        versions["transformers"] = importlib.metadata.version("transformers")
        if versions["transformers"] != "5.20.1":
            parser.error("optional model export requires transformers==5.20.1")
        if not (args.dense_model / "config.json").is_file():
            parser.error("--dense-model requires a local directory containing config.json")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available() or torch.version.cuda != "13.0":
        parser.error("requires the pinned CUDA 13.0 PyTorch build and a CUDA device")
    torch.cuda.set_device(device)
    torch.backends.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.fp32_precision = "ieee"
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": SCHEMA, "seed": SEED, "versions": versions,
        "upstream": {"compressed_tensors_revision": REVISION,
                     "compressor_source": inspect.getsourcefile(MXFP8QuantizationCompressor),
                     "publisher_contract": "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-MXFP8",
                     "publisher_revision": "f57fc2d5353e0a3847ae0544c33e5601672f4065"},
        "device": str(device), "device_name": torch.cuda.get_device_name(device),
        "cuda_version": torch.version.cuda, "fp32_precision": "ieee",
        "tf32_enabled": False, "reduced_precision_reduction": False,
        "activation_quantization": None,
        "reference_operation": "torch.nn.functional.linear(input, CT.decompress(weight).to(input.dtype))",
        "scale_reference_operation": "CT.decompress_mx_scale(weight_scale).to(torch.float32)",
        "reference_file": "reference.safetensors",
        "layout": {"payload": "proj.weight", "payload_dtype": "F8_E4M3",
                   "payload_shape": "[N,K]", "scale": "proj.weight_scale", "scale_dtype": "U8",
                   "scale_shape": "[N,K/32]", "group_size": GROUP,
                   "scale_mapping": "scale[n,k//32] = 2**(byte[n,k//32] - 127)",
                   "packing": "contiguous row-major; no swizzle", "input_activations": None,
                   "output_activations": None},
        "weights": [], "cases": [], "model_export": None,
    }
    references = {}
    with torch.no_grad():
        for n, k in ((35, 96), (3, 160)):
            for kind in ("sparse", "random"):
                weight, cases = linear_fixture(args.output, n, k, kind, device, references)
                report["weights"].append(weight)
                report["cases"].extend(cases)
                print(json.dumps({"fixture": weight["id"], "cases": len(cases)}), flush=True)
        torch.cuda.synchronize(device)
        save_file(references, args.output / report["reference_file"])
        if args.dense_model is not None:
            report["model_export"] = export_model(args.dense_model, args.output, device)
    report["reference_tensor_count"] = len(references)
    report["reference_bytes"] = (args.output / report["reference_file"]).stat().st_size
    write_json(args.output / "manifest.json", report)
    print(json.dumps({"output": str(args.output), "cases": len(report["cases"]),
                      "reference_bytes": report["reference_bytes"]}), flush=True)


if __name__ == "__main__":
    main()
