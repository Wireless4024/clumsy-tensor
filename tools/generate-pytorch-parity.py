"""Generate an ignored F32/F64 NPY corpus for the standalone Clumsy parity runner."""
import argparse
import json
from pathlib import Path
import platform

import numpy as np
import torch
import torch.nn.functional as F


# Fixed before execution, not fitted to either backend's observed errors.
TOLERANCES = {
    "rms_norm": (1e-6, 1e-5),
    "layer_norm": (1e-6, 1e-5),
    "softmax": (1e-7, 1e-5),
    "sum": (1e-4, 1e-5),
    "matmul": (2e-4, 1e-4),
    "rsqrt": (1e-6, 1e-5),
    "silu": (1e-6, 1e-5),
    "sigmoid": (1e-6, 1e-5),
    "relu": (0, 0),
    "max_pool2d": (0, 0),
    "bilinear2d": (3e-6, 0),
    "amin": (0, 0),
    "amax": (0, 0),
    "argmin": (0, 0),
    "argmax": (0, 0),
    "gelu_erf": (1e-6, 1e-5),
    "gelu_tanh": (1e-6, 1e-5),
    "tanh": (1e-6, 1e-5),
    "erf": (1e-6, 1e-5),
    "sqrt": (1e-6, 1e-5),
    "reciprocal": (1e-6, 1e-5),
    "exp": (1e-6, 1e-5),
    "log": (1e-6, 1e-5),
    "sin": (1e-6, 1e-5),
    "cos": (1e-6, 1e-5),
    "abs": (0, 0),
    "neg": (0, 0),
    "square": (0, 0),
    "ceil": (0, 0),
    "floor": (0, 0),
    "round": (0, 0),
    "sign": (0, 0),
    "add": (0, 0),
    "sub": (0, 0),
    "mul": (0, 0),
    "div": (1e-6, 1e-5),
    "cross_entropy": (1e-6, 1e-5),
    "conv1d": (2e-4, 1e-4),
    "conv2d": (2e-4, 1e-4),
    "conv_transpose1d": (2e-4, 1e-4),
    "conv_transpose2d": (2e-4, 1e-4),
    "avg_pool2d": (1e-6, 1e-5),
    "nearest2d": (0, 0),
    "index_select": (0, 0),
    "gather": (0, 0),
    "scatter": (0, 0),
    "scatter_add": (0, 0),
    "index_add": (0, 0),
    "sort_keys": (0, 0),
    "sort": (0, 0),
    "argsort": (0, 0),
    "dropout": (0, 0),
}


def cases(seed, dtype=torch.float32):
    rng = torch.Generator(device="cpu").manual_seed(seed)
    result = []

    def random(*shape):
        return torch.randn(shape, generator=rng, dtype=dtype)

    def add(name, op, *, kernel=None, stride=None, size=None, align_corners=None, allow_nonfinite=False,
            convolution=None, axis=None, descending=None, probability=None, **inputs):
        atol, rtol = TOLERANCES[op]
        if dtype == torch.float64 and (atol, rtol) != (0, 0):
            atol, rtol = (1e-11, 1e-12) if op in ("sum", "matmul", "cross_entropy",
                "conv1d", "conv2d", "conv_transpose1d", "conv_transpose2d") else (1e-12, 1e-12)
        case = {"name": name, "op": op, "atol": atol, "rtol": rtol}
        if op in ("rms_norm", "layer_norm"):
            case["eps"] = 1e-6
        if op in ("max_pool2d", "avg_pool2d"):
            case.update(kernel=kernel, stride=stride)
        if op == "bilinear2d":
            case.update(size=size, align_corners=align_corners)
        if op == "nearest2d":
            case["size"] = size
        for key, value in [("convolution", convolution), ("axis", axis),
                           ("descending", descending), ("probability", probability)]:
            if value is not None:
                case[key] = value
        if allow_nonfinite:
            case["allow_nonfinite"] = True
        result.append((case, inputs))

    def rows(name, x):
        add(f"rms_norm_{name}", "rms_norm", input=x, weight=random(x.shape[-1]))
        add(f"softmax_{name}", "softmax", input=x)
        add(f"sum_{name}", "sum", input=x)

    for shape in [(1, 1), (3, 7), (4, 32), (5, 33), (2, 257),
                  (3, 513), (1, 2048), (17, 2048), (4097, 33), (2, 3, 33)]:
        rows("random_" + "x".join(map(str, shape)), random(*shape))
    rows("zero", torch.zeros((2, 257), dtype=dtype))
    rows("tiny", random(3, 513) * 1e-8)
    dominant = random(2, 2048) * 0.01
    dominant[:, 0] = 64
    rows("dominant", dominant)
    # np.save retains this dense column-major layout; Rust must use logical values.
    rows("fortran", random(33, 5).T)
    paired = random(4, 1024)
    add("sum_cancellation", "sum", input=torch.cat((paired, -paired), dim=-1))
    logits = torch.full((2, 2048), -16.0, dtype=dtype)
    logits[:, 0] = 0
    add("softmax_small_tail", "softmax", input=logits)
    for m, k, n in [(1, 1, 1), (3, 7, 5), (16, 32, 17),
                    (7, 257, 9), (3, 2048, 17), (32, 64, 32)]:
        add(f"matmul_{m}x{k}x{n}", "matmul", input=random(m, k), rhs=random(k, n))
    add("matmul_batched", "matmul", input=random(2, 3, 33), rhs=random(1, 33, 7))
    add("matmul_fortran", "matmul", input=random(5, 33), rhs=random(17, 33).T)
    activation = torch.cat((random(2048) * 8, torch.tensor(
        [-100.0, -90.0, -87.0, -0.0, 0.0, 87.0, 90.0, 100.0], dtype=dtype)))
    for op in ("silu", "sigmoid", "relu"):
        add(f"{op}_wide", op, input=activation)
    add("rsqrt_positive", "rsqrt", input=torch.cat((random(2048).abs() + 1e-6,
        torch.tensor([1e-45, 1e-38, 1e-20, 1.0, 2.0, 1e30], dtype=dtype))))
    for shape, kernel, stride in [
            ((1, 1, 2, 2), (2, 2), (2, 2)),
            ((1, 3, 17, 33), (3, 2), (1, 2)),
            ((2, 4, 64, 64), (2, 2), (2, 2)),
            ((1, 8, 129, 257), (3, 3), (1, 1))]:
        add("max_pool2d_random_" + "x".join(map(str, shape)), "max_pool2d",
            kernel=kernel, stride=stride, input=random(*shape))
    for shape, size, align in [
            ((1, 1, 3, 5), (7, 11), False),
            ((1, 1, 3, 5), (7, 11), True),
            ((1, 3, 17, 33), (9, 19), False),
            ((1, 4, 64, 64), (129, 129), False),
            ((1, 8, 129, 257), (65, 129), True),
            ((1, 1, 3, 5), (71, 83), False)]:
        add("bilinear2d_" + "x".join(map(str, shape)) + "_to_" +
            "x".join(map(str, size)) + ("_aligned" if align else "_half_pixel"),
            "bilinear2d", size=size, align_corners=align, input=random(*shape))
    for name, x in [
            ("3x7", random(3, 7)), ("1x2048", random(1, 2048)),
            ("17x2048", random(17, 2048)), ("4097x33", random(4097, 33)),
            ("fortran", random(33, 5).T),
            ("nonfinite", torch.tensor([
                [1., float("nan"), 2., float("nan"), 0.],
                [float("nan")] * 5, [float("inf")] * 5,
                [-float("inf")] * 5, [-0., 0., -0., 0., -0.],
                [2., 7., 7., -1., -1.]], dtype=dtype))]:
        for op in ("amin", "amax", "argmin", "argmax"):
            add(f"{op}_{name}", op, input=x, allow_nonfinite=name == "nonfinite")
    for name, x in [
            ("3x7", random(3, 7)), ("1x2048", random(1, 2048)),
            ("17x2048", random(17, 2048)), ("4097x33", random(4097, 33)),
            ("fortran", random(33, 5).T),
            ("constant", torch.full((2, 257), 3.0, dtype=dtype)),
            ("large_offset", random(3, 513) * 0.01 + 1000)]:
        add(f"layer_norm_{name}", "layer_norm", input=x,
            weight=random(x.shape[-1]), bias=random(x.shape[-1]))
    for cols in (4, 2048):
        add(f"layer_norm_large_offset_3x{cols}", "layer_norm",
            input=random(3, cols) * 0.01 + 1000, weight=random(cols), bias=random(cols))
    # Append new families so the original F32 corpus retains its input bits.
    pointwise = torch.cat((random(2048) * 3, torch.tensor(
        [-8., -3., -1., -0.5, -0., 0., 0.5, 1., 3., 8.], dtype=dtype)))
    for op in ("gelu_erf", "gelu_tanh", "tanh", "erf", "sin", "cos",
               "abs", "neg", "square", "ceil", "floor", "round", "sign"):
        add(f"{op}_signed", op, input=pointwise)
    positive = torch.cat((random(2048).abs() + 1e-6,
                          torch.tensor([1e-30, 1e-20, 1., 2., 1e20, 1e30], dtype=dtype)))
    for op in ("sqrt", "reciprocal", "log"):
        add(f"{op}_positive", op, input=positive)
    add("exp_range", "exp", input=torch.linspace(-80, 80, 257, dtype=dtype))
    left, right = random(3, 17), random(1, 17) + 0.25
    for op in ("add", "sub", "mul", "div"):
        add(f"{op}_broadcast", op, input=left, rhs=right)
    for shape in [(3, 7), (2, 257), (2, 3, 33), (2, 2048)]:
        add("cross_entropy_" + "x".join(map(str, shape)), "cross_entropy", input=random(*shape),
            targets=torch.randint(shape[-1], shape[:-1], generator=rng))
    for name, x in [("zero", torch.zeros((2, 33), dtype=dtype)),
                    ("large_offset", random(3, 513) + 1000)]:
        add(f"cross_entropy_{name}", "cross_entropy", input=x,
            targets=torch.randint(x.shape[-1], x.shape[:-1], generator=rng))
    for op, shape, weight, stride, dilation, padding, output_padding in [
            ("conv1d", (2, 4, 9), (6, 2, 3), [2], [2], [2], [0]),
            ("conv2d", (2, 4, 7, 9), (6, 2, 3, 2), [2, 1], [1, 2], [1, 1], [0, 0]),
            ("conv_transpose1d", (2, 4, 5), (4, 3, 3), [2], [2], [1], [1]),
            ("conv_transpose2d", (2, 4, 3, 4), (4, 3, 2, 3), [2, 3], [1, 2], [1, 2], [1, 2])]:
        add(f"{op}_grouped", op, input=random(*shape), weight=random(*weight),
            convolution={"stride": stride, "dilation": dilation, "padding": padding,
                         "output_padding": output_padding, "groups": 2})
    spatial = random(2, 3, 5, 7)
    add("avg_pool2d_rectangular", "avg_pool2d", input=spatial, kernel=[2, 3], stride=[1, 2])
    add("nearest2d_mixed_resize", "nearest2d", input=spatial, size=[8, 4])
    base, source = random(2, 4, 3), random(2, 2, 3)
    read_indices, write_indices = torch.tensor([3, 1, 3]), torch.tensor([3, 1])
    add("index_select_repeated_reads", "index_select", input=base, indices=read_indices, axis=1)
    add("gather_repeated_reads", "gather", input=base,
        indices=read_indices[None, :, None].expand(2, 3, 3).contiguous(), axis=1)
    # Collision order and Clumsy's sentinel extension are not native Torch contracts.
    for op in ("scatter", "scatter_add", "index_add"):
        indices = write_indices if op == "index_add" else write_indices[None, :, None].expand(2, 2, 3).contiguous()
        add(f"{op}_unique_updates", op, input=base, source=source, indices=indices, axis=1)
    keys = torch.tensor([[3., -2., 3., 1., -2., 5., 1.],
                         [7., 7., 7., 7., 7., 7., 7.],
                         [-4., -3., -2., -1., 1., 2., 3.]], dtype=dtype)
    for descending in (False, True):
        for op in ("sort_keys", "sort", "argsort"):
            add(f"{op}_{'desc' if descending else 'asc'}_stable", op, input=keys, descending=descending)
    for probability in (0., 1.):
        add(f"dropout_p{int(probability)}", "dropout", input=random(7, 37).abs() + 1,
            probability=probability)
    return result


def forward(case, inputs):
    x = inputs["input"]
    if case["op"] == "rms_norm":
        return F.rms_norm(x, (x.shape[-1],), inputs["weight"], eps=case["eps"])
    if case["op"] == "layer_norm":
        return F.layer_norm(x, (x.shape[-1],), inputs["weight"], inputs["bias"], eps=case["eps"])
    if case["op"] == "softmax":
        return torch.softmax(x, dim=-1)
    if case["op"] == "sum":
        return torch.sum(x, dim=-1, keepdim=True)
    if case["op"] in ("amin", "amax", "argmin", "argmax"):
        return getattr(torch, case["op"])(x, dim=-1, keepdim=True)
    if case["op"] == "matmul":
        return torch.matmul(x, inputs["rhs"])
    if case["op"] == "rsqrt":
        return torch.rsqrt(x)
    if case["op"] == "silu":
        return F.silu(x)
    if case["op"] == "sigmoid":
        return torch.sigmoid(x)
    if case["op"] == "relu":
        return F.relu(x)
    if case["op"] in ("gelu_erf", "gelu_tanh"):
        return F.gelu(x, approximate="none" if case["op"] == "gelu_erf" else "tanh")
    if case["op"] in ("tanh", "erf", "sqrt", "reciprocal", "exp", "log", "sin", "cos",
                      "abs", "neg", "square", "ceil", "floor", "round", "sign"):
        return getattr(torch, case["op"])(x)
    if case["op"] in ("add", "sub", "mul", "div", "maximum", "minimum"):
        return getattr(torch, case["op"])(x, inputs["rhs"])
    if case["op"] == "fma":
        return torch.addcmul(inputs["addend"], x, inputs["rhs"])
    if case["op"] == "where":
        return torch.where(inputs["mask"], x, inputs["rhs"])
    if case["op"] == "clamp":
        return torch.clamp(x, min=inputs["min"], max=inputs["max"])
    if case["op"] == "cross_entropy":
        return F.cross_entropy(x.reshape(-1, x.shape[-1]), inputs["targets"].reshape(-1),
                               reduction="none").reshape(x.shape[:-1])
    if case["op"] in ("conv1d", "conv2d", "conv_transpose1d", "conv_transpose2d"):
        config = dict(case["convolution"])
        if not case["op"].startswith("conv_transpose"):
            del config["output_padding"]
        return getattr(F, case["op"])(x, inputs["weight"], **config)
    if case["op"] == "avg_pool2d":
        return F.avg_pool2d(x, case["kernel"], case["stride"])
    if case["op"] == "nearest2d":
        return F.interpolate(x, size=case["size"], mode="nearest")
    if case["op"] in ("index_select", "gather"):
        return getattr(torch, case["op"])(x, case["axis"], inputs["indices"])
    if case["op"] in ("scatter", "scatter_add", "index_add"):
        return getattr(torch, case["op"])(x, case["axis"], inputs["indices"], inputs["source"])
    if case["op"] in ("sort_keys", "sort", "argsort"):
        result = torch.sort(x, dim=-1, descending=case["descending"], stable=True)
        return result.indices if case["op"] == "argsort" else result.values
    if case["op"] == "dropout":
        return F.dropout(x, p=case["probability"], training=True)
    if case["op"] == "max_pool2d":
        return F.max_pool2d(x, case["kernel"], case["stride"])
    if case["op"] == "bilinear2d":
        return F.interpolate(x, size=case["size"], mode="bilinear", align_corners=case["align_corners"])
    raise ValueError(f"unknown operation {case['op']}")


def save(root, relative, value, allow_nonfinite=False):
    if value.dtype not in (torch.float32, torch.float64, torch.int64) or (
            not allow_nonfinite and not torch.isfinite(value).all().item()):
        raise ValueError(f"{relative}: expected F32/F64 or index I64 values; nonfinite values need explicit admission")
    np.save(root / relative, value.detach().cpu().numpy(), allow_pickle=False)
    return str(relative)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[1] / "target/pytorch-parity")
    parser.add_argument("--device", choices=["cpu", "cuda", "both"], default="both")
    parser.add_argument("--dtype", choices=["f32", "f64"], default="f32")
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    devices = ["cpu", "cuda"] if args.device == "both" else [args.device]
    if "cuda" in devices and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable; use --device cpu for a CPU-only corpus")
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("output must be a new or empty directory; choose another --output")

    torch.set_num_threads(args.threads)
    torch.set_default_dtype(torch.float32)
    # Use the explicit precision API, not a mix of new and legacy TF32 settings.
    torch.backends.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    provenance = {
        "torch": torch.__version__, "numpy": np.__version__,
        "platform": platform.platform(), "cuda_runtime": torch.version.cuda,
        "cuda_device": torch.cuda.get_device_name(0) if "cuda" in devices else None,
        "seed": args.seed, "threads": torch.get_num_threads(), "dtype": "float32" if args.dtype == "f32" else "float64",
        "torch_git": torch.version.git_version,
        "fp32_precision": torch.backends.fp32_precision,
        "cuda_matmul_precision": torch.backends.cuda.matmul.fp32_precision,
        "autocast": False, "devices": devices,
        "rms_norm": "torch.nn.functional.rms_norm, explicit eps, last dimension",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    # Also protect a custom output directory inside the repository from git add.
    (args.output / ".gitignore").write_text("*\n")
    manifest = {"version": 1, "provenance": provenance, "cases": []}
    with torch.inference_mode():
        for case, inputs in cases(args.seed, torch.float32 if args.dtype == "f32" else torch.float64):
            directory = Path(case["name"])
            (args.output / directory).mkdir()
            case["inputs"] = {
                name: save(args.output, directory / f"{name}.npy", value, case.get("allow_nonfinite", False))
                for name, value in inputs.items()
            }
            case["expected"] = {}
            for device in devices:
                values = {name: value.to(device) for name, value in inputs.items()}
                with torch.autocast(device_type=device, enabled=False):
                    output = forward(case, values)
                case["expected"][device] = save(
                    args.output, directory / f"expected_{device}.npy", output, case.get("allow_nonfinite", False))
            manifest["cases"].append(case)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"PYTORCH_PARITY_GENERATED cases={len(manifest['cases'])} "
          f"devices={','.join(devices)} output={args.output}")


if __name__ == "__main__":
    main()
