#!/usr/bin/env python3
"""Build/link the compute-only CUDA activation fixture for SM89.
Run from any directory: python3 clumsy-compute/tests/build_activations.py
Requires the repository's installed CUDA/Rust toolchain. All output is ignored.
Compiler artifact records supply dependency paths; no Tensor/NN build is used.
https://doc.rust-lang.org/rustc/platform-support/nvptx64-nvidia-cuda.html
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import runpy
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--backward", action="store_true", help="build the configured unary VJP fixture")
parser.add_argument("--vendor-math", action="store_true", help="select and verify ordinary CUDA vendor math leaves")
options = parser.parse_args()
root = Path(__file__).resolve().parents[2]
query_flags = runpy.run_path(str(root / "tools/device_rustflags.py"))["query_flags"]
out = root / ("target/unary-backward" if options.backward else "target/compute-variants")
if options.vendor_math:
    out /= "vendor-math"
out /= "device"
out.mkdir(parents=True, exist_ok=True)
# Installed-core ABI and diagnostic stripping stay part of this CUDA fixture.
flags = query_flags(root, "cuda", "--sm", "sm_89", "--ptx", "8.8",
                    "--core", "installed", "--panic", "abort",
                    "--debuginfo", "0", "--strip", "debuginfo")
flags += ["-Z", "verify-llvm-ir"]
env = dict(os.environ, CARGO_ENCODED_RUSTFLAGS="\x1f".join(flags))
commands = []

def run(args, stdout, stderr):
    commands.append(args)
    (out / "commands.json").write_text(json.dumps(commands, indent=2))
    with (out / stdout).open("w") as output, (out / stderr).open("w") as errors:
        result = subprocess.run(args, cwd=root, env=env, stdout=output, stderr=errors)
    if result.returncode:
        print((out / stderr).read_text()[-8000:])
        raise SystemExit(result.returncode)

run(["cargo", "build", "-p", "clumsy-compute", "--locked", "--release",
     "--target", "nvptx64-nvidia-cuda", "--no-default-features"]
    + (["--features", "vendor-math"] if options.vendor_math else [])
    + ["--message-format=json"],
    "cargo.jsonl", "cargo.log")
artifacts = [value for line in (out / "cargo.jsonl").read_text().splitlines()
             if (value := json.loads(line)).get("reason") == "compiler-artifact"]
args = ["rustc", "--edition=2024", "--crate-name=activation_kernels", "--crate-type=cdylib",
        "--target", "nvptx64-nvidia-cuda"] + flags
for artifact in artifacts:
    name = artifact["target"]["name"]
    if name in {"clumsy_compute", "clumsy_gpu_intrinsics"}:
        for path in artifact["filenames"]:
            if Path(path).suffix in {".rlib", ".rmeta"}:
                args += ["--extern", name + "=" + path]
for path in sorted({str(Path(p).parent) for a in artifacts for p in a["filenames"]}):
    args += ["-L", "dependency=" + path]
fixture = "unary_backward_kernels.rs" if options.backward else "activation_kernels.rs"
args += [str(root / "clumsy-compute/tests/common" / fixture)]
run(args + ["--emit=llvm-ir=" + str(out / "activation.ll")], "rustc.stdout", "rustc.log")
if not options.backward:
    ir = (out / "activation.ll").read_text()
    leaves = {"exp_f32": "__nv_expf", "expm1_f32": "__nv_expm1f",
              "sin_f32": "__nv_sinf", "cos_f32": "__nv_cosf", "tanh_native": "__nv_tanhf",
              "erf_f32": "__nv_erff", "normcdf_f32": "__nv_erfcf",
              "log_f32": "__nv_logf", "elu_f32": "__nv_expm1f", "pow_f32": "__nv_powf",
              "sqrt_f64": "__nv_sqrt", "rsqrt_f32": "__nv_rsqrtf", "rsqrt_f64": "__nv_rsqrt"}
    for name, symbol in leaves.items():
        body = re.search(r"define [^\n]*@value_" + name + r"\([\s\S]*?^}", ir, re.MULTILINE)
        assert body, f"missing production value probe: {name}"
        assert (f"@{symbol}(" in body[0]) == options.vendor_math, (name, symbol, options.vendor_math)
    print("VENDOR_MATH_DISPATCH", options.vendor_math, len(leaves), "leaves")
    for name, symbol in [("f32", "llvm.nvvm.rsqrt.approx.f"), ("f64", "llvm.nvvm.rsqrt.approx.ftz.d")]:
        body = re.search(r"define [^\n]*@value_rsqrt_approx_" + name + r"\([\s\S]*?^}", ir, re.MULTILINE)
        assert body and f"@{symbol}(" in body[0], (name, symbol)
    print("RSQRT_APPROX_DISPATCH", "f32/f64")
# --emit=asm alone omits out-of-line device dependencies. Run the NVPTX
# bitcode linker, exactly as a cdylib build does, before assembling the PTX.
run(args + ["--emit=link", "-o", str(out / "activation-linked.ptx")], "link.stdout", "link.log")
if not options.backward and not options.vendor_math:
    ptx = (out / "activation-linked.ptx").read_text()
    for name, approximate in [("tanh_f32", True), ("tanh_accurate_f32", False)]:
        body = re.search(r"\.entry " + name + r"\([\s\S]*?^}", ptx, re.MULTILINE)
        assert body and ("tanh.approx.f32" in body[0]) == approximate, name
    print("TANH_APPROX_DISPATCH", "native only")
run(["ptxas", "-arch=sm_89", "-O3", "-v", str(out / "activation-linked.ptx"),
     "-o", str(out / "activation.cubin")], "ptxas.stdout", "ptxas.log")
run(["cuobjdump", "--dump-sass", str(out / "activation.cubin")], "activation.sass", "disasm.log")
(out / "images.json").write_text(json.dumps({p.name: hashlib.sha256(p.read_bytes()).hexdigest()
    for p in [out / "activation.ll", out / "activation-linked.ptx", out / "activation.cubin"]}, indent=2))
print("COMPUTE_ONLY_CUDA_ASSEMBLED", out)
