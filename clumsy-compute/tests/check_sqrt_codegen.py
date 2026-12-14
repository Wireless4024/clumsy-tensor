#!/usr/bin/env python3
"""Check sqrt policy/FTZ selection in CUDA PTX or AMDGPU LLVM and machine code.
Run: python3 clumsy-compute/tests/check_sqrt_codegen.py --target cuda|amdgpu
Uses locked offline release builds and the installed target tools; never launches a GPU.
This checks leaf selection, not GPU numerical accuracy or production launch transport.
"""
from pathlib import Path
import argparse
import json
import os
import re
import runpy
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--target", required=True, choices=["cuda", "amdgpu"])
options = parser.parse_args()
root = Path(__file__).resolve().parents[2]
query_flags = runpy.run_path(str(root / "tools/device_rustflags.py"))["query_flags"]
out = root / "target/sqrt-policy-migration" / options.target
out.mkdir(parents=True, exist_ok=True)
cuda = options.target == "cuda"
target = "nvptx64-nvidia-cuda" if cuda else "amdgcn-amd-amdhsa"
if cuda:
    flags = query_flags(root, "cuda", "--sm", "sm_89", "--ptx", "8.8",
                        "--core", "installed", "--panic", "abort",
                        "--debuginfo", "0", "--strip", "debuginfo")
else:
    # Linker-plugin LTO keeps this build shaped like every other AMDGPU build:
    # lowering happens at the link, where only reached code is generated (the
    # eager reproduction of the LLVM 23.1.5 decimal crash is gfx1201).
    # No native image is published, so the wave ABI remains unresolved.
    flags = query_flags(root, "hip", "--gpu", "gfx1036", "--wave", "unresolved",
                        "--panic", "abort", "--link", "lto")
    flags += ["-C", "debuginfo=0", "-C", "strip=debuginfo"]
# IR verification is a diagnostic requirement of both fixture paths.
flags += ["-Z", "verify-llvm-ir"]
source = out / "device.rs"
fixture = root / "clumsy-compute/tests/common/sqrt_kernels.rs"
source.write_text('#![no_std]\n#![cfg_attr(target_arch="nvptx64",feature(abi_ptx))]\n'
                  + f'#[path={json.dumps(str(fixture))}] mod kernels;\n')

# Common -> operation -> dtype overrides, including null inheritance and explicit Off.
for mode, common, policy, ftz, sqrt_ftz, f64_ftz, execution in [
    ("default", None, None, None, None, None, None),
    ("common-approx", "Approx", None, "On", None, None, None),
    ("sqrt-full-off", "Approx", "Full", "On", "Off", None, None),
    ("f64-off", "Approx", None, "On", "On", "Off", None),
    ("f64-on", "Full", "Approx", "Off", "Off", "On", None),
    ("null-inherit", "Approx", None, "On", None, None, None),
    ("software", "Approx", None, "On", None, None, "Software"),
    ("native", "Full", "Approx", "On", None, None, "Native"),
]:
    config = {"clumsy": {"math": {"policy": common, "ftz": ftz,
                                   "sqrt": {"policy": policy, "ftz": sqrt_ftz}},
                          "f64": {"sqrt": {"execution": execution, "ftz": f64_ftz}}}}
    if mode == "common-approx":
        del config["clumsy"]["math"]["sqrt"]
        del config["clumsy"]["f64"]
    settings = out / (mode + ".json")
    settings.write_text(json.dumps(config))
    env = dict(os.environ, CARGO_ENCODED_RUSTFLAGS="\x1f".join(flags), CARGO_NET_OFFLINE="true")
    env.pop("CLUMSY_CONFIG_GENERATE", None)
    env.pop("CLUMSY_CONFIG", None)
    if mode != "default":
        env["CLUMSY_CONFIG"] = str(settings)

    def run(label, command):
        result = subprocess.run(command, cwd=root, env=env, text=True, capture_output=True)
        (out / f"{mode}-{label}.log").write_text(result.stdout + result.stderr)
        assert result.returncode == 0, (mode, label, result.stdout[-2000:], result.stderr[-8000:])
        return result.stdout

    command = ["cargo", "build", "--locked", "--offline", "--release", "-p", "clumsy-compute",
               "--no-default-features", "--target", target, "--message-format=json"]
    if not cuda:
        command += ["-Zbuild-std=core"]
    records = [json.loads(line) for line in run("build", command).splitlines() if line.startswith("{")]
    artifacts = [record for record in records if record.get("reason") == "compiler-artifact"]
    command = ["rustc", "--edition=2024", "--crate-name=sqrt_policy_device", "--crate-type=" + ("cdylib" if cuda else "rlib"),
               "--target=" + target] + flags
    for artifact in artifacts:
        name = artifact["target"]["name"]
        if name in {"clumsy_compute", "core", "compiler_builtins"}:
            for path in artifact["filenames"]:
                if Path(path).suffix in {".rlib", ".rmeta"}:
                    command += ["--extern", name + "=" + path]
    for directory in sorted({str(Path(path).parent) for a in artifacts for path in a["filenames"]}):
        command += ["-L", "dependency=" + directory]
    ir = out / (mode + ".ll")
    if cuda:
        image = out / (mode + ".ptx")
        run("link", command + [str(source), f"--emit=link,llvm-ir={ir}", "-o", str(image)])
        run("assemble", ["ptxas", "-arch=sm_89", "-O3", str(image), "-o", str(out / (mode + ".cubin"))])
    else:
        image = ir
        run("codegen", command + [str(source), f"--emit=llvm-ir={image},asm={out / (mode + '.s')}"])
    text = image.read_text()

    def body(symbol, text=text, ptx=cuda):
        pattern = r"\.visible \.entry " + symbol + r"\(" if ptx else r"define [^\n]*@" + symbol + r"\("
        match = re.search(pattern, text)
        assert match, (mode, symbol)
        return text[match.start():text.index("\n}", match.start())]

    approx = (policy or common or "Full") == "Approx"
    f32_ftz = (sqrt_ftz or ftz or "Off") == "On"
    for dtype in ["f32", "f16", "bf16"]:
        leaf = "sqrt.approx" if cuda else "@llvm.amdgcn.sqrt.f32"
        for kind, selected in [("scalar", approx), ("packet", approx), ("full", False), ("approx", True), ("runtime", True)]:
            code = body(f"sqrt_{kind}_{dtype}")
            assert (leaf in code) == selected, (mode, dtype, kind, code)
            if cuda and selected:
                assert ("sqrt.approx.ftz.f32" in code) == f32_ftz, (mode, dtype, kind, code)
    leaf = "rsqrt.approx.ftz.f64" if cuda else "@llvm.amdgcn.sqrt.f64"
    for kind, selected in [("scalar", approx), ("packet", approx), ("full", False), ("approx", True), ("runtime", True)]:
        code = body(f"sqrt_{kind}_f64")
        assert (leaf in code) == (selected and execution is None), (mode, kind, code)
        if execution == "Native":
            assert ("sqrt.rn.f64" if cuda else "@llvm.sqrt.f64") in code, (mode, kind, code)
    subnormal = body("sqrt_subnormal_f64", ir.read_text(), False)
    flush_allowed = (f64_ftz or sqrt_ftz or ftz or "Off") == "On" and execution is None
    if cuda:
        assert ("store double 0.000000e+00" in subnormal) == flush_allowed, (mode, subnormal)
    else:
        assert ("@llvm.amdgcn.sqrt.f64" in subnormal) == flush_allowed, (mode, subnormal)
    print("SQRT_CODEGEN_PASS", options.target, mode, flush=True)
