#!/usr/bin/env python3
"""Check arithmetic, Q8_0 decode, RNG and algebraic_on_accurate through production APIs.
Run with --target cpu|cuda|amdgpu. Emits LLVM IR and assembly (also CUDA CUBIN).
Uses locked offline builds; checks lowering, not device launch or numerical accuracy.
"""
from pathlib import Path
import argparse
import json
import os
import re
import runpy
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--target", required=True, choices=["cpu", "cuda", "amdgpu"])
options = parser.parse_args()
root = Path(__file__).resolve().parents[2]
out = root / "target/algebraic-builtins" / options.target
out.mkdir(parents=True, exist_ok=True)
cuda = options.target == "cuda"
amd = options.target == "amdgpu"
host = subprocess.check_output(["rustc", "-vV"], text=True).split("host: ")[1].splitlines()[0]
target = "nvptx64-nvidia-cuda" if cuda else "amdgcn-amd-amdhsa" if amd else host
if cuda or amd:
    query_flags = runpy.run_path(str(root / "tools/device_rustflags.py"))["query_flags"]
if cuda:
    flags = query_flags(root, "cuda", "--sm", "sm_89", "--ptx", "8.8",
                        "--core", "installed", "--panic", "abort",
                        "--debuginfo", "0", "--strip", "debuginfo")
    # Separate diagnostic bodies and LLVM verification are fixture-specific.
    flags += ["-Z", "merge-functions=disabled", "-Z", "verify-llvm-ir"]
elif amd:
    # Linker-plugin LTO keeps machine-code generation out of this IR check; an
    # eager gfx1201 lowering of compute's decimal routines crashes LLVM 23.1.5.
    # This IR-only probe intentionally leaves the wave ABI unresolved.
    flags = query_flags(root, "hip", "--gpu", "gfx1201", "--wave", "unresolved",
                        "--panic", "abort", "--link", "lto")
    flags += ["-C", "debuginfo=0", "-Z", "verify-llvm-ir"]
else:
    flags = ["-C", "opt-level=3", "-C", "panic=abort", "-C", "codegen-units=1",
             "-C", "debuginfo=0", "-C", "overflow-checks=off", "-C", "debug-assertions=off",
             "-Z", "merge-functions=disabled", "-Z", "verify-llvm-ir"]
fixture = root / "clumsy-compute/tests/common/algebraic_builtins.rs"
source = out / "fixture.rs"
source.write_text('#![no_std]\n#![allow(unsafe_op_in_unsafe_fn)]\n'
                  '#![cfg_attr(target_arch="nvptx64",feature(abi_ptx))]\n'
                  + f'#[path={json.dumps(str(fixture))}] mod kernels;\n')
fp_flags = {"reassoc", "nnan", "ninf", "nsz", "arcp", "contract", "afn", "fast"}

settings = out / "algebraic-on.json"
settings.write_text(json.dumps({"clumsy": {"math": {"algebraic_on_accurate": "On"}}}))
for mode in ["default", "on", "strict", "strict-on"]:
    strict = mode.startswith("strict")
    accurate_algebraic = mode == "on"
    env = dict(os.environ, CARGO_ENCODED_RUSTFLAGS="\x1f".join(flags), CARGO_INCREMENTAL="0")
    for variable in ["RUSTFLAGS", "CLUMSY_CONFIG", "CLUMSY_CONFIG_GENERATE"]:
        env.pop(variable, None)
    if mode in {"on", "strict-on"}:
        env["CLUMSY_CONFIG"] = str(settings)

    def run(label, command):
        result = subprocess.run(command, cwd=root, env=env, text=True, capture_output=True)
        (out / f"{mode}-{label}.log").write_text(result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError((mode, label, result.stderr[-8000:]))
        return result.stdout

    features = ["strict-math"] if strict else []
    command = ["cargo", "build", "--locked", "--offline", "--release", "-p", "clumsy-compute",
               "--no-default-features", "--target", target, "--message-format=json", "-j", "2",
               "--target-dir", str(root / "target/algebraic-builtins/build")]
    if features:
        command += ["--features", ",".join(features)]
    if amd:
        command += ["-Zbuild-std=core"]
    records = [json.loads(line) for line in run("build", command).splitlines() if line.startswith("{")]
    artifacts = [record for record in records if record.get("reason") == "compiler-artifact"]
    command = ["rustc", "--edition=2024", "--crate-name=algebraic_builtins", "--crate-type=" + ("cdylib" if cuda else "rlib"),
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
        run("codegen", command + [str(source), f"--emit=link,llvm-ir={ir}", "-o", str(image)])
        run("assemble", ["ptxas", "-arch=sm_89", "-O3", str(image), "-o", str(out / (mode + ".cubin"))])
    else:
        run("codegen", command + [str(source), f"--emit=llvm-ir={ir},asm={out / (mode + '.s')}"])
    text = ir.read_text()

    def body(symbol):
        match = re.search(r"define [^\n]*@" + symbol + r"\(", text)
        assert match, (mode, symbol)
        return text[match.start():text.index("\n}", match.start())]

    def arithmetic(symbol):
        instructions = re.findall(r"\b(fadd|fsub|fmul|fdiv) ([^\n]+)", body(symbol))
        assert instructions, (mode, symbol, body(symbol))
        return [set(rest.split()) & fp_flags for _, rest in instructions]

    for dtype in ["f32", "f64"]:
        for op in ["add", "sub", "mul", "div"]:
            ordinary = arithmetic(f"{op}_ordinary_{dtype}")
            relaxed = arithmetic(f"{op}_algebraic_{dtype}")
            assert all(not flags for flags in ordinary), ordinary
            assert all("reassoc" in flags and not flags & {"nnan", "ninf", "fast"} for flags in relaxed), relaxed
            expected = ordinary[0] if strict else relaxed[0]
            paths = ["recipe"] if op == "div" else ["scalar", "scratch", "bound", "packet", "packet_scalar"]
            if op != "div" and not (cuda or amd):
                paths += ["packet256", "packet512"]
            for path in paths:
                actual = arithmetic(f"{op}_{path}_{dtype}")
                assert all(flags == expected for flags in actual), (mode, op, dtype, path, expected, actual)
            if op == "mul" and dtype == "f32":
                for symbol in ["q8_0_read_f32", "q8_0_read_bf16"]:
                    mul = re.findall(r"\bfmul ([^\n]*?)\bfloat ", body(symbol))
                    assert len(mul) == 1 and set(mul[0].split()) == expected, (mode, symbol, expected, mul)
        actual = arithmetic(f"polynomial_{dtype}")
        assert all(flags == expected for flags in actual), (mode, dtype, "polynomial", expected, actual)
        full_expected = relaxed[0] if accurate_algebraic else ordinary[0]
        for path in ["div_full", "div_full_packet"]:
            symbol = f"{path}_{dtype}"
            if cuda and dtype == "f32" and not accurate_algebraic:
                assert "@llvm.nvvm.div.rn.f(" in body(symbol), body(symbol)
            else:
                assert all(flags == full_expected for flags in arithmetic(symbol)), (mode, symbol, body(symbol))
        for path in ["native_forward", "radial", "normal", "accurate_recipe", "accurate_forward", "full_forward"]:
            actual = arithmetic(f"{path}_{dtype}")
            enabled = accurate_algebraic if path.startswith(("accurate_", "full_")) else not strict
            if enabled:
                assert any("reassoc" in flags for flags in actual), (mode, dtype, path, actual)
            else:
                # Range checks in an inlined evaluator can prove nnan/ninf.
                # They do not permit reassociation or other algebraic transforms.
                assert all(flags <= {"nnan", "ninf"} for flags in actual), (mode, dtype, path, actual)
        if cuda or amd:
            assert not re.search(r"define [^\n]*@add_packet256_", text), (mode, "target alias")
    print(f"PASS {options.target} {mode}: built-in scalar/scratch/bound/packet, Q8_0 F32/BF16, polynomial, recipe, full division, forward math, RNG and target aliases", flush=True)
