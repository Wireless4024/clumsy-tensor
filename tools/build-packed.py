#!/usr/bin/env python3
"""Build and inspect the common packed-value fixture, never the parent workspace.
Usage: python3 tools/build-packed.py sm_89
Rust -> LLVM verifier -> PTX -> ptxas -> SASS. No GPU execution or benchmarking.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import runpy
import subprocess

ROOT = Path(__file__).resolve().parents[1]
query_flags = runpy.run_path(str(ROOT / "tools/device_rustflags.py"))["query_flags"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sm", choices=["sm_70", "sm_80", "sm_89", "sm_90", "sm_100a", "sm_120a"])
    args = parser.parse_args()
    out = ROOT / "target/packed-foundation" / ("nvptx-" + args.sm)
    out.mkdir(parents=True, exist_ok=True)
    # The fixture targets PTX 8.7 on the installed core and verifies its IR.
    flags = query_flags(ROOT, "cuda", "--sm", args.sm, "--ptx", "8.7",
                        "--core", "installed", "--debuginfo", "0", "--strip", "debuginfo")
    flags += ["-Z", "verify-llvm-ir"]
    env = dict(os.environ, CARGO_ENCODED_RUSTFLAGS="\x1f".join(flags), CARGO_TARGET_DIR=str(out / "cargo"))
    commands = []

    def run(command, log, stdout=None):
        commands.append(command)
        with (out / log).open("w") as err:
            if stdout:
                with (out / stdout).open("w") as output:
                    result = subprocess.run(command, cwd=ROOT, env=env, stdout=output, stderr=err)
            else:
                result = subprocess.run(command, cwd=ROOT, env=env, stdout=err, stderr=subprocess.STDOUT)
        (out / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")
        if result.returncode:
            raise RuntimeError((out / log).read_text())

    run(["cargo", "build", "-p", "clumsy-compute", "--release", "--locked", "--offline",
         "--target", "nvptx64-nvidia-cuda", "--no-default-features",
         "--message-format=json"], "cargo.log", "cargo.jsonl")
    artifacts = [item for line in (out / "cargo.jsonl").read_text().splitlines()
                 if (item := json.loads(line)).get("reason") == "compiler-artifact"]
    command = ["rustc", "--edition=2024", "--crate-name=packed_kernels", "--crate-type=cdylib",
               "--target", "nvptx64-nvidia-cuda"] + flags
    for artifact in artifacts:
        if artifact["target"]["name"] == "clumsy_compute":
            for path in artifact["filenames"]:
                if Path(path).suffix in {".rlib", ".rmeta"}:
                    command += ["--extern", "clumsy_compute=" + path]
    for directory in sorted({str(Path(p).parent) for a in artifacts for p in a["filenames"]}):
        command += ["-L", "dependency=" + directory]
    command += [str(ROOT / "tools/packed-kernels.rs")]
    run(command + ["--emit=llvm-ir=" + str(out / "packed.ll")], "rustc.log")
    run(command + ["--emit=link", "-o", str(out / "packed.ptx")], "link.log")
    binary_sm = "sm_89" if args.sm == "sm_70" else args.sm
    run(["ptxas", "-arch=" + binary_sm, "-O3", "-v", str(out / "packed.ptx"), "-o", str(out / "packed.cubin")], "ptxas.log")
    run(["cuobjdump", "--dump-sass", str(out / "packed.cubin")], "packed.sass")
    run(["cuobjdump", "--dump-resource-usage", str(out / "packed.cubin")], "resources.log")
    ir = (out / "packed.ll").read_text()
    ptx = (out / "packed.ptx").read_text()
    if re.search(r"^\s*(?:@!?%p\d+\s+)?call(?:\.|\s)", ptx, re.M):
        raise RuntimeError("linked packed PTX contains an out-of-line call")
    resources = (out / "resources.log").read_text()
    if any(int(n) for n in re.findall(r"(?:STACK|LOCAL):(\d+)", resources)):
        raise RuntimeError("packed fixture has stack/local storage; inspect resources.log")
    controls = {}
    if args.sm not in {"sm_70", "sm_80"}:
        for name, intrinsic, expected in [
            ("pair_e4_encode", "ff.to.e4m3x2.rn", 1),
            ("quad_e4_encode", "ff.to.e4m3x2.rn", 2),
            ("pair_e4_decode", "e4m3x2.to.f16x2.rn", 1),
        ]:
            match = re.search(r"^define [^\n]*@" + name + r"\([^\n]*\).*?^}", ir, re.M | re.S)
            if not match:
                raise RuntimeError(f"missing control kernel {name}")
            count = len(re.findall(r"\bcall\b[^\n]*@llvm\.nvvm\." + re.escape(intrinsic) + r"\(", match.group()))
            if count != expected:
                raise RuntimeError(f"{name}: expected {expected} conversions, got {count}")
            controls[name] = count
    report = {"source_sm": args.sm, "binary_sm": binary_sm,
              "no_calls": True, "no_stack_or_local": True, "intrinsic_counts": controls,
              "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in [out / "packed.ll", out / "packed.ptx", out / "packed.cubin", out / "packed.sass"]}}
    (out / "build.json").write_text(json.dumps(report, indent=2) + "\n")
    print("PACKED_BUILD_PASS", args.sm, "controls=" + str(controls))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        raise SystemExit(str(error)) from error
