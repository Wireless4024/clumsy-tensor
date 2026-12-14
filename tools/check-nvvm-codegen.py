#!/usr/bin/env python3
"""Check the actual common -> clumsy-gpu-intrinsics -> kernel artifacts, not a mock wrapper.
Usage: python3 tools/check-nvvm-codegen.py sm_89 [--baseline-dir DIRECTORY]
       [--checks-dir target/nvvm-integration/checks-sm_89]
First build that target with tools/build-conversions.py. No files are rebuilt.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def function_ir(text, name):
    match = re.search(r"^define [^\n]*@" + re.escape(name) + r"\([^\n]*\).*?^}", text, re.M | re.S)
    if not match:
        raise RuntimeError(f"missing LLVM definition: {name}")
    return match.group(0)


def functions_sass(text):
    parts = re.split(r"Function : (\w+)", text)
    result = {}
    for i in range(1, len(parts), 2):
        words = re.findall(r"/\*\s*(0x[0-9a-f]{16})\s*\*/", parts[i + 1])
        if len(words) % 2:
            raise RuntimeError("malformed instruction/control word stream")
        instructions = [re.sub(r"/\*[^*]*\*/", "", line).strip()
                        for line in parts[i + 1].splitlines()
                        if re.match(r"\s*/\*[0-9a-f]+\*/", line)]
        result[parts[i]] = {"words": words, "instruction_slots": len(words) // 2,
                           "non_nop_slots": sum(not line.startswith("NOP") for line in instructions)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sm", choices=["sm_70", "sm_80", "sm_89", "sm_90", "sm_100a", "sm_120a"])
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--checks-dir", type=Path)
    args = parser.parse_args()
    out = ROOT / "target/conversion-foundation" / ("nvptx-" + args.sm)
    build = json.loads((out / "build.json").read_text())
    for name, digest in build["files"].items():
        if hashlib.sha256((out / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"artifact changed after build: {name}")
    llvm = (out / "conversions.ll").read_text()
    ptx = (out / "conversions.ptx").read_text()
    declarations = set(re.findall(r"^declare [^\n]*@(llvm\.nvvm\.[^(]+)\(", llvm, re.M))
    for kernel, cast, helper in [
        ("encode_f32", r"fptrunc float \S+ to half", "clumsy_f32_to_bf16"),
        ("encode_f64", r"fptrunc double \S+ to half", "clumsy_f64_to_bf16"),
        ("decode_bits", r"fpext half \S+ to float", "clumsy_bf16_to_f32"),
    ]:
        body = function_ir(llvm, kernel)
        if not re.search(cast, body) or not re.search(r"\bcall\b[^\n]*@" + helper + r"\(", body):
            raise RuntimeError(f"{kernel}: expected typed half cast and BF16 device helper in pre-link IR")
    expected = set()
    if args.sm not in {"sm_70", "sm_80"}:
        expected.update("llvm.nvvm." + name for name in [
            "ff.to.e4m3x2.rn", "ff.to.e5m2x2.rn", "f16x2.to.e4m3x2.rn",
            "f16x2.to.e5m2x2.rn", "e4m3x2.to.f16x2.rn", "e5m2x2.to.f16x2.rn"])
        if not re.search(r"^declare <2 x half> @llvm\.nvvm\.e4m3x2\.to\.f16x2\.rn\(i16", llvm, re.M):
            raise RuntimeError("packed conversion did not use the LLVM half-vector ABI")
    if args.sm in {"sm_100a", "sm_120a"}:
        expected.update("llvm.nvvm." + name for name in [
            "ff.to.e2m1x2.rn.satfinite", "e2m1x2.to.f16x2.rn", "ff.to.ue8m0x2.rp.satfinite"])
    if not expected.issubset(declarations):
        raise RuntimeError(f"expected conversion intrinsics missing: {expected - declarations}")
    if args.sm not in {"sm_100a", "sm_120a"} and any("e2m1" in name or "ue8m0" in name for name in declarations):
        raise RuntimeError("Blackwell intrinsic escaped its target gate")
    if re.search(r"^\s*(?:@!?%p\d+\s+)?call(?:\.|\s)", ptx, re.M):
        raise RuntimeError("PTX still contains a function call")
    calls = None
    if args.checks_dir:
        diagnostic_build = json.loads((args.checks_dir / "build.json").read_text())
        for name, digest in diagnostic_build["files"].items():
            if hashlib.sha256((args.checks_dir / name).read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"diagnostic artifact changed: {name}")
        diagnostic_ir = (args.checks_dir / "conversions.ll").read_text()
        duplicate = function_ir(diagnostic_ir, "nvvm_duplicate_half")
        dead = function_ir(diagnostic_ir, "nvvm_dead_half")
        calls = len(re.findall(r"fptrunc float \S+ to half", duplicate))
        if calls != 1 or "fptrunc" in dead or re.search(r"\bload\b", dead):
            raise RuntimeError("duplicate/dead conversion optimization regressed")
    resources = subprocess.check_output(["cuobjdump", "--dump-resource-usage", str(out / "conversions.cubin")], text=True)
    if any(int(n) for n in re.findall(r"(?:STACK|LOCAL):(\d+)", resources)):
        raise RuntimeError("optimized conversion fixture has stack/local storage")
    (out / "nvvm-resources.log").write_text(resources)
    sass = functions_sass((out / "conversions.sass").read_text())
    comparison = {}
    if args.baseline_dir:
        baseline = functions_sass((args.baseline_dir / "conversions.sass").read_text())
        for name, old in baseline.items():
            new = sass[name]
            comparison[name] = {"instruction_control_words_identical": old["words"] == new["words"],
                                "baseline_slots": old["instruction_slots"], "current_slots": new["instruction_slots"],
                                "baseline_non_nop_slots": old["non_nop_slots"], "current_non_nop_slots": new["non_nop_slots"]}
    report = {"sm": args.sm, "llvm_conversion_declarations": sorted(expected),
              "typed_half_casts": True, "no_ptx_calls": True, "duplicate_half_conversions": calls,
              "dead_half_removed": True if args.checks_dir else None, "no_stack_or_local_storage": True,
              "baseline_comparison": comparison}
    (out / "nvvm-codegen.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"NVVM_CODEGEN_PASS {args.sm}: {len(expected)} conversion declarations; no calls/stack/local storage")
    if comparison:
        print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
