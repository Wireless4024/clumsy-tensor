#!/usr/bin/env python3
"""Build only the inner common crate plus its conversion fixture.
Usage: python3 tools/build-conversions.py sm_89
       python3 tools/build-conversions.py sm_89 --nvvm-checks
Outputs: target/conversion-foundation/nvptx-SM/; never invokes the parent workspace.
Diagnostic-only kernels go to target/nvvm-integration/checks-SM/.
Cargo's compiler-artifact records provide exact rlib/rmeta and search paths.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import runpy
import subprocess

root = Path(__file__).resolve().parents[1]
query_flags = runpy.run_path(str(root / "tools/device_rustflags.py"))["query_flags"]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("sm", nargs="?", default="sm_89", choices=["sm_70", "sm_80", "sm_89", "sm_90", "sm_100a", "sm_120a"])
parser.add_argument("--nvvm-checks", action="store_true")
args = parser.parse_args()
sm = args.sm
out = (root / "target/nvvm-integration" / ("checks-" + sm)) if args.nvvm_checks else (root / "target/conversion-foundation" / ("nvptx-" + sm))
out.mkdir(parents=True, exist_ok=True)
(root / "target/conversion-foundation/tmp").mkdir(parents=True, exist_ok=True)
# The fixture targets PTX 8.7 on the installed core and verifies its IR.
flags = query_flags(root, "cuda", "--sm", sm, "--ptx", "8.7",
                    "--core", "installed", "--debuginfo", "0", "--strip", "debuginfo")
flags += ["-Z", "verify-llvm-ir"]
env = dict(os.environ, CARGO_ENCODED_RUSTFLAGS="\x1f".join(flags),
           CARGO_TARGET_DIR=str(out / "cargo"), TMPDIR=str(root / "target/conversion-foundation/tmp"))
commands = []
def run(command, log, stdout=None):
    commands.append(command)
    with (out / log).open("w") as err:
        if stdout:
            with (out / stdout).open("w") as output:
                result = subprocess.run(command, cwd=root, env=env, stdout=output, stderr=err)
        else:
            result = subprocess.run(command, cwd=root, env=env, stdout=err, stderr=subprocess.STDOUT)
    (out / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")
    if result.returncode:
        print((out / log).read_text())
        raise SystemExit(result.returncode)

run(["cargo", "build", "-p", "clumsy-compute", "--release", "--locked",
     "--target", "nvptx64-nvidia-cuda", "--no-default-features",
     "--message-format=json"], "cargo.log", "cargo.jsonl")
artifacts = [x for line in (out / "cargo.jsonl").read_text().splitlines()
             if (x := json.loads(line)).get("reason") == "compiler-artifact"]
command = ["rustc", "--edition=2024", "--crate-name=conversion_kernels", "--crate-type=cdylib",
           "--target", "nvptx64-nvidia-cuda"] + flags
for artifact in artifacts:
    name = artifact["target"]["name"]
    if name in {"clumsy_compute", "clumsy_gpu_intrinsics"}:
        for path in artifact["filenames"]:
            if Path(path).suffix in {".rlib", ".rmeta"}:
                command += ["--extern", name + "=" + path]
for directory in sorted({str(Path(p).parent) for x in artifacts for p in x["filenames"]}):
    command += ["-L", "dependency=" + directory]
fixture = "nvvm-kernels.rs" if args.nvvm_checks else "conversion-kernels.rs"
command += [str(root / "tools" / fixture)]
run(command + ["--emit=llvm-ir=" + str(out / "conversions.ll")], "rustc.log")
# The BF16 operations are supplied as device bitcode, not pre-link assembly.
run(command + ["--emit=link", "-o", str(out / "conversions.ptx")], "link.log")
# CUDA 13 no longer emits SM70 cubins. Keep SM70 source cfg/PTX, but assemble
# that lower-ISA software-fallback fixture for the installed SM89 test device.
binary_sm = "sm_89" if sm == "sm_70" else sm
run(["ptxas", "-arch=" + binary_sm, "-O3", "-v", str(out / "conversions.ptx"), "-o", str(out / "conversions.cubin")], "ptxas.log")
run(["cuobjdump", "--dump-sass", str(out / "conversions.cubin")], "conversions.sass")
ptx = (out / "conversions.ptx").read_text()
assert not any("debug" in line for line in ptx.splitlines() if line.startswith(".target"))
if args.nvvm_checks:
    assert ".entry nvvm_duplicate_half" in ptx and ".entry nvvm_dead_half" in ptx
else:
    assert ".entry encode_f32" in ptx and ".entry encode_f64" in ptx
    assert ("cvt.rn.satfinite.e2m1x2" in ptx) == (sm in {"sm_100a", "sm_120a"})
assert ("cvt.rn.satfinite.e4m3x2" in ptx) == (sm not in {"sm_70", "sm_80"})
record = {"source_sm": sm, "binary_sm": binary_sm, "fixture": fixture, "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
          for p in [out / "conversions.ll", out / "conversions.ptx", out / "conversions.cubin"]},
          "native_fp4": "cvt.rn.satfinite.e2m1x2" in ptx,
          "native_fp8": "cvt.rn.satfinite.e4m3x2" in ptx}
(out / "build.json").write_text(json.dumps(record, indent=2) + "\n")
print("ASSEMBLED", sm, record)
