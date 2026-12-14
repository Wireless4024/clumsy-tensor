#!/usr/bin/env python3
"""Build real SIMD packet consumers; inspect IR and native code.
Usage: python3 tools/build-simd.py native|generic|avx2|avx512|sm_70|sm_89|sm_100a
CPU targets compile without LTO. Device targets link like an image build: the
bitcode linker optimizes the whole module with Compute's device libraries, so
the inspected PTX/SASS is post-link while simd.ll is the crate's pre-link IR.
No GPU execution. Cargo and rustc output, commands and hashes stay under target/.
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
device_tools = runpy.run_path(str(ROOT / "tools/device_rustflags.py"))
query_flags = device_tools["query_flags"]
SM = ["sm_70", "sm_80", "sm_89", "sm_90", "sm_100a", "sm_120a"]


def ir_function(ir, name):
    alias = re.search(r"^@" + re.escape(name) + r" = [^\n]*alias [^\n]*@([A-Za-z_0-9]+)", ir, re.M)
    resolved = alias.group(1) if alias else name
    found = re.search(r"^define [^\n]*@" + re.escape(resolved) + r"\([^\n]*\).*?^}", ir, re.M | re.S)
    if not found:
        raise RuntimeError("missing function: " + name)
    return resolved, found.group()


def llvm_tool(name):
    sysroot=subprocess.run(["rustc","--print","sysroot"],cwd=ROOT,text=True,stdout=subprocess.PIPE,check=True).stdout.strip()
    host=re.search(r"^host: (\S+)$",subprocess.run(["rustc","-vV"],cwd=ROOT,text=True,stdout=subprocess.PIPE,check=True).stdout,re.M).group(1)
    return Path(sysroot)/"lib/rustlib"/host/"bin"/name


# Compute's build script lists the bitcode a device link consumes.
def device_libraries(messages):
    libraries=[]
    for line in messages.read_text().splitlines():
        if line.startswith('{'):
            item=json.loads(line)
            manifest=Path(item.get("out_dir") or "")/"device-libraries.json"
            if item.get("reason")=="build-script-executed" and manifest.is_file():
                libraries+=json.loads(manifest.read_text())["libraries"]
    if not libraries: raise RuntimeError("no device-libraries.json from Compute's build script")
    return libraries


def sass_words(text):
    parts = re.split(r"Function : (\w+)", text)
    return {parts[i]: re.findall(r"/\*\s*(0x[0-9a-f]{16})\s*\*/", parts[i+1]) for i in range(1,len(parts),2)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", choices=["native", "generic", "avx2", "avx512"] + SM)
    args = p.parse_args()
    device = args.target in SM
    triple = "nvptx64-nvidia-cuda" if device else "x86_64-unknown-linux-gnu"
    out = ROOT / "target/simd-foundation" / (args.target)
    out.mkdir(parents=True, exist_ok=True)
    if device:
        # PTX 8.7 on the installed core; verification is fixture-specific.
        # The final compiler below still owns linker selection and stripping.
        flags = query_flags(ROOT, "cuda", "--sm", args.target, "--ptx", "8.7",
                            "--core", "installed", "--debuginfo", "0")
        flags += ["-Z", "verify-llvm-ir"]
    else:
        flags = ["-C", "opt-level=3", "-C", "panic=abort", "-C", "codegen-units=1",
                 "-C", "debuginfo=0", "-C", "overflow-checks=off", "-C", "debug-assertions=off", "-Z", "verify-llvm-ir"]
        flags += ["-C", "target-cpu=" + ("native" if args.target == "native" else "x86-64")]
        if args.target == "avx2": flags += ["-C", "target-feature=+avx2,+fma"]
        if args.target == "avx512": flags += ["-C", "target-feature=+avx512f,+avx512bw,+avx512dq,+avx512vl"]
    env = dict(os.environ, CARGO_ENCODED_RUSTFLAGS="\x1f".join(flags), CARGO_TARGET_DIR=str(out / "cargo"))
    commands = []

    def run(command, log, expected=0):
        with (out / log).open("w") as f:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        commands.append({"command": command, "exit": result.returncode, "log": log})
        (out / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")
        if (expected == 0 and result.returncode != 0) or (expected != 0 and result.returncode == 0):
            raise RuntimeError((out/log).read_text())
        return (out/log).read_text()

    cargo = ["cargo", "build", "-p", "clumsy-compute", "--release", "--locked", "--offline", "--target", triple,
             "--no-default-features", "--message-format=json"]
    run(cargo, "cargo.jsonl")
    artifacts = []
    for line in (out/"cargo.jsonl").read_text().splitlines():
        if line.startswith('{'):
            item=json.loads(line)
            if item.get("reason")=="compiler-artifact": artifacts.append(item)
    extern = []
    for item in artifacts:
        if item["target"]["name"]=="clumsy_compute":
            for path in item["filenames"]:
                if Path(path).suffix in {".rlib", ".rmeta"}: extern += ["--extern", "clumsy_compute="+path]
    for directory in sorted({str(Path(path).parent) for a in artifacts for path in a["filenames"]}):
        extern += ["-L", "dependency="+directory]
    compiler = ["rustc", "--edition=2024", "--target", triple] + flags + extern
    if device:
        # Link like an image build: `--emit=link` hands Compute's declared device
        # bitcode to the bitcode linker, so helper calls resolve in the PTX; the
        # workspace wrapper adds the image build's llc scheduling flags. The
        # installed device core carries debug metadata; stripping it keeps a
        # non-debug target.
        compiler += ["-C", "linker="+str(device_tools["prepare_nvptx_linker"](ROOT)), "-C", "strip=debuginfo"]
    asm_path = out / ("simd.ptx" if device else "simd.s")
    native = ["--emit=llvm-ir="+str(out/"simd.ll")+",link", "-o", str(asm_path)] if device else \
        ["--emit=llvm-ir="+str(out/"simd.ll")+",asm="+str(asm_path)]
    run(compiler + ["--crate-name=simd_kernels", "--crate-type="+("cdylib" if device else "lib"),
                   str(ROOT/"tools/simd-kernels.rs")] + native, "rustc.log")
    ir=(out/"simd.ll").read_text()
    report={"target":args.target,"triple":triple,"functions":{}}
    if device:
        binary_sm="sm_89" if args.target=="sm_70" else args.target
        run(["ptxas","-arch="+binary_sm,"-O3","-v",str(asm_path),"-o",str(out/"simd.cubin")],"ptxas.log")
        sass=run(["cuobjdump","--dump-sass",str(out/"simd.cubin")],"simd.sass")
        resources=run(["cuobjdump","--dump-resource-usage",str(out/"simd.cubin")],"resources.log")
        usage = {name: {"registers":int(reg),"stack":int(stack),"local":int(local)}
                 for name,reg,stack,local in re.findall(r"Function (\w+):\s+REG:(\d+) STACK:(\d+) SHARED:\d+ LOCAL:(\d+)",resources)}
        # The software FP8 loop on SM70/80 retains one 16-byte working array.
        # An independent by-value bitcast control reproduces the EXACT SM70
        # instruction/control stream and frame. Do not force code-size-expanding
        # unrolling merely to erase the same array retained by the control loop.
        for name,values in usage.items():
            limit = 16 if args.target in {"sm_70","sm_80"} and name in {"simd_convert128","simd_convert128_bitcast","simd_packets"} else 0
            if values["local"] or values["stack"]>limit:
                raise RuntimeError("unexpected native storage for "+name+"; inspect resources.log")
        # simd.ll is pre-link IR: calls to symbols Compute's device libraries
        # define are inlined at link, any other call is a missed inline in the
        # crate. The linked PTX must have no call at all.
        defined=set()
        for library in device_libraries(out/"cargo.jsonl"):
            defined.update(run([str(llvm_tool("llvm-nm")),"--defined-only","-j",library],"llvm-nm-"+Path(library).stem+".log").split())
        calls=[name for name in re.findall(r"\bcall\b[^\n]*?@([^\s(]+)",ir) if not name.startswith("llvm.") and name not in defined]
        if calls: raise RuntimeError("ordinary IR calls: "+str(calls))
        ptx=asm_path.read_text()
        if re.search(r"^\s*(?:@!?%p\d+\s+)?call(?:\.|\s)",ptx,re.M): raise RuntimeError("PTX call remains")
        words=sass_words(sass)
        if words["simd_convert128"] != words["simd_convert128_bitcast"]:
            raise RuntimeError("packet conversion differs from the bitcast control; inspect SASS before accepting")
        report.update(binary_sm=binary_sm,no_calls=True,resources=usage,device_library_symbols=sorted(defined),
                      no_stack_or_local=all(v["stack"]==0 and v["local"]==0 for v in usage.values()),
                      conversion_matches_bitcast_control=True,
                      auto_aligned_native_words_identical=words["simd_auto128"]==words["simd_aligned128"])
        for name in words:
            _,body=ir_function(ir,name)
            report["functions"][name]={"instruction_slots":len(words[name])//2,"allocas":body.count("alloca "),
                "word_hash":hashlib.sha256(''.join(words[name]).encode()).hexdigest()}
        for name,expression,diagnostic in [
            ("no_wide_gpu","use clumsy_compute::Simd256;","Simd256"),
            ("no_wide512_gpu","use clumsy_compute::Simd512;","Simd512"),
        ]:
            source=out/(name+".rs");source.write_text("#![no_std]\n"+expression+"\n")
            text=run(compiler+["--crate-type=lib",str(source),"--emit=metadata","-o",str(out/(name+".rmeta"))],name+".log",expected=1)
            if diagnostic not in text or not re.search(r"error\[E(?:0599|0432)\]",text):
                raise RuntimeError("negative test failed for an unrelated reason: "+name)
        report["gpu_api_negative_tests"]=2
    else:
        asm=asm_path.read_text()
        for width in [128,256,512]:
            for prefix in ["simd_auto","simd_aligned","simd_copy","simd_swap","simd_convert"]:
                name=prefix+str(width);resolved,body=ir_function(ir,name)
                code=re.search(r"^"+re.escape(resolved)+r":.*?^\.Lfunc_end\d+:",asm,re.M|re.S)
                if not code: raise RuntimeError("missing assembly "+resolved)
                lines=code.group().splitlines()
                report["functions"][name]={"resolved":resolved,"fadd":[s.strip() for s in lines if re.search(r"\b(?:v?addps)\b",s)],
                    "calls":[s.strip() for s in lines if re.search(r"\bcallq?\b",s)],"allocas":body.count("alloca "),"asm":code.group()}
        cfg=run(["rustc","--print","cfg","--target",triple]+flags,"cfg.log")
        active=64 if 'target_feature="avx512f"' in cfg else 32 if 'target_feature="avx2"' in cfg else 16
        _,body=ir_function(ir,"simd_active_bytes")
        if not re.search(r"ret i64 "+str(active)+r"\b",body): raise RuntimeError("active width mismatch")
        report["active_simd_bytes"]=active
        for width in [128,256,512]:
            vector=report["functions"]["simd_auto"+str(width)]
            used=min(width//8,active)
            register={16:"%xmm",32:"%ymm",64:"%zmm"}[used]
            if vector["calls"] or vector["allocas"] or len(vector["fadd"])!=width//8//used or any(register not in line for line in vector["fadd"]):
                raise RuntimeError("unexpected F32 Add lowering for "+str(width))
    report["sources"]={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [ROOT/"clumsy-compute/src/simd.rs",ROOT/"clumsy-compute/src/simd/element.rs",ROOT/"tools/simd-kernels.rs", ROOT/"clumsy-compute/src/memory.rs",
            *sorted((ROOT/"clumsy-compute/src/memory").glob("*.rs"))]}
    report["files"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [out/"simd.ll",asm_path]+([out/"simd.cubin"] if device else [])}
    (out/"build.json").write_text(json.dumps(report,indent=2)+"\n")
    print("SIMD_BUILD_PASS",args.target)
    if not device:
        for w in [128,256,512]: print(w,report["functions"]["simd_auto"+str(w)]["fadd"])


if __name__=="__main__":
    try: main()
    except (OSError,ValueError,KeyError,RuntimeError) as error: raise SystemExit(str(error)) from error
