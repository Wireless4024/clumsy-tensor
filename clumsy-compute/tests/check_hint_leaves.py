#!/usr/bin/env python3
"""Check the NVPTX L2 prefetch and hinted cp.async leaves in
clumsy-compute/llvm/clumsy_nvptx.ll: their stated memory effects let LLVM
optimize around them without dropping the hints or reordering the memory they
touch.
Run: python3 clumsy-compute/tests/check_hint_leaves.py
Links small functions with the leaves, runs `opt -O3` and `llc` from the pinned
Rust toolchain, and assembles every hinted form with `ptxas` at the SM80/PTX
7.4 minimum, inspecting the result with `cuobjdump` (both from the CUDA toolkit
on PATH). It never launches a GPU.
Each optimization property has a control copy of the leaves with weaker or no
effects that must fail it, so the check distinguishes the stated effects from
an opaque `asm sideeffect`, an unsound under-statement and a deletable hint.
"""
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "target/hint-leaves"
LEAVES = ROOT / "clumsy-compute/llvm/clumsy_nvptx.ll"
COPY_EFFECTS = "memory(argmem: readwrite)"
PREFETCH_EFFECTS = "memory(argmem: read, inaccessiblemem: readwrite)"
WIDTHS = {4: "ca", 8: "ca", 16: "cg"}
PREFETCH = [64, 128, 256]

ALL_HINTS = "\n".join(
    f"  call void @clumsy_nvptx_cp_async_l2(i32 %dst, ptr %src, i32 {width}, i32 {size})"
    for width in WIDTHS for size in PREFETCH)

FUNCTIONS = f"""target triple = "nvptx64-nvidia-cuda"
declare void @clumsy_nvptx_prefetch_l2(ptr)
declare void @clumsy_nvptx_cp_async_l2(i32, ptr, i32, i32)

; Each iteration prefetches and copies one 16-byte source chunk and reads
; `scale`, which neither leaf may write: the load may leave the loop.
define void @hint_loop(ptr noalias %src, ptr noalias %scale, ptr noalias %out, i32 %dst, i64 %n) {{
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %acc = phi float [ 0.0, %entry ], [ %sum, %loop ]
  %chunk = getelementptr [16 x i8], ptr %src, i64 %i
  call void @clumsy_nvptx_prefetch_l2(ptr %chunk)
  %i32 = trunc i64 %i to i32
  %offset = shl i32 %i32, 4
  %d = add i32 %dst, %offset
  call void @clumsy_nvptx_cp_async_l2(i32 %d, ptr %chunk, i32 16, i32 128)
  %s = load float, ptr %scale, align 4
  %sum = fadd float %acc, %s
  %next = add i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop
exit:
  store float %sum, ptr %out, align 4
  ret void
}}

; The copy writes its destination: the two loads may not merge.
define void @dst_order(i32 %dst, ptr %src, ptr noalias %out) {{
  %shared = inttoptr i32 %dst to ptr addrspace(3)
  %before = load i32, ptr addrspace(3) %shared, align 4
  call void @clumsy_nvptx_cp_async_l2(i32 %dst, ptr %src, i32 16, i32 128)
  %after = load i32, ptr addrspace(3) %shared, align 4
  %sum = add i32 %before, %after
  store i32 %sum, ptr %out, align 4
  ret void
}}

; The copy reads its source: the first store is not dead.
define void @src_order(i32 %dst, ptr %src) {{
  store i32 1, ptr %src, align 4
  call void @clumsy_nvptx_cp_async_l2(i32 %dst, ptr %src, i32 16, i32 128)
  store i32 2, ptr %src, align 4
  ret void
}}

define void @all_hints(i32 %dst, ptr %src) {{
  call void @clumsy_nvptx_prefetch_l2(ptr %src)
{ALL_HINTS}
  ret void
}}
"""


def run(command):
    result = subprocess.run([str(part) for part in command], cwd=ROOT, text=True, capture_output=True)
    assert result.returncode == 0, (command, result.stderr[-4000:])
    return result.stdout


def llvm_tool(name):
    sysroot = run(["rustc", "--print", "sysroot"]).strip()
    host = re.search(r"^host: (\S+)$", run(["rustc", "-vV"]), re.M).group(1)
    return Path(sysroot) / "lib/rustlib" / host / "bin" / name


def function(ir, name):
    return re.search(r"define [^\n]*@" + name + r"\(.*?\n}", ir, re.S).group(0)


def blocks(ir, name):
    """Basic block bodies of function `name`."""
    body = function(ir, name).split("\n", 1)[1]
    return re.findall(r"^\w[\w.]*:[^\n]*\n(.*?)(?=^\w[\w.]*:|\Z)", body, re.M | re.S)


def optimize(name, leaves):
    leaf_ir, functions = OUT / f"{name}-leaves.ll", OUT / "functions.ll"
    leaf_ir.write_text(leaves)
    functions.write_text(FUNCTIONS)
    linked = OUT / f"{name}-linked.bc"
    run([llvm_tool("llvm-link"), functions, leaf_ir, "-o", linked])
    optimized = OUT / f"{name}-O3.ll"
    run([llvm_tool("opt"), "-passes=default<O3>", "-S", linked, "-o", optimized])
    return optimized


def weaken(source, stated, effects):
    assert source.count(stated) == 1, ("the stated effects moved", stated)
    return source.replace(stated, effects)


def loop_copies(ir):
    copies = [body for body in blocks(ir, "hint_loop") if "cp.async.cg.shared.global.L2::128B" in body]
    assert copies, ("cp.async leaf removed", ir)
    return copies


OUT.mkdir(parents=True, exist_ok=True)
source = LEAVES.read_text()

optimized = optimize("leaf", source)
ir = optimized.read_text()
for body in loop_copies(ir):
    assert "prefetch.global.L2" in body, ("prefetch leaf removed or moved out of the loop", body)
    assert "load float" not in body, ("loop-invariant load kept inside the loop", body)
assert "load float" in ir, ("loop-invariant load removed", ir)
assert function(ir, "dst_order").count("load i32") == 2, function(ir, "dst_order")
assert function(ir, "src_order").count("store i32") == 2, function(ir, "src_order")

ptx = OUT / "leaf.ptx"
run([llvm_tool("llc"), "-mtriple=nvptx64-nvidia-cuda", "-mcpu=sm_80", "-mattr=+ptx74", "-O3", optimized, "-o", ptx])
text = ptx.read_text()
hints = re.search(r"\.func all_hints\(.*?// -- End function", text, re.S).group(0)
assert re.search(r"prefetch\.global\.L2 \[%rd\d+\];", hints), hints
for width, op in WIDTHS.items():
    for size in PREFETCH:
        # The copy addresses shared memory through the 32-bit window register.
        form = rf"cp\.async\.{op}\.shared\.global\.L2::{size}B \[%r\d+\], \[%rd\d+\], {width};"
        assert re.search(form, hints), (form, hints)
# Relocatable output compiles the non-entry functions too.
cubin = OUT / "leaf.cubin"
run(["ptxas", "-arch=sm_80", "-c", ptx, "-o", cubin])
sass = run(["cuobjdump", "-sass", "-fun", "all_hints", cubin])
forms = set(re.findall(r"LDGSTS\.E(?:\.BYPASS)?\.LTC(?:64|128|256)B(?:\.64|\.128)? ", sass))
assert len(forms) == len(WIDTHS) * len(PREFETCH), (sorted(forms), sass)
assert "CCTL.E.PF2" in sass, sass

# Without stated effects the asm orders every access, so the load stays.
opaque = re.sub(r"(call void asm sideeffect [^\n]*\)) #[01]$", r"\1", source, flags=re.M)
assert opaque != source
assert any("load float" in body for body in loop_copies(optimize("opaque", opaque).read_text()))
# A copy that only reads lets the destination loads merge.
control = optimize("no-write", weaken(source, COPY_EFFECTS, "memory(argmem: read, inaccessiblemem: readwrite)")).read_text()
assert function(control, "dst_order").count("load i32") == 1, function(control, "dst_order")
# A copy that only writes leaves the first source store dead.
control = optimize("no-read", weaken(source, COPY_EFFECTS, "memory(argmem: write, inaccessiblemem: readwrite)")).read_text()
assert function(control, "src_order").count("store i32") == 1, function(control, "src_order")
# A prefetch that only reads is a dead call.
control = optimize("dead-prefetch", weaken(source, PREFETCH_EFFECTS, "memory(argmem: read)")).read_text()
assert "prefetch.global.L2" not in control and "cp.async" in control, control

print("HINT_LEAVES_PASS", OUT)
