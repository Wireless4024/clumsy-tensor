#!/usr/bin/env python3
"""Check the real host/AMDGPU API boundary without a GPU runtime.
Run: python3 clumsy-compute/tests/check_amdgpu_boundary.py --gpu gfx1036
Requires Python 3.11+, the repository's nightly toolchain and rust-src. Outputs are ignored.
Unavailable APIs first compile on their supported target, then must fail on the
other target for their named diagnostic. This prevents unrelated syntax errors
passing a negative test.
https://doc.rust-lang.org/rustc/platform-support/amdgcn-amd-amdhsa.html
https://doc.rust-lang.org/reference/conditional-compilation.html
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import runpy
import subprocess
import tomllib

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--gpu", required=True, help="explicit AMD target CPU, for example gfx1036")
options = parser.parse_args()
root = Path(__file__).resolve().parents[2]
query_flags = runpy.run_path(str(root / "tools/device_rustflags.py"))["query_flags"]
# A standalone fixture does not inherit the repository's source overrides.
patches = tomllib.loads((root / "Cargo.toml").read_text()).get("patch", {}).get("crates-io", {})
local_patches = "\n[patch.crates-io]\n"
for name, settings in patches.items():
    if "path" in settings:
        settings = dict(settings, path=str((root / settings["path"]).resolve()))
        fields = ", ".join(json.dumps(key) + " = " + json.dumps(value) for key, value in settings.items())
        local_patches += json.dumps(name) + " = { " + fields + " }\n"
out = root / "target/amdgpu-m0/contracts"
fixture = out / "fixture"
(fixture / "src").mkdir(parents=True, exist_ok=True)
# Family sources included by path gate on TargetProfile's predicates, which a
# crate has only when its build script prints them.
(fixture / "build.rs").write_text('''fn main() {
    println!("cargo::rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let flags = std::env::var("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default();
    let features = std::env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let spirv = std::env::var_os("CARGO_CFG_CLUMSY_SPIRV").is_some();
    print!("{}", clumsy_rustflags::TargetProfile::from_rustflags(&arch, &flags, &features, spirv).emit_cfgs());
}
''')
(out / "sources").mkdir(exist_ok=True)
version = subprocess.check_output(["rustc", "-vV"], text=True, cwd=root)
host = next(line.removeprefix("host: ") for line in version.splitlines() if line.startswith("host: "))
amd = "amdgcn-amd-amdhsa"
checks = []
prefix = "#![no_std]\n#![allow(dead_code, unused_imports, unsafe_op_in_unsafe_fn)]\n"

def run(label, command, target, expected=None, source=None, debug_assertions=False, *, fixture_profile=False):
    if target == amd:
        # Keep wave64 for LTO; the central policy also supplies its matching cfg.
        # Standalone fixtures use opt3, while direct root-family checks use opt2.
        flags = query_flags(root, "hip", "--gpu", options.gpu, "--wave", "64",
                            "--panic", "abort", "--link", "lto",
                            "--opt-level", "3" if fixture_profile else "2",
                            *(["--debug-assertions"] if debug_assertions else []))
        # Both release profiles keep Cargo's 16 codegen units for these probes.
        flags += ["-C", "codegen-units=16"]
    else:
        flags = ["-C", "target-cpu=native"]
        if debug_assertions:
            # Host probes retain their CPU-only assertion override.
            flags += ["-C", "debug-assertions=on"]
    env = dict(os.environ, CARGO_ENCODED_RUSTFLAGS="\x1f".join(flags))
    env.pop("RUSTFLAGS", None)
    result = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True)
    (out / (label + ".jsonl")).write_text(result.stdout)
    (out / (label + ".log")).write_text(result.stderr)
    errors = []
    for line in result.stdout.splitlines():
        value = json.loads(line)
        if value.get("reason") == "compiler-message" and value["message"]["level"] == "error":
            errors.append(value["message"]["message"])
    passed = result.returncode == 0 if expected is None else result.returncode != 0 and any(expected in error for error in errors)
    record = dict(label=label, command=command, rustflags=flags, exit_code=result.returncode,
                  expected_error=expected, errors=errors, passed=passed)
    if source is not None:
        (out / "sources" / (label + ".rs")).write_text(source)
        record["source_sha256"] = hashlib.sha256(source.encode()).hexdigest()
    checks.append(record)
    (out / "results.json").write_text(json.dumps(dict(rustc=version, gpu=options.gpu, checks=checks), indent=2) + "\n")
    print(label, "PASS" if passed else "FAIL", flush=True)
    if not passed:
        print(result.stderr[-8000:])
        print("\n".join(errors))
        raise SystemExit(1)

def check(label, body, target, expected=None, features=("std", "alloc"), caller_assertions=False, codegen=False, families=()):
    manifest = '\n'.join([
        '[package]', 'name = "clumsy-amdgpu-boundary"', 'version = "0.0.0"', 'edition = "2024"',
        '[workspace]', '[dependencies]',
        'clumsy-compute = { path = ' + json.dumps(str(root / "clumsy-compute")) + ', default-features = false, features = ' + json.dumps(list(features)) + ' }',
        '[profile.release]', 'panic = "abort"',
        '[build-dependencies]', 'clumsy-rustflags = { path = ' + json.dumps(str(root / "clumsy-rustflags")) + ' }', '',
    ])
    if families:
        dependency = ''.join('clumsy-kernels-' + family + ' = { path = ' + json.dumps(str(root / "clumsy-kernels" / family)) + ', default-features = false }\n' for family in families)
        manifest = manifest.replace('[profile.release]', dependency + '[profile.release]')
    (fixture / "Cargo.toml").write_text(manifest + local_patches)
    source = prefix + body + "\n"
    (fixture / "src/lib.rs").write_text(source)
    command = ["cargo", "build" if codegen else "check", "--offline", "--release", "--manifest-path", str(fixture / "Cargo.toml"),
               "--target-dir", str(out / "cargo"), "--target", target, "--message-format=json"]
    if target == amd:
        command.append("-Zbuild-std=core,alloc")
    run(label, command, target, expected, source, debug_assertions=caller_assertions, fixture_profile=True)

portable = '''
#[cfg(target_arch="amdgpu")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo)->! {loop {}}
use clumsy_compute::{Contiguous, RawTensor, Simd128,
    memory::{Global, Memory}, ops::{Sqr, UPowf, UnaryOp}};
pub unsafe fn values(input:*const f32, output:*mut f32, len:usize) {
    let a=RawTensor::from_raw_parts(input,Contiguous::new(len));
    let b=RawTensor::from_raw_parts_mut(output,Contiguous::new(len));
    let _=a.map_work(&b).unwrap();
    let _=a.map2_work(&a,&b).unwrap();
    let _=a.map3_work(&a,&a,&b).unwrap();
    if len!=0 {
        b.write(0,UPowf(0.5f32).scalar(a.read(0)));
        let _:f32=Global::from(input).load_unaligned();
        Global::from(output).store_unaligned(1.0f32);
    }
    let _=Sqr.vector128(Simd128::splat(2.0f32));
    let _=clumsy_compute::rng::block(0,0,0);
}
#[cfg(target_arch="amdgpu")]
const CODE:clumsy_compute::Kernel=clumsy_compute::Kernel::new("external_amd_entry");
#[cfg(target_arch="amdgpu")]
const TYPED:clumsy_compute::TypedKernel<u32>=unsafe {clumsy_compute::TypedKernel::from_raw(CODE)};
#[cfg(target_arch="amdgpu")]
const _:()=assert!(size_of::<clumsy_compute::Kernel>()==size_of::<&str>());
#[cfg(target_arch="amdgpu")]
const _:()=assert!(size_of::<clumsy_compute::TypedKernel<u32>>()==size_of::<&str>());
'''
portable += '\n#[path=' + json.dumps(str(root / "clumsy-kernels/unary/src/entry.rs")) + '] mod entry;\npub use entry::Entry;\n'
portable += '#[path=' + json.dumps(str(root / "clumsy-kernels/unary/src/mapping.rs")) + '] mod mapping;\n'
portable += '#[path=' + json.dumps(str(root / "clumsy-kernels/unary/src/unary/arguments.rs")) + '] mod unary_arguments;\n'
portable += 'use unary_arguments as arguments;\n'
portable += 'const _:()=assert!(size_of::<unary_arguments::UnaryArgs<f32>>()==128);\nconst _:()=assert!(size_of::<unary_arguments::UnaryArgs<f32,f32>>()==136);\n'
for label, features in [("core", ()), ("host-features", ("std", "alloc", "serde"))]:
    check("portable-host-" + label, portable, host, features=features)
    check("portable-amd-" + label, portable, amd, features=features)

disabled = '''
#[clumsy_compute::kernel(launch=missing_plan)]
#[cfg(any())]
unsafe fn disabled(_:MissingArgument) {missing_body();}
#[cfg(not(any(target_arch="nvptx64",target_arch="amdgpu")))]
pub fn disabled_assertion() {clumsy_compute::device_assert!(missing_condition(),"disabled");}
'''
check("disabled-host", disabled, host)
check("disabled-amd", disabled, amd)

exported = '''
#![cfg_attr(target_arch="amdgpu", feature(abi_gpu_kernel))]
#[repr(C)]
pub struct Args {output:*mut u32,value:u32}
#[clumsy_compute::kernel]
pub unsafe fn entry(args:Args) {args.output.write(args.value);}
pub const CODE:clumsy_compute::Kernel=entry::KERNEL;
pub const TYPED:clumsy_compute::TypedKernel<Args>=entry::TYPED;
'''
check("kernel-export-host", exported, host, codegen=True)
check("kernel-export-amd", exported, amd, codegen=True)

cases = {
    # The execution geometry and X-only scheduler are now real AMDHSA packet
    # queries, so they are checked positively below rather than rejected.
    "raw-cuda-collective": ('pub use clumsy_compute::subgroup::shuffle;', "shuffle"),
    "cpu-pointer": ('pub fn pointer(k:&clumsy_compute::Kernel) {let _=k.cpu();}', "cpu"),
    "cpu-dispatch": ('pub unsafe fn dispatch(k:&clumsy_compute::TypedKernel<u32>) {k.dispatch(1);}', "dispatch"),
    "cpu-planning": ("pub fn plan(k:&clumsy_compute::TypedKernel<u32>,c:&clumsy_compute::launch::LaunchContext<'_>) {let _=k.plan(&1,&(),c);}", "plan"),
}

# The shared mapping executor is now available on AMDGPU. Check these as
# positive APIs instead of accepting missing-method diagnostics.
for name, source in {
    "data": 'pub use clumsy_compute::data;',
    "dynamic-layout": 'pub use clumsy_compute::DynLayout;',
    "tiled-copy": 'pub use clumsy_compute::memory::TiledCopy;',
    "async-copy-domain": 'pub use clumsy_compute::memory::CpAsync;',
    "completion": 'pub use clumsy_compute::memory::Completion;',
}.items():
    check(name + "-host", source, host)
    check(name + "-amd", source, amd)

# Device shared handles and declarations are unavailable on the host, where
# callers own a stack array and pass a pointer to the shared algorithm.
for name, source, expected in [
    ("shared-memory", 'pub use clumsy_compute::memory::SharedMemory;', "SharedMemory"),
    ("shared-declaration", 'pub fn scratch() {clumsy_compute::shared_memory!(scratch:[u32;4]);let _=scratch;}', "shared_memory!"),
]:
    check(name + "-amd", source, amd)
    check(name + "-host", source, host, expected=expected)

# Launch-sized layout metadata is portable; backing comes from the device
# launch or an explicitly owned host array.
launch_shared = '''
#[cfg(target_arch="amdgpu")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo)->! {loop {}}
use clumsy_compute::memory::{LaunchShared, Memory};
pub const BINS: LaunchShared<u32> = LaunchShared::first(256);
pub const SCRATCH: LaunchShared<u64> = LaunchShared::after(&BINS, 8);
pub unsafe fn count(byte: u8) -> u32 {
    #[cfg(target_arch="amdgpu")]
    let bins = BINS.view();
    #[cfg(not(target_arch="amdgpu"))]
    let mut storage = [0u32; 256];
    #[cfg(not(target_arch="amdgpu"))]
    let bins = storage.as_mut_ptr();
    bins.set(byte as usize, 1u32);
    bins.get(byte as usize) + SCRATCH.end() as u32
}
'''
check("launch-shared-host", launch_shared, host)
check("launch-shared-amd", launch_shared, amd, codegen=True)

rng_fill = '''
clumsy_compute::device_runtime!();
pub unsafe fn rng(p:*mut u32) {clumsy_compute::rng::fill_blocks::<u32,4>(clumsy_compute::memory::Global::new_mut(p),4,0,0,0,|x|x);}
'''
check("rng-fill-host", rng_fill, host, features=(), codegen=True)
check("rng-fill-amd", rng_fill, amd, features=(), codegen=True)

# Positive AMD API and codegen contract; the six methods must not be CPU 0/1
# fallbacks. LLVM IR lowering is additionally qualified by the standalone
# Historical gfx1036 proof is retained in the internal documentation scratchpad.
indices = '''
#[cfg(target_arch="amdgpu")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo)->! {loop {}}
pub fn values() -> u32 {
    use clumsy_compute::execution::*;
    workgroup_id_x() + workgroup_id_y() + workgroup_id_z()
        + local_id_x() + local_id_y() + local_id_z()
}
'''
check("execution-coordinates-host", indices, host, features=())
check("execution-coordinates-amd", indices, amd, features=(), codegen=True)

# Portable native collectives are now positive APIs. Width64 type availability
# is separate from executing it: the native fixture builds matching wave modes.
cooperative = '''
#[cfg(target_arch="amdgpu")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo)->! {clumsy_compute::kernel_panic("boundary fixture")}
use clumsy_compute::{subgroup::{self,SubgroupValue},workgroup::WorkgroupValue};
pub type Wide = SubgroupValue<u64,64>;
pub unsafe fn collectives(output:*mut u32) {
    let lanes=SubgroupValue::<_,32>::lanes();
    let masks=SubgroupValue::<_,32>::splat(u32::MAX);
    let peers=lanes.shuffle_xor::<32>(masks,SubgroupValue::splat(1));
    let votes=peers.map(|v|v%2==0).ballot(masks);
    masks.sync();
    votes.for_each(|l,v|output.add(l as usize).write(v));
    let _=WorkgroupValue::<_,1,32>::from_fn(|_|subgroup::lane_id()+subgroup::native_width());
    clumsy_compute::workgroup::barrier();
}
'''
check("cooperative-host", cooperative, host, features=(), codegen=True)
check("cooperative-amd", cooperative, amd, features=(), codegen=True)

# These APIs must remain available and codegen on the real AMD target. The
# LLVM 23 AMDHSA packet layout is qualified by the standalone IR fixture.
geometry = '''
#[cfg(target_arch="amdgpu")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo)->! {loop {}}
'''
for name, expression in {
    "execution-workgroup-size": "workgroup_size_x() + workgroup_size_y() + workgroup_size_z()",
    "execution-num-workgroups": "num_workgroups_x() + num_workgroups_y() + num_workgroups_z()",
    "execution-global-id-x": "global_id_x()",
    "execution-global-size-x": "global_size_x()",
}.items():
    source = geometry + "use clumsy_compute::execution::*;\npub fn values() -> usize {\n    (" + expression + ") as usize\n}\n"
    check(name + "-host", source, host, features=())
    check(name + "-amd", source, amd, features=(), codegen=True)
views = '''
#[cfg(target_arch="amdgpu")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo)->! {loop {}}
pub unsafe fn mapping(p:*const f32,q:*mut f32) {
    use clumsy_compute::{Contiguous,RawTensor,ops::{Sqr,Add,Fma}};
    let a=RawTensor::from_raw_parts(p,Contiguous::new(4));
    let b=RawTensor::from_raw_parts_mut(q,Contiguous::new(4));
'''
for name, call in {
    "map_scalar":"a.map_scalar(&b,|x|x)", "copy_to":"a.copy_to(&b)",
    "map2_scalar":"a.map2_scalar(&a,&b,|x,y|x+y)", "map3_scalar":"a.map3_scalar(&a,&a,&b,|x,y,z|x+y+z)",
    "generate":"b.generate(|i|i as f32)", "fill":"b.fill(1.0)",
    "map":"a.map(&b,&Sqr)", "map_packets":"a.map_packets(&b,&Sqr)",
    "map2":"a.map2(&a,&b,&Add)", "map2_packets":"a.map2_packets(&a,&b,&Add)",
    "map3":"a.map3(&a,&a,&b,&Fma::default())",
}.items():
    source = views + call + ";\n}"
    check("raw-" + name + "-host", source, host)
    check("raw-" + name + "-amd", source, amd, codegen=True)
for name, (source, diagnostic) in cases.items():
    check(name + "-host", source, host)
    check(name + "-amd", source, amd, diagnostic)

# Packet-mode assertions are evaluated during monomorphization, so check alone
# is insufficient. False mode keeps CPU unaligned semantics; GPUs require true.
for packet, width in [("Simd128", 4), ("Simd256", 8), ("Simd512", 16)]:
    source = '''
pub unsafe fn split(input:*const f32,output:*mut f32) {
    use clumsy_compute::{PACKET,memory::Global};
    let memory=Global::from(input);
    let (body,_)=PACKET::split_simd::<false>(&memory,WIDTH);
    body.load_unchecked(0).store_unaligned(&Global::from(output));
}
'''.replace("PACKET", packet).replace("WIDTH", str(width))
    check(packet + "-unaligned-host", source, host, codegen=True)
    if packet == "Simd128":
        check(packet + "-unaligned-amd", source, amd, "GPU unaligned packet mode is unavailable", codegen=True)
        check(packet + "-aligned-amd", source.replace("::<false>", "::<true>"), amd, codegen=True)
    else:
        check(packet + "-unavailable-amd", source, amd, packet, codegen=True)

# GPU SIMD is a 128-bit public surface. Each negative names its own API without
# depending on another unavailable type, so one missing reexport cannot hide a
# trait leak.
simd_targets = [("amd", amd, ("std", "alloc"))]
simd_cases = {}
for bits, width in [(256, 32), (512, 64)]:
    packet = "Simd" + str(bits)
    for path in ["", "simd::"]:
        simd_cases[packet + ("-module" if path else "-root")] = ('pub use clumsy_compute::' + path + packet + ';', packet)
    for ty in ["f32", "clumsy_compute::F16x2", "clumsy_compute::swar::U4x8"]:
        source = 'pub fn value() {fn width<T:clumsy_compute::VectorElement<' + str(width) + '>>() {} width::<' + ty + '>();}'
        simd_cases[packet + "-element-" + ty.split("::")[-1]] = (source, 'VectorElement<' + str(width) + '>')
    for trait, op in [("UnaryOp", "Sqr"), ("BinaryOp", "Add"), ("TernaryOp", "Fma")]:
        method = "vector" + str(bits)
        source = 'pub fn method() {use clumsy_compute::ops::*; let _=<' + op + ' as ' + trait + '<f32>>::' + method + ';}'
        simd_cases[trait + "-" + method] = (source, method)
for name, (source, diagnostic) in simd_cases.items():
    check(name + "-host", source, host, features=("std", "alloc", "serde"))
    for label, target, features in simd_targets:
        check(name + "-" + label, source, target, diagnostic, features=features)

# Only width-16 bounds may be required by generic GPU consumers, including
# independently typed output buffers and the real arity argument adapters.
simd_generic = '''
use clumsy_compute::{Contiguous,RawTensor,Simd128,VectorElement,F16,F16x2,
    memory::{Memory,MemoryValue,Writable},ops::{UnaryOp,BinaryOp,TernaryOp,Sqr,Add,Fma}};
#[cfg(target_arch="amdgpu")]
const _:()={assert!(clumsy_compute::ACTIVE_SIMD_BYTES==16);assert!(size_of::<clumsy_compute::ActiveSimd<F16x2>>()==16);};
pub fn packets(value:F16,pair:F16x2) {
    let a=Simd128::splat(value);let b=clumsy_compute::simd::Simd128::splat(pair);
    let _=Sqr.vector128(a);let _=Add.vector128(a,a);let _=Fma::default().vector128(a,a,a);
    let _=Add.vector128(b,b);
}
pub unsafe fn raw<T:MemoryValue+VectorElement<16>,U:MemoryValue+VectorElement<16>>(
    input:impl Memory<T>,output:impl Memory<U,Access:Writable>,len:usize,
    unary:&impl UnaryOp<T,Output=U>,binary:&impl BinaryOp<T,Output=U>,ternary:&impl TernaryOp<T,Output=U>) {
    let a=RawTensor::new(input.clone(),Contiguous::new(len));let b=RawTensor::new(output.clone(),Contiguous::new(len));
    let _=a.map_work(&b);let _=a.map2_work(&a,&b);let _=a.map3_work(&a,&a,&b);
    a.map(&b,unary);a.map_packets(&b,unary);a.map2(&a,&b,binary);a.map2_packets(&a,&b,binary);a.map3(&a,&a,&b,ternary);
}
'''
simd_arity_imports = '''
use clumsy_compute::{VectorElement,memory::MemoryValue,ops::{UnaryOp,BinaryOp}};
use clumsy_compute::work::LazyWork;
'''
simd_arity = {
    "binary": '''
use clumsy_kernels_binary::{arguments::BinaryArgs,mapping::BinaryMapping};
pub unsafe fn binary<T:MemoryValue+VectorElement<16>,U:MemoryValue+VectorElement<16>>(
    op:&impl BinaryOp<T,Output=U>,args:&impl BinaryMapping<T,U>,native:&BinaryArgs<T,U>) {
    clumsy_kernels_binary::map(op,args);clumsy_kernels_binary::map_contiguous(op,args).execute();
    clumsy_kernels_binary::map_strided(op,args);native.dispatch(op);
}
''',
    "unary": '''
use clumsy_kernels_unary::mapping::UnaryMapping;
pub unsafe fn unary<T:MemoryValue+VectorElement<16>,P>(op:&impl UnaryOp<T,Output=T>,args:&impl UnaryMapping<T,P>) {
    clumsy_kernels_unary::map(op,args);clumsy_kernels_unary::map_contiguous(op,args);
    clumsy_kernels_unary::map_strided(op,args);
}
''',
}
check("simd-generic-host", simd_generic.replace("MemoryValue+VectorElement<16>", "MemoryValue+VectorElement<16>+VectorElement<32>+VectorElement<64>"),
      host, features=("std", "alloc"))
for label, target, features in simd_targets:
    check("simd-generic-" + label, simd_generic, target, features=features)
# Cargo checks an arity dependency's cdylib as well as its rlib.
check("simd-arity-host", (simd_arity_imports + ''.join(simd_arity.values())).replace("MemoryValue+VectorElement<16>", "MemoryValue+VectorElement<16>+VectorElement<32>+VectorElement<64>"),
      host, features=("std", "alloc"), families=tuple(simd_arity))
# AMD families are separate kernel images, each owning its device_runtime!
# panic handler. Probe each dependency alone so the fixture has one handler.
for family, body in simd_arity.items():
    check("simd-arity-" + family + "-amd", simd_arity_imports + body, amd, families=(family,))

source = 'pub fn invariant() {clumsy_compute::device_assert!(true,"caller");}'
check("caller-assertions-host", source, host, caller_assertions=True)
check("caller-assertions-amd", source, amd, caller_assertions=True)
source = 'pub unsafe fn invariant() {clumsy_compute::device_assume!(true,"caller");}'
check("caller-assumptions-host", source, host, caller_assertions=True)
check("caller-assumptions-amd", source, amd, caller_assertions=True)
diagnostic = 'clumsy_compute::device_runtime!(); pub fn invariant(ok: bool) {clumsy_compute::device_assert!(ok,"caller");}'
for label, target in [("host", host), ("amd", amd)]:
    check("diagnostics-" + label, diagnostic, target, features=("std", "alloc", "panic-messages"),
          caller_assertions=True, codegen=True)

for family in ["unary", "binary", "ternary"]:
    for features in ["", "std,alloc"]:
        command = ["cargo", "check", "--offline", "--locked", "--release", "-p", "clumsy-kernels-" + family, "--no-default-features",
                   "--target", amd, "-Zbuild-std=core,alloc", "--target-dir", str(out / "cargo"), "--message-format=json"]
        if features:
            command += ["--features", features]
        run(family + "-amd-" + (features or "core"), command, amd)

for family in ["data", "nn", "optim"]:
    package = "clumsy-kernels-" + family
    command = ["cargo", "check", "--offline", "--locked", "--release", "-p", package, "--no-default-features",
               "--features", "std", "--target", amd, "-Zbuild-std=core,alloc", "--target-dir", str(out / "cargo"), "--message-format=json"]
    run(package + "-amd", command, amd)
print("AMDGPU_M0_BOUNDARY_PASS", len(checks), "checks", out / "results.json")
