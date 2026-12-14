#!/bin/sh
//bin/true; : <<'RUST'
/*
RUST
# The shell skips the Rust comment opener above; rustc skips this shell body.
set -eu
exec python3 - "$0" <<'PY'
from pathlib import Path
import json, os, runpy, subprocess, sys

source = Path(sys.argv[1]).resolve()
root = source.parents[2]
query_flags = runpy.run_path(str(root / "tools/device_rustflags.py"))["query_flags"]
target = "nvptx64-nvidia-cuda"
output = root / "target/nvptx-probe/probe.ptx"
output.parent.mkdir(parents=True, exist_ok=True)
# The installed-core ABI allowance and abort policy apply even though this
# diagnostic rebuilds core. Full debug information overrides the base line info.
flags = query_flags(root, "cuda", "--sm", "sm_89", "--ptx", "8.8",
                    "--core", "installed", "--panic", "abort",
                    "--debuginfo", "line-directives-only")
flags += ["-C", "debuginfo=2"]
env = dict(os.environ, CARGO_BUILD_JOBS="2", CARGO_INCREMENTAL="0",
    CARGO_PROFILE_DEV_DEBUG="0", CARGO_ENCODED_RUSTFLAGS="\x1f".join(flags))
build = subprocess.run(["cargo", "build", "--locked", "--offline", "--release",
    "-p", "clumsy-compute", "--lib", "--target", target, "--target-dir", str(root / "target"),
    "--no-default-features", "-Zbuild-std=core",
    "--message-format=json-render-diagnostics"], cwd=root, env=env,
    stdout=subprocess.PIPE, text=True, check=True)
artifacts = []
for line in build.stdout.splitlines():
    if line.startswith("{"):
        message = json.loads(line)
        if message.get("reason") == "compiler-artifact":
            artifacts.append(message)
extern = []
linked = set()
for artifact in artifacts:
    name = artifact["target"]["name"]
    if name in ("clumsy_compute", "core", "compiler_builtins"):
        # Full metadata may be published separately from the rlib.
        for path in artifact["filenames"]:
            if path.endswith((".rlib", ".rmeta")):
                extern += ["--extern", name + "=" + path]
                linked.add(name)
assert linked == {"clumsy_compute", "core", "compiler_builtins"}, linked
for folder in sorted({str(Path(path).parent) for a in artifacts for path in a["filenames"]}):
    extern += ["-L", "dependency=" + folder]
# ptxas refuses optimized assembly that carries full debug data. Remove this line to keep it:
flags += ["-C", "strip=debuginfo"]
subprocess.run(["rustc", str(source), "--edition=2024", "--crate-type=cdylib",
    "--target", target, "-o", str(output)] + flags + extern, cwd=root, env=env, check=True)
print(f"{output}:1")
PY
*/
//! Run this file directly to compile it to PTX and print the absolute output path.
//! The host example checks the same strided absolute-value mapping on CPU.
#![cfg_attr(target_arch = "nvptx64", no_std)]
#![cfg_attr(target_arch = "nvptx64", feature(abi_ptx))]

use clumsy_compute::ops::Abs;
use clumsy_compute::{
    Contiguous,
    RawTensor,
    Strided,
};

#[cfg(not(target_arch = "nvptx64"))]
fn main() {
    let len = std::hint::black_box(262147usize);
    let values: Vec<f32> = (0..len * 2).map(|i| -(i as f32 + 1.0)).collect();
    let mut result = vec![0.0f32; len];

    let args = Args {
        input: values.as_ptr().wrapping_add(1),
        input_stride: std::hint::black_box(2),
        output: result.as_mut_ptr(),
        numel: result.len() as u64,
    };
    unsafe {
        probe(args);
    }
    assert!(
        result
            .iter()
            .enumerate()
            .all(|(i, &value)| value == values[1 + 2 * i].abs())
    );
    std::hint::black_box(&result);
}

#[repr(C)]
pub struct Args {
    input: *const f32,
    input_stride: usize,
    output: *mut f32,
    numel: u64,
}

macro_rules! fn_decl {
    (fn $name:ident($($arg:ident: $ty:ty),*)$block:block) => {
        /// Apply the absolute-value probe to the described views.
        ///
        /// # Safety
        /// `arg.input` must reference initialized, aligned `f32` storage covering
        /// every offset described by `arg.input_stride`. `arg.output` must reference
        /// `arg.numel` aligned, writable `f32` elements, and the count must fit `usize`.
        /// The regions must remain valid and non-overlapping, with exclusive output
        /// access, until the call or kernel completes. On NVPTX, use device pointers
        /// and launch with one thread.
        #[unsafe(no_mangle)]
        #[allow(dead_code)]
        #[cfg(target_arch = "nvptx64")]
        pub unsafe extern "ptx-kernel" fn probe($($arg:$ty),*) {
            $block
        }
        /// Apply the absolute-value probe to the described views.
        ///
        /// # Safety
        /// `arg.input` must reference initialized, aligned `f32` storage covering
        /// every offset described by `arg.input_stride`. `arg.output` must reference
        /// `arg.numel` aligned, writable `f32` elements, and the count must fit `usize`.
        /// The regions must remain valid and non-overlapping, with exclusive output
        /// access, until the call or kernel completes. On NVPTX, use device pointers
        /// and launch with one thread.
        #[allow(dead_code)]
        #[cfg(not(target_arch = "nvptx64"))]
        pub unsafe fn probe($($arg:$ty),*) {
            $block
        }
    };
}

fn_decl! {
    fn probe(arg:Args) {
        let input = RawTensor::from_raw_parts(arg.input, Strided::new([arg.numel as usize], [arg.input_stride]));
        let output = RawTensor::from_raw_parts_mut(arg.output, Contiguous::new(arg.numel as usize));
        unsafe { input.map(&output, &Abs) };
    }
}
