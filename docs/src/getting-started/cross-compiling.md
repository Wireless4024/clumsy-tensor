# Cross-compiling

`cargo xtask cross` builds Windows or macOS host binaries on another machine,
normally the Linux development host. It checks what the target needs, prints
where to get anything that is missing, and then runs Cargo with that target's
linker. Arguments after `--` reach `cargo build` unchanged.

```sh
cargo xtask cross windows --check
cargo xtask cross windows -- --release -p clumsy-tensor \
  --no-default-features --example parameter_sensitivity
cargo xtask cross macos -- --release -p clumsy-tensor \
  --no-default-features --example parameter_sensitivity
```

Cargo writes below `target/<Rust target>/`; the builds above leave
`release/examples/parameter_sensitivity.exe` and
`release/examples/parameter_sensitivity` there. `--check` reports the
prerequisites and stops. A missing prerequisite fails the command before Cargo
starts, with the command or download that provides it.

| Platform | Rust target | Prerequisites |
| --- | --- | --- |
| `windows` | `x86_64-pc-windows-gnullvm` | The rustup target and [llvm-mingw](https://github.com/mstorsjo/llvm-mingw), with its `x86_64-w64-mingw32-clang` on `PATH` or named by `CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_LINKER` |
| `macos` | `aarch64-apple-darwin` | The rustup target; `rust-lld` and the `llvm-tools` component come with the pinned toolchain. A binary that links zstd, as the WGPU provider does, also needs `clang` on `PATH`, or another compiler named by `CC_aarch64_apple_darwin` |

The command builds host code. Kernel images are built for the device, not for
the host platform, so they come from the same place as in a native build: with
`cuda`, Cargo builds and embeds them on the build machine, which needs the
[CUDA toolchain](../backends/cuda.md#toolchain-and-images); HIP images come
from [`cargo xtask amdgpu`](../backends/hip.md#build-images-for-your-gpu) first.
The checks and the build environment are in
[cross.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/xtask/src/cross.rs).

## Windows

llvm-mingw supplies the linker driver, the MinGW runtime, compiler-rt and
libunwind of the GNU-LLVM target, so the build needs neither MSVC nor a Windows
SDK. A CPU build imports only Windows system DLLs.

GPU host code builds with the driver's
[selected declarations](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-gpu-driver/README.md#native-setup);
leave `vendor-header` off. `cublaslt` is the exception: its bindings are generated
from `cublasLt.h`, so the build host needs that header and libclang, and a cross
build with it is untested. The vendor libraries are loaded on the machine that
runs the binary, and a machine without them reports the missing driver when a
GPU device is requested.

```sh
cargo xtask cross windows -- --release -p clumsy-tensor \
  --features cuda --example parameter_sensitivity
```

A binary built this way embeds the same CUDA images as a Linux build of the
same source. It has run on Windows only without a GPU; kernel launches from a
cross-built binary on a Windows card, and HIP cross builds, are untested.

## macOS

The build needs no Apple SDK or extra linker, and a Rust-only binary needs no C
compiler. A
[link surface](https://github.com/Wireless4024/clumsy-tensor/blob/main/xtask/macos/link-surface.tsv)
lists each macOS system library that Rust names on the link line, with its
install name, and every system symbol the covered binaries import. From it the
command writes stub libraries under `target/cross/macos`, laid out like an SDK,
and has rustc link against them with the toolchain's own `rust-lld`, which also
signs the binary ad hoc. On the Mac, dyld binds the same names in the real
libraries.

The WGPU provider links zstd, which is C. The command writes
[stand-in C headers](https://github.com/Wireless4024/clumsy-tensor/tree/main/xtask/macos/include)
under the same root, and `clang` compiles zstd for the target against them.

- The target is Apple Silicon; the surface describes arm64 macOS.
- Run it on Linux or Windows. On a Mac the command refuses: Cargo builds for
  the target there with the real SDK.
- The surface holds what three groups of binaries import: the Tensor examples,
  with and without the default features; Tensor's `device` and `clumsy-bench`
  examples, `wgpu_backend` integration test and unit tests with `wgpu`; and the
  [WGPU provider](../backends/wgpu.md)'s consumer example and tests. The WGPU
  ones add `libobjc` and the Metal, QuartzCore, CoreGraphics, Foundation and
  CoreFoundation frameworks. On an Apple Silicon Mac the Tensor examples start.
  The [copyable benchmark](https://github.com/Wireless4024/clumsy-tensor/blob/main/tools/phoronix/README.md#copy-a-runner-to-another-machine)
  linked with zstd and passed `--probe` on an M4 through Metal/WGSL.
- An import that the surface does not list fails the link and names the
  symbol. Add a `symbol` line for it under the library that exports it, and a
  `library` line first if that library is new.
- The stand-in headers declare only what zstd uses, and turn its assertions and
  its dictionary builder's progress output into nothing. Another crate that
  compiles C or C++ for the target stops at the first header or declaration
  they lack: add it there, or bring a cross C toolchain, which this command does not set
  up.
- An exported `RUSTFLAGS` or `CARGO_ENCODED_RUSTFLAGS` applies to the macOS
  target, next to the linker settings, and to nothing else in the build.

The WGPU provider is the GPU backend on a Mac. It embeds the shader entries
that `cargo xtask spirv` builds, so build those on the host first; that step
needs the [shader toolchain](../backends/spirv.md). Then build the consumer
example, copy it over and select the provider there:

```sh
cargo xtask spirv --locked
cargo xtask cross macos -- --release -p wgpu-backend-example
CLUMSY_DEVICE='wgpu(adapter=0)' ./wgpu-backend-example
```

That run uses Metal and the embedded WGSL unless the dynamic loader finds a
Vulkan library. With a MoltenVK that reports Vulkan 1.2 or newer on its path,
the same binary picks the Vulkan adapter and runs the SPIR-V instead; see
[Apple platforms](../backends/wgpu.md#apple-platforms).

To list everything a new binary imports in one pass, let the linker defer the
unknown names and read them back with the `llvm-nm` of the `llvm-tools`
component:

```sh
cargo xtask cross macos -- \
  --config 'target.aarch64-apple-darwin.rustflags=["-Clink-arg=-undefined", "-Clink-arg=dynamic_lookup"]' \
  --release -p clumsy-tensor --no-default-features --example parameter_sensitivity
"$(rustc --print sysroot)"/lib/rustlib/*/bin/llvm-nm -u \
  target/aarch64-apple-darwin/release/examples/parameter_sensitivity
```

That binary is for reading, not for shipping: rebuild without the extra flags
once the surface lists the names.

### Tensor unit tests on macOS

`cargo xtask cross macos` runs `cargo build`. It can build an integration
test by name, but `--lib` builds the library, not its unit-test executable.
After [building the Metal integration test](../backends/wgpu.md#check-metal-operation-coverage)
on Linux, keep `CLUMSY_KERNEL_BUNDLE` set and reuse the generated sysroot
and linker with `cargo test --no-run`:

```sh
lld="$(rustc --print sysroot)/lib/rustlib/$(rustc -vV | sed -n 's/^host: //p')/bin/rust-lld"
SDKROOT="$PWD/target/cross/macos/sysroot" CC_aarch64_apple_darwin=clang \
  env -u RUSTFLAGS -u CARGO_ENCODED_RUSTFLAGS cargo test --locked --no-run \
  --target aarch64-apple-darwin \
  --config "target.aarch64-apple-darwin.rustflags=[\"-Clinker=$lld\",\"-Clinker-flavor=ld64.lld\"]" \
  -p clumsy-tensor --no-default-features --features wgpu --lib
```

For the E5M2 to E4M3FN conversion check, copy the reported executable to
the Mac as `clumsy_tensor` and use the same Metal adapter as above:

```sh
CLUMSY_DEVICE_LOCK=wait CLUMSY_DEVICE='wgpu(adapter=0)' CLUMSY_AUTO_TRANSFER=0 \
  RUST_MIN_STACK=16777216 ./clumsy_tensor --ignored --test-threads=1 --nocapture \
  --exact quantized::fp8::tests::wgpu_e5_to_e4
```

Look for `backend: Metal`, `FP8_TRANSCODE_PASS` and one passing test.
