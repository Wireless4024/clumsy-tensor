# Installation

**A checkout is the well-trodden start.** `clumsy-tensor`, `clumsy-nn`,
`clumsy-transformer` and the Clumsy crates they depend on are also on
crates.io. A project that depends on `clumsy-tensor` builds and runs on the CPU
with a nightly toolchain that has the [`llvm-tools` component](#rust-toolchain).
For a GPU it takes
[kernels from a release download](#gpu-kernels-for-a-registry-package), a route
that has run one small program on one NVIDIA and one AMD card. The instructions
below use the full repository. Future
releases aim to make it easier to add Clumsy to a project without cloning this
repository.

Use this workspace's `rust-toolchain.toml`; Clumsy uses nightly language and
library features permanently. Run build commands from the repository root.
For Windows PowerShell commands, SDK installation and the current unfinished
GPU support boundary, follow [Windows setup](windows.md).

For regular development, compilation and larger example runs, use a local
[devcontainer](devcontainers.md) on a host with enough CPU and memory for the
workload, with RustRover or a Dev Containers-compatible editor. The default runs
on CPU and includes the LLVM 23 host SDK for intrinsic generation and editor
support. NVIDIA-only, AMDGPU-only and combined variants add
GPU SDKs, with GPU access opt-in. Small [Codespaces](devcontainers.md#small-codespaces)
are convenient for reading code, editing and lightweight checks; builds and larger
CPU workloads can be slow on a small machine.

After host setup, [check your first tensor on CPU](first-tensor.md). CPU-only Tensor use
does not need the LLVM SDK below. Building `clumsy-gpu-intrinsics`, including
workspace-wide checks and native GPU kernel builds, does.

Mathematical constants are committed as generated Rust source. Normal library
builds do not run a constant generator or require Python or MPFR.

## Choose your setup

This page is the installation hub. Install the tools for the route you need;
the linked guides contain the backend-specific commands and support limits.

| Goal | What to install | Next step |
| --- | --- | --- |
| Regular development in a local devcontainer | A container engine and a Dev Containers-compatible editor; host GPU drivers and device access when running on a GPU | [Development containers](devcontainers.md) |
| CPU tensors, NN or inference on Linux | Git, a host C/C++ compiler and linker, system headers, CA certificates, and the pinned Rust nightly. Default inference builds also need CMake 3.16 or newer. | [Host tools and source](#host-tools-and-source), then [CPU](#cpu) or [Inference CLI](#inference-cli) |
| Build CUDA kernels on Linux | CPU tools, the LLVM 23 development SDK, Rust GPU components, and a CUDA toolkit with a compatible `ptxas` | [LLVM host setup](#llvm-23-build-host), then [native example prerequisites](scientific-examples.md#native-build-prerequisites) and [CUDA](../backends/cuda.md) |
| Build HIP kernels on Linux | CPU tools, the LLVM 23 development SDK and Clang, Rust GPU components, and ROCm including OCML/OCKL bitcode | [LLVM host setup](#llvm-23-build-host), then [native example prerequisites](scientific-examples.md#native-build-prerequisites) and [HIP](../backends/hip.md) |
| Build SPIR-V/WGSL kernel artifacts on Linux | Pinned nightly with `rust-src` and `llvm-tools`, LLVM 23 development SDK with the SPIR-V backend, a C++ compiler, and SPIR-V Tools | [SPIR-V artifacts](../backends/spirv.md); optional hardware tests also need a Vulkan GPU/driver |
| Work on native Windows | MSVC C++ build tools, a Windows SDK, Git, the pinned Rust nightly and a target compiler runtime with BF16 builtins | [Windows installation](windows.md) |
| Build Windows or macOS binaries on Linux | CPU tools and the target's rustup component; Windows also needs llvm-mingw | [Cross-compiling](cross-compiling.md) |
| Build the documentation | Rust and mdBook; Python 3 for the local link checker | [Building the guide](../development/documentation.md) |

GPU execution additionally needs compatible hardware, its driver/runtime and
kernel images for the selected operations. An SDK installation or successful
image build alone does not establish runtime support. The Windows guide
describes its current platform limits.

## Host tools and source

The manual Linux recipes below target Ubuntu 24.04. Install the host compiler,
linker, system headers and download tools before Rust:

```sh
sudo apt-get update
sudo apt-get install --no-install-recommends build-essential ca-certificates curl git
```

For the default inference CLI, also install `cmake` (`sudo apt-get install cmake`
on Ubuntu). The [audio decoder](../inference/audio-transcription.md) builds
bundled libopus. Tensor-only builds do not need this step.

CPU-only use does not require a CUDA/ROCm installation or an LLVM development
SDK. On baseline x86-64 the target compiler runtime must supply `__truncsfbf2`
and `__truncdfbf2` for BF16 narrowing; Ubuntu 24.04's GCC 13 `libgcc` does.
Other Linux distributions need equivalent host packages.

Clone the source, or enter your existing checkout:

```sh
git clone https://github.com/Wireless4024/clumsy-tensor.git
cd clumsy-tensor
```

The checkout includes the required `vendor/` sources; no sibling repository is
needed. Use the [Windows instructions](windows.md#1-install-the-host-tools) for
MSVC, Windows SDK and PowerShell setup.

## Rust toolchain

Install Rust with [rustup](https://rustup.rs/). The checked-in toolchain file
selects `nightly-2026-12-16`, the last known working baseline: Rust
`1.102.0-nightly` (`2c3183f9c`, compiler commit dated 2026-12-15), with LLVM
`23.1.7`. The nightly distribution date and compiler commit date differ.

The pinned nightly is the tested compiler: the project's checks and numerical
comparisons run on it. Each release moves the pin after validating a newer
nightly. The root and standalone example toolchain files move together.

The project uses stock rustc, so the date records a tested default rather than
a required compiler-internal revision. Newer nightlies are expected to work, on
a best-effort basis. If one fails, build with the pinned nightly and
[open an issue](https://github.com/Wireless4024/clumsy-tensor/issues/new/choose)
that names the failing nightly.

From the checkout, rustup selects and installs the pinned toolchain as needed:

```sh
rustc --version --verbose
cargo --version
```

The toolchain file also installs `rust-src`, `rust-analyzer`, `rustfmt`,
`clippy`, `llvm-tools`, `llvm-bitcode-linker` and the CUDA standard-library target
`nvptx64-nvidia-cuda`. The last two entries add a measured 14.6 MiB download for
the pinned Linux x86_64 toolchain and are enabled for every checkout. Even
CPU-only builds use the LLVM tools shipped with rustc to compile the BF16
conversion module; they do not need the LLVM development SDK.
AMDGPU has no prebuilt rustup standard-library target: its builder uses
`rust-src` and `build-std`. These Rust components do not replace the host LLVM
development libraries or CUDA/ROCm SDKs.

For an optional check on the moving nightly instead of the pinned toolchain, run
[paged_kv.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/paged_kv.rs):

```sh
rustup toolchain install nightly --profile minimal --component llvm-tools
cargo +nightly run --locked -p clumsy-tensor \
  --no-default-features --example paged_kv
```

[Rustup overrides](https://rust-lang.github.io/rustup/overrides.html), including
`cargo +<toolchain>` and `RUSTUP_TOOLCHAIN`, take precedence over the file.
The AMDGPU builder also accepts `--toolchain` for device compilation. Install
native components for the toolchain you select; the setup commands below use
the checkout's default unless explicitly overridden.

Rustup reads the toolchain file from the directory it runs in or one of its
parents, so a workspace elsewhere that depends on Clumsy does not pick up this
pin. To build there with the pinned nightly, copy this checkout's
`rust-toolchain.toml`, which names the channel and the components. The copy is
a snapshot: it goes stale when a release moves the pin, so update its channel
and components when you update Clumsy.

LLVM 23 is the minimum compiler baseline for building AMDGPU objects. The
current AMD lowering plugin additionally supports **LLVM major 23** and needs
host development libraries with the same major; patch versions may differ.
Newer nightlies using LLVM 23 can use that path. A future LLVM major requires
updating and qualifying the plugin before the normal workspace HIP build can
use it. See [HIP toolchain details](../backends/hip.md#toolchain-details).
The [host LLVM SDK](#llvm-23-build-host) is a separate build dependency from
the LLVM bundled with rustc.

## CPU

Run [`hello_tensor` and check its output](first-tensor.md) first. It needs no
model download or GPU SDK. After `HELLO_TENSOR_PASS`, try the view and copy
example on that page or [paged attention](../tensors/paged-attention.md).

For a first differentiation workload and complete native image/build recipes,
follow [Run the scientific examples](scientific-examples.md). Each recipe uses
`cargo run` from the checkout and states the selected backend.

```sh
cargo test --locked -p clumsy-tensor
cargo run --locked -p clumsy-nn --example model_roundtrip -- target/example.safetensors
```

Example source: [model_roundtrip.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/examples/model_roundtrip.rs).

For experiments in an application beside this checkout, path dependencies can
select the local crates. Adjust the paths to the checkout location:

```toml
[dependencies]
clumsy-tensor = { path = "../clumsy-tensor/clumsy-tensor" }
clumsy-nn = { path = "../clumsy-tensor/clumsy-nn" }
```

These entries are **not a complete standalone setup**.
[Cargo reads dependency overrides from the root workspace](https://doc.rust-lang.org/cargo/reference/overriding-dependencies.html#the-patch-section),
so consuming projects do not inherit Clumsy's `[patch.crates-io]` entries.
Local path dependencies alone may therefore fail to resolve or build.

An NN application already receives Tensor types through `clumsy_nn` reexports.
A direct `clumsy-tensor` dependency is useful when using its APIs separately.
The first example uses `#[clumsy_tensor::main]`. Both that macro and
`clumsy_tensor::block_on` are available without a direct runtime dependency.

## GPU kernel build CLI

Install the author tool from the checkout:

```sh
cargo install --path clumsy-kernels/artifact --features cli --locked
```

The executable owns `cuda` and `amdgpu` compilation for independent kernel
projects. Use `--features spirv` to include SPIR-V/WGSL compilation. Repository
`cargo xtask` commands share those builders and add workspace family selection
and defaults. The installed tool includes its CUDA scheduler and LLVM plugin
sources; device outputs are written under the calling project, without requiring
the Clumsy checkout at build time. The independent project still needs the
appropriate Rust/SDK prerequisites and matching dependency overrides. The tool's
package is on crates.io, and
`cargo install clumsy-kernels-artifact --features cli --locked` installs it
without a checkout. Building a kernel project whose Clumsy dependencies come
from the registry has not been tried.

See the [author-tool guide](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/artifact/README.md#install-the-gpu-build-tool)
for complete CUDA/AMDGPU commands, stock-linker selection and output paths, and
the [downstream example](https://github.com/Wireless4024/clumsy-tensor/tree/main/tools/downstream-kernel-example)
for package setup. `print-config` configures CUDA artifact dependencies; `cuda`
is the command that explicitly builds standalone cubins.

## Inference CLI

Already have an executable or container image? Follow the
[inference user guide](../inference/index.md). To build a CPU executable with
the dashboard's image features, run from the workspace root:

```sh
cargo build --locked --release -p clumsy-inference --features image-io
target/release/clumsy-inference serve
```

The default features include Hub downloads, GGML decoding, audio I/O and logging;
`image-io` adds the image boundary. For native execution, use the
[GPU build instructions](../inference/serving.md#gpu-builds) to include the backend
and its kernel images. See [feature choices](features.md#transformer-and-inference)
for a smaller build.

The server starts without a model. Continue with
[add a model and chat](../inference/index.md#2-add-a-model), or choose an
[image, speech or transcription workflow](../inference/using-models.md).

### Optional diagnostics

The independent diagnostic commands check discovery, transfers and persistence:

```sh
cargo run --locked -p clumsy-inference -- devices
cargo run --locked -p clumsy-inference -- self-test --device cpu --output target/inference-check-cpu
```

To include native CUDA and HIP discovery and transfers:

```sh
cargo run --locked -p clumsy-inference --features cuda,hip -- self-test --output target/inference-check-all
```

Without `--device`, the self-test checks every device discovered by the compiled
backends. Repeat `--device` to choose particular owners, for example
`--device cpu --device 'cuda(0)'`. Explicit selections skip inventory and
never fall back to CPU. Specify a device when using GPU admission so discovery
cannot touch the driver before the lock. The all-device check reports unavailable
backends separately; either form fails if any selected device cannot complete the check.

Choose a new output directory for each run; existing directories are rejected
to protect saved weights. The command saves small synthetic F32 weights and a
tied-weight alias, transfers and loads them onto each device, saves them again,
and verifies the reloaded values and residency. It does not download a model,
exercise GPU arithmetic or establish full-model correctness. These transfer and
checkpoint checks do not require compiled kernel images.

### Binary release

For Linux x86-64-v3, choose `clumsy-inference.zst` when the
[release](https://github.com/Wireless4024/clumsy-tensor/releases) offers it. Open a
terminal in its directory. Check the **compressed** file first:

```sh
sha256sum clumsy-inference.zst
```

Continue only if the digest matches the `sha256:` value next to that asset on
GitHub. Use the `zstd` command to restore the executable and check its version:

```sh
zstd -d clumsy-inference.zst &&
  chmod +x ./clumsy-inference &&
  ./clumsy-inference --version
```

Run `./clumsy-inference serve` to [open the dashboard](../inference/index.md#1-start-the-server).
The executable includes CUDA and HIP kernels, but GPU use still requires
compatible host drivers and libraries. See [release packaging](../development/distribution.md#release-assets-come-from-the-dockerfile)
for the build and notices.

On an NVIDIA card the released executable compiles its kernels the first time
they load, which takes from a couple of minutes to about seven depending on
the card. [First load of a PTX image](../backends/cuda.md#first-load-of-a-ptx-image)
has the measured times and the build from source that avoids the wait.

## GPU

Install the SDK for your selected backend using NVIDIA's
[CUDA Linux installation guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/)
or AMD's [ROCm installation guide](https://rocm.docs.amd.com/en/latest/install/rocm.html).
Choose a toolkit supported by your driver and GPU. The
[development-container table](devcontainers.md#choose-a-variant-in-the-editor)
records the SDK versions used by the supplied images; a vendor's latest release
is not automatically a tested Clumsy configuration.

The lowest cards Clumsy expects to support are the GTX 1650 and the RX 5500 XT.
The GTX 1650 is a low to mid range `sm_75` card, and `sm_75` is the oldest
processor the `ptxas` of CUDA 13 accepts. Code generation also covers `sm_70`,
which may compile when paired with a CUDA 12 SDK, but nothing promises that it
works. The RX 5500 XT (Navi 14) is the weakest RDNA 1 chip. This states what
is expected to work, not what is allowed to run: kernels are still
[selected by instruction capability](../kernels/architecture.md#select-kernels-by-instruction-capability),
and no card is refused for sitting below this floor. The project status lists the
[hardware each target has run on](https://github.com/Wireless4024/clumsy-tensor/blob/main/STATUS.md#hardware-it-has-run-on).

For native CUDA/HIP kernel builds, complete the [LLVM host setup](#llvm-23-build-host)
below first. Enable `cuda` or `hip` in the application. Building and loading the
images are distinct steps: [CUDA](../backends/cuda.md) and [HIP](../backends/hip.md)
describe the appropriate toolchain and image path.
Cloning a selected device reuses its execution owner. Do not repeatedly reopen an
ordinal for individual layers.

### GPU kernels for a registry package

To embed kernels automatically, add `download-kernels` alongside `cuda`, `hip`
or both in your dependency's `features` list, for example
`features = ["cuda", "download-kernels"]`. Build as usual. `clumsy-tensor`,
`clumsy-nn` and `clumsy-transformer` forward the feature to `clumsy-kernels`.
The **published 0.1.0 crates** do not have this feature; use the manual route
below with that version.

The build script uses `curl` on `PATH` to fetch one tar per enabled native
backend from the GitHub release matching the `clumsy-kernels` version. Each tar
contains all of that backend's targets. Before unpacking, the script checks the
tar against the SHA-256 pinned in the crate, including on reuse from Cargo's
`OUT_DIR`. A mismatched tar fails the build with both hashes. Remove the named
cache file to fetch a fresh copy. The same HIP compatibility checks apply as
for manual embedding below.

Without `download-kernels` the build script makes no kernel download. For
offline or vendored builds, supply `CLUMSY_KERNEL_BUNDLE` to override the
feature, or set `CARGO_NET_OFFLINE=true` to use only cached downloads. Cargo's
`--offline` flag alone does not control programs run by build scripts.

**Manual setup.** A registry package builds no GPU kernel images. With `cuda`
or `hip` enabled and no images, the build succeeds but the first operation
that loads a kernel reports the missing module and target. Either:

- **Embed them at build time.** Put the kernel archives published with the
  matching [release](https://github.com/Wireless4024/clumsy-tensor/releases) in
  one directory, each with its receipt beside it (`nn.cuda.tar.zst` with
  `nn.cuda.receipt.json`, `nn.hip.tar.zst` with `nn.hip.receipt.json`, and so on
  for every family), and build with `CLUMSY_KERNEL_BUNDLE` naming that directory.
  A HIP archive embeds only into a build its receipt matches: the same compiler
  release and `vendor-math` choice, and for a build with `ggml` an `nn` and a
  `ggml` archive built with it. [HIP](../backends/hip.md#build-images-for-your-gpu)
  lists the checks.
- **Load them at run time.** Point `CLUMSY_KERNEL_IMAGES` at that same directory,
  or at one of loose images. `Device::from_env` and the other
  [environment-aware constructors](environment.md) read it; an application that
  opens its device another way passes the images itself, for example
  `Device::cuda_with_images(0, Image::from_directory(dir)?)` or its
  `hip_with_images` counterpart, as
  [distribution archives](../kernels/build-configuration.md#distribution-archives)
  describes.

The published archives come from the
[release export of the inference Dockerfile](../development/distribution.md#release-assets-come-from-the-dockerfile)
as two downloads, `cuda.tar` and `hip.tar`. Unpack the ones you need into one
directory with `tar -xf`; the files inside stay compressed.
Their CUDA archives hold PTX, which the NVIDIA driver compiles when a module
first loads; [that first load takes minutes](../backends/cuda.md#first-load-of-a-ptx-image).
They are built with the Fast
[numerical policy](../kernels/build-configuration.md#numerical-algorithm-policy)
and run under a host built with the default one. Build the host with
`CLUMSY_CONFIG_SET=clumsy.numerical.policy=Fast` to take the fast paths
throughout, or build the kernels from source for the default PyTorch operation
order.

## LLVM 23 build host

`clumsy-gpu-intrinsics` requires LLVM 23 development libraries, libclang and a
C++20-capable compiler on the **host**, including when the output target is
NVPTX or AMDGPU. These are build dependencies, not dependencies of the device
binary or requirements for loading already compiled images.

### Ubuntu 24.04 setup

Add the [LLVM 23 APT repository](https://apt.llvm.org/) for Ubuntu 24.04 if it
is not already configured. Use a repository-specific signing key:

```sh
sudo apt-get update
sudo apt-get install --no-install-recommends ca-certificates curl gnupg
sudo install -d -m 0755 /etc/apt/keyrings
curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key \
  | sudo gpg --dearmor --yes -o /etc/apt/keyrings/llvm.gpg
sudo chmod 0644 /etc/apt/keyrings/llvm.gpg
printf '%s\n' 'deb [signed-by=/etc/apt/keyrings/llvm.gpg] https://apt.llvm.org/noble/ llvm-toolchain-noble-23 main' \
  | sudo tee /etc/apt/sources.list.d/llvm23.list
```

Install the matching development libraries, compiler and linker:

```sh
sudo apt-get update
sudo apt-get install --no-install-recommends build-essential \
    clang-23 lld-23 llvm-23-dev libclang-23-dev libpolly-23-dev zlib1g-dev libzstd-dev

export TABLEGEN_230_PREFIX=/usr/lib/llvm-23
export LIBCLANG_PATH="$TABLEGEN_230_PREFIX/lib"
export LLVM_CONFIG="$TABLEGEN_230_PREFIX/bin/llvm-config"
export PATH="$TABLEGEN_230_PREFIX/bin:$PATH"
```

Keep these environment variables set in the shell that runs Cargo. For a
nonstandard LLVM location, set `TABLEGEN_230_PREFIX` to its installation prefix
(the directory containing `bin/llvm-config`), and `LIBCLANG_PATH` to the directory
containing that installation's libclang.

The HIP lowering-pass builder uses `clang++` by default, or the compiler selected
by `CXX`. Installing `libclang-23-dev` alone does not supply that executable.
The PATH setting above selects the matching Clang tools; `LLVM_CONFIG` selects
the LLVM development SDK for the pass.

Keep the LLVM/Clang/Polly packages at matching versions from that repository.
If an older package URL returns 404, refresh APT metadata and update the matching
set together rather than mixing LLVM builds.

Check the installation and build from the Clumsy repository root:

```sh
"$TABLEGEN_230_PREFIX/bin/llvm-config" --version
clang++ --version
test -f "$LIBCLANG_PATH/libPolly.a"
test -f "$LIBCLANG_PATH/libPollyISL.a"
cargo check --locked -p clumsy-gpu-intrinsics
cargo test --locked -p clumsy-gpu-intrinsics --test codegen
```

The version command should report LLVM 23. The host SDK is separate from the LLVM
bundled with rustc; their patch versions do not need to match.

### Missing native libraries

Published `tblgen 0.10.0` selects static LLVM when
`llvm-config --link-static --libnames` succeeds. That command can advertise
archives from separately packaged development components:

- Missing `Polly` or `PollyISL`: install `libpolly-23-dev`.
- `unable to find library -lzstd`: install `libzstd-dev`; the runtime-only
  `libzstd1` package does not supply the development linker file.

The complete package command above covers both failures.

### Repository and downstream builds

Clumsy declares the published `tblgen = "=0.10.0"` dependency. Development in
this repository uses a workspace-root `[patch.crates-io]` to select the
non-publishable fork at `vendor/tblgen`, pinned to upstream revision
`56a9458219902e6a6a13210a637deaa292958136`. The repository-root
`vendor/tblgen/UPSTREAM.json` records original hashes and the build-only changes.
The fork defaults to shared LLVM, discovers `llvm-config-23` on PATH or uses
`TABLEGEN_230_PREFIX`, and tracks that environment setting. The parser/C++ wrapper
source is unchanged.

Downstream workspaces use published tblgen unless they supply their own patch.
They need LLVM 23 discoverable as `llvm-config` or through
`TABLEGEN_230_PREFIX`, with the libraries selected by upstream's build script
available. The fork-only `force-shared` feature and versioned-tool discovery
are not requested or inherited downstream.

After the host setup above, run these commands from a downstream workspace
that depends on `clumsy-gpu-intrinsics` and has no tblgen override:

```sh
cargo tree -i tblgen
cargo check
```

The dependency tree should select published tblgen 0.10.0, not a vendor path or
Git source. Running these commands in Clumsy's own workspace instead tests the
intentional local patch. The normal downstream setup does not require a Git fork.

### Optional downstream fork override

Depending on Clumsy through Git does not inherit Clumsy's workspace-root patches.
To opt into the development fork, put this template in the downstream workspace's
root `Cargo.toml` and replace both placeholders with a consumer-selected URL and
commit containing the tblgen 0.10.0 fork:

```toml
[patch.crates-io]
tblgen = { git = "<repository-url>", rev = "<commit>" }
```

Cargo finds tblgen within that repository, including under `vendor/tblgen`; use
the repository URL, not a directory URL. The fork's defaults select shared LLVM.
This is an explicit downstream override, not a hardcoded Git dependency in
Clumsy, and it does not remove the LLVM/libclang/C++ build-host prerequisites.
See Cargo's [patch reference](https://doc.rust-lang.org/cargo/reference/overriding-dependencies.html#the-patch-section).

## Mathematical constants

Maintainers can regenerate or check the three committed constant modules from the
repository root:

```sh
cargo xtask math-constants
cargo xtask math-constants --check
```

The generator uses Clumsy's integer interval arithmetic, with 4096 fractional
bits by default, and certifies the emitted rounding and digit extraction. It
does not read CUDA/ROCm library data or use MPFR. The output lives in
`clumsy-compute/src/math/constants.rs`,
`clumsy-compute/src/dtype/float_expansion/constants.rs` and
`clumsy-compute/src/dtype/big_decimal/constants/precomputed.rs`; edit the formulas
and rounding recipes in `xtask/src/math_constants.rs` and its `calculate` module,
not the generated files.

`--check` also recomputes all 320 Bernoulli coefficient enclosures with the
exact-rational generator in `clumsy-compute/tests/big_decimal_bernoulli.py`. It
compares every exponent and all 324 significant digits per coefficient, ignoring
Rust formatting. This check needs Python 3's standard library only; set
`CLUMSY_TEST_PYTHON` to select the interpreter, otherwise it uses `python3`.
Checking never rewrites the cache, and normal builds do not run this generator.

The optional independent expansion-math oracle,
`clumsy-compute/tests/float_expansion_mpfr.py`, still needs Python 3 and the host
MPFR shared library, with no additional Python packages. Those are test-only
dependencies, not prerequisites for library builds or constant regeneration.

## Documentation

```sh
cargo install mdbook --locked
mdbook build docs
mdbook serve docs
```

The static book is written to `target/book/`. For editable examples, see the
[interactive book build](../development/documentation.md#interactive-book).
For API documentation:

```sh
cargo doc --locked -p clumsy-tensor -p clumsy-nn --no-deps
```

Add the same Cargo features used by your application to include optional APIs.
The [feature guide](features.md) identifies which package owns each feature.
