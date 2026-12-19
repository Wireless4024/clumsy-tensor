# CUDA

Enable the `cuda` feature and use a compatible NVIDIA driver. CPU-only execution
does not require CUDA. Kernel compilation/image packaging and runtime device
construction are separate operations.

```sh
CLUMSY_DEVICE='cuda(0)' cargo run --locked -p clumsy-tensor --features cuda --example device
```

Source: [device.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/device.rs).

`Device::cuda(ordinal)` opens a concrete owner and loads modules on first use.
Reuse clones of that owner for input tensors, layers, optimizer state, and restored
values. The same physical ordinal opened again is not the same execution owner.

## Optional cuBLASLt GEMM

The `cublaslt` feature includes `cuda` and prefers cuBLASLt for supported dense
GEMMs. Building it needs `cublasLt.h` from a CUDA SDK and libclang, because the
[driver generates those bindings](../getting-started/features.md#driver) instead of shipping them. Full FP32 uses pedantic computation; the historical FP32 bit-exact
override bypasses the library. `linalg::gemm` also supports the qualified
FP64/TF32/FP16/BF16/FP8 numerical modes. Unsupported modes use custom kernels.
TF32 operands are submitted directly to Lt without a conversion pass. See the
[custom and vendor precision policies](../kernels/alu-gemm.md#native-mma-policy-and-launch-tuning).

The explicit [scaled-FP8 matrix API](../tensors/scaled-fp8.md#fp8-weight-computation)
also uses cuBLASLt for eligible E4M3FN inputs with F32/F16/BF16 output. The
adapter passes payload cursors after the scale headers and rebinds the device
scale pointers for each call. E5M2-by-E5M2 retains the custom FP8 kernel.

Handles, selected algorithms and workspace are reused on the execution owner's
stream. Headers come from the CUDA SDK, and runtime loading is lazy;
`CLUMSY_CUBLASLT_LIBRARY` selects an exact library. See
[vendor GEMM](https://github.com/Wireless4024/clumsy-tensor/blob/main/tools/vendor-gemm.md) for mode coverage and validation.

## Toolchain and images

Building CUDA kernels from source requires the active Rust toolchain’s `llvm-tools`
component (`rustup component add llvm-tools`). `clumsy-compute` uses its `llvm-as`
to assemble `clumsy-compute/llvm/clumsy_nvptx.ll` even when `vendor-math` is disabled.

The standard `cargo xtask cuda` path and `source tools/cuda-env.sh` automatically
prepare the LLVM-23 pass for invocation-scoped `Global<T, NoAlias>` optimization.
This source-build capability requires matching LLVM development headers and a
C++ compiler. Use `--noalias=false` on either command to retain ordinary loads
with the existing scheduler. Plain Cargo without the sourced setup does not
require the pass and uses ordinary loads; Cargo after sourcing inherits the
capability. Both modes keep the same read-only caller contract. No runtime
plugin is needed. See [memory access contracts](../kernels/memory.md).

The device build of `clumsy-compute` requires an explicit `-C target-cpu=sm_<N>` and
an explicit PTX level, `-C target-feature=+ptx<NN>`, and stops with an error when
the NVPTX rustflags select no `sm_*` processor or leave no PTX level enabled. This
workspace's `.cargo/config.toml` supplies both. A global `RUSTFLAGS` or `CARGO_ENCODED_RUSTFLAGS`,
even an empty one, replaces that block, and a downstream workspace does not inherit
the file: add the target block there or build with `cargo xtask cuda`. Flags meant
for host code, such as `-D warnings`, belong where Cargo reads the host's own
flags: the host's target table when the configuration has one, as this workspace
does for Windows and x86_64 macOS, otherwise `build.rustflags`
(`CARGO_BUILD_RUSTFLAGS`). Neither replaces the NVPTX block, and a matching
target table makes Cargo ignore `build.rustflags`. See
[flag precedence](../development/cuda-debugging.md#cuda-scheduler).

The block also asks the device crates for `line-directives-only` debug
information, because PTX carries debug data as text and the host embeds every
built-in family: full debug information makes that text too large to link. An
image from any profile that keeps debug information, such as `dev` or
`profiling`, keeps `.loc` directives and the function names they refer to. It
still declares a debug target, because the installed device `core` carries full
debug metadata, so it is assembled at `-O0`; see
[why rebuild `core`](../development/cuda-debugging.md#why-rebuild-core). An image
from a profile that requests no debug information, such as `release`, carries
none: Cargo strips it. A downstream target block needs the same flag.
[Which switches to change](../development/cuda-debugging.md#1-which-switches-to-change)
lists the other levels.

CUDA headers use the configured SDK root. With none set, a
[header search](../getting-started/environment.md#visibility-and-sdk-roots)
starts at `/usr/local/cuda`. `PTXAS` can select the assembler explicitly. Runtime
loading uses the real `libcuda`, not a toolkit stub. See
[environment variables](../getting-started/environment.md).

Default `built-in` packaging supplies the workspace's kernel families. Disabling
it permits driver/custom-image consumers without embedding the catalogue.
A [registry package](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/builtin/README.md#registry-packages)
builds no PTX, so `built-in` embeds no CUDA image there: its images come from a
`CLUMSY_KERNEL_BUNDLE` archive store at build time, or are supplied at run time.
`CLUMSY_KERNEL_IMAGES` supplies a directory of `<module>.sm_<N>.cubin` files for
the chosen target. Explicit images must match the host operation/argument contract.
Missing images or unsupported entries are errors, not automatic CPU fallback.

[CUDA debugging](../development/cuda-debugging.md) explains optimized line-info
builds, SM versus PTX selection, and confirming the artifact actually loaded.
Start with [CUDA kernel optimization](../development/cuda-optimization.md) for
source/counter diagnosis and lessons from native comparisons.
For custom entry declarations see [launch policies](../kernels/launch.md).

## First load of a PTX image

A CUDA image is either a cubin, which is machine code for one SM, or PTX, which
is text the NVIDIA driver compiles for the installed card when a module first
loads. The driver compiles the whole module, not only the entries a model
calls, and keeps the result in its
[compute cache](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html#cuda-cache-path),
`~/.nv/ComputeCache` on Linux. A later start on the same machine reads the
cache instead of compiling.

The [released executable and kernel archives](../development/distribution.md#release-assets-come-from-the-dockerfile)
hold PTX only, because their builder has no NVIDIA SDK and so no assembler for
cubins. The first request on a card therefore waits for the driver. The server
logs one line when it loads its first PTX module and none for the later ones,
so a first request that waits in silence has not hung. The wait grows with the
amount of PTX for the card's target, which is 159 MB across the families for
`sm_75`, 120 MB for `sm_80` to `sm_88` and 122 MB from `sm_89`, and with a
slower host CPU.
Measured with a 9B model, as the time the first request spent in the driver:

| Target | Measured on | Driver compilation on the first request |
| --- | --- | ---: |
| `sm_75` | RTX 2080 Ti | about 7 minutes |
| `sm_86` | RTX 3090 | about 3 minutes |
| `sm_89` and later | RTX 4070, RTX 4080, RTX 5060 Ti | 2 to 5.5 minutes |

The model download and load come on top of that. The last row spans a 2016
Xeon at the slow end and a current desktop CPU at the fast end. Later starts
on those machines reached the first token in 10 to 28 seconds, model load
included, and the cache held 65 to 229 MB, inside the driver's default limit
of 1 GiB (`CUDA_CACHE_MAXSIZE`). Keep the cache directory, or name another with
`CUDA_CACHE_PATH`, and the wait is paid once per card and driver.

### Driver versions for the released images

The released executable needs no CUDA toolkit where it runs, only the NVIDIA
driver. The driver has to read the PTX level of the image for its card, and
[NVIDIA's PTX release notes](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)
name the driver branch that introduced each level:

| Card's target | PTX level of its released image | Driver that reads it |
| --- | --- | --- |
| `sm_75`, `sm_80`, `sm_86`, `sm_87` | 7.4 | 470 or later; 535 is the oldest one tested |
| `sm_89`, `sm_90`, `sm_100`, `sm_103`, `sm_120` | 8.8 | 575 or later |
| `sm_88`, `sm_110` | 9.0 | 580 or later |

A card whose target is not listed uses the highest target at or below its own. An older
driver refuses the image when a module loads. The levels are the
[inference Dockerfile's](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-inference/Dockerfile)
target list; a build from source [chooses its own](../development/cuda-debugging.md#1-which-switches-to-change).
The loader also [adapts to a driver older than 580](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-gpu-driver/README.md#native-setup).

### Build cubins for your card

A build from source on a machine with the CUDA toolkit assembles cubins at
build time, and a start with a matching cubin compiles nothing. Complete the
[native build prerequisites](../getting-started/scientific-examples.md#native-build-prerequisites),
then select the card and name its SM for the bundle:

```sh
source tools/cuda-env.sh --gpu 0
export CLUMSY_BUNDLE_SMS=$(nvidia-smi --id=0 --query-gpu=compute_cap --format=csv,noheader | tr -d .)
cargo build --locked --release -p clumsy-inference --features cuda,bundle
```

`cuda-env.sh` points the kernel build at the card's SM. The `bundle` feature
runs `ptxas` over that PTX for each SM in
[`CLUMSY_BUNDLE_SMS`](../getting-started/environment.md#device-bitcode-and-embedded-images)
and embeds the cubins beside it. The work the driver would have done on the
first request happens once, in the build.

Two more features use the SDK, which is why the release has neither:

- [`vendor-math`](vendor-math.md) routes the listed device math functions to
  CUDA libdevice.
- [`cublaslt`](#optional-cublaslt-gemm) prefers cuBLASLt for the dense GEMMs it
  supports. The build needs `cublasLt.h` and libclang, and the library is
  loaded at run time.

```sh
cargo build --locked --release -p clumsy-inference \
  --features cuda,bundle,vendor-math,clumsy-transformer/cublaslt
```

A build from source keeps the default
[numerical policy](../kernels/build-configuration.md#numerical-algorithm-policy);
add `CLUMSY_CONFIG_SET=clumsy.numerical.policy=Fast` to match the release. An
executable built this way contains output of the NVIDIA SDK: read
[distributing one binary for NVIDIA and AMD](../development/distribution.md#distributing-one-binary-for-nvidia-and-amd)
before passing it on.

## Rust allocation inside kernels

A kernel crate that needs allocation enables `alloc` on its own
`clumsy-compute` dependency. Cargo carries that requirement into the CUDA
artifact; downstream users keep selecting `cuda` with no additional flag.

`Box`, `Vec`, and `DynLayout` use CUDA device malloc/free, including over-aligned
Rust layouts. There is no Clumsy allocation-size cap or fixed private arena.
CUDA's native heap limit still applies. `clumsy-gpu-driver` does not bind `cuCtxSetLimit`: to raise `CU_LIMIT_MALLOC_HEAP_SIZE`, call it through your own `libcuda` binding while the owner's primary context is current, before loading or using an allocating module. These pointers are not ordinary driver allocations: keep their use
and deallocation on the device rather than passing them to driver buffer APIs.
Without `clumsy-compute/alloc`, kernels retain their allocator-free default.

## Ownership and asynchronous work

CUDA retains the primary context and uses the owner's stream. Views share their
original byte allocation; unsafe native launches must retain owners and satisfy
the stream contract. Stream-ordered allocation is used when the owner selects it;
HIP's separate conservative allocation policy does not change CUDA behavior.

Device setup enables best-effort default-pool retention.
`CLUMSY_MEMPOOL_RETAIN=0` opts out; see
[memory-pool retention](../getting-started/environment.md#memory-pool-retention).

Explicit driver [completion](../runtime/completion.md) and
[owned transfers](../runtime/file-io.md) provide awaitable boundaries. Tensor/NN
numerical calls use the same async API across CPU and CUDA, while their
existing submission and completion guarantees remain unchanged.
