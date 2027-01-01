# Selected GPU ABI and vendor headers

## Implemented contract

CUDA, HIP and hipBLASLt use checked-in declarations by default. cuBLASLt has
none: its bindings are generated from `cublasLt.h` in every build, for the
reason given in the [driver notices](../clumsy-gpu-driver/THIRD_PARTY_NOTICES.md#nvidia).
The selected ABI exposes the subset used by the workspace and covers Linux and
Windows x86-64. Exact versioned symbol spellings, vendor-specific structures and library
ownership are preserved. All selected symbols must resolve before an API table
is exposed; ordinary callers retain the table through the existing process-wide
cache.

`vendor-header` replaces these declarations with bindings generated from the
installed SDK. Normal builds with that feature do not compile the selected
tables. The maintainer conformance test deliberately compiles both sets to
compare them. The feature is forwarded by Tensor, kernels, NN and Transformer, without
selecting a backend or downloading a dependency.

This is a build-time ABI choice. There is no automatic retry after an invalid
native call. A matching header tree can address declaration differences; it
cannot supply a missing library, missing symbol or unsupported hardware mode.
The selected path reduces host-wrapper build dependencies and preserves the
existing GEMM precision, dispatch and runtime call paths.

CUDA and HIP event timing uses the selected driver ABI without additional
headers. On Linux x86-64, `profiling` also enables the
[activity and counter ABIs](../clumsy-gpu-driver/src/sys/profiler.rs):
`cuda` selects CUPTI and `hip` selects ROCprofiler-SDK. These declarations
stay selected even with `vendor-header`. `CLUMSY_TRACE_GPU=activity` and
`counters` request a profiler when loading the corresponding driver. The
counter entry points are resolved separately so that their absence does not
disable activity. Check the returned
version before registering a subscriber or using any record layout.

GPU artifact generation retains its separate assembler/LLVM requirements. Other
SDK/runtime versions and architectures require their own ABI and runtime checks.

## Setup and error behavior

Public loader failures now include the component, candidate library names,
exact override variable, binding source, official installation URL, setup-guide
reference and original loader details. Missing libraries and missing symbols
have distinct recovery guidance. An exact `CLUMSY_*_LIBRARY` override is strict;
CUDA/ROCm SDK roots remain runtime search candidates. SDK roots are strict when
selecting build-time headers.

Missing development headers identify the full requested path and SDK-root
variable. Bindgen failures explain libclang / `LIBCLANG_PATH` and matching-SDK
requirements.

Native CUDA/HIP errors retain their numeric code and add the runtime's readable
description when the API is already cached. CUDA also includes the symbolic
name. BLASLt errors include their vendor status names. Error formatting never
loads another library or initializes a device. Example error formatting:

```text
CUDA driver error 1: CUDA_ERROR_INVALID_VALUE: invalid argument
HIP driver error 1: invalid argument
```

See [native setup](../clumsy-gpu-driver/README.md#native-setup) for installation
links and feature examples.

## Checking bindings and loaders

```sh
# The checked-in declarations need no SDK and no libclang. cublaslt is left out
# because it always generates its bindings from cublasLt.h.
CUDA_HOME=/clumsy/no-sdk ROCM_HOME=/clumsy/no-sdk LIBCLANG_PATH=/clumsy/no-libclang \
  cargo check --locked -p clumsy-gpu-driver \
  --features cuda,hip,hipblaslt

cargo test --locked -p clumsy-gpu-driver \
  --features cuda,hip,cublaslt,hipblaslt \
  --test loading --test discovery --test resources \
  -- --include-ignored --test-threads=1 --nocapture

# Use installed matching SDKs for the generated path and conformance gate.
cargo test --locked -p clumsy-gpu-driver \
  --features cuda,hip,cublaslt,hipblaslt,vendor-header \
  --test loading --test discovery --test resources --test vendor_abi \
  -- --include-ignored --test-threads=1 --nocapture

# The explicit profiler probes require the corresponding runtime libraries
# on the loader search path (libcupti.so.13 and librocprofiler-sdk.so.1).
# Omit the backend you don't have. No SDK headers or vendor compiler needed.
CLUMSY_DEVICE_LOCK=wait CLUMSY_CUDA_PORTABLE=1 \
  cargo test --locked -p clumsy-gpu-driver --no-default-features \
  --features cuda,hip,profiling --test profiler_abi \
  -- --ignored --test-threads=1 --nocapture
```

When updating the [selected profiler ABI](../clumsy-gpu-driver/THIRD_PARTY_NOTICES.md#profiler-abi),
use separate C++17 probes against `cupti.h`, `cupti_target.h`, `cupti_profiler_{host,target}.h`,
`cupti_pmsampling.h` and `rocprofiler-sdk/{registration,rocprofiler,device_counting_service}.h`
(define `__HIP_PLATFORM_AMD__` for HIP).
Compare `decltype` of the selected functions and callback pointers, enum
values, integer widths, `sizeof`, `alignof` and `offsetof` against the Rust
declarations and the [layout tests](../clumsy-gpu-driver/tests/profiler_abi.rs).
Check the **callback** payloads on HIP, not the buffered records. The CUDA
prefixes describe `CUpti_ActivityKernel11`, `CUpti_ActivityMemcpy6` and
`CUpti_ActivityExternalCorrelation`; iterate with `cuptiActivityGetNextRecord`,
not a prefix-size stride. The version/timestamp probes alone do not exercise
any callback. With [completion test images](../clumsy-gpu-driver/tests/completion_kernel.cpp)
for the installed devices, run all three modes of the same native test. The
counter test expects working counters by default. For a known restriction
set `CLUMSY_EXPECT_COUNTERS=denied` or `busy` for that test process: it must
see that exact coverage status, no samples and the ordinary GPU activities.
Do not change machine policy to run these checks.

```sh
# Set CLUMSY_COMPLETION_CUDA_IMAGE and CLUMSY_COMPLETION_HIP_IMAGE to the
# matching cubin and HSACO; omit the backend you don't have.
for mode in off activity counters; do
  CLUMSY_TRACE_GPU=$mode CLUMSY_DEVICE_LOCK=wait CLUMSY_CUDA_PORTABLE=1 \
    cargo test --locked -p clumsy-gpu-driver --no-default-features \
    --features cuda,hip,profiling,fastrace/enable --test completion \
    -- --ignored --test-threads=1 profiling::
done
```

### Record a mixed gang

On a Linux x86-64 host with both cards, run the [mixed fixture](../clumsy-gpu-driver/tests/completion/gang.rs)
alone. Build its trusted test images for the two cards (replace `sm_89` and
`gfx1201` as needed). The Rust build uses the selected ABI, not these SDK
headers. Use the default per-card locks: a single shared lock path would make
one member wait on the other before they could meet.

```sh
mkdir -p target
run=$(mktemp -d "$PWD/target/mixed.XXXXXXXX")
export CLUMSY_COMPLETION_CUDA_IMAGE="$run/completion.cubin"
export CLUMSY_COMPLETION_HIP_IMAGE="$run/completion.hsaco"
src=clumsy-gpu-driver/tests/completion_kernel.cpp
nvcc -x cu -arch=sm_89 -cubin "$src" -o "$CLUMSY_COMPLETION_CUDA_IMAGE"
hipcc --genco --offload-arch=gfx1201 "$src" -o "$CLUMSY_COMPLETION_HIP_IMAGE"
for mode in off activity counters; do
  CLUMSY_GANG_SPANS="$run/$mode" CLUMSY_TRACE_GPU=$mode \
    CLUMSY_DEVICE_LOCK=wait CLUMSY_CUDA_PORTABLE=1 \
    cargo test --locked -p clumsy-gpu-driver --no-default-features \
    --features cuda,hip,profiling,fastrace/enable --test completion \
    -- --exact gang::mixed_recording --ignored --nocapture
done
python3 tools/check-mixed-recording.py "$run/counters"
```

The test checks results and event counts in all modes. The offline check
needs only the three JSONL files and Python's standard library. It expects
working counters and reports one pass in each direction where both of the
sender's kernels and a device sample overlapped the receiver's wait span.
For [overhead measurements](../docs/src/development/profiling.md#measure-recording-overhead),
build the test once with `--release --no-run`, then run the printed executable
directly with the same test arguments and a fresh spans directory per job.

## Attribution and acquisition

The crate includes [third-party notices](../clumsy-gpu-driver/THIRD_PARTY_NOTICES.md)
and an [ABI provenance record](../clumsy-gpu-driver/abi-provenance.json) for the
selected headers and original notice blocks. Preserve the applicable copyright,
permission and API-source notices.

Clumsy's independently written source retains `MIT OR Apache-2.0`; separately
acquired vendor material retains its own terms. The selected ABI path needs
no SDK-header acquisition. Optional `vendor-library` provides
[managed acquisition](../clumsy-vendor/README.md), independently of
`vendor-header` binding generation.

The [dependency and licensing guide](vendor-dependencies.md) describes archive
receipts, license preservation and component-specific redistribution boundaries.
Source attribution does not establish redistribution rights for bundled SDKs.
