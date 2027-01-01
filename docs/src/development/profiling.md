# Profiling

Profile the layer responsible for the cost: native device tools for GPU work,
software timers for host overhead, and I/O tools for file service. Host annotation
intervals do not by themselves prove GPU completion.

For where to optimize and how to interpret a comparison, start with
[CUDA kernel optimization](cuda-optimization.md) or
[AMDGPU kernel optimization](amdgpu-optimization.md). This chapter owns the
profiling setup and capture recipes.

`profiling` and `fastrace` are independent, opt-in host features. Native
CUDA/HIP annotations and asynchronous device-event timing live in
`clumsy-gpu-driver::profiling`; Tensor and Kernels re-export that facade.
`profiling` is the driver's own feature, which the application enables as
`clumsy-gpu-driver/profiling`; `fastrace` is forwarded by Tensor and NN. Neither
feature reaches device compilation.

| Driver features | Native annotations | Fastrace measurements |
| --- | --- | --- |
| `profiling` | None without a GPU backend feature | None |
| `cuda,profiling` | NVTX3 host ranges with labels and u64 payloads | None |
| `hip,profiling` | Modern ROCprofiler SDK ROCTx host ranges | None |
| `fastrace` | None | Host operation spans |
| `cuda,fastrace` or `hip,fastrace` | None | Host spans plus native GPU event durations |
| `profiling,fastrace`, with selected backends | Selected native providers | The same host spans and supported GPU durations |

The application enables `fastrace/enable`, installs a reporter and creates a
sampled parent span to collect traces. Library features add instrumentation
without installing a global reporter or forcing collection. Without an active
sampled parent, GPU tracing makes no native calls and allocates no events.
Enabling tracing does not add a completion wait to ordinary launches or uploads;
their existing ownership and completion contracts still apply.

A Tensor or NN build selects native annotations with
`--features cuda,clumsy-gpu-driver/profiling`; Cargo feature unification then
enables them for every consumer of the driver in that graph. Fastrace forwarding
activates the driver's common host tracing API even in a CPU-only build; that API
needs no GPU SDK or backend.

## Separate discovery from submission

With `clumsy-kernels/fastrace`, `clumsy_kernels::profiling::discovery_counters()`
returns cumulative counters for the current thread: catalogue visits, module,
backend and artifact lookups, entry resolution attempts, erased resource
downcast attempts, tuning module/family
lookups, tuning keys and candidate vectors, image fingerprints, disk setup/read/write
attempts, timing event-pair setup and measured batches. The counters include cache
hits; a retained prepared invocation should
leave the snapshot unchanged during repeated `run()` calls. Snapshot after
preparation to exclude the intended cold resolution. Counters need no reporter
or sampled span and are absent when `fastrace` is disabled.

For explicit tuning bypass, compare the ten `tuning_*` fields before and after
cold and warm dispatch: all stay unchanged. Ordinary module/entry resolution
can still occur to prepare a kernel. Effort 0 permits tuning-cache discovery and
reuse, so it does not have this invariant. Use the same counters to distinguish
an unavailable timer from a measured search; see [Shared autotuning](../kernels/autotune.md).

Use a separate build without tracing to compare host submission latency.
Synchronize outside the measured host batches, compare the same entry and work,
and report cold preparation separately. On CUDA/HIP `Prepared::time` captures
submissions and measures device graph replay; its interval excludes the host
discovery and submission work performed while building that graph.
[WGPU uses compute pass timestamps](../backends/wgpu.md#prepared-kernel-timing) instead.

## Time a kernel with GPU events

`device.timing_event()?` is the Clumsy CUDA/HIP counterpart to PyTorch's
[`torch.cuda.Event(enable_timing=True)`](https://docs.pytorch.org/docs/stable/generated/torch.cuda.Event.html).
It creates an event without recording it. Neither `profiling` nor `fastrace` is required.

```rust
let mut start = stream.context().timing_event()?;
let mut end = stream.context().timing_event()?;
start.record(stream)?;
launch(stream)?; // Submit the kernel or batch to measure on this stream.
end.record(stream)?;
let ms = start.elapsed_ms(&end)?;
```

`elapsed_ms` waits for both events and returns the device interval in milliseconds,
including any gaps between the markers. Use `start.try_elapsed_ms(&end)?` to get
`None` instead of waiting. Reuse the event pair across samples; `stream.record_event()`
creates a non-timing event for completion and ordering.

## CUDA / Nsight

```sh
cargo build -p clumsy-tensor --bin tensor_api --release --features cuda,clumsy-gpu-driver/profiling
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --output=target/tensor-profile target/release/tensor_api cuda
```

The example accepts `cpu`, `cuda:N` or `hip:N` (also `cuda(N)` or `hip(N)`); bare GPU names mean
ordinal zero. It checks a Tensor add and reads the result back. Profile the built
executable, not the compilation. A CPU workload can still emit NVTX when built
with `cuda,clumsy-gpu-driver/profiling`, without opening a CUDA context.

Run the focused native range integration tests with:

```sh
cargo test --locked -p clumsy-tensor --features cuda,clumsy-gpu-driver/profiling \
    --test profiling_cpu --test profiling -- --include-ignored
```

`profiling_cpu` runs in a separate process so the CUDA tests cannot affect its
process-wide allocation count. The CPU target can also run without CUDA:

```sh
cargo test --locked -p clumsy-tensor --no-default-features --test profiling_cpu
```

## Nsight Compute kernel selection

Use Nsight Systems for the host/GPU timeline and copies; use Nsight Compute (`ncu`)
for selected kernels' hardware counters. NVTX supplies application context and
filters, not a kernel speedup. The ignored `cuda_nvtx_filters_select_application_phase`
test launches the same production Tensor add kernel three times, over 1,048,576
f32 elements, inside `ncu.warmup`, `ncu.measured`, and `ncu.other` ranges.

From the repository root, build first and use Cargo's
[executable artifact field](https://doc.rust-lang.org/cargo/reference/external-tools.html#artifact-messages)
instead of guessing a hashed test path (Bash and Python 3):

```sh
set -euo pipefail
mkdir -p target/profiling/ncu
cargo test -p clumsy-tensor --release --locked --features cuda,clumsy-gpu-driver/profiling \
    --test profiling --no-run --message-format=json \
    > target/profiling/ncu/build.jsonl
profile_test=$(python3 -c '
import json, sys
messages = [json.loads(line) for line in sys.stdin if line.startswith("{")]
paths = [m["executable"] for m in messages
         if m.get("reason") == "compiler-artifact"
         and m.get("target", {}).get("name") == "profiling"
         and "test" in m["target"]["kind"] and m.get("executable")]
assert len(paths) == 1, paths
print(paths[0])
' < target/profiling/ncu/build.jsonl)
ncu --config-file off --set basic --nvtx --nvtx-include 'ncu.measured/' \
    --export target/profiling/ncu/measured "$profile_test" \
    --exact cuda_nvtx_filters_select_application_phase \
    --ignored --nocapture
```

Use a new report name when repeating a capture, or explicitly add `--force-overwrite`.
The trailing `/` matters: the adapter uses push/pop ranges. Without it, a single
range name selects start/end ranges and does not match this instrumentation.
See NVIDIA's [NVTX filtering syntax](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html#nvtx-filtering).

For this test, no NVTX filter captures all three launches; `clumsy.tensor.add/`
also captures all three. `ncu.measured/` captures only the measured launch, and
`ncu.measured/clumsy.tensor.add` selects its nested Tensor operation. A nonexistent
range captures none. With `profiling` disabled, NVTX filters capture none even
though an unfiltered capture still sees all three kernels. The enabled report
retains both nested labels and their unsigned element-count payloads.

```sh
ncu --import target/profiling/ncu/measured.ncu-rep --page details
ncu-ui target/profiling/ncu/measured.ncu-rep
```

For an unfiltered report, `--print-summary per-nvtx` separates identical kernels
by their application ranges. Add `--section MemoryWorkloadAnalysis` to a capture
for memory details. NCU normally replays kernels, serializes launches, and flushes
caches between replay passes; its timings are not ordinary application latency
or a measurement of NVTX overhead. See NVIDIA's
[profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#reproducibility).

### Comparing optimized Rust kernels with ATen

First verify that the diagnostic image has the same executable code as the
optimized image under investigation. Source information is not proof of equivalent
code: see the [debug-label pitfall](cuda-debugging.md#4-verify-the-generated-information).
Freeze the runner and device images before rebuilding, and verify the identity
of the cubin the run loads. Reuse unchanged support-family images rather than
rebuilding the whole catalogue.

Match the effective input and output pointer alignment as well as shape and
strides. A prefix guard can shift an aligned allocation into a misaligned view;
using the same allocation does not preserve the alignment seen by the kernel.
For a production path that writes at the allocation base, make the guard prefix
a multiple of that allocation's alignment, or time the base-aligned output
separately. Keep deliberately shifted outputs as separate cases and record their
byte offsets. When investigating alignment sensitivity, move only the output
origin within one backing allocation and interleave the measurements; changing
allocations can also change cache behavior.

Take the reference from actual ATen calls on the same input bytes, made by a
program you can run under the profiler: for example a PyTorch script that loads
the saved inputs. Record the PyTorch build and the native libraries it loads.
For value-only max the reference is `at::amax_out`, not pair-valued `at::max`.

The [PyTorch parity corpus](https://github.com/Wireless4024/clumsy-tensor/blob/main/tools/pytorch-parity.md)
saves inputs and replays them on both sides, but it holds no full reduction of
4,096 elements. This focused Bash recipe captures F32 max at that size with two
commands of your own, which must read the same saved input bytes: set the
`CLUMSY` array to a command that launches the Clumsy kernel on the saved inputs,
such as a test binary or an example, and the `ATEN` array to the command that
makes the matching ATen call. Reserve the GPU externally and select its UUID
with `CUDA_VISIBLE_DEVICES`; run the captures serially. All paths below are
generated outputs, not files shipped in the repository.

```sh
: "${CLUMSY[0]:?set the command that launches the Clumsy kernel}"
: "${ATEN[0]:?set the command that makes the matching ATen call}"
: "${ATEN_LAUNCHES:?set how many matching launches that command makes}"
: "${CUDA_VISIBLE_DEVICES:?select the reserved GPU}"
export CUDA_VISIBLE_DEVICES
R=target/profiling/extrema-max-001 # Choose a new directory for each experiment.
mkdir -p "$(dirname "$R")"
mkdir "$R"
common=(--config-file off --target-processes all --replay-mode kernel
    --cache-control none --clock-control none
    --section InstructionStats --section LaunchStats --section Occupancy
    --section SourceCounters --section MemoryWorkloadAnalysis
    --section WarpStateStats --section SpeedOfLight)
ncu "${common[@]}" --kernel-name-base function \
    --kernel-name clumsy_extreme_max_v1_f32 --launch-count 1 \
    --import-source yes --export "$R/clumsy" \
    "${CLUMSY[@]}"
ncu "${common[@]}" --kernel-name-base function \
    --kernel-name 'regex:.*reduce_kernel.*' --launch-count "$ATEN_LAUNCHES" --export "$R/aten" \
    "${ATEN[@]}"
for side in clumsy aten; do
    ncu --import "$R/$side.ncu-rep" --page raw --csv > "$R/$side.csv"
    ncu --import "$R/$side.ncu-rep" --page source --print-source sass \
        --metrics inst_executed,thread_inst_executed_true --csv > "$R/$side-sass.csv"
done
ncu --import "$R/clumsy.ncu-rep" --page source --print-source cuda,sass \
    --metrics inst_executed,thread_inst_executed_true --csv > "$R/clumsy-source.csv"
```

A reference program can launch several kernels before the one under study, so
its first launch need not be the reduction you want. Match the workload and
launch geometry, not report order or a similar kernel name. Establish numerical
parity with the reference separately, under the unchanged criterion; a Clumsy
finite-output check alone is not reference parity.

Compare executed instruction mix, memory requests/sectors, spills, registers,
occupancy, cycles and stalls before another timing run. Registers alone do not
establish an occupancy bottleneck for a one-block workload. The `memory_l2_theoretical_*`
source counters are theoretical sectors, not measured DRAM traffic. Preserve the
same replay/cache settings and do not interpret one profiler duration as a paired
performance result. Uncontrolled clocks/caches remain a timing limitation.

The packaged ATen library may have no line information. In that case export
`--print-source sass` alone: requesting `cuda,sass` can return only a missing-lineinfo
warning. Correlate ATen's executed blocks with the version-matched C++ source
manually. For Clumsy, source-line attribution can overlap across inline frames;
do not sum those rows as independent work. Aggregate each SASS address once per
launch, retaining both warp instructions and predicated-on thread counts. Hardware
instruction totals and source-address totals can differ slightly; report them as
separate metrics rather than forcing equality.

#### Separating source choices from compiler stages

Trace the hot path through source, rustc/LLVM PTX and ptxas SASS before
attributing a performance gap to a compiler stage:

- Compare logical coordinate reconstruction with direct native thread indices.
  Division/remainder in PTX can become multi-instruction correction sequences;
  changing an adapter must preserve CPU coordinate semantics too.
- Check index width and the bounds that justify it. A U32 reference specialization
  may rely on partitioning oversized iterators; narrowing every index does not
  reproduce that contract.
- Compare selection operations in PTX before looking at SASS. A difference that
  already exists in PTX predates assembly, but does not identify the responsible
  Rust or LLVM optimization pass.
- Match launch bounds before interpreting register counts. Fewer registers can
  introduce spills, and a compile-only resource comparison is not a timing result.

A full PyTorch rebuild is unnecessary for a compiler-side comparison. Instantiate
just the profiled device template using the installed, version-matched ATen
headers. Obtain `ReduceMaxValuesKernel.cu` and the complete upstream license from
the exact revision of the PyTorch build you recorded; the donor files and notices
are listed in the [reduce attribution inventory](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/reduce/THIRD_PARTY_NOTICES.md).
Set `MAX_CU` to that source, `PYTORCH_LICENSE` to its license and `LIBTORCH` to the
installed torch/LibTorch directory. The following creates a compile-only fixture:

```sh
: "${MAX_CU:?set the version-matched ReduceMaxValuesKernel.cu}"
: "${PYTORCH_LICENSE:?set the matching complete upstream license}"
: "${LIBTORCH:?set the installed torch or LibTorch directory}"
C="$R/compiler-check"
mkdir "$C"
cp "$PYTORCH_LICENSE" "$C/LICENSE-PYTORCH"
python3 - "$MAX_CU" "$C/aten-max-f32.cu" <<'PY'
from pathlib import Path
import sys
source = Path(sys.argv[1]).read_text()
functor = source[source.index('template <typename acc_t>'):
                 source.index('template <typename scalar_t, typename acc_t = scalar_t>')]
Path(sys.argv[2]).write_text(
    '// MaxNanFunctor copied from the matched PyTorch donor; see LICENSE-PYTORCH.\n'
    '#include <ATen/NumericUtils.h>\n#include <ATen/native/cuda/Reduce.cuh>\n'
    'namespace at::native {\n' + functor +
    'using MaxF32 = ReduceOp<float, func_wrapper_t<float, MaxNanFunctor<float>>, '
    'uint32_t, float, 4, 4>;\n'
    'template __global__ void reduce_kernel<512, 1, MaxF32>(MaxF32);\n}\n')
PY
nvcc -std=c++20 -O3 -lineinfo --expt-relaxed-constexpr -arch=sm_89 \
    -I "$LIBTORCH/include" -I "$LIBTORCH/include/torch/csrc/api/include" \
    -ptx "$C/aten-max-f32.cu" -o "$C/aten-max-f32.ptx"
ptxas -O3 --generate-line-info -arch=sm_89 -v \
    "$C/aten-max-f32.ptx" -o "$C/aten-max-f32.cubin"
cuobjdump --dump-resource-usage "$C/aten-max-f32.cubin"
cuobjdump --dump-sass "$C/aten-max-f32.cubin" > "$C/aten-max-f32.sass"
```

Record the donor revision, included header installation, local destination and
modification (one explicit F32 instantiation instead of the host dtype dispatcher)
beside the fixture. Keep the copied license with it. Inspect the actual entry set:
the tested headers also instantiate CUB's unrelated `EmptyKernel`; that is not a
second extrema specialization. Do not reconstruct private kernel arguments to
turn this compile-only fixture into a substitute for an actual ATen run.

Compare the actual compiler/toolkit versions and PTX targets on both sides.
A locally rebuilt ATen fixture explains compiler stages; it does not reproduce
all build settings of an installed PyTorch binary or qualify its runtime.

## NVTX linkage

[NVTX3 is header-only](https://github.com/NVIDIA/NVTX#other-languages). A small
C translation unit (`clumsy-gpu-driver/src/profiling/nvtx.c`) defines
`NVTX_EXPORT_API` and includes `nvtx3/nvToolsExt.h`. The optional build compiles it
into a static archive with an ordinary C compiler, not a CUDA kernel compiler.
Rust's [`#[link(..., kind = "static")]`](https://doc.rust-lang.org/reference/items/external-blocks.html#the-link-attribute)
binds to the small `clumsy_nvtx_*` bridge. The bridge calls the official
NVTX3 API and builds event attributes in C; no versioned unions or raw NVTX
structs are duplicated in Rust, and cudarc is not used.
There is no `libnvToolsExt.so` deployment or `LD_LIBRARY_PATH` requirement for NVTX.
The CUDA driver's existing dynamic-loading policy is unchanged.

Headers are selected by `NVTX_INCLUDE_DIR`; otherwise, with `vendor-library`, from the managed vendor bundle; otherwise by the [SDK header search](../getting-started/environment.md#visibility-and-sdk-roots). There the first nonempty of `CUDA_HOME`, `CUDA_PATH`, `CUDA_ROOT` or `CUDA_TOOLKIT_ROOT_DIR` is used alone; with none set, the search starts at `/usr/local/cuda` and continues through the other usual CUDA roots. `NVTX_INCLUDE_DIR` must contain the `nvtx3` directory:

```sh
export NVTX_INCLUDE_DIR=/usr/local/cuda/include
```

Only `cuda,profiling` compiles this C source, in the driver crate. Missing
headers are a build error only with both features enabled; CPU, HIP and
fastrace-only configurations require no NVTX headers.

## Independent driver spans and markers

`clumsy_gpu_driver::profiling::range` preserves the existing nested host scope.
`mark` adds an instant; `Span::start` returns a local RAII process-range ID pair.
Spans can overlap and end in a different order, so they do not corrupt a thread's
push/pop stack when later async tasks interleave. Do not carry nested push/pop
scopes across an await. A span measures host elapsed time including suspension,
not GPU kernel time or completion; dropping it closes an annotation only.

```rust
use clumsy_gpu_driver::profiling::{self,Span};
profiling::range(c"submit",42,|| {
    let first=Span::start(c"request.first",1);
    let second=Span::start(c"request.second",2);
    profiling::mark(c"submitted",0);
    drop(first);
    drop(second);
});
```

The compiled example is [profiling.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-gpu-driver/examples/profiling.rs). Without the
profiling/backend feature pair these calls are no-ops (range still runs its
closure). Labels and payloads are not formatted or allocated by the annotation
API after provider initialization. CUDA and HIP providers coexist when both
features are enabled. The driver does not embed CUPTI/ROCprofiler collectors;
GPU metrics still come from the external tools and their hardware support.

## HIP / ROCTx

```sh
cargo build -p clumsy-tensor --bin tensor_api --release --features hip,clumsy-gpu-driver/profiling
rocprofv3 --runtime-trace --output-format csv -- target/release/tensor_api hip
```

The provider dynamically loads **`librocprofiler-sdk-roctx.so`**, including common
versioned sonames, from ROCM_HOME/ROCM_PATH/HIP_PATH, `/opt/rocm/lib`, or the ordinary
library search path. `CLUMSY_ROCTX_LIBRARY` selects an exact path without fallback.
It resolves `roctxRangePushA`, `roctxRangePop`, `roctxRangeStartA`, `roctxRangeStop`
and `roctxMarkA` once and retains the library for the process lifetime. This needs no AMD header build,
C shim, or startup link dependency. CUDA and ROCTx guards coexist in a combined
binary. ROCTx labels have no numeric payload.

If the library or a required symbol is unavailable, the first range prints one clear
diagnostic and subsequent ROCTx ranges are inactive; Tensor operations continue.
Install the matching `rocprofiler-sdk-roctx` runtime package or make its library
visible to the dynamic loader. There is no fallback to legacy `libroctx64`.
`rocprofv3` is needed for native collection; ordinary execution and fastrace event
timing do not require it.
See AMD's [ROCTx integration](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-rocprofiler-sdk-roctx.html)
and [runtime tracing](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-rocprofv3.html).
`--runtime-trace` includes host markers, HIP calls, memory operations and kernel
activity; `--hip-trace` alone does not establish a GPU execution timeline.

### Enable AMD hardware counters

On RDNA3/RDNA4, `auto` power mode can gate performance-monitoring clocks, so
`rocprofv3` can trace executing kernels while returning zero hardware counters.
ROCTx annotations and the `profiling` feature do not enable those clocks.
AMD documents `profile_standard` (`STABLE_STD`) as the
[PMC profiling prerequisite](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-rocprofv3.html#setting-gpu-performance-level-for-pmc-profiling).
For a short capture at the highest clock levels, use `profile_peak`; the Linux
driver documents both as [profiling modes that disable clock and power gating](https://docs.kernel.org/gpu/amdgpu/thermal.html#power-dpm-force-performance-level).

Identify the physical AMD GPU first. DRM `cardN` is not a HIP ordinal, and card
numbering can change. This lists AMD DRM devices and their PCI paths:

```sh
for amd_device in /sys/class/drm/card[0-9]*/device; do
    test -r "$amd_device/vendor" || continue
    test "$(cat "$amd_device/vendor")" = 0x1002 || continue
    printf '%s -> %s\n' "$amd_device" "$(readlink -f "$amd_device")"
done
```

Set `AMD_DRM_CARD` to the selected `cardN`. The Bash example below profiles the
HIP application built above, using passwordless sudo only for the sysfs writes.
It defaults to `profile_peak`; set `AMD_PROFILE_MODE=profile_standard` for the
standard fixed-clock profile. Use the same physical GPU's
[shared lock](../getting-started/environment.md#queue-gpu-jobs-across-checkouts)
for the mode change, capture and restoration. The default lock below is for HIP
ordinal zero; set `CLUMSY_DEVICE_LOCK_PATH` when the workload uses another mapping.

```sh
(
    set -euo pipefail
    : "${AMD_DRM_CARD:?Set AMD_DRM_CARD to the AMD cardN used by the workload}"
    amd_device="/sys/class/drm/$AMD_DRM_CARD/device"
    test "$(cat "$amd_device/vendor")" = 0x1002
    amd_mode_file="$amd_device/power_dpm_force_performance_level"
    amd_profile_mode=${AMD_PROFILE_MODE:-profile_peak}
    test "$amd_profile_mode" = profile_peak || test "$amd_profile_mode" = profile_standard

    exec 9>"${CLUMSY_DEVICE_LOCK_PATH:-/tmp/clumsy-hip-0.lock}"
    flock 9
    amd_previous_mode=$(cat "$amd_mode_file")
    restore_amd_mode() {
        printf '%s\n' "$amd_previous_mode" | sudo -n tee "$amd_mode_file" >/dev/null
        test "$(cat "$amd_mode_file")" = "$amd_previous_mode"
        printf 'Restored AMD performance mode: %s\n' "$amd_previous_mode"
    }
    trap restore_amd_mode EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM

    printf '%s\n' "$amd_profile_mode" | sudo -n tee "$amd_mode_file" >/dev/null
    test "$(cat "$amd_mode_file")" = "$amd_profile_mode"
    CLUMSY_DEVICE_LOCK=off rocprofv3 --kernel-trace \
        --pmc SQ_INSTS_VALU SQ_INSTS_SALU --output-format csv \
        -- target/release/tensor_api hip
)
```

The outer shell owns the lock, so the child disables its own reservation.
`sudo tee` elevates the writer; `sudo echo ... > file` leaves the redirection in
the ordinary shell. A failed ordinary-user `test -w` does not establish that a
container cannot switch the mode. Verify the actual write and readback instead;
changing the file's permissions or running the profiler itself as root is not
needed solely for this switch.

Confirm nonzero instruction counts for a known executing kernel before using
stall metrics. An individual stall counter can legitimately be zero; an all-zero
capture is not evidence of zero work. Record the selected mode with each result.
Measure baseline and candidate in the same mode, and use warmed timings outside
the profiler for performance claims. Restore the saved mode after the capture
rather than assuming the original setting was `auto`.

## API and annotations

The same function is available through both `clumsy_tensor::profiling` and
`clumsy_kernels::profiling`:

```rust
use clumsy_tensor::{profiling, Result, Tensor};
use std::future::Future;

async fn annotated_add(lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
    let mut work = std::pin::pin!(lhs.add(rhs));
    std::future::poll_fn(|cx| profiling::range(c"model.block", lhs.numel() as u64,
        || work.as_mut().poll(cx))).await
}
```

The label is a NUL-terminated `CStr`; a `c"literal"` avoids string allocation and
formatting. NVTX records the unsigned 64-bit payload; ROCTx's push/pop API accepts only the
message. The label may be borrowed and need not be static. Without an enabled
native host provider, `range` simply invokes the closure. Fastrace uses separate
static function/entry labels and async-aware spans.

Built-in annotations cover the generated binary methods (`clumsy.tensor.add`,
`clumsy.tensor.sub`, and the other existing binary methods), generic
`clumsy.tensor.map_binary`, unary `clumsy.tensor.apply`, `clumsy.tensor.matmul`,
`clumsy.optim.adamw`, and `clumsy.tensor.to_device`. Binary payloads are the left
input's element count, not the broadcast output count. Transfer payloads are the
backing byte extent; a same-device call can reuse storage without copying. These
annotations do not expand any backend's supported operations: matmul and AdamW
still have their existing CPU/CUDA implementation limits.

The private guard keeps push/pop on the calling thread and closes on ordinary
return, `Result` errors, or Rust unwinding. It cannot escape the synchronous
closure. Returning a future does not annotate its subsequent polling; the example
above instead opens and closes a range around each poll, never across suspension.

Native ranges cover host execution/preparation/enqueue time. The annotation
itself never waits for GPU completion. With `profiling` alone, use the GPU activity
track for actual kernel/copy durations. Fastrace can also record CUDA/HIP device
event intervals without adding a launch wait. Existing allocation access guards
remain necessary and unchanged.

NVTX initializes on first use and becomes inactive without a collecting tool.
Enabled instrumentation is not a zero-overhead promise; warmed static-label ranges
avoid Rust allocator calls, while the collector can still incur work and allocation.

## Fastrace host spans and GPU durations

The optional `fastrace` feature connects Tensor operations, kernel submission,
NN/model execution and inference traces. The application owns the reporter.
`clumsy_tensor::block_on` provides a traced synchronous entrypoint; live async
applications can manage their own root spans. Async instrumentation sets and
restores the local parent on every poll, so local, non-`Send` model futures
remain supported. Do not retain a `set_local_parent` or thread-stack span guard
across an `.await`; use the Tensor entrypoint or wrap a future with
`fastrace::future::FutureExt::in_span`.

### Try the bounded trace client

Source: [trace_probe.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/trace_probe.rs).
The example performs 16 add/neg rounds, checks the exact result, and prints
separate host and GPU summaries with collection accounting. It needs no model,
tracing daemon, HTTP endpoint or network exporter:

```sh
CLUMSY_DEVICE=cpu cargo run --locked -p clumsy-tensor --no-default-features \
  --features fastrace,fast-cpu-compile --example trace_probe
```

`fast-cpu-compile` is convenient for exploring the instrumentation; omit it when
measuring normal CPU performance. The example's dev dependency enables the
fastrace collector. For a CUDA run after the documented
[native setup](../backends/cuda.md), select the backend and matching built-in
images:

```sh
CLUMSY_DEVICE='cuda(0)' cargo run --locked -p clumsy-tensor --no-default-features \
  --features cuda,built-in,fastrace --example trace_probe
```

For HIP, follow the [image and host build setup](../backends/hip.md), select
`hip,built-in,fastrace` and set `CLUMSY_DEVICE='hip(0)'`. Native library/device
availability and compatible operation images remain prerequisites.

For WGPU, select the [adapter and its shared lock](../getting-started/environment.md#share-a-vulkan-card-with-cuda-or-hip-tests)
and point `CLUMSY_KERNEL_BUNDLE` at a [SPIR-V store](../backends/spirv.md) with
`unary` and `binary`. Use a fresh filename:

```sh
CLUMSY_DEVICE_LOCK=wait CLUMSY_AUTO_TRANSFER=0 \
  CLUMSY_TRACE_FILE=./wgpu.jsonl cargo run --locked -p clumsy-tensor \
  --no-default-features --features wgpu,fastrace --example trace_probe
```

For individual raw span records, the smaller
[tensor_api.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/bin/tensor_api.rs)
binary installs `ConsoleReporter` when built with tracing:

```sh
cargo run --locked -p clumsy-tensor --no-default-features \
  --features fastrace,fastrace/enable,fast-cpu-compile --bin tensor_api -- cpu
```

Downstream executables likewise enable `fastrace/enable` on their direct,
workspace-inherited fastrace dependency. Enabling only a Clumsy library's
`fastrace` feature does not force collection into every consumer.

### Use the synchronous Tensor entrypoint

`clumsy_tensor::block_on(future)` runs the same local runtime as
`clumsy_runtime::block_on` and returns `F::Output` unchanged, including an error
result. It accepts borrowed and non-`Send` futures, with no `'static` bound.
Without the Tensor `fastrace` feature it delegates directly to that runtime.

With `fastrace`, the wrapper creates a span named `clumsy_tensor::block_on`.
An existing local parent becomes its parent, including that parent's decision
not to sample; otherwise the wrapper creates its own root. Parent context is
installed only during each poll. After runtime task cancellation and owned-I/O
teardown, it reaps **ready** GPU intervals and attempts a collector flush. This
cleanup also runs during panic unwinding without replacing the original panic.
A returned Tensor or device owner remains alive during that final probe.
The flush waits until the trace is written, except in a process that a launcher
seated as a [member of a gang](../runtime/gangs.md#what-a-set-of-files-does-not-tell),
which waits thirty seconds at most so that a directory that does not answer
cannot hold its job. In any other process, normal cleanup keeps
`fastrace::flush`'s panic behavior; the unwind path protects an
already-propagating panic.

The application must still install its reporter once and enable the fastrace
collector. The wrapper does not replace an existing reporter or read
`CLUMSY_TRACE_FILE`; the trace client explicitly calls `TraceProbe::from_env`
before installing its reporter. There is no need for a manual root or final
flush around a top-level Tensor `block_on` call. If the call attaches to a
still-live outer root, that root remains the caller's responsibility: close it
and flush afterward to deliver its collection.

Use this automatic root for bounded work. Fastrace retains an active trace until
its root finishes, so a never-ending service loop can accumulate records before
they reach the bounded probe or file reporter. Services should use the runtime
entrypoints with separate request or batch roots, as inference does.

The automatic CUDA/HIP probe never waits for pending GPU durations. A live returned
owner can therefore retain intervals for later collection. For a complete finite
CUDA/HIP report, explicitly drain inside the async block, while its devices and
runtime are alive. [WGPU](#wgpu-passes) uses queue completion instead:

```rust,ignore
let result = clumsy_tensor::block_on(async {
    let result = workload(&device).await;
    clumsy_tensor::profiling::drain_gpu().await;
    result
});
```

Retaining the result before draining also covers an error result. Close timing
guards and finish native capture first. The drain inspects all registered streams
on the current thread and has no timeout; it can wait on unrelated work or a
capturing stream. Putting it inside the future also lets detached local tasks
keep running until the drain ends. Those are explicit choices rather than extra
waits added by the convenience wrapper.

`block_on` occupies its calling thread. Inside an async executor, continue to
await `clumsy_runtime::nested(...)` and use async-aware spans plus the probe,
drain and flush APIs at the application's boundaries. The Tensor wrapper does
not replace that cooperative embedding path. See the
[runtime guide](../runtime/index.md) for entrypoint and shutdown contracts.

### Stream raw records to JSON Lines

The trace client and tracing-enabled inference binary read `CLUMSY_TRACE_FILE`.
Set it to a fresh file in an existing directory to stream one JSON object per
reported span. For a small, model-free recording:

```sh
CLUMSY_TRACE_FILE=./trace.jsonl CLUMSY_DEVICE=cpu \
  cargo run --locked -p clumsy-tensor --no-default-features \
  --features fastrace,fast-cpu-compile --example trace_probe
```

For inference, the environment variable alone enables tracing and file output;
`--trace-summary` additionally prints aggregate tables when the server stops.
Add `--trace` only when console span records are also useful:

```sh
CLUMSY_TRACE_FILE=./qwen-trace.jsonl \
  cargo run --locked --release -p clumsy-inference --features fastrace -- \
  --trace-summary serve Qwen/Qwen3.5-0.8B --device cpu \
  --max-seq-len 1024 --prefill-chunk-size 32
```

Files are created exclusively: an existing destination, empty value or missing
parent directory fails startup. Choose a new filename for the next run.
An inference binary built without `fastrace` rejects this variable explicitly.
No `--trace-file` option is needed, and ordinary libraries do not consult the
environment implicitly.

For an application-owned reporter, use
`TraceProbe::from_env(max_groups) -> std::io::Result<Self>`, then install a clone
with `fastrace::set_reporter`. An absent variable leaves file output disabled.
`TraceProbe::new(max_groups)` remains free of environment and file I/O; use
`probe.with_json_file(path)` for an explicit path instead. File output composes
with `probe.reporter(ConsoleReporter)` or another reporter.

The file receives **every record delivered to this reporter**, including records
whose summary groups are full or whose GPU duration is missing. It stores all
`SpanRecord` fields:

| JSON field | Representation |
| --- | --- |
| `trace_id` | 32-digit lowercase hexadecimal string |
| `span_id`, `parent_id` | 16-digit lowercase hexadecimal strings |
| `begin_time_unix_ns`, `duration_ns` | Original numeric host timestamp and span duration |
| `name` | Span name |
| `properties` | Ordered `[key, value]` pairs, preserving duplicate keys |
| `events` | Objects with `name`, `timestamp_unix_ns` and the same property-pair representation |
| `links` | Objects with `trace_id`, `span_id` and `sampled` |

For example, inspect recorded names and properties with `jq`, or select GPU
completions while keeping device properties separate from the host lifetime:

```sh
jq -c '{name, trace_id, span_id, duration_ns, properties}' ./trace.jsonl
jq -c 'select(.name == "gpu.completion") |
  {host_ns: .duration_ns,
   gpu: [.properties[] | select(.[0] | startswith("gpu."))]}' ./trace.jsonl
```

`gpu.elapsed_ns` remains a string-valued property containing a decimal duration;
the top-level `duration_ns` measures the host span. Convert a selected elapsed
value with `tonumber` when calculating device totals. Keeping `properties` as a
list avoids silently discarding duplicate keys.

The collector writes and flushes each delivered batch on its own thread. There
is no additional async queue, whole-trace history or fsync; a slow destination
can delay reporting. The first write/flush error stops file output and prints
one diagnostic to stderr. Aggregation and any wrapped reporter continue.
`file_status()` retains the path, fully flushed `records_written`, the entire
first failing batch as `records_affected`, later `records_skipped`, and the
error. An affected batch may be partly present in the file. `file_enabled()`
is true only while the sink is healthy. Inference includes the file counters
when `--trace-summary` is selected.

For a finite GPU recording, close submission guards, finish capture, await
`drain_gpu()` while its runtime and device are alive, finish the root, then call
`fastrace::flush()` before inspecting the file or snapshot. Finishing the root
before the drain also works. The Tensor wrapper handles its own span and final
flush; place any explicitly requested drain inside its async block. A crash can
lose buffered or undelivered records
and leave an incomplete final JSON line. Sampling, fastrace collector limits
and native event-pool drops can omit records before this reporter sees them;
raw export does not recover those losses. The exporter preserves arbitrary
application properties and log events without redaction, so inspect them before
sharing a trace. Clumsy's runtime storage spans omit file paths and contents.

### Inspect a recorded loading phase

Use the [offline trace inspector](https://github.com/Wireless4024/clumsy-tensor/blob/main/tools/inspect-trace.py)
to find where a read or upload first appears in a captured phase. It needs
Python 3, not a GPU, model, or running inference server. From the checkout root:

```sh
python3 tools/inspect-trace.py ./trace.jsonl
# Compare the same uniquely named phase in two captures, with separate time origins.
python3 tools/inspect-trace.py --phase placement.acquire_group ./trace.jsonl ./control.jsonl
```

The default phase is the sole recorded root. If a name is ambiguous, select
`--phase TRACE_ID/SPAN_ID` from the reported choices. The reader holds one file
in memory and follows parent IDs, even when a child's host span ends after the
phase. The timeline shows recorded group acquisition or preparation, the first
`storage.read` or `storage.read_exact` by host start, and the first H2D ticket
and native copy spans. That order does not prove a particular read supplied
a particular upload. Ticket and native byte totals are **separate views** of
copies; do not add them. Either view can be absent. The fraction beside each
total shows how many observed records had a successful, usable measurement.

For rolling weights, select the `placement.lookahead` span for the step of
interest (`placement.current_cluster_index` identifies the executing cluster).
Its `lookahead.poll` events mark polls of the next load; its `placement.compute_poll`
children time host polls of current-cluster execution, including lease finish.
Compute's own GPU operations are not reparented into the load. The reader shows
how much of a wait those host polls cover, not which kernels ran on the GPU.
The report checks for a gap between the recorded loading poll
markers inside the first read. If a nested metadata check contains the gap,
the reader uses that check's own worker job; otherwise it starts with the first
observed metadata check. The [worker markers](../runtime/file-io.md#storage-tracing)
separate queueing, worker execution, time waiting for the runtime to collect the
result, and caller observation. With both sets of markers the report splits
the poll gap itself; without phase poll markers it can still time the worker
handoff. Metadata becoming ready does not mean the payload was read. Older
captures without worker markers cannot distinguish readiness from a late poll.
Likewise, summed GPU event durations cannot establish copy/compute overlap.

### Read host time and device time separately

| Measurement | Meaning |
| --- | --- |
| Ordinary fastrace span duration | Inclusive host lifetime, including preparation, enqueueing and any ordinary suspension/waits |
| `gpu.completion` span duration | Host time from enqueue to observing/reaping the completion; observation may be delayed |
| `gpu.elapsed_ns` property | Native GPU event or WGPU pass timestamp interval, converted to nanoseconds |

GPU events surround the actual CUDA/HIP submission, after module loading,
planning and argument preparation. They cover typed kernels, supported native
cuBLASLt/hipBLASLt calls and graph replay. An event interval can still include
stream scheduling gaps and contention; nanosecond units do not imply
nanosecond precision or isolated kernel execution time. Device clocks are not
calibrated onto the host wall-clock timeline.

Completion records include `gpu.backend`, `gpu.device`, `gpu.owner`,
`gpu.stream`, `gpu.kind`, `gpu.operation` and `gpu.status`. Owner and stream IDs
are process-local identities, so separate execution owners on one physical GPU
do not merge accidentally. A successful sample carries `gpu.status=completed`
and numeric `gpu.elapsed_ns`. A failed submission or timing operation uses
`gpu.status=error` with `gpu.error` and omits the elapsed value; zero is not an
error substitute. Failures before an interval can be created appear in native
collection counters.

Host scopes cover the existing binary/unary Tensor operations, matmul, AdamW,
transfers, data fill/copy, RNG and backend launch functions. First-use
compilation/module loading can appear in the host launch span. CUDA/HIP copy
submissions also produce event durations, as described below.

Nested host rows overlap, and independent GPU streams may overlap. Do not add
host totals to GPU totals or treat summed GPU intervals as end-to-end wall time.
Use native tools above for a GPU activity timeline, hardware counters and memory
transfer analysis. The example validates reporting, not kernel performance.

### WGPU passes

`wgpu.prepare`, `wgpu.allocate`, `wgpu.encode`, `wgpu.submit`, `wgpu.stage`,
`wgpu.write`, `wgpu.read` and `wgpu.synchronize` are host spans. To break down
`wgpu.prepare` in the [raw trace](#stream-raw-records-to-json-lines), group its
children by the parent's `wgpu.entry` shader name:

- `wgpu.validate` rebases the argument packet and checks the resource views.
- `wgpu.packet_buffer` looks up the final packet bytes. `wgpu.packet=reuse`
  means an existing read-only buffer matched; `wgpu.packet=create` includes
  creating and initializing a new one.
- `wgpu.bind_group` builds the binding entries and creates the bind group with the pipeline's layout.

The parent also includes pipeline lookup or compilation, error scopes and any
tuning. Don't add the child durations to the parent. Internal dispatches such as
unaligned copies also record packet and bind-group spans.

On a sampled trace, a device with [pass timestamps](../backends/wgpu.md#prepared-kernel-timing)
also emits `gpu.completion` for ordinary kernel dispatches, keyed by shader
entry, adapter ordinal, owner and queue. Each sampled dispatch needs its own
pass, so measure the benefit of shared passes with tracing off. To collect only
host spans while keeping shared passes, hold `profiling::suppress_gpu()` during
each synchronous poll of the work, never across an `.await`. Without
timestamps (including `features=none`) only host spans are recorded. Transfers,
tuning trials and explicit `time(n)` calls do not generate additional pass samples.

Await a device synchronization or readback before flushing a live trace. WGPU
resolves up to 1,024 sampled passes per queue between completion boundaries;
additional dispatches run untimed until the next boundary. `wgpu.trace.resolve` is
the host work to schedule this readback, not a wait per kernel. `wgpu.write` and
runtime teardown drain earlier passes. `wgpu.stage` records fresh uploads that
share the next submission instead. `probe_gpu()`, `drain_gpu()` and
their event counters cover CUDA/HIP streams, not WGPU callbacks. Use the same
`TraceProbe` summaries and JSONL records for all three.

### Storage I/O and GPU copies

The same feature reaches the owned file runtime and NN loading paths. Runtime
spans are `storage.open`, `storage.metadata`, `storage.duplicate`,
`storage.read`, `storage.write`, `storage.flush` and `storage.read_exact`.
Archive inventory, source reads, materialization and placement acquisition add
parent spans so a model load can be followed down to its storage waits.

These file spans carry **`io.scope=caller_wait`**. Their time includes local
admission, worker queueing, staging, copies and completion observation. They do
not measure physical disk service or worker execution separately. `io.backend`
is `io_uring`, `worker`, or `std`; even an io_uring runtime uses workers for open,
metadata and descriptor duplication. Explicit `StdFile` is synchronous. Byte
transfers add `io.direction`, `io.offset` and `io.requested_bytes`; observed
completion adds `io.completed_bytes`. Paths, model contents and buffer addresses
are not recorded by these runtime spans.

For work dispatched to the blocking pool, use the child
[`runtime.blocking_job` events](../runtime/file-io.md#storage-tracing) to
distinguish a worker that was still busy from a finished job the runtime had
not yet collected.

`io.status` records the caller outcome:

- `completed`: the logical operation returned success. Writes and flush still
  make no durability promise; `storage.flush` carries `io.durable=false`, and
  the owned adapter's flush remains a no-op.
- `error`: the operation returned an error, with `io.error_kind` on runtime file
  spans. Exact reads can report a partial completed-byte count while still
  failing, including after a generation check.
- `cancelled`: a started caller future was dropped without receiving its result.
  This says nothing about rollback or physical completion. The unchanged
  io_uring/worker operation table retains submitted buffers and permits until
  its existing completion contract is satisfied. A never-polled future emits
  no runtime I/O span.

An exact `ReadRequest` produces one logical `storage.read_exact` span across
short reads, interruption retries and the worker's 1 MiB chunks. Generation
metadata checks can appear as children; individual retry chunks do not create
additional `storage.read` rows. Caller-initiated individual reads and writes
retain their own spans. Host summaries aggregate those lifetimes by name,
including errors and cancellations; inspect raw console or JSON Lines
properties when the outcome or backend matters.

GPU copy records use `gpu.kind=transfer`, `gpu.operation=copy.h2d|copy.d2h`,
`gpu.direction` and `gpu.bytes`. They bracket actual CUDA/HIP copies in owned
transfer slots, pinned-host uploads and the driver's borrowed/raw upload and
readback paths. Zero-byte copies add no event pair. A logical device-to-device
copy through staging appears as its actual D2H and H2D legs; it is not presented
as one native peer-copy command.

Owned transfer tickets additionally carry a `gpu.transfer.wait` host span from
instrumentation of the returned ticket after submission through result observation or cleanup, with
`io.scope=caller_wait`. Its `io.status` describes the waiter, and
`io.cleanup=none|drained|retained` describes the existing completion proof.
Dropping a pending ticket can therefore emit `io.status=cancelled` while its
independent GPU copy record later reports completed DMA. Cleanup time belongs
to the host wait; tracing does not change the existing drain or uncertain-
completion retention behavior. A blocking owner finishes DMA before returning
its event-free ticket, so that ticket's host wait completes immediately; the
enclosing Tensor span and GPU event interval describe the earlier work.
See [file I/O](../runtime/file-io.md#storage-tracing)
and [GPU completion](../runtime/completion.md) for ownership contracts.

### Profile and checkpoint operations

Profile and checkpoint spans expose the surrounding host work alongside any
archive reads and Tensor transfers. The phase boundaries are:

| Span | Work included |
| --- | --- |
| `inference.profile.resolve` | Read optional preferences, parse them and apply environment/CLI precedence |
| `inference.profile.save` | Initialize missing files or explicitly replace preferences after successful admission |
| `model.load_path` | Resolve a local path and load the model, including file-open failures and native metadata validation |
| `model.checkpoint.load` | `from_checkpoint`: validate native metadata and load the model from an already open archive |
| `model.load` | Construct the model from the resolved configuration and weights |
| `model.checkpoint.save` | Attach typed construction metadata and save current state |
| `checkpoint.save` | Snapshot state, serialize it and perform the existing file write |
| `model.checkpoint.export` | Attach construction metadata and export immutable inference weights |
| `placement.export` | Shared bounded export, including source reads, shard writes and index publication |
| `placement.from_profile` | Validate allocation settings and bind compute selectors to execution owners |

The inference profile phases are separate bounded roots; they do not keep a
trace open for the lifetime of the server. Library checkpoint/placement spans
inherit the caller's context. For native checkpoints, metadata errors occur in
`model.load_path` or `model.checkpoint.load`, before its `model.load` child exists.

These are inclusive host lifetimes, so outer and inner durations overlap. Profile
persistence and checkpoint writers retain their existing synchronous filesystem
behavior; the spans do not convert those writes to runtime I/O or add durability
guarantees. No model paths, saved JSON or tensor contents are added as properties.
See [saved profiles](../inference/serving.md#saved-model-profiles) and
[native checkpoints](../models/transformers.md#self-describing-native-checkpoints).

### FP8 host operations

`clumsy_tensor::nn::matmul_fp8` covers explicit FP8 matmul, including rejected
policies. Its shared row/group/block encoder appears as
`clumsy_tensor::quantized::quantize_fp8_grid` when encoding is needed. There is
one encoder span per call, not one per row or tile. Imported MXFP8 weights use
the existing `clumsy_tensor::nn::matmul` path with dense activations.

These spans measure host lifetimes. GPU event records provide native execution
intervals separately; adding host scopes does not qualify an FP8 backend or
change its numerical contract. See [scaled FP8](../tensors/scaled-fp8.md).

### Poll, drain, flush, then inspect

CUDA/HIP event pairs belong to their local stream. The collector's background thread
receives only completed, owned fastrace records; it never reads native handles,
Tensor owners or `Rc` state. Each stream retains at most **256 event pairs**.
Ready pairs are reused, and a full pool drops a timing sample and proceeds with
the application submission without waiting for room. New sampled submissions
and normal stream teardown reap ready samples. Inference also probes after
bounded traced operations. Explicit synchronization makes earlier work ready;
use the probe or drain APIs to collect it while keeping the stream alive.

Use the shared APIs through `clumsy_tensor::profiling`,
`clumsy_kernels::profiling`, or the driver:

- `probe_gpu()` queries ready intervals on the calling thread without waiting for
  GPU completion. It suits periodic sampling during a live workload.
- `drain_gpu().await` repeatedly probes and yields until that thread's closed
  intervals are reaped. Close submission guards and finish native graph capture
  first. It actively polls with no timeout; cancellation leaves events owned by
  their streams for later probing or teardown.
- `fastrace::flush()` delivers collected span records to the reporter. It does
  not query GPU events. For a complete finite report, await `drain_gpu()` while
  the runtime and device are alive, finish the root span, then flush.
- `TraceProbe::snapshot()` copies the summaries already received. It neither
  queries device events nor flushes the collector.

Completed child records can reach a reporter after their root finishes; the
bounded probe accepts those independently. A caller-owned live root still needs
to finish before its collection is delivered. The Tensor wrapper's final probe
is ready-only; use an explicit drain inside the workload when all submitted
device intervals are needed.

Both `trace_probe` and `tensor_api` use `clumsy_tensor::block_on` with an explicit
drain inside the future. Their final flush is supplied by the wrapper. For live
applications, keep periodic `probe_gpu()` calls and application-controlled roots;
the wrapper is for a synchronous entrypoint, not a replacement for those scopes.

`GpuTraceStats` reports current pending intervals and thread-lifetime counters
for completed intervals, dropped samples, timing errors and capture skips.
Check these alongside reported durations: a saturated collector is a partial
sample. Statistics exclude unsampled or explicitly suppressed work. Tracing
never substitutes for the allocation guards and completion boundaries required
by the underlying operation.

### Bounded aggregation and timing exclusions

`TraceProbe::new(max_groups)` is a cloneable, application-owned reporter. It
aggregates host spans by name and GPU durations by backend/device/owner/stream,
kind and operation. Each row keeps count, total and maximum duration; mean is
total divided by count. It retains no raw traces or parent tree. The group limit
covers host and GPU rows together, and each identity field has a 256-byte limit.
Existing groups continue accumulating when capacity is full; new or oversized
groups increment drop counters. GPU error, missing-duration and malformed-value
counters remain distinct from capacity drops.

Install a clone for summaries alone, or use
`probe.reporter(fastrace::collector::ConsoleReporter)` to aggregate and forward
the original records. `snapshot()` is safe from another thread because it holds
only owned summary data; `probe_gpu()` and `drain_gpu()` must run on the GPU
owner's thread. Raw JSON Lines output is optional and independent of the summary
group limit; the probe does not install an HTTP listener or network exporter.
Inference exposes aggregation through
[`--trace-summary`](../inference/execution.md#logging-and-optional-tracing).

Native graph capture skips per-launch event injection and records a capture-skip
count; a replay can have its own event interval. Explicit `Prepared::time` and
autotuner measurement batches suppress extra GPU trace events so profiling
markers do not enter their measured intervals. Ordinary winner execution stays
traceable. For another synchronous measurement scope, retain
`profiling::suppress_gpu()` until submission finishes. That local guard must not
cross an `.await`, because it would also suppress unrelated tasks on the same
thread. Host spans can still be collected during those scopes.
