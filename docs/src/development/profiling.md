# Profiling

Profile the layer responsible for the cost: native device tools for GPU work,
software timers for host overhead, and I/O tools for file service. A host span
does not by itself prove GPU completion.

For where to optimize and how to interpret a comparison, start with
[CUDA kernel optimization](cuda-optimization.md) or
[AMDGPU kernel optimization](amdgpu-optimization.md). This chapter owns the
profiling setup and capture recipes.

Start with the [bounded trace client](#try-the-bounded-trace-client) or
[open a saved recording in Perfetto](#open-a-trace-in-perfetto). Select
`fastrace` on Tensor, NN or Transformer to trace operations and the layers they
call. Add `cuda` or `hip` for sampled GPU event durations. These are host
features; they do not instrument device code.

`clumsy-gpu-driver/profiling` enables the driver's `fastrace`. It does not
enable Tensor or model spans upstream. The driver uses its dynamically loaded
[CUDA and HIP event ABI](https://github.com/Wireless4024/clumsy-tensor/tree/main/clumsy-gpu-driver/src/sys/abi),
including in portable CUDA builds. No profiler is needed for event timing.
On Linux x86-64, add [an activity timeline](#record-gpu-activity) with
`CLUMSY_TRACE_GPU=activity` or also request [device counters](#read-device-counters)
with `CLUMSY_TRACE_GPU=counters`. Neither needs profiling SDK headers to build.
See [what recording costs](#measure-recording-overhead) before using it for timings.

The application enables `fastrace/enable`, installs a reporter and creates a
sampled parent span to collect traces. Library features add instrumentation
without installing a global reporter or forcing collection. Without an active
sampled parent, the driver inserts no timing events or correlation IDs.
Enabling tracing does not add a completion wait to ordinary launches or uploads;
their existing ownership and completion contracts still apply.

Application regions are defined only in fastrace. Clumsy emits no NVTX or
ROCTx ranges, so native range filters such as `ncu --nvtx-include` cannot
select those regions. Use kernel names or launch indices in external tools.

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
cargo build --locked -p clumsy-tensor --bin tensor_api --release --features cuda
nsys profile --trace=cuda --sample=none --cpuctxsw=none \
    --output=target/tensor-profile target/release/tensor_api cuda
```

The example accepts `cpu`, `cuda:N` or `hip:N` (also `cuda(N)` or `hip(N)`); bare GPU names mean
ordinal zero. It checks a Tensor add and reads the result back. Profile the built
executable, not the compilation.

## Nsight Compute kernel selection

Use Nsight Systems for the host/GPU timeline and copies; use Nsight Compute (`ncu`)
for selected kernels' hardware counters. For the `tensor_api` build above,
capture the first matching add launch:

```sh
mkdir -p target/profiling/ncu
ncu --config-file off --set basic --kernel-name 'regex:clumsy_add_f32' \
    --launch-count 1 --export target/profiling/ncu/measured target/release/tensor_api cuda
ncu --import target/profiling/ncu/measured.ncu-rep --page details
ncu-ui target/profiling/ncu/measured.ncu-rep
```

Use a new report name when repeating a capture. Add `--section MemoryWorkloadAnalysis`
for memory details. NCU normally replays kernels, serializes launches, and flushes
caches between replay passes; its timings are not ordinary application latency.
See NVIDIA's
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

## HIP / rocprofv3

```sh
cargo build --locked -p clumsy-tensor --bin tensor_api --release --features hip
rocprofv3 --runtime-trace --output-format csv -- target/release/tensor_api hip
```

Use AMD's [runtime tracing](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-rocprofv3.html)
for a device timeline. `--runtime-trace` includes HIP calls, memory operations and kernel
activity; `--hip-trace` alone does not establish a GPU execution timeline.

### Enable AMD hardware counters

On RDNA3/RDNA4, `auto` power mode can gate performance-monitoring clocks, so
`rocprofv3` can trace executing kernels while returning zero hardware counters.
Clumsy's `profiling` feature does not enable those clocks.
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

## Fastrace host spans and GPU durations

The optional `fastrace` feature connects Tensor operations, kernel submission,
NN/model execution and inference traces. The application owns the reporter.
`clumsy_tensor::block_on` provides a traced synchronous entrypoint; live async
applications can manage their own root spans. Async instrumentation sets and
restores the local parent on every poll, so local, non-`Send` model futures
remain supported. Do not retain a `set_local_parent` or thread-stack span guard
across an `.await`; use the Tensor entrypoint or wrap a future with
`fastrace::future::FutureExt::in_span`.

The operation span carries its own input size as a decimal property:

| Span | Property | Meaning |
| --- | --- | --- |
| `clumsy_tensor::tensor::add` and the other generated binary methods, `div_custom`, `map_binary` | `elements` | Left operand, before broadcasting |
| `clumsy_tensor::tensor::apply` | `elements` | Unary input |
| `clumsy_tensor::nn::matmul` and `clumsy_tensor::nn::gemm` | `elements` | Left operand |
| `clumsy_tensor::optim::apply` | `elements` | AdamW parameter |
| `clumsy_tensor::tensor::to_device` | `backing_bytes` | Full backing allocation, including for a view. A same-owner call copies no bytes. |

These properties describe the host request, not completed GPU work. For
actual copy sizes, use the separate [GPU records](#storage-io-and-gpu-copies).

The `tensor_api` binary groups its four-element example under
`clumsy.example.tensor_api` (`elements=4`). With `fastrace` and a fresh
`CLUMSY_TRACE_FILE`, the `smollm3_decode` example records `decode.step`
with zero-based `repetition` and `step`, and `pytorch_parity --bench`
records one `parity.sample` per timed batch with `case`, `device` and
zero-based `sample`. A parity sample is a separate root, not a local parent:
its operations must not inject per-dispatch timing events into the batch.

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

The trace client, tracing-enabled inference binary, and the two tracing-enabled
examples `smollm3_decode` and `pytorch_parity --bench` read `CLUMSY_TRACE_FILE`.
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

The [per-process gang files](../runtime/gangs.md#follow-a-job-across-its-processes)
use this same record format. The driver's `profiling::record` defines the
GPU record names and property keys for both CUDA and HIP. Use
`trace_id` and `parent_id` to find the submitting host span, not file order.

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

### Open a trace in Perfetto

Convert a [raw JSON Lines file](#stream-raw-records-to-json-lines) or the
whole [gang directory](../runtime/gangs.md#follow-a-job-across-its-processes).
No need to rerun the job, load a device or install a profiler SDK:

```sh
cargo run --locked -p clumsy-kernels --no-default-features \
  --features fastrace,fast-cpu-compile --bin clumsy-perfetto -- ./trace.jsonl ./trace.pftrace
# Or, for CLUMSY_GANG_SPANS=./spans:
target/debug/clumsy-perfetto ./spans ./job.pftrace
```

Give the output a new name in an existing directory. Conversion holds the
recording in memory and reads each `*.jsonl` file in the directory as one
process. Keep the original filenames to distinguish restarts. Missing members
or parents don't hide the other spans. A malformed line stops conversion with
its filename and line number; check for an interrupted write.

For a small live example, `trace_probe` can also write a finished `.pftrace`
directly. Both outputs are optional and use the same reporter:

```sh
CLUMSY_DEVICE=cpu CLUMSY_TRACE_PERFETTO=./run.pftrace CLUMSY_TRACE_FILE=./run.jsonl \
  cargo run --locked -p clumsy-tensor --no-default-features \
  --features fastrace,fast-cpu-compile --example trace_probe
```

1. Choose **Open trace file** at [ui.perfetto.dev](https://ui.perfetto.dev/)
   and select the `.pftrace`. Expand the group for a process and trace. Look
   for the `clumsy_tensor::block_on` slice and `readback` marker in the example.
2. Click a slice or marker to see its arguments. Events carry the owning span's
   ID. Perfetto replaces dots and brackets in argument names with underscores;
   colliding properties get a `property_` prefix with the pair index. For a gang,
   select `gang.announce` and follow the flows to work on that pass in each slot.
3. Drag across the **Host** tracks and time range of interest, or use **Ctrl+A**
   for the whole trace. Press **F** to zoom to the selection. Open **Slice
   Flamegraph** and choose **Duration**. Width measures inclusive lifetime,
   **including waits**, not sampled CPU time. Overlapping tracks can sum to
   more than wall time.

Host tracks are lanes, not threads. Only fully contained children with no
overlapping sibling on that lane nest. Other relationships use flow arrows
and trace, span, parent and link IDs. Unix timestamps do **not** synchronize
hosts. Trust IDs for causality, not apparent cross-host gaps. Where clocks put
the destination before the source, look at the IDs instead of a reversed arrow.

`gpu.completion` stays on the host timeline. Its `gpu.elapsed_ns` argument is
a duration, not a start time. Only [mapped activity](#record-gpu-activity)
places kernels and transfers on device/stream tracks. Unmapped records appear
as host observation markers. [Device counters](#read-device-counters) plot
values at sample starts; use the `gpu.counter` slices for the actual intervals,
not a held graph value across a gap. The `.gpu` index is optional: the JSON
lines already contain those endpoints and values.

In a finite application, enable collection and install one reporter as in
`trace_probe`. Use the original batches, not `probe.snapshot()` summaries:

```rust,ignore
use clumsy_tensor::profiling::{TraceProbe, fastrace, perfetto};

let probe = TraceProbe::new(128);
let (sink, capture) = perfetto::capture();
fastrace::set_reporter(probe.reporter(sink), fastrace::collector::Config::default());
// Run the workload, drain any device work and close the outermost root here.
let recording = capture.finish(); // flushes the collector
let mut bytes = Vec::new();
recording.write_to(&mut bytes)?; // no filesystem or environment lookup
// Or: recording.write_file("./run.pftrace")?;
```

Live capture retains every delivered span until `finish`, regardless of
summary capacity. For a service, stream JSONL and convert a finished recording
instead. Both formats include application properties; review before sharing.

### Inspect a recorded loading phase

Use the [offline trace inspector](https://github.com/Wireless4024/clumsy-tensor/blob/main/tools/inspect-trace.py)
to find where a read or upload first appears in a captured phase. It needs
Python 3, not a GPU, model, or running inference server. From the checkout root:

```sh
python3 tools/inspect-trace.py ./trace.jsonl
# Compare the same uniquely named phase in two captures, with separate time origins.
python3 tools/inspect-trace.py --phase placement.acquire_group ./trace.jsonl ./control.jsonl
```

The default phase is the sole application root, ignoring independent device
samples and their diagnostics. If a name is ambiguous, select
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
| `gpu.activity` properties `gpu.start_unix_ns`, `gpu.end_unix_ns` | Execution interval on this process's estimated Unix timeline; the host span times describe record delivery instead |

GPU events surround the actual CUDA/HIP submission, after module loading,
planning and argument preparation. They cover typed kernels, supported native
cuBLASLt/hipBLASLt calls and graph replay. An event interval can still include
stream scheduling gaps and contention; nanosecond units do not imply
nanosecond precision or isolated kernel execution time. An elapsed duration
alone cannot place GPU execution on the host timeline.

Completion records include `gpu.backend` (`CUDA` or `HIP`), `gpu.device`, `gpu.owner`,
`gpu.stream`, `gpu.kind`, `gpu.operation` and `gpu.status`. Owner and stream IDs
are process-local identities, so separate execution owners on one physical GPU
do not merge accidentally. A successful sample carries `gpu.status=completed`
and numeric `gpu.elapsed_ns`. A failed submission or timing operation uses
`gpu.status=error` with `gpu.error` and omits the elapsed value; zero is not an
error substitute. Failures before an interval can be created appear in native
collection counters.

Host scopes cover the existing binary/unary Tensor operations, matmul, AdamW,
transfers, data fill/copy, RNG and backend launch functions. First-use
compilation/module loading can appear in the host launch span. For a typed
kernel, the span named for the entry point sits inside that launch and parents
the `gpu.completion` record; `gpu.operation` carries the same entry name.
CUDA/HIP copy submissions also produce event durations, as described below.

Nested host rows overlap, and independent GPU streams may overlap. Do not add
host totals to GPU totals or treat summed GPU intervals as end-to-end wall time.
Use native tools above for per-kernel hardware counters and detailed memory analysis.

### Record GPU activity

Build the [trace client](#try-the-bounded-trace-client) with the same images
as for event timing, plus `clumsy-gpu-driver/profiling`. For example:

```sh
cargo build --locked -p clumsy-tensor --example trace_probe --no-default-features \
  --features cuda,built-in,fastrace,clumsy-gpu-driver/profiling
CLUMSY_DEVICE='cuda(0)' CLUMSY_TRACE_GPU=activity CLUMSY_TRACE_FILE=./activity.jsonl \
  target/debug/examples/trace_probe
jq -c 'select(.name == "gpu.activity") | {trace_id, parent_id, properties}' ./activity.jsonl
```

For HIP replace `cuda` with `hip` in the build and device selector. Use a
fresh file each time. Set `CLUMSY_TRACE_GPU=off` (the default) for the same
workload without a profiler subscription, provider buffers or sampling workers.
This switch does not install a reporter. It is read once at first native
driver use, including device discovery. Set it before starting the process;
in particular ROCprofiler must configure its tool before HIP initializes.
Activity collection is process-wide, even when a particular region is not
sampled. Do not combine it with another profiler or use it for clean timings.

On Linux x86-64 the loader looks for `libcupti.so.13` (CUPTI API 130301)
or `librocprofiler-sdk.so.1` (SDK 1.1.0). These are the
[checked record layouts](https://github.com/Wireless4024/clumsy-tensor/blob/main/tools/native-abi.md#checking-bindings-and-loaders),
not minimum versions. Look for `gpu.coverage` on the first sampled submission
per backend and ordinal: `gpu.activity=enabled` means the subscription started,
not that every operation produced a record. `missing`, `incompatible`, `busy`,
`denied`, `unsupported` or `error` leave ordinary event timing available.
Do not interpret absent measurements as zeros.

Read `gpu.activity` beside `gpu.completion`, not as another elapsed sample:

- Follow the trace and parent IDs to the submitting host span and its member,
  incarnation and pass. Use `gpu.backend` and `gpu.submission` **within one
  process file** to group the activities of a single enqueue, including graph
  replay. The provider's `gpu.correlation` need not be unique per activity.
  The parent may already have ended when the reporter receives the records.
- `gpu.device`, `gpu.owner`, `gpu.stream` and `gpu.operation` describe the
  submission. `cupti.device/context/stream` or `rocprofiler.agent/queue`
  identify execution; HIP memory copies give source and destination agents.
  `gpu.kind=kernel` gives `gpu.grid_threads` and `gpu.block_threads` as
  `x,y,z` thread counts, not block counts. `gpu.kind=transfer` gives the
  provider's `gpu.direction` and `gpu.bytes`. A HIP copy can actually run a
  kernel; use the completion record for its requested direction and extent.
- `gpu.start_ns` and `gpu.end_ns` are provider timestamps, not callback arrival
  times. Join `gpu.clock_id` to `gpu.clock` in this file. For each sample
  the driver brackets a provider clock read (`gpu.timestamp_ns`) with host
  `gpu.before_unix_ns` and `gpu.after_unix_ns`, keeping the narrowest of three
  valid brackets. `gpu.offset_ns` is zero for a reading inside the bracket
  (normally CUPTI), otherwise the signed host midpoint minus the reading.
  Add that offset to either endpoint to reproduce the inline Unix estimate.
  Failed calibration leaves only the raw interval. Half the bracket width
  measures probe uncertainty, **not** clock accuracy. Compare samples from
  the first submission, each drain and periodic probes during submission
  (once per second) to check for drift and clock steps. IDs link hosts;
  this does not synchronize them.
- The driver retains the last 8,192 submissions and up to 8,192 ready records
  per provider. CUPTI also has eight 512 KiB callback buffers and bounded
  queues for out-of-order correlations. `gpu.loss` reports process-wide
  deltas per provider: `gpu.dropped` for lost or invalid records, `gpu.errors`
  for failed collection operations and `gpu.unmatched` for CUDA activities
  evicted without a matching external ID. Once the 8,192-entry correlation
  table has evicted IDs, drains also count still-unmatched activities. Each
  counts once, even across drains. These can include unsampled work or
  records that match later, not just lost executions. Event-pool and reporter
  drops are separate. [Drain before flushing](#poll-drain-flush-then-inspect).

### Read device counters

Run the [same traced program](#record-gpu-activity) with `CLUMSY_TRACE_GPU=counters`.
This requests activity **and** samples, without replaying work or fencing the
application stream. Check `gpu.counters` on `gpu.coverage` for each device.
`enabled` means collection started, not that the workload was long enough to
yield a sample. Check for subsequent failures, including `overflow` and
`incomplete`. When available, `gpu.provider_error` is the provider's numeric
status. Missing symbols, unsupported metrics, another sampler or insufficient
permission can leave activity intact. No change of privileges is needed to
use the fallback.

Look for `gpu.counter` with `gpu.scope=device` in the same process file. Use
backend, ordinal and the mapped time interval to find overlapping work. Samples
have **no submission or kernel parent**: they include other streams and can
include other processes. Coverage gives `gpu.card`, the hex bytes of the CUDA
device UUID or HIP PCI address (NUL padded). On one host, processes sharing a
Linux network namespace elect a single sampler per backend and card using an
abstract socket. A second process reports `busy`, even if its ordinal differs.
Look in the owner's file; don't add the samples once for every member.

`gpu.active_cycles_pct` is `100 × active cycles / elapsed cycles`. Aggregate
whole, non-overlapping samples of **one device and metric pair** by summing each
cycle count first, not by averaging percentages. The fraction has common units,
but the hardware activity tests are **proxies**, not identical utilization or
occupancy metrics:

| Provider | Native values on each sample | Interval |
| --- | --- | --- |
| CUPTI | `gr__cycles_active.avg`, `gr__cycles_elapsed.avg`: GR active and elapsed system cycles | One-pass PM sampling with a 1 ms hardware trigger. Native interval timestamps use the CUPTI clock. |
| ROCprofiler-SDK | `GRBM_GUI_ACTIVE`, `GRBM_COUNT`: GUI active and total GRBM clocks, one instance each | Differences of consecutive device reads. Endpoints estimate each read by its midpoint on the SDK clock, not a hardware trigger time. |

The first sampled submission requests a worker for that card. Setup runs
asynchronously, so samples can miss the start of the workload. Neither
submissions nor `probe_gpu` wait for reads. The worker reads roughly every
10 ms; a delay can coarsen HIP samples or overflow CUPTI's 4 MiB
hardware buffer. A read returns at most 8,192 intervals. Invalid deltas,
including observed resets and zero elapsed cycles, increment `gpu.counter_gaps`
on `gpu.loss`; zero active cycles with a positive denominator really is 0%.
Neither scheduling nor the counters establish exclusive ownership of a device.

Drains request an extra read, with one queued request per worker. A drain
waits up to one second per backend; the last local owner allows up to one
second for final collection and teardown. A full queue or timeout reports
`gpu.counters=incomplete`; late samples might miss the reporter flush. If
the SDK fails to retire a session, `cleanup_failed` reports the failure and
the process keeps its lease until exit rather than risk a second sampler.

### Read GPU attachments

The gang and `TraceProbe` JSONL reporters create a dense binary index beside
each process file on the first native interval. Append `.gpu` to the complete
filename. No index is needed for event timing or for reading the inline JSON.
Each `gpu.activity` and `gpu.counter` has a `gpu.detail` property of the form
`v1:offset:112` (decimal bytes), or `unavailable` on failure. A pre-existing
attachment is never replaced. Rows follow delivery order, not execution order.
Ignore a missing, truncated, mismatched or unknown-version attachment.

All integers are unsigned little-endian. The 16-byte header is `CLMSYGPU`,
then two 32-bit words: version 1 and row size 112. Each row starts with
32-bit kind (1 kernel, 2 transfer, 3 sample), 32-bit provider (1 CUPTI,
2 ROCprofiler-SDK), 64-bit device ordinal, 128-bit trace ID and four 64-bit
values: span ID, clock ID (0 if absent), raw start and end ns. The remaining
48 bytes are:

- Activity: six 64-bit words. Submission, correlation, then CUDA device,
  context and stream, or HIP agent, queue, kernel and dispatch. HIP transfers
  instead use source agent, destination agent and a reserved zero. The final
  word for either transfer is bytes; unused words are zero.
- Sample: two IEEE 754 binary64 values, native active then elapsed cycles,
  followed by 32 reserved zero bytes.

For example, given a parsed JSON span and its file path, check a sample
without either SDK:

```python
import struct

def cycles(path, span):
    try:
        version, at, size = dict(span["properties"])["gpu.detail"].split(":")
        at = int(at)
        if (version, size) != ("v1", "112") or at < 16 or (at - 16) % 112:
            return None
        with open(str(path) + ".gpu", "rb") as f:
            if f.read(16) != struct.pack("<8sII", b"CLMSYGPU", 1, 112):
                return None
            f.seek(at)
            row = f.read(112)
        if (len(row) == 112 and struct.unpack_from("<I", row)[0] == 3
                and int.from_bytes(row[16:32], "little") == int(span["trace_id"], 16)
                and int.from_bytes(row[32:40], "little") == int(span["span_id"], 16)):
            return struct.unpack_from("<dd", row, 64)
    except (KeyError, OSError, ValueError, OverflowError):
        return None
```

### Follow a waiting member to its peer

Start at `gang.receive` in the [per-process files](../runtime/gangs.md#follow-a-job-across-its-processes).
Check `wait_ns` (peer and transport) versus `turn_ns` (local route). Follow
`(trace_id, parent_id)` up to the pass announcement or window, then down to
the peer's part of the **same** pass, including its slot and incarnation.
Use the peer's file for submission IDs, clock samples and attachment offsets.

For example, in a [two-member recording](https://github.com/Wireless4024/clumsy-tensor/blob/main/tools/native-abi.md#record-a-mixed-gang)
on one host, slot 0 waited 19.096 ms for four bytes in pass 17. Both
`completion.pass` spans pointed to the same `gang.announce`. In slot 1:

1. The first `completion_work` host call took 33 µs. Its `gpu.completion`
   and `gpu.activity` children both identified submission 65. The latter
   (`gpu.detail=v1:11216:112`) showed 20.815 ms on HIP queue 2.
2. Queue 3 ran a second kernel concurrently. Both ran during 18.741 ms
   of slot 0's `gang.receive`. Two device samples intersected that overlap;
   neither belonged to either kernel. The two readbacks ran as blit kernels
   before `gang.send`.
3. In pass 16 the roles were reversed: slot 1 waited 20.420 ms. Two CUDA
   kernels overlapped the receive for 19.250 ms, intersecting 20 samples.

These joins work from JSON alone. The time comparisons use a shared host
clock; across unsynchronized hosts compare local durations and follow IDs,
not the apparent intersection of timestamps.

### Measure recording overhead

Keep host tracing, GPU event timing and the reporter on even for `off`.
Change only `CLUMSY_TRACE_GPU` between jobs. The mixed gang above used
CUDA 0 (AD103, CUPTI API 130301) and HIP 0 (gfx1201, ROCprofiler-SDK 1.1.0)
on Linux x86-64. Both allowed counters as a non-root user without changing
policy. Holding both sampler leases instead gave `busy` on each card, all
208 activities and no samples. This was not a permission-denial test.

Each pass ran two single-thread kernels on separate streams per card, read
back one word from each and sent a word from the busier member. The cards
alternated 200,000 and 2,000,000 iterations. These are medians of 12 fresh
jobs per mode, running the same release executable in all six mode orders
twice. After two warm-up passes, slot 0 timed 24 passes through the agreement
that both had drained. Whole-job time includes launch, setup, warm-up, final
flush and exit, not Cargo. Host enqueue times are medians of each job's 48
timed `completion_work` host spans per card, then medians across jobs.

| Mode | 24 passes vs off | Whole job vs off | Host enqueue CUDA / HIP | JSON + attachments per job |
| --- | ---: | ---: | ---: | ---: |
| `off` | 685.56 ms | 902.77 ms | 9.24 / 8.08 µs | 213 kB |
| `activity` | 686.45 ms (+0.13%) | 920.31 ms (+1.94%) | 16.01 / 14.26 µs | 412 kB |
| `counters` | 528.21 ms (−22.95%) | 799.95 ms (−11.39%) | 13.35 / 14.51 µs | 854 kB |

**Recording changed the workload's timing.** Host submissions cost more,
but the long HIP kernels' median event duration fell from 35.91 to 20.83 ms
with counters. CUDA stayed near 21.9 ms. The shorter job is not evidence
that profiling speeds up training. Use `off` for clean comparisons.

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

GPU copy records use `gpu.kind=transfer`, `gpu.operation=copy.h2d|copy.d2h|copy.d2d`,
`gpu.direction` and `gpu.bytes`. They bracket actual CUDA/HIP copies in owned
transfer slots, pinned-host uploads, direct Linux device copies and the driver's
borrowed/raw upload and readback paths. Zero-byte copies add no event pair. A logical device-to-device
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

CUDA/HIP event pairs belong to their local stream. The fastrace reporter thread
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
  It also delivers activity already received from native callbacks.
- `drain_gpu().await` repeatedly probes and yields until that thread's closed
  intervals are reaped. Close submission guards and finish native graph capture
  first. It actively polls with no timeout; cancellation leaves events owned by
  their streams for later probing or teardown.
  In activity mode it also requests completed CUPTI records and reports
  available activity. This is not a fence for other streams or threads.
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
