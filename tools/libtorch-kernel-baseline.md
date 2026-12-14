# Native LibTorch kernel baselines

`tools/libtorch-kernel-baseline` is the single entrypoint for building the native adapter, collecting actual ATen references, and comparing saved runs later. No Python process is used. The C++ adapter calls ATen operations with preallocated outputs for F32/F64 arity, sum, copy, fill and indexing recipes; ATen owns tensor storage, dispatch and CUDA launch configuration. There is no private-kernel argument reconstruction.

## Coverage and requirements

- Linux/CUDA, with an existing CUDA-enabled LibTorch distribution or installed `torch` package, matching CUDA headers/runtime, a compatible C++20 compiler, and the repository's Rust toolchain.
- The persisted suite's 48 forward arity families: F32/F64, contiguous, transpose, stride-2-with-offset and row broadcast. Identical workloads shared by multiple Clumsy exports are collected once; every source export's output is checked. The representative 4Ki/1Mi matrix has 940 Clumsy cases and 768 ATen workloads.
- Full, row and column F32/F64 sums use `sum-v1`, with saved numeric parameter `axis=-1,1,0` respectively. Full sums output a scalar; axis sums keep the reduced dimension. `torch-sum-out-v1` invokes `at::sum_out` on the exact saved view in its input dtype, without materializing a contiguous copy or timing output allocation. Sum uses the predeclared parity budget from `tools/pytorch-parity.md`: F32 `1e-4/1e-5`, F64 `1e-11/1e-12` (`atol/rtol`).
- Data copy uses `copy-v1` for F32/F64 contiguous, transpose, stride-2-with-offset and row-broadcast sources. `torch-copy-out-v1` invokes `output.copy_(input)` into separate preallocated contiguous storage, with no dtype conversion and bit-exact comparison. The timed device operation may be a native device copy rather than a kernel.
- Data fill uses `fill-v1` for contiguous F32/F64 output and no input buffers. The saved numeric parameter `value=1.25` feeds `torch-fill-out-v1` (`output.fill_(value)`); output allocation is outside timing and comparison is bit-exact. Timing requires no host input workspace. Other scalar values and dtypes are not qualified by this representative matrix.
- Indexing reads use `index_select-v1`/`gather-v1`, F32/F64 source values and I64 indices. The saved source/index backings, views and numeric `axis` feed `torch-index-select-out-v1`/`torch-gather-out-v1` (`at::index_select_out`/`at::gather_out`) with preallocated outputs and bit-exact comparison. The focused 48-case matrix covers both axes, 4Ki/1Mi outputs, contiguous/transpose/stride-2 sources and repeated valid contiguous indices. Clumsy timing excludes its separate Tensor validation/readback; this is a kernel-level, not end-to-end API, comparison. Invalid/sentinel indices and updates are outside the read matrix.
- Scatter uses `scatter-v1` and `torch-scatter-out-v1` (`at::scatter_out(output, base, axis, indices, source)`). Both timed operations produce the complete separate output on every invocation, including untouched base values: ATen copies the base, whereas Clumsy can fuse winner selection with output production. Source and indices share a shape with half the base's selected-axis extent (at least one); unique rotated destinations leave untouched base values. The 24-case 4Ki/1Mi F32/F64 matrix covers both axes and contiguous/transpose/stride-2 source and base views, with bit-exact comparison on saved I64 indices. Duplicate overwrite is not an ATen parity oracle for Clumsy's deterministic last-source-position-wins contract; existing CPU/CUDA Tensor tests check that separately. Additive updates, sentinels and checked-API validation/readback are outside this baseline.
- Additive indexing uses `scatter_add-v1`/`index_add-v1` and `torch-scatter-add-out-v1`/`torch-index-add-out-v1`, invoking native `at::scatter_add_out`/`at::index_add_out` with alpha=1 for index-add. Saved F32/F64 source/base views use half the base's selected-axis extent; contiguous I64 indices select unique rotated destinations. Scatter-add indices match the source shape; index-add indices are a source-axis-length vector. The 48-case two-operation matrix covers both axes, 4Ki/1Mi outputs and contiguous/transpose/stride-2 layouts. Both timed paths include the base copy and produce a complete separate output. Bit-exact qualification applies to these unique-destination fixtures, not repeated-destination accumulation. CUDA F32/F64 scatter-add may use native atomic updates after the base copy; both passes are timed. CPU/CUDA Tensor tests separately check exact, order-independent duplicate scatter-add sums and source-order cancellation for index-add. Tolerances are unchanged.
- Softmax forward uses `softmax-v1` for contiguous two-dimensional F32/F64 logits, with recorded `axis=1` and output shape equal to the input shape. `torch-softmax-out-v1` invokes `at::_softmax_out(output, input, 1, false)` without dtype promotion or timed allocation. Its existing parity budgets are F32 `atol=1e-7, rtol=1e-5` and F64 `atol=rtol=1e-12`. `--columns` selects the row width; the saved finite domain is [-8,8]. Noncontiguous Tensor densification and backward are not part of this kernel baseline.
- Backward, derivative, other-dtype and remaining non-arity exports stay pending in `inventory.jsonl`. Active compiled policies and representative scalar parameters are recorded, not an exhaustive parameter grid.
- Collection requires a Clumsy correctness run made with `--export-assets`. It checks the saved backing hashes and preserves exact shapes, element strides and offsets.
- Offline `compare` requires only the built Rust executable and saved records: no GPU, LibTorch loading, or Python. Existing version-1 Python-produced baseline directories are also readable.

## Native suite boundary

The C++ bridge owns the suite, not just individual tensor calls:

```text
suite_candidate(saved case metadata, mode)
    -> recipe/input bindings, validated layouts, per-case buffer requirements
Rust: hash/deduplicate candidates, apply reuse/budget, allocate one reusable arena
run_suite(selected candidates, arena, input/output callbacks)
    -> C++ executes all selected shapes/layouts and returns each completed result
Rust callbacks: load verified bytes; save output assets and JSONL
```

`suite_candidate()` does not open a GPU and retains no pointers to Rust's source metadata. It decides which recipe/dtype is supported, which saved assets feed each tensor, the output extent, and the required host/device payload. Unsupported source cases remain explicit. Rust transports generic descriptors; it does not select `lhs`/`rhs`, convert dtype names into ATen types, construct tensors, or dispatch operations.

`run_suite()` is one synchronous native call for the selected cases. C++ owns tensor/stream/graph lifetimes, the serial case loop, a bit-comparison diagnostic, warmup/capture/priming, samples and summary statistics. Rust allocates a host byte arena sized for the largest selected case and a reusable timing-sample buffer, not buffers for every shape at once. Input-loading and result-saving callbacks occur between cases, outside timed regions. Rust qualifies all source outputs against the actual native output using their saved numerical budgets. Results are flushed per case; I/O/native errors stop the suite, and incomplete runs cannot qualify as complete baselines.

Candidates use the exact cases already exported by Clumsy. The bridge does not silently generate different random inputs or add unrecorded shapes. A suite can contain many operations, sizes and layouts; extending the Clumsy source suite remains separate from adding the corresponding native recipe.

The ABI is version 3 (`libtorch_baseline_api_v3`), including per-input/output dtypes and named numeric parameters; saved records remain schema version 1. New manifests carry bridge-defined `recipes`, `suite_engine` and `host_workspace_bytes`. Offline comparison reads the saved recipe bindings instead of a Rust operation registry. Its frozen `add-v1` fallback exists only to read older files without that metadata. The bridge remains collection-only dynamically loaded, so offline comparison still requires no LibTorch installation.

## Build once

From the repository root:

```sh
LIBTORCH=/absolute/path/to/libtorch tools/libtorch-kernel-baseline build
```

`LIBTORCH` must contain `include/` and `lib/`. A Python environment's `site-packages/torch` directory works without invoking Python. `CUDA_HOME` defaults to `/usr/local/cuda`; `CXX` can select the compiler. `CUDART_LIBRARY` can select the exact CUDA runtime shared library. Otherwise the build uses the adjacent packaged CUDA 13 runtime when present, then `$CUDA_HOME/lib64/libcudart.so`.

The bridge is built at `target/libtorch-kernel-baseline/libtorch-baseline.so`, with library paths for the selected installation. The Rust CLI is built with `cargo build --locked`; no dependency installation is performed. Rebuild if the library installation moves or changes. A Rust-only `cargo build --locked -p clumsy-tensor-benchmark --bin libtorch-kernel-baseline` is sufficient on an offline comparison machine.

## Collect and compare

Use new directories for every run. Reserve the GPU and run these jobs serially; the tool does not reserve it automatically. This small example creates fresh Clumsy inputs and separate correctness/timing runs:

```sh
R=/absolute/path/to/new-results
cargo build --locked -p clumsy-tensor-benchmark --bin clumsy-tensor-benchmark --features cuda

target/debug/clumsy-tensor-benchmark run \
  --backend cuda --mode correctness --all-forward --sizes 4Ki,1Mi --seed 44 --export-assets \
  --output "$R/clumsy-correctness"
tools/libtorch-kernel-baseline collect "$R/clumsy-correctness" \
  --backend cuda --mode correctness --output "$R/libtorch-correctness"

# Inspect correctness first. Failed cases never receive qualified timing ratios.
target/debug/clumsy-tensor-benchmark run \
  --backend cuda --mode timing --all-forward --sizes 4Ki,1Mi --seed 44 \
  --output "$R/clumsy-timing"
tools/libtorch-kernel-baseline collect "$R/clumsy-correctness" \
  --backend cuda --mode timing --output "$R/libtorch-timing"
```

Compare now or later, using only those saved directories:

```sh
tools/libtorch-kernel-baseline compare \
  --timing "$R/clumsy-timing" --correctness "$R/clumsy-correctness" \
  --baseline "$R/libtorch-timing" --baseline "$R/libtorch-correctness" \
  --output "$R/comparison"
```

The comparison writes `run.json` and `comparisons.jsonl`. A qualified row contains `clumsy_median_us`, `pytorch_median_us` and `pytorch_over_clumsy`. The historical `pytorch_*` field names identify the ATen reference, including this native producer. A ratio above 1 means Clumsy took less device time.

Collection inherits warmup, repetitions and sample count from the source suite manifest. `--warmup`, `--repetitions` and `--samples` override them. `--ordinal` selects the CUDA device. `--max-allocation-bytes` records over-budget payloads as `blocked` rather than changing their size; allocator and graph overhead are extra.

### Reuse without retiming

```sh
tools/libtorch-kernel-baseline collect "$R/clumsy-correctness" \
  --backend cuda --mode timing --reuse "$R/libtorch-timing" \
  --output "$R/libtorch-new-timing"
```

Repeat `--reuse` for multiple prior directories. Matching reference identity, workload and mode are skipped; timing reuse also requires the same graph batch size. Reused measurements are referenced in the new manifest, not copied into new timing rows. Supply the original baseline directories as well as any newly collected rows when comparing. Duplicate successful measurements of the same reference/workload/mode are rejected rather than silently choosing one.

## Saved format and qualification

Each collection directory contains:

```text
run.json              # Version, execution/reference identity, protocol, source and reuse provenance.
inventory.jsonl       # Source export inventory and recipe mapping.
timings.jsonl         # Timing mode: workload/layout/input identity and raw samples plus median/min/max.
# or:
correctness.jsonl     # Correctness mode: actual reference output hash and all source comparisons.
assets/<sha256>.bin   # Correctness mode: full raw output bytes.
```

Keep `run.json` with its JSONL and assets, not just the timing file. The format remains `schema_version: 1`, `kind: "pytorch-kernel-baseline"`, with `producer: "libtorch-cpp"`. Workload IDs use the existing compact sorted-JSON hash of recipe, input/output dtypes, input layouts/backing hashes, output shape, parameters and numerical contract, including any saved tolerance. Legacy add identities remain unchanged. Execution provenance includes actual loaded native-library hashes, native configuration, device and runtime information; the manifest separately identifies the tool and bridge binaries.

Timing is `cuda_graph_device_time`: warmup, capture a serial batch of the selected ATen out operation, one priming replay, then CUDA-event samples divided by repetitions. Events use blocking synchronization. Allocation, tensor preparation, input upload and output readback are outside the measured interval. This is device timing, not C++ API/host launch overhead, end-to-end application latency, or the earlier paired ABBA experiment.

Exact arithmetic, copies/selection, rounding, square/cube, affine/FMA and comparisons require exact output bits. Inexact functions require finite outputs and `abs(actual-reference) <= atol + rtol*abs(reference)` for every element, using the fixed budgets from `pytorch-parity.md`: arity F32 `atol=1e-6`, `rtol=1e-5`; F64 `atol=1e-12`, `rtol=1e-12`. Sums and softmax use the operation-specific budgets listed above. Comparisons use U8 0/1 outputs directly, not a timed float conversion. Budgets are recorded before collection, not fitted to observed errors. `source_comparisons` includes every Clumsy member of each deduplicated workload, with mismatch counts, bit diagnostics and maximum errors. A failed source comparison makes correctness collection exit nonzero even though reference generation succeeded.

Reference caveats are explicit in `reference_recipe`: FMA uses `addcmul` with alpha=1, whose CUDA primitive is fused; affine uses that same primitive with preallocated device scalar multiplier/addend. Where converts integer masks to bool during setup, outside timing. NormCDF uses the actual composite `special_ndtr` API, not an invented erfc kernel; its ratio is an API-composition comparison, not single-kernel parity. GELU selects ATen's matching full/tanh formula from the recorded variant. Unsupported configurations remain explicit rather than silently selecting another formula.

A comparison ratio requires:

1. Matching Clumsy execution identity and a passed correctness row with the timing row's validation key.
2. Both reference timing and reference correctness for the exact workload under one reference execution identity.
3. Matching backend and device name, timing method and graph batch size.
4. Passing the saved numerical contract and finite positive medians: identical full-output SHA256 for exact recipes, or an elementwise finite mixed-error check for tanh/erf.

Missing qualification produces `unqualified`; violating the saved output contract produces `parity_failed`. These make comparison exit nonzero. Incomplete runs and duplicate successful baseline keys are rejected. Exact comparison retains the historical recorded-hash gate; mixed-error comparison reads hash-verified source and reference output assets and repeats the collection check for each timed source case. Collection verifies input/source assets and writes actual reference output bytes. Device matching is backend/name only, not a claim that Clumsy attests the same physical GPU UUID or driver. Warmup and sample counts are saved but are not additional comparison gates.

## Current limits

The adapter targets the Linux/CUDA operations and dtypes listed above. It uses
native LibTorch without Python or `libtorch_python`; installed libraries may
bring their own runtime dependencies. HIP execution and other recipes/dtypes
remain outside this baseline. Compare matching saved workloads before drawing
performance conclusions.
