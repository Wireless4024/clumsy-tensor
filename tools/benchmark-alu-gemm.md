# Forward ALU GEMM: precision variants and native benchmarks

This guide describes the ALU benchmark harness and its numerical modes.
See [ALU GEMM architecture](../docs/src/kernels/alu-gemm.md) for the shared
worker and [cuBLASLt ALU](benchmark-cublaslt-alu.md) for a vendor comparison.
Install the selected GPU toolkit using the
[installation guide](../docs/src/getting-started/installation.md).

## Delivered interface

`clumsy-compute/src/nn/gemm/arithmetic.rs` separates storage, register operands,
accumulator, and output conversion. `alu.rs` supplies one shared 64x128x16 tile;
each 256-thread block gives each thread an 8x4 output fragment. The two lanes of
an arithmetic pair are adjacent output columns. K is traversed in ascending
order, without a horizontal pair reduction. Storage remains narrow in global
and shared memory. Operands are decoded once per loaded register fragment and
reused across the outer product. Accumulators are converted only on final store.

`clumsy-kernels/nn/src/matmul/alu.rs` exports the following concrete entry points
through `exports.rs`. Both input storage types and output storage have the same
type in the current `WideMatmulArgs<T>` ABI; this does not add mixed activation/weight
dtypes, separate output dtype, FP8 scaling, or quantization metadata.

| Symbol | A/B/C storage | Register accumulation |
| --- | --- | --- |
| `clumsy_matmul_f64_f64` | FP64 | FP64 FMA |
| `clumsy_matmul_f32_f32` | FP32 | FP32 FMA |
| `clumsy_matmul_bf16_f32` | BF16 | FP32 FMA |
| `clumsy_matmul_f16_f32` | FP16 | FP32 FMA |
| `clumsy_matmul_f16_f16` | FP16 | Two independent FP16 FMA lanes |
| `clumsy_matmul_f8e4m3fn_f32` | E4M3FN | FP32 FMA |
| `clumsy_matmul_f8e4m3fn_f16` | E4M3FN | Two independent FP16 FMA lanes |
| `clumsy_matmul_f8e5m2_f32` | E5M2 | FP32 FMA |
| `clumsy_matmul_f8e5m2_f16` | E5M2 | Two independent FP16 FMA lanes |

The existing `Gemm` flags select typed kernels through `AluMatmulKernel`:

```rust
use clumsy_compute::{F16, nn::Gemm};
use clumsy_kernels_nn::matmul::alu::AluMatmulKernel;

let operation=Gemm {
    reduced_precision:false,
    reduced_accumulator_precision:true,
};
let kernel=F16::alu_kernel(operation).unwrap();
// kernel is the typed clumsy_matmul_f16_f16 export.
```

With `reduced_accumulator_precision=false`, FP16/FP8 retain FP32 accumulators.
With true they round each FMA to FP16. BF16, FP32 and FP64 ignore that flag.
For FP32, `reduced_precision=true` permits TF32. The ALU selector retains
full FP32 when that path is used; the native MMA selector chooses TF32 only
when supported. See the [MMA benchmark guide](benchmark-mma-gemm.md).

F32 and F64 use one fused multiply-add recurrence. Tiles and parallel
reductions are performance choices and need not agree bitwise.
`operation::linalg::gemm` selects the explicit precision policy; ordinary
`Tensor::matmul` also accepts the supported dense narrow storage types.
First-order gradients follow the [dense backward contract](dense-gemm-backward.md).
CPU exports execute the shared staged worker for admitted layouts and the
ordered scalar reference for other layouts. The example commands target
CUDA SM89 and AMD gfx1201 wave32; other targets need their own execution checks.

Dense, contiguous, unbatched inputs use the shared tile, including masked M/N/K
edges. FP64 and FP16 with FP32 accumulation also stage dense transposed B when the
output covers at least 64 rows and 128 columns. BF16/F32, F16/F16 and both raw FP8
formats with F32/F16 accumulation provide dedicated entries with the same
threshold and an added `_bt` suffix. Separate `_bt_small` entries cover BF16,
both F16 accumulation modes, and both raw FP8 formats on smaller BT outputs,
with an 8x16x16 tile, 32 threads and four outputs per thread. Small-tile scratch
is 1,024 bytes for BF16/F16 or 640 bytes for FP8. F16/F32 wide BT retains
`clumsy_matmul_f16_f32` without a suffix. The harness resolves each
name together with its own tile, block and shared-memory plan. NN retains the
original names. Other noncontiguous layouts, batches and broadcasts
use the ordered reference inside the same entry.
Empty K writes zero without reading inputs.
Production Rust launch planning rejects a device/function limit that would shrink
the required cooperative block. Wide tiles require 256 threads and use the
existing four-blocks-per-physical-compute-unit grid cap. Small tiles require
32 threads and default to the full logical grid, bounded by device limits.
Both workers stride over tiles when given a smaller grid.

Automatic selection uses the [packed small-tile policy](../docs/src/features/clumsy-kernels.md#packed-small-bt-policy)
and, for F16/F16 wide BT, the [packed wide work budget](../docs/src/features/clumsy-kernels.md#packed-wide-f16f16-policy)
after native MMA declines. This direct-entry harness also qualifies legal
underfilled, tiny and scalar-copy tiles; it does not reproduce those performance
gates or probe optional symbols. A missing requested symbol is a harness error.

For the wide and ordinary entries, the standalone C++ harness below instead
caps its grid at four blocks per driver-reported multiprocessor
(`props.multiProcessorCount`). These caps can
differ on RDNA WGP-mode devices. Check the printed grid against the production
plan before treating a benchmark as a comparison with matched launch geometry.

Ordinary eager GPU Tensor FP64 matmul probes this typed tile after the optional
vendor route. A missing optional entry or unsupported resource geometry keeps
the reference fallback. Capture, batching and unsupported layouts retain their
existing route; input ownership, transfers and backward behavior are unchanged.

On targets without native half arithmetic, the explicit half-accumulator route
retains the existing Full/Approx half-FMA policy; Full uses software emulation.
It does not silently become an FP32 accumulator. FP8 output uses the existing
finite-saturating conversion. Half accumulation can overflow before final output
conversion; this is visible in the mode-specific tests.

## Build, validate, time

Run from the checkout root. Start independent CUDA/HIP builds concurrently;
serialize measurements that use the same GPU.

```bash
mkdir -p target/alu-gemm
cargo test --release -p clumsy-compute --test narrow --test cast_api --test gemm_components --test gemm_policy
cargo test --release -p clumsy-kernels-nn --features std,alloc --test alu_gemm --test alu_small --test matmul
cargo xtask cuda --family nn --sm 89 --ptx 8.8 --release --line-info &
alu_cuda_pid=$!
cargo xtask amdgpu --family nn --gfx gfx1201 --wave 32 &
alu_hip_pid=$!
alu_cuda_status=0
alu_hip_status=0
wait "$alu_cuda_pid" || alu_cuda_status=$?
wait "$alu_hip_pid" || alu_hip_status=$?
if [ "$alu_cuda_status" -ne 0 ] || [ "$alu_hip_status" -ne 0 ]; then
    exit 1
fi
nvcc -std=c++17 -O3 tools/benchmark-alu-gemm.cpp -lcuda -o target/alu-gemm/bench-cuda
hipcc -std=c++17 -O3 -DGPU_BENCH_HIP tools/benchmark-alu-gemm.cpp -o target/alu-gemm/bench-hip
```

The C++ harness loads the native cubin/HSACO directly through CUDA/HIP module
launch APIs. It does not call Tensor dispatch or vendor BLAS. The 104-byte
`WideMatmulArgs<T>` descriptor is one by-value kernel argument.

```bash
target/alu-gemm/bench-cuda target/kernels/nn/sm_89-ptx88/release-line-info/nn.cubin all
target/alu-gemm/bench-hip target/kernels/images/nn.gfx1201.hsaco all

target/alu-gemm/bench-cuda target/kernels/nn/sm_89-ptx88/release-line-info/nn.cubin all 1024 1024 1024 0 9 10
target/alu-gemm/bench-hip target/kernels/images/nn.gfx1201.hsaco all 1024 1024 1024 0 9 10
```

Arguments: `IMAGE MODE|all [M N K [DEVICE [SAMPLES [LAUNCHES]]]]`. Mode names are
the symbol suffixes in the interface table above, such as `f32_f32`. Omit dimensions to run the correctness suite. Set a
single mode to isolate one kernel. `all` selects the nine ordinary modes.
`legacy_fragment`, `legacy_direct` and
`reference_f32` select existing F32 comparison exports; legacy tiled variants
require their original aligned, contiguous dimensions.

## Measurement method

Run correctness checks before timing a mode. Compare identical values, storage
layouts, precision policy and problem dimensions. Keep GPU measurements serial
and record the selected device, libraries and compiler settings with your run.

Use unprofiled GPU-event timings for elapsed-time comparisons. Profilers help
explain instructions, shared-memory traffic, registers and stalls; replayed
launch times are not benchmark scores. Include masked edges, strided views and
empty contractions in correctness checks even when timing dense full tiles.

Rebuild the benchmark harness and device image together after changing the
argument ABI or dynamic shared-memory requirements. See
[profiling](../docs/src/development/profiling.md) for compiler and native inspection.
