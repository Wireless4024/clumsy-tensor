# Forward native MMA GEMM and cuBLASLt baseline

This CUDA harness compares explicit MMA tiles and arithmetic modes with eligible
cuBLASLt candidates. Tensor dispatch uses the configured custom/vendor policy:
full FP32 stays on ALU; reduced FP32 permits TF32 on eligible NVIDIA targets.
Automatic custom HIP selection retains full-FP32 ALU for FP32 inputs and uses
eligible native WMMA for BF16/FP16/FP8 storage with FP32 accumulation.

## API and arithmetic contract

```rust
let output = clumsy_tensor::operation::linalg::gemm(&lhs, &rhs, Gemm {
    reduced_precision: false,
    reduced_accumulator_precision: false,
}).await?;
```

| A/B/output storage | Accumulator policy | NVIDIA route when selected | Automatic custom HIP route |
| --- | --- | --- | --- |
| FP64 | FP64 | ALU | ALU |
| FP32, reduced_precision=false | FP32 | ALU | ALU |
| FP32, reduced_precision=true | FP32 | TF32 MMA when eligible, otherwise full-FP32 ALU | Full-FP32 ALU |
| BF16 | FP32; accumulator flag ignored | BF16 MMA when eligible | Native WMMA when eligible, otherwise ALU |
| FP16 | FP32 or FP16 | Corresponding native MMA | Native WMMA for eligible FP32 accumulation, otherwise corresponding ALU |
| E4M3FN | FP32 or FP16 | Corresponding native FP8 MMA | Native WMMA for eligible FP32 accumulation, otherwise corresponding ALU |
| E5M2 | FP32 or FP16 | Corresponding native FP8 MMA | Native WMMA for eligible FP32 accumulation, otherwise corresponding ALU |

Inputs and output share one storage type in the existing 104-byte `WideMatmulArgs<T>`
ABI. This is not mixed A/B storage, a separate output type, or an FP8 scaling API.
FP8 output uses the existing finite-saturating conversion. NVIDIA FP16-accumulator
MMA has native instruction semantics, not a promise to round each individual
scalar product/add exactly as the ordered ALU worker does. The CPU MMA implementation
checks mathematical mapping and storage conversion; it does not claim to model
native reduction order bitwise.

The Tensor binding preserves views, start offsets, strides, batch broadcasting
and empty contractions through `PreparedMatmul`. Complete aligned dense tiles use
MMA, and an M edge uses the `_m_tail` entry when the loaded image has it; N/K tails, other strides, batches and K=0 use ALU. Narrow modes require the same
device and reject capture. Ordinary `Tensor::matmul` also accepts dense
F16/BF16/FP8 with the default numerical policy; `operation::linalg::gemm` selects explicit
forward precision flags.

All existing dense storage modes have first-order backward. For Y=A@B, the
adjoints are G@transpose(B) and transpose(A)@G, reduced to the original batch
shapes. They use the actual saved storage values: widening an FP8 operand does
not recover the values that existed before its FP8 conversion. TF32 input rounding
and reduced-precision accumulator steps are forward execution policies, not
separate differentiable operations.

Each input selects BF16, F32 or F64 gradient storage through `with_grad_dtype`.
The narrow/configurable backward signatures use F32 products/reductions, or F64 when the primal
or requested input gradient is F64, before casting to the retained gradient.
Dense `with_grad()` defaults stay F32 (F64 for F64 primals); encoded-weight BF16
defaults are separate. Narrow/F32 outputs have F32 cotangents, and F64 outputs
have F64 cotangents. This logical-product contract is not a claim of bitwise
PyTorch backward parity under every forward precision setting.

Ordinary F32/F64 with matching cotangent types retain higher-order backward,
JVP and Taylor support. Narrow/configurable and alternate-cotangent rules
are first-order and reject those higher-order requests. `no_grad` accepts
tracked inputs and produces untracked outputs without changing forward policy.
Backward currently widens saved operands and uses full-precision GEMM; dedicated
narrow backward scheduling and temporary-memory optimization can follow.
See the [dense backward contract](dense-gemm-backward.md) for current limits.

Custom TF32 uses the [image's rounding policy](../docs/src/kernels/alu-gemm.md#native-mma-policy-and-launch-tuning). Vendor TF32 keeps its native
conversion and reduction schedule. A reduced-precision request is permission
to use TF32; unsupported routes can retain full F32. No separate RNA GEMM
exports or prepacking passes select a reference rounding schedule.

### Implementation owners

- `clumsy-compute/src/mma.rs` and `mma/narrow.rs`: typed atoms, fragment mapping,
  native instructions, shared matrix loads, output conversion and CPU oracle.
- `clumsy-compute/src/nn/gemm/mma.rs`: one full-tile native outer worker,
  storage-aware layouts, asynchronous copy stages and physical grid loop.
- `clumsy-kernels/nn/src/matmul/mma.rs`: concrete exports, typed selection and plans.
- `clumsy-tensor/src/nn/dense.rs`: forward binding, guarded native enqueue and ALU fallback.

Native NVIDIA atoms require SM80 for TF32/FP16/BF16 and SM89 for FP8.
Portable software atoms exist for other targets, where a CUDA image exports only
the Compact tile of the explicit low-level entries. Their availability does not
enable automatic native-MMA selection.
Host selection checks device eligibility and otherwise uses ALU.

This gives the shared policy/argument/selection surface without freezing a
universal ALU/MMA inner-loop trait. Future large-number arithmetic can keep its
Memory-backed scratch contract while native arithmetic uses its own fragments.

## Tile, grid and dynamic shared memory

The native NVIDIA variants use four warps, 128 threads and three copy stages.

| MmaTile | CTA M×N | K for TF32 | K for FP16/BF16 | K for FP8 | Dynamic shared |
| --- | --- | ---: | ---: | ---: | ---: |
| Compact | 64×64 | 16 | 32 | 64 | 24 KiB |
| Wide | 64×128 | 16 | 32 | 64 | 36 KiB |
| Large | 128×128 | 16 | 32 | 64 | 48 KiB |
| Deep | 64×128 | 32 | 64 | 128 | 72 KiB |

The default prefers Wide when it fits, with Compact for compatible narrower
shapes. Large and Deep remain explicit tuning choices.

`MmaLaunch { workgroup_count: 0 }` caps the default grid at four workgroups per
compute unit. A positive count requests that exact grid. A workgroup processes
additional logical tiles through its grid loop. The count does not affect the
compiled workgroup shape, MMA atom or scratch requirement. Extra workgroups
have no logical tile to process.

For explicit tuning:

```rust
use clumsy_compute::{F16, nn::Gemm};
use clumsy_kernels::nn::matmul::mma::{MmaMatmulKernel, MmaTile, MmaLaunch};

let tile = MmaTile::Deep;
let kernel = F16::mma_kernel(Gemm::default(), tile).unwrap();
let work = MmaLaunch { workgroup_count: 152 };

// On CudaDevice, opt in before planning/launching a >48 KiB entry.
device.set_max_dynamic_shared_bytes(
    &clumsy_kernels::NN, &kernel, tile.shared_bytes::<F16>(),
)?;
// args must describe valid full tiles and live device buffers.
unsafe { device.launch(&clumsy_kernels::NN, &kernel, &args, &work)?; }
```

The worker receives caller-owned `Memory` scratch. Allocation derives from the
same geometry as the worker. Deep needs a supported 72 KiB dynamic allocation
and runtime opt-in.

## Measurement method

- Record the device, architecture, compiler and library versions for each run.
- Keep measurements serial, without concurrent GPU jobs or unreported
  clock/cache changes.
- GPU-event timing: three initial warmups, a pilot, about 100 ms of settling,
  seven samples of ten launches, median and interquartile values.
- Timing excludes host preparation, allocation and compilation. Both paths
  overwrite the output with alpha=1/beta=0 semantics.
- cuBLASLt gets the identical input allocations, physical B layout and output
  dtype; 32 MiB workspace budget, 64 requested heuristic candidates. Eligible
  candidates are checked, timed, and the fastest is selected.
- Split-K candidates are excluded. FP16/BF16/TF32 candidates must advertise
  the requested input format, HMMA operation and accumulator precision.
- The validation corpus is bounded dyadic data. Small cases check every result;
  large timing cases check corners plus 128 deterministic positions and output
  guards before/after measurement. This isolates indexing/storage correctness;
  it is not an exhaustive accuracy claim for arbitrary values.

B is logically K×N. `BT=1` means its physical storage is N×K, contiguous in K,
used directly through a transpose view. No preprocessing transpose is included
or hidden. `BT=0` is ordinary row-major K×N. Both layouts are measured separately.

### cuBLASLt FP8 metadata exception

The harness has a narrow compatibility exception for cuBLASLt version
`130600` and raw numerical flags `0x201`. Exact FP8 descriptors, FP32 compute,
FP16 C, E4M3 D, unit tensorwide scales and FAST_ACCUM=1 remain required.
Those metadata flags alone do not establish a tensor-instruction baseline;
inspect the selected native ISA when relying on this exception.

E5M2×E5M2 and FP8/FP16-accumulator modes have no matching cuBLASLt baseline
in this harness. It does not substitute a different dtype or accumulator.
FP8 row-major B also lacks a matching TN comparison route.

## Build and run

Build and run from the checkout root. Independent backend builds can run
concurrently; serialize measurements that use the same GPU:

```bash
mkdir -p target/mma-gemm
cargo xtask cuda --family nn --sm 89 --ptx 8.8 --release --line-info
nvcc -std=c++17 -O3 tools/benchmark-mma-gemm.cpp -lcublasLt -lcuda -o target/mma-gemm/bench-cuda

target/mma-gemm/bench-cuda target/kernels/nn/sm_89-ptx88/release-line-info/nn.cubin all 2048 2048 2048 -1 1 0 1 7 10
target/mma-gemm/bench-cuda target/kernels/nn/sm_89-ptx88/release-line-info/nn.cubin all 2048 2048 2048 1 0 0 1 7 10
```

CLI:
`IMAGE MODE|all M N K [TILE [BT [GRID [VENDOR [SAMPLES [LAUNCHES [PROFILE]]]]]]]`.

- TILE: -1=all;0=Compact;1=Wide;2=Large;3=Deep.
- BT:1=contiguous-K physical N×K;0=row-major K×N.
- GRID:0=default;positive=exact physical blocks.
- VENDOR:0/1. Set VENDOR=0 and SAMPLES=0 for native validation only;
  VENDOR=1 still times heuristic candidates even when SAMPLES=0.
- PROFILE:0=off;1=mark native timing;2=mark vendor timing.
- This harness uses the numerical-format flags present in the installed
  CUDA 13.3/cuBLASLt 13.6 headers.

Example Nsight invocation:

```bash
ncu --target-processes all --profile-from-start off --launch-count 1 --set full \
  --clock-control none --cache-control none --force-overwrite \
  --export target/mma-gemm/ncu-f16 \
  target/mma-gemm/bench-cuda target/kernels/nn/sm_89-ptx88/release-line-info/nn.cubin \
  f16_f32 2048 2048 2048 1 1 0 0 1 1 1
```

## Primary references

- [NVIDIA PTX ISA: matrix multiply and conversion instructions](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html).
- [cuBLASLt supported types, compute modes and numerical flags](https://docs.nvidia.com/cuda/cublas/index.html).
- [CUTLASS SM89 native FP8 atom implementations](https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/arch/mma_sm89.h).
- [Ada shared-memory limits and dynamic opt-in](https://docs.nvidia.com/cuda/ada-tuning-guide/index.html).
