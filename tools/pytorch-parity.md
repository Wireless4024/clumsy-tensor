# Standalone PyTorch forward parity

Generate inputs and expected outputs with PyTorch, then replay the same `.npy`
inputs through Clumsy's public tensor operations. This is a standalone tool,
not a `cargo test` suite. Python is needed only to generate the corpus; the Rust
runner consumes the saved files without importing Python or PyTorch.

## Run

Use an existing Python environment with NumPy and PyTorch, including PyTorch's
explicit `torch.backends.fp32_precision` API. For GPU references it needs CUDA.
No Python packages are installed by these tools.

Sources: [corpus generator](generate-pytorch-parity.py) and
[Rust replay runner](../clumsy-nn/examples/pytorch_parity.rs).

```sh
python tools/generate-pytorch-parity.py --device cuda --dtype f32
cargo run -p clumsy-nn --example pytorch_parity --features cuda -- \
  target/pytorch-parity --device cuda
python tools/generate-pytorch-parity.py --device cuda --dtype f64 \
  --output target/pytorch-parity-f64
cargo run -p clumsy-nn --example pytorch_parity --features cuda -- \
  target/pytorch-parity-f64 --device cuda
```

Use only CUDA references for numerical parity qualification. The generator retains
optional CPU diagnostics and defaults to both references when `--device` is omitted.
`both` in the Rust runner
starts independent CPU/CUDA worker threads concurrently and joins their host
outputs for comparison. CUDA uses device 0; select visible devices externally.
The optional `cublaslt` Cargo feature can replace `cuda` to exercise that existing
GEMM policy; the runner prints the compiled policy. Normal kernel artifact/build
configuration still applies. It does not change or rebuild an installed runtime.
The runner also prints `clumsy.numerical.policy` to identify the compiled
pointwise-operation settings. LayerNorm uses one-pass Welford for every policy;
the policy name does not select a different normalization algorithm or promise
the same physical reduction tree as PyTorch. The CUDA comparisons retain their
fixed tolerances and report mismatches, including ill-conditioned inputs.

CPU-only generation and execution use the same
[replay runner](../clumsy-nn/examples/pytorch_parity.rs) and do not require a GPU:

```sh
python tools/generate-pytorch-parity.py --device cpu --output target/parity-cpu
cargo run -p clumsy-nn --example pytorch_parity -- \
  target/parity-cpu --device cpu
```

The runner can also select `--device cuda`. Each selected device requires its
own saved PyTorch reference; there is no fallback to a different backend.
PyTorch CUDA is the primary numerical compatibility reference. CUDA comparisons
are required; CPU-only runs are diagnostic and cannot establish GPU parity.

Generated `.npy`, `manifest.json`, and any redirected reports belong outside
Git. The default `target/pytorch-parity/` is already ignored, and the generator
adds a catch-all `.gitignore` inside any output directory, including a custom
one. Commit only the generator, runner, and documentation, not generated data.
Generation refuses a nonempty directory rather than overwrite an existing
corpus. Choose a new `--output` when regenerating.

## GPU benchmarks

For matched Tensor and GEMM comparisons with automatic GPU locking and optional charts,
use the [local Phoronix workflow](phoronix/README.md). This is separate from
numerical parity qualification. Only benchmark mode (`--bench` in Rust) accepts
`--device hip` and GPU `--ordinal N` (default 0). It requires a matching saved
reference for each selected backend. The Rust benchmark honors
`CLUMSY_KERNEL_IMAGES`; the [PyTorch timer](benchmark-pytorch-parity.py) requires
a CUDA or ROCm build matching the selected GPU for GPU timing.
Both timers accept matmul on two matrices or two rank-three tensors with a
single broadcastable batch axis. They skip other rank combinations. Selecting
only excluded cases is an error. These restrictions don't apply to parity.

For transposed weights, the Phoronix manifest sets `transpose_rhs: true`.
Both runners load contiguous `[..., N, K]` storage and swap the final two axes
before timing. Each matrix is transposed without interleaving the batches.

The [elementwise selection](phoronix/README.md) also supplies maximum, minimum,
tensor-bound clamp, where and FMA fixtures. Both timers use the same row
broadcasts and strides. Where masks are U8 in the saved inputs and bool in
PyTorch; mask conversion is outside the measured call. FMA uses the Full
policy against eager `torch.addcmul`.

For non-dense slices the manifest stores `input_columns: [start, length]`.
Both runners load the full padded `input` matrix on the selected device and
narrow its columns before checking or timing. The result reports the view's
shape, strides and `input_offset` in elements, not bytes.

The Phoronix `--workload reduced` fixtures use native NPY FP16 or, for BF16,
`bf16_bits: true` with U16 arrays. Both runners reinterpret those bits without
changing strides. The NumPy reference uses the stored inputs widened to FP64
and rounds its output to storage precision (BF16 via FP32, ties to even).
The runners check shape and storage dtype before comparing in FP32 outside
the timed call. The absolute tolerances are `2e-4` for GEMM, `1e-6` for
RMSNorm and `1e-7` for softmax. Relative tolerances are twice the storage
epsilon: `1/512` for FP16 and `1/64` for BF16. No outliers are allowed.

Both timers use FP32 accumulation for FP16 and BF16 GEMMs. FP16 accumulation
and FP16 split-K reduction are disabled. BF16 permits rounding split-K
partials through BF16; this doesn't mean a particular plan uses split-K.
For dense FP32, FP16 or BF16 matmuls, including strided batches,
`--bench --prepared-blas` in the Rust runner times the selected GPU's BLASLt
adapter directly with a cached plan and resident output. A shared weight
matrix uses zero batch stride. No plan means a skipped comparison, not a
loop of single-matrix calls. This requires the matching `cublaslt` or
`hipblaslt` feature and is not Tensor API timing.

For a host trace of the Rust timer, build with `fastrace` and set
`CLUMSY_TRACE_FILE=./parity.jsonl` to a fresh path when running `--bench`.
Each timed batch, excluding warmup, produces one `parity.sample` root with
`case`, `device` and zero-based `sample`. It does not enable per-operation
tracing inside the batch. Use the timer's own event results for GPU time.

## Cases and interpretation

`cases()` in `generate-pytorch-parity.py` is the case list. It covers F32/F64 RMSNorm and LayerNorm,
last-axis softmax, last-axis sum/min/max and argmin/argmax retaining that axis,
matmul, full-window max-pool,
and bilinear resizing with aligned corners and half-pixel centers. It also covers
SiLU/sigmoid/ReLU, both PyTorch GELU formulas, elementary unary math, broadcast
add/subtract/multiply/divide, and unweighted last-axis class-index cross-entropy.
Spatial cases include grouped/dilated convolution and transposed convolution in
1D/2D, rectangular average pooling, and nearest resizing. Indexing covers repeated
reads and collision-free scatter/scatter-add/index-add. Sorting covers stable
finite ties in both directions, through keys, argsort, and the paired sort API.
Dropout currently covers only `p=0` and `p=1`.
Inputs include
random signed values, odd and power-of-two sizes, multiple batches, zero/tiny
values, dominant terms, cancellation, a small softmax tail, and Fortran layouts.
Extrema also include NaNs, infinities, ties, and signed zeros. LayerNorm includes
constant rows and small variations around a large offset.
RMSNorm uses `torch.nn.functional.rms_norm` with explicit epsilon; it is not a
promise to reproduce a model's differently ordered eager RMSNorm expression.
This is forward-only operation coverage, not end-to-end model or gradient parity.

Inputs and weights are generated once on CPU, saved once per case, and transferred
unchanged to each reference device. Inputs and floating outputs retain the selected
F32 or F64 dtype; autocast and TF32 are disabled. F64 cases execute native F64
operations, not a higher-precision substitute for F32 production arithmetic.
The comparator keeps separate F32/F64 value storage and arithmetic, so F64
differences are not rounded away and existing F32 acceptance arithmetic is unchanged.
Argmin/argmax retain each API's native output width: Clumsy U32 and PyTorch I64.
The runner checks reference indices fit U32 and compares integer positions exactly,
without a floating-point cast or a timed output conversion.
The manifest records seed, CPU thread count, library versions, device, precision
settings, operation parameters and backend-specific reference filenames. Shape
and dtype come from the `.npy` headers instead of duplicated manifest fields.

Each floating element must be finite and satisfy
`abs(actual - expected) <= atol + rtol * abs(expected)`. Output shape and dtype
must match, except for the declared index-width difference. Only cases with an
explicit `allow_nonfinite` flag admit matching NaN classes and same-sign infinities;
unexpected nonfinite values still fail. Bit differences are reported but
are not failures on their own. Initial tolerances are explicit and fixed before
execution:

| F32 operation | `atol` | `rtol` |
| --- | --- | --- |
| RMSNorm / LayerNorm | 1e-6 | 1e-5 |
| Softmax | 1e-7 | 1e-5 |
| Sum | 1e-4 | 1e-5 |
| Matmul | 2e-4 | 1e-4 |
| Maximum Pool2D | 0 | 0 |
| Bilinear2D | 3e-6 | 0 |
| Min/Max | 0 | 0 |
| Argmin/Argmax | exact integer equality | — |
| SiLU / sigmoid / rsqrt / GELU / tanh / erf / sqrt / reciprocal / exp / log / sin / cos / divide / cross-entropy | 1e-6 | 1e-5 |
| Absolute / negate / square / ceil / floor / round / sign / add / subtract / multiply | 0 | 0 |
| ReLU / elementwise maximum and minimum / where / tensor-bound clamp | 0 | 0 |
| FMA (benchmark fixtures) | 1e-6 | 1e-5 |
| Convolution / transposed convolution | 2e-4 | 1e-4 |
| Average Pool2D | 1e-6 | 1e-5 |
| Nearest2D / indexing / sorting / dropout endpoints | 0 | 0 |

F64 uses `atol=1e-12, rtol=1e-12` for inexact operations, except sum, matmul,
cross-entropy and convolution use `atol=1e-11, rtol=1e-12`. Exact operations and indices
remain exact. These budgets are selected before execution, independently of
observed failures; they do not alter any existing F32 budget.

Reduction and matmul have larger absolute budgets for accumulation and
near-zero cancellation. These are practical comparison budgets for the supplied
cases, not a proof that PyTorch's result is mathematically exact. A new scale,
dtype, operation or ill-conditioned case needs its tolerance reviewed explicitly;
the runner never learns or widens tolerances from observed errors.

The runner reports all cases, including execution/data errors, with finite
min/max values and NaN/Inf counts for both tensors, maximum absolute and
tolerance-scaled errors, their worst flat indices and values, differing-bit and
out-of-tolerance counts, and RMS error as a secondary diagnostic. A scaled error
above one exceeds that element's mixed tolerance; a mean cannot hide an outlier.
Any Clumsy CUDA/PyTorch CUDA failure or execution/data error produces a nonzero
exit. Clumsy CPU/PyTorch CPU, Clumsy CPU/PyTorch CUDA, and Clumsy CPU/CUDA numerical
differences are diagnostic. PyTorch CPU/CUDA drift is reported separately as
reference-only evidence and never waives a CUDA parity failure. Summary `checks`
counts required CUDA comparisons, not diagnostic comparisons. CPU correctness
and regression tests remain separate requirements; neither a CPU-only run nor
passing forward cases establishes gradient or full-model parity.

Scope follows the common operation contracts: convolution has no bias and uses
symmetric padding; pooling uses full valid windows; nearest resizing uses floor
sampling, not `nearest-exact`. Duplicate index updates, Clumsy's sentinel indices,
sort's signed-zero/NaN total ordering, and identical-seed dropout RNG are not
qualified by these native-reference cases. In particular, the two dropout
endpoints do not establish interior-probability mask or scaling parity. A
controlled-mask comparison must be labeled separately from native RNG parity.

To add a case for an existing operation, add tensors to `cases()` and regenerate.
For another operation, add its PyTorch `forward` mapping and Rust `Operation`/
`run_case` mapping too. Do not implement alternate Clumsy math in the runner;
exercise the public operation that ordinary callers use.
