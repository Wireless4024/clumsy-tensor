# Compare Clumsy and PyTorch on your GPUs

From the checkout root on Linux, start with one FP32 softmax case on every
visible CUDA and HIP card:

```sh
python3 tools/phoronix/benchmark.py --workload softmax \
  --pts phoronix-test-suite --output target/phoronix/demo
```

Open `target/phoronix/demo/report.html`. It contains a time chart and, when
PyTorch is available, same-card ratios. Use a **new output directory** for
each measurement. Omit `--workload softmax` to run all 262 cases. Omit `--pts`
to run the same workload without Phoronix Test Suite (PTS) and save JSON only.

To compare **skinny GEMM** for decoding and short prompts:

```sh
python3 tools/phoronix/benchmark.py --workload skinny \
  --pts phoronix-test-suite --output target/phoronix/skinny
```

This varies the token count (M) in a single projection: one row for decoding,
8 or 32 for a short prompt. The weight matrix stays 4096 × 4096. Each shape
runs with both weight layouts in FP32, FP16 and BF16 (18 cases). These are
matrix products, not end-to-end model timings.

To compare **batched GEMM** with independent or shared weights:

```sh
python3 tools/phoronix/benchmark.py --workload batched \
  --pts phoronix-test-suite --output target/phoronix/batched
```

Each call multiplies `[16, 128, 64]` by `[16, 64, 128]` (independent B) or
`[1, 64, 128]` (shared B). Both produce `[16, 128, 128]`. The 12 cases cover
contiguous and transposed weights in FP32, FP16 and BF16. Times are for the
whole call, not one of its 16 products.

To compare **reduced precision** only:

```sh
python3 tools/phoronix/benchmark.py --workload reduced \
  --pts phoronix-test-suite --output target/phoronix/reduced
```

This selects 32 cases: four BF16 softmax and RMSNorm cases and 28 FP16 and
BF16 GEMMs, including skinny and batched shapes. Clumsy doesn't support FP16
softmax or RMSNorm, so neither appears in the workload or report. Each
precision gets its own charts.

To compare **elementwise operations only**, without building GEMM or using BLAS:

```sh
python3 tools/phoronix/benchmark.py --workload elementwise \
  --pts phoronix-test-suite --output target/phoronix/elementwise
```

This runs 210 cases. Select one family below, or use `--workload irregular`
to run just the 96 rectangular cases across all three families.

| Selection | Operations | Cases |
| --- | --- | ---: |
| `unary` | Exp, Log, Sqrt, Rsqrt, Sin, Cos, Tanh, Abs, Neg, Square, Reciprocal, SiLU, ReLU, Sigmoid, GELU (erf) | 120 |
| `binary` | Add, Sub, Mul, Div, Maximum, Minimum | 60 |
| `ternary` | FMA, Where, Clamp with tensor bounds | 30 |

Each FP32 operation runs on two sets of shapes:

- **64 × 64 and 1024 × 1024:** contiguous, transposed first input and, for
  binary and ternary calls, row broadcast of all operands except the first input.
- **63 × 65 and 1023 × 1025:** contiguous and sliced, with one fewer element
  than the corresponding square. Both use the same logical values. The sliced
  first input starts one element into a padded matrix, with row stride 66 or
  1026 instead of 65 or 1025. Other operands stay contiguous. Both runners
  create the view after transfer, outside the timed call.

Where selects between two values using a 0/1 byte mask. PyTorch converts it to
bool before timing.
FMA compares Clumsy `Fma(Full)` with eager `torch.addcmul`, not a two-call
multiply and add. The reference computes `input * rhs + addend` in FP64
before rounding to FP32; the two APIs need not round intermediate values identically.

## Local setup

- Use Python 3.10+ with NumPy, Git and the checkout's [native GPU build tools](../../docs/src/getting-started/installation.md#gpu),
  including the pinned Rust toolchain, `rust-src` and LLVM 23. CUDA needs a
  `ptxas` supporting PTX 8.8 and your card. For HIP see the [ROCm prerequisites](../../docs/src/backends/hip.md).
  Only the selected backends need SDKs. Leave `CLUMSY_CONFIG`, `CLUMSY_CONFIG_SET`,
  `CLUMSY_CUDA_PORTABLE` and `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE` unset.
- For the local suite or rendering, install PHP CLI with XML support
  (`php-cli php-xml` on Ubuntu) and PTS (tested with 10.8.6). Use the path to
  `phoronix-test-suite` with `--pts` if it isn't on `PATH`. The launcher uses
  a private, offline PTS home and stages the repository's profile and suite
  there. It does not install system packages, change your PTS settings or upload results.
- Optional: libdevice on CUDA or OCML on HIP for Vendor Math; the cuBLASLt
  header and shared library or the hipBLASLt shared library for vendor GEMM.
  The launcher uses the driver's [SDK and runtime search](../../docs/src/getting-started/environment.md#visibility-and-sdk-roots).
  `CLUMSY_CUBLASLT_LIBRARY` or `CLUMSY_HIPBLASLT_LIBRARY` selects one exact library.
  A missing header or absent runtime skips the comparison. If libraries are found
  but none loads with the required Matmul symbol, the run fails with loader details.
  `--portable-only` skips both kinds of vendor comparison.
- Optional: [eager PyTorch](../pytorch-parity.md) and NumPy in the selected
  Python environment. A CUDA build cannot supply a ROCm result. On a mixed
  machine pass `--torch-cuda /path/to/cuda/bin/python` and
  `--torch-hip /path/to/rocm/bin/python` to **one** command. Both default to
  the launcher interpreter. Use `--no-torch` to skip both.

The launcher lists cards and targets, checks prerequisites and builds optimized
host code and kernel images from this checkout and its lockfile. It batches the
required families per backend, target and math variant, one build at a time.
Same-target cards reuse a build. Set `CARGO_BUILD_JOBS` to cap parallelism;
cold builds can take several minutes. A missing optional comparison is marked
`SKIP` in the console and JSON. The PyTorch comparison is skipped if its interpreter
or either required package (NumPy or PyTorch) is missing, or the build targets
another backend. If the interpreter fails or an installed package can't load,
the run fails with diagnostics. Build, execution, correctness and parser failures
are also errors. There is no CPU substitution.

## Run separately and merge

```sh
python3 tools/phoronix/benchmark.py --device cuda:0 --output target/phoronix/nvidia
python3 tools/phoronix/benchmark.py --device hip:0  --output target/phoronix/amd
python3 tools/phoronix/report.py target/phoronix/nvidia target/phoronix/amd \
  --output target/phoronix/combined
```

The first two commands can run on different machines. Copy their result
folders to the reporting machine. The last command needs only Python and PTS.
It converts each card's checked JSON into a PTS result, uses `merge-results`
for multiple cards, verifies the merged values and produces `composite.xml`,
`report.html` and an SVG per graph. To render a single run again, use
`python3 tools/phoronix/report.py target/phoronix/demo`. The raw per-card
profile results and runner logs from `--pts` live under `pts/` in that run.
The JSON contains the revision and dirty flag, toolchain, device, SDK, driver,
references, measured strides and input offset, timing samples and GEMM dispatch counts.

## What the bars mean

- Clumsy uses its Pytorch numerical policy. Vendor Math adds a second bar
  only for Exp, Log, Rsqrt, Sin, Cos, Tanh, SiLU, Sigmoid, GELU, softmax and
  RMSNorm. Other cases don't switch math implementations.
- `--workload tensor`: last-axis softmax (4096 × 4096), exp, SiLU, last-axis
  sum and RMSNorm (1024 × 1024), contiguous and transposed. All five run in
  FP32; softmax and RMSNorm also run in BF16 (14 cases total).
- `--workload gemm` runs 42 cases: the 18 skinny and 12 batched products above plus
  1024 × 1024 × 1024 and 512 × 768 × 1024 (M × K × N), each in FP32, FP16
  and BF16 with row-major or transposed weights. All use FP32 accumulation
  without TF32. BF16 permits rounding of split-K partials to BF16.
  The Tensor chart compares Clumsy Native, Clumsy through BLASLt and eager
  PyTorch. A custom fallback is **not** a vendor result. The launcher checks
  both BLASLt calls and the number of matrices they cover. Direct BLASLt uses
  a cached plan and preallocated buffers, with one strided call per batch.
  It gets a separate graph, never a Tensor ratio.
- `--workload all` (default) combines elementwise, tensor and GEMM, counting
  shared exp and SiLU cases once. `--workload softmax` runs only contiguous FP32 softmax.

Lower is better. Bars show median GPU event microseconds per call over 15
batches of 50 after 10 warmups. Inputs are resident. Tensor calls include
output allocation and any layout packing. Events can include host submission
gaps. Compilation, setup, lock waits and correctness checks are not timed.
Before and after timing, each implementation must match the seeded NumPy FP64
reference computed from the stored operands and rounded to the output dtype,
using the [parity tolerances](../pytorch-parity.md#gpu-benchmarks).
Ratios divide Clumsy time by eager PyTorch time **on the same card in the same run**.
Comparing cards by absolute time also compares their hardware and software stacks.

The launcher waits automatically on the [development lock](../../docs/src/getting-started/environment.md#queue-gpu-jobs-across-checkouts)
after compilation. It holds one card across all implementations, including
checks, warmup and child shutdown. Don't wrap it in another `flock`.
Other development jobs must use `CLUMSY_DEVICE_LOCK=wait`. If ordinals differ,
use `--device` and the same absolute `CLUMSY_DEVICE_LOCK_PATH` for that physical
card in every participating job. Uncooperative applications can still interfere.
