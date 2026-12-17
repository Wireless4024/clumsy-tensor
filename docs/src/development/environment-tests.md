# Example and test environment controls

This appendix completes the [environment reference](../getting-started/environment.md).
These variables belong to specific examples, test harnesses or subprocess
protocols. They are not general inference-server settings. Native tests marked
ignored still need matching hardware/images and their declared fixtures.

## Images and external fixtures

| Names | Consumer / purpose |
| --- | --- |
| `CLUMSY_TEST_PYTHON` | Optional interpreter override for `cargo xtask fixture` and `cargo xtask math-constants --check`. Fixture setup falls back to `.venv-test-references/bin/python` when present, then `python3`; the Bernoulli check falls back directly to `python3` and needs only its standard library. See [fixture setup](testing.md#generated-binary-fixtures) and [mathematical constants](../getting-started/installation.md#mathematical-constants). |
| `CLUMSY_TEST_KERNEL_IMAGES` | Shared-kernel and Tensor qualification; quantized benchmark image directory |
| `CLUMSY_GEMM_IMAGES` | GEMM example/tests; exact image directory |
| `CLUMSY_RNG_IMAGES`, `CLUMSY_REINTERPRET_IMAGES`, `CLUMSY_EXPANSION_IMAGES` | Corresponding Tensor native tests |
| `CLUMSY_COMPLETION_CUDA_IMAGE`, `CLUMSY_COMPLETION_HIP_IMAGE` | Individual compiled driver completion fixtures |
| `CLUMSY_HANDOFF_CUDA_IMAGE`, `CLUMSY_HANDOFF_HIP_IMAGE` | Individual driver stream-handoff fixtures |
| `CLUMSY_IO_FIXTURE_DIR` | File I/O fixtures; set explicitly to control their filesystem |
| `CLUMSY_TEST_DMA_BUF_SOURCE` | Read-only source file for the ignored HIP `hip_native` test in `clumsy-gpu-driver/tests/byte_transfer.rs`; the test reads it through native io_uring DMA-BUF reads |
| `CLUMSY_MODEL_TRACE` | Presence enables trace inspection in Qwen/Gemma model-reference tests |
| `CLUMSY_CHECKPOINT_BACKEND` | Custom-MLP checkpoint memory test; default CPU, selected compiled native backend otherwise |
| `CLUMSY_CHECKPOINT_MODE` | That test selects checkpointing only for exact `checkpoint` |

Some native tests also call the ordinary `Device::from_env()` helper.
Inspect the selected test before assuming a common image variable is honored.
`CLUMSY_KERNEL_LIBRARY` is recorded by the benchmark provenance report but
does not select its runtime image loader. `CLUMSY_AMDGPU_REDUCE` is a real
build-family override that the report also records.

## Model reference fixtures

Fixture entry points own model URLs and persistent paths. Pass a supported Hub
URL or local directory to the owning crate's `tests/fixture.py`; see
[setup](testing.md#generated-binary-fixtures). The standard fixture recipes need no model or reference-path environment
variables. Some ignored tests read a local checkpoint or reference path instead and name it in their `#[ignore]` reason, for example `CLUMSY_QWEN_MODEL`, `CLUMSY_IMAGE_MODEL` with `CLUMSY_IMAGE_REFERENCE`, `CLUMSY_QWEN_GGUF` with `CLUMSY_QWEN_HF_CONFIG`, and `CLUMSY_SMOLLM3_MODEL` with `CLUMSY_SMOLLM3_DRAFTERS`. `QWEN35_TRACE_OUTPUT` and `GEMMA4_TRACE_OUTPUT` remain optional
diagnostic-output paths, not input selectors.

## Quantized-model evaluation controls

These variables configure the explicit `quantized_models_ppl` example, not the
server or ordinary model constructors. See [conversion and evaluation](../models/quantized-models.md).

| Variable | Meaning |
| --- | --- |
| `CLUMSY_PPL_WEIGHT_BUDGET` | Candidate resident weight budget in bytes; absent uses `u64::MAX` (no explicit weight cap); excludes activations and other runtime memory |
| `CLUMSY_PPL_BASELINE_WEIGHT_BUDGET` | Optional byte budget that requests a streamed BF16 control instead of a resident control |

`quantized_models_ppl` isolates Qwen/Gemma weight changes with BF16 KV and eager
execution. The separate `auto_ppl` example accepts
`CLUMSY_KV_CACHE_TYPE` for checkpoint or KV-only comparisons, subject to the
model's format support. Set `CLUMSY_GRAPH_CAPTURE=0` for an eager recipe.
No FP8 quality threshold follows from these controls.

## Scientific examples and test selection

| Names | Values / scope |
| --- | --- |
| `CLUMSY_HIGHER_ORDER_VERIFY` | Optional example verifier; `0/1`, default 0 |
| `CLUMSY_HIGHER_ORDER_PYTHON` | Verifier executable, default `python3`; its verification packages must be installed |
| `CLUMSY_TAYLOR_MODEL_BUDGET_MS` | Time budget for the nonlinear Taylor model tests in `jet_model.rs`; default 480000 ms |
| `CLUMSY_TRANSFORM_COST_BUDGET_MS`, `CLUMSY_TRANSFORM_COST_OUTPUT`, `CLUMSY_TRANSFORM_COST_CANDIDATE` | Transform-cost harness inputs; positive budget and a new output file |
| `CLUMSY_PRECISION_DEVICE` | Precision audit requires `cpu`, `cuda` or `hip`. All three check frozen-Q8 matmul; FMA uses E4M3FN on CPU and F32 on CUDA/HIP. |
| `CLUMSY_TRANSFER_AUDIT` | Exact `hip-to-cuda` reverses the transfer test; otherwise CUDA to HIP |
| `CLUMSY_EXPECT_APPROX_DEFAULTS` | Changes autograd test expectations, not production math configuration |

Readers are under `clumsy-tensor/tests/`,
[common/higher_order_verify.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/common/higher_order_verify.rs), and
`tools/profile-transform-cost.py`. Enabling a verifier can launch its Python
reference process; ordinary examples leave it off.

## Decimal qualification

| Names | Values / scope |
| --- | --- |
| `CLUMSY_PREFIX_CASE`, `CLUMSY_SPECIAL_CASE` | Scalar reference case indices |
| `CLUMSY_SPECIAL_SHARD` | `part/count`, with `part < count`, in compute special-function references |
| `CLUMSY_SPECIAL_FUNCTION` | `gamma/log_gamma/polygamma/zeta/deflated_zeta` |
| `CLUMSY_SPECIAL_PHASE` | `forward/derivatives/mapped/configuration` |
| `CLUMSY_SPECIAL_AD_STAGE` | `derivatives/vjp/jvp/hvp/taylor` |
| `CLUMSY_SPECIAL_AD_ORDER` | Derivative order as u32; selection must match the chosen phase |
| `CLUMSY_SPECIAL_COST_CASE` | `gamma/zeta2/zeta3/zeta64`; default excludes expensive zeta64 |
| `CLUMSY_WHOLE_TAYLOR_ORDER` | `16/32/64/100`, default 16 |
| `CLUMSY_WHOLE_TAYLOR_FUNCTION` | `exp/affine_gamma/deflated_zeta`, unset selects all |
| `CLUMSY_WHOLE_TAYLOR_STAGE` | `all/graph/detached`, default all |
| `CLUMSY_LI_WIDTH` | `128/512`, default 128 |
| `CLUMSY_LI_ORDER` | `4/8/20`, default 4 |
| `CLUMSY_LI_PREFIX` | `0/1`, default 0 |
| `CLUMSY_LI_ACCURACY` | `application/strict`, default application |

These select existing tests; they do not expand operation support or relax
the selected test's numerical acceptance. Readers are the corresponding
`clumsy-compute/tests/big_decimal_*.rs` and
`clumsy-tensor/tests/big_decimal_*.rs`.

## Subprocess sentinels

The following names select internal child-test cases or expected fault paths:

```text
CLUMSY_BACKTRACE_CHILD
CLUMSY_TEST_DEVICE_CHILD
CLUMSY_TEST_VISIBILITY_CHILD
CLUMSY_TEST_NATIVE_ABI_DIAGNOSTIC
CLUMSY_TEST_ATTRIBUTE_FAIL
```

They are not application features. `CLUMSY_HIGHER_ORDER_VERIFY_OK` is a printed
success marker, not an environment input. Shorthand such as `CLUMSY_CUDA`,
`CLUMSY_VENDOR_` and `CLUMSY_AMDGPU_` denotes a family/prefix, not a standalone
variable.
Cargo's `CARGO_CDYLIB_DIR_CLUMSY_KERNELS_*` values are artifact-dependency protocol.
