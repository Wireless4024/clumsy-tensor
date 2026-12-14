# Standalone SmolLM3 HF diagnosis

This tool follows one identical token prefix through the actual HF and Clumsy
models, then exports selected HF operations for same-input replay in the existing
standalone `pytorch_parity` runner. It is not part of `cargo test`, does not install
Python packages, and does not change model arithmetic.
Use an existing Python environment with NumPy, PyTorch and Transformers supporting
SmolLM3 and the explicit CUDA `fp32_precision` setting.

## Capture the ordinary forward path

Run from the repository root. Keep the reference backend fixed: for CUDA parity,
use HF/PyTorch CUDA with the same checkpoint, token IDs and attention policy.
Tokenization and sampling are deliberately outside this comparison.
The example below captures only the first BOS token of SmolLM3-3B:

Sources: [HF capture tool](smollm3-parity.py) and
[`smollm3_trace.rs`](../examples/smollm3_trace.rs).

```sh
model=/path/to/SmolLM3-3B
python clumsy-transformer/tools/smollm3-parity.py capture "$model" \
  --tokens 128000 --device cuda --bf16-attention --output target/smollm3-parity/hf

CLUMSY_DEVICE=cuda cargo run -p clumsy-transformer --features cublaslt \
  --example smollm3_trace -- "$model" target/smollm3-parity/clumsy/cuda \
  128000 --verify-untraced
```

Normal kernel build/configuration settings still apply. This stock-model comparison
uses native BF16 weights/activations and FlashAttention, with F32 internal
accumulation and disabled autocast. HF capture uses inference mode and a fresh
prefix without KV cache. NPY files contain exact host-expanded F32 values for
serialization; the manifest records the actual model dtype (`bfloat16`).
F32 HF capture remains available for standalone operation diagnosis, not as a
Clumsy inference mode or a replacement BF16 reference.
`--verify-untraced` runs a second ordinary Clumsy
forward and requires bit-identical logits before publishing the trace manifest.

For cached Clumsy traces, `--chunks=2,1,2` partitions five supplied token IDs and
observes the final append. The reference must use exactly that schedule, recorded
as `chunks` in its manifest; the comparison rejects a fresh-prefix reference.
The HF `capture` command above captures only fresh prefixes. Use the scheduled
reference generator and local-checkpoint test documented in the package README
for cached, batched and replay qualification.

Coarse points are embedding output, every decoder block output, final-token
normalization and logits. The Rust callback observes the same arithmetic body
used by `ModelSession::forward`; it does not implement a second model. HF hooks also
observe its actual modules. The leading batch-one axis is removed from saved HF
arrays to match Clumsy; final norm and logits keep the final-token row,
`[1, hidden]` and `[1, vocab]`.
Other coarse outputs retain all prefix positions. Retaining observations uses
extra memory; start with the failing prefix rather than dumping a long context.

Generated NPY, manifests and reports belong under ignored `target/`, not in Git.
Capture/replay output directories must be new or empty; each also gets a
catch-all `.gitignore` for custom output locations. Only source and documentation
should be committed. No checkpoint or activation data is bundled with the tools.

## Saved Q/K/V and the TurboQuant codec probe

Pass `--qkv` to `smollm3_trace` to save each layer's actual attention inputs:
`layer-NN.query.npy`, `layer-NN.key.npy`, and `layer-NN.value.npy`. Query and key
are captured after RoPE where that layer uses it. Shapes are
`[appended_tokens, heads, head_dim]`; K/V use the KV-head count. These observations
use the existing ordinary-forward callback, not a second projection or rotary
implementation. Leave this flag off for the coarse HF comparison below.

For a fresh prefix (no `--chunks`), the host probe can replay saved inputs without
loading the model again. Reuse the same checkpoint and explicit token IDs as the
capture command above, choosing a multi-token prefix for attention diagnostics:

Sources: [`smollm3_trace.rs`](../examples/smollm3_trace.rs) and
[`turboquant_probe.rs`](../../clumsy-nn/examples/turboquant_probe.rs).

```sh
CLUMSY_DEVICE=cuda cargo run -p clumsy-transformer --features cublaslt \
  --example smollm3_trace -- "$model" target/turboquant/qkv \
  "$token_ids" --qkv --verify-untraced
cargo run -p clumsy-nn --no-default-features --example turboquant_probe -- \
  target/turboquant/qkv > target/turboquant/probe.json
```

`token_ids` is a comma-separated list produced by the checkpoint's tokenizer;
retain that exact list with the trace manifest. Normal selective-build and
external-image options apply to capture. The default replay is CPU-only and needs no
device kernels. It rejects a partial cached append because that capture omits
previously cached K/V. Generated data and reports stay under ignored `target/`.

The probe calls `clumsy_compute::encoding::turboquant::Mse`, the independently
implemented TurboQuant-MSE Algorithm 1 from arXiv:2504.19874v1. It uses independent
8-bit K and 8-bit V plans by default, seeds 123 and 321, finite-sphere nonuniform codebooks,
and one F32 norm per vector. It reports reconstruction error, scaled causal QK
error and attention-context error with K-only, V-only and combined quantization.
Both attention sides use identical CPU F64 softmax/GQA arithmetic on the saved
BF16-expanded input bits; this isolates codec distortion, not BF16 kernel parity.
Relative squared error is squared L2 error divided by baseline squared L2 norm
(`null` for zero baseline norm). Shared rotation/codebook bytes are listed
separately from packed per-vector bytes. Optional trailing `key-bits value-bits`
arguments select diagnostic widths in `1..=8`; append `8 4` to compare K8/V4.
This diagnostic selection does not add a model/cache configuration interface.

The default mode is a codec/reference diagnostic, not a native execution or
end-to-end model-quality result. The MSE variant does not claim the paper's
residual-QJL unbiased inner-product guarantee.

### Native compact-cache validation

The same probe has an explicit native mode using `TurboQuantPagedKv` and the
unchanged dense cache on identical saved BF16 inputs:

Sources: [`turboquant_probe.rs`](../../clumsy-nn/examples/turboquant_probe.rs) and its
[native validation workload](../../clumsy-nn/examples/turboquant_probe/native.rs).

```sh
CLUMSY_DEVICE='cuda(0)' CLUMSY_KERNEL_IMAGES="$images" \
  cargo run -p clumsy-nn --no-default-features --features cuda,hip \
  --example turboquant_probe -- target/turboquant/qkv \
  --native target/turboquant/native-cuda 36 32
```

`images` must contain the current NN image and its DATA support image. Use
`hip(0)` for HIP, or `cpu` with timing repetitions omitted. The output directory
must be new. Optional trailing arguments limit the layer count and select native
timing repetitions; default is all layers without timing.

Each layer checks full-prefix prefill, a 17-token suffix (or the shorter prefix)
and one-token decode. The independent CPU F64 oracle for compact attention uses
BF16 rotated operands, then inverse value rotation and final BF16 output.
Implementation correctness retains the existing BF16 `atol=1e-3, rtol=8e-3`;
quantization distortion against original attention is reported separately.
`report.json` and F32-expanded output files are generated in the output directory.
The report records the loaded NN image hash, persistent storage and shared-plan
bytes. First-layer timing separates append, attention and combined work using
native graph/event intervals: rotations are included, setup/allocation/readback
are excluded. A correctness pass does not establish a speedup. Neither probe
mode changes model weights, selects a model cache or measures model perplexity.

## Compare and interpret

```sh
python clumsy-transformer/tools/smollm3-parity.py compare \
  target/smollm3-parity/clumsy/cuda target/smollm3-parity/hf/cuda \
  --report target/smollm3-parity/clumsy-hfcuda.json
```

Checkpoint path, token IDs, chunk schedule, dtype, attention mode and observation names/order
must agree. Every point reports:

- Actual/reference finite **minimum and maximum**, plus separate NaN/Inf counts.
- **Maximum absolute error** and **maximum tolerance-scaled error**, each with
  its coordinate and the actual/reference values at that coordinate.
- Out-of-tolerance element count, differing-bit count and total element count.
- RMS error as secondary context, never the acceptance rule.

The elementwise bound is `3e-5 + 3e-5 * abs(reference)` for CUDA versus HF CUDA
and other strict comparisons. BF16 HIP versus CUDA model traces instead use
`1e-2 + 1e-2 * abs(reference)`, whether CUDA is Clumsy or HF. This selection uses
the manifests' explicit `backend` fields, not device display strings; older
traces without those fields remain strict and must be recaptured for the HIP
policy. Same-backend checks and individual operation replays remain strict.
Scaled error is
`abs(actual-reference) / bound`; values above one fail that element. Nonfinite
values always fail, even if both sides have the same NaN or infinity. The report
identifies the first bit difference separately from the first tolerance failure.
A small RMS or similar overall min/max does not waive a single bad element.

Comparison exits nonzero for any logit tolerance failure or nonfinite value, and
rejects incompatible traces/shapes/dtypes. Intermediate tolerance counts locate
error growth; they are not an additional model acceptance gate. Cross-backend
comparisons are separate diagnostics, not permission to switch the reference or
waive a failing CUDA gate. A passing first-prefix trace does not qualify other prefixes,
cached decoding, other checkpoints, or other arithmetic modes.

## Replay an operation on identical inputs

The standalone operation replay currently accepts F32 HF traces only; it does not
qualify the BF16 model. Capture only the selected block's norm and projection
inputs/outputs in addition to the coarse points. Layer indices are zero-based:

Sources: [HF replay tool](smollm3-parity.py) and
[`pytorch_parity.rs`](../../clumsy-nn/examples/pytorch_parity.rs).

```sh
python clumsy-transformer/tools/smollm3-parity.py capture "$model" \
  --tokens 128000 --device cuda --layer 1 \
  --output target/smollm3-parity/hf-layer1
python clumsy-transformer/tools/smollm3-parity.py replay \
  target/smollm3-parity/hf-layer1/cuda model.layers.1.mlp.down_proj \
  --device cuda --output target/smollm3-parity/replay-down-proj
cargo run -p clumsy-nn --example pytorch_parity --features cublaslt -- \
  target/smollm3-parity/replay-down-proj --device cuda
```

Replay loads the checkpoint recorded by the trace and calls the actual HF module
on the saved input, restoring batch one. Bias-free linear modules export a
transposed weight as `rhs` for ordinary Clumsy matmul; SmolLM3 RMSNorm exports its
weight and epsilon for ordinary Clumsy RMSNorm. HF RMSNorm is not reimplemented
with a different formula. Clumsy and HF receive identical F32 input/weight bits
on the selected backend. Replay must include the source device and
must reproduce its captured module output bit-for-bit before emitting a runnable
suite manifest. This guards against a changed checkpoint/runtime or an unfaithful
replay; it is not a general checkpoint fingerprint.

The existing final-norm/logit observations can replay the LM head with the same
[`pytorch_parity` runner](../../clumsy-nn/examples/pytorch_parity.rs) without another
full-model capture:

```sh
python clumsy-transformer/tools/smollm3-parity.py replay \
  target/smollm3-parity/hf/cuda lm_head --device cuda \
  --input-point final_norm --output-point logits \
  --output target/smollm3-parity/replay-lm-head
cargo run -p clumsy-nn --example pytorch_parity --features cublaslt -- \
  target/smollm3-parity/replay-lm-head --device cuda
```

These replay cases use the unchanged model diagnostic bound, not the broader
synthetic matmul budget. The runner reports Clumsy/HF comparisons on each backend,
Clumsy CPU/CUDA, and informational HF CPU/CUDA drift, with min/max and outliers.
A same-input failure isolates error contributed by that operation. If same-input
replay passes but the full trace fails, earlier activation differences can still
be amplified downstream; neither outcome alone establishes full-model parity.
