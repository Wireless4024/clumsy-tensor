# TurboQuant and KV cache formats

Three independent choices affect inference memory:

| Choice | What changes |
| --- | --- |
| [Weight quantization](quantization.md) | Representation of model parameters |
| [Packed uploads and rolling weights](../models/streaming.md) | Allocation, transfer and residency of immutable parameters |
| KV encoding | Representation of retained keys and values for a sequence |

Selecting TurboQuant KV does not quantize checkpoint weights or change their
placement. Paged attention and KV compression can be used together.

## Select a format explicitly

`clumsy_transformer::decoder::KvFormat` supports:

| Rust value | Parsed spelling | Requirement |
| --- | --- | --- |
| `KvFormat::Bf16` | `bf16` | Dense BF16 history |
| `KvFormat::Fp8` | `fp8` | Scaled E4M3FN pages; CUDA attention uses [matrix instructions or software atoms](paged-attention.md#scaled-fp8-attention) by the image's processor and PTX level |
| `KvFormat::Q8_0` | `q8_0` | `ggml` feature |
| `KvFormat::TurboQuant { k: 6, v: 4 }` | `turboquant:6:4` | Independent K/V widths from 1 through 8 |

Use `ModelLoadOptions::kv_format` for Auto text inference. SmolLM3, Qwen3.5
and Gemma4 use the same paged-cache codecs. Auto training requires BF16 KV. The Tensor FP8
attention API has its own first-order derivative support; model admission is a
separate contract.

`KvFormat::from_env()` explicitly reads `CLUMSY_KV_CACHE_TYPE`; model
constructors do not automatically read it. The standalone transformer crate
defaults to `built-in,ggml`. The server forwards its `--kv-format` option and
does not read that environment variable. See the
[model and build defaults](../inference/limitations.md#paged-attention-and-cache-formats).

## Run a small model without downloading

The generated fixture is a tiny numerical model, not a useful chat model.
Select a [reference Python environment](../development/testing.md#generated-binary-fixtures) first.
These commands run the same local token-ID workload in
[smollm3_decode.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/examples/smollm3_decode.rs) through different formats:

```sh
.venv-test-references/bin/python clumsy-transformer/tests/fixture.py
CLUMSY_DEVICE=cpu CLUMSY_KV_CACHE_TYPE=bf16 \
cargo run --locked --release -p clumsy-transformer --no-default-features \
  --example smollm3_decode -- \
  clumsy-transformer/tests/fixtures/generated/smollm3 eager 1 2 1 4

CLUMSY_DEVICE=cpu CLUMSY_KV_CACHE_TYPE=fp8 \
cargo run --locked --release -p clumsy-transformer --no-default-features \
  --example smollm3_decode -- \
  clumsy-transformer/tests/fixtures/generated/smollm3 eager 1 2 1 4

CLUMSY_DEVICE=cpu CLUMSY_KV_CACHE_TYPE=turboquant:6:4 \
cargo run --locked --release -p clumsy-transformer --no-default-features \
  --example smollm3_decode -- \
  clumsy-transformer/tests/fixtures/generated/smollm3 eager 1 2 1 4

CLUMSY_DEVICE=cpu CLUMSY_KV_CACHE_TYPE=q8_0 \
cargo run --locked --release -p clumsy-transformer --no-default-features --features ggml \
  --example smollm3_decode -- \
  clumsy-transformer/tests/fixtures/generated/smollm3 eager 1 2 1 4
```

Arguments select eager execution, one lane, two decode steps, one repetition and
a four-token prompt. JSON output includes the actual format, tokens and timings.
A successful run checks execution; it does not establish full-model quality,
equivalence to BF16 output, or a useful performance comparison from one sample.

## Stored bytes

For one layer, one token and one KV head of width `D`:

| Format | K + V payload bytes | Example at D = 128 |
| --- | --- | ---: |
| BF16 | `4 * D` | 512 |
| Q8_0 | `2 * ceil(D / 32) * 34` | 272 |
| TurboQuant K/V | `ceil(D * k / 8) + ceil(D * v / 8) + 8` | 136 for 4/4; 264 for 8/8 |

Q8_0 stores blocks of 32 signed codes and an F16 scale, padding a partial block.
TurboQuant stores packed indices and a separate F32 norm for each K/V vector.
Each compatible TurboQuant pool also owns shared F32 rotation/codebook parameters:

```text
shared_parameter_bytes = 4 * (2 * D * D + 2^k + 2^v)
```

Multiply payload by allocated token slots, KV heads and stored layers; add shared
parameters and other decoder state. Page rounding and fixed slab capacity remain.
The decoder accounts for shared parameters, so a payload ratio alone is not the
total cache compression ratio.

FP8 has page-level overhead rather than a fixed scale cost per vector. One
K or V page occupies `round_up_16(16 + B * H * D)` bytes for `B` token slots,
`H` KV heads and width `D`. Multiply by two operands, allocated pages and layers.
The decoder includes an extra provisional page per lane for transactional partial
tail updates. The [FP8 attention guide](paged-attention.md#scaled-fp8-attention)
explains scale growth, ownership, backend requirements and backward support.

## What this TurboQuant implementation does

The codec independently implements the MSE method from
[TurboQuant, Algorithm 1, arXiv v1](https://arxiv.org/abs/2504.19874v1).
Each plan contains an orthogonal rotation and a scalar codebook.
Setup is independent of the input vectors and needs no calibration data.
K and V can use different code widths and plans.

Vectors are normalized, rotated and encoded as packed indices plus norms.
Attention decodes data while staging tiles rather than retaining a full decoded
history. Attention uses BF16 matrix operands and F32 accumulation;
value-basis results are combined before inverse rotation. This is not bitwise
equivalent to unquantized attention in the original basis.

The dense query and inverse-output rotations are separate operations. Query
rotation consumes BF16 and produces an F32 basis; inverse rotation consumes
the combined F32 basis and rounds its output to BF16. The stored rotation
matrices remain F32.

With `clumsy.numerical.policy=Fast`, CUDA can use tiled TF32 multiplication
with F32 accumulation for these rotations. Selection requires native TF32 in
the loaded image, a compatible 32-lane device, at least one full 64-by-64
output tile, and enough tile jobs to cover the device's SMs. Smaller workloads
keep the scalar F32 entries and their lower register demand. `Pytorch` and
`Accuracy`, and every device other than CUDA, use the scalar F32 rotation path.

TF32 rounds the multiplication operands; it does not change the rotation
formula, cache encoding or stored parameters. Results can therefore differ
slightly from the scalar F32 reduction. Host and device artifacts must use the
same numerical configuration. See the
[CUDA rotation guidance](../development/cuda-optimization.md#dense-basis-rotations)
for the memory and occupancy tradeoffs.

This is the MSE variant, not the unbiased inner-product variant with a residual
QJL correction. The scalar setup uses F64 and stores F32 parameters. Persist
actual plans for interchange: a seed alone is not a guarantee of identical
floating-point setup across implementations.

## Support and validation limits

TurboQuant paged attention accepts BF16 projections and head dimensions 1–512.
Q8/TurboQuant can reuse ordinary full-block prefixes. In Host mode, Q8_0, FP8
and TurboQuant support exact encoded snapshots, offload, restore and
snapshot-based fork. These operations preserve codec metadata without decoding
the history. Dense history access and interchange remain separate operations;
select BF16 when dense cached keys and values are required.
Q8_0 and TurboQuant caches have no training VJP. Scaled FP8 has a separate Tensor
first-order Q/K/V rule, but its model cache admission remains inference-only.
FP8 dense history interchange is unsupported.

The compute tests check codec setup and packing against an independent oracle.
Tensor tests check exact stored codes/norms and codec-aware attention; Q8 tests
compare against BF16 pages containing decoded quantized values, not the original
unquantized history. Smol's encoded-cache fixture checks finite repeatable logits,
budgets, reset and continuation through offload/restore. None of these substitutes
for workload-specific model-quality evaluation.

Sources: `clumsy-compute/src/encoding/turboquant.rs`,
`clumsy-tensor/src/paged/{fp8,q8,turboquant}.rs`, and
`clumsy-transformer/src/decoder/state.rs`.
See [decoder state](../models/decoding.md) and
[current integration limits](../inference/limitations.md#paged-attention-and-cache-formats).
