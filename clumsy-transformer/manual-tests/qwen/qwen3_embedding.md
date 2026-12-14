# Qwen3 embedding manual tests

Recipes for one architecture. What architectures share, including the numerical policy and the
cross-architecture qualification lists, is in the [crate guide](../../MANUAL_TESTS.md).

## Qwen3 embeddings

`tests/fixture_generators/qwen3_embedding.py` calls unmodified Transformers
Qwen3Model/AutoModel with CUDA BF16. It creates a seeded two-layer checkpoint
with explicit attention head width, plus five independent references from
Qwen3-Embedding-0.6B: three passages, an instructed English query and an
instructed Thai query. Acquire the official checkpoint separately; the fixture
driver and Rust tests do not download weights. The matching official Q8_0 GGUF
is a separate input, paired with the original tokenizer/config.

```sh
export CLUMSY_EMBEDDING_MODEL=/path/to/Qwen3-Embedding-0.6B
export CLUMSY_EMBEDDING_GGUF=/path/to/Qwen3-Embedding-0.6B-Q8_0.gguf
export CLUMSY_EMBEDDING_REFERENCE="$PWD/clumsy-transformer/tests/fixtures/generated/qwen3_embedding/trained"
.venv-test-references/bin/python clumsy-transformer/tests/fixture_generators/qwen3_embedding.py \
  --source "$CLUMSY_EMBEDDING_MODEL" \
  --output clumsy-transformer/tests/fixtures/generated/qwen3_embedding
CLUMSY_DEVICE='cuda(0)' cargo test --locked --release -p clumsy-transformer \
  --features cuda,cublaslt,hf-hub --test qwen3_embedding \
  bf16_reference_and_independent_batch -- --ignored --nocapture
CLUMSY_DEVICE='cuda(0)' cargo test --locked --release -p clumsy-transformer \
  --features cuda,cublaslt,hf-hub --test qwen3_embedding \
  q8_reference_and_retrieval -- --ignored --nocapture
```

CUDA reference qualification uses the existing `cublaslt` feature and its
documented library setup. Setting a library path alone does not enable that
feature. Optional `--stages` fixture generation and the ignored `stage_reference`
test expose intermediate comparisons for numerical diagnosis. Use the
documented device lock when sharing a GPU. For the small CPU check,
select `CLUMSY_DEVICE=cpu`, set `CLUMSY_EMBEDDING_MODEL` to the generated
`qwen3_embedding/tiny/model` directory and `CLUMSY_EMBEDDING_REFERENCE` to
`qwen3_embedding/tiny`, then run the BF16 test. With the same dense model,
`pooled_embedding_adapter` trains a query projection on a slice of the last-token
hidden state, requiring an adapter-only update and exact zero-B restoration.
For the same check on a frozen Q8_0 base, set `CLUMSY_EMBEDDING_MODEL` to the
matching config directory and `CLUMSY_EMBEDDING_GGUF` to the GGUF file. Run:

```sh
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer --no-default-features \
  --features ggml --test qwen3_embedding gguf_pooled_embedding_adapter -- --ignored --exact
```

BF16 checks retain the shared hidden-state policy and explicitly use the
BF16-derived F32 budget for normalized full and reduced vectors. Q8 measures
directional similarity against the BF16 reference (cosine at least 0.99), not
same-weight kernel parity. Both tests verify tokenizer terminal processing,
repeated loaded-model batches without extra source reads, denial of a larger
warm batch under a bounded host policy and successful reuse afterward,
unit normalization, exact batched-versus-independent ordering and, for the
trained fixture, that the controlled passage ranks first for both queries.
These bounded inputs do not establish maximum-context performance, broad
retrieval quality, or qualification of larger embedding checkpoints.
