# Qwen3 text embeddings

`qwen::qwen3_embedding`
provides a dedicated text-embedding task over the shared dense Qwen decoder.
It loads ordinary BF16 Hugging Face safetensors or explicit packed GGML weights
with the original checkpoint's configuration and tokenizer. It does not require
a chat template, vocabulary projection, generation lane or persistent KV cache.

The built-in serving preset pairs
[Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
with its [official Q8_0 GGUF](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF).
The checkpoint has 1024 hidden/output dimensions and a 32768-token position
capacity. Geometry comes from the selected config; a larger checkpoint is not
enabled or qualified merely by changing the model alias. A GGUF override must
match that config's `qwen3` architecture, attention geometry and token table.
The Hub loader validates the config before fetching weights and skips the
default weights when an override is supplied.

## Output and tokenization

The checkpoint's `tokenizer.json` owns special-token post-processing. The
official 0.6B tokenizer appends `<|endoftext|>`; using chat tokenization without
special tokens changes the embedding. Inputs are unpadded independent sequences.
No instruction is added by the model wrapper. Callers apply the model's task
instruction to retrieval queries and leave stored document text unprefixed.

`Model::encode` returns the last actual token's hidden state after the final
model RMS norm. `Model::embedding` selects the requested leading dimensions and
L2-normalizes in F32. The dimension range is 32 through the checkpoint hidden
width; omission selects the full width. Tokenizer truncation is disabled and
overlong requests fail rather than silently changing document content.

## Offline training

`Model::load_for_training(directory, weights, device, train)` uses the same
sources as `Model::load`. Choose what `model.parameters()` exposes:

| `TrainingWeights` | What changes |
| --- | --- |
| `Dense` | All dense model parameters, including the token table and final norm. Packed weights are refused. |
| `Lora(config)` | Only A/B factors at the named Linear scopes; the dense or GGUF base stays frozen. This mode supports [layer recomputation](../training/lora.md#recompute-blocks-instead-of-retaining-activations). |
| `Qat { scopes, format }` (`ggml`) | Only the BF16 masters of selected dense projections, e.g. `layers.0.self_attn.o_proj` with `Q8_0`. Forward uses the deployment encoding; the other weights stay frozen. |

Build a contrastive loss from the tensors returned by `encode` for the query
and documents. `embedding` returns a normalized host vector for evaluation,
not a differentiable tensor. After a dense or QAT update, `model.save_weights(&file)`
writes complete inference weights. Reload with `Model::load(directory, Some(&file), device)`;
the original directory still supplies `config.json`. The file is neither an
adapter nor an optimizer checkpoint. HTTP serving does not enable training.

## Request loading

`Embedder::resolve` captures metadata, tokenizer and opened weight sources.
`Embedder::tokenize` prepares a sequence; `Embedder::embed` loads a request-owned
model and returns one vector per independent input, in input order.
`Embedder::load_for_batch` admits the first batch before reading weight payloads
and returns a reusable `Model`. `Model::embed` admits each later batch while
keeping its weights and execution owner. `Embedder::with_adapter` attaches saved
PEFT factors for `layers.N.self_attn.q_proj` and `v_proj` without changing the
base weights; every target and width is validated before the source accepts it. `resident_resources()` describes
persistent weight and staging backing separately from request activations;
`LoadOptions::resident` sets weight and loading limits and progress. `LoadOptions`
can also include already-live peer resources and their device owners.
A local
`WeightSource` names an explicit file. A Hub override specifies repository,
filename and revision independently of the original tokenizer/config source.
Local safetensors directories may use shard indexes; the default Hub acquisition
selects `model.safetensors`. GGUF imports require the `ggml` feature and currently
use one explicitly selected file with matching `qwen3` metadata.

## Weight and memory ownership

Packed Q8 projections remain packed and use the ordinary quantized linear path.
Only selected token-table rows are decoded. Dense GGUF normalization vectors
retain their F32 storage and use the shared BF16 execution contract.

The request wrapper declares resident weights, staging, retained host tokens and
output, and per-sequence activations through the shared placement/admission
owners. Cache-free attention is tiled and has no full quadratic score tensor.
Batches execute serially; a retained model may serve successive batches without
reading weights again. Model context capacity and
configurable memory, input-token and batch budgets are separate constraints.
Cancellation callers must drain accepted file I/O and device work before
releasing their admission; the HTTP task supplies that ownership.

See the [embedding HTTP API](../inference/embeddings.md),
[stock OpenWebUI RAG setup](../inference/openwebui.md#document-retrieval), and
[independent reference checks](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/manual-tests/qwen/qwen3_embedding.md#qwen3-embeddings).

Reranking, sparse vectors and multimodal retrieval are separate tasks.
The reference suite separates BF16 numerical comparisons from Q8 direction and
retrieval checks. It does not establish all checkpoint sizes, long-context
capacity on a specific GPU or a general retrieval-quality benchmark.
