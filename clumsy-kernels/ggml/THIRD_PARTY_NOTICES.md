# Third-party source inventory

Original Clumsy code is available under MIT OR Apache-2.0; see `LICENSE-MIT`
and `LICENSE-APACHE`. The separately licensed portions below retain their terms.
This inventory covers source, not the licenses of linked GPU SDK libraries.

## GGML quantized matmul

The vector pack, projection entries and selector in `src/packed.rs`
adapt the launch tables and vector-product scheduling of
[llama.cpp b12556](https://github.com/ggml-org/llama.cpp/tree/50518b64c6f2191a116d2760042f106c4b3387d7/ggml/src/ggml-cuda),
revision `50518b64c6f2191a116d2760042f106c4b3387d7` (`mmvq.cu`, `mmq.cu`,
`mmq.cuh`, `mmq-few.cu`, `quantize.cu`). Rust entries bind dense activation
views and validated encoded weight rows to the shared `clumsy-compute` math.
Copyright (c) 2023-2026 The ggml authors. See `LICENSE-GGML` (MIT).
