# SPIR-V development: speed and status

**December 26, 2026 · `49eae2a5e`** — All three machines ran Qwen3.5 through
[WGPU on Vulkan](../backends/wgpu.md) with SPIR-V passthrough and automatic
transfers disabled (`CLUMSY_AUTO_TRANSFER=0`). These are development measurements,
separate from the [CUDA and HIP benchmarks](development-machine.md).

## Qwen3.5 throughput

Rates are **tokens per second** from one release-build run per device and model
using a single [Qwen3.5 session](../backends/wgpu.md#qwen35-text-inference).
The 2B model used **Q8_0 GGUF weights** and the 0.8B model used **BF16 safetensors**.
Both kept the weights resident and used a **BF16 KV cache**.

| Vulkan device | 2B prefill | 2B decode | 0.8B prefill | 0.8B decode |
| --- | ---: | ---: | ---: | ---: |
| GeForce RTX 4080 | 17.731 | 3.331 | 30.590 | 8.146 |
| Apple M4 | 11.410 | 1.407 | 32.224 | 5.379 |
| Intel Iris Xe | 1.929 | 0.354 | 5.680 | 1.454 |

The prompt was “List the numbers from 1 to 50, separated by commas.” After
a cache check, the session cleared its prefixes and generated 32 greedy tokens.
Prefill covers the 27 chat-formatted input tokens through selection and readback
of the first output token. Decode covers the next 31 cached steps, including
token selection and readback. Neither rate includes model loading.

## What passed

- **Generation:** For each model, all three devices produced the same 32 token IDs.
- **Cache replay:** On a separate eight-token probe (five tokens followed by
  three single-token steps), each device reproduced its own logits exactly
  after reset. All eight top choices agreed across devices, but the logits
  differed by up to 0.125 for 2B and 0.1875 for 0.8B against the RTX 4080.
- **Training check:** Both laptops passed the F32 tensor addition check and
  [one classifier AdamW step against CPU](../backends/wgpu.md#first-order-training).
  This does not establish transformer training support.

The 2B run decoded its weights on the GPU before dense multiplication. It did
not exercise [packed products](../tensors/quantization.md#wgpu-ggml-inference)
or a [Q8_0 KV cache](../features/clumsy-tensor.md#paged-attention).

## Test machines

| Machine | Operating system | GPU memory | Vulkan device and driver |
| --- | --- | --- | --- |
| [Desktop PC](development-machine.md) | Ubuntu 24.04.4 LTS (x86-64) | 16 GB dedicated | GeForce RTX 4080, NVIDIA 620.85.02 |
| Apple M4 laptop (10 CPU cores, 10 GPU cores) | macOS 27.2.1 (arm64) | 16 GiB unified | Apple M4, MoltenVK 1.4.2 |
| Intel Core i5-1135G7 laptop | CachyOS (x86-64) | 7.4 GiB usable system memory, shared | Intel Iris Xe (Tiger Lake GT2), Mesa ANV 26.2.2 |

The Linux machines shared one x86-64-v3 binary. The Mac ran a cross-compiled
arm64 binary. [MoltenVK](../backends/wgpu.md#apple-platforms) runs Vulkan over
Metal, so these results do not cover WGPU's direct Metal backend.
