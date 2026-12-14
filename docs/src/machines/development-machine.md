# Development machine

| Component | Configuration |
| --- | --- |
| CPU | AMD Ryzen 9 9950X3D2, 16 cores / 32 threads. PBO: curve −25, clock +50 MHz; L3 as NUMA enabled. |
| Memory | 4 × 32 GB DDR5-5600 ECC (`KSM56E46BD8KM-32HA`), running at 3600 MT/s with ECC enabled. |
| Motherboard | ASUS ProArt X670E |
| PCIe slot 1 | ASUS Prime Radeon RX 9070 XT OC Edition, PCIe 5.0 ×8 |
| PCIe slot 2 | MSI GeForce RTX 4080 16 GB VENTUS 3X OC, PCIe 4.0 ×8 |

## Qwen GGUF throughput

`auto_bench` ran the IQ2_S and IQ3_S weights from
[ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF)
on one GPU at a time with resident weights, one generation lane and a BF16
KV cache. Rates below are tokens per
second, measured on November 27, 2026 (CUDA: RTX 4080; HIP: RX 9070 XT).

**Warmed decode.** The same four-token prompt generates 12 tokens. The benchmark
does not stop on EOS. Only the last ten steps are timed, excluding model load,
prefill and the first decode step
(where capture can occur).

| Checkpoint | CUDA eager | CUDA graph | HIP eager | HIP graph |
| --- | ---: | ---: | ---: | ---: |
| IQ2_S | 20.17 | 22.96 | 8.62 | 15.25 |
| IQ3_S | 17.73 | 20.36 | 8.37 | 14.78 |

For both checkpoints on both GPUs, eager recorded zero captures and replays;
graph recorded one capture and ten replays. The 12 generated IDs matched within
each pair. This checks replay consistency, not quantization accuracy.

**Uncached prefill.** Each prompt length runs once to warm up and once for timing,
with its cached prefix evicted before each run. The timer covers processing all
prompt tokens in 512-token chunks and returning the first generated token. This
is multi-token eager work, not a graph decode measurement.

| Checkpoint | CUDA 512 | CUDA 2,048 | HIP 512 | HIP 2,048 |
| --- | ---: | ---: | ---: | ---: |
| IQ2_S | 599.67 | 592.95 | 274.53 | 260.77 |
| IQ3_S | 647.53 | 644.23 | 287.57 | 273.14 |

These are single measurements, not averages across runs. Before the IQ2_S
and IQ3_S runs, respectively, CUDA utilization was 16% and 4% for decode and
22% and 4% for prefill. HIP reported 0% before all four runs.

## Gemma 4 E2B GGUF

On the RTX 4080, `unsloth/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-Q8_0.gguf`
(Hub revision `0314792d7f1f7e229411f620751375812bb9faf2`) measured **62.36 tokens/s**
in eager decode with BF16 KV. GPU utilization was 2% before the run. Native
graph replay was unsupported for this GGUF. The synthetic prompt produced
token ID `106` throughout: this measures fixed-length raw-token throughput,
not chat quality or agreement with a reference model.

## Local GGUF and safetensors checkpoints

Warmed decode on November 27, 2026, using the same four-token prompt, ten timed
steps and BF16 KV cache. Each cell is a single measurement in tokens/s.

| Local checkpoint | Weight format | RTX 4080 eager | RTX 4080 graph | RX 9070 XT eager | RX 9070 XT graph |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3.5-9B | Q8_0 GGUF | 50.30 | 58.97 | 19.53 | 36.98 |
| Qwen3.5-0.8B | BF16 safetensors | 31.86 | 35.42 | 14.64 | 19.27 |
| Qwen3.5-2B-FP8 | FP8 safetensors | 21.99 | 24.76 | 6.84 | 8.26 |
| SmolLM3-3B | BF16 safetensors | 11.35 | 11.60 | 10.36 | 11.84 |
| gemma-4-E2B-it | BF16 safetensors | 12.48 | 12.90 | 9.79 | 12.53 |

All ten measured eager/graph pairs produced identical token IDs; each graph
run recorded one capture and ten replays. GPU utilization before the successful
decode runs ranged from 0–22% on CUDA and was 0% on HIP.

The table uses Clumsy’s built-in matrix multiplication. To benchmark dense
projections with a vendor library, build `auto_bench` with `--features hipblaslt,ggml`
on AMD or `--features cublaslt,ggml` on NVIDIA.
On the RX 9070 XT, `hipblaslt` cut the Qwen3.5-2B-FP8 model’s BF16 vocabulary
projection from 64.3 to 1.94 ms/token. Eager decode rose from 6.84 to 11.97 tokens/s
and graph decode from 8.26 to 17.33 tokens/s, with identical IDs on this prompt.
The corresponding `cublaslt` speedup was not measured.

For **Qwen3.5-9B Q8_0**, uncached eager prefill at **512 / 2,048 tokens**
measured **2,392.19 / 2,413.37 tokens/s** on the RTX 4080 and
**832.37 / 805.96 tokens/s** on the RX 9070 XT. Pre-run utilization was 4% and
0%, respectively.

The HIP FP8 measurement uses the `gfx1201` `data` image built with
`cargo xtask amdgpu --family data --gfx gfx1201 --wave 32`. If the loader reports
`data declares no entry clumsy_fp8_block_encode_bf16`, rebuild that family and
check that `CLUMSY_KERNEL_IMAGES` points to the new image.

Two checkpoints did not produce rates because the loader rejected their weight formats:

- **Qwen3.5-9B Q4_K_M GGUF:** on both backends the reader rejected
  `output.weight`, stored as Q6_K (GGML type 14). Support for Q4_K alone is
  insufficient for this mixed-quantization file.
- **Qwen3.5-9B-fp8 safetensors:** both backends rejected `scheme_name` in the
  compressed-tensors MXFP8 configuration before execution.

## Reproduce with `auto_bench`

From the repository root, select a local GGUF file or the model directory
containing the HF safetensors and config, then select the backend. The default `decode`
command runs eager, drops the generator, then loads a fresh one for native graph
replay. It prints both rates, their ratio and whether all generated IDs match.
The two modes do not compete for GPU time or need two copies of the model in VRAM.

```sh
backend=cuda  # or hip
features="$backend,ggml"
if [ "$backend" = cuda ]; then features="$features,vendor-math"; fi
export CLUMSY_DEVICE="$backend:0"
export CLUMSY_KERNEL_IMAGES="$PWD/target/bench-images/$backend"
unset CLUMSY_GRAPH_CAPTURE  # a global 0 overrides explicit capture requests
model=/path/to/Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf  # repeat with IQ3_S

cargo build --release --locked -p clumsy-transformer --no-default-features \
  --features "$features" --example auto_bench
bench=target/release/examples/auto_bench
"$bench" decode "$model" --kv-format bf16
"$bench" prefill "$model" --kv-format bf16
```

Both commands also accept a Hugging Face model ID in the same positional argument:

```sh
cargo run --release --locked -p clumsy-transformer --no-default-features \
  --features "$features,hf-hub" --example auto_bench -- \
  decode Qwen/Qwen3.5-0.8B --kv-format bf16
```

Existing local paths take precedence. A Hub ID selects a supported model repo
with `config.json` and weights; the benchmark prints the resolved commit and
uses it for both decode runs. For a GGUF collection, select the file explicitly:

```sh
target/release/examples/auto_bench decode \
  unsloth/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf --kv-format bf16
```

This uses the `hf-hub,ggml` build above and downloads the named file to the Hub
cache. The `Q8_0` in the filename selects the weights, not the KV format.
See [Hub resolution](../models/transformers.md#hub-resolution) for loader details.

For a single decode policy, pass `--graph eager`, `--graph required` (report only
a graph measurement), or `--graph auto` (time whichever path the loader selects).
If the Auto model does not replay on this configuration, the comparison keeps the
eager rate and prints `graph_tok/s=unsupported` instead of a speedup. Model load
and execution errors still fail the benchmark. `--kv-format`
defaults to `bf16`; alternatives are `fp8`, `q8_0` and `turboquant:K:V` (each width
1–8), subject to model and backend support. `decode --help` lists the options.

**Kernel images.** Point `CLUMSY_KERNEL_IMAGES` at matching prebuilt images, or
prepare the image directory for the selected GPU first. With the [native build
toolchains](../kernels/build-configuration.md) installed, these are the settings
for this machine: libdevice on CUDA and built-in math on HIP. To benchmark
HIP with OCML instead, add `--vendor-math` to the HIP image command and
`vendor-math` to the host Cargo features; use those matching images for the run.

```sh
# CUDA (RTX 4080)
cargo xtask cuda --all-families --ggml --features vendor-math --sm 89 --ptx 8.8 --release \
  --out-dir target/bench-images/cuda

# HIP (RX 9070 XT)
cargo xtask amdgpu --all-families --ggml --gfx gfx1201 --wave 32 \
  --out-dir target/bench-images/hip
```
