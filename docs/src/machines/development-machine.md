# Development machine

| Component | Configuration |
| --- | --- |
| CPU | AMD Ryzen 9 9950X3D2, 16 cores / 32 threads. PBO: curve −25, clock +50 MHz; L3 as NUMA enabled. |
| Memory | 4 × 32 GB DDR5-5600 ECC (`KSM56E46BD8KM-32HA`), running at 3600 MT/s with ECC enabled. |
| Motherboard | ASUS ProArt X670E |
| PCIe slot 1 | ASUS Prime Radeon RX 9070 XT OC Edition, PCIe 5.0 ×8 |
| PCIe slot 2 | MSI GeForce RTX 4080 16 GB VENTUS 3X OC, PCIe 4.0 ×8 |

## Portable inference throughput

The RTX 4080 (CUDA) and RX 9070 XT (HIP) ran one at a time with resident
weights and one generation lane. Both used `auto_bench` in release mode,
Clumsy's `Fast` numerical policy and the same 22 embedded kernel archives as
`clumsy-inference`. The NVIDIA driver compiled the archived `sm_89` PTX;
HIP loaded the `gfx1201` wave32 code objects. Rates are **tokens per second**.

Checkpoint links point to the measured revisions. The Qwen3.8-27B GGUFs are
from **ISTA-DASLab**; the Qwen3.5-9B and Gemma GGUFs are from **Unsloth**.
The **weights** identify the checkpoint. The **KV cache** controls how the
decoder stores attention keys and values. TurboQuant K6/V4 uses six bits for
keys and four for values.

## WikiText generation

These rates use the kernels at `74f7979d`, without cooperative BF16 GEMV
or shared MMVQ activation packs.

Each model's tokenizer encodes the [WikiText-103 raw test split][wiki] without
chat formatting or added special tokens. The first 512 tokens of each of six
equal-length token ranges supply one warmup and five measured prompts. Each
prompt starts uncached and generates 128 greedy tokens, ignoring EOS. WikiText
supplies the prompt, **not** the continuation.

Read each cell as **baseline (MTP/DSpark)**. Bold marks the fastest rate in
that cell. A dash means no measurement for that drafter or execution mode.
All three rates count emitted tokens after the first: 635 tokens divided by
the total decode time across the five prompts. A drafted rate requires actual
multi-row verification, and a graph rate requires replay during decode, on
verification steps when drafting. FP8 KV shares scales across positions and
does not support verification of a speculative prefix.

| Checkpoint | Weights | KV cache | CUDA eager | CUDA graph | HIP eager | HIP graph |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [Qwen3.8-27B][iq2] | IQ2_S | BF16 | 21.0 (**32.7**/—) | 23.9 (**35.9**/—) | 8.6 (**14.7**/—) | 14.8 (**22.9**/—) |
| [Qwen3.8-27B][iq2] | IQ2_S | FP8 | **19.5** (—/—) | **22.2** (—/—) | **8.2** (—/—) | **14.2** (—/—) |
| [Qwen3.8-27B][iq2] | IQ2_S | Q8_0 | 20.5 (**30.1**/—) | 22.7 (**32.7**/—) | 8.3 (**15.0**/—) | 14.7 (**23.0**/—) |
| [Qwen3.8-27B][iq2] | IQ2_S | TurboQuant K6/V4 | 19.5 (**30.6**/—) | 21.9 (**31.6**/—) | 8.3 (**14.5**/—) | 14.2 (**22.2**/—) |
| [Qwen3.8-27B][iq3] | IQ3_S | BF16 | 18.4 (**29.9**/—) | 21.3 (**32.2**/—) | 8.3 (**14.6**/—) | 14.3 (**22.6**/—) |
| [Qwen3.8-27B][iq3] | IQ3_S | FP8 | **17.5** (—/—) | **20.0** (—/—) | **7.8** (—/—) | **13.5** (—/—) |
| [Qwen3.8-27B][iq3] | IQ3_S | Q8_0 | 18.6 (**29.4**/—) | 20.4 (**31.3**/—) | 8.4 (**14.4**/—) | 14.2 (**21.9**/—) |
| [Qwen3.8-27B][iq3] | IQ3_S | TurboQuant K6/V4 | 16.9 (**28.9**/—) | 19.5 (**31.5**/—) | 8.1 (**14.3**/—) | 13.9 (**21.9**/—) |
| [Qwen3.5-9B][q9q8] | Q8_0 | BF16 | 51.6 (**87.3**/—) | 60.8 (**99.9**/—) | 19.6 (**34.5**/—) | 40.0 (**61.2**/—) |
| [Qwen3.5-9B][q9q4] | Q4_K_M | BF16 | 71.9 (**107.1**/—) | 89.9 (**121.7**/—) | 21.3 (**34.5**/—) | 49.0 (**59.3**/—) |
| [Qwen3.5-0.8B][q08] | BF16 | BF16 | 109.0 (**206.8**/—) | 144.3 (**247.1**/—) | 35.0 (**65.3**/—) | 65.3 (**100.9**/—) |
| [Qwen3.5-2B][qwen35-2b-fp8] | FP8 | BF16 | 23.3 (49.7/**51.4**) | 26.0 (**54.8**/53.3) | 12.0 (**25.7**/25.4) | 17.1 (33.9/**34.6**) |
| [SmolLM3-3B][smol] | BF16 | BF16 | 58.3 (**71.5**/68.5) | **62.8** (—/—) | 22.0 (**26.6**/24.2) | **30.8** (—/—) |
| [Gemma 4 E2B IT][gemma] | BF16 | BF16 | **56.7** (—/—) | **64.6** (—/—) | **18.0** (—/—) | **31.5** (—/—) |
| [Gemma 4 E2B IT][gemma-q8] | Q8_0 | BF16 | **80.7** (—/—) | — | **21.1** (—/—) | — |

MTP was faster than the same-mode baseline in all 42 measured comparisons
(1.21–2.14×). SmolLM3 replayed ordinary decode but not verification. The
Gemma GGUF ran eagerly on both GPUs.

**These are speed measurements, not an output-equivalence test.** Across
the 128-token continuations, graph matched eager exactly in 140/140 ordinary,
90/100 MTP and 10/10 DSpark comparisons. The ten MTP mismatches were the two
Qwen3.5-9B GGUFs on CUDA. Compared with ordinary decode in the same mode, MTP
matched 50/210 continuations and DSpark 7/30. One different token counts as
a different continuation.

The December 16, 2026 (UTC) runs shared the machine. Pre-launch GPU utilization
was 1–33% on CUDA and 0% on HIP. A low-priority CPU build overlapped parts
of the IQ3_S FP8 and IQ2_S Q8_0 measurements.

### Draft checkpoints

- Qwen3.8-27B uses the [last BF16 shard][mtp27] containing all 15 `mtp.*`
  tensors. Both Qwen3.5-9B GGUFs use the [9B BF16 checkpoint][mtp9].
- Qwen3.5-0.8B uses its own head. The 2B FP8 **weights** use the
  [2B BF16 head][mtp2] and [DSpark v2][dspark2] in separate runs.
  Qwen MTP proposes up to two tokens per round, DSpark up to four.
- SmolLM3 uses local `wikitext103-baseline-v1` heads trained on the WikiText
  training split, not bundled with the public target. Its MTP head proposes
  one token and DSpark up to two. No Gemma assistant was supplied.

## Streaming API comparison

Both `clumsy-inference` (`74f7979d`) and [llama-server][llama-server]
(`ef7927ca`) served the same [Qwen3.8-27B IQ3_S][iq3] GGUF with BF16 KV,
resident weights, one lane, a 1,024-token context and no drafting. Each
server received the same [Chat Completions](../inference/responses.md#chat-completions)
messages over loopback: one warmup and three measured requests to write a
story from voyage notes. Both reported 512 uncached input tokens and 128
output tokens per request. The generated stories differed.

Pairs are **Clumsy / llama.cpp**. The ratio is **Clumsy decode time divided
by llama.cpp decode time** on the same GPU. First content is the mean time
from sending the request to receiving nonempty text. Decode counts the next
381 tokens over the combined first-to-last text intervals. End-to-end counts
all 384 tokens from request start through `[DONE]`, excluding the warmup.

| GPU | Temperature | Decode (tok/s) | Time ratio | First content (ms) | End-to-end (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CUDA | 0 | 21.28 / 46.10 | 2.17× | 765 / 298 | 19.01 / 41.93 |
| CUDA | 0.7 | 20.78 / 44.15 | 2.12× | 745 / 292 | 18.67 / 40.40 |
| HIP | 0 | 14.28 / 38.48 | 2.69× | 1651 / 466 | 12.14 / 33.98 |
| HIP | 0.7 | 13.91 / 36.43 | 2.62× | 1627 / 463 | 11.90 / 32.40 |

Both servers replayed native graphs. Clumsy's workload observer counted one
capture and 507 replays across the four requests in each run. Native launch
counters confirmed repeated CUDA and HIP graph launches in llama.cpp. Client
and server decode rates agreed within 0.01 tok/s for every measured request.
Pre-launch utilization was 1–16% on CUDA and 0% on HIP (December 16, 2026 UTC).

At temperature zero, Clumsy selects the maximum on the GPU and reads back
one token ID. At 0.7 it transfers the logits row for CPU sampling. The sampled
requests used seed 42 and `top_p=1`, with `--top-k 0 --min-p 0` on llama.cpp.
Clumsy took 1.14 ms more per token on CUDA and 1.87 ms more on HIP in this
mode. These are whole-request decode differences, not isolated copy timings.

For context, [llama-bench][llama-bench] ran at 46.20 tok/s on CUDA and
37.44 tok/s on HIP for 128 synthetic steps at depth 512. It synchronizes
after every step but chooses the next ID independently of the logits.
The [server sampler][llama-sampler] also synchronizes. Skipping sampling in
the synthetic benchmark does not explain the gap between the two APIs.

## Synthetic regression benchmarks

These single measurements at `74f7979d` on December 16, 2026 (UTC) disable
drafting. The GPUs were not isolated. Pre-launch utilization ranged from 0–89%
on CUDA and 0–78% on HIP; some samples immediately followed the previous run.

- **Warmed decode:** the prompt `[1, 2, 3, 4]` generates 12 tokens, ignoring EOS.
  Only the last ten steps count. This excludes model loading, prefill and the
  first decode step, where graph capture can occur.
- **Uncached prefill:** each length runs once to warm up and once for timing,
  evicting the prompt prefix before both runs. The timer includes processing
  the entire prompt in 512-token chunks and returning the first generated token.
  Native graph replay is off.

### Qwen3.8-27B GGUF: warmed decode

The same [IQ2_S][iq2] and [IQ3_S][iq3] files are used for prefill below.

| Weights | KV cache | CUDA eager | CUDA graph | HIP eager | HIP graph |
| --- | --- | ---: | ---: | ---: | ---: |
| IQ2_S | BF16 | 19.93 | 23.20 | 8.54 | 15.14 |
| IQ2_S | FP8 | 19.93 | 22.82 | 8.14 | 14.11 |
| IQ2_S | Q8_0 | 20.17 | 21.12 | 8.72 | 14.98 |
| IQ2_S | TurboQuant K6/V4 | 13.22 | 21.53 | 8.27 | 14.41 |
| IQ3_S | BF16 | 19.04 | 21.94 | 8.35 | 14.58 |
| IQ3_S | FP8 | 18.68 | 21.01 | 8.09 | 13.76 |
| IQ3_S | Q8_0 | 19.48 | 22.09 | 7.84 | 14.60 |
| IQ3_S | TurboQuant K6/V4 | 18.64 | 20.79 | 8.29 | 12.50 |

For each weight file on each GPU, all four KV formats produced the same 12 IDs
in both modes. Each of the 16 graph runs recorded one capture and ten replays;
eager recorded neither. This checks replay consistency on one short prompt, not
quantization accuracy or how much context fits in VRAM.

### Qwen3.8-27B GGUF: uncached prefill

| Weights | KV cache | CUDA 512 | CUDA 2,048 | HIP 512 | HIP 2,048 |
| --- | --- | ---: | ---: | ---: | ---: |
| IQ2_S | BF16 | 657.26 | 638.43 | 297.71 | 289.54 |
| IQ2_S | FP8 | 618.43 | 559.16 | 290.68 | 281.51 |
| IQ2_S | Q8_0 | 624.59 | 642.99 | 293.34 | 284.58 |
| IQ2_S | TurboQuant K6/V4 | 624.80 | 616.52 | 279.90 | 271.60 |
| IQ3_S | BF16 | 703.39 | 697.01 | 313.59 | 307.33 |
| IQ3_S | FP8 | 688.66 | 679.91 | 307.66 | 293.08 |
| IQ3_S | Q8_0 | 699.17 | 690.65 | 312.24 | 300.68 |
| IQ3_S | TurboQuant K6/V4 | 535.86 | 632.96 | 297.31 | 282.95 |

### Other checkpoints with BF16 KV

These are warmed decode rates. The weight format varies; the KV cache stays BF16.

| Checkpoint | Weights | CUDA eager | CUDA graph | HIP eager | HIP graph |
| --- | --- | ---: | ---: | ---: | ---: |
| [Qwen3.5-9B][q9q8] | Q8_0 GGUF | 52.92 | 62.48 | 19.99 | 40.76 |
| [Qwen3.5-9B][q9q4] | Q4_K_M GGUF | 68.45 | 90.79 | 19.62 | 48.61 |
| [Qwen3.5-0.8B][q08] | BF16 safetensors | 108.44 | 148.10 | 33.77 | 64.49 |
| [Qwen3.5-2B][qwen35-2b-fp8] | FP8 safetensors | 23.50 | 26.79 | 11.96 | 17.14 |
| [SmolLM3-3B][smol] | BF16 safetensors | 58.55 | 64.50 | 22.52 | 31.23 |
| [Gemma 4 E2B IT][gemma] | BF16 safetensors | 57.17 | 50.76 | 18.21 | 31.10 |
| [Gemma 4 E2B IT][gemma-q8] | Q8_0 GGUF | 88.97 | — | 21.91 | — |

All 12 available eager/graph pairs matched on token IDs, with one capture and
ten replays per graph run. A dash means the Gemma GGUF did not replay on that
backend. Both Gemma checkpoints generated token ID `106` throughout. With BF16
weights on CUDA, replay was slower than eager in this sample.

For Qwen3.5-9B Q8_0, uncached prefill at **512 / 2,048 tokens** measured
**2,633.38 / 2,580.11** tokens/s on CUDA and **831.27 / 831.39** on HIP.

The [Qwen3.5-9B MXFP8 safetensors checkpoint][q9mx] produced no rate on either GPU.
The loader rejected `scheme_name` in its compressed-tensors configuration
before execution. This is a weight-loading limitation, not an FP8 KV failure.

## Reproduce with `auto_bench`

Use `cuda.tar.zst` and `hip.tar.zst` from the **same inference build**. These
collections contain the [distribution archives](../kernels/build-configuration.md#distribution-archives)
and their receipts. Unpack the outer collections only: the benchmark embeds the
compressed per-family archives, not a directory of loose kernels.

From the repository root, set `dist` to the directory containing both downloads.
Use a clean shell without per-family HIP overrides and CMake with Zstandard support.

```sh
dist=/absolute/path/to/downloads
mkdir -p target
export CLUMSY_KERNEL_BUNDLE="$(mktemp -d "$PWD/target/bench-kernels.XXXXXX")"
for backend in cuda hip; do
  cmake -E chdir "$CLUMSY_KERNEL_BUNDLE" cmake -E tar xf "$dist/$backend.tar.zst"
done

unset CLUMSY_KERNEL_IMAGES CLUMSY_GRAPH_CAPTURE
export CLUMSY_CUDA_PORTABLE=1 CLUMSY_CONFIG_SET=clumsy.numerical.policy=Fast
export CLUMSY_BUNDLE_SMS=75,80,86,87,88,89,90,100,103,110,120
CARGO_PROFILE_RELEASE_DEBUG=none CARGO_PROFILE_RELEASE_STRIP=debuginfo \
  cargo build --release --locked -p clumsy-transformer --no-default-features \
  --features cuda,hip,ggml,hf-hub,parquet --example auto_bench
```

Run one GPU at a time with the same executable. Use the linked checkpoint files
and [test split][wiki]. For the 27B measurements, repeat with the other GGUF and
then with `CLUMSY_DEVICE=hip:0`. Keep the donor's `config.json` beside its shard.

```sh
export CLUMSY_DEVICE=cuda:0 CLUMSY_DEVICE_LOCK=wait
bench=target/release/examples/auto_bench
model=/path/to/Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf
test_split=/path/to/wikitext-103-raw-v1/test-00000-of-00001.parquet
head=/path/to/Qwen3.8-27B/model-00018-of-00018.safetensors
for kv in bf16 q8_0 turboquant:6:4; do
  "$bench" wikitext "$model" --dataset "$test_split" --kv-format "$kv" --mtp-model "$head"
done
"$bench" wikitext "$model" --dataset "$test_split" --kv-format fp8
```

Use `--mtp` for an embedded head or `--mtp-model` for an external file,
index or directory. Add `--dspark-model` to compare a second drafter against
the same control. Omit `--spec-draft-n-max` for the per-head defaults.
Prompts default to `--samples 5 --prompt-tokens 512 --output-tokens 128`.
For a UTF-8 text file rather than Parquet, join the `text` rows in order with
two newlines between rows to reproduce the same offsets.

Loading GGUF weights and reconstructing the tokenizer are separate operations.
The embedded tokenizer reader supports `gpt2` with the `qwen35` pre-tokenizer.
For SmolLM3 or Gemma GGUF, provide the matching `--tokenizer tokenizer.json`.
The [Unsloth tokenizer][gemma-tokenizer] used for Gemma Q8_0 matches all 262,144
token IDs and 514,906 merges in the GGUF.

```sh
"$bench" wikitext /path/to/Qwen3.5-2B-FP8 --dataset "$test_split" \
  --mtp-model /path/to/Qwen3.5-2B --dspark-model /path/to/Qwen3.5-2B-DSpark-v2
"$bench" wikitext /path/to/gemma-4-E2B-it-Q8_0.gguf --dataset "$test_split" \
  --tokenizer /path/to/unsloth/gemma-4-E2B-it/tokenizer.json
```

The detailed output includes prefill, time to first token, mean time per
subsequent token, end-to-end throughput, proposal and acceptance counts,
verification rounds, replay counts and speedup over the same-mode control.
`sampled_peak_device_mib` is the largest **device-wide** reading after a
measured prompt, not a process peak. `same_ids` compares complete greedy
continuations with the control; `same_eager_ids` compares graph with eager
for the same drafter. Multi-row verification can round differently from
single steps, so throughput alone does not establish output equivalence.

For the synthetic regression checks:

```sh
for kv in bf16 fp8 q8_0 turboquant:6:4; do
  "$bench" decode "$model" --kv-format "$kv"
  "$bench" prefill "$model" --kv-format "$kv"
done
```

`decode` runs eager first, then reloads the same model for graph replay. It
reports both rates and `same_ids`, or `graph_tok/s=unsupported` if no replay
occurred. To select one policy, pass `--graph eager`, `--graph required` or
`--graph auto`. A load or execution error is not a throughput result.

These commands accept a [Hub model ID](../models/transformers.md#hub-resolution)
or an explicit file in a GGUF collection. Local paths take precedence. This is
the Gemma GGUF used above, pinned to its Hub revision. The download selects
Q8_0 **weights**; `--kv-format` selects a BF16 **cache**.

```sh
revision=0314792d7f1f7e229411f620751375812bb9faf2
"$bench" decode \
  "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/$revision/gemma-4-E2B-it-Q8_0.gguf" \
  --kv-format bf16
```

### Fixed IDs for `llama-bench`

`forward --tokens FILE` reads a JSON array of ID arrays. The first is a
warmup. The others must have equal lengths, each longer than `--depth`.
With depth zero, it times the whole prompt in chunks of up to 512. With a
positive depth, it prefills that many tokens outside the timer and times
the remaining IDs one at a time. The default path copies the last logits
row of each batch to the host as FP32, with no sampling.

Use a fresh [llama-bench][llama-bench] process per case. This example
reproduces its Linux glibc `rand()` stream for the Qwen GGUFs. For Gemma
set `vocab, bos = 262144, 2`. The generation loop draws one extra ID after
the last step, and the three timed suffixes share the same prefix.

```sh
inputs=$(mktemp -d "$PWD/target/bench-ids.XXXXXX")
python3 - "$inputs" <<'PY'
import ctypes, json, pathlib, sys
out = pathlib.Path(sys.argv[1])
libc = ctypes.CDLL(None)
vocab, bos = 248320, None

def ids(n):
    return [bos if i == 0 and bos is not None else libc.rand() % vocab for i in range(n)]

def generation(n):
    tokens = ids(n)
    libc.rand()
    return tokens

for n in (512, 2048):
    libc.srand(1)
    (out / f"pp{n}.json").write_text(json.dumps([ids(n) for _ in range(4)]))
libc.srand(1)
warmup, prefix = generation(1), ids(512)
rows = [warmup] + [prefix + generation(128) for _ in range(3)]
(out / "tg128.json").write_text(json.dumps(rows))
PY
```

Use the local GGUF from the build example and a `llama-bench` built for the
same GPU. Set both cache types to `q8_0` for Q8_0. For FP8 use `fp8` in
Clumsy and `f8_e4m3` in llama.cpp. Keep all other settings fixed.

```sh
llama=/path/to/bin/llama-bench
kv=bf16
ref_kv=bf16
unset GGML_CUDA_DISABLE_GRAPHS CLUMSY_GRAPH_CAPTURE
reference() {
  "$llama" -m "$model" -ngl 999 -fa on -ctk "$ref_kv" -ctv "$ref_kv" \
    -b 512 -ub 512 -r 3 -o json -v "$@"
}
for n in 512 2048; do
  GGML_CUDA_DISABLE_GRAPHS=1 reference -p "$n" -n 0 -d 0
  "$bench" forward "$model" --kv-format "$kv" --tokens "$inputs/pp$n.json"
done
reference -p 0 -n 128 -d 512
"$bench" forward "$model" --kv-format "$kv" --tokens "$inputs/tg128.json" \
  --depth 512 --graph-feedback
```

`--graph-feedback` requires a positive depth. Prefill emits the first
forced ID. Each timed step consumes one suffix ID; the last produces an
unused token. The benchmark checks every feedback ID and reports captures
and replays per sample. `unavailable=no_decode_replay` is not a timing.
Omit `--graph-feedback` for a raw supplied-ID decode through host logits,
not a measurement of the generator's replay path.

[llama-server]: https://github.com/ggml-org/llama.cpp/tree/ef7927ca1fc26053df1b433f57eb703191150fe7/tools/server
[llama-bench]: https://github.com/ggml-org/llama.cpp/blob/ef7927ca1fc26053df1b433f57eb703191150fe7/tools/llama-bench/llama-bench.cpp#L2169-L2193
[llama-sampler]: https://github.com/ggml-org/llama.cpp/blob/ef7927ca1fc26053df1b433f57eb703191150fe7/common/sampling.cpp#L614-L660
[wiki]: https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1/test-00000-of-00001.parquet
[iq2]: https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF/blob/d562806dbafae37109975e970aae91b43e73b440/Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf
[iq3]: https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF/blob/d562806dbafae37109975e970aae91b43e73b440/Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf
[q9q8]: https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/blob/3885219b6810b007914f3a7950a8d1b469d598a5/Qwen3.5-9B-Q8_0.gguf
[q9q4]: https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/blob/3885219b6810b007914f3a7950a8d1b469d598a5/Qwen3.5-9B-Q4_K_M.gguf
[q08]: https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17
[qwen35-2b-fp8]: https://huggingface.co/surogate/Qwen3.5-2B-FP8/tree/c11f46d26e90d3ec37b858163849983c45957d73
[smol]: https://huggingface.co/HuggingFaceTB/SmolLM3-3B/tree/a07cc9a04f16550a088caea529712d1d335b0ac1
[gemma]: https://huggingface.co/google/gemma-4-E2B-it/tree/4adf15748de9e1a0097b6274cee9c15836c41c37
[gemma-q8]: https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/blob/0314792d7f1f7e229411f620751375812bb9faf2/gemma-4-E2B-it-Q8_0.gguf
[gemma-tokenizer]: https://huggingface.co/unsloth/gemma-4-E2B-it/blob/d36bdd3855c82a6a1a23f7c459b749f5724ae75d/tokenizer.json
[q9mx]: https://huggingface.co/Hyper-AI/Qwen3.5-9B-fp8/tree/83d256364f0daeacbcb0ce02c39d3a3101752477
[mtp27]: https://huggingface.co/Qwen/Qwen3.8-27B/blob/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0/model-00018-of-00018.safetensors
[mtp9]: https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a
[mtp2]: https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc
[dspark2]: https://huggingface.co/rasyosef/Qwen3.5-2B-DSpark-v2/tree/9e50f02cf757e3693170b84982c7f2f9260371de
