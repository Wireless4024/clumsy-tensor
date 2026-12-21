# Packed GGML selection

Native CUDA/HIP GGML products use the [shared autotuner](autotune.md) to choose
a complete activation-pack, multiply and reduction recipe. The family lives in
`clumsy_kernels::packed_ggml`; the device-independent packet and preparation
rules live in `clumsy_kernels::ggml`.

Tensor enrolls the activation product only when the encoded weight view exposes
F32 reconstruction and the activation/output dtype is F32 or BF16. Cotangent
products, narrower logical weight reconstruction and other ineligible layouts
take the [dequantized dense product](../tensors/quantization.md#shared-cpucudahip-quantized-products).
A tuning scope does not change those rules.
The packed family never includes that product as a timed candidate.

## Recipes and eligibility

`PackedRecipe` describes the compiled implementation and its parameters:

| Recipe | Parameters and complete execution |
| --- | --- |
| `Mmvq` | Compiled activation columns and output rows; vector pack then vector dot |
| `Mmq` | Compiled output-channel and activation-row tile; matrix pack then whole-K product |
| `SplitK` | Matrix tile and legal partition count; pack, partial planes, then F32 reduction and final output cast |
| `StreamK` | Matrix tile, K128/K256/K512 worker and worker count; pack, worker products, then boundary-tile fixup when needed |

`PackedProduct::prepare_recipe` checks actual format, dtype, stride, logical block
alignment, index and scheduling constraints without imposing the default's
row-count or occupancy preferences. Callers still satisfy physical buffer
alignment and validity requirements under the unsafe stage contract.
Native preparation additionally checks the
selected image's instruction/wave capabilities, entry availability, launch
resources and scratch allocation. A recipe missing from the selected image is
ineligible. Context-wide hardware facts do not override the selected HIP image's
wave size.

The current built-in matrix entries have these output-channel × activation-row
tiles:

| Native image | Compiled matrix tiles |
| --- | --- |
| CUDA | 64×16 and 64×32 for all thirteen formats; 128×32 for Q8_0, Q4_K, Q5_K and IQ4_XS; and 64×64 for Q5_K, Q6_K, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS and IQ4_XS (whole-K only) |
| HIP wave32 | 64×32 for all thirteen formats |

The HIP worker uses 256 work-items per workgroup. Its matrix fragments require at least 32 activation
rows for a 64-channel tile, so it does not export the CUDA 64×16 variant. The
host's supported-tile table is a superset; native preparation still requires
every stage to exist and be launchable in the selected image.

The ordinary heuristic remains `PackedProduct::prepare`: few-row MMVQ, supported
whole tiles and the existing K128 Stream-K choice. Its row threshold, tile-width
preference and worker-fill rule choose a default; they do not prove that another
compiled recipe is illegal. Explicit bypass always uses that heuristic.

Some shapes have legal explicit recipes but no ordinary packed choice. On a
cold effort-0 call they take Tensor's dequantized dense fallback. A higher effort
can search the packed family, and a later effort-0 call can reuse that winner.
The shared tuner checks compatible records before enumerating candidates; only
`NoApplicableCandidate` exhaustion permits fallback, while actual preparation
or execution errors propagate.

K128 divides work at 128-value panel boundaries. The K256 and K512 workers use
256-aligned job boundaries; K512 processes two consecutive chunks per inner step
with a guarded final chunk. These are distinct schedules, not arbitrary edits to
the launch grid. Tile sizes and participation geometry remain compiled into the
entry. The family exposes only supported combinations and checks them again
when preparing a saved choice.

## Search effort

| Effort | Behavior |
| --- | --- |
| `Heuristic` / 0 | Reuse a compatible cached winner; otherwise prepare the ordinary default without timing |
| `Plans` / 1 | Compare legal MMVQ, whole MMQ, useful distinct static partitions, and K128/K256/K512 Stream-K at default tile geometry |
| `Parameters` / 2 | Include plan choices and supported compiled vector/matrix tile variants |
| `AbsoluteCinema` / 9 | Same completed search as level 2 |

Static partition choices derive from output tile count, K chunks and available
GPU parallelism. A one-part product is the whole-tile recipe. Candidate counts
shrink when geometry, K length, image entries or resources rule out choices.
An incumbent participates in a deeper search once and wins an exact timing tie.

Use the same Tensor scopes as other enrolled operations:

```rust,ignore
use clumsy_tensor::{do_tuning, without_tuning, TuningLevel};

let rhs = weight.permute(&[1, 0])?;
let tuned = do_tuning(TuningLevel::Parameters, || input.matmul(&rhs, None)).await?;
let ordinary = without_tuning(|| input.matmul(&rhs, None)).await?;
```

The weight in this example must already expose the intended physical F32
reconstruction. Preserve the model's reconstruction decision; do not change a
logical BF16/F16 weight view solely to admit tuning.

`without_tuning` branches before constructing an owned tuning invocation, key,
candidate list, namespace, fingerprint, disk access or timer. Effort 0 is
cache-enabled. Resource recording and native graph capture can reuse a winner
or prepare the default, but do not time a search. Prewarm shapes outside capture
when measured selection is required.

## Packing, timing and reuse

Each recipe owns its pack layout. Vector Q8 headers and matrix D4/DS4/D2S6 panels
have different scale and correction rules; their scratch is not interchangeable.
MMVQ and MMQ can also differ in format-specific integer truncation. Each retains
its existing math. The vector Q8 packer multiplies by a separately rounded
reciprocal of the scale: the hardware approximation on CUDA and `1.0 / d`
elsewhere, so a code near a half step can differ by one between backends. The
matrix packer's scale arithmetic is algebraic, and on CUDA both its multiplier
and its stored scale come from that approximation, so its scales and codes are
not bit-identical across backends either. Partitioning regroups F32
accumulation before the output cast, so recipe outputs need not be
bit-identical. Validate a forced recipe against its matching packed CPU
execution and the format's numerical contract.

Preparation resolves and retains every stage. With `without_tuning` or effort
0, [grouped projections](../tensors/quantization.md#shared-cpucudahip-quantized-products)
may share the first MMVQ pack on the same stream. A group lives inside one
forward, not across recording and capture. Graph replay runs the pack before
the projections on every step. Matrix recipes and measured searches keep
private scratch. Every timed repetition runs the complete pack/compute/fixup sequence
with current operands; packing is not hidden in untimed preparation. Scratch
allocation, input upload and host preparation remain outside the native-event
measurement. The shared scheduler holds one candidate's scratch at a time and
does not flush caches or rotate weight buffers. Resident-input selection does
not establish cold-weight or whole-model performance.

The existing execution-owner cache retains the typed family bucket. Records
contain only the recipe and completed effort. The exact key covers format,
reconstruction and activation/output dtype, shape, input strides, batch axes,
weight origin and relevant alignment classes. Raw pointers, scratch and retained
entry handles never enter the cache. Another invocation with compatible
facts rebinds its current resources before running the saved recipe.

`CLUMSY_KERNEL_AUTOTUNE_CACHE_DIR` enables the shared versioned disk namespace.
Compatibility includes the backend/GPU facts, logical GGML module, loaded image
identity, family schema and exact key. An independent effort-0 process can load
a completed winner and run without measurements. Missing, incompatible or
unpreparable records fall back through the ordinary selection path.

Ordinary selection uses exact invocation keys. Optional
[sparse profiles](autotune.md#sparse-shape-profiles) reuse the same recipe and
preparation interface, either for explicit activation rows or a proven
[model input coordinate](autotune.md#model-input-coordinate-profiles).
Predicted recipes are validated at the actual invocation and do not install
inferred measurements or cross-shape exact winners.

## Build and qualify

Build the GGML image explicitly with the target's normal artifact command:

```sh
cargo xtask cuda --family ggml --sm 89 --ptx 8.8 --release
cargo xtask amdgpu --family ggml --gfx gfx1201 --wave 32
```

Use the actual selected GPU target. See [Tensor quantization](../tensors/quantization.md)
for image loading and matching DATA/NN support images, and
[packed matmul diagnosis](../development/quantized-matmul-tuning.md) for numerical
and timing boundaries. The `packed_autotune` Tensor integration target separates
candidate correctness, Tensor scope/capture, process persistence and timing
checks so each can be run against explicitly selected artifacts.
