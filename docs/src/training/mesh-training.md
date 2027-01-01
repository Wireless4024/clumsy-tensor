# Training a mesh program in windows

A [mesh program](../tensors/mesh.md) that trains runs each step in a window:
every process computes its part, and the step is applied by all of them or by
none. `clumsy_nn::mesh::Trainer` uses the same window protocol on one owner,
on the slices or [stages](#qwen35-text-on-stages) of one gang and in a
[job of several gangs](../runtime/gangs.md#run-several-gangs-as-one-job).
In the last case each gang runs one replica. [Where the weights can live](#bind-the-weights)
depends on which exchanges the processes support.

For a browser CPU, the [standalone ZeRO-1 example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/browser_mesh/README.md)
uses `Trainer::new`, `At::inputs` and `Trainer::step` with two replicas in
one worker, two workers or two browsers. The driver keeps state in memory.
The launcher, pipelines, logs and checkpoint lineage below are native only.

```rust
use clumsy_nn::mesh::{At, Decision, Lineage, Position, Seat, Trainer};

// One seat for each coordinate this process runs: the store of what the
// coordinate holds, the store its optimizer keeps its state in, and the
// optimizer.
let seats: Vec<_> = held
    .into_iter()
    .map(|(coord, model, state, adam)| Seat::new(coord, model, state, adam))
    .collect::<Result<_>>()?;
// The lineage of the job, or the directory a process alone keeps one in.
let lineage = Lineage::enter(&world, directory.as_deref())?;
// `samples` is the label of the row's input of samples, counted along axis 0.
let mut trainer = Trainer::resume(&world, seats, &samples, 0, &lineage).await?;
world.start().await?;

let until = Position { version: 1000, cursor: data_len };
let each = async |at: &At<'_, f32>| {
    let batch = samples_of(at.coord(), at.samples())?;
    let inputs = at.inputs(|_| Ok(Some(batch.clone())))?;
    let run = follow(&plan, at.coord(), at.pass(), &device, world.exchange(), inputs, block).await?;
    let (sum, seed) = loss_of(&run)?;
    at.loss(sum);
    at.backward(run, [Some(seed)], 0).await // no extra GPU memory for prepared gradients
};
while let Some(settled) = trainer.step(until, &plan, &each).await? {
    println!("window {} {:?} at {:?}", settled.window, settled.verdict, settled.at);
    if settled.verdict == Decision::Commit && settled.at.version % 100 == 0 {
        let Some(saved) = trainer.checkpoint(Duration::from_secs(120)).await? else { break };
        if let Err(reason) = saved.kept {
            anyhow::bail!("checkpoint {} was not marked: {reason}", saved.window);
        }
    }
}
world.finish().await?;
```

Each `step` is one window. Pass the agreed plan that `each` follows. Before
calling `each`, the driver checks that the sealed gangs still hold every
stored range of every named input, even without a lineage. Samples can be
divided up again. A surviving copy or pin is enough for a weight, but losing
the only owner of a shard or a pinned weight stops the attempt.

The driver calls `each` once for every coordinate
the process runs, all of them together, because a coordinate waits for its
peers inside the row. Inside it the program follows its row under `at.pass()`
on the samples of `at.samples()`, and hands the run and its seeds to
`at.backward`. A pipeline calls `Pipeline::run` instead, once for the window.

Bind parameters when declaring the inputs, not again on the way back.
`at.inputs` looks them up in this seat's store and calls the closure only
for unnamed operands (here just the samples). The row identifies the gradients
returned to this seat. The optimizer keeps only those for parameters it updates.

A run that keeps nothing is built with
`Trainer::new(&world, seats, &samples, 0, Position::default())` and enters no
lineage: it has no log and takes no checkpoint.

## Bind the weights

[Select weights](resident-models.md#select-full-rank-weights) before choosing
their [placement](optimizers.md#values-held-in-parts). For a shared trainable
norm, pin storage to one slice of replica 0 and replicate the compute view:

```rust,ignore
use clumsy_tensor::mesh::{GradientPlacement, MeshAxis, MeshCoord, MeshLayout, Spread};

let owner = MeshLayout::at(mesh, MeshCoord::ORIGIN)?;
let compute = owner.clone()
    .across(MeshAxis::Replica, Spread::Replica)?
    .across(MeshAxis::Slice, Spread::Replica)?;
let norm = norm.place(owner.clone(), GradientPlacement::Via(owner), compute)?;
```

Only the owner loads the norm, holds its moments and updates it on `Commit`.
Each forward broadcasts its current value to the corresponding slots of the
[sealed gangs](../tensors/mesh.md#replicas-in-gangs), then across slices.
Backward sums distinct contributions, not identical copies of a gradient.
A matrix can instead have one owner per slice, still on replica 0, or
[one owner per shard](#shard-weights-across-replicas). Use `AdamW::for_seat`
when updates follow storage. Even a seat with no updates follows the schedule
and advances its step on `Commit`. See the [two-window CPU example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/tests/common/full_rank.rs).

Use `Trainer::resume` to [keep a lineage](#keep-a-lineage-and-go-on-from-a-checkpoint),
even when the seats own different parameters. An explicit data-parallel
`InputBinding` using `GradientPlacement::Via` with the same replicated
layout as storage steps a separate copy per replica.

### Shard weights across replicas

Use **ZeRO-1** to split AdamW's moments when each replica can still hold
the weights and gradients. **ZeRO-2** also splits the gradients, and
**ZeRO-3** splits all three. Each range has one updater. For example, cut a matrix's
columns 3:1 independently of the sample split:

```rust,ignore
use clumsy_tensor::mesh::GradientPlacement::{Replicated, Sharded, Via};

let pieces = std::sync::Arc::new(PieceMap::from_shares(width, &[3, 1])?);
let update = compute.clone().across(MeshAxis::Replica, Spread::Shard {
    tensor_axis: 1, pieces,
})?;
let (storage, gradient) = match stage {
    1 => (compute.clone(), Replicated { update }),
    2 => (compute.clone(), Sharded { update }),
    3 => (update.clone(), Via(update)),
    _ => unreachable!(),
};
let gate = gate.place(storage, gradient, compute)?;
```

The [MLP example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/examples/zero.rs)
uses `AdamW::for_mesh(parameters, config, schedules, options, state, &plan, coord)`
with dense F32 moments and no master copy. For stages 1 and 2 build the optimizer
this way and step it through `Trainer`, not `AdamW::step`. The plan tells
AdamW which ranges to keep even when the stored weight is whole.
On `Commit`, each owner packs and steps its pieces one weight at a time,
then gathers the updated pieces into every replica. `Skip` and `Void`
publish nothing.

- **ZeRO-1:** Backward all-reduces the gradient as in replicated training.
  Every replica checks and retains the entire sum until the decision. Only
  on `Commit` does it cut the gradient to match its two moment buffers.
- **ZeRO-2:** Forward and backward read the resident weight. Immediately
  after each local derivative, a reduce-scatter sums the terms for each
  owner's range. Only those reduced pieces accumulate, even for a tied
  weight.
- **ZeRO-3:** Each use gathers a weight, discards it and gathers it again
  to replay the operation for backward. The same reduce-scatter sends
  gradients to the owners. They can step the stored pieces in place.

The block's `linear`, `linear_partial`, `mul` and `add` uses and the decoder's
[`local` operations](../tensors/mesh.md#declaring-a-local-operation) contribute
a partial sum across replicas and match the weight's compute layout on other axes.
ZeRO-2 requires such uses; other operations or returning the weight as an
output are refused. ZeRO-3 can materialize a whole replica for such a run.
With several slices, cut the inner dimension across slices and width across
replicas. To broadcast a scale vector from slice 0, pin storage there.
Pin the update there too for stages 1 and 2. For ZeRO-3 spread the gradient
across slices so the scale shard is broadcast before the gather.

All three stages need every gang. Losing one before the verdict voids the window;
the next row cannot run without the missing owner. If an exchange of
committed weights fails, stop and resume from a complete checkpoint, not
the partially updated stores. A checkpoint can restore under another legal cut.

For CPU only, omit both `--features cuda,hip` and `--setting devices=cuda+hip`.
For two cards, set `CLUMSY_KERNEL_IMAGES` to a directory of matching
[CUDA](../backends/cuda.md#toolchain-and-images) and [HIP](../backends/hip.md#build-images-for-your-gpu)
images before launching the job.

```sh
cargo build --locked -p clumsy-runtime -p clumsy-nn --no-default-features --features cuda,hip \
  --bin clumsy-gang --example zero
CLUMSY_DEVICE_LOCK=wait target/debug/clumsy-gang --slots 1 --gangs 2 \
  --rendezvous-deadline-ms 300000 --setting shares=1:2 --setting devices=cuda+hip \
  -- target/debug/examples/zero
```

Each gang prints local payload bytes, median synchronized window time
and the largest absolute difference from replicated training over its
weights, gradients and both moments. All four runs start with the same
samples and weights. Times include forward, backward, communication, the
verdict and update. They exclude initialization, readback and one extra
window on the final weights that checks gradients without taking a step.

One local run of the commands above, using 96 F32 rows of width 128 and
inner width 256, gave these medians in milliseconds over nine windows
after two warmups. The CPU column is a two-process CPU job. The card column
is one job with CUDA `sm_89` on gang 0 and HIP `gfx1201` on gang 1.

| Gang (rows) | Mode | Parameter / gradient / dense moment bytes | CPU (ms) | Card (ms) |
| --- | --- | ---: | ---: | ---: |
| 0 (32) | Replicated | 393728 / 393728 / 787456 | 22.045 | 5.394 |
| 0 (32) | ZeRO-1 | 393728 / 393728 / 590592 | 23.138 | 6.657 |
| 0 (32) | ZeRO-2 | 393728 / 295296 / 590592 | 24.900 | 7.863 |
| 0 (32) | ZeRO-3 | 295296 / 295296 / 590592 | 30.707 | 9.828 |
| 1 (64) | Replicated | 393728 / 393728 / 787456 | 22.047 | 5.385 |
| 1 (64) | ZeRO-1 | 393728 / 393728 / 196864 | 23.130 | 6.666 |
| 1 (64) | ZeRO-2 | 393728 / 98432 / 196864 | 24.884 | 7.876 |
| 1 (64) | ZeRO-3 | 98432 / 98432 / 196864 | 30.678 | 9.828 |

All three stages matched replication exactly within each job. The comparison
is not between CPU and GPU. ZeRO-1 checks all 98,432 weights and reduced
gradients on **each** replica. Both moment buffers cover indices 0–95 on
gang 0 and 96–127 on gang 1 along the width axis. ZeRO-2 also checks the entire weight.
The sums here use the same gang order; a different device doing an update
need not round identically in general.

These are tensor payloads, including gradients held before the verdict,
not peak device memory. Allow room for activations, each use's temporary
gradient, host transfers and the current weight's packed and gathered
pieces. Compared with ZeRO-2, ZeRO-1 kept an extra 98,432 gradient bytes on
gang 0 and 295,296 on gang 1. When that space was available it took about 7%
less time on CPU and 15% less on the cards, but replication was faster still.
These are default-profile measurements of a small block on a shared machine,
not a throughput prediction for a decoder.

## Qwen3.5 text on slices

Use [`qwen3_5::mesh::Training`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/src/qwen/qwen3_5/mesh.rs)
for full sequences from dense HF safetensors. Keep one stage. Give `Slices`
four `PieceMap`s: vocabulary rows, KV heads, delta key heads and MLP neurons.
Unequal cuts are fine. Each KV head takes its queries and gates with it;
each delta key takes its value heads, including their sections in the packed
projection and convolution. The decoder adds an output bias or residual only
after summing the slices. A tied head uses the embedding's parameter and cut.

Split sequences between gangs independently of the weights. For example,
give two gangs one and two sequences, but three quarters and one quarter
of the hidden width to update. Use `MatrixPlacement::Zero1`, `Zero2` or
`Zero3` for the [three stages](#shard-weights-across-replicas):

```rust,ignore
let samples = PieceMap::from_shares(3, &[1, 2])?;
let width = PieceMap::from_shares(config.embedding.hidden_size, &[3, 1])?;
let policy = Weights {
    selection,
    matrices: Some(MatrixPlacement::Zero3(width.into())),
    ..Default::default()
};
let decoder = Training::declare(config, &archive, mesh, samples, length, &cuts, &policy).await?;
world.agree(decoder.plan()).await?;
let weights = decoder.load(coord, &mut archive, &device).await?;
```

The declaration checks the ordinary decoder inventory and resolves `FullRank`
without reading payloads. Each seat loads only its storage ranges. The matrix
cut applies to **selected** projections and tables, including small matrices.
It splits input columns for Q/K/V, gate/up and vocabulary tables, and output
rows for down and attention output projections. Every replica needs a piece;
the declaration rejects an invalid cut or a cut with no selected matrix.
Frozen copies load where they compute and get no optimizer state.

Use `AdamW::for_mesh` and `Trainer::new` or `Trainer::resume` with
`decoder.samples()`. The fixture uses BF16 matrices and F32 gradients and
dense moments, without a master copy. Stages 1 and 2 require dense moments
and no separate master for the replicated matrices. At stage 3 the ordinary
[moment policy](optimizers.md#values-held-in-parts) applies: BNB8 needs whole
global blocks in each storage cut. A width cut through a block fails at
optimizer construction; it does not switch to dense moments.

With `matrices: None` (the default), trainable state lives on replica 0.
This also applies to vectors and the convolution kernel with a matrix cut.
Outside the matrix cut, a selected parameter of at most 256 elements has one
updater on slice 0 even with dense moments, so one BNB8 block stays intact.
The **compute** cut is unchanged: two slices can each use 16 entries of a
32-entry `A_log` or `dt_bias` and return their gradients to the same owner.

`Weights` keeps the source precision by default. With `ggml`, set
`q8_frozen_rows: true` to encode frozen BF16 input projections of the decoder
blocks as Q8_0 at load. Each seat encodes complete rows (34 bytes per 32
elements instead of 64); row lengths must be multiples of 32. This is **lossy**.
Compare placements using the same policy, not against the original BF16 values.
Selected weights, tables, column cuts, convolutions, norms and biases stay dense.
Encoded weights have no optimizer slots. Restoring checks that the frozen
rows you loaded have exactly the saved bytes, not just similar decoded values.

In each window bind U24 tokens and unshifted labels at ports 0 and 1 with
`at.inputs`. Both have shape `[local sequences, length]`. Run `decoder.forward`
inside `follow`. It gathers the logits over vocabulary rows and returns them
with a vector of mean next-token losses, one per sequence. `U24::MAX` masks a
label, not its context. Report the sum of those means and seed them with ones;
the driver averages **sequences**, not unmasked tokens across the batch.

Each tracked local operation keeps its ports and replays its ordinary forward
for backward, including decoding any frozen rows to BF16. It does not retain
those decoded matrices, gathered weights or interior activations between
operations. The mesh gathers the stage-3 ports again before replay and
returns each gradient after one local backward pass. A tied table contributes
at lookup and at the head but steps once. Gradients flow through a frozen
block to selected layers before it.

See the [small training window](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/tests/qwen3_5_mesh.rs):

```sh
cargo test --locked --no-default-features -p clumsy-transformer --test qwen3_5_mesh -- --exact decoder_across_gangs_of_slices --nocapture
```

This CPU test compares the resident decoder, one mesh owner, two slices
and two gangs of two slices. The last runs all three ZeRO stages. It checks
the loss over three sequences, all 19,136 selected elements, both moments
and counters. With AdamW's `beta1` set to zero the first moment is the
applied mean gradient. A veto leaves the committed state intact; a stage-3
checkpoint restores exactly on one owner, which takes the next step.
Run the whole target with `--features ggml` for the two-sequence comparisons
including untied projections, BNB8 and frozen Q8_0 rows.

Splitting BF16 sums changes [where rounding happens](../tensors/mesh.md#limits).
Even a small gradient difference can reverse a near-zero component. In a
three-sequence variant of the untied CPU fixture, a key norm gradient of
`1.68e-5` on one owner became `-9.75e-6` on two slices. AdamW stepped in
opposite directions: a `0.00195` difference, or 2.27% relative L2 for that
eight-element weight, above the two-sequence test's 2% bound.

### Two-card decoder window

The [native fixture](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/manual-tests/qwen/qwen3_5.md#qwen35-on-two-slices)
uses the same three sequences and tied table. It tests TP and DP separately,
with one process per slot. TP uses slots 0 and 1 in gang 0. DP uses slot 0
in gangs 0 and 1. In each pair the first process uses CUDA:0 (sm89) and
the second uses HIP:0 (gfx1201).

| Run | CUDA bytes: weights / gradients / moments | HIP bytes: weights / gradients / moments | Payload sent, both ways (bytes) | Window (ms) |
| --- | ---: | ---: | ---: | ---: |
| CUDA owner | 55856 / 76544 / 153088 | — | 0 | 516.475 |
| TP | 23856 / 33024 / 66048 | 32160 / 43520 / 87040 | 53232 | 584.406 |
| DP ZeRO-1 | 55856 / 76544 / 115712 | 54944 / 74752 / 37376 | 191376 | 635.785 |
| DP ZeRO-2 | 55856 / 57856 / 115712 | 54944 / 18688 / 37376 | 120720 | 620.608 |
| DP ZeRO-3 | 46512 / 57856 / 115712 | 26912 / 18688 / 37376 | 162192 | 654.696 |

Weights include frozen copies. Gradients include host staging; these are
retained tensors, not peak allocations. Time is the slower member's first
synchronized window in the default test profile, including logit and loss
readback, not a throughput benchmark. All three DP runs matched the CUDA
owner's updated weights exactly. The largest absolute mean-gradient
difference was below `4.48e-8` for DP and `0.00313` for TP.

The CPU fixture combines two replicas with two tensor slices. A separate
correctness check with a temporary launcher also passed that layout on
ZeRO stages 1–3 with four processes sharing the two cards. Gang 0 ran
slices 0 and 1 on CUDA and HIP respectively; gang 1 reversed the order.
This checks joint DP × TP, not four-card scaling.

This path does not run cached generation, vision or draft heads. It materializes
all-row logits. Budget for the boundary activations, live gradient contributions,
decoded weights and workspaces of the current operations, and exchange buffers.
A small decoder check does not establish that a large checkpoint fits.

### Measure two slices

The [measurement example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/examples/qwen3_5_measure.rs)
runs one gang on CUDA 0 and HIP 0. Set up the [images for both cards](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/manual-tests/qwen/qwen3_5.md#qwen35-on-two-slices)
and set `MODEL` to a local HF safetensors directory. This trains in memory;
it does not write the checkpoint.

```sh
CLUMSY_DEVICE_LOCK=wait CLUMSY_AUTO_TRANSFER=0 \
  cargo run --locked --no-default-features -p clumsy-transformer \
  --features built-in,cuda,hip,ggml --example qwen3_5_measure -- \
  "$MODEL" --layers 1,3,17,31 --length 64
```

`Weights::for_layers` selects whole zero-based layers under the archive's
decoder prefix. Use an explicit list, e.g. `--layers 1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31`
for alternate layers of a 32-layer decoder. The four cuts must admit equal
halves and the selected ranges must admit BNB8. AdamW uses BNB8 for every
selected weight with no master copy. Add `--q8-frozen-rows` only for a
separate lossy run. `--cpu` runs two CPU members on a small fixture only;
card peaks are then `null`.

The warm-up stages all gradients on the host. For the same shapes in later
windows, each member checks its card's available memory, including reusable
space in its allocation pool. It leaves room for the warm-up peak above the
weights and moments and spends the rest on prepared gradients, up to their
total payload. Use `--gpu-gradient-bytes N` to cap this allowance per slice,
or `--gpu-gradient-bytes 0` to keep staging everything. This estimate is not
a reservation: other allocations or larger workspaces can still exhaust VRAM.

Each update takes one deterministic synthetic sequence (`--length` defaults
to 64). Read stdout as JSON lines, with slices in slot order:

- Setup gives the weight and moment storage (codes **and** scales) and the
  allocation peak through load and optimizer creation, in bytes.
- Update 1 warms up; use updates 2–4 for timing. Slot 0 times the start
  announcement through both members' synchronized completion, including
  input creation, loss readback, backward, verdict and update. Throughput
  counts input tokens once. `payload_bytes` counts both directions once,
  split between direct card and host routes. It excludes control messages
  and local gradient transfers. Compare `gpu_gradient_budget` with the
  actual `gpu_gradient_bytes` and `host_gradient_bytes` held for the verdict.
- `peak_bytes` is the largest of the forward, backward and update peaks,
  **not their sum**. Each includes live weights, moments and any overlapping
  activations, gradients, temporary buffers and cached allocations. These are
  [owner allocation peaks](../features/clumsy-tensor.md#devices), not total
  VRAM use or evidence that the next selection fits.
- Trust the run only on successful exit with `verified_updates: 4`. Outside
  the timer the members check finite weights and moment scales, optimizer
  counters and byte preservation of frozen weights, including Q8_0 rows.

## Qwen3.5 text on stages

Use `Pipeline` to put consecutive ranges of decoder layers on `R ≥ 2`
stages. Launch **one process per coordinate** of `MeshShape::new(D, R, T)`.
For example, for two replicas, two stages and two tensor slices, launch two
gangs of four processes. Gang `d` runs replica `d`; slot `r * T + t` runs
stage `r`, slice `t`. Keep `Training` for [one stage](#qwen35-text-on-slices).
Use dense HF text weights and an **untied** head. The embedding belongs
to partition 0; the final norm, head and loss belong to the last partition.
Ties and `q8_frozen_rows` are refused before loading.

Choose `PipelineCuts.schedule` from `clumsy_nn::mesh::PipelineSchedule`.
Give each replica the same number of sequences: `samples` is the global
window size, divisible by `D`. `microbatch` limits each **local** forward.
The schedule runs `M = ceil((samples / D) / microbatch)` microbatches.

| Schedule | Layer partitions | Stages in layer order for `R = 2` | Supported cuts |
| --- | ---: | --- | --- |
| `OneFOneB` | `R` | 0 → 1 | `M ≥ 1`, including `M < R`. Combine stages with replicas, slices or both. |
| `DualPipeV` | `2R` | 0 → 1 → 1 → 0 | `M ≥ 2R`, `D = T = 1`, no matrix cut. Its split backward needs whole local updates. |

The number of microbatches times the number of legs (one or two) must fit
in `u32` for the transfer keys. Unsupported cuts fail at declaration; a short
or multi-axis window needs an explicit 1F1B cut, not a silent fallback.

1. Give [`Pipeline::declare`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/src/qwen/qwen3_5/mesh/pipeline.rs)
   the same config, `PipelineCuts`, `Slices` and `Weights` in every process.
   Use the [same four slice maps, selection and matrix ownership options](#qwen35-text-on-slices)
   as on one stage. Use `PieceMap::whole` for each map when `T = 1`.
   `boundaries` lists the first layer of each partition after partition 0.
   Use strictly increasing indices inside the stack, one fewer than the
   partition count. For six layers, `&[3]` gives each rank three layers in
   1F1B. With DualPipeV, `&[1, 3, 5]` gives `0..1` and `5..6` to rank 0,
   `1..3` and `3..5` to rank 1. No second copy of the decoder is loaded.
   `length` counts tokens per sequence, including masked tokens. All sizes are positive.
2. Declaration agrees on each partition's row, including a separate row
   for a shorter last microbatch. `load` reads only local weights. Use `plan()`
   for `AdamW::for_mesh` and `Trainer::step`, `samples()` with axis 0 for
   `Trainer::new` or `Trainer::resume`, then start the `World`.
3. Inside `step`, call `pipeline.run(at, data, gpu_gradient_budget, observe)`.
   `data` is `[tokens, labels]`, each `Some(&tensor)` at its owner and
   `None` elsewhere. Supply **this replica's** `[samples / D, length]` U24
   tokens at the embedding and unshifted U24 labels at the loss, on every
   slice (both inputs at rank 0 with DualPipeV). Use `at.samples()` to pick
   the sequences. The trainer counts one loss per replica and seeds each
   sequence once with the reciprocal of the participating sample count,
   including the short final microbatch. Local gradients
   accumulate on the compute device; the [budget](#what-the-driver-settles)
   applies to completed gradients held for the one verdict after drain.

`OneFOneB` fills the pipeline, alternates a forward with the oldest pending
backward, then drains. With three sequences per replica in batches of two and one:

| Rank = partition | Operations (zero-based microbatches) | Live forward tapes after each |
| --- | --- | --- |
| 0 | F0 F1 B0 B1 | 1 2 1 0 |
| 1 | F0 B0 F1 B1 | 1 0 1 0 |

Rank `r` holds at most `min(M, R-r)` tapes for `M` microbatches, even if
`M < R`. Backward consumes the tape, including its weight-gradient work.
Each slice sends its complete local activation to the same replica and slice
on the next stage and receives the corresponding gradient. Splitting more
of a layer across slices does **not** shrink that boundary tensor.

[DualPipeV](https://github.com/deepseek-ai/DualPipe#dualpipev) sends a wave
of forwards out and back, then pairs forwards with backwards on opposite
legs. Clumsy interleaves the pair on one rank, not on two compute streams.
A split backward returns the input gradient (`X`) before the remaining
weight work (`W`). Checkpointed operations can cost an extra replay.
During fill and drain the schedule puts these passes in separate slots.
Count `live + deferred` in `PipelineEvent`: at most `2R + 1` retained tapes
per rank. `X` moves a tape between counts. Only `B` (combined backward)
or `W` retires it. An untracked input leaves the entire backward for `W`.

Both schedules progress sends during other work, retaining each payload
until its send completes. Each direction queues at most two packets per
neighbor. An interior rank may receive one extra outward activation during
fill, before its first returning gradient. The turn itself is local. No
gradient travels back into a fully frozen prefix.

Run the [small fixture](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/tests/qwen3_5_mesh/pipeline.rs)
without downloading weights:

```sh
CLUMSY_DEVICE=cpu RUST_TEST_THREADS=1 cargo test --locked --no-default-features \
  -p clumsy-transformer --test qwen3_5_mesh -- pipeline:: --nocapture
```

The CPU recovery test checkpoints version 1 at cursor 3. A late nonfinite
loss vetoes the next update on **both** stages. A new epoch deliberately
exits the loss process before B1: expect a failed child, no decision in
that epoch and a passing parent test. The next epoch restores the checkpoint
with `boundaries: &[2]`, moving a trained layer and its moments, and commits
version 2 at cursor 6. Separate tests cover one microbatch with a frozen
prefix and two microbatches across three stages with a frozen middle layer.
The three-rank folded test runs exactly six microbatches and checks a late
veto from the turn rank after its final `W`. A two-rank request with three
microbatches is rejected before loading weights.

### Replicas, stages and slices

`pipeline::replicas_stages_and_slices` compares a `2 × 2 × 2` CPU mesh
with one owner on the same six sequences. Each replica runs three sequences of
six tokens in microbatches of two and one. Stage 0 holds the embedding and
layer 0, stage 1 holds layers 1 and 2, the final norm and untied head. Only
the embedding and layer 1 are frozen. The two slices split the MLP 16+32
and the vocabulary 12+20, with one key head each. The default placement and
all three ZeRO stages (hidden width 24+8) each counted **six** samples,
one AdamW step and one update for each of 19,264 selected elements.

With ZeRO-3 the CPU job checkpoints version 1 at cursor 6. After the next
backward drains, just `(replica 1, stage 1, slice 1)` reports a nonfinite
loss. All eight skip: cursor 12, still version 1, with weights, both moments
and update counts unchanged. A single CPU owner restores the checkpoint
at cursor 6, checks every named update range and counter exactly, then
commits version 2 at cursor 12.

The [native test](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/manual-tests/qwen/qwen3_5.md#qwen35-on-three-axes)
compares one CUDA owner with the first ZeRO-3 window, not recovery. Eight
processes share **two cards**. In slot order, gang 0 uses CUDA, HIP, HIP,
CUDA and gang 1 uses HIP, CUDA, CUDA, HIP.

| ZeRO-3 | Loss sum: owner / mesh | Window (ms) | Largest process RSS (KiB) | Largest per-process device peak (bytes) |
| --- | ---: | ---: | ---: | ---: |
| CPU | 21.06681037 / 21.06623673 | 189.579 | 126232 | — |
| CUDA:0 sm89 + HIP:0 gfx1201 | 21.06681037 / 21.06623697 | 880.182 | 809568 | CUDA 135108594, HIP 135122442 |

On both runs the maximum absolute differences were `9.69e-4` for the applied
mean gradient (first moment with `beta1 = 0`), `2.76e-7` for the second
moment and `0.002015` or less for updated weights. Tensor slices round BF16
partial sums before combining them. Replicas and microbatches also change
the order of F32 accumulation. A small gradient near zero can change the
direction of AdamW's first step.

Each run retained at most 19,200 bytes of weights including frozen copies,
17,280 of prepared gradients and 34,560 of dense moments per process. The
first window sent 438,112 payload bytes: 13,824 between stages (BF16 forward
and F32 backward on both slices), 110,272 between slices and 314,016 between
replicas. Count each send once. The CPU launcher records cover **two** such
windows, including the veto. Time is the slowest member's `Trainer::step`
through device sync with inputs ready, in the default test profile. RSS
includes setup; device peaks count live allocations, not whole-card VRAM.
This checks placement, not eight-card scaling.

### Two-stage decoder window

`pipeline::same_window` and the
[CUDA + HIP test](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/manual-tests/qwen/qwen3_5.md#qwen35-on-two-stages)
compare the two cuts above with a single owner (CPU or CUDA). Both train
all six layers, final norm and head on eleven six-token sequences in batches
of 2+2+2+2+2+1. The embedding is frozen. Both matched all 54,912 updated
elements, counters and the reference loss sum exactly (`38.69736075` CPU,
`38.69736004` native). With `beta1 = 0`, the first moment is the applied
mean gradient. Summing gradients per microbatch changes F32 rounding:
maximum absolute error `1.49e-8` on CPU and `1.86e-8` on the cards, and
`5.46e-12` for the second moment on both.

| Ranks 0 / 1 | Schedule | Window (ms) | Hand-offs by rank (ms) | Sent (bytes) | Peaks by rank |
| --- | --- | ---: | ---: | ---: | ---: |
| CPU / CPU | 1F1B | 1949.497 | 540.781 / 121.485 | 12672 | 118024 / 105308 KiB RSS |
| CPU / CPU | DualPipeV | 2419.664 | 1379.064 / 82.005 | 25344 | 118032 / 103312 KiB RSS |
| CUDA:0 sm89 / HIP:0 gfx1201 | 1F1B | 1109.746 | 378.345 / 481.957 | 12672 | 2070330 / 462166 B device |
| CUDA:0 sm89 / HIP:0 gfx1201 | DualPipeV | 1331.741 | 639.183 / 562.302 | 25344 | 1971608 / 611120 B device |

Folding **took longer on both pairs**. It doubled boundary traffic and
raised peak retained tape counts from 2 / 1 to 5 / 5. CPU rank 1 waited
less, but rank 0 waited more. The folded cut puts four layers on rank 1
instead of three. These are first windows in the default test profile,
not steady-state throughput or a comparison at equal per-rank work.

Window time is the slower rank's `Trainer::step` through device sync,
including loss reads, verdict and update, with inputs already on device.
Hand-offs measure stage stall time on the host: receiving, copying, waiting
for send credit and draining **outside local work**, not device idle time.
Work can include progress on previous sends. Sent bytes count each BF16
activation and F32 cotangent once. CPU peak is process `VmHWM` through the
window, including setup. Device peaks are allocator highs for the window.

Read the trace as `operation partition:microbatch` (zero-based). Each
`@end+work/wait` gives a Unix timestamp and durations in microseconds;
`[live,deferred,sending]` counts tapes and outstanding packets. Here are
the folded ranks, with one steady iteration and the end of the drain:

| Rank | Fill | Paired work | End of drain |
| --- | --- | --- | --- |
| 0 | F0:0 F0:1 F0:2 F3:0 X3:0 W3:0 F3:1 | F0:3 B3:1 F3:2 B0:0 | X0:4 W0:4 X0:5 W0:5 |
| 1 | F1:0 F2:0 F1:1 F2:1 | F1:2 B2:0 F2:2 B1:0 | X2:5 X1:5 W2:5 W1:5 |

On the cards, `X1:5` left rank 1 with `[0,2,1]`. Rank 0 finished `W0:5`
16.9 ms later, before rank 1 finished `W2:5` at +23.3 ms and `W1:5` at
+46.1 ms. This shows the upstream rank used the gradient before weight
work finished. A pending send alone shows no such progress. Neither the
queue nor the host trace measures concurrent GPU copies and kernels.

## What the driver settles

- **The samples.** A replica takes as many samples in a window as it holds of
  the sample input, so the label the row was derived from also cuts the data.
  To give a slower device less work, [set replica shares](#set-replica-shares).
  The replicas of a window take theirs one after another from the cursor, and
  `at.samples()` gives every slice and stage of a replica the same range.
  Cutting the sample axis between slices or stages is refused. Slices exchange
  activations within the gang, not with slices processing other samples.
- **The weight.** A seed is the cotangent of the summed loss of a coordinate's
  own samples. The driver weighs every seed by the number of samples the
  window takes over all its replicas, so the update is that of the mean loss
  and the program weighs nothing. Seeds are F32 or F64 tensors.
- **The verdict.** A process that finds a cotangent or a loss that is not
  finite vetoes the window.

| Verdict | When | Version | Cursor |
| --- | --- | --- | --- |
| `Commit` | every process holds finite results | moves by one, and every seat takes its step | moves past the window's samples |
| `Skip` | a process vetoed | stays | moves past the window's samples |
| `Void` | a gang was lost inside the window | stays | stays: the gangs that stand take the samples again |

`at.backward` [takes each completed input gradient](../tensors/mesh.md#going-backward)
as it becomes ready. AdamW validates and prepares it on its owner. The last
argument to `backward` is this seat's budget in bytes for keeping prepared
gradients on CUDA or HIP until the verdict. Allow for the rest of the step
first, and split spare memory among seats that share a card. A gradient stays
on the card if its entire backing fits the remaining budget. Otherwise it
goes to the host without changing precision, leaving room for smaller ones.
CPU and other providers keep prepared gradients on the host.

`at.gradient_bytes()` reports logical payloads (`host` and `gpu`) after
backward. Budget host RAM for all spilled gradients (four bytes per F32
element), plus one reusable 8 MiB pinned transfer slot per spilling CUDA or
HIP seat. Only `Commit` brings spilled gradients back, one at a time, and
advances weights, moments and optimizer clocks. `Skip` and `Void` drop both
the resident and staged gradients.

A run stands at a `Position`: the version counts the windows that were
applied, and the cursor the samples the decided windows passed. `step` returns
nothing once the run has reached the version or the cursor of its bound,
whichever comes first, so a run whose every window is skipped still ends at
the end of its data. A window that is opened takes all of its samples, so the
cursor may end past the bound.

`at.loss(sum)` reports the summed loss over `at.samples()`. Report the whole
loss on any or all of the coordinates that have it. The driver adds repeated
calls at one coordinate, then counts the first reporting coordinate of each
replica in mesh order, both for the loss and for the sample count. A nonfinite
report anywhere still vetoes the step. Only `Commit` changes weights, moments
and the optimizer step count.

## Keep a lineage and go on from a checkpoint

A run that is to go on after it ended keeps a
[lineage](../runtime/gangs.md#keep-a-lineage): a directory that holds its
epochs, the log of each and its checkpoints.

| The run | Its lineage | Its epoch |
| --- | --- | --- |
| A job | the directory its launcher was given with `--lineage`, entered with `Lineage::enter(&world, None)` | the launcher records each epoch before it starts a member |
| A process alone | the directory handed to `Lineage::enter(&world, Some(directory))` | entering begins the next epoch of the directory, as a launcher does |

`Trainer::resume` builds the driver of one epoch. Every process builds it
before `World::start`, so what it reads is read while the processes still
have the time they are given to meet.

- An epoch with a *base* resumes from that checkpoint. Every value of both
  stores of every seat is restored, whatever part of it the seat holds, with
  the local subset of the AdamW record. The run stands at the checkpoint's
  version and cursor.
- An epoch without one starts at sample 0, at the version its optimizers have
  counted to.

Each member of a job declares its ranges and aliases in the lineage before
`World::start`. The first window checks the combined restore against those
declarations before training. A lost gang can take a copy with it, but if it
takes the last holder of any range, the remaining seats cannot continue or
publish a partial checkpoint. A gang coming back within the same epoch must
hold the same ranges. Change placement by starting another epoch.

The base of an epoch is the newest marked window when the epoch begins, as
[the ledger counts it](../runtime/gangs.md#keep-a-lineage), or the one that
`clumsy-gang --base` names. So a job that loses the gang that opens its
windows starts every gang again from its last checkpoint, and a run launched
again on the directory goes on from there too.

### Take a checkpoint

`trainer.checkpoint(within)` takes a checkpoint in a window of its own, which
moves neither the version nor the cursor. Every process calls it at the same
place between two steps. A process that is waiting in `step` when the window
opens serves it there and waits on, so between two steps a program may also
leave the call to the process that opens the windows. A process that has
reached the bound of its last `step` waits for no window: a checkpoint after
the last step is one every process calls.

1. The first participating holder of each named range in coordinate order
   writes it off the thread that serves its routes, within `within`. Every
   member reports a digest of its values and host metadata, even if it writes
   nothing. A process is idle to its launcher while it reads, hashes and writes
   its stores, so its launcher does not hold this step to the
   [pass deadline](../runtime/gangs.md#options), unless
   [the build](../kernels/build-configuration.md#how-a-checkpoint-is-read)
   has it judge the read. A replica above 0 has that
   deadline to report once the process of replica 0 in its slot has finished
   its own work. Publication in the next step is held to it too.
2. The process that decides the window reads the headers of what was
   written, sees that it is one state, lists it in `manifest.json`, and marks
   the window in the ledger of the lineage. The token of the mark is the
   SHA-256 of the manifest.
3. Every process that asked is told the token, or why the window has no mark,
   in `Saved::kept`. The run goes on either way.

Between the manifest and the mark the deciding process passes the
[point](../runtime/gangs.md#hold-a-member-at-a-point)
`checkpoint.manifest.after`. A process that is lost there leaves the parts
and the manifest of a window that no run resumes from: the next epoch starts
from the last window that was marked. A hold at the point is a part of the
publication, and counts to the pass deadline as the rest of step 2 does. The
deciding process gives the publication up at that deadline itself and is idle
to its launcher until then, so the line it writes in the log afterwards has
the time of a pass of its own.

Only the newest run of a lineage marks windows in it. When another run has
begun an epoch in the directory, a second launcher or a process alone that
entered it, the earlier run trains on until its next checkpoint. It writes
the parts and the manifest of that window, and the process that would mark
it is [refused](../runtime/gangs.md#keep-a-lineage): the run ends with
status 78. What it had marked by then stays.

```text
runs/mlp/
  start-1  start-2          the record of each epoch
  done-1-7                  the mark of window 7 of epoch 1
  windows-1.jsonl           the log of epoch 1
  seat-1-0-0-0.json         one declaration per job member, by epoch and coordinate
  checkpoint-1-7/
    model-0-0-0.safetensors   model ranges written by replica 0, stage 0, slice 0
    state-0-0-0.safetensors   optimizer state written there
    model-0-0-1.safetensors
    state-0-0-1.safetensors
    manifest.json
```

A directory is a checkpoint once its window has a mark, and not before. A
window is left without one, with its cause, when:

- a part was not written, or not within `within`;
- a process holds another version of the state than the window was opened
  on;
- a value is not described alike, or not known by the same aliases, by every
  coordinate that holds it, or an alias names two values;
- two copies of a value differ, or the parts that are held of a described
  value overlap or do not cover it;
- optimizer settings, step or schedules disagree, holders of one parameter
  disagree on its binding or update count, or other host metadata differs;
- in a job, the publication took longer than the
  [pass deadline](../runtime/gangs.md#options).

### What restores, and into what

The version 3 manifest records the resolved selection by canonical name,
including each binding's policy, whole shape and update count. It lists the
saved ranges once, even for weights with several copies. Restore projects
the record onto each seat's model and checks it against the live optimizer.
Moving a parameter is fine; dropping it from training is not. The files are
located by the writer's coordinate, not by the new owner's. Earlier mesh
checkpoint formats are not supported.

A checkpoint restores into seats that hold the same values as it does:
the same names, element types and roles, each described as held of a whole of
the same dims. Another mesh may cut the values differently, subject to the
optimizer's [storage boundaries](optimizers.md#values-held-in-parts). A mesh of one
coordinate holds every value whole, and says so with `Held::entire`. A value
nobody describes is restored whole into a tensor of its shape. A process
reads a value only from the parts that hold some of what its seats hold of
it, and every value that is read is checked against its hash in the manifest.
The hash is the XXH128 of the value's bytes, which costs a small part of what
reading them does. It finds a value that decayed where it was kept and a copy that
differs from another, and is no guard against bytes that were forged.

Before writing, each process checks its local descriptions, aliases and
optimizer bindings. A process alone also checks coverage then. A job can
discover a gap across members after the local restores, at the first window.
A manifest that is not the one its mark names, a part that is not what
the manifest lists, a value that is not what its hash says and a part that
cannot be read end the run the same way: another attempt would be given the
same base, so the job ends with the cause, and `clumsy-gang --base` names
another one. A process finds the last three as it reads, so it may have
written other values by then.

`Checkpoint::latest(directory)` is the checkpoint an epoch that began now
would resume from, and `Checkpoint::open(directory, epoch, window)` the one of
a marked window. They read only: the position, the mesh, the token and the
digest. The digest hashes the values in writer and store order. A different
cut can change the digest even when all the logical values are identical.

### Take a lost gang back

A gang of a job that is lost is started again by its launcher while
[restarts](../runtime/gangs.md#options) are left. Its processes build their
drivers and start their World as the first ones did, and then wait. The
driver takes such a gang back when every process of the program says so, in a
job that keeps a lineage:

```rust,ignore
let mut trainer = Trainer::resume(&world, seats, &samples, 0, &lineage).await?;
trainer.admits(Duration::from_secs(30))?;
```

When a gang asks as a step is about to open its window, the process that
opens the windows first takes a checkpoint, with the time `admits` was given.
When that window is marked, the window of the step takes the gang back: its
note names the gang and the checkpoint. Each process of the gang restores
that checkpoint where it meets the window, in place of what it loaded when it
was built, and takes the step with every other process. From then on the
windows are cut for its replica again. The log shows a checkpoint followed by
a window that is sealed with a later incarnation of the gang.

What it costs, and where it stops:

- Every replica stands still for the checkpoint, and then for the restore. A
  process that is taken back restores and computes its part of the step
  within the [pass deadline](../runtime/gangs.md#options) of the others. That
  deadline is also every wait inside a gang and the time after which a member
  is taken for stuck, so raising it for a long restore slows the detection of
  every lost member. A gang asks only once every one of its processes has
  called the hub, however far apart they call, and nobody waits for a process
  as the window opens.
- A checkpoint without a mark takes nobody back, and neither does one whose
  askers have all gone again by the time it has its mark. A window that takes
  a gang back and comes out void may not have either: the gang was lost
  again inside it. A gang that stands after such a window stays,
  whatever voided it. A window that none of the gangs it names stands in took
  nobody back. In each case the next try waits one step, and twice as many
  after each further try in a row that ends this way. A gang whose restore fails
  leaves with an error, which costs a restart. A job whose restore never
  fits the pass deadline spends its restarts this way, and is better off
  without `admits`.
- A process that is taken back is not refused for what differs at its first
  window. It is refused where every driver is: for seats that do not hold
  what the checkpoint does, and for what it cannot read of the epoch's base
  when it is built, which it loads and then replaces.
- Each time a gang is taken back a checkpoint stays in the lineage.
- The gang that opens the windows does not come back: its loss is the next
  epoch. A gang lost so late that the run ends before it asks is left out,
  and the job ends with status 1.
- A program that runs one driver after another is not taken back reliably:
  the process comes back into the driver its program builds first. The first
  thing a process asks of that driver is a step, since the window that takes
  it back is one: a process that asks for a checkpoint first leaves with an
  error at every try, and each costs a restart. A program also sets how far
  it steps, and when it asks for a checkpoint, from where its driver is after
  a step. Before its first step a process that comes back is where the epoch
  began, not where the others are.
- A gang that starts again runs the program file the job was started with,
  as that file is when the gang starts. One that was replaced while the job
  ran is another build, which the hub
  [refuses](../runtime/gangs.md#what-ends-a-gang), and a refusal ends the
  job.
- Taking a gang back has run on the CPU in F64, on one machine and one local
  filesystem, as three gangs of two members. For GPU evidence see below.

## Replicas on other devices

A `World` opens no device, so each process trains on the device its program
opens, and the replicas of one job may be on the CPU, on a CUDA card and on a
HIP card at once. The program holds the stores of its seats there, builds the
state of its optimizers there and follows its row there, as it would alone.

The measurements below used replicated storage and gang 0 for all replica
sums. They do not qualify [single-owner broadcasts](#bind-the-weights) or the
[rotating reducer](../runtime/gangs.md#run-several-gangs-as-one-job) on cards.
On the cards below such replicas held one state, bit for bit. The cotangents
of a window are summed in one order and reach every replica as the same bits,
and in the default build the AdamW step left the same bits on the three
devices at every checkpoint: in F32 the step is
[one kernel](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/optim/src/scalar.rs),
in F64 a
[sequence of Tensor operations](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/optim/typed.rs).
The optimizer does not promise that for every device or build. A job whose
replicas hold one state marks its checkpoints, and a gang on a card was
[taken back](#take-a-lost-gang-back) on a checkpoint that a replica on the CPU
wrote.

The job as a whole is not the job on the CPU. What a card computes of a
window, the loss and the cotangents of its samples, can differ from the CPU's
in its last places, and every replica then steps on that. The MLP of the
tests, as three replicas of two slices, was this far from the same job on the
CPU, counted over the 204 elements of each kind that its six processes hold,
so that an element that differs is counted once for each process that holds
it:

| Element type | Committed windows | Parameters | First moments | Second moments |
| --- | --- | --- | --- | --- |
| F64 | 4 | the same bits | the same bits | 3 elements, 1 step |
| F64 | 64 | the same bits | 9 elements, up to 9 steps | 6 elements, 1 step |
| F32 | 4 | the same bits | the same bits | the same bits |
| F32 | 64 | 12 elements, up to 2 steps | 42 elements, up to 28 steps | 6 elements, 1 step |

A step is the distance between two neighbouring values of the element type.
The rows are of a job with every replica on one card, an RTX 4080 (`sm_89`)
or a `gfx1201` card: the two gave the same numbers and held the same bits as
each other. A job with one replica on the CPU, one on CUDA and one on HIP was
no farther from the job on the CPU in any cell, and nearer in some. In F32 a
job on one card said another loss than the job on the CPU in 13 of the 64
windows, the first of them window 37, and the job on three devices in 4, the
first of them window 38. In F64 the loss of every window was the same.

- A replay runs every replica's part in one process on one device, so it need
  not reproduce bit for bit a job with a replica on another device. How far a
  replay ends from one has not been measured.
- Where a step does round otherwise on one device, that replica holds another
  state than the others. A checkpoint compares the copies, so it then has no
  mark and says which coordinate differs, nobody is taken back on it, and the
  run goes on. A replica that stands is not brought back to the
  state of the others. One that is lost and taken back restores from the
  marked parts, just as a later epoch does.
- The numbers are of dense F32 and F64 values under AdamW, with every member
  one default build. The replicas held one state as well with the replica on
  CUDA in one container and those on HIP and on the CPU in a second, a cable
  between two ports of the machine as the only network between them and one
  directory of the machine that both hold for the checkpoints: after 64 F32
  windows, and in F64 after the replica on HIP was lost, started in its
  container again and restored from that directory the checkpoint the replica
  on CUDA wrote. Not measured: BF16 parameters, a build with another
  [arithmetic policy](../kernels/arithmetic-policy.md), the `vendor-math`
  feature, other cards, replicas on separate machines, a replay on a card, a
  job that resumes an epoch with a replica on a card, and the restore of an
  F32 checkpoint in a job or on a CUDA card.

## Set replica shares

Give `clumsy-gang` a job-wide `--setting shares=40:60` to split a window
between two gangs, in gang order. The
[replica_shares example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/examples/replica_shares.rs)
uses one slot per gang. Without `shares` it gives every replica equal weight;
without `devices` it runs on the CPU. Neither setting changes during the job.

In your program, pass the bootstrap from `clumsy_runtime::gang::arrive()`
and the window size to `clumsy_nn::mesh::replica_samples`. Use the returned
[`PieceMap`](../tensors/mesh.md) to shard the sample axis along `MeshAxis::Replica`
before `dry_run`. Give that same input label to `Trainer`. Feed `at.samples()`
and send back the seeds of the **sum** of local losses. The driver already
accounts for the actual counts; don't scale the gradients by the shares again.

The setting takes one positive `u32` per gang, not percentages that must
add to 100. Each cut rounds down the cumulative share: `1:2:2` takes 2, 4
and 5 of 11 samples. A malformed list, a replica left with no samples or a
conflicting `--member` setting is refused before the first window, even if
different shares would round to the same cuts.

To time three devices, put the [CUDA](../backends/cuda.md) and
[HIP](../backends/hip.md) images for both cards in the directory named by
[`CLUMSY_KERNEL_IMAGES`](../getting-started/devices.md#select-from-the-environment).
The device list, like the shares, is in gang order.

```sh
cargo build --locked -p clumsy-runtime --bin clumsy-gang
cargo build --locked -p clumsy-nn --features cuda,hip --example replica_shares
export CLUMSY_DEVICE_LOCK=wait
target/debug/clumsy-gang --slots 1 --gangs 3 --rendezvous-deadline-ms 300000 \
  --setting devices=cpu+cuda+hip -- target/debug/examples/replica_shares
target/debug/clumsy-gang --slots 1 --gangs 3 --rendezvous-deadline-ms 300000 \
  --setting devices=cpu+cuda+hip --setting shares=1:511:256 -- target/debug/examples/replica_shares
```

The example repeats a window of 24,576 rows of width 128. It applies the
same dense F32 projection four times, then trains it with AdamW and dense
moments. This keeps the single gradient at 64 KiB while giving each replica
more computation. The loss per row is half the sum of squared outputs.

**Local** runs from binding inputs through forward and backward to the
device-synchronized gradient, before the replica sum. **Window** times
`Trainer::step` through device synchronization, including waiting, the sum,
the verdict and the update. Neither includes generating or uploading the
input. Each number is a median over nine committed windows after two warm-ups.

| Replica (default Cargo dev profile, one host) | Equal rows | Local (ms) | Window (ms) | `1:511:256` rows | Local (ms) | Window (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 · CPU, Ryzen 9 9950X3D2 | 8,192 | 1,216.368 | 1,223.128 | 32 | 5.573 | 9.233 |
| 1 · CUDA, RTX 4080 (`sm_89`) | 8,192 | 1.553 | 1,222.900 | 16,352 | 2.732 | 9.041 |
| 2 · HIP, RX 9070 XT (`gfx1201`) | 8,192 | 7.654 | 1,222.872 | 8,192 | 4.322 | 9.144 |

The CPU spent most of the equal window computing while the cards waited.
Moving 8,160 rows from CPU to CUDA cut the hub's median window from 1,223
to 9.23 ms. Local work still took about 60% of that shorter window. This
is a manual split for this block and build, not a recommended ratio for
other jobs. Changing the cut can change rounding; using shares or spelling
out **the same cuts** gave identical weights and AdamW moments in the CPU
F64 test with three gangs of two members.

## What ends a process

What the program itself gets wrong would go wrong again in another attempt,
so it is refused with exit status 78 before the process says anything of the
window, and a launcher ends the job without starting a gang again:

- what the driver is built from: a coordinate with no seat or a seat with no
  coordinate, an optimizer that has taken another number of steps than the
  start has versions, samples the replicas do not cut;
- a mesh of more replicas than leave a process
  [room for what it says of a window](#limits): more than 53;
- a seat whose optimizer updates a tensor its model store does not hold under
  the parameter's name, or keeps a moment outside its state store;
- a lineage the run cannot enter: a job that was launched without one, an
  epoch the lineage has no record of, a process alone that was given no
  directory;
- when keeping a lineage, incompatible optimizer bindings, incomplete coverage
  on restore, or an unsupported cut of an encoded value;
- a step with a plan for another mesh, or a coordinate that does not submit
  gradients exactly once via `at.backward` or `PipelinePlan::run`;
- a binding that disagrees with the store's name, ranges, selection or
  format, a tracked parameter the optimizer does not hold, or two inputs
  named as one parameter. Errors from the program's operand closure keep
  their own status;
- a parameter the optimizer updates that no cotangent comes back for, or one
  of other dims or another element type than its parameter declares, or one
  that is not an F32, an F64 or a BF16 tensor;
- a seed that is not an F32 or an F64 tensor;
- a process whose samples or version are not those of the first window it
  meets, or whose controls are not those of the first window it meets that
  takes a step, unless that window
  [takes its gang back](#take-a-lost-gang-back);
- a process that asks for a checkpoint when the first window it meets takes a
  step, with the same exception;
- a checkpoint, or `admits`, asked of a driver that keeps no lineage and is
  no replay;
- a log file that is already there.

A run whose lineage [another run has gone on in](#take-a-checkpoint) is
refused the same way where it would mark its next checkpoint: no other
attempt would be let to mark it either.

A process that comes to differ later has diverged and leaves with an ordinary
error: controls or a version that are no longer the window's. A seal that
leaves a stored range or optimizer shard without an owner also ends the attempt with an
ordinary error, so a new attempt can bring the missing gang back.

## The log of the windows

A driver that keeps a lineage keeps a log there, written by the process that
opens the windows: `windows-<epoch>.jsonl`, one JSON object a line. A window's
line is on disk before any process hears what the window came to, so every
window a process applied is in the file.

```json
{"format":"clumsy.train.windows","version":2,"epoch":2,"mesh":[3,1,2],"start":{"version":2,"cursor":12},"takes":[1,2,3],"base":{"epoch":1,"window":2,"token":"4c80…"}}
{"kind":"window","window":0,"generation":0,"state":2,"cursor":12,"sealed":[[0,5],[1,6],[2,7]],"cut":[[0,1],[1,2],[2,3]],"controls":{"learning_rate":0.01,"weight_decay":0.01},"verdict":"commit","loss":[1.25,6]}
{"kind":"heard"}
{"kind":"checkpoint","window":1,"generation":0,"state":3,"cursor":18,"kept":{"Ok":"9d1e…"}}
```

The header says the checkpoint the epoch resumed from as its `base`, and has
none when the epoch started where the program does. `state` and `cursor` are
where a window started, `sealed` the gangs it ran with and their
incarnations, and `cut` the samples each replica took. A process alone writes
no `sealed`. A `checkpoint` line has the token of the window's mark, or why
it has none. The `heard` line says that every window above it was heard: it
is written before a checkpoint window opens and when the run reaches its
bound.

`Log::read` reads a file back. A file that ends before its header is an epoch
that decided nothing. A last line without its end was being written and is
dropped. Without a `heard` line after it, the last window may be one nobody
applied, and `Log::heard` says so. Any other line that does not read, and a
window out of its sequence, is an error.

`Trainer::replay` is a driver that takes its windows from a log instead of
opening them, in a process alone. It passes over what the log says was skipped
or void, runs each committed window again under its own number, and applies
it. A replica the window ran without has no samples in it: its coordinates run
the row on anything of the right shape and send no seed back. What a replay is
left with equals what the job's processes hold, bit for bit where no replica
was absent and every replica trained on the device the replay runs on: a job
with [replicas on other devices](#replicas-on-other-devices) need not be
reproduced so. It writes nothing, and a checkpoint asked of it is not taken.

A run of several epochs is replayed one log after the other. The windows of
an epoch that count are those below the checkpoint the next epoch resumed
from, which `Log::below(&base)` keeps, and `Trainer::into_seats` hands the
seats on to the driver of the next log. `below` takes the base of the next
epoch and is an error for a base of another epoch than the log's: an epoch
that marked nothing hands on the base it resumed from itself, and its own log
is no part of the chain:

```rust
let first = Log::<f32>::read(&log_path(&directory, 1))?;
let second = Log::<f32>::read(&log_path(&directory, 2))?;
let base = second.header.as_ref().and_then(|header| header.base.clone()).expect("epoch 2 resumed");

let mut trainer = Trainer::replay(&world, seats, &samples, 0, first.below(&base)?)?;
while trainer.step(until, &plan, &each).await?.is_some() {}
let mut trainer = Trainer::replay(&world, trainer.into_seats().into_vec(), &samples, 0, second)?;
while trainer.step(until, &plan, &each).await?.is_some() {}
```

## Follow the windows in a trace

A program built with the `fastrace` feature of `clumsy-nn`, in a job whose
launcher and members write
[spans of one trace](../runtime/gangs.md#follow-a-job-across-its-processes),
has each window as one span, with these under it: the directions of the
step, each report and the decision, a process's part of a checkpoint and its
publication, and the restore of a gang that is taken back. The table there
lists them.

## Limits

- The driver trains with AdamW. `Sgd` and `Muon` train a mesh by hand.
- A checkpoint holds the model and state ranges, the version and the cursor.
  What a program keeps elsewhere, such as a random stream or its place in a
  shuffled order, is the program's to restore.
- Every process of a run sees the directory of its lineage, on a filesystem
  with hard links. Inspect `Saved::kept` before relying on a checkpoint.
- The driver can recut dense tensors, including the U8 codes and F32 scales
  of [BNB8 moments](optimizers.md#values-held-in-parts), and complete frozen
  Q8_0 rows. Other encodings with a `Held` description, whole or in part,
  are refused when the driver enters a lineage.
- Publishing a checkpoint reads no value: it compares what the parts say
  they hold, range by range. Restoring one has a value at a time in host
  memory: what a part holds of the value it is writing, beside it the value
  put together when several parts hold pieces of it, and on the CPU the value
  once more while it is written. It keeps the room of the largest of each of
  the first two until it is done. No list of elements is kept.
- A process reads and hashes its stores on the thread that serves its routes.
  A card writes a dense value of more than 64 KiB straight into the host
  memory that keeps it, and the process keeps that memory for its next
  checkpoint: between two checkpoints it holds as much host memory as it does
  while it takes one. A build with
  [`clumsy.mesh.checkpoint.room=Released`](../kernels/build-configuration.md#where-the-memory-of-a-checkpoint-goes)
  gives the memory back instead. The writing leaves that thread and puts a
  part in its file a value at a time.
- The largest dense replica-based checkpoint measured held 1,073,741,824
  F32 parameters and dense AdamW moments: 12 GiB over 8 slices, in one
  process on a HIP card, by
  [mesh_checkpoint.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/examples/mesh_checkpoint.rs)
  in a release build, which takes two. The stores were read and hashed in 1.7
  to 1.9 s for the first and in 0.8 s for the second, of which the hash takes
  0.3 to 0.4 s. New memory is given its frames while the card waits, which is
  more than half of what the first reading took; the second went into the
  memory of the first at the rate of the card's link. Each was written and
  published in 3.1 to 3.2 s, and the process held 12.2 GiB of host memory at
  the most. The second was restored in 2.1 to 2.5 s with 0.7 GiB. No step had
  been taken, so the moments, two thirds of the bytes, were zeros, and the
  parts were restored right after they were written, on the overlay filesystem
  of a container, where zeros are written faster than other bytes. Neither a
  trained model nor parts read from a cold disk have been measured, no larger
  checkpoint has been taken or restored, and none of that size in a job or on
  a CUDA card. These timings do not qualify the version 3 writer.
- What a process says of a window is shorter the more replicas a mesh has: a
  report holds 4078 bytes divided by the replicas, less 20. The loss of a
  step takes up to 56 bytes, so a driver is refused where it is built on a
  mesh of more than 53 replicas, in a job and alone alike. A replay says
  nothing and is not refused. A checkpoint digest fits in the same budget.
- A process that stalls while it reads its stores for a checkpoint is idle
  to its launcher, which does not end it. The processes of the gang that
  opens the windows wait within the pass deadline for what another gang says,
  and lose a gang that stalls so. Nobody waits that way on one of them, so a
  job stands still when one of them stalls. A build with
  [`clumsy.mesh.checkpoint.read=Running`](../kernels/build-configuration.md#how-a-checkpoint-is-read)
  has the launcher judge the read instead: it ends the gang of a process that
  stalls, and of one whose stores take longer to read than the pass deadline
  and two seconds. The process that publishes is idle to its launcher too. It
  gives the publication up at the pass deadline itself, which it cannot do
  while its own thread is blocked, and then nobody ends it.
- Nobody removes a checkpoint. By hand, the directory of a window with no
  mark may go once a later epoch has begun, and the base of the newest epoch
  never. When a base cannot be loaded, `clumsy-gang --base` names another.
- A mark that lands just after the publication was given up still counts:
  the ledger is what an epoch resumes from, and such a window was said to
  have no mark.
- A process alone that keeps a lineage logs under the epoch it began there,
  while `World::epoch` stays 0.
- A gang that is lost comes back only where the program
  [has it taken back](#take-a-lost-gang-back). Otherwise the launcher starts
  it again while restarts are left, and it waits while the job goes on
  without it: the job trains to its end and then ends with status 1 and the
  gang's name. A job that loses the gang that opens the windows starts every
  gang again under the next epoch and a new file, from its last checkpoint or
  else from the start.
- A window carries one ordinary run per coordinate or one agreed
  [pipeline schedule](#qwen35-text-on-stages). Stages do not split the sample count.
- Version 3 has been tested on CPU, CUDA and HIP. On each device, one process
  restored a trained BF16 matrix with a different cut across two slices,
  moving whole BNB8 blocks including a short final block. The weights, moment
  codes and scales matched an uninterrupted single owner on that device byte
  for byte at restore and after the next step. The update counts matched too.
  Restore also checked the frozen Q8_0 rows. Each card separately restored a
  small F32 checkpoint with dense moments. The two-gang F64 job that resumed
  on one owner ran on CPU only.
- The following results cover dense replica-based checkpoints, not version 3.
  Checkpoints have been taken in F64 and F32, on the CPU and with
  [replicas on a CUDA card and on a HIP card](#replicas-on-other-devices).
  They have been restored in F64, and in F32 on the CPU and on a HIP card,
  on local filesystems and on meshes of one stage.
