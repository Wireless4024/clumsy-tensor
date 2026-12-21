# Training a mesh program in windows

A [mesh program](../tensors/mesh.md) that trains runs each step in a window:
every process computes its part, and the step is applied by all of them or by
none. `clumsy_nn::mesh::Trainer` is the driver of those steps. One program
uses it the same way in a process alone and in a
[job of gangs](../runtime/gangs.md#run-several-gangs-as-one-job), where each
gang runs one replica.

```rust
use clumsy_nn::mesh::{At, Position, Seat, Trainer};

// One seat for each coordinate this process runs: the optimizer of what the
// coordinate holds of the parameters.
let seats = optimizers.into_iter().map(|(coord, adam)| Seat::new(coord, adam)).collect();
// `samples` is the label of the row's input of samples, counted along axis 0.
let mut trainer = Trainer::new(&world, seats, &samples, 0, Position::default())?;
trainer.record_in(&directory)?;

let until = Position { version: 1000, cursor: data_len };
let each = async |at: &At<'_, f32>| {
    let inputs = inputs_of(at.coord(), at.samples())?;
    let run = follow(&plan, at.coord(), at.pass(), &device, world.exchange(), inputs, block).await?;
    let (sum, seed) = loss_of(&run)?;
    at.loss(sum, at.samples().count() as u64);
    at.backward(run, [Some(seed)], [None, Some("scale"), Some("gate")]).await
};
while let Some(settled) = trainer.step(until, &each).await? {
    println!("window {} {:?} at {:?}", settled.window, settled.verdict, settled.at);
}
world.finish().await?;
```

Each `step` is one window. The driver calls `each` once for every coordinate
the process runs, all of them together, because a coordinate waits for its
peers inside the row. Inside it the program follows its row under `at.pass()`
on the samples of `at.samples()`, and hands the run and its seeds to
`at.backward` with the name of the parameter each input is.

## What the driver settles

- **The samples.** A replica takes as many samples in a window as it holds of
  the sample input, so the label the row was derived from also cuts the data.
  The replicas of a window take theirs one after another from the cursor, and
  `at.samples()` is the range of one coordinate's replica.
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

A run stands at a `Position`: the version counts the windows that were
applied, and the cursor the samples the decided windows passed. `step` returns
nothing once the run has reached the version or the cursor of its bound,
whichever comes first, so a run whose every window is skipped still ends at
the end of its data. A window that is opened takes all of its samples, so the
cursor may end past the bound.

`at.loss(sum, count)` says the summed loss of a coordinate's samples. The
window's loss is the sum over every coordinate that says one, so a loss that
every slice of a replica holds is said at one of them.

## What ends a process

What the program itself gets wrong would go wrong again in another attempt,
so it is refused with exit status 78 before the process says anything of the
window, and a launcher ends the job without starting a gang again:

- what the driver is built from: a coordinate with no seat or a seat with no
  coordinate, an optimizer that updates nothing or has taken another number of
  steps than the start has versions, samples the replicas do not cut;
- a coordinate whose closure never calls `at.backward`, or calls it twice;
- an input named as a parameter the optimizer does not hold, and two inputs
  named as one parameter;
- a parameter the optimizer updates that no cotangent comes back for, or one
  of other dims or another element type than its parameter declares;
- a seed that is not an F32 or an F64 tensor;
- a process whose samples, controls or version are not those of the first
  window it meets;
- a log file that is already there.

A process that comes to differ later has diverged and leaves with an ordinary
error: controls or a version that are no longer the window's.

## The log of the windows

`record_in(directory)` keeps a log, written by the process that opens the
windows: `windows-<epoch>.jsonl`, one JSON object a line. A window's line is
on disk before any process hears what the window came to, so every window a
process applied is in the file.

```json
{"format":"clumsy.train.windows","version":1,"epoch":1,"mesh":[3,1,2],"start":{"version":0,"cursor":0},"takes":[1,2,3]}
{"kind":"window","window":0,"generation":0,"state":0,"cursor":0,"sealed":[[0,1],[1,2],[2,3]],"cut":[[0,1],[1,2],[2,3]],"controls":{"learning_rate":0.01,"weight_decay":0.01},"verdict":"commit","loss":[1.25,6]}
{"kind":"heard"}
```

`state` and `cursor` are where the window started, `sealed` the gangs it ran
with and their incarnations, and `cut` the samples each replica took. A
process alone writes no `sealed`. The `heard` line is written when the run
reaches its bound, and says that every window above it was heard.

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
was absent.

## Limits

- The driver trains with AdamW. `Sgd` and `Muon` train a mesh by hand.
- A World of one gang has no windows, so a mesh in one gang of several
  processes trains by hand.
- One directory holds the windows of one launch: a launcher counts its epochs
  from 1 again every time.
- A gang that is lost has no way back into its job yet, and a job that loses
  the gang that opens the windows starts every gang again from the start under
  the next epoch and a new file.
- A window carries one run of one row at each coordinate.
