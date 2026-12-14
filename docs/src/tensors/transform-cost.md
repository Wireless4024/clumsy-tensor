# Measuring derivative transform cost

Use product collections when several directions or cotangents share a primal
graph. The APIs still evaluate independent rows. HVP collections additionally
share one recorded first gradient; calling the single HVP helper repeatedly
rebuilds it. A graph result retains derivative history, so compare graph and
terminal requests separately.

The focused harness in `clumsy-tensor/tests/transform_cost.rs` measures whole
public requests and checks every result against an analytic oracle. It adds no
production transform, tracing hooks or preparation cache.

## Reproduce the bounded group

This is a [manual-only timing check](../development/testing.md#manual-only-expensive-checks).
Start with a clean checkout. In `clumsy-tensor/tests/transform_cost.rs`, remove
only the `// ` before `#[clumsy_compute_macros::test]` above `cpu_profile`.
Leave that edit unstaged. From the repository root, run:

```sh
python3 tools/profile-transform-cost.py target/transform-cost-run
```

Choose a new, Git-ignored output directory for each run. The runner records
the commit and a hash of the registration diff. Keep the source unchanged
during the build and measurement, then restore the comment, even if the run
fails.

The runner builds one release test executable
using locked, offline Cargo with two build jobs. It clears the three CLUMSY configuration overrides used by the numerical
gates. Compilation is recorded separately. The executable qualifies CPU F32 and
CPU F64, then measures CPU F64. CPU F32 is an untimed qualification sentinel.

The execution has a 480-second stopping budget. Device setup,
qualification, warmups, validation, readback, synchronization and process lifetime
consume that budget. A paired repetition or qualification case already started
finishes before stopping, so an overrun is possible and is reported. Completed
raw records survive; missing cases remain unmeasured and are not restarted.
An oracle or count failure stops the run and invalidates its performance evidence.

For an inexpensive CPU harness qualification:

```sh
env -u CLUMSY_CONFIG -u CLUMSY_CONFIG_GENERATE -u CLUMSY_EXPECT_APPROX_DEFAULTS \
  CARGO_BUILD_JOBS=2 CARGO_NET_OFFLINE=true \
  cargo test --release --locked --offline -p clumsy-tensor \
  --test transform_cost -- --exact analytic_qualification --nocapture
```

## Workload and coverage

For each coordinate, `q=x*z`, with `x=2` and `z=3`. A shared custom producer
returns `A=2q` and `B=3q`; requested outputs are `(A,B,A)`. The producer is
either ordinary or inside two nested checkpoint regions. Hessian products use
`L=sum((A+B)^2)=25*sum(x^2*z^2)`, squaring before reduction.

| Comparison | Sizes and modes | Configurations |
| --- | --- | ---: |
| JVP, VJP, reverse HVP, forward HVP loops versus collections | n=1, K=8; ordinary/nested; terminal/graph | 32 |
| Same four product comparisons | n=1024, K=8; ordinary terminal | 8 |
| Forward versus reverse dense Jacobians | n=1,8; ordinary/nested; terminal/graph | 16 |

Each configuration has two warmups and five measured requests: 392 CPU F64
requests in total, 280 of them measured. Variant order alternates between paired repetitions.
The first warmup is the first request for that configuration, not a globally cold
device or process. Fixed warmups do not prove steady state.

Directions repeat `(1,0),(0,1),(1,-1),(0,0)`; cotangents repeat
`(1,0,0),(0,1,0),(1,-1,1),(0,0,0)`. The last output position is therefore
meaningfully seeded. For the n=1024 payload, both patterns are multiplied by
coordinate factors `1,-2,3,-4`, repeating. All seeds are detached real tensors,
including numerical zeros.

The independent checks are JVP `(2d,3d,2d)`, where `d=3u+2w`; VJP
`(3t,2t)`, where `t=2a+3b+2c`; and either HVP
`(450u+600w,600u+200w)`. Jacobian blocks are
`[[6I,4I],[9I,6I],[6I,4I]]`. Shape, history mode and every coordinate are checked.
Untimed checks include K=1 anchors, empty Jacobian witness sweeps, retained earlier
results, and differentiation of summed graph results under ambient `no_grad`.

## Request boundaries and counts

Primal graphs, directions, cotangents and individual VJP pairs are built before
timing. A loop retains all K result rows until the same completion boundary as a
collection. No loop row performs an extra synchronization or readback. Outputs
and validation temporaries are released before the next presynchronization.

Each request synchronizes its owner before t0 and returns at t1. CPU execution
is synchronous and uses t2=t1, so the drain interval is zero.

| Interval | Meaning |
| --- | --- |
| t1-t0 | API return, including host work and any internal blocking |
| t2-t1 | Work still unfinished after API return |
| t2-t0 | Completed whole request |

These intervals do not isolate traversal, replay, allocation or kernels.
The fixture increments callback counters during execution, so those costs are
included, particularly for small CPU requests. Snapshots, oracle checks,
continuations and JSON persistence are outside the timed intervals.

| K-row request | Nested outer / inner | Custom JVP / VJP |
| --- | --- | --- |
| JVP loop or collection | K / 2K | K / 0 |
| VJP loop or collection | K / 2K | 0 / K |
| Reverse HVP loop | 2K / 4K | 0 / 2K |
| Reverse HVP collection | K+1 / 2K+2 | 0 / K+1 |
| Forward HVP loop | 2K / 4K | K / K |
| Forward HVP collection | K+1 / 2K+2 | K / 1 |

Ordinary topology has zero checkpoint counts and the same custom callback counts.
Initial fixture construction and later graph continuations are excluded.
Forward HVP's loop is K separate one-row `hvp_forward_many` calls.
Jacobian sweeps are `max(1,2n)` forward and `max(1,3n)` reverse; empty domains
still execute one capability witness sweep. Numerical zeros remain active.

## Read the evidence

The runner preserves the test binary, feature flags, source identity, build and
execution logs, all JSONL request records, `receipt.json` and `summary.json`. Summaries contain
raw values, median/min/max for each interval, the median of paired completed-time
ratios, and each arm's win count. A ratio above one favors the collection for
products and reverse mode for Jacobians.

A conservative descriptive shortlist requires all five pairs, at least a 10%
median advantage, and nonoverlapping observed completed-time ranges. Everything
else is inconclusive under this policy. This is not a significance test or a
tail-latency estimate. Preserve ordering and warmups when investigating variability.

Compare strategies within a dtype and owner. Logical result element counts are
not physical memory measurements: repeated outputs and views may alias.

Use a stable HVP collection advantage to recommend the existing API for a similar
workload. JVP/VJP collections do not imply shared traversal. Dense Jacobian timing
combines basis construction, directional sweeps and assembly at a fixed 2n-input,
3n-output aspect ratio; it cannot establish a general crossover threshold.
Choose an engine optimization only after an attributable trace identifies the
work to remove. Consumed checkpoint preparation is not a reusable cache, and
returned graphs can retain replay-created values.
