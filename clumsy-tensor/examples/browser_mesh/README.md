# Two replicas in the browser

Run the [same F32 training code](../browser_mesh.rs) on the native CPU and in
Web Workers. Each replica multiplies one row by a learned two-element scale.
The backward pass sums gradients across replicas. Each replica owns one
element's AdamW moments and gathers the updated weights on commit (ZeRO-1).
Replica 1 vetoes the first window with a nonfinite loss. Both replicas must
skip it without changing weights, moments or counts, then commit once with
summed loss 15 over two samples.

## Build and compare

From the workspace root, use the pinned nightly with `rust-src` and Node.js 22.
Omit debug symbols to keep the Wasm download manageable. This is a dev build,
not a timing comparison.

```sh
mkdir -p target
cargo test --locked -p clumsy-tensor --no-default-features --features fast-cpu-compile \
  --example browser_mesh -- --nocapture > target/browser-mesh-reference.log
CARGO_PROFILE_DEV_DEBUG=0 cargo build --locked -Zbuild-std=std,panic_abort \
  --target wasm32-unknown-unknown -p clumsy-tensor --example browser_mesh \
  --no-default-features --features fast-cpu-compile
```

For the automated check use Playwright with its Chromium headless shell.
If they are not already available, this installs them under `target/`:

```sh
npm install --prefix target/dashboard-browser-tools --no-save playwright@1.58.2
PLAYWRIGHT_BROWSERS_PATH="$PWD/target/dashboard-browser-tools/browsers" \
  node target/dashboard-browser-tools/node_modules/playwright/cli.js install chromium --only-shell
```

```sh
CLUMSY_PLAYWRIGHT="$PWD/target/dashboard-browser-tools/node_modules/playwright" \
PLAYWRIGHT_BROWSERS_PATH="$PWD/target/dashboard-browser-tools/browsers" \
  node clumsy-tensor/examples/browser_mesh/serve.mjs target/browser-mesh-reference.log
```

The [check](check.mjs) compares every reported value with `MESH_REFERENCE`
from that native run. Expect `BROWSER_MESH_PASS` for `local`, `workers` and
`peer`. Each pair sends and receives three tensor messages per worker: two
gradient exchanges and one gather. The local run sends none to JavaScript.
Both weights end near `[0.99899, -1.99898]` on both replicas. The first moments
are about `+0.5` and `-0.5`, the second about `0.025` each, and both counts are 1.

## Run by hand

`node clumsy-tensor/examples/browser_mesh/serve.mjs` prints a loopback URL.
Open it in a browser and choose a link:

| Mode | Where the replicas run | Hand-off |
| --- | --- | --- |
| One worker (`local`) | Two cooperating tasks in one Wasm instance | `World::enter` and `LocalExchange`, no network after loading |
| Two workers (`workers`) | One instance per worker on one page | `World::pair` and transferable `ArrayBuffer`s over a `MessageChannel` |
| Two browsers (`peer`) | Open replica 0 in one browser and replica 1 in a second browser at the same URL | `World::pair` over binary WebSockets through the [relay](serve.mjs) |

Each page shows its own replica states. No shared memory, cross-origin
isolation, WebGPU, book build or browser compiler is required. One worker
does not run the two tasks in parallel.

## Boundaries

- [`BrowserTask`](../../../clumsy-runtime/src/browser.rs) polls Rust work on
  later [worker](worker.js) turns. `Trainer::new` and `step` work in memory.
  `At::inputs` and `mesh::inputs` bind named parameters from the store by
  placement. Supply the other inputs yourself; `replica_samples` needs a
  native launcher. The example initializes identical weights on both sides.
- The paired [exchange](../../src/mesh/peer.rs) requires two fixed replicas,
  one stage, one slice, the same build and plan, and an ordered reliable binary
  channel. Both propose the same step; replica 0 decides after both reports.
  Collectives use the plan's pairwise transfers, not native gang routes.
  The check covers F32 gradient all-reduce and weight all-gather, not other
  dtypes, placement strategies or devices.
- The loopback relay serves one trusted pair at a time and accepts only small,
  unfragmented binary messages (at most 65,535 bytes). It is not a public
  service. A disconnect ends the run; start both workers afresh. Native gang
  supervision, rejoining, pipelines, training logs, replay and filesystem
  checkpoints are not provided by the browser driver.
