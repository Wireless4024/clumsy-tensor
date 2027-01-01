# Build-time configuration

Use configuration to select an existing implementation or numerical default.
Settings are baked into compiled code; changing the environment of an existing
executable does not change its arithmetic. Rebuild affected host and native
artifacts with matching settings.

[Configuration macros][macros] define syntax and resolution, and each consuming
type or function defines the meaning of its keys. Unused settings are accepted:
a successful build alone does not prove that a key was consumed.

The [SPIR-V artifact path](../backends/spirv.md) sets `cfg(clumsy_spirv)` across a
WASM32 LLVM donor graph. It is separate from Cargo dtype selection and Rust's
`target_arch`. Its supported F32 transcendental leaves use native shader math
independently of Full/Approx, `vendor-math` and `strict-math`. Native F16, F64
and Int64 are chosen per [shader record](../backends/spirv.md#entry-records),
not through a dtype selector: the preferred record enables `float16`,
`subgroup` and `float64`, `--int64 native` also enables Int64, and a portable
record, when the entry has one, follows for devices that refuse the preferred
one.

## Device debug assertions

CUDA and HIP images compile with debug assertions **off**, regardless of the
Cargo profile. `clumsy-rustflags::Codegen` owns this choice; both Cargo device
target blocks mirror the default. Enable checks explicitly with
`cargo xtask cuda --debug-assertions`, `cargo xtask amdgpu --debug-assertions`,
or the installed HSA builder's `--debug-assertions` switch. Supply the usual
target arguments as well. Checked images from xtask are isolated from the
default image store; use `--out-dir` to select their published store.

This choice controls optional `device_assert!`, `device_assume!` checks and
Rust debug assertions. It is independent of source debug information,
optimization, and the `panic-messages` reporter. The named exception is the
AMD workgroup-size assertion in `clumsy-compute/src/workgroup.rs::check_launch`:
it remains unconditional and can abort in every image.

## Device compiler flags

`clumsy-rustflags` writes the common CUDA and HIP flags. The standalone builders
set `CARGO_ENCODED_RUSTFLAGS` from that policy, so Cargo does not read their
`[target.*].rustflags` blocks. Those blocks remain checked mirrors for direct
target builds and CUDA artifact dependencies that use the installed core.
The root HIP mirror keeps its own explicit `gfx1036`/wave64 target; it does not
select the target of a standalone build. Package-specific plugin flags belong
to the builder, not the mirrors.

The `cargo xtask` alias builds the host tool in release mode. `xtask` rejects
host debug assertions to avoid running kernel compression in a debug build.
This does not change the device `--debug-assertions` or `cuda --release` options.
Bare Cargo commands from the workspace root omit `xtask`. Use `--release`
when selecting it explicitly or building the entire workspace with `--workspace`.

Build the query executable once, then ask for JSON argv without compiling a
device image or inspecting a toolchain or GPU:

```sh
cargo build --release --locked -p xtask --target-dir target
target/release/xtask rustflags cuda --sm 89 --ptx 8.8 --core installed \
  --debuginfo line-directives-only
target/release/xtask rustflags hip --gpu gfx1201 --wave 32
```

The installed `clumsy-kernels-artifact rustflags` command provides the same
query. `--format encoded` joins the same arguments with U+001F and adds no
newline, for `CARGO_ENCODED_RUSTFLAGS`. Query output contains no compiler-plugin
path, pass or promise. It is a common flag recipe, not a receipt of a particular
package build; scripts append their intentional fixture and diagnostic options.

Repository diagnostics load `tools/device_rustflags.py` and query the prebuilt
`target/release/xtask` (`xtask.exe` on Windows). Prepare it once before running a
fixture script. `CLUMSY_XTASK` selects another prebuilt executable; a relative
path is resolved from the checkout root, without a PATH search. The helper
reports a missing executable and never starts Cargo itself.

CUDA requires an explicit core policy: installed core uses `abort` and its
target-CPU ABI allowance; rebuilt core defaults to `immediate-abort` and can
request `--panic abort`. Debuginfo and stripping are explicit optional values.
HIP requires an explicit wave width; `--wave unresolved --link lto` emits a
compiler-probe prefix without claiming a wave ABI. It cannot emit complete
image-link flags until a width is supplied. The query never resolves `auto`.

Check the root and downstream-example Cargo mirrors against each block's own
target after changing the central policy or either configuration:

```sh
python3 -I tools/test-rustflags.py --xtask target/release/xtask --smoke
```

The test retains option order and repetitions while accepting equivalent split
and joined spellings. It names the installed-core, Cargo-profile stripping and
plugin-free mirror policies. Its smoke check also queries from an empty working
directory with compiler tools unavailable.

## Inline build-time overrides

`CLUMSY_CONFIG_SET` accepts comma-separated `dotted.path=value` assignments:

```sh
CLUMSY_CONFIG_SET='clumsy.fp16.fma.policy=Approx' \
  cargo check --locked -p clumsy-compute
```

Bare enum choices are strings. Values can also be JSON5 scalars, but cannot
contain commas. Duplicate or malformed paths and attempts to traverse a scalar
prefix are errors. Choice names are case-sensitive.

For reusable settings, save a JSON5 or JSON file such as:

```json5
{
  clumsy: {
    math: { policy: "Full", sqrt: { policy: "Approx" } },
    numerical: { policy: "Accuracy" }
  }
}
```

Select it explicitly with an absolute path:

```sh
CLUMSY_CONFIG="$PWD/clumsy-config.json5" \
  cargo check --locked -p clumsy-compute
```

An unset `CLUMSY_CONFIG` uses source defaults; neighboring files are not
discovered automatically. Inline assignments override matching file paths and
preserve unrelated settings. Dots traverse nested objects, so a literal JSON
key containing dots is a different key.

## Numerical algorithm policy

`clumsy.numerical.policy` selects the build-time
[`NumericalPolicy`][ops] consumed by participating operations:

| Value | Objective |
| --- | --- |
| `Pytorch` (default) | Prefer the pinned PyTorch CUDA operation sequence where implemented |
| `Accuracy` | Prefer the operation's documented accuracy-oriented algorithm |
| `Fast` | Prefer a dedicated fast path where available, otherwise fall back to `Pytorch` |

This does not change dtype or the independent Full/Approx arithmetic policy.
`Accuracy` is an operation-specific objective, not a universal rounding
guarantee. An operation without a participating consumer is unchanged.

A current consumer is [F64 scalar `UDiv`][bound]. Its source owns the algorithm
choices and reference contract. [BF16 attention backward](../tensors/paged-attention.md#inference-and-differentiation)
uses a tiled matrix algorithm under `Fast` for head dimensions up to 128 when
saved query tiles and their group ranges are available. Its BF16 operand boundaries
remain unchanged, but F32 reductions and scaled dQ partial accumulation can change
rounding order. Other policies and unsupported dimensions
retain the scalar algorithm, and so does a kernel whose host did not prepare the
tiled launch. Kernel images built with `Fast` therefore run under a host built
with any policy. A host built with `Fast` needs `Fast` kernel images, because it
prepares that launch plan and shared storage.
For [dense F32, F16 and BF16 products](alu-gemm.md#short-rows-and-vectors), `Fast`
allows a parallel reduction across K for vectors and short stacks of rows.
[LayerNorm statistics][rows] always use the
shared one-pass Welford algorithm, independently of this setting. Use independent
accuracy checks as well as any operation-specific reference comparisons.

## Odd column pitches in BF16 split K

For `Fast` [BF16 split K](alu-gemm.md#split-k-for-bf16) with B contiguous
along K and an odd column pitch in elements, rebuild the host and the CUDA
or HIP NN image with:

```sh
export CLUMSY_CONFIG_SET='clumsy.numerical.policy=Fast,clumsy.gemm.bf16.odd_bt=On'
```

`clumsy.gemm.bf16.odd_bt` defaults to `Off`: the general worker handles odd
pitches and the BT worker contains no odd-pitch loop. `On` extends that
worker rather than adding an entry. It can make even-pitch products slightly
slower. The host checks for the matching export before selecting the worker.

## Scalar S8 encoding

`clumsy.quantization.strategy` selects the scale fit for the private
[scalar S8 codecs](encoding.md#private-scalar-s8-codecs). It does not select an
export format or change scaled FP8 or GGML `Q8_0` encoding.

## CPU fork threshold

Set `clumsy.cpu.parallel.min_elements` to a count of at least 2 to fix the
[CPU fork threshold](../design/async-execution.md#forked-cpu-arithmetic).
Eligible mappings fork at that many output elements, with a grain of half
the count rounded down. `262144` explicitly selects the fixed default; an
unreachable count keeps all mappings inline. Neither setting runs probes.

Leave the setting absent or null to let [Tensor][cpu-fork] measure the
crossover for selected flat maps larger than 4,096 elements. These are
F32/F64 `Abs`, `Neg`, `Relu`, `Sqr`, `Exp`, `Log`, `Add`, `Sub`, `Mul` and
`Powf`; U8 `Add`, `Sub` and `Mul` without overflow checks; and the flat
`where_cond`, tensor `clamp` and `Fma` forwards. Binary operands must have
the same dtype and shape. Other mappings, including custom callbacks and
strided inputs, keep the fixed 262144 threshold where eligible.

The first call pays for sampling and can be slower, especially for one-off
work. The per-thread estimate uses the first 4,096 values and may not
represent later data or cache conditions. Fork overhead is measured separately
for each multi-worker domain or the global pool. Inline, single-worker and
already-on-worker calls use the fixed rule.

## Ordinary GPU transfer cache

`clumsy.transfer.cache_mib` sets the retained host memory **per CUDA or HIP
execution owner** in whole MiB (1–1024, default `32`). A single packet can use
up to half the cache, or 16 MiB by default. To reduce the host and pinned
reservations to 2 MiB per owner, build the application with
`CLUMSY_CONFIG_SET='clumsy.transfer.cache_mib=2'`. Tensor reads this at compile
time, not at device open. Rebuild the host application, not the kernel images. See
[borrowed transfers](../runtime/completion.md#borrowed-transfers) for misses
and independent budgets.

## Vulkan submission batches

To batch up to 16 ordinary `run()` dispatches on native Vulkan, rebuild the
host application with `CLUMSY_CONFIG_SET='clumsy.vulkan.dispatches_per_submission=16'`.
No shader rebuild is needed. The limit accepts integers from `1` (submit each
dispatch immediately) to `65535`. Set `0` or leave the key absent or null to
use the [driver defaults](../backends/wgpu.md#addressing-access-and-completion).

Larger batches can reduce submission overhead but retain bindings longer and
delay the first dispatch. Readback and other synchronization points still
submit a partial batch. The limit does not split [explicit `time(n)` batches](../backends/wgpu.md#prepared-kernel-timing)
or affect Metal or browser WebGPU.

## How a checkpoint is read

`clumsy.mesh.checkpoint.read` selects how a process of a
[mesh program that trains](../training/mesh-training.md#take-a-checkpoint)
counts to its launcher while it reads and hashes its stores for a checkpoint:

| Value | Selection |
| --- | --- |
| `Idle` (default) | The read takes as long as the stores need. A process of the gang that opens the windows that stalls in it stops the job |
| `Running` | The launcher ends the gang of a process whose read goes on for the pass deadline and two seconds more, whether it stalls or its stores are that large |

The driver in `clumsy-nn` owns the choice. Under either value, writing the
stores is idle and bounded by the checkpoint's own time, and publishing them
is idle and bounded by the pass deadline.

## Where the memory of a checkpoint goes

`clumsy.mesh.checkpoint.room` selects what a process of a
[mesh program that trains](../training/mesh-training.md#take-a-checkpoint)
does with the host memory its parts of a checkpoint were read into, once they
are written:

| Value | Selection |
| --- | --- |
| `Kept` (default) | The next checkpoint is read into it. A card fills memory that was used before at the rate of its link, so every checkpoint after the first is read in a fraction of the time. Between two checkpoints the process holds as much host memory as it does while it takes one |
| `Released` | It is given back. Every checkpoint is read into new memory, which is given its frames while the card waits |

The driver in `clumsy-nn` owns the choice. Parts that were not written within
their time take their memory with them under either value.

## What a late refusal answers

A member of a [gang](../runtime/gangs.md#what-ends-a-gang) can find that it
is refused after its attempt has ended for another cause. That happens in two
ways:

- What its hub or a peer said had arrived, and the member looked at it after
  its attempt had ended: a member that was stopped or busy, for one.
- A closure of the program's refused while a peer was lost, as the one that
  [writes a window's outcome down](../tensors/mesh.md#replicas-in-gangs) does over a lineage
  that another epoch has followed.

`clumsy.gang.late_refusal` selects what the member then leaves with:

| Value | Selection |
| --- | --- |
| `Refuses` (default) | The refusal: another attempt would be refused too. The job ends with status 78 and no restart is spent |
| `Ended` | The cause the attempt ended over. Unless another member of the gang is refused, the gang fails with status 1 and a restart is spent when one is left. The next attempt is refused when it finds out in time; over a lineage that another launcher has gone on with, no next attempt starts and the job ends with status 1 |

`clumsy-runtime` owns the choice, and the build of the program decides it:
the launcher is told what the member leaves with and chooses nothing. The
line a member writes to standard error as its attempt ends names the first
cause under either value.

A word that is still on its way when the attempt ends is found under neither
value. The member shuts its sessions as its attempt ends, so nothing is
compared, and the member leaves with the first cause. Unless another member
of the gang is refused, the gang fails with status 1, and the next attempt is
refused if it finds out in time.

## How a route carries its chunks

Two members of a gang whose session joins one address
[share the memory](../runtime/gangs.md#how-a-payload-crosses) their chunks
cross in. `clumsy.gang.route` selects whether the routes of a program may:

| Value | Selection |
| --- | --- |
| `Shared` (default) | A pair whose session joins one address shares slots of memory. Every other pair carries its chunks as bytes |
| `Staged` | Every pair carries its chunks as bytes |

`clumsy-runtime` owns the choice, and the build of the program decides it. A
pair of two builds that chose differently carries bytes: the end that may not
share offers nothing.

`clumsy.gang.transport` selects what carries the chunks of a pair that shares
no slots:

| Value | Selection |
| --- | --- |
| `Tcp` (default) | The pair's session carries each chunk as a frame of its stream |
| `Ofi` | [An endpoint of a fabric](../runtime/gangs.md#carry-chunks-over-a-fabric), which libfabric opens for the session, carries each chunk as a tagged message, and the receiver's request for it. The session's stream still carries the goodbye, the announcement of a pass and what two members agree on |

A pair that shares its slots hands no chunk to either and opens no endpoint,
whatever the value. Both ends of a pair must be built with the same value: a
pair of two builds that chose differently is
[refused](../runtime/gangs.md#what-ends-a-gang). So is a pair built with
`Ofi` whose ends have no fabric in common, or one whose messages hold less
than a chunk. Neither end takes its stream instead.

`clumsy.gang.cards` selects whether two members that share their slots may
also [lend each other memory of their cards](../runtime/gangs.md#how-a-payload-crosses):

| Value | Selection |
| --- | --- |
| `Linked` (default) | Two members that share their slots and each named a card lend each other memory of it, where the cards can. A chunk of a tensor on one card can then land on the other through no host memory |
| `Apart` | Every chunk crosses in host memory |

A pair of two builds that chose differently stays in host memory: the end
that may not lend offers nothing.

Set `clumsy.mesh.card.min_chunk_bytes` to the length in bytes of the shortest
chunk that crosses in the memory two cards lend each other. Tensor reads it:
a shorter chunk of a tensor crosses in a slot of host memory, as between two
members that did not link. Absent or null it is `1048576`. `0` sends every
chunk through the memory of the cards, and a length above the 4 MiB of a
transfer's first chunk sends none, for which `clumsy.gang.cards=Apart` is the build that also
lends nothing. [Two members on one RTX 4080](../runtime/gangs.md#limits)
landed a chunk shorter than 1 MiB sooner through a slot, and two on one
`gfx1201` card did so up to 256 KiB; one of 512 KiB went either way there
from one run to the next.

Set `clumsy.mesh.card.idle_block_bytes` to the most bytes of card memory
that one direction of a linked pair keeps lent and unused. Tensor reads it. A
tensor of 4 MiB or more that lands on a card from a card it is linked with
lands in memory its card lends for that tensor alone, which the sender's card
writes: the bytes are copied once. When the tensor is dropped that memory
waits for the next tensor of as many bytes, since lending it and letting it go
cost more than the copy saves. Once more waits than this length, what has
waited longest is let go: its card frees it when the sender has unmapped it,
which the sender does with the next tensor it sends that way.
Absent or null it is `1073741824`. `0` keeps none. A HIP card under ROCm
older than 7.12.0 holds what it borrowed until its process ends, so a HIP
member there keeps all that it may lend again whatever this length, and lends
nothing new once all it ever lent to a peer would pass it: a tensor then lands
with one copy only where memory of its length waits. `0` lands every tensor
there as a shorter one
lands, through the memory the two cards lent each other when they linked.
[Two A100](../runtime/gangs.md#limits) that lent memory and let it go for
each tensor landed 4 MiB in 1.2 ms over NVLink and in 2.8 to 3.0 ms over
PCIe, against 0.09 to 0.10 ms and 0.34 ms with the default. On one `gfx1201`
card under ROCm 7.2.4 none of 16 tensors of 1 GiB that followed tensors of
256 MiB found memory lent for them with the default, and 11 of 16 with
`3221225472`. Under the runtime of ROCm 7.14.1 all 16 did with the default.

Set `clumsy.gang.card.chunk_bytes` to the most bytes of one chunk in that
memory, from `4194304` to `1073741824`. Absent or null it is `33554432`. A
chunk in the memory of a card crosses in no frame, so it may be longer than
a slot of host memory. A longer chunk means fewer credits and words, and
less that lands while another chunk is filled. Two A100 over NVLink landed
256 MiB that they copied twice at 180 to 184 GiB/s with the default, at 192
to 194 GiB/s with `67108864`, at 168 to 183 GiB/s with `134217728`, at 157
GiB/s with `268435456` and at 73 to 78 GiB/s with `4194304`. `67108864` was the fastest
length timed there: it landed 256 MiB up to 7.5% sooner than the default and
1 GiB 3 to 10% sooner. Each end of a linked pair lends four such chunks of
its card, so the default takes 128 MiB of each card for each pair it links
and `67108864` takes 256 MiB. The check a pair makes as it links does not
grow with what it lends: two members on one RTX 4080 linked in 7 to 9 ms
with the default and with `268435456`. Two separate cards were not timed.
A tensor that lands [with one copy](../runtime/gangs.md#limits) was timed
with the default length alone.

The build of a program sets these lengths for every member of its gang: members
of two builds are [refused](../runtime/gangs.md#what-ends-a-gang) when they
enter a World. Two ends of a route that were built with different values of
`clumsy.gang.card.chunk_bytes` and enter no World do not link, and their
chunks cross in host memory.

## Resolution and scopes

A consumer declares its own ordered fallback paths. The first present,
non-null value wins; missing/null values inherit. An invalid selected value
or non-object prefix is an error. If all paths are absent, the declared source
default applies; without a declared default, the setting is required. JSON
nesting does not invent fallback paths.

`Off` is an explicit choice where declared. A reserved `#[default] Default`
arm handles absent configuration; it does not automatically make
`"Default"` a valid setting. Inspect the consumer before selecting a value.

Policy, execution and FTZ are separate controls. For example, Sqrt's Full/Approx
policy selects an arithmetic contract, its F64 execution setting selects an
implementation, and its FTZ setting grants qualified approximate leaves
permission to flush subnormals. Explicit execution has its own precedence.
The [Sqrt owner][sqrt] defines the exact hierarchy and target limits.

| Need | Canonical source |
| --- | --- |
| Enum defaults, ordered selection, literals and conditional items/attributes | [Configuration macro API][macros] |
| Baked lookup, path parsing and catalog records | [Configuration implementation][config] |
| Common `FAST_MATH`, `FTZ` and `ALGEBRAIC_ON_ACCURATE` constants | [Math settings][math] |
| Root execution, FTZ and operation-specific fallbacks | [Sqrt][sqrt] |
| Per-operation policy and algebraic permissions | [Arithmetic policy](arithmetic-policy.md) |

Document a key, its supported choices and fallback order at the consuming
selector. The catalog records those declarations; it does not register future
or unused settings.

## Generate a configuration catalog

Collect the consumers expanded for one package/features/target scope in a
fresh directory:

```sh
mkdir -p target
config_catalog=$(mktemp -d "$PWD/target/clumsy-config.XXXXXX")
CLUMSY_CONFIG_GENERATE="$config_catalog" \
  cargo check --locked -j 2 -p clumsy-compute --features alloc
```

After a successful build, export the collection:

```sh
python3 clumsy-compute-macros/export-config.py "$config_catalog" \
  --scope 'clumsy-compute; features=alloc; host target; successful build' \
  --csv "$config_catalog/settings.csv" \
  --template "$config_catalog/settings.example.json5"
```

`CLUMSY_CONFIG_GENERATE` must be an absolute directory. Use a new directory
for each collection: deleting fragments while keeping identical build inputs
does not force Cargo to expand macros again. A failed build yields a partial
catalog, and even a successful collection covers only expanded consumers.

Entries describe source defaults, choices and fallbacks, not configured
overrides. The generated template comments out settings and activates nothing
until edited. CSV/template destinations are create-only; export beside an
edited input rather than replacing it. [The exporter][exporter] owns CLI and
record-validation details.

## Selecting device kernels for iteration

Use `--no-default-features` with a real operation/dtype selection to reduce
native build scope:

```sh
cargo build --locked -p clumsy-tensor --no-default-features \
  --features cuda,clumsy-kernels/kernel-udiv,clumsy-kernels/dtype-f64
```

This selects the unary F64 scalar-division entries, including their layout and
backward partners. Add other operations and dtypes explicitly. Omitting a dtype
filter retains the selected operation's supported non-decimal dtypes.

`clumsy-kernels` and the [WGPU provider](../backends/wgpu.md#shader-ownership-and-extension)
have independent, additive `spirv` and `wgsl` features. Each embeds its own
archive per family using the same receipt. The provider's default enables
`clumsy-kernels/platform-shaders`: SPIR-V on native targets, both on Apple,
WGSL alone on `wasm32`. The latter selects archives, not a browser runtime.
Disable the provider defaults for an explicit choice. Tensor's `wgpu` feature
enables the defaults; for a custom selection use Tensor's `dynamic` feature
and [link the provider separately](../backends/wgpu.md#enable-and-select).
These features do not select kernels:
[`cargo xtask spirv`](../backends/spirv.md#build-the-existing-kernel-example)
discovers eligible entries from generated source registrations across all
families. Source declarations own fixed workgroup sizes and exclusion reasons;
entries without a fixed shape use 64 invocations. Family metadata may activate
subsystem features such as `ggml`, but does not list publication symbols or
workgroup sizes. The build inventory records packet gaps and lowering failures
before publication.

Cargo features are additive. Another dependency enabling `built-in` restores
the ordinary catalogue. Whole-family selectors include `kernel-unary`,
`kernel-binary`, `kernel-ternary`, `kernel-data`, `kernel-nn`, `kernel-ggml`,
`kernel-optim`, `kernel-reduce`, `kernel-indexing`, `kernel-conv` and `kernel-transformer`.
Dtype selectors cannot create signatures absent from the owning catalogue.
`kernel-ggml` selects GGML codecs and packed products. With `built-in`, enable
`ggml` to include them and the NN family's `cache::q8` entries. With supplied-only images,
`ggml` enables host dispatch without requesting a CUDA artifact.

Decimal Tensor kernels are CPU-only. No selector, including `built-in` or
`all-dtypes`, exports their CUDA/HIP entries. Compute arithmetic is always
available and CPU Tensor decimal APIs need no decimal feature. An absent
native entry returns a lookup error; it does not cause an implicit CPU fallback.
See [scientific workloads](../development/bigdecimal-scientific.md) for CPU use.

After editing an operation export table or its selection features, check the
three pointwise families and their forwarding through the artifact carrier and
host catalogue:

```sh
cargo xtask features --check
```

The check reads the source tables and Cargo manifests without changing them.
It includes host-only decimal operations and explicit selection aliases, and
checks the distinction between strong artifact edges and weak forwarding.
Advertised dtype selectors may exceed a family's actual signatures; the check
does not imply that every operation supports every dtype.

For direct native builds, select the owning family:

```sh
cargo xtask cuda --family unary --sm 89 --ptx 8.8 --release \
  --features kernel-uadd,dtype-f64
cargo xtask amdgpu --family unary --gfx gfx1201 --wave 64 \
  --features kernel-udiv,dtype-f64
```

Use `--family nn,ggml --ggml` or `--all-families --ggml` to build multiple
families. Each SM or GFX/wave configuration gets one Cargo build for all
selected families. CUDA selects packages directly (`-p clumsy-kernels-nn
-p clumsy-kernels-ggml`) and assembles each emitted PTX into its own cubin.
For multiple HIP families, the [image build package](https://github.com/Wireless4024/clumsy-tensor/tree/main/clumsy-kernels/images)
selects only their `cdylib` artifacts. AMDGCN requires LTO, which cannot
produce the families' combined `cdylib` and `rlib` outputs.

For CUDA, use `--module NAME=PATH` to produce standalone cubin files from a
downstream **device crate** (its directory or `Cargo.toml`) or from existing PTX.
Paths can be absolute. From the Clumsy root, this builds one selected family,
one independent Rust library, and one supplied PTX module:

```sh
kernels="$PWD/tools/downstream-kernel-example/kernels"
cargo xtask cuda --sm 89 --ptx 8.8 --release \
  --family binary --features kernel-add,dtype-f32 \
  --module "external=$kernels" --module "explicit=$kernels/write_value.ptx"
```

Omit `--family` to build only the named downstream modules. Rust inputs need a
resolved Cargo lockfile and an NVPTX-compatible library; the host application
is not scanned for registrations. In a mixed build the Cargo feature flags
apply to the built-in family; without a family they apply to all selected Rust
crates.

From an independent project, the installed tool accepts the same downstream
inputs: `clumsy-kernels-artifact cuda --module external=./kernels --sm 89 --ptx 8.8 --release`.
It writes working files under the caller's `target/kernels/downstream/` and
publishes to `target/kernels/images` or `--out-dir`. See
[author-tool installation](../getting-started/installation.md#gpu-kernel-build-cli).
`cargo xtask` retains workspace family selection and requires the workspace
lockfile; the installed command exposes `--locked` and `--offline` explicitly.

Both author builders read module names and package-specific compiler policy from
`[package.metadata.clumsy.image]`. The [package image policy](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/artifact/README.md#package-image-policy)
defines the accepted keys, explicit override precedence, and panic-feature mapping.
Unknown keys in that table are errors before image compilation.

For a downstream host that embeds CUDA through a Cargo artifact dependency,
`clumsy-kernels-artifact print-config --sm 89 --ptx 8.8` prints its Cargo
configuration with explicit device flags. Choose the processor and PTX level
for your compiler and device, then merge the printed tables into the host
workspace's `.cargo/config.toml`. Copy the checkout's dated `rust-toolchain.toml`
too. See [generated CUDA configuration](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/artifact/README.md#generate-downstream-cuda-configuration)
for installation, environment-override precedence and the installed-core panic policy.

A downstream device crate whose build script needs the compiled processor, wave
size or PTX level takes [`clumsy-rustflags`](https://github.com/Wireless4024/clumsy-tensor/tree/main/clumsy-rustflags)
as a build-dependency. `clumsy-compute` and `clumsy-gpu-intrinsics` read the
rustflags through the same crate, so all three parse them with one grammar.

**CUDA instruction scheduling.** Both `clumsy-kernels-artifact cuda` and
`cargo xtask cuda` prepare and select the package's
native NVPTX linker wrapper for Rust inputs on Linux, Windows and macOS. Its
standalone [Rust source](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/artifact/src/nvptx_linker/driver.rs)
uses only `std`; it needs neither Bash nor another interpreter. The selected
toolchain's `llvm-bitcode-linker` still links and optimizes the bitcode. Its single
`llc` call uses `list-ilp` and top-down machine scheduling, with register-pressure
tracking left at the pinned LLVM default (enabled). Execution-time effects
depend on the kernel, shape and GPU. Prebuilt PTX is not rescheduled.

The builder compiles the native wrapper with the selected `RUSTC` and prepares
its native `llc` and `opt` copies before launching Cargo. A preparation lock and
source/host freshness checks let concurrent builds reuse the complete executables.
They live under `target/nvptx-linker/`, using `.exe` on Windows. LLVM tools are
resolved at link time from rustc's selected-toolchain PATH, before the shim is
prepended for the child process. Setting
`CARGO_TARGET_NVPTX64_NVIDIA_CUDA_LINKER` suppresses automatic wrapper selection.
For a linker selected only in Cargo configuration, use `--no-scheduler-overrides`:
the shared builder constructs its own rustflags and does not inspect Cargo configuration when
choosing the scheduler.

To prepare the executables separately and print the linker path:

```sh
cargo xtask nvptx-linker
```

The standard CUDA builder path also prepares the optional LLVM-23 native
pass and loads it into `opt`; it requires the matching SDK and C++ compiler.
`cargo xtask amdgpu` enables the same NoAlias capability with its selected AMD
plugin. `--noalias=false` disables this optimization on either builder. A custom
CUDA linker, `--no-scheduler-overrides`, or HIP's `--plugin off` also leaves
NoAlias loads ordinary. The capability flag is set only when the builder supplies
the pass. Plain Cargo needs no flag or plugin; sourcing `tools/cuda-env.sh`
explicitly enables both for subsequent CUDA builds. Neither mode changes the
handle's caller contract.

`cargo xtask nvptx-linker --noalias` prepares the wrapper and plugin separately,
printing the linker path followed by the plugin path. The Bash setup uses this
command and exports `CLUMSY_NVPTX_OPT_PLUGIN` and `CLUMSY_NATIVE_PLUGIN` together
with the target-specific `--cfg=clumsy_noalias_plugin`. The latter environment
variable also makes device compilation notice a rebuilt plugin at the same path.
Custom build pipelines must supply both the pass and its capability flag.

The [scheduler setup guide](../development/cuda-debugging.md#cuda-scheduler)
includes ordinary-rustc preparation, PowerShell/Bash use and Cargo paths with
spaces. Windows builds needing response-file support can select the existing
[vendored delegate](../getting-started/windows.md#larger-cuda-builds-on-windows)
through `CLUMSY_NVPTX_BITCODE_LINKER`; the wrapper forwards its arguments intact.

Host portability does not provide a CUDA toolkit on every OS. A macOS host can
compile the wrapper and generate PTX with suitable Rust LLVM tools; assembling
that PTX or running CUDA kernels requires a supported CUDA environment. NVIDIA
[dropped native macOS CUDA development/runtime support in CUDA 11](https://docs.nvidia.com/cuda/archive/11.0_GA/cuda-toolkit-release-notes/index.html).

For stock scheduling, add `--no-scheduler-overrides` and rebuild:

```sh
cargo xtask cuda --family nn --ggml --sm 89 --ptx 8.8 --release --no-scheduler-overrides
```

Both modes write to the same image path. This opt-out suppresses automatic
wrapper selection; it leaves the environment or Cargo-configured linker in control.
For ordinary Cargo builds, use the [scheduler setup guide](../development/cuda-debugging.md#cuda-scheduler).
Plain Cargo without that configuration keeps the toolchain default.

Raw PTX is assembled unchanged, using its own ISA and debug information
and the requested `--sm`. The command writes one `.cubin` per input:
`target/kernels/<family>/` for built-ins and `target/kernels/downstream/<name>/`
for downstream code, with the architecture, PTX version and variant beneath.
Supplying those cubins to a consumer is a separate step.

Selected HIP images live under
`target/kernels/unary/gfx1201/release/selected/`; they do not replace the
complete image in `target/kernels/images`. Both `xtask cuda` and `xtask amdgpu`
accept `--out-dir <dir>` to publish loader-shaped images and receipts directly
to an explicit store, including selections. A CUDA image for a suffixed
architecture such as `sm_90a` is published only this way, because a runtime
directory load rejects a store that holds one. Supply the store through the
consumer's image-loading option. Required support operations, such as DATA
copies, need their own selected or separately supplied images.

Each Clumsy device package records Cargo's resolved feature names in its image
manifest. Before embedding a known built-in HIP image, the host checks that the
image covers its required operation and dtype selections and any GGML entries.
`built-in` requests all pointwise operations and dtypes, so a selected image
cannot replace a full image through a per-family override. An image with a
broader selection can cover a narrower request. Missing package-selection
metadata requires a rebuild. This check applies to every HIP image the host
build embeds, from the store or an override; runtime-supplied images continue
to be checked by their actual entries.

Keep selective HIP building separate from suite execution: `--features`
cannot be combined with `--test`. A pointwise HIP `--test` builds all three
pointwise families before running the Tensor suite, whose host build embeds every
family: the others must already be published.

The project nightly and backend prerequisites still apply. See
[CUDA](../backends/cuda.md), [HIP](../backends/hip.md), [GPU CLI][artifact-cli] and
[HIP builder][amdgpu] for panic diagnostics, optimization level, line tables and
bounded all-family builds. The builders own exhaustive flags and cleanup rules.

### Distribution archives

Both native builders accept comma-separated targets. `--distribution` compiles
each target independently and writes one compressed archive per module and
backend. Run the backends in stages so they can each use the available CPUs:

```sh
cargo xtask cuda --family binary --sm 80,89,120 --ptx 8.8 --release --distribution
cargo xtask amdgpu --family binary --gfx gfx1036,gfx1201 --distribution
```

Targets can build concurrently. Each target keeps its own compiler flags and
cache, with the selected workspace families in one Cargo graph. The graphs
share one jobserver, so a free slot can run a job for any target. The budget
defaults to the available logical CPUs. Set `CARGO_BUILD_JOBS` to a smaller
positive number to limit compilation, assembly and packaging. Separate
invocations do not share a budget.

CUDA finishes preparing **all** requested PTX before starting `ptxas`. If
`ptxas --help` advertises `--split-compile`, each image reserves four slots
(or the entire budget if smaller). For example, 32 slots allow eight concurrent
`ptxas --split-compile=4` processes across all families and SMs. Without that
option, each process gets one slot. PTX-only builds skip this stage.

After all targets finish, native packaging starts the largest family that
fits in the free slots. Below 200 MiB of uncompressed payload, each distribution
archive compresses on the calling thread in one slot. Larger archives reserve
one slot per 128 MiB job, rounded up, capped at
eight slots and the CPU budget. A one-slot allocation never starts a background
worker. For example, on 32 CPUs, 1,073 MiB, 444 MiB and 208 MiB families can
compress together using 8, 4 and 2 slots respectively.

CUDA invokes Cargo for each SM. `--sm sm70:ptx70,sm89:ptx88,120 --ptx 8.7` builds the three
targets at PTX 7.0, 8.8 and 8.7 respectively; `--ptx` supplies the level for
bare SMs. One SM cannot occur twice, and the Rust builder checks the actual
PTX header against the requested pair. Ordinary builds then run ptxas on each
SM's own PTX. A distribution build packages all requested
cubins and only the highest numeric SM's PTX, regardless of list order. There
is no rewrite of a PTX target and no reuse of another target's compilation.
Multi-target CUDA distribution requires Rust inputs; a single prebuilt PTX
must already declare the requested target. Suffixed architectures such as
`sm_90a` remain available for loose builds, but are not numeric runtime archive
targets.

**PTX-only CUDA distribution.** Set `CLUMSY_CUDA_PORTABLE=1` on the publisher
and the consuming Cargo build. `xtask cuda --distribution` then accepts Rust
inputs, builds each requested numeric SM with Rust/LLVM, and puts its raw PTX
in the archive instead of invoking `ptxas`. At load, the driver JIT receives
the highest PTX target not newer than the device. A card older than every
member is unsupported; no PTX target is relabeled.

```sh
export CLUMSY_CUDA_PORTABLE=1 CLUMSY_BUNDLE_SMS=80,89
cargo xtask cuda --all-families --ggml --sm "$CLUMSY_BUNDLE_SMS" --ptx 8.8 \
  --release --distribution --out-dir target/portable-cuda
CLUMSY_KERNEL_BUNDLE="$PWD/target/portable-cuda" \
  cargo build --release -p clumsy-kernels --features cuda,bundle,built-in,ggml
```

Use a fresh output store. For a single SM matching Cargo's actual PTX target,
the host build can package that PTX directly without the publication step.
For multiple SMs, supply the per-SM archives; a single Cargo artifact cannot
represent two independent target compilations. Ordinary CUDA and HIP archive
formats are unchanged.

| Mode | Native output | Native zstd level | Shader zstd level |
| --- | --- | --- | --- |
| Development | Loose cubins or code objects in `target/kernels/images` | Uncompressed | 9 |
| `--distribution` | `<module>.cuda.tar.zst` and/or `<module>.hip.tar.zst` in `target/kernels/distribution` | 19 | 19 |

All compressed archives use a 128 MiB window (window log 27). Distribution
enables long-distance matching. Development shader archives and directly
embedded portable PTX use single-threaded level 9 without long-distance matching.
The vendor-math stores live under `target/kernels/vendor-math`. `--out-dir` selects an explicit
store; selected or debug-assertion distribution builds require it. A publisher
packages only the current build's outputs, not old files in a store. Keep loose
and archived files for one module/backend in separate stores.

`cargo xtask spirv --distribution` sizes the worker pool independently for
each module's SPIR-V and WGSL archives, subject to the same limits and `--jobs`.

The native tar begins with a manifest and groups its images by target. At load,
the runtime keeps the exact card's cubin or code object. If CUDA has no exact
cubin, it compiles the archived PTX when the card meets that PTX target. For the
example above, a missing SM below 120 gets an error describing the available
targets and the PTX floor. HIP requires an exact gfx member. A solid zstd stream
decodes preceding members to reach the selected image, then stops; those
preceding images are not retained.

Supply the store at runtime through `Image::from_directory` or
`CLUMSY_KERNEL_IMAGES`. To embed it, set `CLUMSY_KERNEL_BUNDLE` to the store
when building the host. Keep each `<module>.<backend>.receipt.json` beside its
archive: it provides the verified symbol metadata without build-time decoding.
The compressed bytes enter the executable and decoding occurs at module load.
Explicit native archives embed without the `built-in` feature or CUDA's
`bundle` feature. The [kernel catalogue guide](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/README.md#compressed-distribution-and-embedding)
describes selection features and per-family HIP overrides.

### Diagnose assembly cost entry by entry

[`ptxas-entries.py`][ptxas] runs `ptxas --entry` serially on saved PTX.
It requires Linux, Python with `os.pidfd_open`, CUDA `ptxas` and GNU
`readelf`. It does not rebuild Rust or execute GPU kernels.

Choose a matching architecture and a new output directory. Start with one entry:

```sh
python3 tools/ptxas-entries.py path/to/unary.ptx --arch sm_89 \
  --output-dir target/ptxas-entry-pilot \
  --entry clumsy_uadd_f64_contiguous
```

The default wall timeout is 60 seconds per entry. Repeat `--entry` for a
bounded set; omitting it sweeps all discovered entries and can take hours.
The tool owns output schemas, timeout cleanup and isolation checks.
Each attempt reparses the module, so isolated times cannot simply be added
to predict full-module assembly time or peak memory.

### Pointwise crate ownership

| Family | Owner |
| --- | --- |
| `unary` | One-input operations, scalar-bound arithmetic and unary backward partners |
| `binary` | Two-input arithmetic, extrema and comparisons |
| `ternary` | FMA, conditional selection and tensor-bound clamp |

The leaf APIs are reexported as `clumsy_kernels::{unary,binary,ternary}`.
Images and environment overrides use those family names. Use the matching
[typed module declarations][modules] when supplying positional images; do not
infer slots from an obsolete combined-family layout.

[macros]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute-macros/src/lib.rs
[config]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute-macros/src/build_config.rs
[exporter]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute-macros/export-config.py
[ops]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/ops.rs
[rows]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/reduce/src/rows.rs
[cpu-fork]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/execution/parallel.rs
[bound]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/ops/bound.rs
[math]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/math.rs
[sqrt]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/ops/sqrt.rs
[artifact-cli]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/artifact/src/cli.rs
[amdgpu]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/artifact/src/amdgpu.rs
[ptxas]: https://github.com/Wireless4024/clumsy-tensor/blob/main/tools/ptxas-entries.py
[modules]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/src/lib.rs
