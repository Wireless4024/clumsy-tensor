# SPIR-V and WGSL artifacts

The author-side `spirv` command discovers source-eligible Clumsy compute
and kernel-family bodies into validated logical SPIR-V and, for each module
that translates, WGSL. It preserves
their `Global` handles, argument types and pointwise traversal while LLVM can
still inline and simplify them. Each `#[kernel]` exports a zero-argument shader
entry under its own name, which rebuilds its packet from storage bindings and
the packet's host bytes through
[`clumsy_compute::shader_arg`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/shader_arg.rs),
then calls the kernel.

The separate [WGPU provider](wgpu.md) runs the family entries that
`cargo xtask spirv` builds into the image store and `clumsy-kernels` embeds
as each module's WGPU variant, for the Tensor operations its guide lists and kernel launches. It owns shader loading, bindings, allocation extents and dispatch behind
the public Dynamic interface. The checked-in shader example and artifact tests
also exercise the output directly through WGPU/Vulkan. Packets whose fields
have no shader argument form remain outside the artifact profile and appear in
the build inventory with that reason. Source eligibility does not establish
Tensor dispatch support.

## Prerequisites

Use the checkout's [pinned nightly](../getting-started/installation.md#rust-toolchain)
with `rust-src` and `llvm-tools`, and the
[LLVM 23 host development SDK](../getting-started/installation.md#llvm-23-build-host)
with a C++ compiler. The SDK needs `llvm-link`, `opt` and `llc` with the SPIR-V
backend. Rustc and the SDK must both use LLVM major 23. Install SPIR-V Tools
providing `spirv-opt` and `spirv-val` as well.
For the NN family's BF16 cooperative matrix entry both tools must understand
`SPV_KHR_bfloat16` (tested with v2026.1; v2025.1 rejects the capability).

`LLVM_CONFIG` selects the SDK configuration tool, defaulting to `llvm-config-23`;
`CXX` defaults to `clang++`. `SPIRV_OPT` and `SPIRV_VAL` can select the corresponding
SPIR-V Tools executables. `--toolchain` selects the donor Rust toolchain.
Compilation and shader validation need no GPU. The optional hardware checks
require a Vulkan driver and a discrete or integrated GPU; they reject software
adapters.

## Build the existing-kernel example

Run from the repository root:

```sh
cargo run --locked -p clumsy-kernels-artifact --features spirv -- \
  spirv --manifest-path tools/spirv-kernel-example/Cargo.toml \
  --entry clumsy_copy_u32 \
  --entry clumsy_copy_u32_inline \
  --entry clumsy_copy_u8 \
  --entry clumsy_copy_u8_inline \
  --entry clumsy_fill_u32 \
  --entry clumsy_tanh_f32_contiguous \
  --entry clumsy_sigmoid_f32_contiguous \
  --entry clumsy_silu_f32_contiguous \
  --entry clumsy_powi_f32_contiguous \
  --entry clumsy_elu_f32_contiguous \
  --entry clumsy_erf_f32_contiguous \
  --entry clumsy_normcdf_f32_contiguous \
  --entry clumsy_add_f32_contiguous \
  --entry clumsy_spirv_copy_u32_unaligned \
  --entry clumsy_spirv_copy_storage \
  --entry clumsy_spirv_u24_roundtrip \
  --entry clumsy_spirv_copy_u32_from_end \
  --entry clumsy_spirv_copy_u8_from_end \
  --entry clumsy_spirv_shift_right_i32 \
  --entry clumsy_spirv_signed_ops_i32 \
  --entry clumsy_spirv_butterfly_sum_f32 \
  --entry clumsy_spirv_relay_u32 \
  --entry clumsy_spirv_walk_u32 \
  --entry clumsy_spirv_mirror_packed_u32 \
  --entry clumsy_spirv_tally_atomic_u32 \
  --entry clumsy_spirv_subgroup_exchange_u32 \
  --entry clumsy_spirv_workgroup_workers_u32 \
  --entry clumsy_matmul_bf16_f32_inline \
  --entry clumsy_rmsnorm_f32_workgroup \
  --entry clumsy_rmsnorm_bf16_workgroup \
  --entry clumsy_sum_all_f32_inline \
  --workgroup-size 64,1,1 \
  --entry-workgroup-size clumsy_matmul_bf16_f32_inline=256,1,1 \
  --entry-workgroup-size clumsy_rmsnorm_f32_workgroup=256,1,1 \
  --entry-workgroup-size clumsy_rmsnorm_bf16_workgroup=256,1,1 \
  --target-dir "$PWD/target/spirv-example/build" \
  --out-dir "$PWD/target/spirv-example/artifacts" --locked
```

The default workgroup size is `64,1,1` for entries without a source-owned shape.
Each requested zero-argument Rust
export becomes a separate shader with a compute entry named `main`. The builder
writes `<entry>.spv` and `<entry>.json`, and `<entry>.wgsl` when the module
translates; the receipt records the donor layout, workgroup size, compiler
versions, features, native math policy, declared device-library inputs, storage
bindings and the entry's records. Its `bindings` array is sorted by descriptor
group and binding and records `group`, `binding` and `access` (`read` or
`read_write`) from the SPIR-V's own decorations. Intermediate LLVM modules and
command logs remain under `--target-dir`.

Without an entry filter, the builder discovers every generated wrapper whose packet
has a shader form. `#[kernel(shader_workgroup = [256, 1, 1])]` declares an
entry's fixed workgroup size beside its implementation. The matrix product and
RMSNorm entries above declare 256 invocations; full sum declares 512.
The number of active workers can be smaller.
`--entry-workgroup-size ENTRY=X,Y,Z` remains a diagnostic override for a
selected entry without a fixed shape, and cannot contradict a source declaration.

`cargo xtask spirv` selects all kernel families by default. Family manifests
may activate a subsystem feature such as `ggml`; they contain no publication
symbol or dtype lists. Source declarations exclude unsupported execution or
binding contracts with `shader_exclude = "reason"`; source cfg gates continue
to exclude expanded floats and unsupported modules.

`--family data,unary` selects whole families. `--entry` applies the same
filter to every selected donor. To build different exports from different
families together, use `--family-entry` instead:

```sh
cargo xtask spirv --locked --verify --store target/selected-shaders \
  --family-entry data=clumsy_fill_u32 --family-entry unary=clumsy_silu_f32_contiguous
```

Only the named families and exports are selected. Use a separate store for
partial builds: they replace each selected family's archives. `--jobs` shares
one budget across concurrent families, their Cargo compilations and entry
lowering, bounded by available CPUs and `CARGO_BUILD_JOBS`. Excess families queue.

Each build writes `shader-inventory.json` in its output directory. It records
compiled entries, explicit exclusions, unavailable packet forms, diagnostic
filter omissions, and every lowering failure. Any selected failure prevents
module publication, even when sibling entries compiled. Optional WGSL
translation failure still permits a validated SPIR-V record.

### Verify the published SPIR-V

Add `--verify` to check the artifacts after publication, without a GPU:

```sh
cargo xtask spirv --locked --family optim --verify  # one family
cargo xtask spirv --locked --verify                 # all built-in families
```

Look for `SPIRV_VERIFY_PASS` with the entry and record counts for each module.
The check reopens the archive and receipt, verifies the archive and member
hashes, and checks the ordered entries, bindings and requirements against the
build results. It runs `spirv-val --target-env vulkan1.2` on the matching loose
files, including cached and fallback records. With an explicit manifest and no
`--name`, it checks just the loose files and their receipts.
An empty selection, mismatch or validation error fails the command.

This does not qualify WGSL translations, driver compilation or numerical results.
The [release checks](../development/testing.md#pre-release-checks-and-manual-tagging)
separate artifact validation from Vulkan pipeline creation.

### Incremental builds

Reuse `--target-dir` for Cargo and the compiled LLVM plugin, and `--out-dir`
for the individual shader files and receipts. The builder checks the plugin's
source, compiler, LLVM SDK settings and binary hash before reuse. Concurrent
families in `cargo xtask spirv` can share one plugin compilation.

The builder disables rustc incremental compilation only for the WASM donor.
It needs the non-incremental inlining choices for shader legalization. Host
builds and tests keep their own Cargo settings.

Each build discovers the family's exports once. An unchanged donor and
matching build inputs let an entry skip linking. After a Rust edit, LLVM
links just the definitions needed by each selected entry. If that bitcode
and the other inputs still match, the entry skips optimization, lowering
and code generation. Changes to shared inputs such as the lowering pass
or device libraries invalidate all affected entries. A source edit can
change more than one entry's bitcode even when the results would agree.

`SPIRV_BUILD_CURRENT` means the recorded SPIR-V hashes matched and the
builder reused those validated files. `SPIRV_BUILD_PASS` means it compiled
and validated the entry. Both paths reflect the bindings and requirements
again and attempt WGSL translation for eligible records.

### Entry records

An entry is published as an ordered list of records, most native first. Each
record is one SPIR-V module with its own `requirements`: the SPIR-V version,
[workgroup storage](#workgroup-memory-and-barriers), the capabilities and
extensions the module declares, its execution modes other than the workgroup
size and, for a [BF16 cooperative matrix](#bf16-cooperative-matrices), its
`bf16_mma` dimensions `[M, N, K]`. Every record of an entry computes the same
function over the same bindings, and the
[WGPU provider](wgpu.md#shader-ownership-and-extension) runs the first one
whose requirements its device grants. On a device that meets the
[numerical policy](#current-profile-and-numerical-policy) their results
agree, apart from the sign and payload of a NaN.

The builder lowers one optimized module once per record. Compute code asks
`spirv::native(..)` whether the record being built has an optional device
capability, the pass answers with a constant, and the side not taken folds
away. Both `spirv` and `cargo xtask spirv` accept `--int64 software|native`.
The default, `software`, lowers U64/I64 through U32 words and rejects any emitted
record requiring Int64. The preferred record still enables `float16`, `subgroup`
and `float64`, and declares what its floats keep as described below. Explicit
`--int64 native` also enables native Int64 in that record. A shader that then asks nothing
optional is the entry's only record, as a contiguous entry that computes in
no float is: an integer cast, a selection or `identity`. Otherwise the portable
lowering follows as the last record, `<entry>.1.spv`, for a device that
refuses the first. Either form may be missing: `SPIRV_BUILD_NO_PORTABLE` names
why an entry runs only where its preferred record is granted, and
`SPIRV_BUILD_NO_PREFERRED` why an entry kept the portable record alone.
The BF16 matrix entry deliberately emits only a preferred record. Its
fallback is a separate inline GEMM entry with a different workgroup size.

Receipts record the Int64 policy, preferred capability mask and each record's
`lowering` profile (`preferred` or `portable`) separately from the requirements
that survive optimization. Build and cache-hit messages report
`lowering=preferred` or `lowering=fallback-only`; a capability-free preferred
success remains distinguishable from a fallback. Switching the Int64 policy
invalidates the existing entry cache. Runtime selection still uses the emitted
requirements and chooses the first compatible record.

A record with native `half` values declares `DenormPreserve`,
`SignedZeroInfNanPreserve` and `RoundingModeRTE` for 16-bit floats. Without
them Vulkan lets a device flush denormals, drop the sign of zero, NaNs and
infinities, and round a narrowing toward zero; with them a `half` result
that is not a NaN is the one the portable record's codec gives.

The first record also declares `SignedZeroInfNanPreserve` for 32-bit floats
where its module computes in them. Without the mode a driver may assume that
no NaN or infinity occurs: the Mali-G68 that ran the example answers a NaN
input to Accurate SiLU with a zero, and with the mode with a NaN. The portable
record declares no mode, so that it runs on every device, and leaves those
answers to the driver. A device that does not honor the mode takes the
portable record, whatever else it grants.

A native record with F64 intermediates declares `SignedZeroInfNanPreserve`
and `RoundingModeRTE` for 64-bit floats. Full F16 affine needs these
intermediates to preserve its rounding contract and therefore has no portable
record. It does not require 64-bit denormal preservation: the smallest nonzero
product quantum of two F16 values is `2^-48`, far above the F64 subnormal range.
Ordinary F64 resource loads and stores use the same exact eight-byte transport
as wide integers. F64 bitcasts can bridge directly to two U32 words, so these
operations admit Float64 independently of native Int64. Scalar U64/I64 conversions
to and from F32/F64 also support software integers; see the
[conversion boundary](../features/clumsy-kernels.md#shader-storage).

LLVM writes these modes without their capabilities, so the builder adds each
mode's `OpCapability` declaration before SPIRV-Tools sees the module.

Published SPIR-V has passed LLVM representation checks and `spirv-val` for
Vulkan 1.2. The WGSL translation is a second, best-effort product. It must also
pass a scan for the
[signed instructions Naga would translate as unsigned](#signed-integer-operations)
and the [float comparisons it would give another NaN result](#float-comparisons),
Naga's baseline capability validation, a WGSL parse/validation round trip, and
declare the bindings the SPIR-V declares. An entry that fails one of these is
published without a translation, `SPIRV_BUILD_NO_WGSL` names the reason, and it
runs only where a driver takes SPIR-V. The translation is made from the last
record, and only when that record asks nothing optional: WGSL carries no
requirements a device could be compared with. None of these checks establishes
hardware results or performance.

A translation can pass two limits that WGSL only guarantees up to: 8192 bytes
of variables declared in one function and 2047 elements in one array
constructor. Naga, which reads the translation for the
[WGPU provider](wgpu.md#shader-ownership-and-extension), enforces neither, so
such a translation is still published and `SPIRV_BUILD_WGSL_LIMIT` names each
limit it passes; another WGSL implementation may refuse it. Some NN matrix
products exceed the first limit, and the `iq1_s`, `iq1_m` and `iq2_s`
decoders exceed both with their [codebooks](#constant-tables).

Hardware tests identify whether they load emitted WGSL or native SPIR-V; the
[WGPU provider](wgpu.md#shader-ownership-and-extension) loads the `.spv` itself
on Vulkan. A Vulkan device must enable a feature for every capability a module
declares, used or not, and SPIRV-Tools 2025.1 keeps an `Int8` capability after
removing all 8-bit types. The builder drops that declaration from a module
with no 8-bit integer type and records every other capability in the record's
requirements; it does not refuse one. The device that loads the module decides.

A family entry takes one storage binding per `Global` field in field order and
the packet's bytes in the next binding; the receipt records the bindings.
A packet without a shader argument form still gets an entry, which the builder rejects
when selected.

The following are examples from the runtime catalogue that `cargo xtask spirv`
publishes. It holds every source-eligible wrapper of a family, including the
[additional pointwise builds](../features/clumsy-kernels.md#additional-pointwise-shader-builds),
each with its own launch requirements. A row shows how one kind of entry is
named and what packet it takes; the words and element types it names may be
a sample of that kind, not its whole list.

| Shader entry | Packet |
| --- | --- |
| `clumsy_copy_<W>` for the words `u8`, `u16`, `u32`, `u64` | `CopyArgs<W>` |
| `clumsy_copy_<W>_inline` for the same words | `CopyArgs<W, Axes<2, 4>>` |
| `clumsy_fill_<W>` for the same words | `FillArgs<W>`; the fill value keeps all storage bits, including both halves of a `u64`. The length and byte origin stay bounded. |
| `clumsy_<op>_f32_contiguous` for `abs`, `affine`, `ceil`, `clamp`, `cos`, `cube`, `derivative_exp`, `derivative_sign`, `elu`, `erf`, `exp`, `floor`, `gelu`, `identity`, `log`, `log10`, `log1p`, `neg`, `normcdf`, `powf`, `powi`, `recip`, `relu`, `round`, `rsqrt`, `sigmoid`, `sign`, `silu`, `sin`, `sqr`, `sqrt`, `tanh`, `uadd`, `udiv`, `umul`, `usub` | `UnaryArgs<f32, P>`; `P` is the operation's parameter: the operation itself, a scalar or `()` |
| `clumsy_<op>_f32_strided` for the same operations | The same `UnaryArgs<f32, P>` with flat or inline axes; external axes have no shader form |
| `clumsy_<op>_bf16_contiguous` and `clumsy_<op>_bf16_strided` for the F32 list without `cos`, `derivative_exp`, `derivative_sign`, `log10`, `log1p` and `sin` | `UnaryArgs<BF16, P>`, flat for the first and with flat or inline axes for the second |
| `clumsy_add_f32_contiguous` | `BinaryArgs<f32, f32, Add>` |
| `clumsy_where_<M>_<V>_contiguous` and `clumsy_where_<M>_<V>_inline_grid_stride1` for the masks `u8`, `u16`, `u32`, `i64` and the values `f32`, `f64`, `f16`, `bf16`, `u8`, `u16`, `u32`, `i64` | `WhereArgs<M, V>`, flat for the first and with inline axes for the second |
| `clumsy_fma_f32_contiguous` and `clumsy_fma_f32_inline_grid_stride1` | `FmaArgs<f32>`, flat for the first and with inline axes for the second |
| `clumsy_cast_<S>_<D>` between `u8`, `i8`, `u16`, `i16`, `u32`, `i32`, `f16`, `bf16` and `f32` | `CastArgs<S, D, Axes<2, 0>>` with a flat layout; external axes have no shader form |
| `clumsy_dequantize_<format>_bf16` for `q8_0`, `q2_k`, `q4_k`, `q5_k`, `q6_k`, `iq1_s`, `iq1_m`, `iq2_xxs`, `iq2_xs`, `iq2_s`, `iq3_xxs`, `iq3_s` and `iq4_xs` | `DecodeArgs<BF16, B>` for the format's block `B`, with a flat or inline layout; external axes have no shader form |

| Hand-written entry | Body called | Arguments |
| --- | --- | --- |
| `clumsy_spirv_copy_u32_unaligned` | Existing `Memory` unaligned IO primitives | `Global<u8>` views; separate primitive qualifier |

The inline copies take their geometry from the packet. Decoding adds no copy,
fill, activation or arithmetic; those bodies remain in their existing owners.
The ggml family lists its dequantize entries under its `ggml` feature. They
are the entries the native devices run: a flat packet of whole blocks decodes
one block to an invocation, and any other packet, a view's inline axes
included, decodes one value to an invocation. Their first record reads the
blocks' half-float scales natively and declares `Float16` and `Int16` with
the half float controls; their second is portable. The codebooks of the IQ
formats are [constant tables](#constant-tables) of the shader, read where the
native devices read the same statics. With `--int64 native`, the first record of a format whose
codes are eight bytes to an entry, `iq1_s`, `iq1_m`, `iq2_xxs`, `iq2_xs` and
`iq2_s`, also declares `Int64`. The default software policy and the portable
fallback take each entry as [two words](#multiply-high-and-number-extrema). The ggml
family's dequantize entries decode every GGML format to F32, F16 and BF16. The Data family separately supplies
block-scaled E4M3FN decoders to F32, F16 and BF16 with flat or inline views;
see [Data shader entries](../features/clumsy-kernels.md#data-shader-entries).
The additional unaligned-U32 entry qualifies `load_unaligned::<u32>` and
`store_unaligned` directly through `Global<u8>` views and the existing execution
queries. Its `len` counts contiguous four-byte records, and both byte origins
can have any residue. It is a separate primitive check.
See the [runnable example](https://github.com/Wireless4024/clumsy-tensor/tree/main/tools/spirv-kernel-example)
for its complete binding, range, alignment and lifetime contract.

For another library, `--manifest-path` selects its manifest and `--package`
selects a workspace member when needed. The diagnostic `--entry` filter accepts
repeated options or comma-separated export names, including raw zero-argument
exports that are not generated wrappers. Package default features are disabled;
`--features` selects explicit package features. `--offline` and `--locked`
control dependency resolution. The CLI admits workgroups with nonzero
dimensions, at most 1024 invocations, X/Y at most 1024 and Z at most 64. The
runtime also checks the compiled workgroup against the selected device's
dimension and invocation limits; building a larger group does not establish
device support. The
example's shared traversal requires workgroup and grid Y/Z dimensions of one.
Run this compiler before the host build; it rejects recursive use from a
`build.rs` environment.

The dispatch-grid profile retains the
[WebGPU core-default limit](https://www.w3.org/TR/webgpu/#dom-supported-limits-maxcomputeworkgroupsperdimension)
of at most 65,535 dispatched workgroups per axis. Executed dispatches
must have `1..=65535` workgroups on every axis. Generated entry glue checks that
range before calling the Rust entry and returns without running it for an
invalid grid. The host must reject out-of-profile configurations itself; a
larger limit on a raw Vulkan device does not enlarge this artifact profile.
The dispatch and local-size bounds make the shared X-only global stride
nonzero and representable. Compute supplies that fact inside kernel execution,
so scalar packet tails do not retain infeasible zero-stride loops. Raw group
count queries remain unconstrained for the entry guard. These bounds do not
validate payload extents or arbitrary kernel arithmetic. Empty work may be
skipped by the host.

## Compute owns the linked LLVM leaves

The builder sets `cfg(clumsy_spirv)` throughout the donor dependency graph.
This is a shader build mode, not a new Rust `target_arch` or a Compute Cargo
feature. Rust emits LLVM bitcode using `wasm32-unknown-unknown`; no WASM execution
or WASM instruction translation is involved.

[`clumsy-compute/build.rs`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/build.rs)
assembles the canonical
[`clumsy_spirv.ll`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/llvm/clumsy_spirv.ll)
with rustc's LLVM tools, alongside the BF16 helper bitcode. It declares the
resulting files through the same device link-argument list used for the NVPTX
helpers, and writes that exact list to `device-libraries.json` in Cargo's build
output directory. The artifact builder locates it through Cargo JSON messages
and links the declared bitcode explicitly. It does not rediscover helper files
with directory globbing or parse generated Rust LLVM text for signatures.

Donor compilation suppresses native library linking for incidental dependency
WASM outputs. Those outputs are not the shader artifacts. The final shader
link still requires all live helpers to resolve. The LLVM pass handles resource
origins, address spaces, byte accesses and representation validation through
LLVM APIs. Workgroup dimensions come from the entry's declared configuration.

LLVM IR optimization remains at O3. The SPIR-V encoder uses `llc -O0` to avoid
the backend's merge-instruction scheduling issue; this does not remove the IR
optimization or the required `spirv-opt -O` stage. Strict SPIR-V validation
remains mandatory. Naga validation of the SPIR-V input and of the emitted WGSL
decides only whether an entry keeps a translation.
Switches are lowered before CFG structurization. The final LLVM verifier
rejects undefined branch conditions and loops with no control-flow exit before
they reach the encoder. Every pass rejection states its reason, naming the
function or workgroup variable where one applies, and makes `opt` exit with
status 1 without a crash trace. These choices establish the current build
contract and do not make a performance claim.

LLVM preserves read-only roots as SPIR-V `NonWritable` block members. Naga 30's
SPIR-V frontend loses that member access on modern `Block` + `StorageBuffer`
declarations. The builder restores `read` by descriptor group and binding
from the same SPIR-V declarations it records in the receipt. A pass that only
reads a writable buffer still needs `read_write` to match the pipeline layout.
The builder validates the adjusted module and checks the bindings again after
reparsing WGSL. Atomic storage requires `read_write` even for `atomicLoad`.

## Reusing arguments and byte offsets

The WASM32 layout remains in force while LLVM inlines the ordinary by-value
argument structs and replaces their fields with scalar values. The builder
raises LLVM's inline threshold far above its default for this: at the default
a large element closure stays a call that reads its captures through a pointer
to its caller's local, which the final verifier refuses. LLVM keeps separate
limits for cold call sites, so a callee can still survive. Only after
pointer-containing donor objects have disappeared can the module use the
logical shader representation. A surviving pointer aggregate, unresolved
pointer-to-integer conversion or unsupported dynamic resource displacement
is a build error. A `Global` slot in a packet carries a binding byte offset,
never a host address.

A storage byte displacement is signed, as LLVM's GEP offsets are, and needs
no proof. The pass adds it to the root's byte offset and takes the word with a
logical shift and the byte lane from the low two bits, which is exact for any
word of a binding below 4 GiB, before or after the root.
Keeping every access inside its binding is the caller's obligation.
Workgroup displacements start at their actual allocation. A valid final access
stays inside that allocation; intermediate cursors may leave it and return.
Lowering preserves their modular displacement without requiring a separate
optimizer range proof or adding a clamp. Statically invalid extents are build
errors; this is not a runtime bounds check. The optional hint
[`memory::bounded(index, count)`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/memory.rs)
reaches the pass as a marker that stays a call until the access is
resolved and then becomes an unsigned minimum with `count - 1`. On every
other target it is the index itself, checked where debug assertions are on.

A family entry decodes each field at its host offset: a `Global` from its
binding and byte offset, scalars from their bytes. A value the shader cannot
represent makes the entry return without running the kernel. The
[`shader_arg` module](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/shader_arg.rs)
owns the format, its limits and the host's obligations.

A hand-written entry calls `spirv::buffer::<T, B>(byte_offset)` or
`buffer_mut`, reads metadata with `param_u32` and constructs its arguments. `B`
is a constant binding number; the byte origin may be runtime metadata. The
example's hand-written entries use input/LHS at binding 0, RHS or an alternate
input at 1, output at 2 and five U32 metadata words at 3:
`[len, input_byte_offset, rhs_byte_offset, output_byte_offset, word4]`.
[Word 4 depends on the entry](https://github.com/Wireless4024/clumsy-tensor/blob/main/tools/spirv-kernel-example/README.md#binding-and-packet-contract).
For `clumsy_spirv_workgroup_workers_u32` it selects the active worker count,
a power of two from 1 through 64. Zero produces no output.
The entries bound lengths and origins to the WASM32 address range.
Invalid packets return without output writes;
the host must still validate allocation extents before dispatch.

Physical storage is padded, initialized U32 words. Ordinary initialized
[spans of 1–16 bytes](../features/clumsy-kernels.md#shader-storage) keep their
exact logical extent and original stride. A four-byte piece that LLVM can show
to be word-aligned loads or stores one whole word. Narrow and unaligned pieces
use shifts and masks. A sixteen-byte value at an unaligned origin touches five
physical words; this does not extend its logical bounds or permit writes to
neighboring bytes.
Packed loads from `buffer_mut` roots use atomic word reads, while partial stores
use separate atomic AND/OR updates per touched word. Concurrent invocations may
access disjoint bytes of one writable word, but none may read or write a byte
another invocation is storing. A whole-word access covers all four bytes.
These lowering operations do not make `Memory::get/set` atomic or synchronizing;
the [`Memory` atomics](#atomics) have their own contract. The example keeps
input and output physical words disjoint. Ordinary `Memory::get/set` retain GPU
natural-alignment obligations; explicit unaligned transfers handle misaligned
byte views. Alignment queries can conservatively return false above the
four-byte resource guarantee, allowing the mapper to choose scalar IO.
`Memory::packet_offset` separately reports a view's logical packet phase,
including its root's word offset. SIMD packet `load/store` use exact unaligned
shader transfers; a phase of zero does not strengthen physical alignment.

`buffer` roots remain read-only storage bindings, including packed/unaligned
loads, while `buffer_mut` roots declare writable storage. The typed LLVM pass
rejects stores through read-only roots and conflicting access declarations for
one binding. Immutable physical words cannot be written during the dispatch;
separate read-only bindings may alias the same immutable buffer. Follow the
reflected receipt or shader's binding access modes when building its layout.

## Small arrays the donor packs into integers

Use ordinary arrays, structs and `array::from_fn` constructors. Fixed,
pointer-free local objects retain their original field offsets and can be
indexed dynamically. The compiler legalizes their narrow storage without
requiring source-level unrolling. Finite pointer choices between static
entry-block allocations are normalized before this representation step and
again after final helper inlining. Identity and byte offset travel as scalar
values, while each load or store stays at its original execution point and
touches only the selected allocation. Unsupported roots, pointer-recursive
cycles, dynamic allocations and escaping objects remain outside the profile.

The WASM32 donor can carry `[f32; 2]` as one I64 value. The compiler exposes
its lane bits and lowers supported loop-carried graphs to words, so
[`Widen`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/nn/gemm/arithmetic.rs)
uses the same `[A; 2]` accumulator on every target. This bit transport does
not make general I128 arithmetic or arbitrary helper boundaries legal.
Ordinary U64/U128 storage transport is supported separately. GEMM's four-half
transfer uses its ordinary U64 load/store on every target; software records
lower the packing and signed bit extraction to words.

## Pointers chosen between two resources

A selection reads only the operand its mask picks, which leaves LLVM with one
access through a pointer selected between two bindings. A shader has no such
pointer: every access names its resource. The
`clumsy-spirv-selected-accesses` stage runs before the accesses stage and
splits such a load or store into a branch with one access per side, each
through its own resource root; a loaded value is joined by a PHI node. The
accesses stage then emits a whole-word load on either side as a call to the
`__clumsy_spv_load_word` leaf (`__clumsy_spv_load_word_readonly` for a
read-only binding) in
[`clumsy_spirv.ll`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/llvm/clumsy_spirv.ll),
because the cleanup that follows would otherwise merge the two loads back into
one load through a PHI of pointers. Final validation rejects a pointer PHI or
select that survives.

LLVM also sinks two accesses of one resource, or of one workgroup variable,
into a single access through a PHI of their addresses, as it does to the two
loads of a loop that reads its first element apart from the rest. The same
stage gives such an access one address: the root and a PHI of the byte
displacements. It divides out of that PHI the power of two every incoming
displacement is known to be a multiple of, up to a word, so the accesses
stage still sees a whole-word access where each side was one. For distinct or
branch-defined storage roots, the stage carries descriptor identity and byte
offset through scalar PHIs, then reconstructs the selected resource at the use.
This preserves guarded reads and loop-carried views. Copied handles whose donor
representation becomes a pointer-width integer plus a byte displacement also
retain their resource origin; arbitrary integer addresses remain rejected.
Select conditions are frozen once before splitting identity from offset or
turning a select into a branch, preserving one correlated choice for undef.

## Signed integer operations

LLVM's encoder declares every integer unsigned, and Naga takes an integer
operation's signedness from its types rather than its opcode, except for
comparisons. Without help, an arithmetic shift would become WGSL's logical
`>>` on a `u32`. Signed division, remainder, conversion to or from F32,
minimum, maximum and absolute value would compute their U32 meaning too.
After the last InstCombine, the pass rewrites each of these on I32 values
with logical shifts, unsigned division and conversion, selects and signed
comparisons. That covers Rust's `>>`, `/`, `%`, `min`, `max`, `abs` and `as`
casts on `i32`, saturating casts included. A saturating cast from F32 to
`u32` is written out with them, decided on the F32's bits like the signed one:
LLVM's encoder would mark it `SaturatedConversion`, a decoration only OpenCL
environments accept. Unchecked casts such as
`to_int_unchecked`, which rustc writes for WASM as trapping `llvm.wasm.trunc`
calls with no shader form, first become LLVM's ordinary conversions, which
Rust's out-of-range rule permits.

Private array indexing can introduce another arithmetic right shift after
that pass. In the WGSL translation input only, the builder bitcasts the
scalar U32 value to I32 before the shift and the result back to U32. The
count stays unsigned. Other signed instructions that Naga would misread
still prevent translation. Neither case changes the published SPIR-V.

Native signed arithmetic uses opcode-defined signedness and the ordinary
type/capability requirements. With `--int64 native`, ordinary I64 absolute
value, minimum/maximum, I64-to-F64 and raw float-to-I64 conversions can retain
their native forms. I64-to-F32 rounds directly through integer bits in both
policies, avoiding double rounding without requiring RTE32.
The I32 compatibility rewrites stay common to both records so existing WGSL
translations remain available. Signed I32/I64 remainder always uses unsigned
magnitudes and reapplies the dividend's sign: baseline Vulkan does not define
negative `OpSRem` operands without the
[maintenance8 feature](https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_maintenance8.html).
Saturating conversions still require explicit legalization because LLVM 23
emits the Kernel-only `SaturatedConversion` decoration.

Scalar U32 saturating addition and subtraction also expand in this late stage.
The wrapped sum selects `u32::MAX` if it is smaller than the first operand;
subtraction selects zero if the first operand is smaller than the second.
Each operand is frozen once so the comparison and arithmetic use the same
choice. LLVM 23 cannot select these intrinsics for Vulkan, and a later
InstCombine could recreate them. This rule covers `llvm.uadd.sat.i32` and
`llvm.usub.sat.i32`, not other widths or vector forms.

## Bit scans

LLVM's shader backend cannot select a count of leading or trailing zeros,
which Rust's `leading_zeros`, the integer power and a walk over the lanes of a
mask use. The `clumsy-spirv-bit-scans` stage rewrites both on I32 values. The
leading count is 31 minus GLSL's `FindUMsb` (WGSL `firstLeadingBit`), which
returns -1 for zero. The trailing count is the smaller of 32 and GLSL's
`FindILsb` (WGSL `firstTrailingBit`), whose -1 for zero is the largest
unsigned value. Both counts are therefore defined for every input.

Scalar U64 leading-zero counts also use the U32 scans: the high word decides
whether the count comes from it or from the low word plus 32. A zero input
has count 64 when the source operation defines that case. This legalization
runs in native Int64 records too, because
LLVM 23 cannot select the surviving wide count used by integer-to-BF16 casts.

## Narrow integers

The portable profile has no 8- or 16-bit integers, and WGPU has no switch for
the 8-bit ones, but LLVM narrows a word wherever only its low bits matter: a
one-byte variant decoded from the packet, the byte an integer operation
stores, the small result of a comparison. The `clumsy-spirv-narrow-integers`
stage carries each such value as a word whose upper bits are zero and applies
the operation to the words: arithmetic, shifts, division, selects, PHI nodes,
comparisons, switches and the `abs`, `smin`, `smax`, `umin`, `umax`, `scmp`
and `ucmp` intrinsics. A saturating cast from F32 to an 8- or 16-bit integer
saturates to a word and clamps the word to the narrow range. The stage runs
before the signed stage, which then takes the signed forms it writes. An
operation without a word form keeps its narrow type
and is rejected in every record: one with native `half` values holds a 16-bit
integer only as the bits of such a value, between its resource word and the
value.

## Constant tables

A Rust `const` array or `static` read by index, or the table LLVM makes of a
`match`, reaches the pass as bytes addressed by byte offset: a pointer cast
LLVM 23's shader encoder crashes on. After the last InstCombine, the
`clumsy-spirv-constant-tables` stage gives each constant whose every use is a
load of an 8-, 16-, 32- or 64-bit integer or an F32/F64, at an in-bounds offset
its indices keep a multiple of the value's size, or of four for a 64-bit one,
a copy typed as U32 words, and reads the value from the words the offset
names. An F32 takes a word's bits, as a storage word does. A one- or two-byte
integer, which LLVM also makes of a wider read whose other bits go unused, is
its bits of the word that holds it. A 64-bit integer joins two words. An F64
bitcasts two U32 lanes without requiring native Int64. An index
counts toward the multiple by its scale and by the low bits it is known to
keep zero, as one shifted into place before it is added. The encoder keeps the
copy as a variable, with that initializer, of each function that reads it. A
constant read any other way, such as a volatile read or an address that is
selected, keeps its form and the record is refused. So does a constant whose
size is not a multiple of four bytes, such as a table of five bytes, or whose
initializer does not fold to words.

## Multiply-high and number extrema

The prepared divider of a strided or inline traversal takes the upper word of
a 32-bit product. LLVM writes it as a 64-bit multiply and folds any 32-bit spelling
back into that form, so the donor cannot avoid it. The record lowered for
`int64` keeps the multiply and declares `Int64`; in every other record the
`clumsy-spirv-multiply-high` stage, after the last InstCombine, computes the
upper word from 16-bit halves.

Checked multiplication can also produce `OpUMulExtended`, which returns
both words. Naga cannot read this instruction. For scalar U32 operands,
the WGSL translation computes the low word with wrapping multiplication
and the high word from 16-bit halves, keeping the original low-then-high
order. This preserves overflow checks without requiring `Int64` or changing
the published SPIR-V.

Portable records also preserve full-width packet tags, random seeds and
logical counters as two U32 words. Their supported forms include addition,
subtraction, multiplication, signed and unsigned division and remainder,
bitwise operations, logical and arithmetic shifts, leading-zero counts,
absolute value, signed minimum/maximum, sign extension, frozen values,
selections, comparisons and loop-carried values. Division preserves
source guards for zero divisors and signed overflow; undefined LLVM inputs
do not gain a defined fallback. Unsupported forms still fail validation.
The [word-pair lowering](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/artifact/src/spirv/lowering.cpp)
owns the arithmetic contract; the
[packet format](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/shader_arg.rs)
documents the explicit `#[shader_arg(full_width)]` field annotation. It does
not relax ordinary dimension or buffer-view bounds.

A record lowered for `int64` can retain native signed and unsigned arithmetic,
comparisons, shifts, sign extension, I64-to-F64 and raw float-to-I64 conversions and
integer `abs`/`smin`/`smax`. Signed remainder and saturating conversions still
require the [Vulkan/backend legalization](#signed-integer-operations).
Storage and workgroup accesses stay U32 words.
Such a record reaches a Vulkan driver as built and is never translated:
WGSL comes only from a last record that asks nothing optional.

LLVM's shader backend cannot select `minimumnum` and `maximumnum`. The
`clumsy-spirv-float-extrema` stage writes a call that does not ask for the
order of the zeros as `minnum` or `maxnum`, which the backend encodes as
GLSL's `NMin` and `NMax`: the other operand when one is a NaN.

## Rounding ties away from zero

GLSL's `Round`, which the backend writes for `llvm.round`, rounds a tie in a
direction the implementation chooses. The `clumsy-spirv-float-rounding` stage
computes ties away from zero from the truncated operand and its exact
difference from the operand instead, for scalars and vector lanes alike, and
the final verifier refuses an `llvm.round` that is still there: no shader keeps
that instruction. Ties to even stay `RoundEven`, which defines them.

## Float comparisons

On the WGPU path only `==`, `<`, `>`, `<=` and `>=` keep their NaN result.
Naga writes SPIR-V's unordered float comparisons as those ordered WGSL
operators and both not-equal forms as `!=`, and WGPU's Vulkan backend compiles
a float `!=` back to the ordered not-equal, which is false for NaN. LLVM picks
whichever form is convenient, so `x < -f32::MAX` can arrive as "unordered or
greater-or-equal" and a NaN would take the wrong branch. After
`structurizecfg`, the pass rewrites each unordered predicate, not-equal
included, as the negated opposite ordered one, ordered-not-equal as
less-or-greater, and NaN tests as checks of the F32 bits. The builder's SPIR-V
translation scan rejects any of these comparisons that remains; it does not
reject an otherwise valid native record. Raw `ord`/`uno` NaN tests still need
legalization on both paths because the pinned LLVM 23 backend emits Kernel-only
`OpOrdered`/`OpUnordered`. WGSL still lets an
implementation assume that no NaN or infinity occurs; the bit tests hold even
then, the ordered comparisons only where the driver honors NaN.

WGSL cannot represent a NaN or infinity as a floating-point constant. The translator
handles scalar F32 infinity in the five ordered comparisons above using U32
bits. Each infinity has one pattern. Clearing the sign bit gives a magnitude
larger than positive infinity only for NaNs. Thus `x < +∞` accepts negative
infinity and the largest finite F32, but neither positive infinity nor a NaN.

Selections and control-flow joins (`OpSelect` and `OpPhi`) carry F32
infinity, NaN and negative-zero literals as U32 bits and reinterpret the
result as F32. A browser can otherwise fold `-0f` to `+0f`, changing Accurate
SiLU's result at negative infinity. This also preserves a log gradient's
domain-error NaN, a running maximum's negative-infinity initializer and the
positive-infinity marker for an empty attention row. Subsequent arithmetic
can change a NaN's payload. The comparison rewrite still requires an infinity:
the two zeros compare equal and even identical NaNs compare unequal.
Using a non-finite literal directly in arithmetic or a store still prevents
translation. The native SPIR-V is unchanged.

## Workgroup memory and barriers

`shared_memory!` declares a WGSL `var<workgroup>` array of U32 words, and
`workgroup::barrier()` becomes `workgroupBarrier()`. The handle is an ordinary
`Global` whose origin is that variable, so `Memory::get/set` and view offsets
address it like a storage binding, within the limits below. No optional GPU
feature is involved.

```rust,ignore
clumsy_compute::shared_memory!(scratch: [f32; 2 * LANES], align = 4);
unsafe { scratch.set(half + lane, sum) };
unsafe { workgroup::barrier() };
sum += unsafe { scratch.get(half + (lane ^ distance)) };
```

The example's `clumsy_spirv_butterfly_sum_f32` entry uses this to give every
invocation of a workgroup the row total. It pairs values in the order of an
XOR-shuffle reduction without using subgroup operations. Its
`clumsy_spirv_relay_u32` entry passes one word around the workgroup and reads
it again after every barrier, inside a loop counted at run time, and
`clumsy_spirv_mirror_packed_u32` hands bytes, U16 values and unaligned U32
values to the opposite lane. Its `clumsy_spirv_walk_u32` entry carries a
position around such a loop, wrapping it with a comparison, and states the
bound of that index:

```rust,ignore
position += step;
if position >= LANES {
    position -= LANES;
}
sum = sum.wrapping_add(unsafe { published.get(memory::bounded(position, LANES)) });
```

- Values use the same [byte-span storage](../features/clumsy-kernels.md#shader-storage)
  as storage bindings, packed into the variable's U32 words. A four-byte piece
  that the build proves aligned is one plain word access.
  Narrower and unaligned values use shifts, masks and atomic word operations,
  so different bytes of one word stay independent: between two barriers one
  invocation may load or store bytes while another stores other bytes of the
  same word. As on every target, no invocation may load or store a byte that
  another stores before the next barrier; a masked store is two atomic steps
  for each word it touches. Naga declares a variable accessed this way as
  `array<atomic<u32>, N>`.
- Each complete access must stay inside its declared allocation. Ordinary
  runtime indices and wrapped cursors use the same lowering; an extra
  `memory::bounded` hint is optional.
- Software MMA tiles reuse array addresses after the loop that computed them.
  WGSL cannot save pointers in local variables. For WGSL only, the builder
  repeats the address calculation with the original index at each later use.
  No load or store moves across a barrier.
- The device sets the workgroup storage limit, not the compiler. Above
  WebGPU's default 16 KiB, a record needs a larger
  [`maxComputeWorkgroupStorageSize`](https://www.w3.org/TR/webgpu/#dom-supported-limits-maxcomputeworkgroupstoragesize)
  [device grant](wgpu.md#device-limits). The receipt's `workgroup_bytes`
  counts each variable's size rounded up to sixteen bytes, separately for
  each SPIR-V record. Rebuild older archives to supply this field.
  Each extent declared at a site gets its own variable. The words hold
  no defined value until the workgroup writes them.
- Every invocation of the workgroup must reach each barrier, in uniform control
  flow: no branch that only some invocations take may enclose it. A whole
  workgroup may return together before its first barrier. Neither LLVM nor Naga
  30 checks this; a compiler that applies WGSL's uniformity analysis rejects a
  violation. The barrier leaf is convergent, so LLVM does not move a call into
  such a branch.
- `LaunchShared::with_scratch::<CAP>` can use static storage when the build
  proves the region starts at byte zero and contains exactly `CAP` elements.
  Shaders cannot request dynamic shared bytes at launch.

Naga's SPIR-V frontend copies compute inputs into private module variables.
WGSL treats a private load as possibly non-uniform, even for a builtin that is
constant across the workgroup. The translator passes `num_workgroups` and
`workgroup_id` directly to the generated kernel by value. This keeps the
dispatch-range guard uniform without removing the guard or weakening barrier
checks. It does not make a lane-dependent branch uniform. Chrome 145 accepted
the generated barriers in [F32 axis sums and matrix products](../features/clumsy-tensor.md#browser-operation-coverage);
that is not a qualification of every barrier shader.

A load after a barrier observes what other invocations stored before it. LLVM
would otherwise treat the variable as one invocation's private memory and its
barrier intrinsic as touching none of it, so the variable keeps external
linkage until the last optimizer run has finished. Accesses become Compute
leaf calls in the pass's `clumsy-spirv-accesses` stage; its
`clumsy-spirv-workgroup` stage, after the last InstCombine, turns each inlined
leaf's word address into an access chain. The
[lowering pass](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/artifact/src/spirv/lowering.cpp)
owns the details.

## Logical and hardware subgroups

A [`SubgroupValue`](../kernels/subgroup.md#shader-subgroups) groups 32 logical
lanes. In the record lowered for `subgroup`, the hardware lane is `SubgroupLocalInvocationId`, a
shuffle is `OpGroupNonUniformShuffle` and a ballot `OpGroupNonUniformBallot`,
so the record declares `GroupNonUniformBallot` and `GroupNonUniformShuffle`
for the operations its entry uses. `GroupNonUniform` itself is declared or
left to those two, which imply it. It reaches a Vulkan driver as built.

The portable record needs no hardware subgroup operations. It groups 32
consecutive invocations of the workgroup. Each collective stores the lane's
value in a workgroup variable of two words for each invocation, crosses a
workgroup barrier, reads the group's lanes and crosses a second barrier that
frees the variable for the next collective; values wider than a word add a
second variable. This is the record the WGSL translation is made from. Its
rendezvous is the whole workgroup's, so every invocation of the workgroup
must reach every collective in the same order, whether or not its lane holds
a value: see [shader subgroups](../kernels/subgroup.md#shader-subgroups).

The hardware record divides a hardware subgroup into aligned 32-lane segments.
The lane number modulo 32 is the logical lane. A shuffle reads within the
caller's segment, and a ballot takes just that segment's word from the 128-bit
hardware ballot. Votes, matches and integer reductions use these operations in
32-bit integers. An entry takes its logical subgroup index from the invocation
index and its lane from the hardware:

```rust,ignore
let group = execution::global_id_x() / 32;
let values = SubgroupValue::<u32, 32>::from_fn(|lane| unsafe { input.get(group * 32 + lane as usize) });
let total = unsafe { values.reduce_add(SubgroupValue::full_mask()) };
```

The two agree only where every hardware subgroup holds whole segments and the device
numbers a workgroup's invocations in subgroup order. Vulkan promises neither,
so the [WGPU provider](wgpu.md#shader-ownership-and-extension) probes the
device for both, with a pipeline of its own at the same workgroup size, before
it runs such a record. Build a subgroup entry with a workgroup width that is a
multiple of 32.

The reduce family's full sum and RMSNorm entries use only basic and shuffle
operations in their hardware records. Every invocation reaches the collectives
and [barriers](#workgroup-memory-and-barriers), even outside the active prefix.
The two reductions combine their partial sums differently:

- In `clumsy_sum_all_f32_inline`, each active work-item folds an interleaved
  share of the source. The workgroup halves the partials in workgroup memory
  until they fit in the first logical subgroup, which finishes with a shuffle
  tree. The other logical subgroups hold no values in that tree.
  Dense inputs of at least 128 values admit vectorization with at least four
  active work-items. The final pass is scalar, and the integration planner
  also selects scalar first passes.
- In `clumsy_rmsnorm_*_workgroup`, each active logical subgroup contributes
  one partial. Every active logical subgroup folds those partials to get
  the same [row sum of squares](#work-items-and-workgroup-values).

The example's `clumsy_spirv_subgroup_exchange_u32` entry runs each kind of
shuffle, a ballot, a shuffle-tree sum, the integer reductions, a match, the
votes with an election, an exchange among half of the lanes, and a sum and a
match over eight lanes in some logical subgroups and all 32 in others.

- An entry that returns early in some invocations, or branches around a
  collective in some subgroups, is undefined in the portable record: its barriers
  wait for the whole workgroup. Give an idle subgroup no values instead.
- The portable record costs two barriers for each collective. Between them a
  shuffle loads one value, a ballot or a vote the state word of each lane of
  the logical subgroup, and a match or a reduction those and the value of each executing
  lane: up to 64 loads for a lane, or 96 for 64-bit values. It is a fallback,
  not a tuned path, and has not been timed.
- `SubgroupValue::sync` is rejected: LLVM's shader backend has no barrier of
  subgroup scope. Order memory with `workgroup::barrier()`.
- The raw scalar `subgroup::*` collectives are rejected.
- `SubgroupValue<T, 64>` does not compile for a shader.
- A logical subgroup never spans hardware subgroups in the hardware record.
  A device with fewer than 32 hardware lanes takes the portable record.
- The lanes of one segment take the same steps through a collective, but two segments
  of a hardware subgroup may not: one walks a ballot of another length. The hardware
  record counts on the device to keep each segment's lanes together after such
  control flow. Vulkan promises that only with
  `VK_KHR_shader_subgroup_uniform_control_flow` or
  `VK_KHR_shader_maximal_reconvergence`, WGPU enables neither, and the
  provider's probe cannot observe it. The example's entry has such segments, and
  the two drivers its subgroup record ran on kept each segment's lanes together.
  The full sum reaches its shuffle tree after a loop whose length differs
  between lanes, with workgroup barriers in between. It counts on the device
  to have each segment's lanes together there, and summed correctly on those two
  drivers. The RMSNorm entries reach their fold after such a loop too, and
  normalized correctly on them.

## Work-items and workgroup values

`workgroup::Workgroup` and `WorkgroupValue` keep in a shader what they keep on CUDA and
HIP: the calling invocation's state and its logical subgroup's local value. A workgroup
holds the invocations its shader was built with, so a few things differ from a
launch that sizes its workgroup.

- The workers of `Workgroup::with_active(state, active)` are the workgroup's
  first `active` invocations in row-major order. The workgroup must hold at
  least that many, which a host plan settles from the entry's workgroup size.
  `Workgroup::new` makes all `WIDTH` of them workers, so its build fails with
  "workgroup size must cover all active workers" where the workgroup's
  X by Y extent, which a worker's index counts, holds fewer.
  The others run no phase and hold no value in `subgroup`, `down` or `down_pow2`.
  They still walk every collective and every barrier between the phases, as
  the [subgroup rule](#logical-and-hardware-subgroups) and the
  [barrier](#workgroup-memory-and-barriers) require.
- A phase receives its worker's index below `WIDTH`. Its logical X/Y
  coordinates follow the phase's row width, so a flat shader workgroup can
  execute the same two-dimensional tile as the CPU evaluator.
- `first_subgroup` runs its body in every invocation and narrows the workers to
  the first 32 meanwhile. Whatever the body does through the `Workgroup` is the
  first subgroup's; anything else in it runs everywhere.
- `down_pow2` has no trap to give a worker count below 32 that is no power
  of two. Its contract excludes one, and a shader that passes one anyway
  shuffles within 16 lanes, with results the contract does not define.
- `WorkgroupValue<T, W>` needs exactly `W` logical subgroups of 32 invocations.
  The extents are constants of the build, which fails with
  "workgroup size must match the required logical subgroups" for any other size.

The phases, the barriers between them and the collectives outside the
lane-local callbacks are written as for the other devices. The example's
`clumsy_spirv_workgroup_workers_u32` entry runs both types with each power of
two from 1 to 64 workers in a workgroup of 64.

The nn family's `clumsy_matmul_<type>_f32_inline` entries for `f32`, `bf16`,
`f16`, `f8e4m3fn` and `f8e5m2` accumulate matrix products in F32 with the
[dense GEMM](../kernels/alu-gemm.md)'s staged tile. A workgroup of 256
workers owns one 64 by 128 tile of the output, stages 16 terms of the
contraction at a time in 3,328 bytes (FP8), 6,400 bytes (F16 or BF16) or 12,544 bytes (F32) of
workgroup memory and keeps its sums
in F32 until the store. The native entries size that scratch at launch; a
shader declares it with `shared_memory!`, since its workgroup storage is
fixed when it is built. The tile takes one product whose left operand is
dense and row-major and whose right operand is dense and either row-major or
transposed, stored `[n, k]` as a weight kept `[out, in]` is. It stages the
transposed form only under an output of at least one whole tile, the bound
the shared tile sets for that form. A batch or any other layout takes the
reference worker, one output element to an invocation, in the same shader.
Its packet,
[`InlineMatmulArgs`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/nn/src/arguments.rs),
holds 32-bit dimensions and strides and up to four batch axes inline, where
the native packet keeps them in a table of 64-bit words that a shader packet
cannot carry. `PreparedMatmul::bind_inline` binds a batch in its simplest
form: an axis of one matrix is dropped, neighbouring axes that are
contiguous in both operands become one, and a stack of rows against one
shared matrix becomes a single product with more rows, which takes the tile
when that matrix is one the tile reads. The admission refuses an empty
output, batch axes kept in a table, more than four of them, an axis of no
matrices, a batch count the axes do not hold and an output or operand extent
of 2^31 bytes or more. The first BF16 record declares `SignedZeroInfNanPreserve` for
32-bit floats and the second is portable; both convert BF16 through the
shared codec, with its integer representation lowered by the compiler.

Under `Fast`, Tensor can instead bind that packet to `clumsy_gemv_bf16_f32_inline`
for a single activation row against transposed weights. This entry shares the
[cooperative BF16 GEMV](../kernels/alu-gemm.md#cooperative-bf16-gemv) reduction,
so F32 additions need not follow K order. If either view fails its alignment
check or the provider lacks the entry, the ordinary inline product still applies.

For an [encoded right operand](../features/clumsy-tensor.md#matmul-routes),
Tensor first reconstructs the weight with a GGML or scaled FP8 decoder.
When the reconstruction and activation dtypes differ, the product widens
both to F32, then converts the result to the activation dtype. This path
does not multiply the packed codes.

### BF16 cooperative matrices

Under `Fast`, `clumsy_matmul_bf16_f32_coop_inline` can take one nonempty
dense `[M,K]` activation matrix and transposed weights stored as `[N,K]`
after batch simplification. All three dimensions must be multiples of 16,
both inputs 16-byte aligned and the output 4-byte aligned. A 64-invocation
workgroup computes up to two 16×16 tiles using whole hardware subgroups.
Each subgroup holds its F32 accumulator across the K panels. The workgroup
rounds the results to BF16 once, using 2 KiB of scratch. The device chooses
the order of accumulation, so the result can differ from the ALU product.

The builder reflects one non-saturating subgroup BF16 × BF16 + F32 → F32
operation from the validated SPIR-V, including its dimensions; `#[kernel]`
needs no feature list. This record has no WGSL translation. Without a
[matching Vulkan device](wgpu.md#shader-ownership-and-extension), or when
the packet does not fit, Tensor keeps the ordinary inline route.

### RMSNorm workgroups

Among the [reduction entries](../features/clumsy-kernels.md#reduction-shader-builds),
`clumsy_rmsnorm_bf16_workgroup` and
`clumsy_rmsnorm_f32_workgroup` are the
[workgroup form](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/reduce/src/rows/rms.rs)
of RMSNorm the native devices run for rows of at least 128 values, built
with a workgroup of 256. A workgroup takes one row and then every row a grid's
width further on, so a launch of fewer workgroups than rows still writes
them all. The native row rule selects the active workers, capped at the
workgroup size. Each worker squares and sums an interleaved share in F32.
Each active logical subgroup of 32 lanes writes one partial into a 32-slot
scratch array. For example, three rows of 128 values use 32 workers per row,
so only one slot holds a partial. All 256 invocations still reach the
collectives and barriers, regardless of the hardware subgroup size.
Each worker then scales its share, rounding the normalized value to the stored
type before the weight multiply. F32 packet IO uses the shared four-element
partition and scalar tails. Each row's head comes from its effective view:
the native address on native backends and the complete logical resource offset
on a shader. BF16 retains the four-slot scalar square fold because its 16-byte
packet holds eight values. Its packet,
[`RmsNormArgs`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/reduce/src/arguments.rs),
omits the bias that RMSNorm never reads. The general `NormArgs` shader
instead retains the unused bias slot in the packet layout even if the
compiled module omits the corresponding resource. The workgroup entry requires at least one
row, at least 128 values per row and fewer than 2^31 values in all. Its first
record declares the hardware subgroup operations used for the logical fold and
`SignedZeroInfNanPreserve` for 32-bit floats, and its second is portable;
both records of the BF16 entry convert BF16 through the shared codec.

`clumsy_rmsnorm_unit_offset_bf16_workgroup` uses the same packet and row limits.
It reads BF16 but partitions the sum as if the input had been cast to a fresh
F32 tensor: the first row starts at offset zero even for a view. It keeps the
normalized value and `weight + 1` in F32 and rounds only their product to BF16.

## Atomics

`Memory::atomic_load`, `atomic_store` and `atomic_rmw` act on the U32 words of
a writable storage binding or a workgroup variable, and
`MemoryCapabilities::ATOMIC_32` reports them.

```rust,ignore
unsafe { count.atomic_rmw(AtomicOp::Add, value, Ordering::Relaxed, Scope::Workgroup) };
unsafe { output.offset_elements(5).atomic_rmw(AtomicOp::Max, value, Ordering::Relaxed, Scope::Device) };
```

- Values are U32, I32 and F32. The operations are Add, Sub, And, Or, Xor,
  Exchange and signed/unsigned Min and Max; F32 has load, store and Exchange, which
  move its bits.
- Build errors: eight-byte values, compare-exchange, floating-point Add and
  Sub, a fence that orders, an atomic through a read-only
  binding, and an atomic instruction that did not come through `Memory`. LLVM
  23's shader encoder cannot emit compare-exchange. The portable profile has
  no floating-point atomic arithmetic, and no compare-exchange loop to emulate
  it. Signed Min and Max are valid native SPIR-V, but explicitly have no WGSL
  translation because Naga would give them the unsigned meaning.
  LLVM's memory barrier fails Vulkan validation, and WGSL has only
  barriers that are also a rendezvous.
- The emitted SPIR-V carries the requested scope and ordering. `Scope::Workgroup`
  is the workgroup and both wider scopes are the device. SeqCst becomes the
  strongest ordering its operation admits, because Vulkan's memory model stops
  at acquire-release. **The emitted WGSL carries neither**: every WGSL atomic
  is [relaxed](https://www.w3.org/TR/WGSL/#memory-semantics), among the
  workgroup for a workgroup variable and the queue family for a storage
  binding. A kernel run from the WGSL must not depend on an acquire or release
  ordering. `workgroup::barrier()` orders workgroup memory among the invocations
  of one workgroup. The emitted WGSL has no `storageBarrier`, so nothing
  orders accesses to a storage binding on that path.
- Workgroup and storage offsets follow their resolved resource origin.
  Natural alignment and the complete access extent are the caller's
  obligations, as on every target; known invalid workgroup extents are refused.
  An atomic that is misaligned only at run time acts on the word holding its
  first byte.
- Naga declares a binding or workgroup variable that has an atomic with atomic
  words, and turns its plain word accesses into atomic loads and stores.

The example's `clumsy_spirv_tally_atomic_u32` entry folds a dispatch's values
into shared storage words with each operation and sums each row in a
workgroup word. Compute's
[shader atomic adapter](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/memory/spirv_atomic.rs)
owns the mapping; the pass's `clumsy-spirv-atomics` stage turns its markers
into scoped atomic instructions.

## Current profile and numerical policy

| Surface | Current boundary |
| --- | --- |
| U32/F32 pointwise computation | The baseline artifact profile |
| Ordinary 1–16-byte storage and byte offsets | Exact [byte-span transport](../features/clumsy-kernels.md#shader-storage), including U24/U64/U128, packed into U32 physical words; value arithmetic must independently legalize to the profile |
| F16 and BF16 values | Stored packed like U16. The portable record converts them to and from F32 with the shared codec in [`narrow.rs`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/narrow.rs), rounding to nearest, ties to even, on every device, and the published Add, Sub and Mul and the unary family's BF16 entries compute in F32, but for the unary operations that only act on stored values: negation, the absolute value, the sign, ReLU, clamping and the identity. An F16 entry also has a [native record](#entry-records) that reads the sixteen bits as a `half`; there LLVM narrows the published Add, Sub and Mul to `half` arithmetic. Full F16 affine instead needs native F64 intermediates and has no portable record |
| Full-width integer values | An `int64` record may keep native U64 arithmetic. Portable records lower supported arithmetic and control flow to two U32 words; see [word-pair limits](#multiply-high-and-number-extrema) |
| F64 resource accesses and integer conversions | A `float64` profile supports F64 intermediates, ordinary eight-byte resource loads/stores, bitcasts and scalar U64/I64 numeric conversions independently of Int64. Software integers use U32 words; emitted capabilities reflect the types that survive lowering. See the [conversion limits](../features/clumsy-kernels.md#shader-storage) |
| Additional pointwise compilation | Source-eligible backward, grouped, packet128, affine and grid-stride ternary [builds](../features/clumsy-kernels.md#additional-pointwise-shader-builds); automatic Tensor selection still requires its own admission |
| FloatExpansion and BigDecimal | Excluded from the shader profile; use CPU implementations |
| Full/Approx F32 transcendental selection | Supported leaves use native shader semantics |
| F32 fused multiply-add | The shader's `Fma` under both policies. A shader environment may evaluate it as a multiplication and an addition, so whether it rounds once is the device's choice |
| Static `shared_memory!` and `workgroup::barrier()` | A workgroup variable of packed U32 words and a workgroup barrier; see [workgroup memory](#workgroup-memory-and-barriers) |
| Row sort | [Heap argsort and wide-key keys-only sorting](../features/clumsy-kernels.md#shared-execution-shader-builds) back [Tensor sorting](../tensors/sorting.md). Narrow keys use checked gather rather than re-reading packed output words another row may be writing. The F32/F64 tile path needs one workgroup per row and is not built for shaders. |
| `Memory` atomics on U32 words | Load, store and read-modify-write on writable storage and workgroup words; see [atomics](#atomics) |
| `SubgroupValue` collectives | 32 logical lanes: hardware subgroup operations in the record lowered for `subgroup`, workgroup memory and barriers in the portable record; see [logical and hardware subgroups](#logical-and-hardware-subgroups) |
| `workgroup::Workgroup` and `WorkgroupValue` | One item's state, or one logical subgroup's local value, in each invocation; see [work-items and workgroup values](#work-items-and-workgroup-values) |
| Matrix product | [Shared ALU workers](../features/clumsy-kernels.md#shared-execution-shader-builds), [NN MMA tiles](../features/clumsy-kernels.md#additional-nn-matrix-shader-builds) and [GGML packed products](../features/clumsy-kernels.md#ggml-shader-entries). Each record retains its arithmetic capabilities, storage requirements and packet/tile contract; standalone qualification does not enable Tensor WGPU routes |
| GGML decode | Blocks of every GGML format to dense F32, F16 or BF16 values, with flat or inline axes, through the ggml family's dequantize entries |
| Random fills, dropout and FP8 codecs | [Data shader entries](../features/clumsy-kernels.md#data-shader-entries), workgroup requirements and WGSL limits. For Tensor WGPU see [random fills and dropout](../features/clumsy-tensor.md#random-numbers) and [scaled FP8 encoding and decoding](../features/clumsy-tensor.md#quantized-storage) |
| Compare-exchange, eight-byte atomics, `SubgroupValue::sync` and the raw scalar `subgroup::*` collectives | Explicit unsupported markers, rejected by final validation |
| Pointer-valued dynamic stride metadata or residual pointer aggregates | Requires additional lowering; rejected when the representation survives |
| Device allocation and Tensor WGPU execution | Owned by the separate [WGPU provider](wgpu.md); general shared allocation is not part of this artifact path |

The builder marks separately emitted floating-point products and the additions
or subtractions they directly feed with `NoContraction`. This keeps a driver
from turning two rounding steps into one, for example in the softmax gradient.
Explicit fused operations are unchanged. This guarantee applies to SPIR-V,
not a translation through WGSL.

An entry gets a `Float64` record only when F64 intermediates survive lowering;
merely enabling the preferred profile does not require Float64. With
`--int64 native`, an entry gets an `Int64` record where 64-bit integers survive
lowering, including traversal multiply-high and RNG counters. Software policy
uses words throughout. Logical eight-byte values retain their exact resource
storage extent while physical accesses use U32 words. A dtype selector or a Rust type
being available does not enable either. The portable record's F16 and BF16
conversion uses no `half` or `bfloat` value: a shader has neither type without
an optional capability. The published Add, Sub and Mul entries of either
format match the CPU bit for bit, apart from NaN sign and payload, on a device
whose F32 addition and multiplication round to nearest, ties to even, and keep
signed zeros, infinities and NaNs. Vulkan requires neither without
`RoundingModeRTE` and `SignedZeroInfNanPreserve` for 32-bit floats. The first
record of an entry that computes in 32-bit floats declares the second, no
record declares the first, and the portable record declares neither. A
device's F32 subnormals, which BF16 values can
reach, are not established. A BF16 unary entry applies its F32 operation
between the two conversions and rounds the result once, so it has that
operation's accuracy on the device. The native F16 record does not depend on those
F32 properties: its arithmetic is in 16-bit floats, whose behavior it declares.

The supported F32 leaves are sin, cos, exp, exp2, tanh, log, log2, log10, pow,
asin and sqrt. Their accuracy, domains, subnormal behavior and special values
follow the shader environment. Both Tanh variants select the shader leaf;
Full/Approx, `vendor-math` and `strict-math` do not substitute Clumsy's portable
polynomials for these calls. CPU, CUDA and HIP retain their existing policy.
Functions without a matched native leaf keep their implementation and must
still pass the live artifact checks. Native shader math is not a claim of
bitwise agreement with the CPU reference or another GPU.

Accurate F32 Sigmoid and SiLU evaluate their formulas with the selected native
F32 exponential. Their CPU F32 ULP targets in
[VARIANTS.md](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/VARIANTS.md#numerical-targets-and-validation)
are diagnostics, not shader guarantees. Validation compares with an independent
native formula on the same GPU. F64 activations retain F64 arithmetic and the
available F64 exponential, with Float64 admission. Results at both widths follow
device underflow without a synthetic positive floor, including narrow output
conversion. No F64 denormal-preservation mode is requested.

The powi, ELU, erf and NormCdf entries follow the same subnormal rule. Powi multiplies in its
most-significant-bit-first order, so each product rounds as on the CPU while
the device keeps that order, which WGSL does not promise. ELU uses libm's
`expm1f`. A subnormal input may be flushed first: ELU then takes its
nonnegative side and returns the input unchanged.
Erf and NormCdf use Clumsy's [port of libm's `erff`/`erfcf`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/math/full/README.md#erf);
like Sigmoid and SiLU, their F32 accuracy is measured per device.

## Validate prebuilt artifacts

The LLVM rejection tests consume the plugin and donor specification from the
build above. They run on Linux, need LLVM 23, and use no GPU:

```sh
CLUMSY_SPIRV_BUILD_DIR="$PWD/target/spirv-example/build" \
  cargo test --locked -p clumsy-kernels-artifact --features spirv \
  --test spirv_lowering -- --ignored --nocapture
```

The hardware tests read prebuilt entries from the directory
`CLUMSY_SPIRV_ARTIFACT_DIR` names; a missing entry file fails its test. Tests
that load an entry's WGSL open the device without optional features. Tests that
hand an entry's SPIR-V records to the driver open it with shader passthrough and
the optional shader and subgroup features the adapter offers. With the example
build above they exercise zero
and single-element work, tails, multiple workgroups, repeated grid-stride iterations, guarded
outputs, adjacent narrow stores, U32 accesses spanning physical words, U32 and
U8 accesses before their storage root, signed right shifts of negative I32
values, the other signed I32 operations and F32 conversions at their
boundaries, native
tanh against an independent WGSL reference on the same device, both Sigmoid
and SiLU native records and the SiLU WGSL translation against an independent native exponential formula,
with host F64/MPFR comparisons reported as diagnostics, integer powers
bit for bit against the same host multiplication order outside the subnormal
range, ELU against a host F64 `expm1`, erf and NormCdf against host F64
references, the workgroup
exchange bit for bit against a host model of its pairing order, a word relayed
around the workgroup that every lane reads again after each barrier, a walk
around the workgroup by an index whose bound the entry states,
bytes, U16 values and unaligned U32 values handed across workgroup memory,
every atomic operation folding a dispatch into storage words, and an atomic
sum in a workgroup word:

```sh
CLUMSY_SPIRV_ARTIFACT_DIR="$PWD/target/spirv-example/artifacts" \
  flock /tmp/clumsy-cuda-0.lock \
  cargo test --locked -p clumsy-kernels-artifact --features spirv-tests \
  --test spirv_native -- --ignored --nocapture --test-threads=1
```

That command runs every ignored test of the target. The others read entries the
example build does not produce: further hand-written entries such as
`clumsy_spirv_shift_right_i64` and `clumsy_spirv_private_arrays`, and further
unary, binary, ternary, data, nn, optim, reduce, indexing, conv, ggml and transformer
entries such as `clumsy_abs_i64_contiguous`, `clumsy_cast_f32_f16`,
`clumsy_dropout_f32` and `clumsy_delta_conv4_bf16`. Name the tests to run, as the
subgroup command below does, or build those entries into the same directory first.

Use the agreed lock file for the physical GPU selected by the test; the CUDA-0
path above is an example for a card shared with that Clumsy execution owner.
The test uses WGPU directly and does not acquire Clumsy's runtime lock, so hold
the external `flock` once around it. See
[GPU admission](../getting-started/environment.md#queue-gpu-jobs-across-checkouts)
when devices or ordinal mappings differ. Report compiler validation, hardware
correctness and performance separately; these tests are not benchmarks.

The subgroup exchange test opens a device with shader passthrough and hands
the driver each record as built. It compares the fifteen words each lane
writes with a plain loop over one, three or eight logical subgroups. No lane
may touch the five trailing values. The test skips the hardware record if
the minimum hardware subgroup size is not a multiple of 32. Otherwise the
record needs the declared compute operations and is expected to fail if the
lanes are out of invocation order. The portable record runs in either case.
For the last two words one logical subgroup can keep eight lanes while its
neighbour keeps all 32. On 64-lane hardware this exercises ballots of
different lengths within a single hardware subgroup. The test
opens the adapter the other tests use, or the hardware Vulkan adapter
`CLUMSY_SPIRV_ADAPTER` numbers; hold that card's lock:

```sh
CLUMSY_SPIRV_ARTIFACT_DIR="$PWD/target/spirv-example/artifacts" \
  flock /tmp/clumsy-cuda-0.lock \
  cargo test --locked -p clumsy-kernels-artifact --features spirv-tests \
  --test spirv_native -- --ignored --nocapture subgroup_operations_exchange_within_32_lanes
```

The test `workgroup_workers_and_values_run_in_both_records` runs both records
under the same conditions. It compares the six words of every invocation of
three rows with a plain loop, for 1, 2, 4, 8, 16, 32 and 64 workers, with a
tail and a workgroup past the rows that may write nothing.

The matrix product's test, `matmul_bf16_inline_matches_a_scalar_product_in_both_records`, hands the driver each of
the entry's two records as built. It compares every output byte, with guard
elements before and after, against a fused multiply-add in the contraction's
order rounded once to BF16: products that fill one tile, overhang it in each
direction, fit inside a fragment of one and span several, then an exact
tile, overhanging edges and several tiles with a transposed right operand,
then a transposed operand under an output smaller than a tile, padded rows and an empty contraction through the reference
worker.
Batches follow through the packet's inline axes: one in both operands, one
that shares each operand in turn, and two axes of which each operand follows
one. Each runs with one workgroup, with three and with the grid its admission
asks for, since either worker strides over its work.

A passthrough module keeps the binding numbers it was built with, while WGPU
numbers the entries of a Vulkan bind group layout densely. A layout for such a
module therefore names every binding from zero up, used or not, as the
provider's layouts and this test's do.

The test `sigmoid_and_silu_f32_follow_native_shader_math` hands both native
records to the driver on a passthrough device. It checks the same-device
formula, including tails, with a four-ULP allowance for independently compiled
division and arithmetic. A zero from that reference must stay zero. The first
record also requires a NaN for a NaN input and Native SiLU's NaN at negative
infinity: it declares
`SignedZeroInfNanPreserve` for 32-bit floats, which the adapter's driver must
honor. The portable record reports any dropped NaNs. CPU/MPFR ULP differences
are printed separately and are not a shader accuracy gate. Additional native
tests cover F16/BF16 output rounding and F64 own precision/underflow without
requiring a CPU-exact subnormal result.

### On an Android device

An artifact is the same file on every device, so only the test binary is
cross-compiled. Install the Android NDK and the `aarch64-linux-android` Rust
target, and name the NDK's linker, compilers and archiver in the environment.
The number in a compiler's name is the Android API level it links against.
The checkout's Cargo configuration gives the target a generic processor in
place of the host's `target-cpu=native`:

```sh
NDK_BIN=<ndk>/toolchains/llvm/prebuilt/linux-x86_64/bin
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER=$NDK_BIN/aarch64-linux-android33-clang
export CC_aarch64_linux_android=$NDK_BIN/aarch64-linux-android33-clang
export CXX_aarch64_linux_android=$NDK_BIN/aarch64-linux-android33-clang++
export AR_aarch64_linux_android=$NDK_BIN/llvm-ar
cargo test --locked --no-run --target aarch64-linux-android \
  --target-dir "$PWD/target/android" \
  -p clumsy-kernels-artifact --features spirv-tests --test spirv_native
```

Cargo prints the path of the test binary. Most of a debug binary is debug
information, so strip it with the NDK's `llvm-strip`. Push it and the
artifacts to a directory the shell user may execute from, and run it there:

```sh
$NDK_BIN/llvm-strip -o spirv_native <test binary>
adb push spirv_native /data/local/tmp/clumsy/spirv_native
adb push target/spirv-example/artifacts /data/local/tmp/clumsy/
adb shell "cd /data/local/tmp/clumsy && \
  CLUMSY_SPIRV_ARTIFACT_DIR=/data/local/tmp/clumsy/artifacts \
  ./spirv_native --ignored --test-threads=1"
```

The Tensor crate cross-compiles with the same environment. Built with
`--features wgpu`, its [WGPU provider](wgpu.md) runs on the device's Vulkan
driver when `CLUMSY_DEVICE=wgpu` selects it.
