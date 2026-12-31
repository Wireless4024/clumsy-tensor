# Clumsy's GPU Intrinsics

Generated GPU intrinsics organized by backend. The initial `nvvm` module
contains TableGen-generated LLVM NVVM division, conversion, half-FMA, signed byte dot-product, warp and
copy-completion, matrix-load and MMA bindings. A separate `amdgpu` module now exports an initial
reviewed subset of raw AMDGCN LLVM intrinsics from the pinned LLVM 23 schema.

This is an independent project, not affiliated with or endorsed by NVIDIA.

The target library is `no_std`;
its only ordinary dependency is the `cfg-if` macro crate. It owns no numerical
datatype, arithmetic policy, allocation, CUDA runtime, or tensor packing API.

## Primitive public interface

The public device API is `clumsy_gpu_intrinsics::nvvm` on NVPTX and
`clumsy_gpu_intrinsics::amdgpu` on AMDGPU. There is no root-level `raw` module or
compatibility reexport under the former crate name. The selected NVVM bindings
accept primitive `f32`, `f64`, `u16`, `u32`, `u64` and reviewed raw pointers;
results are floats, integers, fixed primitive arrays or unit:

```text
f2h_rn(f32) -> u16
f2bf16_rn(f32) -> u16
fma_rn_f16(u16, u16, u16) -> u16
fma_rn_f16x2(u32, u32, u32) -> u32
idp4a_s_s(packed_a: u32, packed_b: u32, accumulator: u32) -> u32
prmt(packed_a: u32, packed_b: u32, selectors: u32) -> u32
div_rn_f(f32, f32) -> f32
div_approx_f(f32, f32) -> f32
lg2_approx_f(f32) -> f32
ex2_approx_f(f32) -> f32
sin_approx_f(f32) -> f32
cos_approx_f(f32) -> f32
rcp_approx_ftz_f(f32) -> f32
sqrt_approx_f(f32) -> f32
sqrt_approx_ftz_f(f32) -> f32
rsqrt_approx_f(f32) -> f32
rsqrt_approx_ftz_d(f64) -> f64
f16x2_to_e4m3x2_rn(u32) -> u16
e4m3x2_to_f16x2_rn(u16) -> u32
shfl_sync_idx_i32(mask, value, source, control) -> u32
shfl_sync_idx_i32p(mask, value, source, control) -> [u32; 2]
match_all_sync_i64p(mask, value) -> [u32; 2]
vote_any_sync(mask, predicate) -> u32
redux_sync_add(value, mask) -> u32
cp_async_wait_group::<N>()
f2tf32_rna(f32) -> u32
ldmatrix_sync_aligned_m8n8_x2_b16(*const u8) -> [u32; 2]
ldmatrix_sync_aligned_m8n8_x2_trans_b16(*const u8) -> [u32; 2]
ldmatrix_sync_aligned_m8n8_x4_b16(*const u8) -> [u32; 4]
ldmatrix_sync_aligned_m8n8_x4_trans_b16(*const u8) -> [u32; 4]
```

Common owns the wrapped scalar types, conversion policies, interpretation of
returned bits, and CPU fallbacks. No `CudaPacked`, public vector wrapper,
`std::simd`, or `core::simd` is used. The x2 suffix names an intrinsic, not a new
numerical type supplied by this crate.

## Matrix fragments and shared loads

The reviewed MMA records cover TF32/F32, F16/F32, F16/F16, BF16/F32,
and E4M3/E5M2 with F32 or F16 accumulation. Their LLVM returns are flat
structs, represented privately with `#[repr(C)]`; only the `<2 x half>`
fields use the private `#[repr(simd)]` ABI. Public results are `[f32; 4]`
or `[u32; 2]`. Field types and order come from TableGen, with a bounded
allowlist of aggregate shapes. No matrix instruction is reproduced as inline PTX.

The `ldmatrix` bindings require SM75; TF32/F16/BF16 atoms require
SM80; FP8 atoms require SM89 and PTX 8.4, or 8.7 with an F16 accumulator.
A binding is gated on its processor only: the caller owns the PTX level.
The `.p0` loads take the original generic
pointer into shared storage. They retain LLVM's read-only argument-memory
and convergence effects, plus the parameter's read-only/no-capture attributes.
All 32 lanes must participate with the required aligned row addresses and
producer synchronization. Passing an integer shared offset as a generic
pointer is invalid. The caller owns shared-memory allocation and barriers.

MMA keeps its pinned TableGen `IntrNoMem`/`IntrNoCallback` property set.
Full-warp participation remains a caller requirement. The generated wrapper
moves bit patterns between primitive registers and private ABI fields; it does
not convert numerical formats or change fragment layout.

`f2tf32_rna` is SM80-gated. The compute layer's TF32 ties-to-even conversion
remains software on SM80/SM89: hardware TF32 `.rn` requires SM90. See the
[NVIDIA PTX conversion contract](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cvt)
and [matrix-load contract](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-load-instruction-ldmatrix).

## AMDGPU raw LLVM intrinsic module

`clumsy_gpu_intrinsics::amdgpu` is compiled **only** for `target_arch="amdgpu"`.
It is generated from the exact LLVM **23.1.3** `IntrinsicsAMDGPU.td` source,
vendored at `tablegen/IntrinsicsAMDGPU-23.td` with its SHA-256, upstream
revision and LLVM SPDX notice recorded in `tablegen/manifest.json` and
`LICENSE-LLVM`. This is a separate module and separate
`OUT_DIR/generated-amdgpu.rs` file, not a replacement for the NVVM
wrappers. The reviewed pointer-free AMD bindings include:

```text
workitem_id_x/y/z() -> u32
workgroup_id_x/y/z() -> u32
wavefrontsize() -> u32
sqrt_f32(f32) -> f32
sqrt_f64(f64) -> f64
exp2_f32(f32) -> f32
log_f32(f32) -> f32
wmma_f32_16x16x16_bf16([u32; 4], [u32; 4], [f32; 8]) -> [f32; 8]
mbcnt_lo(mask: u32, accumulated: u32) -> u32
mbcnt_hi(mask: u32, accumulated: u32) -> u32
perm(high: u32, low: u32, selectors: u32) -> u32
ballot_i64(predicate: u32) -> u64
readlane_i32(value: u32, source: u32) -> u32
wave_shuffle_i32(value: u32, source: u32) -> u32
wave_barrier()
s_barrier()
```

`perm` is a lane-local byte selection requiring `gfx8-insts`. For selector bytes
0–7, each byte chooses a byte from `low` (0–3) or `high` (4–7); other values use
the instruction's special selectors. It does not perform floating-point
conversion or communicate between lanes.

One more binding is written by hand in `src/lib.rs` rather than generated:
`read_steady_counter() -> u64`, LLVM's generic `llvm.readsteadycounter`
(`Intrinsics.td`, outside the vendored AMDGPU records), which the backend
lowers to `s_memrealtime` where that instruction exists and otherwise to the
real-time message return (seen on gfx1201). ROCm's device library reads the
same record as `__ockl_steadyctr_u64`, which HIP's `wall_clock64` returns. It
is the crate's one safe `fn`: the read has no precondition.

Each generated call is an `unsafe` wrapper around the exact
`llvm.amdgcn.*` intrinsic name. Signatures, reviewed overload shapes, LLVM
symbol names and TableGen effect/return-range properties are checked against
the pinned input. No corresponding CPU shim is supplied. The API uses the
private nightly Rust `link_llvm_intrinsics` feature and explicit
`extern "llvm-intrinsic"` declarations; it is **not** a stable ABI, and generated
calls require the AMDGPU target and correct target
CPU. Ballot explicitly instantiates i64; readlane and wave.shuffle instantiate
i32, with the matching TableGen type index validated. Public predicates remain
u32; the generated adapter keeps the LLVM i1 ABI private. Other wave operations,
atomics, pointers, LDS instructions and additional overloaded
intrinsics are not automatically exported: their ABI, memory and convergence
contracts must be reviewed independently.

The matrix adapters keep LLVM's vector types private, bitcasting public
arrays only at the ABI boundary. Gfx12 half-input WMMA uses `<8 x half>` for
FP16 or `<8 x i16>` for BF16 with the same lane distribution and
`<8 x float>` accumulators. `wmma_f16_16x16x16_f16::<0>` uses `<8 x half>`
for all four fragments; gfx12 requires the `op_sel` immediate to be zero.
`wmma_f32_16x16x16_bf16_gfx11` instead uses
`<16 x i16>` inputs. `mfma_f32_16x16x16bf16_1k` uses `<4 x i16>` inputs and
`<4 x float>` accumulators, with compile-time cbsz/abid/blgp controls.
These definitions come from the same pinned `IntrinsicsAMDGPU-23.td` input;
no ROCm source or binary is incorporated into this package.

The static eligibility rules live in
[`clumsy-rustflags::capabilities`](../clumsy-rustflags/src/capabilities.rs);
the build script emits them as constants for device callers. The integer WMMA
operand-width assembler probe is separate from that table.
It runs for explicitly selected AMD wave32 targets independently of the optional
LLVM lowering plugin. An assembler that rejects both operand forms sets
`I8_WMMA_WORDS` to zero. Tool and probe-file failures stop the build with the
selected processor and tool/file path in the error.
`HALF_WMMA_NATIVE` selects the gfx1200/gfx1201 wave32 FP16/BF16 instructions.
`BF16_MATRIX_KIND` selects reviewed ABIs from the actual compiler flags:
0 for ALU fallback, 1 for gfx11 wave32, 2 for gfx12 wave32, and 3 for gfx90a/gfx942
BF16-1k MFMA wave64. Explicitly disabled instruction features and incompatible
wave sizes select fallback. Callers must provide the instruction's register
layout and full convergent wave; `clumsy-compute::matrix` owns tile layout,
row collectives and chaining, not these raw bindings.

The emitted source is tested against a fresh TableGen parse and the same
build-output fixture as NVVM. The initial downstream no_std library was compiled with
stock nightly Rust 1.101.0 (LLVM 23.1.3) for
`--target amdgcn-amd-amdhsa`, `-Zbuild-std=core`, and
`RUSTFLAGS='-C target-cpu=gfx1036'`. LLVM IR inspection confirmed the generated
calls to `llvm.amdgcn.workgroup.id.x/y/z`,
`llvm.amdgcn.workitem.id.x/y/z`, and `llvm.amdgcn.mbcnt.lo` (some constant
wave-size-related operations can fold at this target CPU). This proves
compilation and intrinsic lowering. The later native collective fixture in
[Subgroup primitives](../docs/src/kernels/subgroup.md) qualifies actual gfx1036 execution: 870 wave32 and 982
wave64 launches pass using these generated bindings, including global/LDS phases.
Other hardware has not been runtime-qualified by that fixture.

Readlane's source must be uniform across all currently active lanes of the
physical wave, including callers in different masked groups. Wave.shuffle permits
varying sources but produces poison for an inactive source. The compute layer
uses a uniform readlane traversal for wave64 because LLVM23's general wave64
shuffle lowering fails on gfx1036. That sequence uses one native wave and no LDS
or second wave; it is not a performance claim. Execution barriers require
appropriately scoped release/acquire fences for memory publication.

The existing `clumsy-compute::execution` IDs use nightly
`core::arch::amdgpu` directly. Its block/grid dimensions use
`core::intrinsics::gpu::amdgpu_dispatch_ptr` to read the HSA dispatch packet.
The LLVM `llvm.amdgcn.dispatch.ptr` intrinsic **returns an address-space-4
pointer**, which does not match an ordinary Rust raw-pointer return ABI in
`link_llvm_intrinsics`; this is why it isn't in the reviewed pointer-free generated
wrappers. The Rust compiler's dedicated intrinsic performs the required
pointer address-space handling. Thus the portable compute crate doesn't need
TableGen merely for launch queries; its AMD collective implementation now uses
this crate as a target dependency.

Some LLVM signatures require `<2 x half>`, rather than a same-width integer.
The generator emits that representation **privately** inside `OUT_DIR`, only
when a selected signature needs it. Generated inline adapters bitcast the
public u32 to/from the required ABI type. There is no handwritten `src/types.rs`
and no representation adapter for downstream to implement. This is ABI glue,
not arithmetic. BF16 uses rustc's explicit u16/bfloat intrinsic adaptation.

## One generation step

```text
Cargo -> build.rs calls tblgen::TableGenParser -> .td records
      -> generated private ABI declarations + primitive public adapters
      -> OUT_DIR/generated-nvvm.rs and OUT_DIR/generated-amdgpu.rs
```

There is no intermediate TSV, duplicated handwritten signature table, standalone
generator executable, or Python regeneration step. `codegen.rs` contains only
intrinsic selection/target policy, supported LLVM-to-Rust type mappings, a
Rust emitter and the test-only emitter of the capability table. Return types, parameters, intrinsic names and properties are read
from the resolved TableGen records. Unsupported overloads, types, aggregate
results and unreviewed memory/collective contracts fail generation instead of being guessed.
Reviewed collectives keep their actual LLVM convergence and memory effects;
they are not forced into the conversion bindings' NoMem/Speculatable category.
Division retains its TableGen `IntrNoMem`/`IntrNoCreateUndefOrPoison` properties
without adding `IntrSpeculatable`. Its operands are numerator then denominator.
LLVM predicate ABI values stay private: public nonzero inputs mean true, and
predicate results are 0/1. TableGen ImmArg parameters become const generics.

Cargo watches both pinned target `.td` inputs (NVVM and AMDGPU), the three
shared LLVM definition files, and the generator source. Generated Rust stays
in OUT_DIR, which is already ignored under target/. Normal builds perform no
source checkout or network download from build.rs; Cargo resolves dependencies
normally and `--locked --offline` works with its package cache populated.


LLVM 23 makes ex2 an overloaded record. The only supported instantiation is F32:
the generator validates one any-float result and one parameter matching overload
index zero, links llvm.nvvm.ex2.approx.f32, and retains the public ex2_approx_f name.
Other overloads and defaulted immediates require separate review. Both ex2 and
lg2 keep exactly IntrNoMem; their enclosing TableGen property override does not
permit speculation or the defined-input property added to other math records.

## Build-host prerequisites

LLVM 23 development libraries, libclang and a C++20-capable host compiler are
required to build this crate, not to run its device code.

The single setup guide is **Getting started → Installation → LLVM 23 build host**
in the Clumsy documentation. In a full repository checkout its path is
`docs/src/getting-started/installation.md` (relative to the repository root,
not this standalone crate). It contains the installation commands, missing-library
fixes, verification steps and optional consumer-supplied Git override.

## License and attribution

The LLVM 23.1.3 .td snapshot is pinned in `tablegen/`, with notices in
[LICENSE-LLVM](LICENSE-LLVM). Input hashes, release and upstream revision are recorded in
`tablegen/manifest.json`. That manifest is provenance, not a substitute for
parsing the actual sources on every relevant rebuild.

The source-package license expression is
`(MIT OR Apache-2.0) AND (Apache-2.0 WITH LLVM-exception)`. Original Clumsy code
uses [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE); the bundled `.td` inputs
retain their LLVM license and source headers. Redistribute the applicable
notices, including [LICENSE-LLVM](LICENSE-LLVM), with those portions. The LLVM
exception remains intact; it is not replaced by a plain Apache-2.0 declaration.

## Target gates and semantics

The [capability page](../docs/src/features/clumsy-gpu-intrinsics.md) lists every
binding with its signature and gate. Its tables are generated into
[CAPABILITIES.md](CAPABILITIES.md) from the selection lists and checked by a
host test. A gate names a processor and never a PTX level: the caller owns the
level.

The gates are reviewed instruction requirements, not inferred from TableGen's type
signatures. Generated gates and the crate boundary use `cfg_if!`. The intrinsic
API is absent on CPU; no fake CPU implementations are supplied.
The NVVM warp bindings preserve compute's existing architecture obligations;
in particular the `match_any_sync` and `match_all_sync` instructions need SM70+, although their bindings are declared for every `nvptx64` processor. Integer reductions remain SM80-gated.
Reduction arguments are **value, mask**, unlike mask-first shuffle/vote/match.

For the two-F32 encoders, the first argument supplies the high lane and the
second the low lane. u32 half pairs place the low half in bits 0..16. These lane
contracts are tested against the unchanged NVIDIA header oracle. FP8 encoder
names need not spell `satfinite` to denote a saturating conversion.

The capability page describes the bindings, not the lowering of every scalar cast. Compute
uses Rust `f16` and LLVM `bfloat` for [ordinary scalar conversions](../docs/src/kernels/conversions.md).
Half-FMA bindings derive their signatures from
the pinned schema; primitive half is a private ABI type, exposed as u16 bits.
See [Narrow arithmetic](../docs/src/kernels/narrow-arithmetic.md) for compute's arithmetic policy.

## Verification and reproduction

Use the repository's pinned nightly and the
[LLVM/TableGen setup](../docs/src/getting-started/installation.md).
Compiler changes require intrinsic-linking and generated-signature checks.
Intrinsic linking, repr(simd), simd_ffi and native f16 are private nightly ABI
facilities in the device build, not a public scalar-type choice.
The two workspace-wide commands below enable every feature, `hip` included, so
`clumsy-misc`'s host build stops until its AMD image exists and names the command
that builds it. `clumsy-kernels` embeds no HIP image until its store holds them.

```sh
cargo test -p clumsy-gpu-intrinsics --locked
cargo test --release --workspace --locked --all-features
cargo clippy --release --workspace --all-targets --all-features --locked --no-deps -- -D warnings
cargo build --release --locked -p xtask --target-dir target
python3 tools/build-conversions.py sm_89
python3 tools/build-conversions.py sm_89 --nvvm-checks
python3 tools/check-nvvm-codegen.py sm_89 --checks-dir target/nvvm-integration/checks-sm_89
```

Tests prove direct source-derived signatures, repeatable generated output,
primitive-only public APIs, and rejection of unsupported contracts. Native tests
check cross-crate inlining, both vector ABI lanes, exact non-NaN bits, guards,
and unchanged inputs. See [GPU intrinsics](../docs/src/kernels/intrinsics.md) for current contracts and limits.

The assembly sweep additionally runs `tools/build-cooperative.py` and
`tools/check-cooperative-cuda.cpp`, including multidimensional CTA indexing,
sparse/disjoint masks, signed/unsigned reductions, shared-memory handoff, and
staged copy reuse.
The predicate-returning shuffle and match-all bindings expose LLVM's `{i32, i1}`
as `[word, predicate]`, where the second word is 0 or 1. For a shuffle it means
the source index was in range, not that the source lane participated.

## Primary references

- [Cargo build scripts and build dependencies](https://doc.rust-lang.org/cargo/reference/build-scripts.html).
- [Rust LLVM intrinsic linkage](https://doc.rust-lang.org/unstable-book/language-features/link-llvm-intrinsics.html).
- [LLVM 23.1.3 NVPTX usage](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.3/llvm/docs/NVPTXUsage.rst).
- [PTX conversion requirements](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt).
- [tblgen-rs](https://github.com/mlir-rs/tblgen-rs).
