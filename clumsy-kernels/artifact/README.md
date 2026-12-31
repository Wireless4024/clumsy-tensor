# Clumsy's Kernel Artifacts

This package has two separate jobs. `ModuleBuilder` packages existing images in
`build.rs`; it never invokes Cargo or a GPU. The optional `cli` feature installs
`clumsy-kernels-artifact`, an author-side compiler command that runs before the
host build. Runtime consumers do not enable `cli` or acquire its CLI dependencies.

The installed command and `cargo xtask` share GPU argument parsing and build
implementation. Xtask adds repository family selection, defaults and hardware
test commands; it is not an installable package.

| Command | Inputs | Install feature |
| --- | --- | --- |
| `cuda` | Named Rust kernel crates or PTX files; explicit SM/PTX targets | `cli` |
| `amdgpu` | A kernel package or workspace member; explicit gfx targets | `cli` |
| `spirv` | A kernel package or named modules; source-discovered or selected entries | `spirv` |

Native targets share one Cargo jobserver per invocation. Each SM or GFX/wave
configuration builds its selected workspace families together. No builder selects a GPU
from the build machine. Run `clumsy-kernels-artifact <command> --help` for the
shared compiler options, or `cargo xtask <command> --help` for workspace options.

## Image stores

`ImageStore` owns flat image names, publication and discovery. CUDA uses
`<module>.<assembly-target>.cubin`; HIP uses `<module>.<gfx>.hsaco`. Each has
an adjacent `<module>.<target>.receipt.json`. Module names may contain dots.
Different targets coexist; intermediate Cargo files, PTX, logs and build reports
remain in the builder's working directories.

The workspace builders publish full images to `target/kernels/images`, or
`target/kernels/vendor-math/images` for vendor math. Both accept `--out-dir` to
publish directly to another store. Feature-selected builds, and CUDA builds for
a suffixed architecture such as `sm_90a`, retain their isolated working output
unless a destination is explicit. A store describes its files;
it does not prove that they match current source.

`ImageStore::images()` preserves exact target spelling, including CUDA `sm_90a`
and `sm_100f`. `StoredImage::runtime_target()` is fallible because the current
runtime represents CUDA targets as numeric SMs. It rejects unsupported suffixes;
it never drops one. HIP-only packaging filters CUDA records before conversion.
Runtime directory reads also reject numeric aliases such as `sm_089` and `sm_89`
for the same module. Discovery is sorted and nonrecursive; unrelated files are
ignored. `ModuleBuilder` derives symbols from the chosen raw image, or from the
verified receipt of a compressed archive.

### Distribution archives

The workspace builders accept comma-separated targets and `--distribution`:
`cargo xtask cuda --family binary --sm 80,89,120 --ptx 8.8 --release --distribution`
and `cargo xtask amdgpu --family binary --gfx gfx1036,gfx1201 --distribution`.
Each requested target keeps its own Cargo cache. Set `CARGO_BUILD_JOBS` to
[limit parallel work](../../docs/src/kernels/build-configuration.md#distribution-archives).
Ordinary CUDA builds finish all PTX before starting a shared `ptxas` pool,
using up to four threads per image when split compilation is available. With
`CLUMSY_CUDA_PORTABLE=1`, CUDA archives instead contain only a manifest and
one Rust/LLVM PTX member per SM. The driver JIT receives the highest bundled
target not newer than the device; a device below all bundled targets is rejected.

Distribution output goes to `target/kernels/distribution` (under
`target/kernels/vendor-math` for vendor math), or the explicit `--out-dir`.
Each module produces `<module>.cuda.tar.zst` or `<module>.hip.tar.zst` and an
adjacent `<module>.<backend>.receipt.json`. These are Clumsy tar archives,
not vendor fatbinary formats. Native, SPIR-V and WGSL distribution archives
use one solid level-19 zstd stream per file, with long-distance matching and
a 128 MiB window. Large streams can use multiple compression workers within
the CPU budget. Development archives use single-threaded level 9 without
long-distance matching. Ordinary native builds still publish loose images.

The first tar member is `manifest.json`, followed by the native target images.
An ordinary CUDA archive ends with only the highest requested numeric SM's PTX. A card
selects its exact cubin first; a missing cubin uses that PTX only when the card's
SM meets its target. An older unbundled card gets an error naming the bundled
targets and the PTX minimum. Architecture suffixes such as `sm_90a` are not
supported by this numeric runtime archive format. HIP requires an exact gfx
member.

The `archive` feature exposes `ImageStore::archives`, `StoredArchive::metadata`
and the runtime extractor. With `cli`, `archive::publish_archives` takes one
`ArchiveJob` per module with explicit image, receipt and PTX paths; it never merges
stale files found in a store. The receipt records each image's ABI, package
selection and build facts, plus the compressed archive's digest.

`ModuleBuilder::archive(path, excluded_targets)` verifies the receipt, copies
the compressed file and emits `Variant::with_archive(include_bytes!(...))`.
It does not decode the archive at build time. Use an empty exclusion list
unless explicit raw target overrides replace some members. Runtime extraction
decodes through the selected member, discards preceding members and retains
only the selected image. A solid stream cannot seek directly to a later member.
Keep loose and archived images for a module/backend in separate stores;
consumers reject ambiguous mixed stores.

## Generate downstream CUDA configuration

After [installing the author tool](#install-the-gpu-build-tool), copy the checkout's
dated `rust-toolchain.toml` into a new extension workspace. It includes the
`llvm-bitcode-linker` component and `nvptx64-nvidia-cuda` standard library.
Generate that workspace's Cargo configuration for an explicit processor and
PTX ISA supported by your compiler and device:

```sh
mkdir -p .cargo
clumsy-kernels-artifact print-config --sm 89 --ptx 8.8 > .cargo/config.toml
```

The command prints only TOML and does not inspect the toolchain or GPU. It accepts
the same target spellings as `cargo xtask cuda`, including `sm_90a` and `ptx88`.
It enables Cargo artifact dependencies and supplies the NVPTX target's rustflags.
For an existing `.cargo/config.toml`, merge the printed `[unstable]` and
`[target.nvptx64-nvidia-cuda]` tables, keeping any unrelated configuration.
`RUSTFLAGS` and `CARGO_ENCODED_RUSTFLAGS`, even when empty, override the target
table; unset those overrides to use it. Host flags belong in the host's own
target table, or `build.rustflags` when there is no matching host target table.

This configuration uses `panic=abort` with the installed NVPTX standard library.
The standalone `clumsy-kernels-artifact cuda` builder rebuilds core and selects its panic
policy separately. The command does not add the host's artifact dependency or
build script; the complete [downstream example](../../tools/downstream-kernel-example)
shows those declarations.

## Print device flags without building

`clumsy-kernels-artifact rustflags` exposes the `clumsy-rustflags` policy for an
explicit target. It performs no package, toolchain or GPU discovery:

```sh
clumsy-kernels-artifact rustflags cuda --sm 89 --ptx 8.8 --core installed
clumsy-kernels-artifact rustflags hip --gpu gfx1201 --wave 32 --format encoded
```

The default output is JSON argv. Encoded output joins those arguments with
U+001F and has no trailing newline. `target/release/xtask rustflags` is the same
query for repository tools; build that host executable once before using it.
Both require explicit core or wave choices, and neither adds package plugin
flags. The [device compiler flag contract](../../docs/src/kernels/build-configuration.md#device-compiler-flags)
describes optional policy arguments and the Cargo mirror check. The builders
use encoded flags from this shared policy instead of Cargo's target blocks.

## Install the GPU build tool

From a checkout:

```sh
cargo install --path clumsy-kernels/artifact --features cli --locked
```

Use `--features spirv` instead to include the shader compiler as well as CUDA
and AMDGPU. Installing the tool does not build device images. Kernel projects
need their own dated Rust toolchain and dependency resolution: Cargo does not
inherit `[patch.crates-io]` entries from dependencies. Supply matching local
package overrides, as in the
[downstream example](../../tools/downstream-kernel-example). Unpacked `.crate`
snapshots can supply those paths; the installed builders do not need the source
checkout. The package is also on crates.io:
`cargo install clumsy-kernels-artifact --features cli --locked` installs the
tool without a checkout. Building a kernel project whose Clumsy dependencies
come from the registry has not been tried.

### Build CUDA

From an independent extension project containing `kernels/Cargo.toml`:

```sh
clumsy-kernels-artifact cuda --module external=./kernels \
    --sm 89 --ptx 8.8 --release
```

This compiles Rust through PTX and assembles a real cubin with `ptxas`. Working
files, logs and `build.json` live under the caller's
`target/kernels/downstream/external/`; published images and receipts use
`target/kernels/images` or `--out-dir`. Repeat `--module NAME=PATH` to build
independent crates or existing `.ptx` files together. Use comma-separated `--sm`
targets and `--distribution` for a multi-target archive. `--locked` requires an
existing Cargo lockfile; `--offline` restricts resolution to the local cache.

Rust builds require the dated nightly's `rust-src` and `llvm-bitcode-linker`,
plus a CUDA Toolkit whose `ptxas` supports the requested SM and PTX ISA. The
default scheduler wrapper is embedded in the installed package and compiled
under the caller's `target/nvptx-linker/`. Its NoAlias pass additionally requires
the matching LLVM 23 SDK and a C++ compiler; `--noalias=false` disables that pass.
`--no-scheduler-overrides` uses the stock linker and omits both the scheduler
wrapper and its NoAlias pass. Prebuilt PTX bypasses Rust compilation and scheduling.
See [CUDA build policy](../../docs/src/kernels/build-configuration.md#selecting-device-kernels-for-iteration)
for profiles, package features and workspace family selection.

### Build AMDGPU

From the same independent extension project:

```sh
clumsy-kernels-artifact amdgpu --manifest-path kernels/Cargo.toml \
    --gfx gfx1201 --name my_extension --out-dir artifacts
```

This writes `artifacts/my_extension.gfx1201.hsaco`. `PYTORCH_ROCM_ARCH` is the
fallback when `--gfx` is omitted; semicolon/comma/space-separated lists build
every requested target. `--gfx` takes precedence. See
[Environment variables](../../docs/src/getting-started/environment.md) for the complete contract. `--package` selects a workspace
member; a direct package manifest can omit it. The actual library name is read
from Cargo metadata, so it need not match the package name. The command does not
need Clumsy's working directory, target directory, xtask, a GPU, or the HIP runtime.
Source dependencies still need their own normal Cargo configuration and toolchain.
The builder uses the active Rust toolchain by default. An independent project
can copy the checkout's dated `rust-toolchain.toml`; `--toolchain <name>` selects
an explicit override. See the [nightly policy](../../docs/src/getting-started/installation.md#rust-toolchain).

Requirements: a nightly toolchain supporting `amdgcn-amd-amdhsa`, its `rust-src`
component, and a `no_std` library with exported GPU kernels using Clumsy's
single-aggregate argument ABI. Supported processors are checked against that
rustc. The build directly targets AMD, rebuilding core, with no default package
features. Use `--features` for device-package features, `--offline`/`--locked` for
resolution policy, and `--target-dir` for compiler outputs/logs. Output paths are
relative to the invoking directory. No architecture is guessed from local hardware.

The AMD build enables `compiler-builtins-mem` while rebuilding core and alloc.
Rust's device-side memory builtins supply compiler-generated calls such as
`memcmp`, `bcmp`, `memcpy`, `memmove` and `memset`; no host libc or per-kernel
shim is required. This also applies to `cargo xtask amdgpu` through the shared builder.

The native wave width defaults to `--wave auto`: a tiny standalone Rust kernel
is compiled for each requested processor with the selected toolchain and codegen
flags, then its HSA metadata supplies the width. The probe needs no core, Clumsy,
GPU, or HIP runtime. `--wave 32` and `--wave 64` skip probing and select an explicit
width. The workspace `cargo xtask amdgpu` accepts the same options and default.
The resolved width sets both native compiler flags and `clumsy_amdgpu_wave` for
the complete device dependency graph, including the omitted-width defaults of
`SubgroupValue`, `WorkgroupValue`, and `TiledCopy`. Explicit Rust widths must match the
compiled mode, and launches must provide complete waves. A failed probe or any
final kernel with a different width is an error; there is no fallback to wave64.

`--debug-assertions` explicitly enables optional device checks. It is independent
of line information and panic reporting; see the shared
[device debug-assertion rule](../../docs/src/kernels/build-configuration.md#device-debug-assertions).

The normal library path does not run this compiler recursively from `build.rs`.
The CLI rejects invocation with `OUT_DIR` set, to catch that misuse.

A receipt records the manifest, actual library target, processor, resolved wave width, flags, requested
Cargo features and compiler version beside the image, as `<name>.<gfx>.receipt.json`. A failed compilation or
invalid image does not replace a previous output. Successful output is validated
with the same ELF/HSA metadata parser used by the runtime, then renamed into place.

### Package image policy

Both author builders read optional package-owned policy from Cargo metadata:

```toml
[package.metadata.clumsy.image]
module = "my-kernels"
flat-work-group-size = 256
panic-messages = "device-panic"
unroll-threshold-private = 300
```

Only these four keys are accepted in this table. Other package metadata is
unrestricted. `module` defaults to the package name; `--name` (HSA) or the name in
CUDA `--module NAME=PATH` overrides it. Final module names must be distinct within
a build and are checked before creating outputs.

`panic-messages` names a declared local Cargo feature; it does not enable it.
CUDA `--panic-messages` requests that feature. The compiler policy follows local
aliases and exact dependency-feature edges forwarded by the declared switch,
including a direct request for such a dependency feature. A batch uses
`panic=abort` if any selected package requires that reporting policy; otherwise
standalone builds use `immediate-abort`. This does not infer or enable Cargo
features: Cargo itself records the resolved inventory embedded in each image.

The AMD bound and private unroll threshold use explicit CLI value, then package
metadata, then frontend default. An explicit `0` suppresses the metadata value.
The standalone HSA CLI has no default bound; `xtask amdgpu` defaults to 256 when
neither the CLI nor package supplies one. With `--plugin off`, inferred bounds
are ignored and an explicit positive bound is rejected. Unroll policy remains
independent of the plugin. Each image's receipt records its resolved settings.

### AMDGPU lowering plugin

`--plugin off` is the external-tool default. `--plugin require` opts into
the existing LLVM-23 pass, and **promises every atomic in the module addresses
coarse-grained device-local memory, not host-coherent or peer memory**. The source
is embedded in the installed executable; no checkout-relative source is opened.
`require` rejects an unknown or mismatched LLVM version, missing LLVM tools,
or a failed plugin build before
compiling device code. Host LLVM and rustc's LLVM major must both be 23, matching
the plugin ABI; their patch versions need not be identical. With the plugin, the
builder also sets `--cfg clumsy_amdgpu_plugin`, so Compute's linked atomic leaves
carry the same promise ([HIP toolchain details](https://github.com/Wireless4024/clumsy-tensor/blob/main/docs/src/backends/hip.md#toolchain-details)).

Static `shared_memory!` declarations require this pass to lower their markers
into workgroup-local LDS. With `--plugin off`, an unlowered marker fails linking
instead of silently building the wrong storage. `LaunchShared` does not need
the plugin.

`--flat-work-group-size N` (with the plugin) limits unmarked entries to N work-items per workgroup.
An entry can declare its own [launch bounds](https://github.com/Wireless4024/clumsy-tensor/blob/main/docs/src/kernels/launch.md).
`--unroll-threshold-private N` changes LLVM's private-array loop unrolling.
These options require understanding the kernel. Package metadata supplies the
reduction family's 1024-work-item bound and misc's private unroll threshold of 300.
The workspace `xtask amdgpu` delegates to this builder, defaults to
`--plugin require` with NoAlias enabled, and selects the hardware tests. The
installed command leaves both off unless requested. An explicit `--noalias`
requires `--plugin require`.
The plugin needs a C++ compiler and matching LLVM development installation;
`CXX` and `LLVM_CONFIG` select them.

On Windows, the required plugin uses a `windows-gnullvm` Rust host with shared
LLVM; stock MSVC rustc does not export the required LLVM C++ interface. The
builder links the DLL against the selected compiler's own LLVM, preserving pass
ordering. `--toolchain` selects that compiler independently of the author tool.
Use the [Windows HIP setup](https://github.com/Wireless4024/clumsy-tensor/blob/main/docs/src/getting-started/windows.md#required-hip-pass-on-windows)
for the matching Rust LLVM headers, MinGW C++ compiler and separate CLANG64
TableGen SDK. `--plugin off` keeps its existing behavior.

## Build SPIR-V and WGSL

The optional `spirv` feature adds `spirv` to the author CLI. It compiles
existing kernel bodies through a WASM32 LLVM donor and the LLVM 23 shader
lowering pass, then emits validated logical SPIR-V and, for each entry that
translates, WGSL. The separate
[WGPU provider](../../clumsy-wgpu-backend/README.md) runs the family entries
built this way through Tensor's Dynamic interface. Each selected `#[kernel]` entry decodes
its packet from the host's bytes through
[`clumsy_compute::shader_arg`](../../clumsy-compute/src/shader_arg.rs).
`cargo xtask spirv` discovers generated wrappers and their source-owned
workgroup requirements in all families by default. Manifests contain no
publication symbol lists. Use [family-specific filters](../../docs/src/backends/spirv.md#build-the-existing-kernel-example)
for a subset. Concurrent families, Cargo and entry lowering share `--jobs`.
Keep the target and output directories between builds for
[incremental compilation](../../docs/src/backends/spirv.md#incremental-builds).
Every selected failure is recorded in `shader-inventory.json` and prevents
publication; exclusions and missing packet forms remain visible in that inventory.
A family with no eligible entries has any earlier publication removed from the
store after a successful discovery build. Each module is then published as
`<module>.portable-u32-f32.spv.tar.zst`, a `.wgsl.tar.zst` with the
translations of the entries that have one, and a receipt holding the entry
table and both archives' hashes. The SPIR-V archive has a member for each
[record](../../docs/src/backends/spirv.md#entry-records) of an entry:
`<entry>.spv` for the first and `<entry>.<index>.spv` for those after it.
Members follow the entries sorted by name,
each entry's records in order, and carry no time or owner.
In a build script with feature `shaders`, call
`builder.shaders(&stored, ShaderFormats::Wgsl)?` to embed just the translations.
`ShaderFormats::Spirv` embeds just SPIR-V and `ShaderFormats::Both` embeds both.
`ModuleBuilder` checks the selected archives against the shared receipt without
decompressing them. Unselected archives need not be present.

To build the example from the repository root, use the
[SPIR-V guide's entry list and workgroup sizes](../../docs/src/backends/spirv.md#build-the-existing-kernel-example).
Alternatively, install the CLI with `cargo install --path
clumsy-kernels/artifact --features spirv --locked` and pass the same arguments
to `clumsy-kernels-artifact spirv`.

From an independent project, `clumsy-kernels-artifact spirv --module external=./kernels`
discovers its shader entries and publishes archives to the caller's
`target/kernels/images`. Repeat `--module` to build independent donors
concurrently. `--store` changes the archive destination; `--out-dir` changes the
raw-output base, with one subdirectory per module. Without `--module`, use
`--manifest-path` and optionally `--package`; raw output defaults to `artifacts`,
and `--name` also publishes archives there. These selection modes are exclusive.

The donor needs nightly Rust with `rust-src` and `llvm-tools`; the pass needs
the LLVM 23 development SDK and a C++ compiler. The SDK must include SPIR-V
code generation, and `spirv-opt` /
`spirv-val` must be installed. `LLVM_CONFIG`, `CXX`, `SPIRV_OPT` and `SPIRV_VAL`
select these tools. No GPU is used during compilation.
For the NN family's cooperative matrix entry use [tools with BF16 support](../../docs/src/backends/spirv.md#prerequisites).

Without `--entry`, the builder discovers source-eligible wrappers. The diagnostic
`--entry` filter accepts repeated or comma-separated unmangled zero-argument exports;
each produces `<entry>.spv` and a JSON receipt, plus `<entry>.1.spv` when the
entry has a native record and a portable one and `<entry>.wgsl` when the
module translates, with `main` as its shader entry. Flexible workgroups default
to `64,1,1`; the compiler admits at most 1024 invocations and the runtime also
checks the selected device's granted limits.
`--int64 software` is the default: U64/I64 lower through U32 words, while
Float16, Float64 and subgroup capabilities remain independently available.
Use `--int64 native` to allow native Int64 in the preferred record. The policy
is part of the receipt and cache identity. Each record also retains its
preferred/portable lowering provenance; both fresh and cached build messages
distinguish preferred success from fallback-only success. `cargo xtask spirv`
accepts the same option for built-in families.
`--entry-workgroup-size ENTRY=X,Y,Z`, which can be repeated, gives one selected
entry a workgroup of its own within the same limits. It cannot contradict a
`#[kernel(shader_workgroup = [X, Y, Z])]` declaration. Each receipt records its
entry's size. Local X/Y dimensions are at most 1024 and Z at most 64. Dispatch counts use the
[WebGPU core-default maximum](https://www.w3.org/TR/webgpu/#dom-supported-limits-maxcomputeworkgroupsperdimension)
of 65,535 workgroups per axis: each executed dispatch must use `1..=65535` on
every axis. Entry glue checks that range before calling Rust and otherwise
returns. The host must reject out-of-profile grids, including larger raw Vulkan
limits; they are not enabled by this profile.
Use `--package` for workspace selection, `--toolchain` for the donor compiler,
`--features` for explicit device-package features, `--locked`/`--offline` for
resolution policy and `--target-dir` for intermediates and logs. Default package
features are disabled. This compiler also rejects recursive `build.rs` use.

Compute owns [the shader LLVM leaves](../../clumsy-compute/llvm/clumsy_spirv.ll)
and assembles them in its [build script](../../clumsy-compute/build.rs), like its
NVPTX helpers. The same declared bitcode list supplies native link arguments
and `device-libraries.json`. The shader builder consumes the latter through
Cargo JSON build-script metadata, without globbing for bitcode or parsing
generated LLVM text. Native library linking is suppressed for incidental WASM
donor outputs; the real final shader link resolves the declared helpers and
rejects unresolved live calls.

LLVM IR still receives O3 optimization. Only the SPIR-V encoder runs with
`llc -O0`, avoiding its merge-instruction scheduling issue. `spirv-opt -O`
and strict `spirv-val` remain required; Naga validation decides only whether an
entry keeps a WGSL translation. Switch lowering precedes
CFG structurization; final LLVM validation rejects undefined branch conditions
and loops without a control-flow exit before encoding. This pipeline choice is
not a benchmark result.

A family entry rebuilds its `CopyArgs`, `FillArgs`, `UnaryArgs` or `BinaryArgs`
from storage bindings and the packet's host bytes in the metadata binding. LLVM
eliminates the pointer-containing WASM32 representation before shader
retargeting; a `Global` slot carries a binding byte offset, never a host
address. The additional
`clumsy_spirv_copy_u32_unaligned` entry separately qualifies existing
`Global<u8>` unaligned U32 loads/stores at every byte-origin residue; it is not
another family export. The baseline profile uses U32/F32 computation and packed
narrow storage, with native shader F32 math. Preferred records can use native
F16/F64 and subgroups; `--int64 native` also permits native I64. Each record
declares its actual requirements. Operations without a legal form for the
chosen profile are rejected. Static `shared_memory!` and
`workgroup::barrier()` lower to a workgroup variable of packed U32 words and a
workgroup barrier, which the example's butterfly, relay and packed-mirror
entries qualify. An index the build cannot prove nonnegative is stated with
`memory::bounded`, which its walk entry qualifies. `Memory` atomics on U32
words lower to scoped atomic instructions, which its tally entry qualifies.
Signed I32 atomic Min/Max are available in native SPIR-V; the optional WGSL
translation refuses them rather than changing their signedness.
`SubgroupValue` collectives lower to hardware subgroup operations or exchanges
through workgroup memory. The example's `clumsy_spirv_subgroup_exchange_u32`
qualifies both records; `clumsy_spirv_workgroup_workers_u32` exercises
`workgroup::Workgroup` and `WorkgroupValue`.
Compare-exchange, eight-byte atomics and `SubgroupValue::sync`
remain explicitly unsupported.

The [SPIR-V guide](../../docs/src/backends/spirv.md) describes the profile,
binding and padding contracts, and ignored tests that consume prebuilt output.
Use `CLUMSY_SPIRV_BUILD_DIR` with the `spirv_lowering` test target and feature
`spirv` for LLVM rejection checks. Use `CLUMSY_SPIRV_ARTIFACT_DIR` with
`spirv_native` and feature `spirv-tests` for Vulkan hardware checks; hold the
agreed external GPU `flock` around that process. Compilation, native correctness
and performance are separate claims.

## Package an extension module

A typical host build script is:

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo::rerun-if-changed=build.rs");
    #[allow(unused_mut)]
    let mut module = clumsy_kernels_artifact::ModuleBuilder::new("my_extension")?;
    #[cfg(feature = "cuda")]
    module.cargo_ptx("my-kernels")?;
    #[cfg(feature = "hip")]
    module.hsa_from_env("MY_EXTENSION_HSA", "artifacts")?;
    module.finish()?;
    Ok(())
}
```

The host declares its checked module once:

```rust
pub static MODULE: std::sync::LazyLock<clumsy_kernels::Module> =
    std::sync::LazyLock::new(|| clumsy_kernels::include_module!("my_extension"));
```

`cargo_ptx` consumes a declared Cargo artifact dependency; it cannot add a missing
manifest dependency. CUDA source builds still require nightly artifact dependencies
and explicit target flags. See the complete [example](../../tools/downstream-kernel-example).
Alternatively, `ptx(path)` accepts a supplied PTX file. PTX is checked and receives
exactly one trailing NUL. HSA entry metadata supplies the argument ABI and target.

`PtxModule::parse` applies entry launch bounds during construction, rejects
interior NULs, and reads a `PtxHeader` from the actual directives. Its header keeps
the emitted PTX level and full processor name, including architecture suffixes;
an assembly destination does not replace those compiler facts. Packaging and
runtime assembly use the same debug and source-location facts to select ptxas
flags. Comments and quoted strings do not declare headers or entries.
`source()` returns prepared text without a driver NUL; `into_text()` preserves
the input's optional terminator. `entries()` separately checks argument layouts
and duplicate names. This permits assembly of zero-argument kernels while the
checked host entry API continues to require a by-value argument.

`PtxModule::manifest()` reads the `CLUMSY_IMAGE_MANIFEST` byte global and checks
its compiler CPU and PTX level against the actual header. With the `elf` feature,
`image_manifest(bytes, backend)` also reads that named cubin symbol or the AMD
`.clumsy.image` section. It uses the carrier's declared bounds, rejects duplicates
and returns owned compile facts. The stable carrier name contains no schema
version: unsupported versions inside the payload are explicit errors. An absent
carrier is allowed for foreign images. These records do not replace actual entry
parsing or establish source freshness. `device_runtime!` emits the carrier; a
CUDA cubin assembled for a newer GPU retains its original compiler target facts.

An exporting package records its exact resolved Cargo feature names by calling
`clumsy_kernels_artifact::emit_package_features()` from its `build.rs` and using
`clumsy_compute::device_runtime!()` in its library. The macro captures the
exporting package's value; Compute's own feature inventory is separate. An
empty recorded inventory is distinct from an unrecorded one.
`check_package_selection(recorded, required)` checks resolved export selections:
operation and dtype axes are independent, an unrestricted axis covers any
subset, and `ggml` must be present when its entries are required. Alias expansion
comes from Cargo. Requested feature strings in a builder receipt do not describe
that resolved inventory. Known built-in HIP embedding requires this record;
generic downstream packaging and supplied runtime images may omit it.

`hsa(path)` and `hsa_directory(path)` are strict: a missing, malformed, empty, or
mislabeled input is an error. Directory collection selects this module's
`<name>.<gfx>.hsaco` files, rejects duplicate targets, and does not scan recursively.
`hsa_from_env` takes the override when its variable is set and the conventional
path otherwise; either must exist and validate. A missing conventional image, or
a directory without this module's images, fails the build with the command that
builds one. A package that supplies its HIP image only at run time does not call
it: the direct module then has no HIP variant. All paths are consumer-relative.
One target per processor is supported; xnack/sramecc variants remain a limitation.

The helper emits image includes, separate checked CUDA/HIP symbol tables, and one
direct `Module` initializer containing the available backend `Variant`s. Images
of the same backend must agree on entry ABI; different backends keep independent
entry sets and metadata. `include_module!` evaluates this runtime initializer;
it does not register the module. A factory annotated with
`#[clumsy_kernels::module(default)]` or `#[clumsy_kernels::module(override)]` can
return the same initializer to contribute those variants to the catalogue.
An override replaces the entire matching `(module name, backend)` variant,
including its entry table. Authors do not reproduce `Symbol`, `Hsaco`,
Cargo environment names, or manual ABI records. Existing lower-level parsing APIs
remain available. The helper packages CUDA PTX and AMD HSA.

## Runtime without built-in Tensor images

Both `clumsy-kernels` and `clumsy-tensor` default to `built-in`; that feature alone
never builds CUDA kernels. With `default-features = false`, `cuda`/`hip` enables
execution and external modules without selecting built-in family images. The
`cuda` feature activates the build-only `clumsy-kernels-builtin` carrier through
`cuda-carrier`; `kernel-*` selectors weakly forward the chosen artifacts to it. A
registry package has [no carrier](../builtin/README.md#registry-packages): it
builds no PTX itself and takes CUDA images from `download-kernels`, a local
bundle store or at run time. `built-in` is the
catalogue convenience selection, while individual selectors can choose a smaller
set. [The family catalogue](../families.rs) owns the module identities, including
the optional GGML family. Host kernel argument/preparation types are compiled
independently. Cargo remains nightly
for source artifact manifests; disabling images is not a stable-Cargo guarantee.
Features unify: another consumer can deliberately request the built-ins.

Ordinary Tensor device construction loads modules on first use.
`CudaDevice::preload` / `HipDevice::preload` loads a
chosen module early. The lower-level eager `Modules::new` and supplied-cubin
constructors retain their distinct eager/supplied-image contracts.

The example uses `Buffer<B,T>` ownership. Custom GPU code, initialization and
pointee lifetimes follow the unsafe launch contract.

## License and attribution

Original code uses MIT OR Apache-2.0; [Third-party notices](THIRD_PARTY_NOTICES.md)
lists the LLVM interfaces it builds against and the patterns it credits.
Device images packaged by this tool retain their own source and linked-library
terms. Packaging an image does not assemble its distribution notices.

References: [Rust AMD target](https://doc.rust-lang.org/rustc/platform-support/amdgcn-amd-amdhsa.html),
[Cargo artifact dependencies](https://doc.rust-lang.org/cargo/reference/unstable.html#artifact-dependencies),
[Cargo feature forwarding](https://doc.rust-lang.org/cargo/reference/features.html#dependency-features),
[LLVM AMDGPU ABI](https://llvm.org/docs/AMDGPUUsage.html#code-object-metadata).
