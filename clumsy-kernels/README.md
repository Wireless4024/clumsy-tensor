# Clumsy's Kernels

For manual optimized diagnostics and target selection, see [CUDA debugging](../docs/src/development/cuda-debugging.md).

This host aggregator reexports `unary`, `binary`, `ternary`, `data`, `nn`, `ggml`, `optim`, `reduce`, `indexing`, `conv` and `transformer` and embeds their GPU artifacts
when `built-in` and the selected CUDA or HIP feature are enabled. It does not contain a second implementation of their algorithms.
A [registry package](builtin/README.md#registry-packages) builds no CUDA PTX: for
CUDA it embeds only the archives of a `CLUMSY_KERNEL_BUNDLE` store.

Building this crate needs nightly Rust; the [installation guide](../docs/src/getting-started/installation.md#rust-toolchain)
names the tested toolchain.

The host [catalogue](src/catalogue.rs) discovers linked factories annotated with
`#[clumsy_kernels::module(default)]` or `#[clumsy_kernels::module(override)]`.
A logical `Module` groups independent `Variant`s keyed by `BackendKey`. Each
variant owns its native images, entry metadata and typed artifacts. A default
and an override may each contribute once to a `(module name, backend)` pair;
duplicate contributions of either role are errors. The override replaces the
complete variant for that pair. Its omitted entries are unsupported, with no
fallback to the replaced implementation. Other backends are unaffected.

See the [downstream executable](../tools/downstream-kernel-example/README.md)
for name and ID lookup. CUDA and HIP resolve both eager preparation and lazy
built-in launches through this catalogue. Each backend's `Modules` owns loaded
modules and function handles for one context. `Module::index()` identifies the
original built-in family in `MODULES`; it is separate from the logical
`catalogue::ModuleId`. `Module::registered(name)` refers to a resolved logical
module. A direct `Module::new(name).with_variant(...)` keeps its own variants
even when the catalogue contains the same name. Direct modules load on first
use and are keyed by the address of the image the backend loads. A CUDA variant
uses `Variant::new(BackendKey::CUDA).with_ptx(...).with_symbols(...)`; a HIP
variant uses `BackendKey::HIP` and `with_hsaco(...)`. Each selected CUDA kernel
family has its own PTX, including [GGML](ggml/README.md).
Compute's bare `Kernel` identifies an export and its erased host function.
See [nn/README.md](nn/README.md) for the F32/F64 matmul contract, and [optim/README.md](optim/README.md)
for the F32 AdamW update contract. [reduce/README.md](reduce/README.md) describes
the shared F32/F64 reduction contract. [indexing/README.md](indexing/README.md)
describes checked axis selection and how duplicate updates are applied.
[conv/README.md](conv/README.md) describes grouped/dilated Conv1D, Conv2D and ConvTranspose1D, with causal Conv1D padding.

The optional `builtin/` carrier's Cargo artifact dependencies build CUDA code
before the aggregator's build script. The script validates and NUL-terminates the resulting PTX for inclusion;
it never recursively invokes Cargo or runs a GPU. Default Tensor/library builds
do not build PTX or load the CUDA driver. CUDA requires the repository's
nightly artifact-dependency/NVPTX configuration and matching toolkit. The selected
SM/PTX flags are build-time settings, not automatic device selection.

The build script also derives each backend variant's symbol table from what its artifacts
declare, through the `clumsy-kernels-artifact` helper (`artifact/`, a build
dependency any family crate can reuse). A `Symbol` records the entry name, the
by-value parameter's size and alignment as the artifacts state them (the
strictest alignment among images of the same backend). Each table belongs to
one backend variant; CUDA and HIP tables have independent entry sets and ABI
metadata. For embedded images, the native loader compares a typed
descriptor against the selected variant's nonempty table before dispatch,
so a wrong entry, a backend the family omits it on, a host argument layout that
differs from the device build, or (for crates embedding a checked-in artifact) a
stale artifact fails with the entry named. Sizes must match; the artifact may
align the parameter more strictly than the descriptor, so a stale external
artifact whose struct kept its size but lost alignment passes, which is harmless
because parameter alignment never affects a launch. Direct variants carry no
table unless `Variant::with_symbols` attaches one; embedded HIP images require
a nonempty matching table. CUDA checks the loaded function's parameters through
the driver, while HIP checks the selected code object's metadata. Supplied
images on both backends bypass the variant's table and use these loaded-image
checks. An NVIDIA driver [without the parameter query](../clumsy-gpu-driver/README.md#native-setup)
has no loaded-image check: a supplied CUDA image is launched there on the host
signature alone.


## Downstream extensions and optional built-ins

Linker registration requires a native host. On `wasm32-unknown-unknown`, the
[CPU example](../clumsy-tensor/README.md#run-on-the-browser-cpu) uses the
built-in catalogue. [Browser WebGPU](../docs/src/backends/wgpu.md#browser-webgpu)
uses the same SDK adapter as native hosts after asynchronous device setup.

The independent `backend` feature exposes the typed
[`Backend` SDK](src/backend/mod.rs), its generic erased `Adapter`, and on native
hosts `#[register_backend]` provider registration. Providers can implement only
transfers and selected semantic operations; a shader module and timer are
optional. Descriptors are built once per thread, with synchronous opaque `init(args)` later.
Allocation, loading and preparation also return local futures; the caller's
executor drives them and the SDK creates no nested runtime.
Prepared invocations retain concrete local resources and need no repeated
resource downcasts. See [Backend SDK](../docs/src/backends/dynamic.md) and the
[separate provider example](../tools/backend-sdk-example/README.md). Tensor's
device/allocation integration is separate from this host SDK.

`built-in` is enabled by default. Backend features (`cuda`/`hip`) without defaults
provide the driver/module runtime but do not compile or embed the built-in
GPU families. Host-side argument and preparation types are available. The
build-only `builtin/` carrier keeps CPU-only builds free of CUDA artifacts even
when `built-in` is enabled. Features unify across consumers. A
[registry package](builtin/README.md#registry-packages) has no carrier: with or
without `built-in`, its `cuda` feature compiles no PTX.

A downstream build script uses `clumsy_kernels_artifact::ModuleBuilder` and the
host declares its direct module with a runtime initializer:

```rust
static MODULE: std::sync::LazyLock<clumsy_kernels::Module> =
    std::sync::LazyLock::new(|| clumsy_kernels::include_module!("name"));
```

The helper packages images and reflects their ABI together; it never recursively
builds Cargo or probes a GPU. The installable `clumsy-kernels-artifact` command
builds external Rust packages through `cuda`, `amdgpu` and feature-enabled
`spirv` before the host build. Repository `cargo xtask` shares those builders
and adds family selection and workspace defaults.
See [artifact/README.md](artifact/README.md) and the independent
[example](../tools/downstream-kernel-example/README.md).

Ordinary Tensor constructors load modules on first use. `preload(&MODULE)` opts
into early loading of one module. `Modules::lazy` constructs an owner without
supplied images; `Modules::with_images` starts with supplied images, and
`Modules::new` eagerly prepares the applicable catalogue. Built-in selection
controls compilation independently of the runtime loading policy.

## Direct family artifacts

Kernel family crates declare `crate-type = ["cdylib", "rlib"]`. This package consumes
them directly as host libraries with `std` and, where needed, `alloc`; the optional
`builtin/` build dependency carries their NVPTX `cdylib` artifact edges. All outputs
use each family's ordinary crate root, with no second kernel implementation or export list. AMD selects these same crate roots through xtask.

The normal dependency enables host runtime linkage and preparation directly;
the optional build dependency enables only device features. Both refer to the
same package. CPU-only builds omit the artifacts. The family crates keep their
`no_std` core preludes; compute supplies host runtime linkage or the CUDA handler.
The host aggregator exposes each preparation API.
The flat optim family needs no allocation-backed layout preparation.

Device panic messages are selected per image build (`cargo xtask cuda --panic-messages`, or a family
crate's own `panic-messages` feature); this facade does not forward them, and the built-in image set opts in
only through `clumsy-kernels-builtin/panic-messages`. To enable checks independently
of panic messages, see [device debug assertions](../docs/src/kernels/build-configuration.md#device-debug-assertions).
Host `alloc` does not propagate to GPU artifacts.
CUDA can [assemble embedded PTX at runtime](#image-selection-and-compilation-cache)
with ptxas or driver JIT; it has no NVRTC dependency.

## Submission

Ordinary Tensor device construction uses load-on-first-use. The explicitly eager
CUDA `Modules::new` prepares compiled bytes in scoped workers, then loads on the
owner thread; no `Rc` resource crosses threads. Lower-level `Modules::lazy`, used
by ordinary Tensor device construction, reads the driver context's facts and fills each slot
when one of its entries is first resolved, so a process that never touches a
family never compiles or loads it; a broken artifact then surfaces at that first
use rather than at construction. At first lookup, CUDA checks the loaded entry's
parameter count and each parameter's offset and size against the descriptor,
then caches the function and its resources.
The CUDA or HIP driver context owns the `Gpu` shared with Tensor. Each loaded
function keeps a copy of those facts, with HIP's wave width taken from its image.
Kernel-owned policies receive typed parameters and a `LaunchContext` that borrows
that copy and the function's resources. The default linear policy prefers 256
work-items per workgroup and caps the grid at four workgroups per compute unit.
Small jobs can shrink to one subgroup or a lower function limit. This is a
heuristic, not an occupancy guarantee.

All families submit through `Modules::launch` with a macro-generated `TypedKernel`.
Each typed descriptor carries the concrete by-value argument ABI. See [Launch policies](../docs/src/kernels/launch.md)
for attribute syntax, GPU ownership, prepared metadata, and validation boundaries.

The host `autotune` feature needs no native driver or SDK. Its
`AutotunableImpl` declares an operation family's typed key, candidate configurations,
ordinary heuristic, preparation and repeatable complete execution. Backends supply
a compatibility/executable namespace and a typed `Measurement<I>` adapter.
`TuningCache<I>` keeps one `{searched_level, parameters}` record per exact
operation signature in that namespace on this thread. A deeper request includes
the incumbent in its search; equal or lower requests rebind it without measurement.
The cache retains no invocation pointers or scratch. Binary maps, GEMM and
packed GGML use concrete CUDA/HIP event adapters; Tensor's `do_tuning` scope
opts a forward into measurement.
`without_tuning` calls the family heuristic directly, before tuning setup, and
does not consult cached winners. Effort 0 still reuses cached winners. See
[Shared autotuning](../docs/src/kernels/autotune.md) for the backend contract,
unavailable timers, recipe hints and bypass behavior. Explicit
[`AxisProfile` scopes](../docs/src/kernels/autotune.md#sparse-shape-profiles) retain
versioned measured rankings for a declared varying axis and fixed operation
signature. Untimed predictions retain their source extent and are prepared for
the actual invocation; a real search uses the same scheduler. Profiles bind to
the retained typed bucket and remain separate from exact-winner disk records.
`ModuleRuntime` borrows a module registry and its stream, binding one module for
planning, submission and optionally tuning. Tensor's `device.with_module(&BINARY,
|rt| ...)` lets an operation pass its `TypedKernel<A, W>`, arguments and work to
`rt.plan` or `rt.launch` without matching CUDA and HIP. GEMM uses
`rt.execute_tuned::<GemmImpl>(&cache, args, TuningOptions::new(level))` with `NN`; the typed bucket
comes from `module_tuning(&NN)?.cache::<GemmImpl>()`. Tensor retains that bucket
once per execution owner. A candidate's preparation binds the current buffers
and resolves its entries; repeated candidate execution retains those handles.
Plain launches do not invoke the tuner.

Native binary maps use `binary_tuning::BinaryImpl<T, Op>` in the BINARY module.
Their explicit recipes preserve the operation's scalar numerical contract and
validate traversal, launch coverage and current packet alignment. Tensor keeps
typed buckets in lazy generated signature slots, so a warm enabled invocation
uses an index rather than repeating module/family discovery. See
[binary mapping recipes](../docs/src/kernels/autotune.md#binary-mapping-recipes).

`Modules<B>` is the shared native owner, using `clumsy_gpu_driver::Cuda` or
`clumsy_gpu_driver::Hip` for `B`. Its slot cache, named-image selection, entry
ownership, planning and launch orchestration are common. Backend adapters retain
CUDA assembly/JIT and parameter queries, and HIP metadata and publication rules.

Families implement `ImageFact` to interpret properties of the selected executable.
`Modules::image_fact::<F>(&module)` and `ModuleRuntime::image_fact::<F>()` return a
borrowed value cached by reader type with that image. `ImageReader` exposes the
retained bytes, selected wave/device facts, format sections and actual export
presence. Successful absence is cached too; errors retain their context and can
be retried. Aliases sharing an executable share its facts, so the logical module
name is only diagnostic context. `gemm::DenseMma` projects the manifest's dense
implementation modes, and `packed_ggml::NativeI8Mmq` projects its integer ABI.
HIP validates the common manifest and caches both projections before native
load or supplied-byte transfer, including builds without host GGML recipes.
CUDA reads the same facts lazily; dense ALU selection remains independent of
image loading. Automatic MMA selection requires a matrix implementation for
the requested input/accumulator mode, then checks the actual typed entry and
its launch plan. A newer GPU cannot turn a software atom in an older image
into a native candidate. FP8 modes using an F32 instruction with an F16 round
at each atom boundary remain eligible. On HIP, F16/F32 additionally uses only
the typed single-stage worker; another F16 entry cannot substitute for it.

`ImageReader::manifest()` exposes the common compile record. Each loaded image
caches one successful decode, including absence, independently of its family
readers; errors leave that cache uninitialized. CUDA reads the actual retained
cubin or JIT input lazily. HIP validates a present record against the code
object's processor and wave before binding or transferring supplied storage.
Foreign images may omit the record; malformed or unsupported records are errors.
An absent record conservatively disables automatic dense MMA and integer MMQ.
Dense and integer capability facts share this record; they have no separate
ELF notes or marker kernels. Atom implementation facts come from the same
compile gates as their instruction bodies.

For repeated native submission, `Modules::resolve(&module, &kernel)` returns a
typed `Entry<B, A, W>`. `plan_resolved` and `launch_resolved` use that
entry without catalogue or entry-name discovery. `ModuleRuntime::resolve` exposes
the same path as `ResolvedKernel` when the operation supports either backend.
Handles retain their executable and resolving owner identity; another owner
cannot use them even on the same GPU. Planning still uses current arguments,
work and resources. CUDA shared-memory limit updates reach existing handles,
and HIP handles keep the selected code object's wave width. Name-based launch
remains the convenient resolving API.
See [GEMM selection](../docs/src/kernels/alu-gemm.md) for opt-in disk caching
(`CLUMSY_KERNEL_AUTOTUNE_CACHE_DIR`), debug timing summaries, first-use cost,
numerical policy, workspace and current HIP eligibility limits.

Raw arguments do not own data. Tensor's native adapters retain driver access guards
through submission and allocation owners through an ordered free. The loaded
module owner synchronizes only at teardown, not on every binary invocation.

Crates outside this catalogue submit their own entries through the same path:
embed the artifacts, construct a direct `Module::new("name")` with one
`with_variant(Variant::new(backend)...)` per backend, and call `Modules::launch` or
Tensor's `CudaDevice::launch`/`HipDevice::launch`/`plan`, or `Device::launch`
on the owner enum, with a `TypedKernel`. The device's stream orders those
launches with tensor work. The CPU owner runs no device modules.

`Modules<Hip>` uses resolved catalogue slots plus a table of direct
modules keyed by image address, eager `new` (every variant with a code object for
the probed processor) or `lazy`. It selects each module's code object by the
`gfx` name the device reports; AMD has no PTX-like fallback, so a module without
one for that processor fails at first use. The selected code object's metadata
determines which entries exist and their parameter layouts. For an embedded entry,
the module must also declare a matching signature in its symbol table; entries
exported only for other processors do not make that entry available here.
`Modules<Cuda>::set_max_dynamic_shared_bytes` (also on `CudaDevice`) sets one entry's
dynamic shared-memory limit (the driver default is 48 KiB less its static use;
lowering is allowed), up to the probed opt-in ceiling, and refreshes the cached
resources that later plans validate against. External modules stay loaded for
the owner's lifetime: there is no unload, so PTX generated at run time must be
leaked to `'static` and accumulates until the owner drops.

## Adding families

`families.rs` is the shared catalogue for public module identities, build-script
embedding and xtask selection. Its order uses `UNARY=0`, `DATA=1`, `NN=2`,
`OPTIM=3`, `REDUCE=4`, `INDEXING=5`, `CONV=6`, `BINARY=7`, `TERNARY=8`, `GGML=9` and `TRANSFORMER=10`,
including absent-image slots. A new family adds one catalogue row and
the ordinary explicit Cargo dependency/feature edges. Kernel entry names are
derived from the artifacts; there is no second host-maintained symbol list.

An argument struct holds its buffers as `Global<T>` or `Global<T, ReadWrite>`
handles; raw pointer fields are rejected. `#[derive(clumsy_compute::KernelArg)]`
generates `ArgsView` field access with `Memory` handles and writable output bounds,
without changing the native argument ABI. The shared body accepts `&impl ArgsView`.
`device_runtime!()` emits one image manifest and supplies the AMD bootstrap once
per family crate. `device_runtime!(capabilities = RECORD)` attaches family-owned
instruction facts; its default record has no family capabilities. Device builds
capture each exporting package's exact Cargo features through its build-script
call to `clumsy_kernels_artifact::emit_package_features()`. These are separate
from Compute's features and describe its operation/dtype selections. Device builds
must name the compiler CPU and, on AMD, one explicit wave size matching the Rust
cooperative extent. The CUDA build also requires its explicit PTX level. The
author-side builders supply those settings. Data, NN, optimizer and reduction
arguments show these patterns directly.

A host build with `hip` and `built-in` embeds either every family's HIP image or none. Once a store, an archive or a
family file supplies one, it requires the image of every family (GGML only with `ggml`) and the
receipt `cargo xtask amdgpu` publishes beside it, and stops when either is missing
or the receipt [does not match the build](../docs/src/backends/hip.md#build-images-for-your-gpu).
The image's manifest must also record package selections covering the requested
exports. `built-in` requires unrestricted pointwise operations and dtypes;
`ggml` additionally requires that feature in NN and GGML images. This check runs
before any HIP image is embedded, from the store or a per-family override.
Older images without recorded selections need rebuilding.
`CLUMSY_AMDGPU_<FAMILY>` overrides a family's image path, and the override needs
its receipt beside it.

```sh
cargo xtask amdgpu --gfx gfx1036 --all-families
```

`--family data`, `--family nn`, `--family optim` and `--family reduce` select individual artifacts.
AMD also accepts `--package`/`--name` for a custom family.
The pointwise catalogue is split into unary, binary and ternary images.

Tensor routes CUDA and HIP fill, RNG, copy, matmul, AdamW and reductions through these
production module owners. Its supported GPU backward subset runs the complete
[LoRA pipeline](../docs/src/training/lora.md), with explicit capability errors for unsupported
operations and owners.

## Supplied images

`Image::Raw` carries one target's native code; `Image::Archive` carries a
compressed CUDA or HIP module archive. Both store the module name as
`Cow<'static, str>` and bytes as
`Cow<'static, [u8]>`; `Target::Gfx` also accepts a borrowed or owned processor
name. Static `include_bytes!` data and literal names can therefore be borrowed,
while file reads and generated `Vec<u8>` buffers move into the same API with
`.into()`. The static lifetime applies only to borrowed data: owned data is still
released normally. `Target::Sm(u32)` needs no allocation or Cow wrapper.

For raw images, the native driver module retains the same byte backing until
unload. Static images stay borrowed, and successfully loaded owned images move
without another host copy. Archives allocate their selected payload during
decoding. Failed loads leave the pending image intact for retry. This does not
promise that the vendor driver avoids its own allocations or executable upload.
Built-in Hsaco/CubinImage records retain their static byte references through
the shared driver module owner.

`Image::from_directory(path)` reads prebuilt images named `<module>.sm_<N>.cubin`,
`<module>.<gfx>.hsaco`, `<module>.cuda.tar.zst` or `<module>.hip.tar.zst`.
Other files are ignored; duplicate targets and mixed loose/archive files for
one module and backend are errors. Store discovery retains CUDA architecture suffixes, but
this runtime's numeric `Target::Sm` cannot represent them: directory loading
reports an unsupported-target error rather than silently stripping the suffix.
`Modules::with_images` for either backend
(Tensor: `CudaDevice::with_images`, `HipDevice::with_images`,
`Device::cuda_with_images`/`hip_with_images`, or `CLUMSY_KERNEL_IMAGES=<dir>` with
`Device::from_env`) construct lazy owners that use a supplied image ahead of
compilation or embedded code objects when a module loads. Raw images match an
exact target; an archive selects the target at load time. Raw images for other targets are ignored
(processor names are the lower-case form a
device reports, without feature suffixes). A used image is consumed only by a
successful load; one that fails validation or loading stays in place and every
later use of its module repeats the same error, never a silent fallback to the
embedded artifact. A supplied image may differ from the artifacts the symbol table
describes, so lookup uses the CUDA driver's parameter count and layout, or the
AMD code object's metadata instead. Both backends can serve a direct module
without an embedded image or table. Direct descriptors share an embedded-image
identity when available, or a stable module name for supplied-only images.
This is the runtime half of a fat deployment:
build every target once, ship the files, and each device picks its own.

For loose CUDA images, the build-time path is the `bundle` feature. Under `cuda` it assembles the
embedded PTX of every family with ptxas (`PTXAS`, the configured CUDA SDK, or PATH) for each
SM in `CLUMSY_BUNDLE_SMS=89,90,120` and embeds the results as `Variant::cubins()`;
because they come from the very PTX the binary carries, they cannot be stale
and the symbol table applies to them. An unset list is a build warning (CUDA
then compiles at run time); an SM below the PTX's target is a ptxas error.
For a toolkit-free build, `CLUMSY_CUDA_PORTABLE=1` packages Rust/LLVM PTX,
rejects native CUDA bundles, and uses the host driver's JIT rather than
probing `ptxas`. See [building per-SM PTX archives](../docs/src/kernels/build-configuration.md).
A [registry package](builtin/README.md#registry-packages) carries no PTX to
assemble, so `bundle` attaches nothing there.
Under `hip,built-in`, the build collects every processor for each required family
from `target/kernels/images`, or `target/kernels/vendor-math/images` with vendor
math. This does not require `bundle`. Both paths are resolved from the parent of
the `clumsy-kernels` package directory, which for a registry package holds no
store. With no image of a required family supplied by a store, an archive or a family override,
the build embeds none and each family takes its image at run time; a workspace
build prints one warning. `cargo xtask amdgpu` and
`cargo xtask cuda` publish loader-shaped images and adjacent receipts to those
paths; `--out-dir` selects an
explicit store and allows publishing feature selections. A selected build without
`--out-dir` keeps its isolated working output. So does a CUDA build for a
suffixed architecture such as `sm_90a`: a runtime directory load rejects such an
image, so it never joins the default store.

`CLUMSY_KERNEL_BUNDLE=<dir>` replaces the default store. A per-family
`CLUMSY_AMDGPU_<FAMILY>` file replaces only its processor's store entry; other
processors remain. Each chosen image contributes its actual entries to the symbol
table. Once an image of any required family is supplied, missing required families fail the build, as do invalid images or receipts and mislabeled
targets. Loose store cubins are ignored for embedding: only assemblies
of the current packaged PTX are attached to the CUDA variant. At load the loose CUDA order is a
supplied image, then an embedded cubin for the exact SM
(`ModuleSource::EmbeddedCubin`), then the PTX, for the eager and lazy owners
alike. For bundled or compiled cubins, a driver reporting `CUDA_ERROR_NO_BINARY_FOR_GPU`
can JIT the original PTX instead. Malformed images and other driver errors propagate;
a supplied cubin is never replaced on error. HIP selects by processor. A container
built this way needs only the binary and the driver; the build itself needs the
CUDA toolkit's ptxas.

### Compressed distribution and embedding

`cargo xtask cuda --family binary --sm 80,89,120 --ptx 8.8 --release --distribution`
builds each SM independently and packages its cubin plus the highest SM's PTX
in `target/kernels/distribution/binary.cuda.tar.zst`.
`cargo xtask amdgpu --family binary --gfx gfx1036,gfx1201 --distribution`
packages both independently built code objects as `binary.hip.tar.zst`.
Use `--out-dir` to select another distribution store. The requested targets
share one CPU budget per command. See the [distribution command guide](../docs/src/kernels/build-configuration.md#distribution-archives)
for compression, output and fallback details.

Set `CLUMSY_KERNEL_BUNDLE` to that store to embed the compressed archives.
Keep their adjacent receipts in the store: the build script uses the recorded
symbols and validates the compressed files without decoding them. Explicit
native archives are embedded even without `built-in`, for example:

```sh
CLUMSY_KERNEL_BUNDLE="$PWD/target/kernels/distribution" \
  cargo build --locked -p clumsy-kernels --no-default-features --features cuda,hip
```

An archived module replaces the ordinary CUDA PTX variant or HIP image set.
`bundle` and `CLUMSY_BUNDLE_SMS` are unnecessary for that module. A HIP
`CLUMSY_AMDGPU_<FAMILY>` override still replaces only its matching processor.
Known HIP images retain the package-selection and receipt checks described
above. Enable `built-in` only when the host should also request its ordinary
complete catalogue; in this workspace its Cargo CUDA artifact dependencies still compile.

Runtime loading decodes only through the selected image and retains it until
unload. Ordinary CUDA archives use an exact cubin, or the highest bundled SM's
PTX if the card is at least that new. Portable CUDA archives instead select
the highest PTX target not newer than the card: `sm_86` uses `sm_80` from an
`sm_80,sm_89` bundle. A card below every bundled target is unsupported. HIP
requires an exact gfx member. These rules also apply to archives supplied by
`Image::from_directory`.

The ignored `families` integration test qualifies both native owners on the
attached device: each family's fixtures run through `Modules<Cuda>` or
`Modules<Hip>` against the built-in images, are held against the CPU entries of
the same kernels or an independent oracle, and must agree with every launch
policy's run-or-skip decision. The [testing guide](../docs/src/development/testing.md) gives the
commands.

## Image selection and compilation cache

`Modules::with_images(context, Vec<Image>)` accepts named precompiled images and
constructs a lazy owner. Each image has a logical module name and exact target,
such as `Target::Sm(89)`; an SM86 or SM90 image is not selected for SM89. Two
supplied images matching the requested module and target are an error at load
time. Unrelated images remain pending, including names used by direct module
descriptors outside the catalogue. A selected image that fails validation or
loading remains pending for retry and does not fall back to another image.

Images own their byte buffers or borrow static data. Supplied executables must
implement this build's ABI, memory and numeric contracts; parameter-size checks
cannot certify arbitrary device code. Tensor forwards named images through
`CudaDevice::with_images` and `Device::cuda_with_images`.

`Modules::new` eagerly prepares applicable catalogue modules, including
registered CUDA `Variant::with_ptx` inputs, and loads them through the same slot
path as lazy owners. Embedded cubins for the exact SM take precedence over PTX.
For PTX without a matching embedded cubin, a valid disk-cache hit skips assembly;
otherwise the loader compiles it with ptxas, caches the cubin, then loads it.
`CLUMSY_PTXAS_JOBS` caps CPU parallelism for runtime PTX assembly (default `4`).
Set it to `0` to use Rust's `available_parallelism()` (`1` if unavailable).
If `ptxas --help` advertises `--split-compile`, the runtime assembles one module
at a time with `--split-compile=N`. Otherwise each preload runs at most `N`
module workers, without the split flag. The two levels do not multiply.
The runtime uses CudaForge's
upstream BuildCache API; the adapter invokes ptxas because KernelBuilder exposes
PTX/static-library, not cubin output. This workspace patches CudaForge to the
development fork at `vendor/cudaforge`; downstream workspaces use the published
`0.1.6` crate unless they provide their own patch.

The runtime PTX assembler adapter accepts `CUDAFORGE_HOME` as its cache root and
appends `clumsy-cubins-v1`. The separate global builder cache in this checkout's
vendored Cudaforge rejects that variable, even when empty. Leave it unset to use
the shared defaults: the runtime assembler cache is then under
`$CARGO_HOME/cudaforge/clumsy-cubins-v1`
(`$HOME/.cargo/cudaforge/clumsy-cubins-v1` when CARGO_HOME is absent).
`PTXAS` selects an executable; otherwise an explicit CUDA_HOME/CUDA_PATH root
selects bin/ptxas, then PATH is used when no SDK root was configured. See
[Environment variables](../docs/src/getting-started/environment.md). Cache identity
includes the complete PTX, SM, executable selector, compiler version and flags.
Each key has a file lock and atomically published cubin; a checksum detects
damaged cached images. Independent owners can compile different keys concurrently;
identical requests share a cache result. Release assembly uses -O3. Full-debug PTX uses -O0 because
ptxas rejects optimized assembly of `.target ..., debug`; line-only PTX retains
-O3 with --generate-line-info. The selected assembly flags participate in cache
identity. No math/register-tuning flags are added.

If offline assembly cannot run or `ptxas` exits unsuccessfully, the driver can
JIT the module's PTX. A failed assembler detection logs its cause once per
process at warning level and leaves this fallback available. After a successful
assembly, errors reading, caching or
loading its output are reported. The driver may retry PTX if it reports that
a PTX-derived cubin has no binary for this GPU; a supplied cubin is authoritative.
`Modules::source(&module)`
reports supplied/cached/compiled/driver image selection, or None before a lazy
slot has loaded. Supplying an exact cubin for every module skips compiler/cache
detection entirely; lazily constructed owners detect the compiler on their first
PTX load. CPU-only builds do not
depend on cudaforge or run the assembler. CUDA runtime assembly does not use NVRTC.

## Debug profiles and explicit SM/PTX builds

`xtask cuda` selects debug information and stripping for its explicit NVPTX child
build: a plain build keeps source line directives, `--release` disables and
strips them, and `--release --line-info` keeps them in the release profile. Every
mode compiles at `opt-level=3` and assembles at `-O3`; the task has no full-debug
mode. An ordinary Cargo build takes the device debug level from the checkout's
NVPTX target block, which asks for line directives in every profile; see
[toolchain and images](../docs/src/backends/cuda.md#toolchain-and-images). Host
libraries, build scripts and proc macros keep their Cargo profile settings. The
NVPTX LLVM optimization and arithmetic/check settings are independent of debug
metadata; keeping it does not enable `panic-messages` or optional assertions.

`xtask cuda` builds `unary` when neither `--family` nor `--module` is given.
Use `--family` for another built-in, or [explicit module paths](../docs/src/kernels/build-configuration.md#selecting-device-kernels-for-iteration)
to include downstream device crates and existing PTX:

```sh
cargo xtask cuda --sm 89 --ptx 8.7
cargo xtask cuda --sm 89 --ptx 8.7 --release
cargo xtask cuda --sm 89 --ptx 8.7 --release --line-info
cargo xtask cuda --family data --sm 89 --ptx 8.7 --release --line-info
cargo xtask cuda --family nn --sm 89 --ptx 8.7 --release --line-info
cargo xtask cuda --family optim --sm 89 --ptx 8.7 --release --line-info
```

SM/PTX are explicit, independently selected values. The task checks the installed
compiler's advertised targets/features, rebuilds core with the selected flags,
verifies the emitted PTX target/version/debug data, and invokes ptxas for that SM.
Compiler/assembler rejection is an error, never a silent target substitution.
LLVM-only features may still produce rustc's unsupported-feature warning.
`--panic-messages` forwards to the selected family. For Rust inputs, use
`--debug-assertions` to enable [optional device checks](../docs/src/kernels/build-configuration.md#device-debug-assertions)
in any build profile.

Each configuration has its own `target/kernels/<family>/<sm>-<ptx>/<variant>/` directory
with `<family>.ptx`, `<family>.cubin`, command logs and `build.json`. The report
records the selected family, package and Cargo target as well as build settings. These are explicit
artifacts for the supplied `Image` API, not an automatic replacement for
the PTX embedded by a separate Tensor build. A plain build carries line
information, which can perturb generated code; see
[verify the generated information](../docs/src/development/cuda-debugging.md#4-verify-the-generated-information)
before comparing it with a `--release` image.
Supply data images with `Image::Raw { module: DATA.name().into(), target:
Target::Sm(sm), bytes: bytes.into() }`, or use the names of `UNARY`, `BINARY` or
`TERNARY` for pointwise images. The images must match this source/ABI and selected
SM; missing family images continue to use the normal embedded-artifact path.

The task passes `--target nvptx64-nvidia-cuda` and replaces rustflags only for that
child build, including the rebuilt device core, not its host build dependencies.
This also bypasses inherited Candle target flags and the checkout's NVPTX target
block. Ordinary `cargo build` keeps its profiles and that target block; the
per-build debug/release selection is provided by `cargo xtask cuda`, not a global
profile or compiler wrapper.
Cargo's target tables do not support selecting rustflags by build profile (nor
matching `debug_assertions` in target cfg). No parent file is edited.
<https://doc.rust-lang.org/cargo/reference/config.html#buildrustflags>

References: <https://doc.rust-lang.org/cargo/reference/unstable.html#artifact-dependencies>,
<https://doc.rust-lang.org/rustc/platform-support/nvptx64-nvidia-cuda.html>, and
<https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html>.
