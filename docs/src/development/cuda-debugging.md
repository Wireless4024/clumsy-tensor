# Debugging CUDA kernels

Use optimized diagnostic artifacts with the matching target and loaded-image
configuration. Preserve arithmetic policy while changing diagnostic information;
otherwise a comparison changes more than one variable.

Enable diagnostics explicitly for the **device artifact**. This guide does not
change host Cargo profiles, rename `panic-messages`, or introduce a compiler wrapper.
`ptx-debug` is not an implemented feature.

## 1. Which switches to change

| Goal | Rust device flags | Device feature | ptxas flags |
|---|---|---|---|
| Optimized source locations and panic messages | `-C opt-level=3 -C debuginfo=line-directives-only -C strip=none` | `panic-messages` | `-O3 --generate-line-info` |
| Optimized source locations only | Same as above | Omit `panic-messages` | Same as above |
| Lean optimized code | `-C opt-level=3 -C debuginfo=0 -C strip=debuginfo` | Omit `panic-messages` | `-O3` |
| Full device debug metadata | `-C debuginfo=2 -C strip=none` | Independent | The tested full-debug PTX requires `-O0`; see [the direct build](#full-device-debug-metadata) |

Line directives provide source-file/line correlation for profiling and diagnostics,
not full local-variable inspection. Full debug is a different mode: it must not be
silently substituted for the O3 path. See [Rust debug levels][debug-levels].

`panic-messages` enables compute's existing bounded 256-byte message reporter and
original panic file/line. It does **not** enable compiler debug metadata, eliminate
checks, or change CPU panic handling. Optional checks follow the shared
[device debug-assertion rule](../kernels/build-configuration.md#device-debug-assertions),
including the explicit builder switch and the named AMD exception.
A panic reporter can change device resource usage; line information does
not make those diagnostic calls free.

Implementation owners: runtime (`clumsy-compute/src/runtime.rs`),
binary features (`clumsy-kernels/binary/Cargo.toml`), and
assembler/cache (`clumsy-kernels/src/cuda/compiler.rs`).

## 2. Build an optimized diagnostic artifact with ordinary Cargo

Run from the repository root in a POSIX shell. The example deliberately selects
**SM89 / PTX 8.7**; replace both with a supported deployment target as described
below. The repository's normal embedded-artifact settings currently live in
`.cargo/config.toml` (`.cargo/config.toml`) and select SM89 / PTX 8.8.

Install the matching nightly components when missing:

```sh
rustup component add rust-src llvm-tools llvm-bitcode-linker
```

Build the host flag-query executable once, then build the existing binary
package directly with matching device `core`:

```sh
cargo build --release --locked -p xtask --target-dir target
(
    set -eu
    unset RUSTFLAGS
    CARGO_ENCODED_RUSTFLAGS=$(target/release/xtask rustflags cuda \
        --sm 89 --ptx 8.7 --core rebuilt --panic abort \
        --debuginfo line-directives-only --strip none --format encoded)
    export CARGO_ENCODED_RUSTFLAGS
    cargo rustc -p clumsy-kernels-binary --lib --release --locked \
        --target nvptx64-nvidia-cuda --no-default-features \
        --features panic-messages -Zbuild-std=core \
        --crate-type=cdylib --target-dir target/cuda-debug/line-info
)

ptxas -arch=sm_89 -O3 --generate-line-info \
    target/cuda-debug/line-info/nvptx64-nvidia-cuda/release/clumsy_kernels_binary.ptx \
    -o target/cuda-debug/line-info/binary.cubin
```

The subshell keeps the environment changes local. The prebuilt
[flag query](../kernels/build-configuration.md#device-compiler-flags) supplies
encoded arguments from `clumsy-rustflags`; they override Cargo's target blocks
and other rustflags inputs. The explicit `--target` scopes them to device
compilation; host build scripts and proc macros keep their ordinary Cargo
settings. This does not add a workspace-wide `[profile.dev]` or
`[profile.release]` override.
See [Cargo flag inputs][cargo-env] and [NVPTX build requirements][rust-nvptx].

Keep the arithmetic/check flags identical to the production configuration when
comparing generated code.
For source correlation without the reporter, omit `panic-messages`.

### Why rebuild `core`?

On the tested nightly, the shipped device `core` can contribute full-debug
metadata even when the application crates request only line directives. That
produces `.target sm_89, debug`, which the tested ptxas rejects at O3. Rebuilding
`core` with the same flags produced a line-only, O3-assemblable artifact.

Use `-Zbuild-std=core` on the **direct device build** above. The tested combined
host-plus-artifact graph (`cargo check -p clumsy-tensor --features cuda
-Zbuild-std=core`) panics inside Cargo's unit-dependency construction. Do not add a
global `build-std` configuration as an undocumented workaround. The related Cargo
issue is [#10444][cargo-buildstd-issue]; recheck behavior after toolchain changes.

### Full device debug metadata

Repeat the direct build with `--debuginfo 2` in the flag query instead of
`--debuginfo line-directives-only`, and `target/cuda-debug/full` as the target
directory, then assemble at `-O0`:

```sh
ptxas -arch=sm_89 -O0 \
    target/cuda-debug/full/nvptx64-nvidia-cuda/release/clumsy_kernels_binary.ptx \
    -o target/cuda-debug/full/binary.cubin
```

The PTX declares `.target sm_89, debug`, which the tested ptxas refuses at O3
with `Optimized debugging not supported`. Debug data is PTX text, so the
artifact is large: on the tested nightly this `binary` build is about 1.2 GB of
PTX and a 91 MB cubin.

### Existing optional shorthand

The repository already contains a helper for the same direct artifact build:

```sh
cargo xtask cuda --family binary --sm 89 --ptx 8.7 --release --line-info --panic-messages
```

Its output directory is:

```text
target/kernels/binary/sm_89-ptx87/release-line-info-panic-messages/
```

It contains `binary.ptx`, `binary.cubin`, compiler/assembler logs, and `build.json`.
The helper checks the emitted target, PTX version, and debug mode. It is optional;
the ordinary Cargo command above does not require it. Without `--release` the
helper passes the same device flags in Cargo's dev profile, and the directory
name starts with `dev` in place of `release-line-info`. It has no full-debug
mode; use [the direct build](#full-device-debug-metadata) for that. See the
helper source: `clumsy-kernels/artifact/src/cuda.rs` owns the shared modes, flags
and build; `xtask/src/cuda.rs` selects workspace families.

Whenever it keeps line information, the helper removes unreferenced LLVM debug
labels before assembly, while preserving `.file`, `.loc`, and labels referenced by
code or debug data. These unused labels can inhibit assembler optimizations
despite carrying no instructions. A `--release` build without `--line-info` is
left unchanged; compare the generated code when checking equivalence to a
separately built release image.

Without input selectors the default is `unary`. For downstream crate/PTX paths,
see [selecting device kernels](../kernels/build-configuration.md#selecting-device-kernels-for-iteration).
The same helper builds the fill/copy family:

```sh
cargo xtask cuda --family data --sm 89 --ptx 8.7 --release --line-info
```

This writes `data.ptx`, `data.cubin`, logs, and a family-tagged `build.json` under
`target/kernels/data/sm_89-ptx87/release-line-info/`. Both families support the
plain, release and line-info modes and panic messages. Device checks use the
independent [debug-assertion switch](../kernels/build-configuration.md#device-debug-assertions).
To execute that data image, use `clumsy_kernels::DATA.name()` as its module name
in the supplied `Image` below; a binary-only supplied image does not replace data.
Alternatively place it in a directory as `data.sm_89.cubin` and open the device with
`Device::cuda_with_images` or `CLUMSY_KERNEL_IMAGES=<dir>`, which selects by exact SM
without a catalogue index. For a binary that needs neither files nor ptxas at run
time, build the host with the `bundle` feature and `CLUMSY_BUNDLE_SMS=89,...`: the
build assembles its own embedded PTX for those SMs (see the kernels README).

## 3. Actually load the artifact you just built

Building a separate cubin does not replace the PTX embedded by an unrelated
`cargo run`. Use the supplied `Image` API so the diagnostic image is the
one executed. This complete example can be placed in
`clumsy-tensor/src/bin/cuda_debug_example.rs`:

```rust,no_run
use clumsy_kernels::{Image, Target};
use clumsy_tensor::{Device, Tensor};

#[clumsy_tensor::main]
async fn main() -> clumsy_tensor::Result<()> {
    let path = std::env::args_os().nth(1)
        .ok_or_else(|| anyhow::anyhow!("pass the SM89 binary cubin path"))?;
    let bytes = std::fs::read(path)?;
    // This image was built from this source tree for SM89 with the current
    // binary ABI and matching numerical features. Arbitrary code is not safe.
    let image = Image::Raw {
        module: clumsy_kernels::BINARY.name().into(),
        target: Target::Sm(89),
        bytes: bytes.into(),
    };
    let device = Device::cuda_with_images(0, vec![image])?;

    let a = Tensor::from_slice_on(&[1.0f32, 2.0, 3.0], &[3], &device).await?;
    let b = Tensor::from_slice_on(&[10.0f32], &[], &device).await?;
    let output = a.add(&b).await?.to_device(&Device::Cpu).await?;
    assert_eq!(output.as_slice::<f32>()?, [11.0, 12.0, 13.0]);
    Ok(())
}
```

Run on an SM89 device, with the same numerical features used for the cubin:

```sh
cargo run -p clumsy-tensor --features cuda --bin cuda_debug_example -- \
    target/cuda-debug/line-info/binary.cubin
```

For a different GPU, rebuild for that target, change the descriptor's SM, and
select the intended CUDA device ordinal. A nonmatching cubin is **not** selected:
the loader falls back to the embedded PTX path. Do not label an SM89 image as SM80
to make it match. Source-line information is compiled into the supplied image;
it is not controlled by the host application's debug/release profile.

The descriptor is unsafe because the bytes must implement the module's current
exports, argument ABI, memory contracts, and numerical policy. The existing
custom-image test (`clumsy-tensor/tests/cuda.rs`) exercises this ownership path.
For lower-level inspection, `Modules::source(&module)` reports supplied,
cached, freshly compiled, or driver-PTX selection.

## 4. Verify the generated information

Inspect the actual PTX and cubin, not just Cargo's profile label:

```sh
grep -E '^\.(version|target)' \
    target/cuda-debug/line-info/nvptx64-nvidia-cuda/release/clumsy_kernels_binary.ptx
grep -m 3 -E '^[[:space:]]*\.loc[[:space:]]' \
    target/cuda-debug/line-info/nvptx64-nvidia-cuda/release/clumsy_kernels_binary.ptx
cuobjdump --dump-resource-usage target/cuda-debug/line-info/binary.cubin
```

For the recipe above, expect `.version 8.7`, `.target sm_89` **without `debug`**,
source `.loc` directives, and no `.debug_info` full-debug section. With
`panic-messages`, expect an `__assertfail` reference. Successful assembly must
have used O3 and `--generate-line-info`, not an unnoticed fallback to O0.

For the no-diagnostics counterpart, repeat section 2 with `debuginfo=0`,
`strip=debuginfo`, no `panic-messages`, a distinct output directory such as
`target/cuda-debug/lean`, and omit `--generate-line-info` when assembling. Expect
no `.loc` directives and no ordinary panic-reporter `__assertfail` reference.
Both configurations retain `opt-level=3`; this is independent of the host profile.

The loader's cache includes PTX contents, SM, compiler identity, and assembler
flags, so line-only and stripped inputs receive different keys. No global cache
purge should be necessary. The runtime assembler selects O0 for full-debug PTX,
O3 plus line information for line-only PTX, and O3 for stripped PTX.

Line information can perturb code generation even when both builds use O3. In
the November 9, 2026 extrema comparison on SM89, only 16 of 24 executable kernel
sections initially matched the retained optimized image. Removing `.loc` records
or omitting ptxas's line-info flag did not fix the difference. Removing only
unreferenced LLVM `$L__tmpN`, `$L__func_beginN` and `$L__func_endN` label definitions
before assembly restored all 24 executable sections byte-for-byte, while retaining
all `.file`/`.loc` records and Rust inline source mapping. The full F32 max case
returned from 6,938 to 6,874 executed instructions. The label itself executes
nothing; the exact internal ptxas optimization pass was not identified.

The shared CUDA builder performs that conservative cleanup whenever it keeps line information. Do
not strip ordinary control-flow labels or labels referenced by code/debug data,
and do not apply this line-only workaround indiscriminately to full-debug PTX. After a
toolchain change, compare executable `.text` sections and resource usage, not
whole cubin files (whose debug metadata intentionally differs), then check a
matched native profile. The focused helper test is
`cargo test --release --locked -p clumsy-kernels-artifact --features cli --lib line_info_removes_only_unreferenced_debug_labels`.
For the separate ATen instruction gap and its reproducible counter comparison,
see [Comparing optimized Rust kernels with ATen](profiling.md#comparing-optimized-rust-kernels-with-aten).

Panic diagnostics are observed when the CUDA work is synchronized. A device
assertion is not recoverable Rust unwinding; diagnose it and recreate execution
state rather than continuing to submit work to the failed context.

## 5. SM detection: already automatic at runtime, optional before the build

**SM version means compute capability, not the number of multiprocessors.**
Compute capability 8.9 corresponds to the numeric SM value 89 and the compiler
spelling `sm_89`. The CPU's `target-cpu=native` setting does not detect a GPU.

| Stage | Current source of the target |
|---|---|
| Rust/LLVM to PTX | Explicit `target-cpu` and optional PTX feature in the device compiler flags |
| Supplied cubin selection | Selected CUDA context's compute capability; exact module-name/SM match |
| Runtime ptxas compilation/cache | Same detected SM, passed as `-arch=sm_<major><minor>` |
| Driver PTX fallback | Driver compiles compatible PTX for its selected device |

The runtime behavior is implemented in
the shared `Modules::with_images` with the CUDA adapter (`clumsy-kernels/src/cuda.rs`) using
`context.gpu().compute_capability` and `major * 10 + minor`. It requires no
hardcoded SM in the application's normal `Device::cuda(ordinal)` path. This does
**not** rerun Rust compilation: source `cfg` choices and the PTX feature floor are
already fixed. The CLI helper currently requires explicit `--sm` and `--ptx`.

### Detect a build-machine GPU before invoking Cargo

A shell can query a selected local GPU before invoking the build. NVIDIA's CLI
supports selecting by index, UUID, or PCI bus ID; use UUID/PCI for stable identity.
See [nvidia-smi][nvidia-smi] and [compute capability][compute-capability].

```sh
nvidia-smi --query-gpu=index,uuid,name,compute_cap --format=csv,noheader
```

For a Bash session building specifically for that machine, source the helper
from the repository root before ordinary Cargo commands:

```bash
cargo build --release --locked -p xtask --target-dir target
source tools/cuda-env.sh            # Automatic only when nvidia-smi reports one GPU.
# Or select explicitly; --gpu accepts an index, UUID, or PCI bus ID:
source tools/cuda-env.sh --gpu 0

cargo check --workspace --exclude xtask --all-targets --features clumsy-tensor/cuda
cargo run -p clumsy-tensor --features cuda --bin tensor_api -- cuda:0
```

#### CUDA scheduler

The [native NVPTX wrapper](../kernels/build-configuration.md#build-time-configuration)
works on Linux, Windows and macOS hosts. It uses the selected toolchain's bitcode
linker and applies its final `llc` scheduling flags. Its `opt` shim is a
passthrough unless the optional NoAlias pass is selected. Prepare it once with:

```sh
cargo xtask nvptx-linker
```

That prints `target/nvptx-linker/nvptx-linker` as an absolute path (`.exe` on
Windows) and prepares native `nvptx-scheduler/llc` and `opt` siblings. `xtask cuda` does
this automatically. The preparation command accepts `--root PATH` for another
explicit source checkout; `RUSTC` selects the host Rust compiler.

For ordinary Cargo in Bash, `source tools/cuda-env.sh --gpu 0` selects the detected
SM and prepares the wrapper and NoAlias plugin through the prebuilt
`target/release/xtask`. The plugin requires the matching LLVM-23 SDK and a C++
compiler. `source tools/cuda-env.sh --gpu 0 --noalias=false` keeps the wrapper
without this additional optimization or SDK requirement. Set
`CLUMSY_XTASK` to use another prebuilt executable; relative overrides are resolved
from the checkout root. A missing executable reports the required
`cargo build --release --locked -p xtask --target-dir target` command and leaves exported
flags unchanged. The helper exports
`CARGO_TARGET_NVPTX64_NVIDIA_CUDA_RUSTFLAGS`, including `-Clinker`, so CUDA artifact
dependencies receive it. With NoAlias lowering enabled it also exports the two
[plugin-path variables](../kernels/build-configuration.md#build-time-configuration).
The helper preserves `CARGO_TARGET_NVPTX64_NVIDIA_CUDA_LINKER`
and custom linker arguments already in the target rustflags, without preparing
the wrapper. For a linker selected only in Cargo configuration, use
`--no-scheduler-overrides`; the helper does not inspect Cargo configuration.
Windows Bash uses MSYS/Cygwin `cygpath` to keep its
native path spelling stable; PowerShell does not need that helper.

To restore stock scheduling without losing SM selection or unrelated flags,
re-source the helper and rebuild:

```bash
source tools/cuda-env.sh --gpu 0 --no-scheduler-overrides
```

Source it again without the opt-out to re-enable tuning. Plain Cargo without a
linker selection keeps stock scheduling. `cargo xtask cuda` takes the same opt-out
flag independently of the shell. For an explicit xtask linker, set
`CARGO_TARGET_NVPTX64_NVIDIA_CUDA_LINKER`; xtask constructs its own rustflags and
does not inspect Cargo configuration when choosing the scheduler. Use the opt-out
to leave a Cargo-configured linker in control. If you edit the LLVM flags in
`clumsy-kernels/artifact/src/nvptx_linker/driver.rs`, preparation rebuilds
the executables, but you must still force the affected device crate to relink
before benchmarking: Cargo can reuse PTX when the linker path is unchanged.

**PowerShell.** After preparing xtask, select the target explicitly; GPU detection
is optional. This example uses paths without whitespace:

```powershell
cargo build --release --locked -p xtask --target-dir target
$linker = & .\target\release\xtask.exe nvptx-linker
if ($LASTEXITCODE -ne 0) { throw 'Scheduler preparation failed' }
$flagsJson = & .\target\release\xtask.exe rustflags cuda `
  --sm 89 --ptx 8.8 --core installed --debuginfo line-directives-only
if ($LASTEXITCODE -ne 0) { throw 'Device flag query failed' }
$flags = @($flagsJson | ConvertFrom-Json)
$env:CARGO_TARGET_NVPTX64_NVIDIA_CUDA_RUSTFLAGS = ($flags + "-Clinker=$linker") -join ' '
```

For large Windows argument lists, set `CLUMSY_NVPTX_BITCODE_LINKER` to the
[installed response-aware linker](../getting-started/windows.md#larger-cuda-builds-on-windows).
The scheduler wrapper preserves literal `@response-file` arguments; decoding
remains in that delegate. On Windows the delegate's directory must not also
contain `llc.exe` or `opt.exe`: Windows executable lookup would choose that file before the
inherited PATH shim. Rustup's `bin/self-contained` linker and the separately
installed delegate satisfy this layout. A conflicting layout produces an error
instead of silently using stock scheduling.

**Paths with spaces.** The native wrapper and `xtask cuda` preserve arguments as
individual values. The whitespace-separated target-rustflags environment variable
used in the shell examples cannot represent a linker path containing spaces.
For ordinary Cargo, append a single string to the existing NVPTX `rustflags`
array in `.cargo/config.toml`, preserving its other flags, for example:

```toml
"-Clinker=C:/work/clumsy tree/target/nvptx-linker/nvptx-linker.exe",
```

Use the corresponding absolute Unix path on Linux or macOS. A colon within a
Unix directory name cannot be represented as a PATH element for the shim.

**Standalone rustc preparation.** The source has no crate dependencies. From the
checkout, Linux and macOS hosts can build the same executables directly:

```sh
mkdir -p target/nvptx-linker/nvptx-scheduler
rustc --edition=2024 -O clumsy-kernels/artifact/src/nvptx_linker/driver.rs -o target/nvptx-linker/nvptx-linker
cp target/nvptx-linker/nvptx-linker target/nvptx-linker/nvptx-scheduler/llc
cp target/nvptx-linker/nvptx-linker target/nvptx-linker/nvptx-scheduler/opt
```

On Windows, use native executables:

```powershell
New-Item -ItemType Directory -Force target\nvptx-linker\nvptx-scheduler | Out-Null
rustc --edition=2024 -O clumsy-kernels\artifact\src\nvptx_linker\driver.rs -o target\nvptx-linker\nvptx-linker.exe
if ($LASTEXITCODE -ne 0) { throw 'Native wrapper compilation failed' }
Copy-Item target\nvptx-linker\nvptx-linker.exe target\nvptx-linker\nvptx-scheduler\llc.exe -Force
Copy-Item target\nvptx-linker\nvptx-linker.exe target\nvptx-linker\nvptx-scheduler\opt.exe -Force
```

Prepare all three files before linking device crates. These commands build host tools;
the selected Rust toolchain still needs its `llvm-tools` component to generate
PTX. macOS does not need `nvidia-smi` for explicit target selection and PTX
generation, but modern CUDA assembly/execution requires a supported CUDA host.
See the [platform limit](../kernels/build-configuration.md#build-time-configuration).

[Cargo #16719](https://github.com/rust-lang/cargo/issues/16719) tracks artifact
dependencies ignoring the target `linker` setting even though they receive target
`rustflags`. Once the pinned Cargo honors `linker` for both direct NVPTX and
artifact-dependency builds, verify both paths before changing the workspace
default. Until then, pass `-Clinker` in target rustflags as above.

The helper does not change PTX version, debug/panic settings, `CUDA_VISIBLE_DEVICES`,
working directory, shell options, or positional arguments. It may compile the
native wrapper through xtask; it neither builds nor launches kernels.
Missing/ambiguous GPUs, malformed capability output, unsupported
compiler targets, and conflicting global `RUSTFLAGS`/`CARGO_ENCODED_RUSTFLAGS`
(even empty values) return a failure without changing the exported settings.
Resolve global overrides explicitly rather than expecting them to combine with
Cargo's target flags. See [Cargo flag precedence][cargo-config].

Use `source`, not `bash tools/cuda-env.sh`: an executed subprocess cannot export
into its parent shell. The helper returns nonzero on error; callers using `set -e`
should handle that result with `if source tools/cuda-env.sh --gpu 0; then ...; fi`
when they intend to continue after failure. `source tools/cuda-env.sh --help`
prints usage without querying any tools. Unit tests need no GPU:

```sh
python3 tools/test-cuda-env.py
python3 tools/test-nvptx-linker.py  # Requires rustc; exercises native child processes.
python3 tools/test-noalias-plugin.py  # Explicit compiler check; requires the LLVM-23 SDK.
```

An already-running IDE does not inherit exports from a child terminal. Launch it
from the prepared shell or configure its Cargo environment explicitly. To remove
the override, restore the variable's earlier value, or unset it when it was
previously absent. The helper does not keep hidden shell state for restoration.

This is an opt-in pre-build selection, not a new xtask `--sm auto` option. The
manual encoded-flags recipe above and xtask's explicit SM override the environment
selection; continue passing the intended SM to both the direct compiler and ptxas
when using those diagnostic paths.

Do not assume an nvidia-smi index equals a CUDA ordinal after
`CUDA_VISIBLE_DEVICES` filtering/reordering. When that variable is set, the helper
requires `--gpu` even on a single-GPU machine rather than guessing CUDA ordinals.
The runtime query uses the actual selected context; choose the same physical
device explicitly for build-time queries. No GPU is needed on a CI/build machine
when the deployment SM is supplied.

For reproducible builds and deployment on another machine, keep explicit targets.
Multiple distinct GPUs require an explicit target list or a deliberately chosen
compatible baseline, not silently using the first device or the minimum SM.
Architecture/family-specific suffixes such as `a` and `f` are not encoded by the
numeric major/minor query; the current supplied-cubin selector stores a numeric SM
only. Do not assume suffix-aware selection is already implemented.

### PTX version is a separate choice

Detecting SM does not determine the desired PTX ISA version. The GPU, Rust/LLVM,
assembler, and deployment driver must support the chosen combination. For example,
SM89 does not mean PTX 8.9. Inspect the toolchain's supported values:

```sh
rustc --target nvptx64-nvidia-cuda --print target-cpus
rustc --target nvptx64-nvidia-cuda --print target-features
ptxas --version
```

The current `+ptx88` repository setting produces an unsupported-feature warning in
the tested rustc even though its LLVM backend accepts it. This guide uses `+ptx87`
as the tested explicit example; it does not edit the repository default.

PTX with a higher feature floor cannot be made compatible with an older GPU by
changing only the ptxas output SM or rewriting its `.target` line. Rebuild from
Rust for the intended baseline. Conversely, assembling compatible baseline PTX
for a newer SM permits native code generation for that GPU, but cannot restore
source branches/instructions omitted at the earlier Rust compilation stage.
See [PTX target compatibility][ptx-isa] and [Rust target selection][rust-nvptx].

## 6. Known build boundaries

Normal `cargo run` / `cargo run --release` do not automatically implement an
NVPTX-only profile switch. Cargo target tables do not match package Cargo features,
and build-script `cargo::rustc-env=RUSTFLAGS=...` does not add compiler flags.
Do not rename `panic-messages` and assume this supplies line information.

[cargo-buildstd-issue]: https://github.com/rust-lang/cargo/issues/10444
[cargo-config]: https://doc.rust-lang.org/cargo/reference/config.html#buildrustflags
[cargo-env]: https://doc.rust-lang.org/cargo/reference/environment-variables.html
[compute-capability]: https://developer.nvidia.com/cuda/gpus
[debug-levels]: https://doc.rust-lang.org/rustc/codegen-options/index.html#debuginfo
[nvidia-smi]: https://docs.nvidia.com/deploy/nvidia-smi/index.html
[ptx-isa]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#ptx-module-directives-target
[rust-nvptx]: https://doc.rust-lang.org/rustc/platform-support/nvptx64-nvidia-cuda.html
