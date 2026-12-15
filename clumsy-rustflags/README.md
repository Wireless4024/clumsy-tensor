# clumsy-rustflags

Target facts of a GPU device compilation, read from its rustflags the way rustc
reads them. The crate is `no_std`, allocation-free and has no dependencies, so a
build script can take it as a `[build-dependencies]` entry at no cost.

A device build script and every crate it configures must agree on the processor,
wave size and PTX level the kernels are compiled for. Rust does not expose most of
those facts as `cfg`s, so the build script reads `CARGO_ENCODED_RUSTFLAGS`.
`CodegenFlags` is the one tokenizer for that text:

- it accepts every spelling rustc accepts: `-C name=value`, `-Cname=value`,
  `--codegen name=value` and `--codegen=name=value`, with `_` in a name read as `-`;
- a repeated option takes its last value, as in rustc, so a per-target environment
  list appended to a configured block selects the processor;
- target features apply in flag order.

```rust
// build.rs of a kernel crate
println!("cargo::rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");
let encoded = std::env::var("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default();
let flags = clumsy_rustflags::CodegenFlags::from_encoded(&encoded);
match std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
    Ok("nvptx64") => {
        // Fails with the cause when no `sm_*` processor is selected.
        let sm = flags.nvptx_cpu().unwrap_or_else(|error| panic!("{error}"));
        println!("cargo::warning=compiling for {sm}");
    }
    Ok("amdgpu") => {
        let gfx = flags.amdgpu_cpu().expect("an explicit gfx target-cpu");
        let wave64 = flags.amdgpu_wave64();
        println!("cargo::warning=compiling for gfx{gfx}, wave64 {wave64:?}");
    }
    _ => {}
}
```

| Query | Answer |
| --- | --- |
| `options()`, `option(name)` | Every codegen option in flag order; the last value of one option |
| `target_cpu()` | The processor rustc compiles for, if the flags name one |
| `target_features()`, `target_feature(name)` | `+`/`-` entries in flag order; the last state of one feature |
| `nvptx_cpu()` | The explicit `sm_*` processor, or `MissingNvptxCpu` with the reason |
| `ptx_level()` | The highest PTX level the flags leave enabled, as rustc spells it (`88` is PTX 8.8) |
| `amdgpu_cpu()`, `amdgpu_wave64()` | The `gfx` processor name; the wave size when the flags leave exactly one width enabled |
| `linker_plugin_lto()` | Whether the link runs LTO through the linker plugin: off when the option is absent or its last value is `n`, `no`, `off` or `false` |

Source: [src/lib.rs](src/lib.rs).

## Target profiles

[`TargetProfile`](src/profile.rs) keeps processor identity, explicit PTX/wave
selection, effective feature overrides and rustc's cfg inventory separate.
`Sm { number, suffix }` preserves architecture (`a`) and family (`f`) suffixes;
neither is ordered by the numeric SM. `Gfx` retains names such as `gfx90a`.
An absent or unknown target acquires no instruction support from its spelling.

```rust
use clumsy_rustflags::{Codegen, Ptx, TargetProfile};
let target = TargetProfile::cuda("sm_89".parse().unwrap(), Ptx(88));
let encoded = target.rustflags(&Codegen::Cuda {
    panic: "immediate-abort",
    debug_assertions: false,
    debuginfo: Some("0"),
    strip: Some("debuginfo"),
    installed_core: false,
    ptx_features: None,
}).to_string();
let argv: Vec<_> = encoded.split('\x1f').collect();
assert_eq!(target.slug().to_string(), "sm_89");
assert!(argv.contains(&"target-cpu=sm_89"));
```

The serializer and cfg emitter implement `Display`; allocation belongs to the
host caller. `from_rustflags(arch, encoded, cfg_features, spirv)` uses the shared
tokenizer and never supplies a default processor. A device build script validates
the facts its backend requires, then prints `profile.emit_cfgs()` to register
the supported PTX minima and emit those explicitly enabled by its flags.
`profile.capabilities()` reads the unchanged instruction table. A newly chosen
CUDA profile has no compiler cfg inventory, so it cannot itself prove native
instruction availability; read the facts back from the actual compilation.

The emitter also names execution predicates: `clumsy_host` excludes CUDA, HIP
and the SPIR-V donor; `clumsy_device` is its complement. `clumsy_cuda` and
`clumsy_hip` name backend identity, without promising an instruction.
`clumsy_wide_packets` preserves the separate availability of 32/64-byte packet
implementations: it excludes CUDA/HIP and includes the SPIR-V donor.

`Codegen` preserves explicit compiler policy. Installed-core CUDA uses `abort`
and the target-cpu ABI allowance; standalone CUDA rebuilds core and can use
`immediate-abort`. HIP resolves an automatic wave using its common prefix,
then appends `Wave::rustflags()` so Rust, the native extent and bitcode LTO share
one ABI. The emitter changes neither debug-assertion policy nor numerical policy.

`HipLink` owns the optional linker suffix separately, so automatic-wave probes
use the prefix without a linker suffix and complete images append the
LTO/descriptor policy after the resolved wave. Package plugin paths and passes are caller-owned extras.

The author tools expose this serializer without building an image:

```sh
cargo build --release --locked -p xtask --target-dir target
target/release/xtask rustflags cuda --sm 89 --ptx 8.8 --core installed
target/release/xtask rustflags hip --gpu gfx1201 --wave 32 --format encoded
```

JSON argv is the default; encoded output uses U+001F with no trailing newline.
The installed artifact CLI has the same `rustflags` command. See
[device compiler flags](../docs/src/kernels/build-configuration.md#device-compiler-flags)
for explicit core/wave choices and the test that keeps Cargo's target blocks in
sync. Neither query discovers hardware, invokes a compiler or chooses a plugin.

## Compile-time capabilities

[`capabilities`](src/capabilities.rs) holds the instruction eligibility table.
`TargetCapabilities` takes the target architecture, effective codegen flags and
rustc's actual cfg feature inventory separately:

```rust
use clumsy_rustflags::{CodegenFlags, capabilities::{CudaCapability, TargetCapabilities}};
let flags = CodegenFlags::from_encoded("-Ctarget-cpu=sm_89\x1f-Ctarget-feature=+ptx84");
let target = TargetCapabilities::new("nvptx64", flags, "sm_70,sm_75,sm_80,sm_89");
assert!(target.cuda(CudaCapability::MmaM16N8K32Fp8F32));
assert!(!target.cuda(CudaCapability::MmaM16N8K32Fp8F16));
```

CUDA eligibility follows the cfg features that rustc exposed, not numeric SM
comparisons. A processor name alone grants no instruction. `CudaGate` renders
the same declaration predicates used by the NVVM generator; those declarations
can require additional PTX checks at their callers. The registered
`clumsy_min_ptx` range is `PTX_LEVELS`.

AMD facts preserve reviewed processor encodings and explicit feature overrides.
`AmdCapabilities` separates half arithmetic, OCP FP8 conversion, gfx12 wave32
WMMA and the typed `Bf16MatrixAbi`. Unknown and generic processors remain
portable even with forced enabling features. FNUZ conversion instructions do
not imply OCP eligibility, and integer WMMA operand width comes from the
intrinsic build script's assembler probe.

The intrinsic build script consumes the AMD facts and `CudaGate`.
`TargetProfile::emit_cfgs` registers and emits the table's `clumsy_cuda_cap`
values, such as `"fp4_conversion"` and `"ocp_fp8_conversion"`, from the actual
compilation inputs. `clumsy_half_arithmetic` includes the CPU and AMD rules;
`clumsy_ocp_fp8_conversion` includes CUDA and AMD OCP conversion eligibility.
Compute's public capability constants consume those emitted facts.
`clumsy_nvvm_sm89` exposes declaration/override visibility alone: it has no
backend or PTX test and must not be used to infer FP8 conversion support.
The table chooses no numerical policy. The
[intrinsic guide](../clumsy-gpu-intrinsics/README.md) describes the generated
ABI constants and operand contracts.

## Image compile facts

`image::ImageManifest` is the allocation-free wire record used by
`clumsy_compute::device_runtime!`. Its constant encoder emits an explicitly
versioned byte array with little-endian lengths and bounded text fields, rather
than exposing Rust struct layout. The decoder rejects unsupported versions,
invalid tags, inconsistent lengths and truncated text. Borrowed text can be
mapped to owned strings once for a host cache.

The record keeps the full compiler CPU spelling, an explicit PTX level for CUDA,
the compiler wave, rustc's target-feature cfg inventory, compute features and
optional package selections. Unrecorded selections differ from a recorded empty
selection. Family capabilities distinguish software, direct matrix instructions
and an F32 instruction with conversion back to F16 at each atom boundary, and
retain both AMD integer-MMQ operand encodings. Capabilities describe implemented
instructions; actual executable entries still determine availability. The
manifest and build receipts are configuration evidence, not source-freshness
evidence. Source: [src/image.rs](src/image.rs).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
