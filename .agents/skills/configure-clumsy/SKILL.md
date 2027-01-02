---
name: configure-clumsy
description: >-
  Configure Clumsy's existing math, layout and kernel-selection consumers without
  editing implementation code. Use for clumsy-config, CLUMSY_CONFIG JSON5 files,
  CLUMSY_CONFIG_SET overrides, configuration catalogs or build/runtime scope.
---

# Configure an existing consumer

Use the user-selected implementation checkout and its `AGENTS.md` for scope and
link resolution. Identify the existing consumer and whether the setting is baked
at build time or read at runtime. Use
[build-time configuration](../../../docs/src/kernels/build-configuration.md) and
[the compute configuration examples](../../../clumsy-compute/README.md) for
macro-backed settings, or [environment variables](../../../docs/src/getting-started/environment.md)
for runtime/application controls. The build-time mechanism is implemented by
`clumsy-compute-macros` and re-exported by `clumsy-compute`; find the consumer
before adding implementation code.

## Choose the right control surface

| Need | Surface |
| --- | --- |
| Baked math or implementation policy | `CLUMSY_CONFIG` / `CLUMSY_CONFIG_SET` |
| Inventory of expanded configuration consumers | `CLUMSY_CONFIG_GENERATE` and `export-config.py` |
| Which native operation/dtype entries are built | Cargo features and selected image build commands |
| Execution owner, placement or application behavior | Runtime/application `CLUMSY_*` variables documented at their owner |
| Select external native images | Runtime `CLUMSY_KERNEL_IMAGES` |
| A per-call policy or precision argument | The specific operation's public API |

Configuration is baked during compilation. Changing the environment when
starting an existing executable does not change its numerical implementation.
Build affected host code and native artifacts with matching settings.
Use [build-and-verify](../build-and-verify/SKILL.md) for artifact scope.

## Resolve a setting from its actual consumer

1. Find the macro invocation and record its key, allowed values, ordered
   fallback paths and source default. Use
   [trace-compute-operation](../trace-compute-operation/SKILL.md) to locate an
   operation owner when needed.
2. Inspect existing file and inline overrides before changing one setting.
   `CLUMSY_CONFIG` selects an absolute JSON5/JSON path. An unset variable uses
   source defaults; neighboring files are not discovered automatically.
3. Use `CLUMSY_CONFIG_SET='dotted.path=value,...'` for a scoped experiment.
   Inline assignments override matching nested file paths.
   Values are scalars, cannot contain commas, and enum choices are case-sensitive
   strings. Duplicate/malformed paths are errors.
4. Read the consumer's first present, non-null value. Missing/null continues to
   its next declared path; an invalid selected value or non-object prefix is an
   error. JSON nesting alone does not create inheritance.
5. Rebuild the affected scope and verify that consumer's selected value and
   behavior. Unknown or unused keys can be silently accepted; a successful
   compile alone does not prove the requested key was used.

`Off` and `On` are selections where declared, not booleans.
A reserved `#[default] Default` arm handles absent/null configuration;
`"Default"` is not automatically an allowed setting.
For a reusable file, preserve nested JSON structure: a literal key containing
dots is different from nested objects. Follow the existing Cargo
`[env]` example for an explicitly selected project-relative file.

## Start with a real setting

| Key | Meaning and owner |
| --- | --- |
| `clumsy.math.policy` | `Full` / `Approx` default operation policy in [ops.rs](../../../clumsy-compute/src/ops.rs) |
| `clumsy.math.sqrt.policy` | Operation-specific policy with declared fallback in [ops/sqrt.rs](../../../clumsy-compute/src/ops/sqrt.rs) |
| `clumsy.numerical.policy` | `Pytorch` / `Accuracy` / `Fast` algorithm selection; distinct from Full/Approx |
| `clumsy.gemm.bf16.odd_bt` | `Off` / `On` for [odd-pitch BT staging](../../../docs/src/kernels/build-configuration.md#odd-column-pitches-in-bf16-split-k) in `Fast` BF16 split K; rebuild host and NN image |
| `clumsy.layout.inline_rank` | Inline metadata capacity in [dynamic.rs](../../../clumsy-compute/src/dynamic.rs), not maximum Tensor rank |
| `clumsy.transfer.cache_mib` | Retained host MiB per CUDA/HIP owner in [staging.rs](../../../clumsy-tensor/src/device/staging.rs); [rebuild the host](../../../docs/src/kernels/build-configuration.md#ordinary-gpu-transfer-cache) |
| `clumsy.vulkan.dispatches_per_submission` | [Native Vulkan batch limit](../../../docs/src/kernels/build-configuration.md#vulkan-submission-batches) for ordinary `run()` dispatches in [native.rs](../../../clumsy-wgpu-backend/src/device/native.rs); `0` selects driver defaults, rebuild the host only |

To check that a build accepts a setting:

```sh
CLUMSY_CONFIG_SET='clumsy.fp16.fma.policy=Approx' \
  cargo check --locked -p clumsy-compute
```

An Approx selection only uses an approximate leaf where implemented. Explicit
API flags, vendor-library features and `strict-math` have their own documented
precedence.

## Generate a catalog only when useful

Use a fresh directory for one package/features/target scope:

```sh
mkdir -p target
config_catalog=$(mktemp -d "$PWD/target/clumsy-config.XXXXXX")
CLUMSY_CONFIG_GENERATE="$config_catalog" \
  cargo check --locked -j 2 -p clumsy-compute --features alloc
```

After that build succeeds:

```sh
python3 clumsy-compute-macros/export-config.py "$config_catalog" \
  --scope 'clumsy-compute; features=alloc; host target; successful build' \
  --csv "$config_catalog/settings.csv" \
  --template "$config_catalog/settings.example.json5"
```

Catalogs describe only expanded consumers' source defaults, choices and
fallbacks, not effective overrides. Failed builds leave partial catalogs.
The template comments out settings; it activates nothing unchanged.
Export destinations must be new. Deleting fragments without changing the build
inputs does not force Cargo to expand them again.

Trace the mechanism through [build.rs](../../../clumsy-compute-macros/build.rs),
[build_config.rs](../../../clumsy-compute-macros/src/build_config.rs) and
[export-config.py](../../../clumsy-compute-macros/export-config.py).
The [configuration fixture](../../../clumsy-compute/tests/check_build_config.py)
performs multiple builds; reserve it for changes to the mechanism.
Report the selected consumer, configuration source/precedence, rebuilt scope
and behavioral evidence. Measure a performance claim separately.
