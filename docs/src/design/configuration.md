# Configuration and numerical policy

Different choices need to happen at different times:

| Mechanism | When it takes effect | Examples |
| --- | --- | --- |
| Cargo features | Compilation and dependency selection. | Backends, kernel-family and dtype selection, GGML codecs and bundled kernel images. |
| `clumsy_config_*` macros | Compilation of the consuming code. | Configured defaults, branch selection and numerical policy settings. |
| Runtime configuration | Application setup or the documented runtime consumer. | Device selection, placement and diagnostics. |

The `clumsy_config_*` surface is implemented by `clumsy-compute-macros` and
re-exported from Compute. It allows supported choices to change through
configuration without editing their Rust call sites. Compile-time configuration
is baked into the build; it is not a runtime settings service. Host dispatch
and separately built device artifacts must agree on the choices relevant to
their shared contract.

Storage dtype, arithmetic policy and derivative capability also remain
separate. A policy can choose an available numerical implementation without
changing how a value is stored. A configuration key cannot create a missing
kernel or higher-order rule.

The [datatype design](datatypes.md) explains storage descriptors and encoded
values. [Compilation and dispatch](compilation.md) covers the permanent nightly
requirement, const-specialized kernels and export-owned launch policies.

Start with [build-time configuration](../kernels/build-configuration.md),
[arithmetic policy](../kernels/arithmetic-policy.md) and the
[environment reference](../getting-started/environment.md). The
[configuration implementation](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute-macros/src/build_config.rs)
shows where selection happens.

[All design chapters](index.md).
