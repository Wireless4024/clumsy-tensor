# Compute diagnostics

These diagnostics remain Cargo example targets of `clumsy-compute`. Run the
commands from the workspace root; no optional Compute feature is required.

| Target | Purpose |
| --- | --- |
| [`check_cuda_oracle`](check_cuda_oracle.rs) | Compare portable narrow conversions against a TSV produced by [`narrow-cuda-oracle.cpp`](../narrow-cuda-oracle.cpp). The checker runs on CPU and requires the complete oracle file. |
| [`float_expansion_math`](float_expansion_math.rs) | Emit exact component encodings for [`float_expansion_mpfr.py`](../../clumsy-compute/tests/float_expansion_mpfr.py). |
| [`float_expansion_precision`](float_expansion_precision.rs) | Emit seeded arithmetic probes for [`check_float_expansion.py`](../../clumsy-compute/tests/check_float_expansion.py). |
| [`probe`](probe.rs) | Check a strided absolute-value mapping on CPU, or compile its standalone entry to PTX when invoked directly. |

```sh
cargo run --locked -p clumsy-compute --release --example check_cuda_oracle -- /path/to/oracle.tsv
cargo run --locked -p clumsy-compute --release --example float_expansion_math
cargo run --locked -p clumsy-compute --release --example float_expansion_precision
cargo run --locked -p clumsy-compute --example probe
```

The expansion emitters write their records to stdout. Their linked Python
checkers state the reference-library requirements and numerical limits.

The executable [`probe.rs`](probe.rs) is also a shell/Python/Rust program:

```sh
cargo build --release --locked -p xtask --target-dir target
CLUMSY_DEVICE_LOCK=wait tools/compute-probes/probe.rs
```

That command requests its explicit SM89/PTX8.8 policy from the prebuilt
[flag query](../../docs/src/kernels/build-configuration.md#device-compiler-flags),
retains its full-debug and final-strip diagnostic choices, writes
`target/nvptx-probe/probe.ptx`, and prints its absolute path with a `:1` line
suffix. It compiles device code without launching it. For operation authoring,
start with the
[shared algorithm and custom kernel examples](../../clumsy-compute/README.md#start-with-a-shared-algorithm).
