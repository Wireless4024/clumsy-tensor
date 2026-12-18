# Clumsy's Transformer Kernels

`clumsy-kernels-transformer` is the `no_std` leaf for transformer-specific
kernel entry points, typed arguments, launch plans and checked preparation.
It depends on `clumsy-compute`, not on model construction or a host GPU runtime.
The library has `rlib` and `cdylib` outputs, matching the existing kernel families.
Host checks of the `cdylib` require `std`; the device build remains `no_std`:

```sh
cargo check --release -p clumsy-kernels-transformer --features std --offline --locked
```

Building this crate needs nightly Rust; the [installation guide](../../docs/src/getting-started/installation.md#rust-toolchain)
names the tested toolchain.

[`delta_conv`](src/delta_conv.rs) computes the four-tap causal convolution
and the next BF16 history directly from token-major projections, without
materializing a channel-major prompt. [`delta_qkv`](src/delta_qkv.rs)
applies SiLU while splitting these rows and expanding query and key groups.
[`delta_gates`](src/delta_gates.rs) prepares the decay and update gates together.
[`gated_delta`](src/gated_delta.rs) updates a single token's F32 recurrent state
and returns its readout. The convolution and state update also accept
[paired rows](../../clumsy-transformer/src/gated_delta/slots.rs) for one-token replay:
the decoder selects the input row, and each kernel writes the other row.
[`delta_norm`](src/delta_norm.rs) normalizes token-major BF16 queries or keys
into head-major F32 rows and provides gated RMS normalization for BF16 output
heads. Select `kernel-transformer` for the
built-in image, or build a standalone image with `--family transformer`:

```sh
cargo xtask cuda --family transformer --sm 89 --ptx 8.8 --release
```

Architecture-specific models and request state belong in
[`clumsy-transformer`](../../clumsy-transformer/README.md).
