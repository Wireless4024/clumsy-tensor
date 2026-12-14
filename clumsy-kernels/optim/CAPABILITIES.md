# Optimizer entry capabilities

Generated from the typed entry descriptors and their parameter fields by
`src/capabilities.rs`. Check with:

```sh
cargo test --locked -p clumsy-kernels-optim --features std --lib capabilities::document_is_current
```

To regenerate after an intentional declaration change, prefix that command with
`CLUMSY_UPDATE_CAPABILITIES=1`.

The declared ragged matrix is the supported rule. Configuration types do not
imply device entries: F64/BigDecimal optimizer configuration and SGD configuration
do not add exports. These are raw entry signatures; Tensor endpoints, packet
admission and installed device images can impose further restrictions.

Dense AdamW uses F32 gradients and moments. For both BNB8 parameter entries,
`gradient_bf16=0` selects an F32 gradient and `gradient_bf16=1` selects BF16;
the erased U8 gradient handle is not an U8 numeric gradient. BNB8 moments are
U8 codes with F32 scales, and `use_master` selects optional F32 master parameters.
The Nesterov coefficient flag selects a recurrence within these same entries.
See the [argument packet](src/arguments.rs) and [BNB8 contract](src/bnb8.rs).

Declared entries: 3.

| Entry | Parameter storage |
| --- | --- |
| `clumsy_adamw_bnb8_bf16` | BF16 |
| `clumsy_adamw_bnb8_f32` | F32 |
| `clumsy_adamw_f32` | F32 |
