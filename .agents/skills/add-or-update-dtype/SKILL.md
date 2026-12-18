---
name: add-or-update-dtype
description: >-
  Add or extend a Clumsy numeric datatype or registered precision width. Use for
  storage layout, scalar math, dtype serialization, Tensor dispatch, gradient
  precision or explicit native-kernel coverage of a new numeric representation.
---

# Add a datatype with explicit capabilities

Use the user-selected implementation checkout and its `AGENTS.md` for scope and
link resolution. Identify the representation and capabilities being added. Use
[datatypes](../../../docs/src/tensors/datatypes.md) for storage identity and
admission, or [precision contracts](../../../docs/src/tensors/precision-contracts.md)
when changing arithmetic, gradient or optimizer precision.
Separate storage identity, scalar arithmetic, compiled kernels and
differentiation; a descriptor alone does not supply the other capabilities.

## Map the representation and admission

| Concern | Owner |
| --- | --- |
| Descriptor, sealed scalar traits and arithmetic identity | [dtype.rs](../../../clumsy-compute/src/dtype.rs), `DType`, `Scalar`, `ArithmeticIdentity` |
| Parameterized representations | [big_integer.rs](../../../clumsy-compute/src/dtype/big_integer.rs), [big_decimal.rs](../../../clumsy-compute/src/dtype/big_decimal.rs), [float_expansion.rs](../../../clumsy-compute/src/dtype/float_expansion.rs) |
| Initialized, padding-free storage | [memory.rs](../../../clumsy-compute/src/memory.rs), `MemoryValue` |
| Optional packet compatibility | [simd/element.rs](../../../clumsy-compute/src/simd/element.rs), `VectorElement` |
| Descriptor wire format | [dtype macro](../../../clumsy-compute-macros/src/dtype.rs) |
| Tensor storage admission | [storage.rs](../../../clumsy-tensor/src/storage.rs), `TensorElement` |
| Runtime scalar registration and training precision | [capabilities.rs](../../../clumsy-tensor/src/capabilities.rs), `runtime_scalars!`, `DTypeCapabilities` |
| Exact literals and captured constants | [literal.rs](../../../clumsy-compute/src/dtype/literal.rs) |
| Compiled execution surface | Relevant [kernel family](../../../clumsy-kernels/) and [Tensor execution](../../../clumsy-tensor/src/execution/) |

## Implement only the supported surface

1. Define exact stored size, alignment, initialization and valid representations.
   Use checked size arithmetic. Do not add padding or stronger alignment merely
   to satisfy a convenient load instruction.
2. Keep `DType` non-exhaustive. Validate parameterized metadata and its
   `NonZeroU32` representation. `DType::ALL` contains representative families,
   not every possible numeric width.
3. Preserve existing wire names and the unit-name versus `{kind,meta}`
   serialization contract. Version or reject incompatible representations
   rather than silently reinterpreting stored values.
4. Implement required scalar arithmetic, conversions and exact literal handling.
   Keep wide values out of F64 staging when it would lose information.
5. Register the intended runtime scalar and inspect each affected family:
   unary/binary/ternary, data/cast, reduce, NN or another owner. Keep unsupported
   combinations explicit. Read gradient/optimizer defaults from
   `DTypeCapabilities` on `tensor.format()` for views or `DType` for dense
   declarations; a decoding dtype does not imply a writable parameter.
6. Select native operation/dtype exports explicitly and preserve the shared
   CPU/CUDA/HIP algorithms. Kernel names and argument layouts are an ABI:
   rebuild consumers when a stored representation changes.
7. Add derivative admission with [extend-autograd](../extend-autograd/SKILL.md)
   only for the supported modes and precision.

For decimal widths, follow
[adding a BigDecimal width](../../../docs/src/development/adding-bigdecimal-widths.md).
Coefficient, scale, operation context and working scratch have distinct widths.
Use the existing destination-writing and bounded scratch design.

The current `Literal` / primitive `ScalarConfig` codec uses `u64` bits and
does not support BigDecimal. Full-width native bound parameters do not supply
a decimal capture codec; implement that separately when the consumer needs it.

`clumsy-compute` always provides BigDecimal arithmetic. Decimal Tensor kernels
are host-only; the CUDA/HIP family catalogues export no decimal entries.
Keep shared algorithms and higher-level callers independent of export selection;
the native loader reports a missing kernel when requested.

## Check layout, numerics and boundaries

Start with descriptor and serialization checks:

```sh
cargo test --locked -p clumsy-compute --features serde \
  --test dtype --test dtype_derive
cargo test --locked -p clumsy-tensor --no-default-features --test dtype
```

For decimal work, inspect the existing
[width tests](../../../clumsy-tensor/tests/big_decimal_widths.rs),
[conversion tests](../../../clumsy-tensor/tests/big_decimal_conversion.rs) and
[higher-order tests](../../../clumsy-tensor/tests/big_decimal_higher_order.rs).
Use independent MPFR/Arb or exact references appropriate to the changed math;
do not derive expected values from the same implementation under test.

Verify size/alignment, invalid metadata, conversion endpoints, rounding and
serialization before native execution. Use
[build-and-verify](../build-and-verify/SKILL.md) to qualify selected images.
Report storage, arithmetic, transforms and backend support independently.
