# Dense GEMM backward

Scope: functional first-order gradients for the existing dense ALU/MMA GEMM modes
and their portable working-operand preparation. The current capability and
layout-routing limits are recorded on the [Tensor feature page](../docs/src/features/clumsy-tensor.md#matrix-products).

## Public behavior

- Ordinary matmul now accepts same-device dense F16, BF16, E4M3FN and E5M2, with the default Gemm policy.
- matmul_with supports tracked operands for F32, F64, TF32, F16/F32, F16/F16, BF16/F32, FP8/F32 and FP8/F16 modes.
- TF32 uses the regular matmul_with GEMM policy and its first-order adjoint; the separate RNA API and workers have been removed.
- Tracking no longer changes eligible configurable TF32 forward into full-F32 fallback.
- no_grad accepts tracked inputs without recording output history.

For Y=A@B, dA=G@transpose(B) and dB=transpose(A)@G, reduced over expanded batch axes.
The derivative uses the actual saved storage values. It does not separately differentiate input rounding, finite saturation or accumulator transitions.

| Primal / selected gradient | Product and reduction | Retained input gradient |
|---|---|---|
| F16/BF16/FP8/F32 with BF16 | F32 | BF16 |
| F16/BF16/FP8/F32 with F32 | F32 | F32 |
| Any supported dense primal with F64 | F64 | F64 |
| F64 with BF16/F32 | F64 | Selected dtype |

Dense leaf defaults are unchanged: F32 gradients for narrow/F32 values, F64 for F64 values. Use with_grad_dtype(BF16) to select BF16 on a dense leaf. Packed weights retain their existing BF16 default.
BF16 outputs retain BF16 output cotangents when every requested input selects
BF16. Other narrow/F32 outputs use F32 output cotangents; F64 outputs use F64.

Ordinary F32/F64 signatures with matching gradient dtypes keep existing higher-order backward, JVP and Taylor behavior. New narrow/configurable or alternate-cotangent signatures are first-order; unsupported graph derivatives reject explicitly.
The logical-product rule agrees with ATen's published bmm/matmul derivative convention, but the independently selected F32/F64 work policy is not a claim of bitwise PyTorch backward parity.
Primary reference: https://github.com/pytorch/pytorch/blob/main/tools/autograd/derivatives.yaml

## Boundaries

- Focused projection-layout gradient fixtures run on CPU, CUDA and HIP. This
  does not qualify every mode, layout or dynamic provider on every backend.
- Same-device narrow forward and its existing capture restriction remain the supported surface. Existing ordinary F32/F64 transfer behavior is preserved.
- Backward widens saved operands and creates full-precision intermediate gradients
  before the retained cast. Eligible native F32 contractions transpose before
  the required conversion to admit existing tiled entries. Smaller products,
  real batches, identity casts, F64 work and dynamic providers keep the existing
  order. This adds no conversion or full-tensor allocation; the preparation
  policy is owned by [backward.rs](../clumsy-tensor/src/nn/backward.rs).
- This completes the GEMM derivative boundary. Separate narrow elementwise operations, such as Linear's bias addition, retain their existing autograd admission rules.
- This does not add a packed optimizer, STE through quantization, higher-order narrow derivatives, or float-expansion GEMM.
