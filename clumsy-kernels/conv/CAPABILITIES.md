# Convolution entry capabilities

Generated from the export macros and their typed argument packets by
`src/capabilities.rs`. Check with:

```sh
cargo test --locked -p clumsy-kernels-conv --features std --lib capabilities::document_is_current
```

To regenerate after an intentional declaration change, prefix that command with
`CLUMSY_UPDATE_CAPABILITIES=1`.

The declared ragged matrix is the supported rule. There is no implied product
of operations and dtypes, and a forward entry does not imply an adjoint. These
are raw entry signatures: Tensor endpoints, packet admission and installed
device images can impose further restrictions. Decimal entries are CPU only.

`T` is the value storage type for single-parameter packets. The tracked maximum
also writes a U8 winner per window. In `PoolBackwardArgs<T, S>`, `T` stores the
gradient or tangent and `S` stores the input values or saved U8 offsets.
In `ResizeBackwardArgs<T>` `T` stores incoming and outgoing gradients. In
`ConvBackwardArgs<T, G, O>`, `T` stores source/weights, `G` the incoming gradient,
and `O` the resulting gradient. In `BicubicArgs<T, C>`, `T` stores source/output
and `C` stores coefficients. Dtype parameters below follow that order.

Declared entries: 119.

| Entry | Packet | Dtype parameters |
| --- | --- | --- |
| `clumsy_avg_pool2d_backward_f32` | `PoolBackwardArgs<T, S>` | F32, F32 |
| `clumsy_avg_pool2d_backward_f64` | `PoolBackwardArgs<T, S>` | F64, F64 |
| `clumsy_avg_pool2d_bf16` | `Pool2dArgs<T>` | BF16 |
| `clumsy_avg_pool2d_f16` | `Pool2dArgs<T>` | F16 |
| `clumsy_avg_pool2d_f32` | `Pool2dArgs<T>` | F32 |
| `clumsy_avg_pool2d_f64` | `Pool2dArgs<T>` | F64 |
| `clumsy_avg_pool2d_i64` | `Pool2dArgs<T>` | I64 |
| `clumsy_avg_pool2d_u16` | `Pool2dArgs<T>` | U16 |
| `clumsy_avg_pool2d_u32` | `Pool2dArgs<T>` | U32 |
| `clumsy_avg_pool2d_u8` | `Pool2dArgs<T>` | U8 |
| `clumsy_bilinear2d_backward_f32` | `ResizeBackwardArgs<T>` | F32 |
| `clumsy_bilinear2d_backward_f64` | `ResizeBackwardArgs<T>` | F64 |
| `clumsy_col2im_bf16` | `ColumnsArgs<T>` | BF16 |
| `clumsy_col2im_f16` | `ColumnsArgs<T>` | F16 |
| `clumsy_col2im_f32` | `ColumnsArgs<T>` | F32 |
| `clumsy_col2im_f64` | `ColumnsArgs<T>` | F64 |
| `clumsy_col2im_i64` | `ColumnsArgs<T>` | I64 |
| `clumsy_col2im_u16` | `ColumnsArgs<T>` | U16 |
| `clumsy_col2im_u32` | `ColumnsArgs<T>` | U32 |
| `clumsy_col2im_u8` | `ColumnsArgs<T>` | U8 |
| `clumsy_conv1d_bf16` | `Conv1dArgs<T>` | BF16 |
| `clumsy_conv1d_decimal128` | `Conv1dArgs<T>` | BigDecimal { limbs: 3 } |
| `clumsy_conv1d_decimal512` | `Conv1dArgs<T>` | BigDecimal { limbs: 15 } |
| `clumsy_conv1d_f16` | `Conv1dArgs<T>` | F16 |
| `clumsy_conv1d_f32` | `Conv1dArgs<T>` | F32 |
| `clumsy_conv1d_f64` | `Conv1dArgs<T>` | F64 |
| `clumsy_conv1d_i64` | `Conv1dArgs<T>` | I64 |
| `clumsy_conv1d_u16` | `Conv1dArgs<T>` | U16 |
| `clumsy_conv1d_u32` | `Conv1dArgs<T>` | U32 |
| `clumsy_conv1d_u8` | `Conv1dArgs<T>` | U8 |
| `clumsy_conv2d_bf16` | `Conv2dArgs<T>` | BF16 |
| `clumsy_conv2d_f16` | `Conv2dArgs<T>` | F16 |
| `clumsy_conv2d_f32` | `Conv2dArgs<T>` | F32 |
| `clumsy_conv2d_f64` | `Conv2dArgs<T>` | F64 |
| `clumsy_conv2d_i64` | `Conv2dArgs<T>` | I64 |
| `clumsy_conv2d_u16` | `Conv2dArgs<T>` | U16 |
| `clumsy_conv2d_u32` | `Conv2dArgs<T>` | U32 |
| `clumsy_conv2d_u8` | `Conv2dArgs<T>` | U8 |
| `clumsy_conv_input_backward_bf16` | `ConvBackwardArgs<T, G, O>` | BF16, BF16, BF16 |
| `clumsy_conv_input_backward_bf16_f32` | `ConvBackwardArgs<T, G, O>` | BF16, F32, F32 |
| `clumsy_conv_input_backward_bf16_f32_bf16` | `ConvBackwardArgs<T, G, O>` | BF16, F32, BF16 |
| `clumsy_conv_input_backward_decimal128` | `ConvBackwardArgs<T, G, O>` | BigDecimal { limbs: 3 }, BigDecimal { limbs: 3 }, BigDecimal { limbs: 3 } |
| `clumsy_conv_input_backward_decimal512` | `ConvBackwardArgs<T, G, O>` | BigDecimal { limbs: 15 }, BigDecimal { limbs: 15 }, BigDecimal { limbs: 15 } |
| `clumsy_conv_input_backward_f16_f32` | `ConvBackwardArgs<T, G, O>` | F16, F32, F32 |
| `clumsy_conv_input_backward_f32` | `ConvBackwardArgs<T, G, O>` | F32, F32, F32 |
| `clumsy_conv_input_backward_f64` | `ConvBackwardArgs<T, G, O>` | F64, F64, F64 |
| `clumsy_conv_transpose1d_bf16` | `ConvTranspose1dArgs<T>` | BF16 |
| `clumsy_conv_transpose1d_f16` | `ConvTranspose1dArgs<T>` | F16 |
| `clumsy_conv_transpose1d_f32` | `ConvTranspose1dArgs<T>` | F32 |
| `clumsy_conv_transpose1d_f64` | `ConvTranspose1dArgs<T>` | F64 |
| `clumsy_conv_transpose1d_i64` | `ConvTranspose1dArgs<T>` | I64 |
| `clumsy_conv_transpose1d_u16` | `ConvTranspose1dArgs<T>` | U16 |
| `clumsy_conv_transpose1d_u32` | `ConvTranspose1dArgs<T>` | U32 |
| `clumsy_conv_transpose1d_u8` | `ConvTranspose1dArgs<T>` | U8 |
| `clumsy_conv_transpose2d_bf16` | `ConvTranspose2dArgs<T>` | BF16 |
| `clumsy_conv_transpose2d_f16` | `ConvTranspose2dArgs<T>` | F16 |
| `clumsy_conv_transpose2d_f32` | `ConvTranspose2dArgs<T>` | F32 |
| `clumsy_conv_transpose2d_f64` | `ConvTranspose2dArgs<T>` | F64 |
| `clumsy_conv_transpose2d_i64` | `ConvTranspose2dArgs<T>` | I64 |
| `clumsy_conv_transpose2d_u16` | `ConvTranspose2dArgs<T>` | U16 |
| `clumsy_conv_transpose2d_u32` | `ConvTranspose2dArgs<T>` | U32 |
| `clumsy_conv_transpose2d_u8` | `ConvTranspose2dArgs<T>` | U8 |
| `clumsy_conv_weight_backward_bf16` | `ConvBackwardArgs<T, G, O>` | BF16, BF16, BF16 |
| `clumsy_conv_weight_backward_bf16_f32` | `ConvBackwardArgs<T, G, O>` | BF16, F32, F32 |
| `clumsy_conv_weight_backward_bf16_f32_bf16` | `ConvBackwardArgs<T, G, O>` | BF16, F32, BF16 |
| `clumsy_conv_weight_backward_decimal128` | `ConvBackwardArgs<T, G, O>` | BigDecimal { limbs: 3 }, BigDecimal { limbs: 3 }, BigDecimal { limbs: 3 } |
| `clumsy_conv_weight_backward_decimal512` | `ConvBackwardArgs<T, G, O>` | BigDecimal { limbs: 15 }, BigDecimal { limbs: 15 }, BigDecimal { limbs: 15 } |
| `clumsy_conv_weight_backward_f16_f32` | `ConvBackwardArgs<T, G, O>` | F16, F32, F32 |
| `clumsy_conv_weight_backward_f32` | `ConvBackwardArgs<T, G, O>` | F32, F32, F32 |
| `clumsy_conv_weight_backward_f64` | `ConvBackwardArgs<T, G, O>` | F64, F64, F64 |
| `clumsy_im2col_bf16` | `ColumnsArgs<T>` | BF16 |
| `clumsy_im2col_f16` | `ColumnsArgs<T>` | F16 |
| `clumsy_im2col_f32` | `ColumnsArgs<T>` | F32 |
| `clumsy_im2col_f64` | `ColumnsArgs<T>` | F64 |
| `clumsy_im2col_i64` | `ColumnsArgs<T>` | I64 |
| `clumsy_im2col_u16` | `ColumnsArgs<T>` | U16 |
| `clumsy_im2col_u32` | `ColumnsArgs<T>` | U32 |
| `clumsy_im2col_u8` | `ColumnsArgs<T>` | U8 |
| `clumsy_max_pool2d_backward_bf16` | `PoolBackwardArgs<T, S>` | BF16, BF16 |
| `clumsy_max_pool2d_backward_bf16_f32` | `PoolBackwardArgs<T, S>` | F32, BF16 |
| `clumsy_max_pool2d_backward_f16_f32` | `PoolBackwardArgs<T, S>` | F32, F16 |
| `clumsy_max_pool2d_backward_f32` | `PoolBackwardArgs<T, S>` | F32, F32 |
| `clumsy_max_pool2d_backward_f64` | `PoolBackwardArgs<T, S>` | F64, F64 |
| `clumsy_max_pool2d_bf16` | `Pool2dArgs<T>` | BF16 |
| `clumsy_max_pool2d_f16` | `Pool2dArgs<T>` | F16 |
| `clumsy_max_pool2d_f32` | `Pool2dArgs<T>` | F32 |
| `clumsy_max_pool2d_f64` | `Pool2dArgs<T>` | F64 |
| `clumsy_max_pool2d_i64` | `Pool2dArgs<T>` | I64 |
| `clumsy_max_pool2d_saved_backward_bf16` | `PoolBackwardArgs<T, S>` | BF16, U8 |
| `clumsy_max_pool2d_saved_backward_f32` | `PoolBackwardArgs<T, S>` | F32, U8 |
| `clumsy_max_pool2d_saved_backward_f64` | `PoolBackwardArgs<T, S>` | F64, U8 |
| `clumsy_max_pool2d_tangent_f32` | `PoolBackwardArgs<T, S>` | F32, F32 |
| `clumsy_max_pool2d_tangent_f64` | `PoolBackwardArgs<T, S>` | F64, F64 |
| `clumsy_max_pool2d_u16` | `Pool2dArgs<T>` | U16 |
| `clumsy_max_pool2d_u32` | `Pool2dArgs<T>` | U32 |
| `clumsy_max_pool2d_u8` | `Pool2dArgs<T>` | U8 |
| `clumsy_max_pool2d_with_winners_bf16` | `Pool2dArgs<T>` | BF16 |
| `clumsy_max_pool2d_with_winners_f16` | `Pool2dArgs<T>` | F16 |
| `clumsy_max_pool2d_with_winners_f32` | `Pool2dArgs<T>` | F32 |
| `clumsy_max_pool2d_with_winners_f64` | `Pool2dArgs<T>` | F64 |
| `clumsy_nearest2d_backward_f32` | `ResizeBackwardArgs<T>` | F32 |
| `clumsy_nearest2d_backward_f64` | `ResizeBackwardArgs<T>` | F64 |
| `clumsy_resize_bicubic_axis_f32` | `BicubicArgs<T, C>` | F32, F32 |
| `clumsy_resize_bicubic_axis_f64` | `BicubicArgs<T, C>` | F64, F64 |
| `clumsy_resize_bicubic_axis_u8` | `BicubicArgs<T, C>` | U8, I16 |
| `clumsy_upsample_bilinear2d_bf16` | `Resize2dArgs<T>` | BF16 |
| `clumsy_upsample_bilinear2d_f16` | `Resize2dArgs<T>` | F16 |
| `clumsy_upsample_bilinear2d_f32` | `Resize2dArgs<T>` | F32 |
| `clumsy_upsample_bilinear2d_f64` | `Resize2dArgs<T>` | F64 |
| `clumsy_upsample_bilinear2d_u32` | `Resize2dArgs<T>` | U32 |
| `clumsy_upsample_bilinear2d_u8` | `Resize2dArgs<T>` | U8 |
| `clumsy_upsample_nearest2d_bf16` | `Resize2dArgs<T>` | BF16 |
| `clumsy_upsample_nearest2d_f16` | `Resize2dArgs<T>` | F16 |
| `clumsy_upsample_nearest2d_f32` | `Resize2dArgs<T>` | F32 |
| `clumsy_upsample_nearest2d_f64` | `Resize2dArgs<T>` | F64 |
| `clumsy_upsample_nearest2d_i64` | `Resize2dArgs<T>` | I64 |
| `clumsy_upsample_nearest2d_u16` | `Resize2dArgs<T>` | U16 |
| `clumsy_upsample_nearest2d_u32` | `Resize2dArgs<T>` | U32 |
| `clumsy_upsample_nearest2d_u8` | `Resize2dArgs<T>` | U8 |
