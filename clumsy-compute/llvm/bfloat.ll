; Rust stores BF16 as u16. Carry the bits in i64 at the C ABI boundary
; to avoid target-specific integer extension attributes.
define hidden float @clumsy_bf16_to_f32(i64 %raw) alwaysinline {
  %bits = trunc i64 %raw to i16
  %value = bitcast i16 %bits to bfloat
  %wide = fpext bfloat %value to float
  ret float %wide
}

define hidden i64 @clumsy_f32_to_bf16(float %value) alwaysinline {
  %narrow = fptrunc float %value to bfloat
  %bits = bitcast bfloat %narrow to i16
  %raw = zext i16 %bits to i64
  ret i64 %raw
}

define hidden i64 @clumsy_f64_to_bf16(double %value) alwaysinline {
  %narrow = fptrunc double %value to bfloat
  %bits = bitcast bfloat %narrow to i16
  %raw = zext i16 %bits to i64
  ret i64 %raw
}
