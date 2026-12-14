use clumsy_tensor::{
    DType,
    QuantizedFormat,
    QuantizedType,
};

#[test]
fn catalog_decoders_report_build_gates_without_grid_dimensions() {
    for descriptor in QuantizedFormat::ALL {
        let enabled = !descriptor.is_ggml() || cfg!(feature = "ggml");
        for dtype in [DType::F32, DType::F16, DType::BF16, DType::F64, DType::I8] {
            let available = QuantizedType::has_descriptor_decoder(descriptor, dtype);
            assert_eq!(available, enabled && descriptor.supports_decode(dtype));
            if let Some(format) = descriptor.fixed_format() {
                assert_eq!(available, QuantizedType::has_decoder(format, dtype));
            }
        }
        if descriptor.grid_policy().is_some() {
            assert!(descriptor.fixed_format().is_none());
            assert!(QuantizedType::has_descriptor_decoder(descriptor, DType::BF16));
        }
    }
}
