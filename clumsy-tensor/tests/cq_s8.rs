//! CQ tags are rejected while parsing Tensor archive metadata, not when reading the payload.
use clumsy_kernels::nn::quantized::QuantizedMatmulKernel;
use clumsy_tensor::{
    DType,
    QuantizedFormat,
};

#[test]
fn retired_cq_is_not_a_tensor_format() {
    assert!(serde_json::from_str::<QuantizedFormat>(r#""cq.q8s8.g8.v2""#).is_err());
    for format in [QuantizedFormat::ScaledF8E4M3FN, QuantizedFormat::ScaledF8E5M2] {
        assert!(format.supports_encode() && format.supports_decode(DType::F32));
        assert!(<f32 as QuantizedMatmulKernel>::kernels(format, DType::BF16).is_some());
    }
}
