#![cfg(feature = "ggml")]
use clumsy_compute::{
    F16,
    encoding::{
        Q5_K,
        Q8_0,
        codec::{
            DecodeArgs,
            DecodeKernel,
        },
    },
};
use clumsy_kernels_ggml::block_codec::Codecs;

#[test]
fn ggml_registration_binds_decode_only_and_roundtrip_formats() {
    assert_eq!(
        <F16 as DecodeKernel<Q5_K, Codecs>>::DECODE.name(),
        "clumsy_dequantize_q5_k_f16"
    );
    let kernel = <f32 as DecodeKernel<Q8_0, Codecs>>::DECODE;
    assert_eq!(kernel.name(), "clumsy_dequantize_q8_0_f32");
    let block = Q8_0 {
        scale: F16::from_f32(0.5),
        codes: [6; 32],
    };
    let mut output = [0.; 32];
    // Read one complete block and write its 32 decoded values, without a view.
    unsafe { kernel.dispatch(DecodeArgs::new((&raw const block).cast(), output.as_mut_ptr(), 0, 32)) };
    assert_eq!(output, [3.; 32]);
}
