//! Header-aware generic encode/decode arguments, without registering a new
//! public quantized format. The mock Block's 36-byte header binds the LUT;
//! both payload blocks and indexed decoding must leave that header intact.
use clumsy_compute::encoding::codec::{
    self as block_codec,
    DecodeArgs,
    EncodeArgs,
};
use clumsy_compute::{
    F16,
    encoding::{
        Block,
        BlockSlice,
    },
    memory::Global,
};
#[path = "../../../clumsy-compute/tests/common/lookup_block.rs"]
mod lookup;
use lookup::{
    LookupBlock,
    LookupParameters,
};

#[test]
fn data_registration_encodes_with_the_supplied_scale() {
    use clumsy_compute::encoding::{
        Fp8Header,
        ScaledF8E4M3FN,
        codec::EncodeKernel,
    };
    use clumsy_kernels_data::block_codec::Codecs;
    let kernel = <f32 as EncodeKernel<ScaledF8E4M3FN, Codecs>>::ENCODE;
    assert_eq!(kernel.name(), "clumsy_quantize_scaled_f8e4m3fn_f32");
    let source = [2.0, -4.0];
    let header = Fp8Header {
        scale: 2.0,
        reserved: [0; 12],
    };
    let mut output = [ScaledF8E4M3FN::default(); 2];
    let mut status = 0;
    let args = EncodeArgs {
        source: Global::from(&source),
        parameters: Global::new(&header),
        output: Global::new_mut(output.as_mut_ptr()),
        status: Global::new_mut(&raw mut status),
        blocks: 2,
    };
    assert_eq!(kernel.admission().unwrap()(&args), Ok(2));
    // SAFETY: two disjoint scalar blocks share the initialized header and status word.
    unsafe { kernel.dispatch(args) };
    assert_eq!(status, 0);
    assert_eq!(output.map(|x| x.0.to_f32()), [1., -2.]);
}

#[test]
fn prepared_shared_header_binds_one_table_for_all_payload_blocks() {
    let mut words = [0xa5a5a5a5u32; 21];
    let bytes = unsafe { core::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), 84) };
    for i in 0..16 {
        bytes[2 * i..2 * i + 2].copy_from_slice(&F16::from_f32(i as f32 - 8.).to_bits().to_le_bytes());
    }
    let preserved = bytes[..36].to_vec();
    let source = core::array::from_fn::<_, 48, _>(|i| F16::from_f32((i % 16) as f32 - 8.));
    let mut status = 0u32;
    let base = bytes.as_mut_ptr();
    let packet = EncodeArgs::<F16, LookupBlock> {
        source: Global::new(source.as_ptr()),
        parameters: Global::new(base.cast::<LookupParameters>()),
        output: Global::new_mut(base.wrapping_add(36).cast::<LookupBlock>()),
        status: Global::new_mut(&raw mut status),
        blocks: 2,
    };
    unsafe {
        block_codec::encode(&packet);
    }
    assert_eq!(status, 0);
    assert_eq!(
        &bytes[..36],
        preserved.as_slice(),
        "payload encoder overwrote table or pad"
    );
    for i in 0..48 {
        assert_eq!(bytes[36 + i], (i % 16) as u8);
    }
    let bound = BlockSlice::new(Global::new_mut(base.cast::<LookupBlock>()), 84).unwrap();
    assert_eq!(bound.len(), 2);
    let mut decoded = [F16::ZERO; 48];
    let decode = DecodeArgs::<F16, LookupBlock>::new(base.cast_const(), decoded.as_mut_ptr(), 0, 48);
    unsafe {
        block_codec::decode(&decode);
    }
    assert_eq!(decoded, source);
    let mut partial = [F16::ZERO; 17];
    let decode = DecodeArgs::<F16, LookupBlock>::new(base.cast_const(), partial.as_mut_ptr(), 19, 17);
    unsafe {
        block_codec::decode(&decode);
    }
    assert_eq!(&partial, &source[19..36]);
    assert_eq!(&bytes[..36], preserved.as_slice());
    assert_eq!(size_of::<LookupParameters>(), 32);
    assert_eq!(LookupBlock::HEADER_BYTES, 36);
}
