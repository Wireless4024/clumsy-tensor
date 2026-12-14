use clumsy_compute::{
    BF16,
    F16,
    encoding::{
        traversal,
        *,
    },
    memory::{
        Global,
        Memory,
        MemoryValue,
    },
};
#[path = "common/ggml_reference.rs"]
mod reference;

fn check<B: QuantizedBlock + Block<Parameter = ()> + Decode<F16> + Decode<BF16>>(case: &reference::Case<'_>) {
    assert_eq!(B::validate_bytes(case.bytes).unwrap(), case.values.len());
    for offset in [0, 1, 2, 3] {
        let mut source = vec![0xa5u8; case.bytes.len() + 7];
        source[offset..offset + case.bytes.len()].copy_from_slice(case.bytes);
        let memory = Global::from(source.as_slice()).offset_elements(offset).cast::<B>();
        let block = BlockRef::new(memory, empty());
        for (i, &want) in case.values.iter().enumerate() {
            let got = unsafe { block.get::<f32>(i) }.unwrap();
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{} offset={offset} index={i}: {got} != {want}",
                B::FORMAT.name()
            );
            let half = unsafe { block.get::<F16>(i) }.unwrap();
            let bf = unsafe { block.get::<BF16>(i) }.unwrap();
            assert_eq!(half.to_bits(), F16::from_f32(want).to_bits());
            assert_eq!(bf.to_bits(), BF16::from_f32(want).to_bits());
        }
    }
    let mut stream = case.bytes.to_vec();
    stream.extend_from_slice(case.bytes);
    let mut output = vec![0f32; case.values.len() * 2];
    unsafe {
        traversal::decode_blocks::<B, f32>(
            &Global::new(stream.as_ptr().cast()),
            &empty(),
            &Global::from(output.as_mut_slice()),
            2,
        );
    }
    for (&got, &want) in output.iter().zip(case.values.iter().cycle()) {
        assert_eq!(got.to_bits(), want.to_bits());
    }
}

// Test a single prepared group independently of whole-block traversal. Exact
// bits distinguish the sign of zero and conversion only after F32 reconstruction.
fn check_scale_groups<B, X, Bits>(
    case: &reference::Case<'_>,
    items: usize,
    cast: impl Fn(f32) -> X,
    bits: impl Fn(X) -> Bits,
) where
    B: Decode<X, Parameter = ()>,
    X: MemoryValue,
    Bits: Eq + core::fmt::Debug,
{
    assert_eq!(B::ITEMS, case.values.len());
    assert_eq!((B::GROUP_ITEMS, B::GROUPS), (items, case.values.len() / items));
    let source = Global::from(case.bytes).cast::<B>();
    let parameters = empty();
    for (group, expected) in case.values.chunks_exact(items).enumerate() {
        let mut count = 0;
        unsafe {
            let state = B::prepare_group(&source, &parameters, group);
            B::decode_group::<_, true>(&source, &parameters, &state, group, |lane, value| {
                let index = group * items + lane;
                assert_eq!(lane, count);
                let want = bits(cast(expected[lane]));
                assert_eq!(bits(value), want, "{:?} decode index={index}", case.format);
                assert_eq!(
                    bits(B::read_memory(&source, &parameters, &state, index)),
                    want,
                    "{:?} read index={index}",
                    case.format
                );
                count += 1;
            });
        }
        assert_eq!(count, items);
    }
}

#[test]
fn iq_and_k_scale_groups_match_checked_in_reference() {
    for case in reference::cases(include_bytes!("fixtures/ggml-reference.bin")) {
        macro_rules! groups {
            ($($block:ident => $items:literal),+ $(,)?) => {
                match case.format {
                    $(QuantizedFormat::$block => {
                        check_scale_groups::<$block, _, _>(&case, $items, core::convert::identity, f32::to_bits);
                        check_scale_groups::<$block, _, _>(&case, $items, F16::from_f32, F16::to_bits);
                        check_scale_groups::<$block, _, _>(&case, $items, BF16::from_f32, BF16::to_bits);
                    },)+
                    QuantizedFormat::Q8_0 => (),
                    _ => unreachable!(),
                }
            };
        }
        groups!(
            Q2_K => 16, Q6_K => 16, Q5_K => 32, IQ1_M => 16, IQ2_XS => 16, IQ2_S => 16,
            Q4_K => 32, IQ1_S => 32, IQ2_XXS => 32, IQ3_XXS => 32, IQ3_S => 32, IQ4_XS => 32,
        );
    }
}
#[test]
#[ignore = "upstream GGML reference: run cargo xtask fixture"]
fn decoders_match_pinned_upstream_bits() {
    let bytes = std::fs::read(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/generated/ggml-reference.bin"),
    )
    .expect("run cargo xtask fixture before the upstream GGML comparison");
    let cases = reference::cases(&bytes);
    for expected in reference::cases(include_bytes!("fixtures/ggml-reference.bin")) {
        assert!(
            cases.iter().any(|c| c.format == expected.format),
            "missing {:?} in generated decoder fixture; refresh with cargo xtask fixture",
            expected.format
        );
    }
    let mut values = 0;
    for case in &cases {
        macro_rules! dispatch {($($b:ident),+)=>{match case.format {$(QuantizedFormat::$b=>check::<$b>(case),)+_=>unreachable!()}};}
        dispatch!(
            Q8_0, Q2_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS
        );
        values += case.values.len();
    }
    println!(
        "GGML_UPSTREAM_PASS cases={} values={values}: exact F32 and one-round F16/BF16, unaligned bytes, block boundaries",
        cases.len()
    );
}
#[test]
fn geometry_scale_validation_and_format_identity() {
    for case in reference::cases(include_bytes!("fixtures/ggml-reference.bin")) {
        let format = case.format;
        assert!(format.is_ggml());
        assert!(format.bytes_for_shape(&[2, format.block_values() - 1]).is_err());
        assert!(format.validate_bytes(&case.bytes[..case.bytes.len() - 1]).is_err());
        for bits in [0x7c00u16, 0xfc00, 0x7e01] {
            let mut invalid = case.bytes.to_vec();
            match format {
                QuantizedFormat::IQ1_M => {
                    for i in 0..4 {
                        let word = u16::from_le_bytes(invalid[48 + 2 * i..50 + 2 * i].try_into().unwrap());
                        invalid[48 + 2 * i..50 + 2 * i]
                            .copy_from_slice(&((word & 0x0fff) | (((bits >> (4 * i)) & 15) << 12)).to_le_bytes());
                    }
                }
                QuantizedFormat::Q2_K => invalid[80..82].copy_from_slice(&bits.to_le_bytes()),
                QuantizedFormat::Q6_K => invalid[208..210].copy_from_slice(&bits.to_le_bytes()),
                _ => invalid[..2].copy_from_slice(&bits.to_le_bytes()),
            }
            assert!(
                format.validate_bytes(&invalid).is_err(),
                "{} accepted nonfinite scale",
                format.name()
            );
        }
        if matches!(
            format,
            QuantizedFormat::Q2_K | QuantizedFormat::Q4_K | QuantizedFormat::Q5_K
        ) {
            let mut invalid = case.bytes.to_vec();
            let offset = if format == QuantizedFormat::Q2_K { 82 } else { 2 };
            invalid[offset..offset + 2].copy_from_slice(&0x7c00u16.to_le_bytes());
            assert!(format.validate_bytes(&invalid).is_err());
        }
    }
    assert!(!QuantizedFormat::ScaledF8E4M3FN.is_ggml());
    assert_eq!(QuantizedFormat::Q8_0.name(), "ggml.q8_0.v1");
}

fn encoded<B: Block<Parameter = ()> + Encode<X>, X: clumsy_compute::memory::MemoryValue>(
    values: &[X],
) -> Result<Vec<u8>, BlockError> {
    let mut bytes = vec![0xa5; size_of::<B>()];
    unsafe {
        B::encode_into(
            &empty(),
            &Global::from(values),
            &Global::from(bytes.as_mut_slice()).cast::<B>(),
        )?;
    }
    Ok(bytes)
}
fn check_encoder<B: QuantizedBlock + Block<Parameter = ()> + Encode<f32> + Encode<F16> + Encode<BF16>>(
    case: &reference::Case<'_>,
) {
    assert!(B::FORMAT.supports_encode());
    assert_eq!(
        encoded::<B, f32>(&case.values).unwrap(),
        case.bytes,
        "{}",
        B::FORMAT.name()
    );
    let f16 = case.values.iter().copied().map(F16::from_f32).collect::<Vec<_>>();
    let bf16 = case.values.iter().copied().map(BF16::from_f32).collect::<Vec<_>>();
    if f16.iter().zip(&case.values).all(|(x, y)| x.to_f32() == *y) {
        assert_eq!(encoded::<B, F16>(&f16).unwrap(), case.bytes, "{} F16", B::FORMAT.name());
    }
    if bf16.iter().zip(&case.values).all(|(x, y)| x.to_f32() == *y) {
        assert_eq!(
            encoded::<B, BF16>(&bf16).unwrap(),
            case.bytes,
            "{} BF16",
            B::FORMAT.name()
        );
    }
    let mut mapped = vec![0f32; case.values.len()];
    let mut output = vec![0u8; case.bytes.len()];
    let mut calls = 0;
    let source = Global::from(case.bytes).cast::<B>();
    unsafe {
        <B as Encode<f32>>::map_memory(
            &source,
            &empty(),
            &Global::from(mapped.as_mut_slice()).cast(),
            &Global::from(output.as_mut_slice()).cast::<B>(),
            |x| {
                calls += 1;
                x * 0.5
            },
        )
    }
    .unwrap();
    assert_eq!(calls, case.values.len());
    assert_eq!(output, encoded::<B, f32>(&mapped).unwrap());
    let mut invalid = case.values.clone();
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        invalid[0] = bad;
        assert_eq!(encoded::<B, f32>(&invalid), Err(BlockError::NonFinite));
    }
    invalid.fill(f32::MAX);
    assert_eq!(encoded::<B, f32>(&invalid), Err(BlockError::Scale));
}
#[test]
fn q8_stored_scale_underflow_encodes_a_zero_block() {
    for magnitude in [f32::MIN_POSITIVE, BF16::from_bits(0x0220).to_f32(), 1e-8] {
        let values = std::array::from_fn::<_, 32, _>(|i| if i % 2 == 0 { magnitude } else { -magnitude });
        assert_eq!(encoded::<Q8_0, f32>(&values).unwrap(), [0; 34]);
        let bf16 = values.map(BF16::from_f32);
        assert_eq!(encoded::<Q8_0, BF16>(&bf16).unwrap(), [0; 34]);
    }
}
#[test]
#[ignore = "upstream GGML reference: run cargo xtask fixture"]
fn encoders_match_pinned_upstream_bytes() {
    let bytes = std::fs::read(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/generated/ggml-encode-reference.bin"),
    )
    .expect("run cargo xtask fixture before the upstream GGML comparison");
    let cases = reference::cases(&bytes);
    for case in &cases {
        match case.format {
            QuantizedFormat::Q8_0 => check_encoder::<Q8_0>(case),
            QuantizedFormat::Q4_K => check_encoder::<Q4_K>(case),
            QuantizedFormat::Q5_K => check_encoder::<Q5_K>(case),
            QuantizedFormat::Q6_K => check_encoder::<Q6_K>(case),
            QuantizedFormat::IQ4_XS => check_encoder::<IQ4_XS>(case),
            _ => unreachable!(),
        }
    }
    assert!(!QuantizedFormat::Q2_K.supports_encode());
    assert!(!QuantizedFormat::IQ3_S.supports_encode());
    println!(
        "GGML_ENCODER_PASS cases={}: exact upstream bytes, F16/BF16 input, staged map, invalid inputs",
        cases.len()
    );
}
