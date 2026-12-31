use clumsy_compute::Cast;
use clumsy_kernels_data::cast::{
    CastArgs,
    CastKernel,
};
use std::collections::BTreeSet;

// A single expression callback is also the contract used by Tensor dispatch.
macro_rules! describe {
    ($($s:ident: $S:ty => [$($d:ident: $D:ty),+ $(,)?]);+ $(;)?) => {
        &[$($((stringify!($s), stringify!($d), <$S as CastKernel<$D>>::KERNEL.name()),)+)+]
    };
}
const PAIRS: &[(&str, &str, &str)] = clumsy_kernels_data::cast_pairs!(describe);

#[test]
fn primitive_matrix_has_no_identity_or_unsupported_scale_edges() {
    let types = [
        "u8",
        "i8",
        "u16",
        "i16",
        "u32",
        "i32",
        "u64",
        "i64",
        "f32",
        "f64",
        "f16",
        "bf16",
        "f8e4m3fn",
        "f8e5m2",
        "f8e8m0fnu",
        "f4e2m1fn",
    ];
    let mut expected = BTreeSet::new();
    for source in types {
        for destination in types {
            let allowed = source != destination
                && (destination != "f8e8m0fnu" || matches!(source, "f32" | "f64" | "f16" | "bf16"))
                && (source != "f8e8m0fnu" || matches!(destination, "f32" | "f64"));
            if allowed {
                expected.insert((source, destination));
            }
        }
    }
    let actual: BTreeSet<_> = PAIRS.iter().map(|&(s, d, _)| (s, d)).collect();
    assert_eq!(PAIRS.len(), 216);
    assert_eq!(actual.len(), PAIRS.len(), "duplicate pair");
    assert_eq!(actual, expected);
    for &(source, destination, kernel) in PAIRS {
        assert_eq!(kernel, format!("clumsy_cast_{source}_{destination}"));
    }
}

#[test]
fn every_pair_dispatches_its_typed_cpu_entry() {
    macro_rules! run {
        ($($s:ident: $S:ty => [$($d:ident: $D:ty),+ $(,)?]);+ $(;)?) => { $($({
            let source: [$S; 2] = [1f32.conv(), 2f32.conv()];
            let expected: [$D; 2] = [1f32.conv(), 2f32.conv()];
            let mut output = [expected[1], expected[0]];
            let kernel = <$S as CastKernel<$D>>::KERNEL;
            unsafe { kernel.dispatch(CastArgs::new(source.as_ptr(), output.as_mut_ptr(), 2)); }
            assert_eq!(output, expected, "{}", kernel.name());
        })+)+ };
    }
    clumsy_kernels_data::cast_pairs!(run);
}

#[cfg(feature = "bigdecimal")]
#[test]
fn checked_decimal_export_initializes_output_and_status_even_after_a_failure() {
    use clumsy_compute::{
        BigDecimal,
        DecimalCastError,
    };
    use clumsy_kernels_data::checked_cast::{
        CheckedCastArgs,
        CheckedCastKernel,
    };

    type Decimal = BigDecimal<3>;
    let source = [Decimal::ONE, "1.5".parse().unwrap(), 256u16.conv(), 255u8.conv()];
    let mut output = [7u8; 4];
    let mut status = [u8::MAX; 4];
    let args = CheckedCastArgs::new(
        source.as_ptr(),
        output.as_mut_ptr(),
        status.as_mut_ptr(),
        source.len(),
        core::ptr::null(),
        0,
    );
    // SAFETY: three disjoint four-element arrays, with a contiguous source.
    unsafe { <Decimal as CheckedCastKernel<u8>>::KERNEL.dispatch(args) };
    assert_eq!(output, [1, 0, 0, 255]);
    assert_eq!(
        status,
        [
            0,
            DecimalCastError::Fractional.into(),
            DecimalCastError::Overflow.into(),
            0
        ]
    );
}

/// A contiguous source's packet is flat whichever constructor built it, so a
/// device that reads no host metadata takes it. Every packet admits one job
/// per element without reading its axes.
#[test]
fn rank_zero_packets_stay_flat_and_every_packet_admits_its_length() {
    let source = [1u8, 2, 3];
    let mut output = [0f32; 3];
    let packet = |len| CastArgs::new(source.as_ptr(), core::ptr::null_mut::<f32>(), len);
    let kernel = <u8 as CastKernel<f32>>::KERNEL;
    let admit = kernel.admission().unwrap();
    let flat = packet(3).with_strides(core::ptr::null(), 0);
    assert!(flat.layout.is_contiguous() && !flat.layout.is_indirect());
    assert_eq!(admit(&flat), Ok(3));
    let external = packet(3).with_strides(core::ptr::null(), 1);
    assert!(external.layout.is_indirect());
    assert_eq!(admit(&external), Ok(3));
    assert_eq!(admit(&packet(0)), Ok(0));
    unsafe {
        kernel.dispatch(CastArgs::new(source.as_ptr(), output.as_mut_ptr(), 3).with_strides(core::ptr::null(), 0));
    }
    assert_eq!(output, [1., 2., 3.]);
}
