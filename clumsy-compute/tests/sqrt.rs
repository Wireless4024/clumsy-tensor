use clumsy_compute::{
    BF16,
    F16,
    Simd128,
    Simd256,
    Simd512,
    ops::{
        Operation,
        Policy,
        Sqrt,
        UnaryOp,
    },
};
#[path = "common/sqrt_kernels.rs"]
mod kernels;

#[test]
fn scalar_contract_preserves_ieee_values_and_policy() {
    macro_rules! check {
        ($x:expr) => {{
            let x = $x;
            let expected = x.sqrt();
            for policy in [Policy::Full, Policy::Approx] {
                let got = Sqrt(policy).scalar(x);
                assert!(
                    got.to_bits() == expected.to_bits() || got.is_nan() && expected.is_nan(),
                    "{policy:?} {x:?}: {got:?}"
                );
            }
        }};
    }
    for x in [
        0f64,
        -0.,
        1.,
        -1.,
        4.,
        f64::from_bits(1),
        f64::MIN_POSITIVE.next_down(),
        f64::MIN_POSITIVE,
        f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::from_bits(0x7ff0000000000001),
    ] {
        check!(x);
    }
    for x in [
        0f32,
        -0.,
        1.,
        -1.,
        4.,
        f32::from_bits(1),
        f32::MIN_POSITIVE.next_down(),
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7f800001),
    ] {
        check!(x);
    }
    for i in 0..16384 {
        let w = clumsy_compute::rng::block(13, 91, i);
        for word in w {
            check!(f32::from_bits(word));
        }
        check!(f64::from_bits(clumsy_compute::rng::join(w[0], w[1])));
    }
    assert_eq!(Sqrt::KEY, "clumsy.math.sqrt");
    assert_eq!(Sqrt::INPUTS, &["input"]);
    for policy in [Policy::Full, Policy::Approx] {
        <Sqrt as UnaryOp<f32>>::unswitch(&Sqrt(policy), |op| assert_eq!(op.0, policy));
    }
}

#[test]
fn narrow_sqrt_uses_f32_working_precision_for_every_encoding() {
    macro_rules! check {
        ($ty:ty) => {{
            for bits in 0..=u16::MAX {
                let x = <$ty>::from_bits(bits);
                let expected = <$ty>::from_f32(x.to_f32().sqrt());
                for policy in [Policy::Full, Policy::Approx] {
                    let got = Sqrt(policy).scalar(x);
                    assert!(
                        got.to_bits() == expected.to_bits() || got.is_nan() && expected.is_nan(),
                        "{} {bits:x}",
                        stringify!($ty)
                    );
                }
            }
        }};
    }
    check!(F16);
    check!(BF16);
}

#[test]
fn shared_fixtures_and_wide_packets_preserve_lane_order_and_guards() {
    #[repr(align(64))]
    struct Aligned<T>([T; 32]);
    macro_rules! check {
        ($ty:ty,$scalar:ident,$packet:ident,$make:expr,$reference:expr) => {{
            let input = Aligned(core::array::from_fn(|i| ($make)(i)));
            let expected = input.0.map($reference);
            let mut output = Aligned([($make)(0); 32]);
            for entry in [
                kernels::$scalar as unsafe extern "C" fn(*const $ty, *mut $ty, usize),
                kernels::$packet,
            ] {
                output.0.fill(($make)(0));
                unsafe {
                    entry(input.0.as_ptr(), output.0.as_mut_ptr(), 16);
                }
                for i in 0..16 {
                    assert!(
                        output.0[i].to_bits() == expected[i].to_bits() || output.0[i].is_nan() && expected[i].is_nan()
                    );
                }
                for v in &output.0[16..] {
                    assert_eq!(v.to_bits(), (($make)(0)).to_bits());
                }
            }
            macro_rules! packet {
                ($simd:ident,$method:ident) => {{
                    let v = $simd::<$ty>::from_buffer(core::array::from_fn(|i| input.0[i]));
                    for (i, got) in Sqrt::default().$method(v).iter().enumerate() {
                        assert!(got.to_bits() == expected[i].to_bits() || got.is_nan() && expected[i].is_nan());
                    }
                }};
            }
            packet!(Simd128, vector128);
            packet!(Simd256, vector256);
            packet!(Simd512, vector512);
        }};
    }
    let values = [-0f32, 4., f32::from_bits(1), f32::INFINITY, -1., 1., f32::NAN, 9.];
    check!(
        f32,
        sqrt_scalar_f32,
        sqrt_packet_f32,
        |i: usize| values[i % 8],
        |x: f32| x.sqrt()
    );
    check!(
        f64,
        sqrt_scalar_f64,
        sqrt_packet_f64,
        |i: usize| values[i % 8] as f64,
        |x: f64| x.sqrt()
    );
    check!(
        F16,
        sqrt_scalar_f16,
        sqrt_packet_f16,
        |i: usize| F16::from_f32(values[i % 8]),
        |x: F16| F16::from_f32(x.to_f32().sqrt())
    );
    check!(
        BF16,
        sqrt_scalar_bf16,
        sqrt_packet_bf16,
        |i: usize| BF16::from_f32(values[i % 8]),
        |x: BF16| BF16::from_f32(x.to_f32().sqrt())
    );
}
