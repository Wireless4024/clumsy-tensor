//! Consumer-side checks for the single conversion implementation and fluent API.
//! Native cast coexistence: https://doc.rust-lang.org/nightly/core/primitive.f32.html#method.cast
#![feature(float_conversions)]

use clumsy_compute::{
    BF16,
    Cast,
    CastImpl,
    F4E2M1FN,
    F8E4M3FN,
    F8E5M2,
    F8E8M0FNU,
    F16,
};

#[test]
fn inferred_explicit_and_implementation_calls_agree() {
    let x = core::hint::black_box(1.5f32);
    let inferred: F4E2M1FN = x.conv();
    let explicit = x.conv::<F4E2M1FN>();
    let implementation = <f32 as CastImpl<F4E2M1FN>>::cast_into(x);
    assert_eq!(inferred.to_bits(), 3);
    assert_eq!(inferred.to_bits(), explicit.to_bits());
    assert_eq!(explicit.to_bits(), implementation.to_bits());
}

#[test]
fn fluent_chain_uses_the_explicit_working_type() {
    let x = F16::from_f32(1.5);
    let result = x.conv::<f32>().mul_add(2.0, 0.5).conv::<F8E4M3FN>();
    assert_eq!(result.to_f32(), 3.5);
    assert_eq!(
        result.to_bits(),
        F8E4M3FN::from_f32_saturating(x.to_f32().mul_add(2.0, 0.5)).to_bits()
    );
}

#[test]
fn native_float_cast_and_custom_conv_can_coexist() {
    let x = core::hint::black_box(1.5f32);
    let native = x.cast::<f64>();
    let custom = x.conv::<F4E2M1FN>();
    assert_eq!(native, 1.5f64);
    assert_eq!(custom.to_bits(), 3);
}

// These consumer-owned values deliberately implement neither Scalar nor Copy.
struct Inputs([f32; 2]);
struct Output([F16; 2]);
impl CastImpl<[F16; 2]> for Inputs {
    fn cast_into(self) -> [F16; 2] {
        self.0.map(F16::from_f32)
    }
}
impl CastImpl<Output> for [f32; 2] {
    fn cast_into(self) -> Output {
        Output(self.map(F16::from_f32))
    }
}

#[test]
fn downstream_values_and_arrays_need_no_scalar_or_copy_membership() {
    let values: [F16; 2] = Inputs([1.0, 2.0]).conv();
    assert_eq!(values.map(F16::to_bits), [0x3c00, 0x4000]);
    let output = [1.0f32, 2.0].conv::<Output>();
    assert_eq!(output.0.map(F16::to_bits), [0x3c00, 0x4000]);
}

#[test]
fn generic_code_needs_only_the_conversion_bound() {
    fn convert<S: CastImpl<T>, T>(value: S) -> T {
        value.conv()
    }
    let result: [F16; 2] = convert(Inputs([1.0, 2.0]));
    assert_eq!(result.map(F16::to_bits), [0x3c00, 0x4000]);
    assert_eq!(convert::<_, F4E2M1FN>(1.5f32).to_bits(), 3);
}

#[test]
fn facade_invokes_the_implementation_once() {
    struct Counted<'a>(&'a core::cell::Cell<u32>);
    impl CastImpl<u32> for Counted<'_> {
        fn cast_into(self) -> u32 {
            let next = self.0.get() + 1;
            self.0.set(next);
            next
        }
    }
    let count = core::cell::Cell::new(0);
    assert_eq!(Counted(&count).conv::<u32>(), 1);
    assert_eq!(count.get(), 1);
}

#[test]
fn scalar_identity_preserves_narrow_and_native_storage_bits() {
    for bits in 0..=u16::MAX {
        assert_eq!(F16::from_bits(bits).conv::<F16>().to_bits(), bits);
        assert_eq!(BF16::from_bits(bits).conv::<BF16>().to_bits(), bits);
    }
    for bits in 0..=u8::MAX {
        assert_eq!(F8E4M3FN::from_bits(bits).conv::<F8E4M3FN>().to_bits(), bits);
        assert_eq!(F8E5M2::from_bits(bits).conv::<F8E5M2>().to_bits(), bits);
        assert_eq!(F8E8M0FNU::from_bits(bits).conv::<F8E8M0FNU>().to_bits(), bits);
    }
    for bits in 0..16 {
        assert_eq!(F4E2M1FN::from_bits(bits).conv::<F4E2M1FN>().to_bits(), bits);
    }
    for bits in [0, 0x8000_0000, 0x7f80_0001, 0x7fc1_2345, 0xffc1_2345, u32::MAX] {
        assert_eq!(f32::from_bits(bits).conv::<f32>().to_bits(), bits);
    }
    for bits in [
        0,
        0x8000_0000_0000_0000,
        0x7ff0_0000_0000_0001,
        0x7ff8_1234_5678_9abc,
        u64::MAX,
    ] {
        assert_eq!(f64::from_bits(bits).conv::<f64>().to_bits(), bits);
    }
}
