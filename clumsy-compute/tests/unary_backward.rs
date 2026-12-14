//! Numerical derivatives are independently differenced in F64, not generated
//! by the VJP under test. Discontinuities and IEEE edges are tested separately.
use clumsy_compute::ops::backward::recipe::{
    AsyncUnaryVjpRecipe,
    ScalarAlgebra,
};
use clumsy_compute::{
    BF16,
    F8E4M3FN,
    F8E5M2,
    F16,
    ops::*,
};

fn ready<T>(future: impl core::future::Future<Output = T>) -> T {
    let mut future = core::pin::pin!(future);
    match future
        .as_mut()
        .poll(&mut core::task::Context::from_waker(core::task::Waker::noop()))
    {
        core::task::Poll::Ready(value) => value,
        core::task::Poll::Pending => panic!("scalar recipes must finish in one poll"),
    }
}

fn close(a: f64, b: f64, tolerance: f64) {
    assert!((a - b).abs() <= tolerance * b.abs().max(1.), "{a:e} != {b:e}");
}
fn difference(op: &impl UnaryOp<f64, Output = f64>, x: f64) -> f64 {
    let h = 1e-4 * (1. + x.abs());
    (-op.scalar(x + 2. * h) + 8. * op.scalar(x + h) - 8. * op.scalar(x - h) + op.scalar(x - 2. * h)) / (12. * h)
}
fn smooth<A, B>(a: A, b: B, points: &[f64])
where
    A: UnaryBackward<f32, Output = f32, InputGrad = f32, OutputGrad = f32> + AsyncUnaryVjpRecipe<f32>,
    B: UnaryBackward<f64, Output = f64, InputGrad = f64, OutputGrad = f64> + AsyncUnaryVjpRecipe<f64>,
{
    for &x in points {
        for g in [-3., 0., 0.25, 2.] {
            let expected = difference(&b, x) * g;
            close(b.backward(x, b.scalar(x), g), expected, 2e-8);
            close(
                a.backward(x as f32, a.scalar(x as f32), g as f32) as f64,
                expected,
                3e-6,
            );
            let wide = ready(b.evaluate(&ScalarAlgebra, &x, &b.scalar(x), &g)).unwrap();
            let narrow = ready(a.evaluate(&ScalarAlgebra, &(x as f32), &a.scalar(x as f32), &(g as f32))).unwrap();
            close(wide, expected, 2e-8);
            close(narrow as f64, expected, 3e-6);
            if cfg!(feature = "strict-math") {
                assert_eq!(wide.to_bits(), b.backward(x, b.scalar(x), g).to_bits());
                assert_eq!(
                    narrow.to_bits(),
                    a.backward(x as f32, a.scalar(x as f32), g as f32).to_bits()
                );
            }
        }
    }
}

#[test]
fn async_recipe_selection_preserves_scalar_limits_and_short_circuiting() {
    use clumsy_compute::ops::backward::recipe::AsyncUnaryVjpAlgebra;
    assert_eq!(
        ready(<ScalarAlgebra as AsyncUnaryVjpAlgebra<f64>>::select(
            &ScalarAlgebra,
            &true,
            &3.,
            async || panic!("inactive scalar branch")
        ))
        .unwrap(),
        3.
    );
    for x in [f64::NEG_INFINITY, -0., 0., f64::INFINITY, f64::NAN] {
        for g in [-3., 0., f64::INFINITY] {
            macro_rules! check {($($op:expr),+) => {$({
            let op=$op;let y=op.scalar(x);
            let actual=ready(<_ as AsyncUnaryVjpRecipe<f64>>::evaluate(&op,&ScalarAlgebra,&x,&y,&g)).unwrap();
            let expected=op.backward(x,y,g);
            assert!(actual.to_bits()==expected.to_bits() || actual.is_nan() && expected.is_nan());
        })+};}
            check!(
                Abs,
                Relu,
                Log,
                Silu::default(),
                Gelu::default(),
                UPowf(2.5f64),
                UPowi(0)
            );
        }
    }
}

#[test]
fn every_smooth_unary_and_configured_variant_has_a_numerical_vjp() {
    let real = [-3.25, -1.5, -0.25, 0.25, 1.5, 3.25];
    let positive = [0.25, 0.75, 1.25, 3.25];
    macro_rules! same {($points:expr;$($op:expr),+) => {$(smooth($op,$op,$points);)+};}
    same!(&real;Identity,Neg,Abs,Sqr,Cube,Relu,Exp,Sin,Cos);
    same!(&positive;Log,Sqrt(Policy::Full),Sqrt(Policy::Approx),Rsqrt(Policy::Full),Rsqrt(Policy::Approx),Recip::default());
    smooth(UPowf(2.5f32), UPowf(2.5f64), &positive);
    smooth(UPowi(3), UPowi(3), &real);
    for variant in [GeluVariant::Full, GeluVariant::Tanh, GeluVariant::Quick] {
        let op = Gelu::new(variant);
        smooth(op, op, &real);
    }
    for variant in [SigmoidVariant::Native, SigmoidVariant::Accurate] {
        let op = Sigmoid::new(variant);
        smooth(op, op, &real);
    }
    for variant in [SiluVariant::Native, SiluVariant::Accurate] {
        let op = Silu::new(variant);
        smooth(op, op, &real);
    }
    for variant in [TanhVariant::Native, TanhVariant::Accurate] {
        let op = Tanh::new(variant);
        smooth(op, op, &real);
    }
}

#[test]
fn corners_domains_seeds_and_activation_limits_are_explicit() {
    for x in [-0f64, 0.] {
        assert_eq!(Abs.backward(x, Abs.scalar(x), 1.), 0.);
        assert_eq!(Relu.backward(x, Relu.scalar(x), 1.), 0.);
        assert!(Sqrt::default().backward(x, Sqrt::default().scalar(x), 0.).is_nan());
    }
    for x in [-3.5f64, -1., 0., 0.5, 1., 3.5] {
        macro_rules! zero {($($op:expr),+) => {$(assert_eq!($op.backward(x,$op.scalar(x),3.),0.);)+};}
        zero!(Sign, Ceil, Floor, Round::default());
    }
    assert!(Log.backward(-1f32, Log.scalar(-1f32), 1.).is_nan());
    assert!(Exp.backward(1000f64, f64::INFINITY, 0.).is_nan());
    assert!(Recip::default().backward(0f64, f64::INFINITY, 0.).is_nan());
    for variant in [GeluVariant::Full, GeluVariant::Tanh, GeluVariant::Quick] {
        let op = Gelu::new(variant);
        assert_eq!(op.backward(0f64, 0., 1.), 0.5);
        assert_eq!(op.backward(f64::INFINITY, f64::INFINITY, 3.), 3.);
        assert_eq!(op.backward(f64::NEG_INFINITY, -0., 3.), 0.);
        assert!(op.backward(f64::NAN, f64::NAN, 0.).is_nan());
    }
    for x in [f64::NEG_INFINITY, f64::INFINITY] {
        let sigmoid = Sigmoid::default();
        let silu = Silu::default();
        let tanh = Tanh::default();
        assert_eq!(sigmoid.backward(x, sigmoid.scalar(x), 1.), 0.);
        assert_eq!(tanh.backward(x, tanh.scalar(x), 1.), 0.);
        assert!(silu.backward(x, silu.scalar(x), 1.).is_nan());
        assert!(sigmoid.backward(x, sigmoid.scalar(x), f64::INFINITY).is_nan());
    }
}

#[test]
fn saturated_forward_storage_does_not_erase_the_derivative() {
    let op = Sigmoid::new(SigmoidVariant::Accurate);
    let x = BF16::from_f32(8.);
    assert_eq!(op.scalar(x).to_f32(), 1.);
    assert!(op.backward(x, op.scalar(x), 1e-12f32) > 0.);
    let x = 20f32;
    assert_eq!(op.scalar(x), 1.);
    assert!(op.backward(x, 1., 1.) > 0.);
    let tanh = Tanh::new(TanhVariant::Accurate);
    assert_eq!(tanh.scalar(10f32), 1.);
    assert!(tanh.backward(10f32, 1., 1.) > 0.);
    // Subnormal-tail grouping is an ordered Accurate guarantee, not an
    // algebraic one. The ordinary-domain numerical tests exercise both modes.
    if !clumsy_compute::math::ALGEBRAIC_ON_ACCURATE {
        assert!(
            tanh.backward(52f32, 1., 1.) > 0.,
            "multiply the tail scale before it underflows"
        );
        let full = Gelu::new(GeluVariant::Full);
        let x = -14.5390625f32;
        assert!(
            full.backward(x, full.scalar(x), 4.) < 0.,
            "scale the PDF before subnormal rounding"
        );
    }
}

#[test]
fn narrow_vjps_use_f32_working_values_and_f32_seeds() {
    macro_rules! check {($ty:ty,$x:expr;$($op:expr),+) => {$({
        let op=$op;let x=<$ty>::from_f32($x);let seed=1e-12f32;
        let actual:f32=op.backward(x,op.scalar(x),seed);
        let x=x.to_f32();let expected:f32=op.backward(x,op.scalar(x),seed);
        assert_eq!(actual.to_bits(),expected.to_bits(),"{} {}",stringify!($ty),stringify!($op));
    })+};}
    macro_rules! dtype {($ty:ty) => {{
        check!($ty,1.5;Identity,Neg,Abs,Sqr,Cube,Relu,Sign,Ceil,Floor,Round::default(),
            Sqrt(Policy::Full),Sqrt(Policy::Approx),Rsqrt(Policy::Full),Rsqrt(Policy::Approx),Recip::default(),Exp,Log,Sigmoid::new(SigmoidVariant::Accurate),Silu::default(),Tanh::default(),Gelu::default());
        let op=Sigmoid::new(SigmoidVariant::Native);let x=<$ty>::from_f32(1.5);let y=op.scalar(x);let seed=1e-12f32;
        assert_eq!(op.backward(x,y,seed).to_bits(),(seed*(1.-y.to_f32())*y.to_f32()).to_bits());
    }};}
    dtype!(F16);
    dtype!(BF16);
    dtype!(F8E4M3FN);
    dtype!(F8E5M2);
}
