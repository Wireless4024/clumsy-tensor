//! General-domain pre-recipe first-order formulas from 890ca267. Host-only reference.
//! This independent copy detects leaf/grouping drift during the shared lift.
use clumsy_compute::math;
use clumsy_compute::ops::{
    GeluVariant,
    SigmoidVariant,
    SiluVariant,
    TanhVariant,
    UnaryBackward,
    UnaryOp,
};
fn negative_exp(x: f32) -> f32 {
    libm::expf(-x.abs())
}
pub struct Sigmoid {
    pub variant: SigmoidVariant,
}
impl UnaryOp<f32> for Sigmoid {
    type Output = f32;
    fn scalar(&self, x: f32) -> f32 {
        clumsy_compute::ops::Sigmoid { variant: self.variant }.scalar(x)
    }
}
impl UnaryOp<f64> for Sigmoid {
    type Output = f64;
    fn scalar(&self, x: f64) -> f64 {
        clumsy_compute::ops::Sigmoid { variant: self.variant }.scalar(x)
    }
}
pub struct Silu {
    pub variant: SiluVariant,
}
impl UnaryOp<f32> for Silu {
    type Output = f32;
    fn scalar(&self, x: f32) -> f32 {
        clumsy_compute::ops::Silu { variant: self.variant }.scalar(x)
    }
}
impl UnaryOp<f64> for Silu {
    type Output = f64;
    fn scalar(&self, x: f64) -> f64 {
        clumsy_compute::ops::Silu { variant: self.variant }.scalar(x)
    }
}
pub struct Tanh {
    pub variant: TanhVariant,
}
impl UnaryOp<f32> for Tanh {
    type Output = f32;
    fn scalar(&self, x: f32) -> f32 {
        clumsy_compute::ops::Tanh { variant: self.variant }.scalar(x)
    }
}
impl UnaryOp<f64> for Tanh {
    type Output = f64;
    fn scalar(&self, x: f64) -> f64 {
        clumsy_compute::ops::Tanh { variant: self.variant }.scalar(x)
    }
}
pub struct Gelu {
    pub variant: GeluVariant,
}
impl UnaryOp<f32> for Gelu {
    type Output = f32;
    fn scalar(&self, x: f32) -> f32 {
        clumsy_compute::ops::Gelu { variant: self.variant }.scalar(x)
    }
}
impl UnaryOp<f64> for Gelu {
    type Output = f64;
    fn scalar(&self, x: f64) -> f64 {
        clumsy_compute::ops::Gelu { variant: self.variant }.scalar(x)
    }
}
macro_rules! factors {
    ($ty:ty,$module:ident,$exp:path,$erfc:path) => {
        mod $module {
            // h = exp(-abs(z)/2). Keeping the exponential split until after
            // multiplying the polynomial avoids premature underflow in tails.
            #[inline(always)]
            pub(super) fn sigmoid(h: $ty) -> $ty {
                let t = h / (1. + h * h);
                t * t
            }
            #[inline(always)]
            pub(super) fn gate(x: $ty, k: $ty, h: $ty) -> $ty {
                let e = h * h;
                let r = 1. / (1. + e);
                if x >= 0. {
                    r + (((x * h) * k) * h) * r * r
                } else {
                    (((1. + e) * h + (x * h) * k) * h) * r * r
                }
            }
            #[inline(always)]
            pub(super) fn tanh(h: $ty) -> $ty {
                let t = (2. * h) / (1. + h * h);
                t * t
            }
            #[inline(always)]
            pub(super) fn gelu_full(x: $ty) -> $ty {
                if x.abs() > 40. {
                    return if x > 0. { 1. } else { -0. };
                }
                let cdf = 0.5 * $erfc(-x * core::$module::consts::FRAC_1_SQRT_2);
                let h = $exp(-0.25 * x * x);
                // Scale before the last product: scaling a rounded subnormal
                // density afterward can erase a representable derivative.
                cdf + (((x * (0.3989422804014327_f64 as $ty)) * h) * h)
            }
            #[inline(always)]
            pub(super) fn gelu_tanh(x: $ty, exp: impl FnOnce($ty) -> $ty) -> $ty {
                let c = 1.5957691216057308_f64 as $ty;
                let b = 0.044715 as $ty;
                let xx = x * x;
                let z = c * clumsy_compute::FusedMulAdd::mul_add(b, xx * x, x);
                let k = c * clumsy_compute::FusedMulAdd::mul_add(3. * b, xx, 1.);
                gate(x, k, exp(-0.5 * z.abs()))
            }
        }
    };
}
factors!(f32, f32, clumsy_compute::math::exp_f32, libm::erfcf);
factors!(f64, f64, clumsy_compute::math::exp_f64, libm::erfc);

impl UnaryBackward<f32> for Sigmoid {
    type InputGrad = f32;
    type OutputGrad = f32;
    #[inline(always)]
    fn backward(&self, x: f32, _y: f32, g: f32) -> f32 {
        let z = -0.5 * x.abs();
        let h = match self.variant {
            SigmoidVariant::Native => negative_exp(z),
            SigmoidVariant::Accurate => math::exp_f32(z),
        };
        g * f32::sigmoid(h)
    }
}
impl UnaryBackward<f32> for Silu {
    type InputGrad = f32;
    type OutputGrad = f32;
    #[inline(always)]
    fn backward(&self, x: f32, _y: f32, g: f32) -> f32 {
        if x.is_infinite() {
            return g * (if x > 0. { 1. } else { -0. });
        }
        let z = -0.5 * x.abs();
        let h = match self.variant {
            SiluVariant::Native => negative_exp(z),
            SiluVariant::Accurate => math::exp_f32(z),
        };
        g * f32::gate(x, 1., h)
    }
}
impl UnaryBackward<f32> for Tanh {
    type InputGrad = f32;
    type OutputGrad = f32;
    #[inline(always)]
    fn backward(&self, x: f32, _y: f32, g: f32) -> f32 {
        let h = match self.variant {
            TanhVariant::Native => negative_exp(x),
            TanhVariant::Accurate => math::exp_f32(-x.abs()),
        };
        g * f32::tanh(h)
    }
}
impl UnaryBackward<f32> for Gelu {
    type InputGrad = f32;
    type OutputGrad = f32;
    #[inline(always)]
    fn backward(&self, x: f32, _y: f32, g: f32) -> f32 {
        let factor = match self.variant {
            GeluVariant::Full => f32::gelu_full(x),
            GeluVariant::Quick => {
                if x.is_infinite() {
                    return g * (if x > 0. { 1. } else { -0. });
                }
                f32::gate(x, 1.702, negative_exp((0.5 * 1.702) * x))
            }
            GeluVariant::Tanh => {
                if x.abs() > 32. {
                    return g * (if x > 0. { 1. } else { -0. });
                }
                f32::gelu_tanh(x, negative_exp)
            }
        };
        g * factor
    }
}

macro_rules! wide {
    ($op:ident,|$this:ident,$x:ident|$value:expr) => {
        impl UnaryBackward<f64> for $op {
            type InputGrad=f64;type OutputGrad=f64;
            #[inline(always)] fn backward(&$this,$x:f64,_y:f64,g:f64)->f64 {g*$value}
        }
    };
}
wide!(Sigmoid, |self, x| {
    let z = -0.5 * x.abs();
    f64::sigmoid(match self.variant {
        SigmoidVariant::Native => libm::exp(z),
        SigmoidVariant::Accurate => math::exp_f64(z),
    })
});
wide!(Silu, |self, x| {
    if x.is_infinite() {
        if x > 0. { 1. } else { -0. }
    } else {
        let z = -0.5 * x.abs();
        f64::gate(
            x,
            1.,
            match self.variant {
                SiluVariant::Native => libm::exp(z),
                SiluVariant::Accurate => math::exp_f64(z),
            },
        )
    }
});
wide!(Tanh, |self, x| f64::tanh(match self.variant {
    TanhVariant::Native => libm::exp(-x.abs()),
    TanhVariant::Accurate => math::exp_f64(-x.abs()),
}));
wide!(Gelu, |self, x| match self.variant {
    GeluVariant::Full => f64::gelu_full(x),
    GeluVariant::Quick =>
        if x.is_infinite() {
            if x > 0. { 1. } else { -0. }
        } else {
            f64::gate(x, 1.702, libm::exp(-(0.5 * 1.702) * x.abs()))
        },
    GeluVariant::Tanh =>
        if x.abs() > 32. {
            if x > 0. { 1. } else { -0. }
        } else {
            f64::gelu_tanh(x, libm::exp)
        },
});
