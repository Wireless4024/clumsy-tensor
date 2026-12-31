//! Unary value operations.
//! The operation owns dispatch; no datatype-side Apply0 trait or second policy
//! hierarchy is introduced. Full-domain math dispatch lives in crate::math.
//! Opt-in GPU `vendor-math` uses the vendor F32/F64 accuracy contract instead of
//! the default math implementation's ULP targets below; host behavior is unchanged.
//! Scalar and packet calls share the same stored-output and special-value rules.
use super::UnaryOp;
use crate::{
    BF16,
    Cast,
    F8E4M3FN,
    F8E5M2,
    F16,
};

macro_rules! marker {
    ($(#[$doc:meta])* $name:ident, $key:literal) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Default)]
        pub struct $name;
        super::configuration::unit_op!($name, $key, ["input"]);
    };
}
marker!(
    /// Exact stored-value identity, including signed zeros and NaN bits.
    Identity,
    "clumsy.math.identity"
);
marker!(
    /// Toggle the floating sign bit, including zeros and NaN payloads.
    /// Primitive signed and unsigned integers negate modulo their stored width.
    /// BigDecimal uses its default half-even context.
    Neg,
    "clumsy.math.neg"
);
marker!(
    /// Clear the floating sign bit, including NaNs. Signed integer MIN
    /// remains MIN (wrapping absolute value); unsigned integers are unchanged.
    /// BigDecimal uses its default half-even context.
    Abs,
    "clumsy.math.abs"
);
marker!(
    /// Return positive zero when ordered x < 0, otherwise retain x.
    /// NaNs, signed zeros and positive infinity are preserved. Integers are supported.
    Relu,
    "clumsy.math.relu"
);
marker!(
    /// Ordered -1/0/+1 (0/1 for unsigned integers). NaNs and either zero
    /// return positive zero; infinities return the corresponding signed one.
    Sign,
    "clumsy.math.sign"
);
marker!(
    /// Least integer not smaller than x. Preserve zero signs and infinities;
    /// NaNs preserve class, not payload. Integers are exact identity.
    /// CPU/CUDA do not flush subnormals.
    Ceil,
    "clumsy.math.ceil"
);
marker!(
    /// Greatest integer not larger than x; otherwise [Ceil]'s contract.
    Floor,
    "clumsy.math.floor"
);
marker!(
    /// Full-domain exponential. Registered decimals use certified half-even
    /// rounding in their stored context, with explicit range/certification failure.
    /// GPU vendor-math uses ordinary vendor exp.
    /// Without it CUDA F32 uses SLEEF in its ordinary range
    /// and Candle's libm adapter for tails; CPU/F64 retain the Candle adapter.
    /// Narrow values compute in F32, with FP8 conversion through F16.
    /// The donor targets one output ULP; zero, infinity and saturation references
    /// are exact. Nonzero subnormals are not flushed.
    /// E5M2 preserves exp(+infinity) but saturates finite-input overflow.
    Exp,
    "clumsy.math.exp"
);
marker!(
    /// Full-domain natural logarithm using vendor math or libm at working precision.
    /// Either zero -> negative infinity, negative nonzero -> NaN, 1 -> +0,
    /// +infinity -> +infinity. E4M3FN saturates infinities; E5M2 preserves them.
    /// Accuracy, narrowing and policy rules otherwise follow Exp.
    Log,
    "clumsy.math.log"
);

marker!(
    /// Full-domain sine in radians for F32/F64. GPU vendor-math uses vendor sin.
    /// Without it targets one output ULP;
    /// preserves signed zero/subnormals; nonfinite inputs produce NaN. CUDA F32
    /// uses three-part FMA reduction for |x| < 125 and F64 for larger inputs.
    /// CPU retains F64 reduction. This is not the bounded RNG SFU helper.
    /// Expansion scalars instead follow [`FloatExpansion`](crate::FloatExpansion)'s
    /// finite-input prototype contract, with no native-scalar ULP promise.
    /// Registered decimals certify final rounding and fail if finite working
    /// precision cannot resolve argument reduction; no native-float ULP bound applies.
    Sin,
    "clumsy.math.sin"
);
marker!(
    /// Full-domain cosine in radians for F32/F64. Same accuracy as Sin;
    /// either zero -> 1, nonfinite inputs -> NaN.
    /// Expansion scalars follow the separate prototype contract described on Sin.
    /// Registered decimals use the same certified finite-capacity contract as Sin.
    Cos,
    "clumsy.math.cos"
);

impl<T: Copy> UnaryOp<T> for Identity {
    type Output = T;
    #[inline(always)]
    fn scalar(&self, x: T) -> T {
        x
    }
    #[inline(always)]
    unsafe fn scalar_into<A: crate::memory::Writable>(
        &self,
        value: impl crate::memory::Memory<T>,
        output: impl crate::memory::Memory<T, Access = A>,
        _scratch: impl crate::memory::Memory<Self::Scratch, Access = crate::memory::ReadWrite>,
    ) where
        T: crate::memory::MemoryValue,
    {
        unsafe {
            value.copy_to(&output, 1);
        }
    }
}
macro_rules! implementations {
    ($ty:ty, $x:ident, $($op:ident => $body:expr),+ $(,)?) => {$(
        impl UnaryOp<$ty> for $op {
            type Output=$ty;
            #[inline(always)] fn scalar(&self,$x:$ty)->$ty {$body}
        }
    )+};
}
// Integer operations are explicit about wrapping, independently of debug mode.
macro_rules! integers {
    ($($ty:ty),+) => {$(implementations!($ty,x,
        Abs=>x.wrapping_abs(), Relu=>if x>0 {x} else {0},
        Sign=>if x>0 {1} else if x<0 {-1} else {0},
        Ceil=>x, Floor=>x);
        impl UnaryOp<$ty> for Neg {
            type Output=$ty;
            #[inline(always)] fn scalar(&self,x:$ty)->$ty {x.wrapping_neg()}
        }
    )+};
}
integers!(i8, i16, i32, i64);
macro_rules! unsigned {
    ($($ty:ty),+) => {$(implementations!($ty,x,
        Abs=>x, Relu=>x, Sign=><$ty>::from(x!=0), Ceil=>x, Floor=>x);
        impl UnaryOp<$ty> for Neg {
            type Output=$ty;
            #[inline(always)] fn scalar(&self,x:$ty)->$ty {x.wrapping_neg()}
        }
    )+};
}
unsigned!(u8, u16, u32, u64);

impl<const N: usize> UnaryOp<crate::BigInteger<N>> for Neg {
    type Output = crate::BigInteger<N>;
    #[inline(always)]
    fn scalar(&self, value: crate::BigInteger<N>) -> Self::Output {
        -value
    }
}

impl<const N: usize, S: crate::DecimalScale> UnaryOp<crate::BigDecimal<N, S>> for Neg {
    type Output = crate::BigDecimal<N, S>;
    #[inline(always)]
    fn scalar(&self, value: Self::Output) -> Self::Output {
        -value
    }
}
impl<const N: usize, S: crate::DecimalScale> UnaryOp<crate::BigDecimal<N, S>> for Abs {
    type Output = crate::BigDecimal<N, S>;
    #[inline(always)]
    fn scalar(&self, value: Self::Output) -> Self::Output {
        value.abs()
    }
}

macro_rules! decimal_unary {
    ($n:literal, $($_rest:tt)*) => {
        implementations!(crate::BigDecimal<$n>, x,
            Relu => if x.coefficient() < crate::BigInteger::ZERO { crate::BigDecimal::ZERO } else { x },
            Sign => match x.coefficient().cmp(&crate::BigInteger::ZERO) {
                core::cmp::Ordering::Less => crate::BigDecimal::NEG_ONE,
                core::cmp::Ordering::Equal => crate::BigDecimal::ZERO,
                core::cmp::Ordering::Greater => crate::BigDecimal::ONE,
            },
            Floor => super::Round(super::RoundMode::Down).scalar(x),
            Ceil => super::Round(super::RoundMode::Up).scalar(x),
        );
    };
}
crate::registered_decimal_widths!(decimal_unary);

// Neg and Abs change only the stored sign bit. LLVM folds a bitcast with XOR or
// AND into floating negation or absolute value, and the PTX instructions those
// lower to need not keep a NaN's payload (SM89 negates 0x7fa1_2345 to
// 0x7fff_ffff). NVPTX therefore does the integer operation where the optimizer
// cannot see it:
// https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#logic-and-shift-instructions
macro_rules! float_bits {
    ($ty:ty,$reg:ident,$sign:expr,$magnitude:expr) => {
        float_bits!(@op $ty,$reg,Neg,"xor",$sign,^);
        float_bits!(@op $ty,$reg,Abs,"and",$magnitude,&);
    };
    (@op $ty:ty,$reg:ident,$op:ident,$instruction:literal,$mask:expr,$host:tt) => {
        impl UnaryOp<$ty> for $op {
            type Output=$ty;
            #[inline(always)] fn scalar(&self,x:$ty)->$ty {
                let bits=x.to_bits();
                #[cfg(clumsy_cuda)]
                {
                    let out;
                    // SAFETY: one integer instruction on registers, with no memory or stack effect.
                    unsafe {
                        core::arch::asm!(concat!($instruction,".b{width} {out}, {bits}, {mask};"),
                            width=const(size_of::<$ty>()*8),out=out($reg) out,bits=in($reg) bits,
                            mask=const $mask,options(pure,nomem,nostack));
                    }
                    <$ty>::from_bits(out)
                }
                #[cfg(not(clumsy_cuda))]
                {<$ty>::from_bits(bits $host $mask)}
            }
        }
    };
}
float_bits!(f32, reg32, 0x8000_0000u32, 0x7fff_ffffu32);
float_bits!(f64, reg64, 0x8000_0000_0000_0000u64, 0x7fff_ffff_ffff_ffffu64);
macro_rules! real {
    ($ty:ty,$module:ident,$exp:path,$sin:path,$cos:path) => {
        implementations!($ty,x,
            Relu=>if x<0. {0.} else {x}, Sign=>if x>0. {1.} else if x<0. {-1.} else {0.},
            Ceil=>core::$module::math::ceil(x), Floor=>core::$module::math::floor(x),
            Exp=>$exp(x), Sin=>$sin(x), Cos=>$cos(x));
    };
}
real!(
    f32,
    f32,
    crate::math::exp_f32,
    crate::math::sin_f32,
    crate::math::cos_f32
);
real!(
    f64,
    f64,
    crate::math::exp_f64,
    crate::math::sin_f64,
    crate::math::cos_f64
);

impl UnaryOp<f32> for Log {
    type Output = f32;
    #[inline(always)]
    fn scalar(&self, x: f32) -> f32 {
        crate::math::log_f32(x)
    }
    // A whole fixed-width loop lets LLVM vectorize libm's scalar polynomial.
    // Splitting into four-lane calls prevents that in the pinned compiler.
    #[cfg(clumsy_wide_packets)]
    #[inline(always)]
    fn vector256(&self, x: crate::Simd256<f32>) -> [f32; 8] {
        let mut values = x.into_buffer();
        for value in &mut values {
            *value = self.scalar(*value);
        }
        values
    }
    #[cfg(clumsy_wide_packets)]
    #[inline(always)]
    fn vector512(&self, x: crate::Simd512<f32>) -> [f32; 16] {
        let mut values = x.into_buffer();
        for value in &mut values {
            *value = self.scalar(*value);
        }
        values
    }
}
implementations!(f64,x,Log=>crate::math::log_f64(x));

macro_rules! narrow_basic {
    ($ty:ty,$mask:expr,$sign:expr) => {implementations!($ty,x,
        Neg=><$ty>::from_bits(x.to_bits()^$sign),
        Abs=><$ty>::from_bits(x.to_bits()&$mask),
        Relu=>if x.to_f32()<0. {<$ty>::from_bits(0)} else {x},
        // Classify storage bits directly, avoiding conversion control flow and
        // preserving zeros, subnormals and NaNs.
        Sign=>if x.to_bits()&$mask==0 || x.is_nan() {<$ty>::ZERO}
            else {<$ty>::from_bits(<$ty>::ONE.to_bits()|(x.to_bits()&$sign))});};
}
narrow_basic!(F16, 0x7fff, 0x8000);
narrow_basic!(BF16, 0x7fff, 0x8000);
narrow_basic!(F8E4M3FN, 0x7f, 0x80);
narrow_basic!(F8E5M2, 0x7f, 0x80);

// Narrow non-activation operations keep their established conversion contract.
macro_rules! narrow {
    ($op:ident,$half:ident,$x:ident,$exception:block $(,$native:ident)?) => {
        impl UnaryOp<F16> for $op {
            type Output=F16;
            #[inline(always)] fn scalar(&self,x:F16)->F16 {
                $(#[cfg(clumsy_hip)]
                if crate::FP16_NATIVE {return F16::from_bits(f16::from_bits(x.to_bits()).$native().to_bits());})?
                $op.$half(x.to_f32()).conv()
            }
        }
        impl UnaryOp<BF16> for $op {
            type Output=BF16;
            #[inline(always)] fn scalar(&self,x:BF16)->BF16 {$op.scalar(x.to_f32()).conv()}
        }
        impl UnaryOp<F8E4M3FN> for $op {
            type Output=F8E4M3FN;
            #[inline(always)] fn scalar(&self,x:F8E4M3FN)->F8E4M3FN {
                let y=$op.scalar(x.to_f32());
                if crate::FP16_NATIVE {y.conv::<F16>().conv()} else {y.conv()}
            }
        }
        impl UnaryOp<F8E5M2> for $op {
            type Output=F8E5M2;
            #[inline(always)] fn scalar(&self,$x:F8E5M2)->F8E5M2 {
                $exception;
                let y=$op.scalar($x.to_f32());
                if crate::FP16_NATIVE {y.conv::<F16>().conv()} else {y.conv()}
            }
        }
    };
}
narrow!(
    Ceil,
    scalar,
    x,
    {
        if x.to_bits() & 0x7f == 0x7c {
            return x;
        }
    },
    ceil
);
narrow!(
    Floor,
    scalar,
    x,
    {
        if x.to_bits() & 0x7f == 0x7c {
            return x;
        }
    },
    floor
);
narrow!(Exp, scalar, x, {
    if x.to_bits() == 0x7c {
        return x;
    }
});
narrow!(Log, scalar, x, {
    if x.to_bits() & 0x7f == 0 {
        return F8E5M2::from_bits(0xfc);
    } else if x.to_bits() == 0x7c {
        return x;
    }
});
