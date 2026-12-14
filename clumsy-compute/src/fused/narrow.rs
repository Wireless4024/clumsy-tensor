//! Narrow arithmetic owns its working precision; conversions keep their existing policy.
//! Source basis: kernel-support fp16.rs, bf16.rs and fp8.rs. BF16 deliberately
//! keeps F32 working precision on BOTH targets, as required by the compute design.
//! <https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#half-precision-floating-point-instructions-fma>
use crate::{
    BF16,
    BF16x2,
    Cast,
    F8E4M3FN,
    F8E4M3FNx2,
    F8E4M3FNx4,
    F8E5M2,
    F8E5M2x2,
    F8E5M2x4,
    F16,
    F16x2,
    FloatConstants,
    FusedMulAdd,
    Packed,
    Scalar,
};
use core::ops::{
    Add,
    Mul,
    Neg,
    Sub,
};

// Gather independent output lanes in order, retaining the array construction
// used by narrow FMA rather than mutating an input's working array.
#[inline(always)]
fn map_lanes3<P, T: Scalar, const N: usize>(a: P, b: P, c: P, mut operation: impl FnMut(T, T, T) -> T) -> P
where
    P: Packed<Base = T, Lanes = [T; N]>,
{
    let a = a.lanes();
    let b = b.lanes();
    let c = c.lanes();
    P::from_lanes(core::array::from_fn(
        #[inline(always)]
        |i| operation(a[i], b[i], c[i]),
    ))
}

// Visit the low pair before the high pair without unpacking their scalar lanes.
// FP8 Approx can therefore retain its native F16x2 working arithmetic.
#[inline(always)]
fn map_halves3(a: u32, b: u32, c: u32, mut operation: impl FnMut(u16, u16, u16) -> u16) -> u32 {
    let low = operation(a as u16, b as u16, c as u16);
    let high = operation((a >> 16) as u16, (b >> 16) as u16, (c >> 16) as u16);
    u32::from(low) | (u32::from(high) << 16)
}

// Keep the public packed value a u32; this private LLVM vector lets AMD
// select packed half instructions (or scalar half on older processors).
#[cfg(clumsy_hip)]
#[derive(Clone, Copy)]
#[repr(simd)]
struct Half2([f16; 2]);
#[cfg(clumsy_hip)]
const _: () = {
    assert!(cfg!(target_endian = "little"));
    assert!(size_of::<Half2>() == 4);
    assert!(align_of::<Half2>() == 4);
};

#[inline(always)]
fn fp16_mul_add<T: FusedMulAdd>(a: T, b: T, c: T) -> T {
    clumsy_compute_macros::clumsy_config_select! {
        /// Ordinary FP16 FMA: Full uses F64 on the portable path; Approx uses F32.
        /// Native half stays native under either choice. Fma operation policies are independent.
        ["clumsy.fp16.fma.policy", "clumsy.math.fma.policy", "clumsy.math.policy"];
        #[default]
        Full=>{a.mul_add_full(b,c)},
        Approx=>{a.mul_add_approx(b,c)},
    }
}
impl F16 {
    /// Binary16 fused rounding, the Full leaf.
    /// Uses native half FMA when enabled for the compiled target, otherwise the
    /// existing F64 FMA followed by direct nearest/even half conversion.
    /// NaN class is preserved, not payload/sign/signaling state.
    ///
    /// ```
    /// use clumsy_compute::F16;
    /// let a = F16::from_bits(0x3c01);
    /// let b = F16::from_bits(0x3e00);
    /// let c = F16::from_bits(0x8001);
    /// assert_eq!(a.mul_add_full(b, c).to_bits(), 0x3e01);
    /// ```
    #[inline(always)]
    pub fn mul_add_full(self, multiplier: Self, addend: Self) -> Self {
        #[cfg(clumsy_hip)]
        if crate::FP16_NATIVE {
            return Self::from_bits(
                f16::from_bits(self.to_bits())
                    .mul_add(f16::from_bits(multiplier.to_bits()), f16::from_bits(addend.to_bits()))
                    .to_bits(),
            );
        }
        cfg_if::cfg_if! {
            if #[cfg(clumsy_cuda_cap = "half_arithmetic")] {
                Self::from_bits(unsafe { clumsy_gpu_intrinsics::nvvm::fma_rn_f16(
                    self.to_bits(), multiplier.to_bits(), addend.to_bits()) })
            } else if #[cfg(any(
                all(target_arch = "aarch64", target_feature = "fp16"),
                all(target_arch = "x86_64", target_feature = "avx512fp16"),
                all(target_arch = "riscv64", target_feature = "zfh"),
            ))] {
                let a = f16::from_bits(self.to_bits());
                Self::from_bits(a.mul_add(f16::from_bits(multiplier.to_bits()), f16::from_bits(addend.to_bits())).to_bits())
            } else {
                // Half products have <=22 significant bits. F64 retains every
                // bit capable of distinguishing half midpoints for these inputs;
                // this is not a blanket F64-emulation rule for BF16 or F32.
                core::f64::math::mul_add(self.conv(), multiplier.conv(), addend.conv()).conv()
            }
        }
    }

    /// Permit F32-working FMA before half conversion, the Approx leaf.
    /// Native-half targets retain [`Self::mul_add_full`]; only the portable
    /// fallback accepts double rounding at half-way boundaries. This remains
    /// fused in the working format.
    ///
    /// ```
    /// use clumsy_compute::{F16, FP16_NATIVE};
    /// let a = F16::from_bits(0x3c01);
    /// let b = F16::from_bits(0x3e00);
    /// let c = F16::from_bits(0x8001);
    /// assert_eq!(a.mul_add_approx(b, c).to_bits(), if FP16_NATIVE { 0x3e01 } else { 0x3e02 });
    /// ```
    #[inline(always)]
    pub fn mul_add_approx(self, multiplier: Self, addend: Self) -> Self {
        if crate::FP16_NATIVE {
            self.mul_add_full(multiplier, addend)
        } else {
            core::f32::math::mul_add(self.conv(), multiplier.conv(), addend.conv()).conv()
        }
    }
}
impl FusedMulAdd for F16 {
    #[inline(always)]
    fn mul_add(self, multiplier: Self, addend: Self) -> Self {
        fp16_mul_add(self, multiplier, addend)
    }
    #[inline(always)]
    fn mul_add_full(self, multiplier: Self, addend: Self) -> Self {
        F16::mul_add_full(self, multiplier, addend)
    }
    #[inline(always)]
    fn mul_add_approx(self, multiplier: Self, addend: Self) -> Self {
        F16::mul_add_approx(self, multiplier, addend)
    }
}
impl FusedMulAdd for F16x2 {
    #[inline(always)]
    fn mul_add(self, multiplier: Self, addend: Self) -> Self {
        fp16_mul_add(self, multiplier, addend)
    }
    /// Lane-wise Approx on the portable path; native half FMA stays Full.
    #[inline(always)]
    fn mul_add_approx(self, multiplier: Self, addend: Self) -> Self {
        if crate::FP16_NATIVE {
            return self.mul_add_full(multiplier, addend);
        }
        map_lanes3(
            self,
            multiplier,
            addend,
            #[inline(always)]
            |a, b, c| a.mul_add_approx(b, c),
        )
    }
    #[inline(always)]
    fn mul_add_full(self, multiplier: Self, addend: Self) -> Self {
        #[cfg(clumsy_hip)]
        if crate::FP16_NATIVE {
            unsafe {
                use core::mem::transmute;
                let value = core::intrinsics::simd::simd_fma(
                    transmute::<u32, Half2>(self.to_bits()),
                    transmute::<u32, Half2>(multiplier.to_bits()),
                    transmute::<u32, Half2>(addend.to_bits()),
                );
                return Self::from_bits(transmute::<Half2, u32>(value));
            }
        }
        cfg_if::cfg_if! {
            if #[cfg(clumsy_cuda_cap = "half_arithmetic")] {
                Self::from_bits(unsafe { clumsy_gpu_intrinsics::nvvm::fma_rn_f16x2(
                    self.to_bits(), multiplier.to_bits(), addend.to_bits()) })
            } else {
                map_lanes3(self, multiplier, addend, #[inline(always)] |a, b, c| a.mul_add_full(b, c))
            }
        }
    }
}
impl FusedMulAdd for BF16 {
    /// Fused in F32, then rounded to BF16. This intentionally is not the
    /// single-BF16-rounding contract of PTX fma.rn.bf16.
    #[inline(always)]
    fn mul_add_full(self, multiplier: Self, addend: Self) -> Self {
        core::f32::math::mul_add(self.conv(), multiplier.conv(), addend.conv()).conv()
    }
}
impl FusedMulAdd for BF16x2 {
    #[inline(always)]
    fn mul_add_full(self, multiplier: Self, addend: Self) -> Self {
        map_lanes3(
            self,
            multiplier,
            addend,
            #[inline(always)]
            |a, b, c| a.mul_add_full(b, c),
        )
    }
}
#[inline(always)]
fn fp8_mul_add<T: FusedMulAdd>(a: T, b: T, c: T) -> T {
    clumsy_compute_macros::clumsy_config_select! {
        /// Ordinary FP8 FMA and FMA-backed operators: Full uses F32; Approx may use native half.
        /// Fma operation policies and non-FMA operators are independent.
        ["clumsy.fp8.fma.policy", "clumsy.math.fma.policy", "clumsy.math.policy"];
        #[default]
        Full=>{a.mul_add_full(b,c)},
        Approx=>{a.mul_add_approx(b,c)},
    }
}
// Full rounds directly from F32. Approx retains native packed-half execution
// where available, and otherwise uses the same F32 leaf.
macro_rules! fp8_working_fma {
    ($ty:ty,$working:ty,$full:expr) => {
        impl FusedMulAdd for $ty {
            #[inline(always)]
            fn mul_add(self, multiplier: Self, addend: Self) -> Self {
                fp8_mul_add(self, multiplier, addend)
            }
            #[inline(always)]
            fn mul_add_full(self, multiplier: Self, addend: Self) -> Self {
                $full(self, multiplier, addend)
            }
            #[inline(always)]
            fn mul_add_approx(self, multiplier: Self, addend: Self) -> Self {
                if crate::FP16_NATIVE {
                    self.conv::<$working>()
                        .mul_add_approx(multiplier.conv(), addend.conv())
                        .conv()
                } else {
                    $full(self, multiplier, addend)
                }
            }
        }
    };
}
fp8_working_fma!(F8E4M3FN, F16, |a: Self, b: Self, c: Self| {
    core::f32::math::mul_add(a.to_f32(), b.to_f32(), c.to_f32()).conv()
});
fp8_working_fma!(F8E5M2, F16, |a: Self, b: Self, c: Self| {
    core::f32::math::mul_add(a.to_f32(), b.to_f32(), c.to_f32()).conv()
});
fp8_working_fma!(F8E4M3FNx2, F16x2, |a: Self, b: Self, c: Self| {
    map_lanes3(
        a,
        b,
        c,
        #[inline(always)]
        |a, b, c| a.mul_add_full(b, c),
    )
});
fp8_working_fma!(F8E5M2x2, F16x2, |a: Self, b: Self, c: Self| {
    map_lanes3(
        a,
        b,
        c,
        #[inline(always)]
        |a, b, c| a.mul_add_full(b, c),
    )
});
macro_rules! quad_fma {
    ($quad:ty, $pair:ty) => {
        impl FusedMulAdd for $quad {
            #[inline(always)]
            fn mul_add(self, multiplier: Self, addend: Self) -> Self {
                fp8_mul_add(self, multiplier, addend)
            }
            #[inline(always)]
            fn mul_add_full(self, multiplier: Self, addend: Self) -> Self {
                Self::from_bits(map_halves3(
                    self.to_bits(),
                    multiplier.to_bits(),
                    addend.to_bits(),
                    #[inline(always)]
                    |a, b, c| {
                        <$pair>::from_bits(a)
                            .mul_add_full(<$pair>::from_bits(b), <$pair>::from_bits(c))
                            .to_bits()
                    },
                ))
            }
            #[inline(always)]
            fn mul_add_approx(self, multiplier: Self, addend: Self) -> Self {
                Self::from_bits(map_halves3(
                    self.to_bits(),
                    multiplier.to_bits(),
                    addend.to_bits(),
                    #[inline(always)]
                    |a, b, c| {
                        <$pair>::from_bits(a)
                            .mul_add_approx(<$pair>::from_bits(b), <$pair>::from_bits(c))
                            .to_bits()
                    },
                ))
            }
        }
    };
}
quad_fma!(F8E4M3FNx4, F8E4M3FNx2);
quad_fma!(F8E5M2x4, F8E5M2x2);

// The support FMA identities retain signed zero. CPU F16 basic binary operations
// can use F32 directly without the FMA fallback's wider working precision.
macro_rules! fma_operators {
    ($ty:ty, $fma:ident, $one:expr, $negative_one:expr, $negative_zero:expr) => {
        fma_operators!(
            $ty,
            $fma,
            $one,
            $negative_one,
            $negative_zero,
            |a: Self, b: Self| a.$fma(b, $negative_zero)
        );
    };
    ($ty:ty, $fma:ident, $one:expr, $negative_one:expr, $negative_zero:expr,$multiply:expr) => {
        impl Add for $ty {
            type Output = Self;
            #[inline(always)]
            fn add(self, rhs: Self) -> Self {
                self.$fma($one, rhs)
            }
        }
        impl Sub for $ty {
            type Output = Self;
            #[inline(always)]
            fn sub(self, rhs: Self) -> Self {
                rhs.$fma($negative_one, self)
            }
        }
        impl Mul for $ty {
            type Output = Self;
            #[inline(always)]
            fn mul(self, rhs: Self) -> Self {
                $multiply(self, rhs)
            }
        }
    };
}
cfg_if::cfg_if! {
    if #[cfg(clumsy_cuda)] {
        fma_operators!(F16,mul_add,F16::ONE,F16::NEG_ONE,F16::NEG_ZERO);
        fma_operators!(F16x2,mul_add,F16x2::splat(F16::ONE),F16x2::splat(F16::NEG_ONE),F16x2::splat(F16::NEG_ZERO));
    } else {
        macro_rules! half_binary {
            ($trait:ident,$method:ident,$operator:tt,$simd:ident) => {
                impl $trait for F16 {
                    type Output=Self;
                    #[inline(always)] fn $method(self,rhs:Self)->Self {
                        #[cfg(clumsy_hip)]
                        if crate::FP16_NATIVE {
                            return Self::from_bits((f16::from_bits(self.to_bits()) $operator f16::from_bits(rhs.to_bits())).to_bits());
                        }
                        cfg_if::cfg_if! {
                            if #[cfg(any(
                                all(target_arch = "aarch64", target_feature = "fp16"),
                                all(target_arch = "x86_64", target_feature = "avx512fp16"),
                                all(target_arch = "riscv64", target_feature = "zfh"),
                            ))] {
                                Self::from_bits((f16::from_bits(self.to_bits()) $operator f16::from_bits(rhs.to_bits())).to_bits())
                            } else { (self.conv::<f32>() $operator rhs.conv::<f32>()).conv() }
                        }
                    }
                }
                impl $trait for F16x2 {
                    type Output=Self;
                    #[inline(always)] fn $method(self,rhs:Self)->Self {
                        #[cfg(clumsy_hip)]
                        if crate::FP16_NATIVE {
                            unsafe {
                                use core::mem::transmute;
                                let value=core::intrinsics::simd::$simd(transmute::<u32,Half2>(self.to_bits()),transmute::<u32,Half2>(rhs.to_bits()));
                                return Self::from_bits(transmute::<Half2,u32>(value));
                            }
                        }
                        crate::Packed::map_lanes2(self,rhs,#[inline(always)] |a,b|a $operator b)
                    }
                }
            };
        }
        half_binary!(Add,add,+,simd_add);half_binary!(Sub,sub,-,simd_sub);half_binary!(Mul,mul,*,simd_mul);
    }
}
fma_operators!(BF16, mul_add_full, BF16::ONE, BF16::NEG_ONE, BF16::NEG_ZERO);
fma_operators!(
    BF16x2,
    mul_add_full,
    BF16x2::splat(BF16::ONE),
    BF16x2::splat(BF16::NEG_ONE),
    BF16x2::splat(BF16::NEG_ZERO)
);
macro_rules! fp8_operators {
    ($ty:ty,$base:ty) => {
        fma_operators!(
            $ty,
            mul_add,
            <$ty>::splat(<$base>::ONE),
            <$ty>::splat(<$base>::NEG_ONE),
            <$ty>::splat(<$base>::NEG_ZERO)
        );
    };
}
// FP8 products are exact in F32 (at most eight significant bits, with
// exponents well inside F32). Only native-half targets retain the intermediate
// half rounding; portable execution rounds directly from F32 to FP8.
fma_operators!(
    F8E4M3FN,
    mul_add,
    F8E4M3FN::ONE,
    F8E4M3FN::NEG_ONE,
    F8E4M3FN::NEG_ZERO,
    |a: Self, b: Self| if crate::FP16_NATIVE {
        (a.conv::<F16>() * b.conv::<F16>()).conv()
    } else {
        (a.to_f32() * b.to_f32()).conv()
    }
);
fma_operators!(
    F8E5M2,
    mul_add,
    F8E5M2::ONE,
    F8E5M2::NEG_ONE,
    F8E5M2::NEG_ZERO,
    |a: Self, b: Self| if crate::FP16_NATIVE {
        (a.conv::<F16>() * b.conv::<F16>()).conv()
    } else {
        (a.to_f32() * b.to_f32()).conv()
    }
);
fp8_operators!(F8E4M3FNx2, F8E4M3FN);
fp8_operators!(F8E4M3FNx4, F8E4M3FN);
fp8_operators!(F8E5M2x2, F8E5M2);
fp8_operators!(F8E5M2x4, F8E5M2);

macro_rules! signs {
    ($ty:ty,$mask:expr) => {
        impl Neg for $ty {
            type Output = Self;
            #[inline(always)]
            fn neg(self) -> Self {
                Self::from_bits(self.to_bits() ^ $mask)
            }
        }
        impl $ty {
            /// Clear each lane's sign bit, preserving magnitude and NaN payloads.
            #[inline(always)]
            pub const fn abs(self) -> Self {
                Self::from_bits(self.to_bits() & !$mask)
            }
        }
    };
}
signs!(F16, 0x8000u16);
signs!(BF16, 0x8000u16);
signs!(F16x2, 0x8000_8000u32);
signs!(BF16x2, 0x8000_8000u32);
signs!(F8E4M3FN, 0x80u8);
signs!(F8E5M2, 0x80u8);
signs!(F8E4M3FNx2, 0x8080u16);
signs!(F8E5M2x2, 0x8080u16);
signs!(F8E4M3FNx4, 0x8080_8080u32);
signs!(F8E5M2x4, 0x8080_8080u32);
