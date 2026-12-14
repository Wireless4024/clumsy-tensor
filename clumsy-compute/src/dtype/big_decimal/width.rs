//! Stored coefficients and guard values share signed limb transport, not a rounding policy.
use super::{
    BigDecimal,
    BigInteger,
    DecimalError,
    MathContext,
};
use crate::memory::Memory;

fn sign_word(high: u32) -> u32 {
    ((high as i32) >> 31) as u32
}

impl<const N: usize> BigDecimal<N> {
    /// Load the coefficient with sign extension and preserve the stored scale.
    /// This streams the fields rather than loading a whole decimal from device memory.
    /// # Safety
    /// `source` must address one initialized, U32-aligned stored decimal.
    #[inline(always)]
    pub unsafe fn load_widened_parts<const A: usize>(source: impl Memory<Self>) -> (BigInteger<A>, i32) {
        const {
            assert!(N > 0 && A >= N, "decimal widening coefficient widths");
        }
        let source = source.cast::<u32>();
        let mut coefficient = BigInteger::<A>::ZERO;
        source.copy_to(&coefficient.limbs.as_mut_ptr(), N);
        let sign = sign_word(coefficient.limbs[N - 1]);
        coefficient.limbs[N..].fill(sign);
        (coefficient, source.get(N) as i32)
    }

    /// Widen both stored parts exactly, without normalizing or rounding.
    pub fn widen<const A: usize>(self) -> BigDecimal<A, i64> {
        // SAFETY: self is an initialized stored decimal for the duration of the load.
        let (coefficient, scale) = unsafe { Self::load_widened_parts::<A>(&self as *const _) };
        BigDecimal::from_parts(coefficient, i64::from(scale))
    }
}

/// Low limbs represent the same signed integer only if every discarded limb
/// equals the sign extension of the last retained limb.
pub(super) fn coefficient<const N: usize, const A: usize>(
    source: &BigInteger<A>,
) -> Result<BigInteger<N>, DecimalError> {
    const {
        assert!(N > 0 && A >= N, "decimal narrowing coefficient widths");
    }
    let sign = sign_word(source.limbs[N - 1]);
    if !source.limbs[N..].iter().all(|&word| word == sign) {
        return Err(DecimalError::CoefficientOverflow);
    }
    let mut low = BigInteger::<N>::ZERO;
    unsafe {
        Memory::copy_to(&source.limbs.as_ptr(), &low.limbs.as_mut_ptr(), N);
    }
    Ok(low)
}

impl<const A: usize> BigDecimal<A, i64> {
    /// Require the coefficient to fit **before** rounding, then apply the stored
    /// context. If restoring zeros at the I32 scale floor alone makes it too wide,
    /// report `ScaleOverflow` rather than `CoefficientOverflow`.
    pub fn narrow_then_round<const N: usize>(self, context: &MathContext) -> Result<BigDecimal<N>, DecimalError> {
        let (low, scale) = if self.scale() < i64::from(i32::MIN) {
            coefficient::<N, A>(&self.coefficient)?;
            let restored = self
                .exact_rescale(i64::from(i32::MIN))
                .map_err(DecimalError::below_scale_floor)?;
            (
                coefficient(&restored.coefficient).map_err(DecimalError::below_scale_floor)?,
                i32::MIN,
            )
        } else {
            let scale = i32::try_from(self.scale()).map_err(|_| DecimalError::ScaleOverflow)?;
            (coefficient(&self.coefficient)?, scale)
        };
        BigDecimal::from_parts(low, scale).round(context)
    }

    /// Round an accumulator to the destination's default precision **before**
    /// checking that its parts fit. The final stored-context check also applies
    /// after any exact re-expression at the scale floor.
    #[inline(always)]
    pub fn round_then_narrow<const N: usize>(self) -> Result<BigDecimal<N>, DecimalError> {
        let context = BigDecimal::<N>::default_context();
        self.round(&context)?.narrow_then_round(&context)
    }
}
