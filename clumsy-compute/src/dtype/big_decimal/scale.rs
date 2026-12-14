use super::{
    DecimalError,
    DecimalScale,
};

pub trait Base: Copy + Ord + core::fmt::Debug + TryFrom<i128> + 'static {
    const ZERO: Self;
    const MIN: Self;
    const MAX: Self;
    const MAX_COUNT: usize;
    fn from_count(value: usize) -> Self;
    fn add(self, rhs: Self) -> (Self, i32);
    fn sub(self, rhs: Self) -> (Self, i32);
    fn distance(self, rhs: Self) -> Option<usize>;
    fn text_scale(self) -> i128;
}

macro_rules! scales {
    ($($ty:ty),+ $(,)?) => { $(
        impl Base for $ty {
            const ZERO: Self = 0;
            const MIN: Self = Self::MIN;
            const MAX: Self = Self::MAX;
            const MAX_COUNT: usize = Self::MAX as usize;
            fn from_count(value: usize) -> Self { value as Self }
            fn add(self, rhs: Self) -> (Self, i32) {
                let (value, overflow) = self.overflowing_add(rhs);
                (value, if !overflow { 0 } else if self >= 0 { 1 } else { -1 })
            }
            fn sub(self, rhs: Self) -> (Self, i32) {
                let (value, overflow) = self.overflowing_sub(rhs);
                (value, if !overflow { 0 } else if self >= 0 { 1 } else { -1 })
            }
            fn distance(self, rhs: Self) -> Option<usize> { usize::try_from(self.abs_diff(rhs)).ok() }
            fn text_scale(self) -> i128 { self as i128 }
        }
        impl DecimalScale for $ty {}
    )+ };
}
scales!(i32, i64);

/// A native scale plus signed overflow words. Rounding can bring an intermediate
/// scale back into range, so only the final scale is checked. I32 calculations
/// use I32 operations, rather than an unconditional I64/I128 working scale.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(super) struct Scale<S: DecimalScale> {
    high: i32,
    low: S,
}

impl<S: DecimalScale> Scale<S> {
    pub fn new(value: S) -> Self {
        Self { high: 0, low: value }
    }
    pub fn add(mut self, value: S) -> Self {
        let (low, carry) = self.low.add(value);
        self.low = low;
        self.high += carry;
        self
    }
    pub fn sub(mut self, value: S) -> Self {
        let (low, carry) = self.low.sub(value);
        self.low = low;
        self.high += carry;
        self
    }
    pub fn offset(mut self, mut count: usize, subtract: bool) -> Self {
        // Counts derive from coefficient storage, never the raw scale range.
        while count != 0 {
            let part = count.min(S::MAX_COUNT);
            let value = S::from_count(part);
            self = if subtract { self.sub(value) } else { self.add(value) };
            count -= part;
        }
        self
    }
    pub fn finish(self) -> Result<S, DecimalError> {
        if self.high == 0 {
            Ok(self.low)
        } else {
            Err(DecimalError::ScaleOverflow)
        }
    }
    /// A nonnegative distance, or None when it cannot fit a storage index.
    pub fn distance(self, lower: Self) -> Option<usize> {
        if self < lower {
            return None;
        }
        if self.high == lower.high {
            return self.low.distance(lower.low);
        }
        let tail = S::MAX.distance(lower.low)?;
        let head = self.low.distance(S::MIN)?;
        let mut result = tail.checked_add(1)?.checked_add(head)?;
        let spans = (self.high - lower.high - 1) as usize;
        if spans != 0 {
            let width = S::MAX.distance(S::MIN)?.checked_add(1)?;
            result = result.checked_add(width.checked_mul(spans)?)?;
        }
        Some(result)
    }
}
