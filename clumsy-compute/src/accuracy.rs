//! Slice diagnostics for the signed binary formats implementing [`FloatConstants`].
//!
//! Requires `alloc`, not `std`. Measurements do not impose an acceptance tolerance.
//! Errors use the reference's local spacing in the input type, not the number of
//! representable values crossed. In particular, widening BF16 inputs to F32 before
//! calling [`ulp_report`] changes the unit to F32 ULPs.
use crate::{
    CastImpl,
    FloatConstants,
};
use alloc::vec::Vec;

/// Inclusive upper bounds; the final histogram bucket contains errors above 32.
/// Bucket zero counts exact finite matches, including opposite signed zeros.
pub const ULP_BUCKET_UPPER_BOUNDS: [f64; 7] = [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0];

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("comparison lengths differ: actual={actual}, reference={reference}")]
pub struct LengthMismatch {
    pub actual: usize,
    pub reference: usize,
}

/// One finite input pair. Values are widened to F64 without narrowing first.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UlpError {
    pub index: usize,
    pub actual: f64,
    pub reference: f64,
    pub absolute_error: f64,
    pub ulps: f64,
}

/// Nearest-rank percentiles: rank `ceil(p * finite_pairs / 100)`, starting at one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UlpPercentiles {
    pub p50: f64,
    pub p90: f64,
    pub p95: f64,
    pub p99: f64,
}

/// All error statistics describe finite input pairs only.
///
/// `finite_pairs + nan_pairs + infinite_pairs == count`. NaN takes precedence
/// when a pair contains both NaN and infinity. Even matching infinities are
/// excluded from the histogram rather than counted as zero error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UlpReport {
    pub count: usize,
    pub finite_pairs: usize,
    pub nan_pairs: usize,
    pub infinite_pairs: usize,
    pub buckets: [usize; ULP_BUCKET_UPPER_BOUNDS.len() + 1],
    pub percentiles: Option<UlpPercentiles>,
    /// Largest ULP error; ties retain the first original slice index.
    pub worst: Option<UlpError>,
    pub max_absolute_error: Option<f64>,
    pub rmse: Option<f64>,
}

/// Compare equal-length slices in the ULPs of `T`, with `reference` as the scale.
///
/// For finite normal references, spacing is `EPSILON * 2^floor(log2(abs(r)))`,
/// clamped to `MIN_SUBNORMAL`; zero and subnormal references use that minimum.
/// This is asymmetric at exponent boundaries: the predecessor of 2 is half a
/// local ULP from 2, while 2 is one local ULP from its predecessor.
///
/// Current supported formats widen exactly to F64: F16, BF16, F32, F64, signed
/// FP8 and FP4. Decimal and expansion scalars do not implement this interface.
/// Statistics use F64 arithmetic; unrepresentable errors are reported as infinity,
/// not discarded. RMSE is scaled to avoid squaring overflow/underflow, but is
/// infinity if an individual absolute error cannot be represented in F64.
///
/// Empty slices and inputs with no finite pairs have absent summary statistics.
/// Length mismatch is an error; input slices are never modified. Exact percentiles
/// use O(n) temporary storage and O(n log n) sorting.
///
/// ```
/// use clumsy_compute::{accuracy::ulp_report, BF16};
/// let actual = [BF16::from_f32(0.060302734375)];
/// let reference = [BF16::from_f32(0.06005859375)];
/// let report = ulp_report(&actual, &reference).unwrap();
/// assert_eq!(report.worst.unwrap().ulps, 1.0);
/// assert_eq!(report.buckets[1], 1);
/// ```
pub fn ulp_report<T>(actual: &[T], reference: &[T]) -> Result<UlpReport, LengthMismatch>
where
    T: FloatConstants + CastImpl<f64>,
{
    if actual.len() != reference.len() {
        return Err(LengthMismatch {
            actual: actual.len(),
            reference: reference.len(),
        });
    }
    let mut report = UlpReport {
        count: actual.len(),
        finite_pairs: 0,
        nan_pairs: 0,
        infinite_pairs: 0,
        buckets: [0; ULP_BUCKET_UPPER_BOUNDS.len() + 1],
        percentiles: None,
        worst: None,
        max_absolute_error: None,
        rmse: None,
    };
    let epsilon: f64 = T::EPSILON.cast_into();
    let minimum: f64 = T::MIN_SUBNORMAL.cast_into();
    let mut errors = Vec::with_capacity(actual.len());
    let mut maximum = 0.0f64;
    let mut scaled_squares = 0.0;
    for (index, (&a, &r)) in actual.iter().zip(reference).enumerate() {
        let a: f64 = a.cast_into();
        let r: f64 = r.cast_into();
        if a.is_nan() || r.is_nan() {
            report.nan_pairs += 1;
            continue;
        }
        if a.is_infinite() || r.is_infinite() {
            report.infinite_pairs += 1;
            continue;
        }
        let absolute_error = (a - r).abs();
        // Clearing the fraction obtains the binade without rounding a logarithm.
        // F64 subnormals yield zero here and take the minimum-spacing branch.
        let binade = f64::from_bits(r.to_bits() & 0x7ff0_0000_0000_0000);
        let spacing = (epsilon * binade).max(minimum);
        let ulps = if absolute_error.is_infinite() {
            // Opposite, large finite F64 inputs may have a representable ULP
            // error even when their unscaled subtraction overflows.
            (a / spacing - r / spacing).abs()
        } else {
            absolute_error / spacing
        };
        let bucket = ULP_BUCKET_UPPER_BOUNDS
            .iter()
            .position(|&upper| ulps <= upper)
            .unwrap_or(ULP_BUCKET_UPPER_BOUNDS.len());
        report.buckets[bucket] += 1;
        errors.push(ulps);
        if report.worst.is_none_or(|worst| ulps > worst.ulps) {
            report.worst = Some(UlpError {
                index,
                actual: a,
                reference: r,
                absolute_error,
                ulps,
            });
        }
        if absolute_error > maximum {
            let ratio = maximum / absolute_error;
            scaled_squares = 1.0 + scaled_squares * ratio * ratio;
            maximum = absolute_error;
        } else if absolute_error > 0.0 && maximum.is_finite() {
            let ratio = absolute_error / maximum;
            scaled_squares += ratio * ratio;
        }
    }
    report.finite_pairs = errors.len();
    if !errors.is_empty() {
        errors.sort_unstable_by(f64::total_cmp);
        let percentile = |p: usize| {
            let rank = (errors.len() / 100) * p + (errors.len() % 100 * p).div_ceil(100);
            errors[rank - 1]
        };
        report.percentiles = Some(UlpPercentiles {
            p50: percentile(50),
            p90: percentile(90),
            p95: percentile(95),
            p99: percentile(99),
        });
        report.max_absolute_error = Some(maximum);
        report.rmse = Some(if maximum.is_infinite() {
            maximum
        } else {
            maximum * libm::sqrt(scaled_squares / errors.len() as f64)
        });
    }
    Ok(report)
}
