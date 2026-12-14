//! Shared floating reference comparisons for non-text model qualification.
#![allow(dead_code)]

use anyhow::{
    Result,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    Tensor,
};
use std::fmt;

/// A reference comparison permits dtype-sized arithmetic variation. Internal
/// consistency and exact checks retain their separate, tighter contracts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Budget {
    Reference,
    /// A declared BF16 rounding boundary subsequently widened/scaled in F32.
    /// Measure its original F32 values; do not narrow them to obtain a pass.
    Bf16DerivedReference,
    SameImplementation,
    Exact,
}

/// BF16 spacing above one. Two epsilons permit a few local rounding steps;
/// the independent relative-L2 limit bounds accumulated tensor drift.
pub const BF16_EPSILON: f64 = 1.0 / 128.0;
pub const BF16_RELATIVE_TOLERANCE: f64 = 2.0 * BF16_EPSILON;
pub const BF16_RELATIVE_L2_LIMIT: f64 = 0.01;
pub const BF16_HARD_MULTIPLIER: f64 = 2.0;
const BF16_OUTLIER_DENOMINATOR: usize = 1000;
const F32_TOLERANCE: f32 = 3e-5;

#[derive(Clone, Copy, Debug)]
pub struct Discrepancy {
    pub index: usize,
    pub actual: f32,
    pub expected: f32,
    pub error: f64,
    pub allowed: f64,
    pub ratio: f64,
}

#[derive(Clone, Debug)]
pub struct Comparison {
    pub dtype: DType,
    pub budget: Budget,
    pub elements: usize,
    pub different: usize,
    pub outside: usize,
    pub allowed_outliers: usize,
    pub hard_outside: usize,
    pub hard_multiplier: f64,
    pub max_abs: f64,
    pub relative_l2: f64,
    pub reference_rms: f64,
    pub absolute_tolerance: f64,
    pub relative_tolerance: f64,
    pub relative_l2_limit: Option<f64>,
    pub max_bf16_steps: Option<u32>,
    pub worst: Option<Discrepancy>,
}

impl Comparison {
    pub fn passed(&self) -> bool {
        self.outside <= self.allowed_outliers
            && self.hard_outside == 0
            && self.relative_l2_limit.is_none_or(|limit| self.relative_l2 <= limit)
    }
}

impl fmt::Display for Comparison {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let aggregate_failed = self.relative_l2_limit.is_some_and(|limit| self.relative_l2 > limit);
        let status = match (
            self.hard_outside != 0,
            self.outside > self.allowed_outliers,
            aggregate_failed,
        ) {
            (true, _, true) => "FAIL(hard_error+relative_l2)",
            (true, _, false) => "FAIL(hard_error)",
            (false, true, true) => "FAIL(tail_count+relative_l2)",
            (false, true, false) => "FAIL(tail_count)",
            (false, false, true) => "FAIL(relative_l2)",
            (false, false, false) if self.outside != 0 => "PASS(bounded_tail)",
            (false, false, false) => "PASS",
        };
        write!(
            f,
            "{:?} {:?}: {} outside={}/{} allowed_outliers={} hard_outside={} different={} max_abs={:.6e} relative_l2={:.6}% atol={:.6e} rtol={:.6}% hard_multiplier={:.1}",
            self.dtype,
            self.budget,
            status,
            self.outside,
            self.elements,
            self.allowed_outliers,
            self.hard_outside,
            self.different,
            self.max_abs,
            self.relative_l2 * 100.0,
            self.absolute_tolerance,
            self.relative_tolerance * 100.0,
            self.hard_multiplier
        )?;
        if let Some(limit) = self.relative_l2_limit {
            write!(f, " relative_l2_limit={:.3}%", limit * 100.0)?;
        }
        if let Some(steps) = self.max_bf16_steps {
            write!(f, " max_bf16_steps={steps}")?;
        }
        if let Some(worst) = &self.worst {
            write!(
                f,
                " worst_index={} actual={:.9e} expected={:.9e} error={:.6e} allowed={:.6e} hard_allowed={:.6e} budget_ratio={:.4}",
                worst.index,
                worst.actual,
                worst.expected,
                worst.error,
                worst.allowed,
                worst.allowed * self.hard_multiplier,
                worst.ratio
            )?;
        }
        Ok(())
    }
}

/// Validate shape and physical dtype before widening values for measurement.
/// Nonfinite values are always errors, including in diagnostic-only callers.
pub async fn compare(actual: &Tensor, expected: &Tensor) -> Result<Comparison> {
    compare_with(actual, expected, Budget::Reference).await
}

pub async fn compare_with(actual: &Tensor, expected: &Tensor, budget: Budget) -> Result<Comparison> {
    ensure!(
        actual.shape() == expected.shape(),
        "reference shape mismatch {:?} versus {:?}",
        actual.shape(),
        expected.shape()
    );
    ensure!(
        actual.dtype() == expected.dtype(),
        "reference dtype mismatch {:?} versus {:?}",
        actual.dtype(),
        expected.dtype()
    );
    let dtype = actual.dtype();
    ensure!(
        matches!(dtype, DType::BF16 | DType::F32),
        "unsupported floating reference dtype {dtype:?}"
    );
    let a = actual
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F32)
        .await?
        .contiguous()
        .await?;
    let b = expected
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F32)
        .await?
        .contiguous()
        .await?;
    compare_values_with(dtype, &a.as_slice::<f32>()?, &b.as_slice::<f32>()?, budget)
}

/// Compare host values expanded from the indicated physical tensor dtype.
pub fn compare_values(dtype: DType, actual: &[f32], expected: &[f32]) -> Result<Comparison> {
    compare_values_with(dtype, actual, expected, Budget::Reference)
}

pub fn compare_values_with(dtype: DType, actual: &[f32], expected: &[f32], budget: Budget) -> Result<Comparison> {
    ensure!(
        actual.len() == expected.len(),
        "reference element count mismatch {} versus {}",
        actual.len(),
        expected.len()
    );
    ensure!(
        matches!(dtype, DType::BF16 | DType::F32),
        "unsupported floating reference dtype {dtype:?}"
    );
    ensure!(
        budget != Budget::Bf16DerivedReference || dtype == DType::F32,
        "BF16-derived reference budget requires physical F32 tensors"
    );
    for (index, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        ensure!(
            a.is_finite() && b.is_finite(),
            "nonfinite reference comparison at {index}: actual={a}, expected={b}"
        );
        if dtype == DType::BF16 {
            ensure!(
                (a.to_bits() | b.to_bits()) & 0xffff == 0,
                "non-BF16 host value in BF16 comparison at {index}"
            );
        }
    }
    let reference_squared: f64 = expected.iter().map(|&b| f64::from(b).powi(2)).sum();
    let reference_rms = if expected.is_empty() {
        0.0
    } else {
        (reference_squared / expected.len() as f64).sqrt()
    };
    let bf16_reference =
        (dtype == DType::BF16 && budget == Budget::Reference) || budget == Budget::Bf16DerivedReference;
    let (absolute_tolerance, relative_tolerance, relative_l2_limit) = if budget == Budget::Exact {
        (0.0, 0.0, None)
    } else if bf16_reference {
        // A rare large activation must not inflate the cancellation allowance
        // enough to hide damaged smaller features. The upper-quartile cap
        // also leaves a cancellation allowance for ordinary half-zero ReLU
        // outputs. Sparse outlier-only and all-zero tensors retain zero floor.
        let mut magnitudes: Vec<_> = expected.iter().map(|value| value.abs()).collect();
        let upper_quartile = if magnitudes.is_empty() {
            0.0
        } else {
            let index = 3 * (magnitudes.len() - 1) / 4;
            f64::from(*magnitudes.select_nth_unstable_by(index, f32::total_cmp).1)
        };
        let scale = reference_rms.min(upper_quartile);
        (
            BF16_RELATIVE_TOLERANCE * scale,
            BF16_RELATIVE_TOLERANCE,
            Some(BF16_RELATIVE_L2_LIMIT),
        )
    } else {
        (f64::from(F32_TOLERANCE), f64::from(F32_TOLERANCE), None)
    };
    let mut result = Comparison {
        dtype,
        budget,
        elements: actual.len(),
        different: 0,
        outside: 0,
        // One small slip must not reject an otherwise close small tensor.
        // Larger tensors may have at most 0.1% bounded nominal overruns.
        allowed_outliers: if bf16_reference && !actual.is_empty() {
            (actual.len() / BF16_OUTLIER_DENOMINATOR).max(1)
        } else {
            0
        },
        hard_outside: 0,
        hard_multiplier: if bf16_reference { BF16_HARD_MULTIPLIER } else { 1.0 },
        max_abs: 0.0,
        relative_l2: 0.0,
        reference_rms,
        absolute_tolerance,
        relative_tolerance,
        relative_l2_limit,
        max_bf16_steps: (dtype == DType::BF16).then_some(0),
        worst: None,
    };
    let mut error_squared = 0.0;
    for (index, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        let error = (f64::from(a) - f64::from(b)).abs();
        // Preserve the previous F32 predicate, including its F32 arithmetic.
        let (allowed, outside) = if !bf16_reference && budget != Budget::Exact {
            let allowed = F32_TOLERANCE + F32_TOLERANCE * b.abs();
            (f64::from(allowed), (a - b).abs() > allowed)
        } else {
            let allowed = absolute_tolerance + relative_tolerance * f64::from(b).abs();
            (allowed, error > allowed)
        };
        result.different += usize::from(a != b);
        result.outside += usize::from(outside);
        result.hard_outside += usize::from(if bf16_reference {
            error > allowed * BF16_HARD_MULTIPLIER
        } else {
            outside
        });
        result.max_abs = result.max_abs.max(error);
        error_squared += error * error;
        if let Some(maximum) = &mut result.max_bf16_steps {
            let ordered = |value: f32| {
                let code = value.to_bits() >> 16;
                if code & 0x8000 != 0 {
                    0x8000 - (code & 0x7fff)
                } else {
                    0x8000 + code
                }
            };
            *maximum = (*maximum).max(ordered(a).abs_diff(ordered(b)));
        }
        let ratio = if allowed > 0.0 {
            error / allowed
        } else if error == 0.0 {
            0.0
        } else {
            f64::INFINITY
        };
        if error != 0.0 && result.worst.is_none_or(|value| ratio > value.ratio) {
            result.worst = Some(Discrepancy {
                index,
                actual: a,
                expected: b,
                error,
                allowed,
                ratio,
            });
        }
    }
    result.relative_l2 = if reference_squared > 0.0 {
        (error_squared / reference_squared).sqrt()
    } else if error_squared == 0.0 {
        0.0
    } else {
        f64::INFINITY
    };
    Ok(result)
}
