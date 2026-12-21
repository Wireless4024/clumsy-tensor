//! Half-pixel Keys cubic (a=-0.5), truncated/renormalized support and ATen U8 coefficients.
//! See THIRD_PARTY_NOTICES.md for the pinned ATen/Pillow sources.
extern crate alloc;
use alloc::vec::Vec;
use clumsy_compute::DType;

#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum BicubicError {
    #[error("nonempty bicubic axes require positive extents within exact F64 integer range")]
    Extent,
    #[error("bicubic resizing supports F32, F64 and U8")]
    DType,
    #[error("bicubic metadata extent or fixed-point accumulation exceeds its representation")]
    Overflow,
    #[error("cannot allocate bicubic coefficient metadata")]
    Allocation,
    #[error("integer bicubic quantization has no linear transpose")]
    IntegerTranspose,
}
#[derive(Clone, Debug)]
pub enum BicubicCoefficients {
    F32(Vec<f32>),
    F64(Vec<f64>),
    U8 { values: Vec<i16>, precision: u32 },
}
/// Sparse axis rows. Zero in-bounds float taps are retained for NaN/Inf semantics.
#[derive(Clone, Debug)]
pub struct BicubicPlan {
    input: usize,
    output: usize,
    offsets: Vec<u64>,
    indices: Vec<u64>,
    coefficients: BicubicCoefficients,
}
fn capacity<T>(count: usize) -> Result<Vec<T>, BicubicError> {
    let mut result = Vec::new();
    result.try_reserve_exact(count).map_err(|_| BicubicError::Allocation)?;
    Ok(result)
}
macro_rules! prepare {
    ($name:ident, $ty:ty, $variant:ident) => {
        fn $name(input: usize, output: usize) -> Result<BicubicPlan, BicubicError> {
            let scale = input as $ty / output as $ty;
            let support = if scale >= 1. { 2. * scale } else { 2. };
            let ceil = support as usize + usize::from((support as usize as $ty) < support);
            let taps = ceil
                .checked_mul(2)
                .and_then(|n| n.checked_add(1))
                .ok_or(BicubicError::Overflow)?;
            let bound = output
                .checked_mul(input.min(taps))
                .ok_or(BicubicError::Overflow)?;
            let mut coefficients = capacity(bound)?;
            let mut indices = capacity(bound)?;
            let mut offsets = capacity(output.checked_add(1).ok_or(BicubicError::Overflow)?)?;
            offsets.push(0);
            let inverse = if scale >= 1. {
                (1.0f64 / scale as f64) as $ty
            } else {
                1.
            };
            for row in 0..output {
                // ATen's .5 literal promotes these intermediates to double;
                // retain that boundary even when the prepared weights are F32.
                let center = (scale as f64 * (row as f64 + 0.5)) as $ty;
                let start = (((center - support) as f64 + 0.5) as isize).max(0) as usize;
                let end = (((center + support) as f64 + 0.5) as usize)
                    .min(input)
                    .min(start.saturating_add(taps));
                let begin = coefficients.len();
                let mut total: $ty = 0.;
                for index in start..end {
                    let value = (((index as $ty - center) as f64 + 0.5) * inverse as f64) as $ty;
                    let x = if value < 0. { -value } else { value };
                    let weight = if x < 1. {
                        ((1.5 * x - 2.5) * x) * x + 1.
                    } else if x < 2. {
                        ((-0.5 * x + 2.5) * x - 4.) * x + 2.
                    } else {
                        0.
                    };
                    coefficients.push(weight);
                    indices.push(index as u64);
                    total += weight;
                }
                if total != 0. {
                    for value in &mut coefficients[begin..] {
                        *value /= total;
                    }
                }
                offsets.push(coefficients.len() as u64);
            }
            Ok(BicubicPlan {
                input,
                output,
                offsets,
                indices,
                coefficients: BicubicCoefficients::$variant(coefficients),
            })
        }
    };
}
prepare!(float32, f32, F32);
prepare!(float64, f64, F64);
impl BicubicPlan {
    pub fn new(input: usize, output: usize, dtype: DType) -> Result<Self, BicubicError> {
        if input == 0 || output == 0 || input as u64 > (1u64 << 53) || output as u64 > (1u64 << 53) {
            return Err(BicubicError::Extent);
        }
        match dtype {
            DType::F32 => float32(input, output),
            DType::F64 => float64(input, output),
            DType::U8 => {
                let mut plan = float64(input, output)?;
                let BicubicCoefficients::F64(values) = &plan.coefficients else {
                    unreachable!()
                };
                let maximum = values.iter().copied().fold(0f64, f64::max);
                let mut precision = 0u32;
                while precision < 22 && ((0.5 + maximum * f64::from(1u32 << (precision + 1))) as i32) < 32768 {
                    precision += 1;
                }
                if precision == 0 {
                    return Err(BicubicError::Overflow);
                }
                let mut integers = capacity(values.len())?;
                for &value in values {
                    let value = value * f64::from(1u32 << precision);
                    let integer = (value + if value < 0. { -0.5 } else { 0.5 }) as i64;
                    integers.push(i16::try_from(integer).map_err(|_| BicubicError::Overflow)?);
                }
                for span in plan.offsets.windows(2) {
                    let bound = integers[span[0] as usize..span[1] as usize]
                        .iter()
                        .try_fold(1i64 << (precision - 1), |sum, &v| {
                            sum.checked_add(i64::from(v).abs() * 255)
                        })
                        .ok_or(BicubicError::Overflow)?;
                    if bound > i64::from(i32::MAX) {
                        return Err(BicubicError::Overflow);
                    }
                }
                plan.coefficients = BicubicCoefficients::U8 {
                    values: integers,
                    precision,
                };
                Ok(plan)
            }
            _ => Err(BicubicError::DType),
        }
    }
    pub fn input(&self) -> usize {
        self.input
    }
    pub fn output(&self) -> usize {
        self.output
    }
    pub fn offsets(&self) -> &[u64] {
        &self.offsets
    }
    pub fn indices(&self) -> &[u64] {
        &self.indices
    }
    pub fn coefficients(&self) -> &BicubicCoefficients {
        &self.coefficients
    }
    /// Reverse adjacency in O(taps + input extent), without scanning an image grid.
    pub fn transpose(&self) -> Result<Self, BicubicError> {
        if matches!(self.coefficients, BicubicCoefficients::U8 { .. }) {
            return Err(BicubicError::IntegerTranspose);
        }
        let mut offsets = capacity(self.input.checked_add(1).ok_or(BicubicError::Overflow)?)?;
        offsets.resize(self.input + 1, 0u64);
        for &index in &self.indices {
            offsets[index as usize + 1] += 1;
        }
        for row in 0..self.input {
            offsets[row + 1] += offsets[row];
        }
        let mut cursor = capacity(offsets.len())?;
        cursor.extend_from_slice(&offsets);
        let mut order = capacity(self.indices.len())?;
        order.resize(self.indices.len(), 0usize);
        let mut indices = capacity(self.indices.len())?;
        indices.resize(self.indices.len(), 0u64);
        for row in 0..self.output {
            for tap in self.offsets[row] as usize..self.offsets[row + 1] as usize {
                let target = self.indices[tap] as usize;
                let destination = cursor[target] as usize;
                cursor[target] += 1;
                order[destination] = tap;
                indices[destination] = row as u64;
            }
        }
        let coefficients = match &self.coefficients {
            BicubicCoefficients::F32(values) => {
                let mut sorted = capacity(order.len())?;
                sorted.extend(order.iter().map(|&i| values[i]));
                BicubicCoefficients::F32(sorted)
            }
            BicubicCoefficients::F64(values) => {
                let mut sorted = capacity(order.len())?;
                sorted.extend(order.iter().map(|&i| values[i]));
                BicubicCoefficients::F64(sorted)
            }
            BicubicCoefficients::U8 { .. } => unreachable!(),
        };
        Ok(Self {
            input: self.output,
            output: self.input,
            offsets,
            indices,
            coefficients,
        })
    }
}
