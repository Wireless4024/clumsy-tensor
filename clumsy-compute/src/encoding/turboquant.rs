//! TurboQuant-MSE, Algorithm 1 of <https://arxiv.org/abs/2504.19874v1>.
//! Independently implemented from the paper, not a source-code port.
//!
//! A plan owns an orthogonal rotation and a Lloyd-Max codebook for the exact
//! finite-dimensional sphere-coordinate distribution. Setup uses F64; stored
//! parameters, rotation, reconstruction and vector norms use F32. This is the
//! MSE variant, not the unbiased inner-product variant with residual QJL.
//!
//! Each vector stores one F32 norm plus `ceil(dimension * bits / 8)` code bytes.
//! Code indices are packed consecutively, low bit first; unused high tail bits
//! are zero. Rotation and centroids are shared parameters, not per-vector data.
//! Persist those parameters for interchange: a seed alone is not a promise of
//! bit-identical floating setup on different backends. No Tensor format ID or
//! paged-cache representation is assigned here. K and V can use separate plans.
//!
//! Setup allocates; encoding and reconstruction use only caller-owned buffers.
#[cfg(feature = "alloc")]
use crate::ops::{
    Asin,
    BinaryOp,
    Cos,
    Policy,
    Powf,
    Sin,
    Sqrt,
    UnaryOp,
};
#[cfg(feature = "alloc")]
use crate::rng::PhiloxRng;
#[cfg(feature = "alloc")]
use alloc::{
    vec,
    vec::Vec,
};

/// Nearest ordered centroid; equal-distance ties choose the smaller index.
/// The codebook must be nonempty, finite and sorted.
#[inline(always)]
pub fn nearest(centroids: &[f32], value: f32) -> usize {
    let upper = centroids.partition_point(|&centroid| centroid < value);
    if upper == 0 {
        0
    } else if upper == centroids.len() || value - centroids[upper - 1] <= centroids[upper] - value {
        upper - 1
    } else {
        upper
    }
}

/// Read a low-bit-first code. Bits must be in 1..=8 and the vector must contain
/// the requested coordinate, including the second byte of a crossing code.
#[inline(always)]
pub fn index(codes: &[u8], bits: u8, row: usize) -> usize {
    let bit = row * bits as usize;
    let mut word = codes[bit / 8] as u16;
    if bit % 8 + bits as usize > 8 {
        word |= (codes[bit / 8 + 1] as u16) << 8;
    }
    ((word >> (bit % 8)) & ((1u16 << bits) - 1)) as usize
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum Error {
    #[error("TurboQuant requires a nonzero vector dimension")]
    Dimension,
    #[error("TurboQuant packed indices require between one and eight bits")]
    BitWidth,
    #[error("TurboQuant buffer length or layout overflow")]
    Length,
    #[error("TurboQuant requires finite input values")]
    NonFinite,
    #[error("TurboQuant vector norm or reconstruction is outside finite F32 range")]
    Scale,
    #[error("TurboQuant orthogonalization or codebook did not converge")]
    Setup,
}

/// Shared parameters for one vector dimension and scalar-code bit width.
/// The full vector is normalized before mixing; reconstruction does not
/// renormalize the selected centroids or add an inner-product bias correction.
#[derive(Clone, Debug)]
#[cfg(feature = "alloc")]
pub struct Mse {
    dimension: usize,
    bits: u8,
    rotation: Vec<f32>,
    centroids: Vec<f32>,
}

#[cfg(feature = "alloc")]
impl Mse {
    /// Construct a Gaussian-QR random orthogonal basis and finite-sphere
    /// Lloyd-Max codebook. The seed selects the existing indexed Philox stream.
    /// Setup is independent of the input vectors; no calibration data is used.
    pub fn new(dimension: usize, bits: u8, seed: u64) -> Result<Self, Error> {
        if dimension == 0 {
            return Err(Error::Dimension);
        }
        if !(1..=8).contains(&bits) {
            return Err(Error::BitWidth);
        }
        dimension
            .checked_mul(dimension)
            .and_then(|n| n.checked_mul(size_of::<f64>()))
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or(Error::Length)?;
        dimension
            .checked_mul(bits as usize)
            .and_then(|n| n.checked_add(7))
            .ok_or(Error::Length)?;
        Ok(Self {
            dimension,
            bits,
            rotation: rotation(dimension, seed)?,
            centroids: codebook(dimension, bits)?,
        })
    }
    pub fn dimension(&self) -> usize {
        self.dimension
    }
    pub fn bits(&self) -> u8 {
        self.bits
    }
    pub fn codes_len(&self) -> usize {
        (self.dimension * self.bits as usize).div_ceil(8)
    }
    /// Row-major matrix, mapping normalized inputs into the quantization basis.
    pub fn rotation(&self) -> &[f32] {
        &self.rotation
    }
    pub fn centroids(&self) -> &[f32] {
        &self.centroids
    }

    /// Encode one vector and return its norm. Store the norm alongside the codes.
    /// Zero vectors have norm zero and all-zero code bytes. Equal-distance ties
    /// choose the smaller centroid index. Both buffers must have exact lengths.
    pub fn encode(&self, input: &[f32], codes: &mut [u8]) -> Result<f32, Error> {
        if input.len() != self.dimension || codes.len() != self.codes_len() {
            return Err(Error::Length);
        }
        let mut squared = 0f64;
        for &x in input {
            if !x.is_finite() {
                return Err(Error::NonFinite);
            }
            squared += (x as f64) * (x as f64);
        }
        let norm = Sqrt(Policy::Full).scalar(squared) as f32;
        if !norm.is_finite() {
            return Err(Error::Scale);
        }
        codes.fill(0);
        if norm == 0. {
            return Ok(0.);
        }
        for row in 0..self.dimension {
            let mut value = 0f32;
            for (column, &x) in input.iter().enumerate() {
                value += self.rotation[row * self.dimension + column] * (x / norm);
            }
            let index = nearest(&self.centroids, value);
            let bit = row * self.bits as usize;
            let packed = (index as u16) << (bit % 8);
            codes[bit / 8] |= packed as u8;
            if bit % 8 + self.bits as usize > 8 {
                codes[bit / 8 + 1] |= (packed >> 8) as u8;
            }
        }
        Ok(norm)
    }

    /// Reconstruct with the transpose of the shared rotation, then restore norm.
    /// Codes and norm must belong to this plan. Unused high padding bits are ignored.
    pub fn decode(&self, codes: &[u8], norm: f32, output: &mut [f32]) -> Result<(), Error> {
        if codes.len() != self.codes_len() || output.len() != self.dimension {
            return Err(Error::Length);
        }
        if !norm.is_finite() || norm < 0. {
            return Err(Error::Scale);
        }
        if norm == 0. {
            output.fill(0.);
            return Ok(());
        }
        for (column, out) in output.iter_mut().enumerate() {
            let mut value = 0f32;
            for row in 0..self.dimension {
                value += self.rotation[row * self.dimension + column] * self.centroids[index(codes, self.bits, row)];
            }
            *out = value * norm;
            if !out.is_finite() {
                return Err(Error::Scale);
            }
        }
        Ok(())
    }
}

#[cfg(feature = "alloc")]
fn rotation(dimension: usize, seed: u64) -> Result<Vec<f32>, Error> {
    let mut rows = vec![0f64; dimension * dimension];
    let mut rng = PhiloxRng::new(seed);
    for pair in rows.chunks_mut(2) {
        let normal = rng.normal_pair_f64();
        pair.copy_from_slice(&normal[..pair.len()]);
    }
    // Reorthogonalized modified Gram-Schmidt is QR with a positive diagonal.
    // Gaussian rows therefore produce the Haar orthogonal basis used by the paper.
    for row in 0..dimension {
        let (prior, current) = rows.split_at_mut(row * dimension);
        let current = &mut current[..dimension];
        for _ in 0..2 {
            for basis in prior.chunks_exact(dimension) {
                let projection = current.iter().zip(basis).map(|(&x, &q)| x * q).sum::<f64>();
                for (x, &q) in current.iter_mut().zip(basis) {
                    *x -= projection * q;
                }
            }
        }
        let norm = Sqrt(Policy::Full).scalar(current.iter().map(|x| x * x).sum::<f64>());
        if norm == 0. || !norm.is_finite() {
            return Err(Error::Setup);
        }
        for value in current {
            *value /= norm;
        }
    }
    Ok(rows.into_iter().map(|x| x as f32).collect())
}

#[cfg(feature = "alloc")]
fn power(mut x: f64, mut n: usize) -> f64 {
    let mut result = 1.;
    while n != 0 {
        if n & 1 != 0 {
            result *= x;
        }
        x *= x;
        n >>= 1;
    }
    result
}

// Gauss-Legendre nodes and weights, generated rather than importing a table.
#[cfg(feature = "alloc")]
fn quadrature() -> [(f64, f64); 32] {
    let mut result = [(0., 0.); 32];
    for i in 0..16 {
        let mut x = Cos.scalar(core::f64::consts::PI * (i as f64 + 0.75) / 32.5);
        let mut derivative = 0.;
        for _ in 0..16 {
            let (mut previous, mut value) = (1., x);
            for degree in 2..=32 {
                let next = ((2 * degree - 1) as f64 * x * value - (degree - 1) as f64 * previous) / degree as f64;
                previous = value;
                value = next;
            }
            derivative = 32. * (x * value - previous) / (x * x - 1.);
            let next = x - value / derivative;
            if (next - x).abs() < 1e-15 {
                x = next;
                break;
            }
            x = next;
        }
        let weight = 2. / ((1. - x * x) * derivative * derivative);
        result[i] = (-x, weight);
        result[31 - i] = (x, weight);
    }
    result
}

#[cfg(feature = "alloc")]
fn density(dimension: usize, x: f64) -> f64 {
    let base = 1. - x * x;
    if dimension == 2 {
        return 1. / Sqrt(Policy::Full).scalar(base);
    }
    power(base, (dimension - 3) / 2)
        * if dimension % 2 == 0 {
            Sqrt(Policy::Full).scalar(base)
        } else {
            1.
        }
}

// Unnormalized cell mass and conditional mean; the common density factor cancels.
#[cfg(feature = "alloc")]
fn cell(dimension: usize, left: f64, right: f64, nodes: &[(f64, f64); 32]) -> Result<(f64, f64), Error> {
    if dimension == 2 {
        let mass = Asin.scalar(right) - Asin.scalar(left);
        return Ok((
            mass,
            (Sqrt(Policy::Full).scalar(1. - left * left) - Sqrt(Policy::Full).scalar(1. - right * right)) / mass,
        ));
    }
    let middle = (left + right) * 0.5;
    let radius = (right - left) * 0.5;
    let (mut mass, mut moment) = (0., 0.);
    for &(node, weight) in nodes {
        let x = middle + radius * node;
        let weighted = weight * density(dimension, x);
        mass += weighted;
        moment += weighted * x;
    }
    if mass == 0. || !mass.is_finite() {
        return Err(Error::Setup);
    }
    Ok((mass * radius, moment / mass))
}

#[cfg(feature = "alloc")]
fn codebook(dimension: usize, bits: u8) -> Result<Vec<f32>, Error> {
    let count = 1usize << bits;
    let half = count / 2;
    if dimension == 1 {
        return Ok((0..count).map(|i| if i < half { -1. } else { 1. }).collect());
    }
    // High-resolution companding initializes Lloyd-Max near its fixed point.
    // With x=sin(theta), f(x)^(1/3) dx is proportional to cos(theta)^(d/3).
    const GRID: usize = 4096;
    let step = core::f64::consts::FRAC_PI_2 / GRID as f64;
    let mut cdf = vec![0.; GRID + 1];
    let mut prior = 1.;
    for i in 1..=GRID {
        let density = Powf.scalar(Cos.scalar(i as f64 * step).max(0.), dimension as f64 / 3.);
        cdf[i] = cdf[i - 1] + (prior + density) * 0.5;
        prior = density;
    }
    let mut positive = vec![0.; half];
    for (i, value) in positive.iter_mut().enumerate() {
        let mass = cdf[GRID] * (i as f64 + 0.5) / half as f64;
        let upper = cdf.partition_point(|&x| x < mass);
        let fraction = (mass - cdf[upper - 1]) / (cdf[upper] - cdf[upper - 1]);
        *value = Sin.scalar((upper as f64 - 1. + fraction) * step);
    }
    let nodes = quadrature();
    let mut delta = vec![0.; half];
    let mut upper = vec![0.; half];
    let tolerance = 1e-9 / Sqrt(Policy::Full).scalar(dimension as f64);
    // Newton solves c_i = E[X | cell_i]. Only neighboring boundaries move,
    // so its Jacobian is tridiagonal. This avoids slow high-bit Lloyd iteration.
    for _ in 0..128 {
        let mut movement = 0f64;
        for i in 0..half {
            let left = if i == 0 {
                0.
            } else {
                (positive[i - 1] + positive[i]) * 0.5
            };
            let right = if i + 1 == half {
                1.
            } else {
                (positive[i] + positive[i + 1]) * 0.5
            };
            let (mass, mean) = cell(dimension, left, right, &nodes)?;
            let residual = mean - positive[i];
            movement = movement.max(residual.abs());
            let a = if i == 0 {
                0.
            } else {
                0.5 * density(dimension, left) * (mean - left) / mass
            };
            let b = if i + 1 == half {
                0.
            } else {
                0.5 * density(dimension, right) * (right - mean) / mass
            };
            let diagonal = 1. - a - b + if i == 0 { 0. } else { a * upper[i - 1] };
            delta[i] = (residual + if i == 0 { 0. } else { a * delta[i - 1] }) / diagonal;
            upper[i] = -b / diagonal;
            if !delta[i].is_finite() {
                return Err(Error::Setup);
            }
        }
        if movement < tolerance {
            return Ok(positive
                .iter()
                .rev()
                .map(|x| -*x as f32)
                .chain(positive.iter().map(|&x| x as f32))
                .collect());
        }
        for i in (0..half - 1).rev() {
            delta[i] -= upper[i] * delta[i + 1];
        }
        // Preserve ordered, nonempty cells while approaching the fixed point.
        let mut step = 1.;
        let mut accepted = false;
        for _ in 0..32 {
            let mut previous = 0.;
            accepted = true;
            for i in 0..half {
                let next = positive[i] + step * delta[i];
                if !(next > previous && next < 1.) {
                    accepted = false;
                    break;
                }
                previous = next;
            }
            if accepted {
                break;
            }
            step *= 0.5;
        }
        if !accepted {
            return Err(Error::Setup);
        }
        for i in 0..half {
            positive[i] += step * delta[i];
        }
    }
    Err(Error::Setup)
}
