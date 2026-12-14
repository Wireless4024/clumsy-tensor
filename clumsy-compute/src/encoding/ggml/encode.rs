//! GGML reference block encoders, adapted from llama.cpp
//! 4e910a86e8e8818e3619738ae372563a4e0cb42b, ggml/src/ggml-quants.c.
//! Copyright (c) 2023-2026 The ggml authors. MIT notice: LICENSE in this directory.
//! F16/BF16 inputs expand to F32 before fitting; all execution owners use this body.
use super::{
    IQ4_XS,
    Q4_K,
    Q5_K,
    Q6_K,
    Q8_0,
    tables::KVALUES_IQ4NL,
};
use crate::{
    BF16,
    Cast,
    F16,
    encoding::{
        BlockError,
        Encode,
    },
    memory::{
        Memory,
        Writable,
    },
    subgroup::{
        SubgroupValue,
        SubgroupWidth,
        Width,
    },
};

#[cfg(any(clumsy_cuda, clumsy_hip))]
pub(super) mod affine_workgroup;
#[cfg(any(clumsy_cuda, clumsy_hip))]
pub(super) mod iq4_workgroup;
#[cfg(any(clumsy_cuda, clumsy_hip))]
pub(super) mod q6_workgroup;

// The scalar encoder rejects nonfinite input anywhere in a block before fitting
// it. Cooperative fits discover failures independently. Only a scale failure
// needs to check the rest of its block; valid blocks never pay for a second scan.
#[cfg(any(clumsy_cuda, clumsy_hip))]
#[inline(always)]
unsafe fn report_bf16_block_error<B: crate::encoding::Decode<BF16>>(
    args: &impl crate::encoding::codec::EncodeArgsView<BF16, B>,
    block: usize,
    error: u32,
) {
    unsafe {
        let input = args.source().offset_elements(block * B::ITEMS);
        let nonfinite = error & 1 != 0 || (0..B::ITEMS).any(|i| !input.get(i).to_f32().is_finite());
        crate::KernelStatus::from_raw(if nonfinite { 1u32 } else { 2 }).accumulate(&args.status());
    }
}

#[inline(always)]
fn half(value: f32) -> Result<[u8; 2], BlockError> {
    let value = F16::from_f32(value);
    if !value.to_f32().is_finite() {
        return Err(BlockError::Scale);
    }
    Ok(value.to_bits().to_le_bytes())
}
#[inline(always)]
fn inverse(value: f32) -> Result<f32, BlockError> {
    let result = if value == 0. { 0. } else { 1. / value };
    if !result.is_finite() {
        return Err(BlockError::Scale);
    }
    Ok(result)
}
// GGML's nearest_int uses an FP32 bias to round ties to even. Its bounded
// domain is checked rather than letting overflow/NaN become packed codes.
#[inline(always)]
fn nearest(value: f32) -> Result<i32, BlockError> {
    if !value.is_finite() || value.abs() > 4194303. {
        return Err(BlockError::Scale);
    }
    Ok(nearest_bounded(value))
}
#[inline(always)]
fn nearest_bounded(value: f32) -> i32 {
    ((value + 12582912.).to_bits() & 0x007fffff) as i32 - 0x00400000
}
#[inline(always)]
fn q8_0_parameters(amax: f32) -> Result<(F16, f32), BlockError> {
    let d = amax / 127.;
    let scale = F16::from_bits(u16::from_le_bytes(half(d)?));
    // An underflowed stored scale decodes every code to zero. Canonicalize the
    // block before taking a reciprocal that may overflow for tiny finite input.
    let inverse = if scale.to_bits() == 0 { 0. } else { inverse(d)? };
    Ok((scale, inverse))
}
#[inline(always)]
fn q8_0_code(value: f32, inverse: f32) -> i8 {
    core::f32::math::round(value * inverse) as i8
}
#[inline(always)]
fn q8_0(x: &[f32; 32]) -> Result<[u8; 34], BlockError> {
    let mut amax = 0f32;
    for &value in x {
        amax = amax.max(value.abs());
    }
    let (scale, inverse) = q8_0_parameters(amax)?;
    let mut bytes = [0u8; 34];
    bytes[..2].copy_from_slice(&scale.to_bits().to_le_bytes());
    if scale.to_bits() == 0 {
        return Ok(bytes);
    }
    for i in 0..32 {
        bytes[2 + i] = q8_0_code(x[i], inverse) as u8;
    }
    Ok(bytes)
}

impl Q8_0 {
    /// Encode consecutive values per lane, with a block per `32 / VALUES` lanes.
    ///
    /// `VALUES` must be a power of two no larger than 32. Each lane receives its
    /// block's stored scale and its own signed codes, or
    /// the same error as every other lane in that block. This does not publish
    /// memory: callers store the scale once and the codes at their lane's offset.
    /// Supply zero for padded coordinates. Fitting, reciprocal rounding and
    /// ties-away code rounding match the scalar [`Encode`] implementation.
    ///
    /// # Safety
    /// Every lane of `values` is active, and all lanes of the native subgroup
    /// participate in every collective. Represent absent work with zero values.
    #[inline(always)]
    pub unsafe fn encode_lanes<const VALUES: usize, const LANES: usize>(
        values: SubgroupValue<[f32; VALUES], LANES>,
    ) -> SubgroupValue<Result<(F16, [i8; VALUES]), BlockError>, LANES>
    where
        Width<LANES>: SubgroupWidth,
    {
        const { assert!(VALUES.is_power_of_two() && VALUES <= 32) };
        // Finite absolute values have unsigned bit order. The sentinel makes
        // any nonfinite input invalidate its whole block before publication.
        let mut maximum = values.map(|values| {
            let mut maximum = 0;
            #[rustc_unroll(full)]
            for i in 0..VALUES {
                let value = values[i];
                maximum = maximum.max(if value.is_finite() {
                    value.abs().to_bits()
                } else {
                    u32::MAX
                });
            }
            maximum
        });
        // XOR of these low bits stays inside each logical group, including
        // multiple groups within one 32-lane shuffle segment on wave64.
        let mut distance = (32 / VALUES) as u32 / 2;
        #[rustc_unroll(full)]
        while distance != 0 {
            let peer = unsafe { maximum.shuffle_xor::<32>(SubgroupValue::full_mask(), SubgroupValue::splat(distance)) };
            maximum = maximum.zip(peer, u32::max);
            distance /= 2;
        }
        let parameters = maximum.map(|maximum| {
            if maximum == u32::MAX {
                Err(BlockError::NonFinite)
            } else {
                q8_0_parameters(f32::from_bits(maximum))
            }
        });
        values.zip(parameters, |values, parameters| {
            parameters.map(|(scale, inverse)| {
                let mut codes = [0; VALUES];
                if scale.to_bits() != 0 {
                    #[rustc_unroll(full)]
                    for i in 0..VALUES {
                        codes[i] = q8_0_code(values[i], inverse);
                    }
                }
                (scale, codes)
            })
        })
    }
}

// Q4_K and Q5_K fit the same weighted affine groups with different search grids.
#[inline(always)]
fn fit_affine_group<const CACHE: bool, const WIDTH: usize>(
    value: impl Fn(usize) -> f32,
    sum_x2: f32,
    codes: &mut [u8; 32],
    levels: i32,
    lane: usize,
    peer: impl Fn(f32, usize) -> f32,
) -> Result<(f32, f32), BlockError> {
    if !sum_x2.is_finite() {
        return Err(BlockError::Scale);
    }
    let average = core::f32::math::sqrt(sum_x2 / 32.);
    let weight = |v: f32| average + v.abs();
    let weights: [f32; 32] = if CACHE {
        core::array::from_fn(|i| weight(value(i)))
    } else {
        [0.; 32]
    };
    let sample = |i: usize| {
        let v = value(i);
        (v, if CACHE { weights[i] } else { weight(v) })
    };
    let (first, mut sum_w) = sample(0);
    let mut min = first;
    let mut max = first;
    let mut sum_x = sum_w * first;
    for i in 1..32 {
        let (x, w) = sample(i);
        if x < min {
            min = x;
        }
        if x > max {
            max = x;
        }
        sum_w += w;
        sum_x += w * x;
    }
    let input_min = min;
    if min > 0. {
        min = 0.;
    }
    if max == min {
        codes.fill(0);
        return Ok((0., -min));
    }
    let mut iscale = levels as f32 / (max - min);
    let mut scale = inverse(iscale)?;
    // Subtraction and multiplication by a fixed finite scale are monotone
    // on this interval. Test both actual endpoints once per candidate, even
    // when a winning fit moves the offset away from the input minimum.
    let validate = |id: f32, offset: f32| -> Result<(), BlockError> {
        nearest(id * (input_min - offset))?;
        nearest(id * (max - offset))?;
        Ok(())
    };
    validate(iscale, min)?;
    let mut winning = (iscale, min);
    let mut best_error = 0.;
    for i in 0..32 {
        let (x, w) = sample(i);
        let code = nearest_bounded(iscale * (x - min)).clamp(0, levels);
        let diff = scale * code as f32 + min - x;
        best_error += w * (diff * diff);
    }
    if !best_error.is_finite() {
        return Err(BlockError::Scale);
    }
    let (start, steps) = if levels == 15 { (-1., 20) } else { (-0.5, 15) };
    let inverse_at = |step: i32, offset: f32| (start + 0.1 * step as f32 + levels as f32) / (max - offset);
    let score = #[inline(always)]
    |iscale: f32, offset: f32| {
        // The candidate projection does not change between the two passes.
        // A lane can repeat it in the error pass instead of saving 32 codes.
        let project = |x| nearest_bounded(iscale * (x - offset)).clamp(0, levels) as u8;
        let mut aux = [0u8; 32];
        let mut sum_l = 0.;
        let mut sum_l2 = 0.;
        let mut sum_xl = 0.;
        for (i, code) in aux.iter_mut().enumerate() {
            let (x, w) = sample(i);
            let l = project(x);
            if CACHE {
                *code = l;
            }
            let l = l as f32;
            sum_l += w * l;
            sum_l2 += w * l * l;
            sum_xl += w * l * x;
        }
        let determinant = sum_w * sum_l2 - sum_l * sum_l;
        if determinant > 0. {
            let mut this_scale = (sum_w * sum_xl - sum_x * sum_l) / determinant;
            let mut this_min = (sum_l2 * sum_x - sum_l * sum_xl) / determinant;
            if this_min > 0. {
                this_min = 0.;
                this_scale = sum_xl / sum_l2;
            }
            let mut error = 0.;
            for (i, &l) in aux.iter().enumerate() {
                let (x, w) = sample(i);
                let l = if CACHE { l } else { project(x) };
                let diff = this_scale * l as f32 + this_min - x;
                error += w * (diff * diff);
            }
            Some((this_scale, this_min, error))
        } else {
            None
        }
    };
    if WIDTH == 1 {
        for step in 0..=steps {
            iscale = inverse_at(step, min);
            validate(iscale, min)?;
            if let Some((s, m, e)) = score(iscale, min)
                && e < best_error
            {
                winning = (iscale, min);
                best_error = e;
                scale = s;
                min = m;
            }
        }
    } else {
        let mut step = 0;
        while step <= steps {
            let offset = min;
            iscale = inverse_at((step + lane as i32).min(steps), offset);
            let valid = validate(iscale, offset).is_ok();
            let (this_scale, this_min, error) = score(iscale, offset).unwrap_or((0., offset, f32::INFINITY));
            for c in 0..WIDTH.min((steps + 1 - step) as usize) {
                // Speculative failures and winners count only in the serial prefix.
                // A change of offset invalidates every unconsumed proposal.
                if peer(if valid { 1. } else { 0. }, c) == 0. {
                    return Err(BlockError::Scale);
                }
                let e = peer(error, c);
                step += 1;
                if e < best_error {
                    winning = (peer(iscale, c), offset);
                    best_error = e;
                    scale = peer(this_scale, c);
                    min = peer(this_min, c);
                    if min.to_bits() != offset.to_bits() {
                        break;
                    }
                }
            }
        }
    }
    for (i, code) in codes.iter_mut().enumerate() {
        let (v, _) = sample(i);
        *code = nearest_bounded(winning.0 * (v - winning.1)).clamp(0, levels) as u8;
    }
    Ok((scale, -min))
}
#[inline(always)]
fn affine_group(x: &[f32; 32], codes: &mut [u8; 32], levels: i32) -> Result<(f32, f32), BlockError> {
    let mut sum_x2 = 0.;
    for &v in x {
        sum_x2 += v * v;
    }
    fit_affine_group::<true, 1>(|i| x[i], sum_x2, codes, levels, 0, |v, _| v)
}

#[inline(always)]
fn affine_header(scales: [f32; 8], mins: [f32; 8]) -> Result<([u8; 16], [f32; 8], [f32; 8]), BlockError> {
    // Strict comparison keeps the initial +0 on ties; -0 has a different
    // serialized half header even though it compares equal.
    let positive_max = |acc, v| if v > acc { v } else { acc };
    let max_scale = scales.into_iter().fold(0f32, positive_max);
    let max_min = mins.into_iter().fold(0f32, positive_max);
    let inv_scale = if max_scale > 0. { 63. / max_scale } else { 0. };
    let inv_min = if max_min > 0. { 63. / max_min } else { 0. };
    let mut bytes = [0u8; 16];
    let mut scale_codes = [0u8; 8];
    let mut min_codes = [0u8; 8];
    for group in 0..8 {
        let ls = nearest(inv_scale * scales[group])?.min(63) as u8;
        let lm = nearest(inv_min * mins[group])?.min(63) as u8;
        scale_codes[group] = ls;
        min_codes[group] = lm;
        if group < 4 {
            bytes[4 + group] = ls;
            bytes[8 + group] = lm;
        } else {
            bytes[8 + group] = (ls & 15) | ((lm & 15) << 4);
            bytes[group] |= (ls >> 4) << 6;
            bytes[4 + group] |= (lm >> 4) << 6;
        }
    }
    bytes[..2].copy_from_slice(&half(max_scale / 63.)?);
    bytes[2..4].copy_from_slice(&half(max_min / 63.)?);
    let d = F16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])).to_f32();
    let dmin = F16::from_bits(u16::from_le_bytes([bytes[2], bytes[3]])).to_f32();
    Ok((
        bytes,
        scale_codes.map(|s| d * s as f32),
        min_codes.map(|m| dmin * m as f32),
    ))
}

#[inline(always)]
fn affine_k<const N: usize>(x: &[f32; 256]) -> Result<[u8; N], BlockError> {
    const {
        assert!(N == 144 || N == 176);
    }
    let levels = if N == 144 { 15 } else { 31 };
    let mut codes = [0u8; 256];
    let mut scales = [0f32; 8];
    let mut mins = [0f32; 8];
    for (g, (values, preliminary)) in x
        .as_chunks::<32>()
        .0
        .iter()
        .zip(codes.as_chunks_mut::<32>().0)
        .enumerate()
    {
        (scales[g], mins[g]) = affine_group(values, preliminary, levels)?;
    }
    let (header, dl, dm) = affine_header(scales, mins)?;
    let mut bytes = [0u8; N];
    bytes[..16].copy_from_slice(&header);
    for group in 0..8 {
        let dl = dl[group];
        if dl == 0. {
            continue;
        }
        let dm = dm[group];
        for i in 0..32 {
            codes[32 * group + i] = nearest((x[32 * group + i] + dm) / dl)?.clamp(0, levels) as u8;
        }
    }
    for group in 0..4 {
        for i in 0..32 {
            let lo = codes[64 * group + i];
            let hi = codes[64 * group + i + 32];
            bytes[N - 128 + 32 * group + i] = (lo & 15) | (hi << 4);
            if N == 176 {
                bytes[16 + i] |= ((lo >> 4) | ((hi >> 4) << 1)) << (2 * group);
            }
        }
    }
    Ok(bytes)
}

// Q6_K uses signed scales for groups of sixteen. Keep the preliminary codes:
// the reference retains them when a stored group scale rounds to zero.
#[inline(always)]
fn fit_q6(x: &[f32; 16], codes: &mut [u8; 16]) -> Result<f32, BlockError> {
    let mut peak = 0f32;
    for &v in x {
        if v.abs() > peak.abs() {
            peak = v;
        }
    }
    if peak.abs() < 1e-15 {
        codes.fill(0);
        return Ok(0.);
    }
    let mut best = ScaleFit::default();
    for c in 0..19 {
        let (lx, l2) = q6_moments(q6_inverse(peak, c), |i| x[i])?;
        best.consider(c, lx, l2);
    }
    let best_inverse = q6_inverse(peak, best.candidate);
    for (code, &v) in codes.iter_mut().zip(x) {
        *code = (32 + nearest(best_inverse * v)?.clamp(-32, 31)) as u8;
    }
    Ok(best.scale)
}

#[inline(always)]
fn q6_inverse(peak: f32, candidate: usize) -> f32 {
    let step = match candidate {
        0 => 0,
        1..=9 => candidate as i32 - 10,
        _ => candidate as i32 - 9,
    };
    -(32. + 0.1 * step as f32) / peak
}

#[inline(always)]
fn q6_moments(inv: f32, x: impl Fn(usize) -> f32) -> Result<(f32, f32), BlockError> {
    let (mut lx, mut l2) = (0., 0.);
    for i in 0..16 {
        let v = x(i);
        let l = nearest(inv * v)?.clamp(-32, 31) as f32;
        let w = v * v;
        lx += w * v * l;
        l2 += w * l * l;
    }
    if !lx.is_finite() || !l2.is_finite() {
        return Err(BlockError::Scale);
    }
    Ok((lx, l2))
}

#[derive(Default)]
struct ScaleFit {
    candidate: usize,
    scale: f32,
    score: f32,
}

impl ScaleFit {
    // Candidate zero seeds the fit; strict comparisons in reference order retain ties.
    #[inline(always)]
    fn consider(&mut self, candidate: usize, lx: f32, l2: f32) {
        if candidate == 0 || (l2 > 0. && lx * lx > self.score * l2) {
            self.candidate = candidate;
            self.scale = if l2 != 0. { lx / l2 } else { 0. };
            self.score = self.scale * lx;
        }
    }
}
#[inline(always)]
fn q6_k(x: &[f32; 256]) -> Result<[u8; 210], BlockError> {
    let mut codes = [0u8; 256];
    let mut scales = [0f32; 16];
    let mut peak = 0f32;
    for (group, scale) in scales.iter_mut().enumerate() {
        *scale = fit_q6(&x.as_chunks::<16>().0[group], &mut codes.as_chunks_mut::<16>().0[group])?;
        if scale.abs() > peak.abs() {
            peak = *scale;
        }
    }
    let mut bytes = [0u8; 210];
    if peak.abs() < 1e-15 {
        return Ok(bytes);
    }
    let inv = -128. / peak;
    let half = half(1. / inv)?;
    bytes[208..].copy_from_slice(&half);
    let d = F16::from_bits(u16::from_le_bytes(half)).to_f32();
    for (group, scale) in scales.into_iter().enumerate() {
        let sc = nearest(inv * scale)?.clamp(-128, 127) as i8;
        bytes[192 + group] = sc as u8;
        let dl = d * sc as f32;
        if dl != 0. {
            for i in group * 16..group * 16 + 16 {
                codes[i] = (32 + nearest(x[i] / dl)?.clamp(-32, 31)) as u8;
            }
        }
    }
    for (i, &code) in codes.iter().enumerate() {
        let stripe = i % 128 / 32;
        bytes[i / 128 * 64 + i % 64] |= (code & 15) << (4 * (stripe / 2));
        bytes[128 + i / 128 * 32 + i % 32] |= (code >> 4) << (2 * stripe);
    }
    Ok(bytes)
}

#[inline(always)]
fn iq4_index(value: f32) -> u8 {
    let mut index = 15;
    for k in 0..15 {
        let midpoint = 0.5 * (KVALUES_IQ4NL[k] as f32 + KVALUES_IQ4NL[k + 1] as f32);
        index -= u8::from(value < midpoint);
    }
    index
}

// The lookup adapter may use midpoint comparisons or a shared-memory table.
// Candidate projection, moment accumulation order, and error checks are shared.
#[inline(always)]
fn iq4_moments(
    peak: f32,
    candidate: usize,
    sample: impl Fn(usize) -> f32,
    quant_value: impl Fn(f32) -> f32,
) -> Result<(f32, f32), BlockError> {
    if peak.abs() < 1e-15 {
        return Ok((0., 0.));
    }
    let inv = if candidate == 0 {
        1. / (-peak / KVALUES_IQ4NL[0] as f32)
    } else {
        (candidate as i32 - 8 + KVALUES_IQ4NL[0] as i32) as f32 / peak
    };
    let (mut lx, mut l2) = (0., 0.);
    for i in 0..32 {
        let v = sample(i);
        let q = quant_value(inv * v);
        let w = v * v;
        lx += w * q * v;
        l2 += w * q * q;
    }
    if !lx.is_finite() || !l2.is_finite() {
        return Err(BlockError::Scale);
    }
    Ok((lx, l2))
}

#[inline(always)]
fn iq4_xs(x: &[f32; 256]) -> Result<[u8; 136], BlockError> {
    let mut scales = [0f32; 8];
    let mut max_scale = 0f32;
    let mut amax_scale = 0f32;
    for group in 0..8 {
        let xb = &x[32 * group..32 * group + 32];
        let mut amax = 0f32;
        let mut max = 0.;
        for &value in xb {
            if value.abs() > amax {
                amax = value.abs();
                max = value;
            }
        }
        let mut fit = ScaleFit::default();
        for c in 0..16 {
            let (lx, l2) = iq4_moments(max, c, |i| xb[i], |u| KVALUES_IQ4NL[iq4_index(u) as usize] as f32)?;
            fit.consider(c, lx, l2);
        }
        let d = fit.scale;
        scales[group] = d;
        if d.abs() > amax_scale {
            amax_scale = d.abs();
            max_scale = d;
        }
    }
    let d = -max_scale / 32.;
    let id = inverse(d)?;
    let mut bytes = [0u8; 136];
    bytes[..2].copy_from_slice(&half(d)?);
    let mut high = 0u16;
    for group in 0..8 {
        let l = nearest(id * scales[group])?.clamp(-32, 31);
        let idl = inverse(d * l as f32)?;
        let code = (l + 32) as u8;
        bytes[4 + group / 2] |= (code & 15) << (4 * (group % 2));
        high |= ((code >> 4) as u16) << (2 * group);
        for i in 0..16 {
            bytes[8 + 16 * group + i] =
                iq4_index(idl * x[32 * group + i]) | (iq4_index(idl * x[32 * group + i + 16]) << 4);
        }
    }
    bytes[2..4].copy_from_slice(&high.to_le_bytes());
    Ok(bytes)
}

macro_rules! encode {($block:ident,$values:literal,$fit:ident,$($ty:ty),+)=>{$(
    impl Encode<$ty> for $block {
        type Scratch=[$ty;$values];
        #[inline(always)]
        unsafe fn encode_into(_:&impl Memory<()>,input:&impl Memory<$ty>,output:&impl Memory<Self,Access:Writable>)->Result<(),BlockError> {
            const {assert!(cfg!(target_endian="little"),"GGML codec requires little endian");}
            let mut values=[0f32;$values];
            for (i,value) in values.iter_mut().enumerate() {
                *value=unsafe {input.get(i)}.conv::<f32>();
                if !value.is_finite() {return Err(BlockError::NonFinite);}
            }
            let bytes: [u8;size_of::<$block>()]=$fit(&values)?;let output=output.cast::<u8>();
            for (i,&byte) in bytes.iter().enumerate() {unsafe {output.set(i, byte);}}
            Ok(())
        }
    }
)+};}
encode!(Q8_0, 32, q8_0, f32, F16, BF16);
encode!(Q4_K, 256, affine_k, f32, F16, BF16);
encode!(Q5_K, 256, affine_k, f32, F16, BF16);
encode!(Q6_K, 256, q6_k, f32, F16, BF16);
encode!(IQ4_XS, 256, iq4_xs, f32, F16, BF16);
