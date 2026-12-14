//! Independent S8 byte oracle shared by codec/Memory integration tests.
extern crate alloc;
use self::alloc::{
    vec,
    vec::Vec,
};
use clumsy_compute::F16;
use clumsy_compute::encoding::QuantizationStrategy;
pub fn group(values: &[f32], bits: usize, max: u16, strategy: QuantizationStrategy) -> Vec<u8> {
    let group = values.len();
    let bytes = group * bits / 8;
    let upper = (1i32 << (bits - 1)) - 1;
    let lower = -(1i32 << (bits - 1));
    let maximum = values.iter().fold(0f32, |a, &b| a.max(b.abs()));
    let best = match strategy {
        QuantizationStrategy::Fast => (0..=max)
            .find(|&c| F16::from_bits(c << 7).to_f32() * upper as f32 >= maximum)
            .unwrap_or(max),
        QuantizationStrategy::Accurate => {
            let target = F16::from_f32(maximum / upper as f32).to_f32();
            let truncated = (F16::from_f32(target).to_bits() >> 7) as i32;
            let next = (truncated + 1).min(max as i32);
            let floor_scale = F16::from_bits((truncated as u16) << 7).to_f32();
            let ceil_scale = F16::from_bits((next as u16) << 7).to_f32();
            let seed = if maximum == 0. {
                0
            } else if truncated < max as i32 && (ceil_scale - target).abs() < (floor_scale - target).abs() {
                next
            } else {
                truncated
            }
            .clamp(0, max as i32);
            let mut best = u16::MAX;
            let mut loss = f64::INFINITY;
            for offset in -8..=8 {
                let trial = seed + offset;
                if trial < 0 || trial > max as i32 {
                    continue;
                }
                let scale = F16::from_bits((trial as u16) << 7).to_f32();
                let inverse = if scale == 0. { 0. } else { 1. / scale };
                if !inverse.is_finite() {
                    continue;
                }
                let mut score = 0f64;
                for &x in values {
                    let q = ((x * inverse).round_ties_even() as i32).clamp(lower, upper);
                    let delta = x - q as f32 * scale;
                    score += (delta * delta) as f64;
                }
                if score < loss {
                    loss = score;
                    best = trial as u16;
                }
            }
            assert!(loss.is_finite());
            best
        }
    };
    let scale = F16::from_bits(best << 7).to_f32();
    let inverse = if scale == 0. { 0. } else { 1. / scale };
    let mut packed = vec![0u8; bytes + 1];
    for (i, &x) in values.iter().enumerate() {
        let q = ((x * inverse).round_ties_even() as i32).clamp(lower, upper);
        if bits == 8 {
            packed[i] = q as i8 as u8;
            continue;
        }
        let code = (q - lower) as u8;
        if bits == 5 {
            packed[i / 2] |= (code & 15) << ((i % 2) * 4);
            packed[4] |= ((code >> 4) & 1) << i;
        } else {
            for j in 0..bits {
                let bit = i * bits + j;
                packed[bit / 8] |= ((code >> j) & 1) << (bit % 8);
            }
        }
    }
    packed[bytes] = best as u8;
    packed
}
pub fn q8(values: &[f32]) -> Vec<u8> {
    assert!(values.len().is_multiple_of(32));
    let mut result = Vec::new();
    for block in values.as_chunks::<32>().0 {
        let mut scales = [0u8; 4];
        for (i, values) in block.as_chunks::<8>().0.iter().enumerate() {
            let packed = group(values, 8, 191, QuantizationStrategy::default());
            result.extend_from_slice(&packed[..8]);
            scales[i] = packed[8];
        }
        result.extend_from_slice(&scales);
    }
    result
}
