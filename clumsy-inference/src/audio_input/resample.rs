//! Bounded host-side Hann-windowed sinc resampling for WAV ingress.
//!
//! Adapted from TorchAudio v2.9.1 functional.py, BSD-2-Clause.
//! Copyright (c) 2017 Facebook Inc. (Soumith Chintala). All rights reserved.
//! See THIRD_PARTY_NOTICES.md and LICENSE-TORCHAUDIO in this package.

use std::f64::consts::PI;

struct Phase {
    first: isize,
    weights: Vec<f64>,
}

/// The caller has validated nonempty, finite normalized samples, an integer
/// source rate in 8000..=48000, and a source duration of at most 30 seconds.
pub(super) fn to_16khz(samples: Vec<f32>, rate: u32) -> Vec<f32> {
    const TARGET_RATE: u32 = super::SAMPLE_RATE as u32;
    // Preserve every input bit, including signed zero, at the model's rate.
    if rate == TARGET_RATE {
        return samples;
    }
    let (mut a, mut b) = (rate, TARGET_RATE);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    let down = (rate / a) as usize;
    let up = (TARGET_RATE / a) as usize;
    let base = down.min(up) as f64 * 0.99;
    let width = (6. * down as f64 / base).ceil() as isize;
    // U64 also covers the largest permitted numerator on 32-bit hosts.
    let length = (samples.len() as u64 * u64::from(TARGET_RATE)).div_ceil(u64::from(rate)) as usize;
    // Only the compact support around each phase's center can contribute.
    // This bounds each phase to at most 39 taps, even for coprime source rates;
    // a dense rational-rate filter bank could otherwise require gigabytes.
    let phases: Vec<_> = (0..up.min(length))
        .map(|phase| {
            let first = (phase * down / up) as isize - width;
            let weights = (first..=first + 2 * width)
                .map(|k| {
                    let t = ((-(phase as f64) / up as f64 + k as f64 / down as f64) * base).clamp(-6., 6.);
                    let window = (t * PI / 6. / 2.).cos().powi(2);
                    let angle = t * PI;
                    let sinc = if angle == 0. { 1. } else { angle.sin() / angle };
                    sinc * (window * (base / down as f64))
                })
                .collect();
            Phase { first, weights }
        })
        .collect();
    (0..length)
        .map(|j| {
            let phase = &phases[j % up];
            let first = (j / up * down) as isize + phase.first;
            let mut value = 0.;
            for (offset, &weight) in phase.weights.iter().enumerate() {
                let index = first + offset as isize;
                if index >= 0
                    && let Some(&sample) = samples.get(index as usize)
                {
                    value += f64::from(sample) * weight;
                }
            }
            // Zero padding aligns output sample zero with input sample zero.
            // Filtering valid bounded input can overshoot; saturate deliberately
            // to preserve the frontend's normalized PCM contract.
            (value as f32).clamp(-1., 1.)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn actual_torchaudio_f64_reference() {
        let reference: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/data/torchaudio_resample.json")).unwrap();
        let mut clipped = 0;
        for case in reference["cases"].as_array().unwrap() {
            let source = case["source"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect();
            let actual = to_16khz(source, case["sample_rate"].as_u64().unwrap() as u32);
            let expected = case["expected"].as_array().unwrap();
            assert_eq!(actual.len(), case["expected_length"].as_u64().unwrap() as usize);
            assert_eq!(actual.len(), expected.len());
            for (i, (&a, e)) in actual.iter().zip(expected).enumerate() {
                let e = e.as_f64().unwrap();
                assert!(a.is_finite() && (-1.0..=1.0).contains(&a));
                assert!(
                    (f64::from(a) - e).abs() <= 1e-7,
                    "{} sample {i}: {a} vs {e}",
                    case["name"]
                );
            }
            clipped += case["clipped_samples"].as_u64().unwrap();
        }
        assert!(clipped > 0, "reference must exercise filter overshoot");
    }

    #[test]
    fn downsampling_preserves_speech_band_and_suppresses_alias() {
        let rms = |frequency: f64| {
            let source = (0..24_000)
                .map(|i| (0.5 * (2. * PI * frequency * i as f64 / 24_000.).sin()) as f32)
                .collect();
            let output = to_16khz(source, 24_000);
            (output[100..15_900].iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / 15_800.).sqrt()
        };
        assert!((rms(1_000.) - 0.5 / 2f64.sqrt()).abs() < 0.001);
        assert!(rms(10_000.) < 0.005);
    }
}
