//! Per-request token selection over a vocabulary row. Greedy requests stay on the
//! decoder's strict device argmax path; positive temperature enables sampling.
use crate::selection;
use anyhow::{
    Result,
    ensure,
};
use clumsy_compute::rng::PhiloxRng;

/// Temperature zero is greedy regardless of `top_p` or seed. Positive temperature
/// samples from the smallest descending-probability prefix reaching `top_p`.
/// An explicit seed replays a request given the same logits and options.
#[derive(Clone, Copy, Debug)]
pub struct Sampling {
    temperature: f64,
    top_p: f64,
    seed: Option<u64>,
}
impl Default for Sampling {
    fn default() -> Self {
        Self {
            temperature: 0.,
            top_p: 1.,
            seed: None,
        }
    }
}
impl Sampling {
    pub fn new(temperature: f64, top_p: f64, seed: Option<u64>) -> std::result::Result<Self, InvalidSampling> {
        if !temperature.is_finite() || temperature < 0. {
            return Err(InvalidSampling {
                parameter: "temperature",
                message: "temperature must be finite and nonnegative",
            });
        }
        if !(top_p > 0. && top_p <= 1.) {
            return Err(InvalidSampling {
                parameter: "top_p",
                message: "top_p must be in (0, 1]",
            });
        }
        Ok(Self {
            temperature,
            top_p,
            seed,
        })
    }
    pub fn temperature(self) -> f64 {
        self.temperature
    }
    pub fn top_p(self) -> f64 {
        self.top_p
    }
    pub fn seed(self) -> Option<u64> {
        self.seed
    }
    pub(super) fn sampler(self) -> Option<Sampler> {
        (self.temperature > 0.).then(|| Sampler {
            options: self,
            rng: PhiloxRng::new(selection::resolve_seed(self.seed)),
        })
    }
}

#[derive(Debug)]
pub struct InvalidSampling {
    pub parameter: &'static str,
    message: &'static str,
}
impl std::fmt::Display for InvalidSampling {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message)
    }
}
impl std::error::Error for InvalidSampling {}

#[derive(Clone)]
pub(super) struct Sampler {
    options: Sampling,
    rng: PhiloxRng,
}
impl Sampler {
    pub(super) fn select(&mut self, logits: &[f64]) -> Result<u32> {
        // Negative infinity masks a token. Reject invalid rows before drawing.
        let mut max = f64::NEG_INFINITY;
        for &x in logits {
            ensure!(!x.is_nan() && x != f64::INFINITY, "invalid sampling logit");
            max = max.max(x);
        }
        ensure!(max.is_finite(), "sampling needs a finite logit");
        let mut weights: Vec<_> = logits
            .iter()
            .enumerate()
            .filter_map(|(i, &x)| {
                let delta = x - max;
                let t = self.options.temperature;
                // Opposite finite extremes can overflow before temperature scaling.
                let scaled = if delta.is_infinite() && x.is_finite() {
                    x / t - max / t
                } else {
                    delta / t
                };
                let weight = scaled.exp();
                (weight > 0.).then_some((i, weight))
            })
            .collect();
        let mut total: f64 = weights.iter().map(|&(_, w)| w).sum();
        if self.options.top_p < 1. {
            // Distinct logits may round to the same weight; rank by the logits themselves.
            weights.sort_unstable_by(|&(a, _), &(b, _)| logits[b].partial_cmp(&logits[a]).unwrap().then(a.cmp(&b)));
            let threshold = self.options.top_p * total;
            total = 0.;
            for (i, &(_, w)) in weights.iter().enumerate() {
                total += w;
                if total >= threshold {
                    weights.truncate(i + 1);
                    break;
                }
            }
        }
        selection::inverse_cdf(weights, total, self.rng.uniform_f64())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn temperature_and_nucleus_choose_from_the_expected_distribution() {
        let logits = [f64::NEG_INFINITY, 0., 2f64.ln(), 3f64.ln()];
        let draws = |t, p| {
            let mut s = Sampling::new(t, p, Some(42)).unwrap().sampler().unwrap();
            (0..1000).map(|_| s.select(&logits).unwrap()).collect::<Vec<_>>()
        };
        assert!(Sampling::default().sampler().is_none());
        assert!(draws(1., 0.49).into_iter().all(|id| id == 3));
        let nucleus = draws(1., 0.8);
        assert_eq!(nucleus[..12], [2, 3, 2, 3, 2, 2, 2, 3, 3, 3, 3, 3]);
        assert!(nucleus.iter().all(|id| [2, 3].contains(id)));
        let full = draws(1., 1.);
        assert_eq!(full[..12], [3, 1, 3, 3, 3, 3, 3, 3, 2, 2, 2, 1]);
        for (id, expected) in [(0, 0_i32), (1, 167), (2, 333), (3, 500)] {
            let observed = full.iter().filter(|&&x| x == id).count() as i32;
            assert!((observed - expected).abs() <= 60);
        }
        assert!(draws(0.001, 1.).into_iter().all(|id| id == 3));
    }

    #[test]
    fn finite_extremes_preserve_nucleus_order_and_relative_mass() {
        let mut hot = Sampling::new(1e20, 0.25, Some(42)).unwrap().sampler().unwrap();
        assert_eq!(hot.select(&[0., 1.]).unwrap(), 1);
        let sampler = |t| Sampling::new(t, 1., Some(42)).unwrap().sampler().unwrap();
        let (mut extreme, mut ordinary) = (sampler(1e308), sampler(1.));
        for _ in 0..256 {
            assert_eq!(
                extreme.select(&[1e308, -1e308]).unwrap(),
                ordinary.select(&[1., -1.]).unwrap()
            );
        }
    }
}
