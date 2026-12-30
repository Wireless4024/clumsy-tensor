//! Host-side token selection. Each model owns its filters and draw precision.
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    Tensor,
};
use std::hash::{
    BuildHasher,
    RandomState,
};

pub(crate) fn resolve_seed(seed: Option<u64>) -> u64 {
    seed.unwrap_or_else(|| RandomState::new().hash_one(0u64))
}

/// Borrow one host row for selection. Only processors that mutate scores need a copy.
pub(crate) async fn read_logits<T>(
    row: &Tensor,
    dtype: DType,
    width: usize,
    select: impl FnOnce(&[f32]) -> Result<T>,
) -> Result<T> {
    ensure!(
        row.shape() == [1, width] && row.dtype() == dtype,
        "expected one {dtype:?} logit row of width {width}"
    );
    let host = row
        .to_dtype(DType::F32)
        .await?
        .to_device(&Device::Cpu)
        .await?
        .contiguous()
        .await?;
    select(&host.as_slice::<f32>()?)
}

/// Visit even suppressed scores for validation. Strict comparison keeps the
/// lowest ID on ties, including signed zeros.
pub(crate) fn greedy(scores: &[f32], skip: impl Fn(u32, f32) -> Result<bool>) -> Result<u32> {
    let mut best = None;
    for (index, &score) in scores.iter().enumerate() {
        let id = u32::try_from(index)?;
        if !skip(id, score)? && best.is_none_or(|(_, value)| score > value) {
            best = Some((id, score));
        }
    }
    best.map(|(id, _)| id).context("no available token")
}

/// Accumulate validated weights in the caller's order. Speech uses original IDs;
/// text nucleus sampling supplies the retained prefix in descending logit order.
pub(crate) fn inverse_cdf(weights: impl IntoIterator<Item = (usize, f64)>, total: f64, uniform: f64) -> Result<u32> {
    ensure!((0. ..1.).contains(&uniform), "random draw outside [0,1)");
    let threshold = uniform * total;
    let mut cumulative = 0.;
    let mut last = None;
    for (id, weight) in weights {
        if weight > 0. {
            last = Some(id);
            cumulative += weight;
            if cumulative > threshold {
                break;
            }
        }
    }
    // Multiplication can round a draw up to total. Never fall back to a masked ID.
    Ok(u32::try_from(last.context("empty probability row")?)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_cdf_skips_zero_mass_and_excludes_upper_boundaries() -> Result<()> {
        let draw = |u| inverse_cdf([0., 0.25, 0., 0.75, 0.].into_iter().enumerate(), 1., u);
        assert_eq!(draw(0.)?, 1);
        assert_eq!(draw(0.25)?, 3);
        assert_eq!(draw(1. - f64::EPSILON / 2.)?, 3);
        assert!(draw(1.).is_err());
        assert!(inverse_cdf([(0, 0.)], 0., 0.).is_err());
        Ok(())
    }
}
