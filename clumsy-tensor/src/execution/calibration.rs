//! Decide how much flat CPU work pays for a fork. The sample runs here, so
//! its cost belongs to the calling thread. The wake cost belongs to the pool.
use super::parallel::MIN_ELEMENTS;
use crate::{
    CpuAllocation,
    DType,
    Tensor,
};
use clumsy_compute::ops;
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
use clumsy_runtime::browser_rayon::CalibrationInstant as Instant;
#[cfg(not(all(target_arch = "wasm32", target_feature = "atomics")))]
use std::time::Instant;
use std::{
    any::TypeId,
    cell::RefCell,
    collections::HashMap,
    hint::black_box,
    time::Duration,
};

pub(super) const SAMPLE: usize = 4096;

// Even an explicit 262144 requests the fixed policy.
#[clumsy_compute_macros::clumsy_config_cfg("clumsy.cpu.parallel.min_elements" = null)]
const AUTO: bool = true;
#[clumsy_compute_macros::clumsy_config_cfg(not("clumsy.cpu.parallel.min_elements" = null))]
const AUTO: bool = false;

pub(super) fn candidate(len: usize) -> bool {
    AUTO && len > SAMPLE
}

// The caller's dtype switch binds these to concrete, registered scalar types.
// Sharing an op, or advertising the same OP as a builtin, does not grant
// permission to replay it. Admit only stateless, non-panicking arithmetic.
pub(super) async fn overhead<Op: 'static>(input: &Tensor, rhs: Option<&Tensor>) -> Option<Duration> {
    if !candidate(input.numel()) || !input.layout().is_contiguous() {
        return None;
    }
    let op = TypeId::of::<Op>();
    let float = matches!(input.dtype(), DType::F32 | DType::F64);
    let pure = if let Some(rhs) = rhs {
        if rhs.dtype() != input.dtype()
            || !rhs.layout().is_contiguous()
            || !input.layout().dims().eq(rhs.layout().dims())
        {
            return None;
        }
        let arithmetic = float || (!cfg!(overflow_checks) && input.dtype() == DType::U8);
        (arithmetic
            && [
                TypeId::of::<ops::Add>(),
                TypeId::of::<ops::Sub>(),
                TypeId::of::<ops::Mul>(),
            ]
            .contains(&op))
            || (float && op == TypeId::of::<ops::Powf>())
    } else {
        float
            && [
                TypeId::of::<ops::Exp>(),
                TypeId::of::<ops::Log>(),
                TypeId::of::<ops::Neg>(),
                TypeId::of::<ops::Abs>(),
                TypeId::of::<ops::Sqr>(),
                TypeId::of::<ops::Relu>(),
            ]
            .contains(&op)
    };
    if !pure {
        return None;
    }
    clumsy_runtime::rayon_fork_overhead().await
}

// Only flat mappings enter the table. The packet or tuple type identifies
// the operation and all element types; FMA also has a numerical policy.
thread_local! {
    static COSTS: RefCell<HashMap<(TypeId, u8), Duration>> = RefCell::default();
}

fn warm_cost(key: (TypeId, u8), width: usize, run: impl Fn(*mut u8)) -> Option<Duration> {
    if let Some(cost) = COSTS.with_borrow(|costs| costs.get(&key).copied()) {
        return Some(cost);
    }
    let mut scratch = CpuAllocation::new(SAMPLE * width, 64).ok()?;
    let out = scratch.as_mut_ptr();
    run(black_box(out));
    let start = Instant::now();
    run(black_box(out));
    run(black_box(out));
    let cost = start.elapsed() / 2;
    if cost.is_zero() {
        return None;
    }
    COSTS.with_borrow_mut(|costs| costs.insert(key, cost));
    Some(cost)
}

fn crossover(overhead: Duration, cost: Duration) -> usize {
    // First n for which n * cost / SAMPLE > 2 * overhead. The sample wrote
    // scratch, not a prefix of the result, so all n elements remain to map.
    let first = 2 * overhead.as_nanos() * SAMPLE as u128 / cost.as_nanos() + 1;
    usize::try_from(first).unwrap_or(usize::MAX).max(2)
}

pub(super) fn grain<Map: 'static>(
    len: usize,
    overhead: Option<Duration>,
    policy: u8,
    width: usize,
    run: impl Fn(*mut u8),
) -> Option<usize> {
    debug_assert!(overhead.is_none() || len > SAMPLE);
    let threshold = overhead
        .and_then(|h| warm_cost((TypeId::of::<Map>(), policy), width, run).map(|a| crossover(h, a)))
        .unwrap_or(MIN_ELEMENTS);
    (len >= threshold).then_some(threshold / 2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn a_miss_runs_three_passes_and_a_hit_reuses_only_the_map_cost() {
        struct Map;
        let key = (TypeId::of::<Map>(), 0);
        let passes = Cell::new(0);
        let cost = warm_cost(key, 4, |_| {
            passes.set(passes.get() + 1);
            for i in 0..SAMPLE {
                black_box(i);
            }
        })
        .unwrap();
        assert_eq!(passes.get(), 3);

        // At exactly 2H, stay inline. One more element buys two shares;
        // a different pool can put the very same map back below crossover.
        let decide = |len, overhead| grain::<Map>(len, overhead, 0, 4, |_| panic!("replayed on a hit"));
        assert_eq!(decide(2 * SAMPLE, Some(cost)), None);
        assert_eq!(decide(2 * SAMPLE + 1, Some(cost)), Some(SAMPLE));
        assert_eq!(decide(2 * SAMPLE + 1, Some(cost * 2)), None);
        assert_eq!(decide(MIN_ELEMENTS - 1, None), None);
        assert_eq!(decide(MIN_ELEMENTS, None), Some(MIN_ELEMENTS / 2));
    }

    #[test]
    fn only_flat_stock_maps_populate_the_thread_cache() -> crate::Result<()> {
        clumsy_runtime::run(async {
            let len = SAMPLE * 2;
            let x = Tensor::from_vec(vec![2f32; len], &[2, SAMPLE])?;
            let row = Tensor::from_vec(vec![3f32; SAMPLE], &[SAMPLE])?;
            let view = x.transpose(0, 1)?;
            let count = || COSTS.with_borrow(HashMap::len);
            let initial = count();
            row.add(&row).await?;
            x.add(&row).await?;
            view.add(&view).await?;
            assert_eq!(count(), initial);

            let enabled = AUTO && clumsy_runtime::rayon_fork_overhead().await.is_some();
            for _ in 0..2 {
                let y = x.add(&x).await?.apply(ops::Sqr).await?;
                let z = y.clamp(&x, &y).await?;
                assert!(z.as_slice::<f32>()?.iter().all(|&v| v == 16.0));
                let wide = Tensor::from_vec(vec![1f64; len], &[len])?;
                wide.add(&wide).await?;
                assert_eq!(count(), initial + if enabled { 4 } else { 0 });
            }
            Ok(())
        })
    }
}
