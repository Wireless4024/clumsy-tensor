//! Spread independent fixture cases over the available cores inside one test.
//! Each big-decimal binary holds only a couple of `arb_*` tests, so libtest's
//! one thread per test would leave most cores idle during the long one; the
//! cases share nothing and run on scoped threads instead. Two such tests in one
//! binary can briefly oversubscribe the cores, which costs wall-clock time only.
use std::sync::atomic::{
    AtomicUsize,
    Ordering,
};

/// Run `case(index)` for every index on scoped threads, one per available core,
/// interleaving indices so slow and fast cases mix. Returns how many cases ran.
/// A panic in any case fails the calling test once the other threads finish; the
/// panic message, which names the case, is printed by the default hook first.
pub fn run_cases(indices: &[usize], case: impl Fn(usize) + Sync) -> usize {
    let workers = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(indices.len().max(1));
    let visited = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for worker in 0..workers {
            let (case, visited) = (&case, &visited);
            scope.spawn(move || {
                for &index in indices.iter().skip(worker).step_by(workers) {
                    case(index);
                    visited.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
    });
    visited.into_inner()
}

/// Indices selected by the optional single-case and `part/count` shard overrides.
pub fn selected(len: usize, single: Option<&str>, shard: Option<&str>) -> Vec<usize> {
    let single = single.map(|value| value.parse::<usize>().expect("case index"));
    let shard = shard.map(|value| {
        let (part, count) = value.split_once('/').expect("part/count");
        let (part, count) = (part.parse::<usize>().unwrap(), count.parse::<usize>().unwrap());
        assert!(part < count, "shard part must be below its count");
        (part, count)
    });
    (0..len)
        .filter(|&index| single.is_none_or(|s| s == index))
        .filter(|&index| shard.is_none_or(|(part, count)| index % count == part))
        .collect()
}
