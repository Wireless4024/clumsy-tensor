//! Radix sort and prefix-scan entries over `clumsy_compute::{sort, scan}` for
//! CUDA, HIP and host builds with `alloc`.
use clumsy_compute::scan::{
    self,
    ScanArgs,
};
use clumsy_compute::sort::pairs::{
    self,
    PairArgs,
};

#[clumsy_compute::kernel(launch = pairs::histogram_plan)]
/// # Safety
/// `pairs::histogram`'s contract.
pub unsafe fn clumsy_sort_histogram(args: PairArgs) {
    pairs::histogram(&args);
}
#[clumsy_compute::kernel(launch = pairs::offsets_plan)]
/// # Safety
/// `pairs::offsets`'s contract.
pub unsafe fn clumsy_sort_offsets(args: PairArgs) {
    pairs::offsets(&args);
}
#[clumsy_compute::kernel(launch = pairs::sweep_plan)]
/// # Safety
/// `pairs::sweep`'s contract.
pub unsafe fn clumsy_sort_sweep(args: PairArgs) {
    pairs::sweep(&args);
}
#[clumsy_compute::kernel(launch = pairs::runs_plan)]
/// # Safety
/// `pairs::runs`'s contract.
pub unsafe fn clumsy_sort_runs(args: PairArgs) {
    pairs::runs(&args);
}
#[clumsy_compute::kernel(launch = pairs::merge_plan)]
/// # Safety
/// `pairs::merge`'s contract.
pub unsafe fn clumsy_sort_merge(args: PairArgs) {
    pairs::merge(&args);
}

/// Dispatch each pass's entries on one packet, then swap the pair buffers.
/// Pass the launch backend for native sorts, `None` for CPU dispatch.
/// Local runs need at most one merge. Otherwise the first pass prepares
/// the global bases for every byte.
#[cfg(clumsy_host)]
pub fn passes(
    len: usize,
    key_bits: u32,
    backend: Option<clumsy_compute::launch::Backend>,
) -> impl Iterator<Item = (u32, &'static [clumsy_compute::TypedKernel<PairArgs>])> {
    const START: &[clumsy_compute::TypedKernel<PairArgs>] = &[
        clumsy_sort_histogram::TYPED,
        clumsy_sort_offsets::TYPED,
        clumsy_sort_sweep::TYPED,
    ];
    const RUNS: &[clumsy_compute::TypedKernel<PairArgs>] = &[clumsy_sort_runs::TYPED];
    const MERGE: &[clumsy_compute::TypedKernel<PairArgs>] = &[clumsy_sort_merge::TYPED];
    let local = len <= pairs::local_limit(backend);
    let n = if local {
        len.div_ceil(clumsy_compute::sort::TILE).min(2) as u32
    } else {
        key_bits.div_ceil(pairs::BITS)
    };
    (0..n).map(move |i| {
        if local {
            (0, if i == 0 { RUNS } else { MERGE })
        } else {
            (i * pairs::BITS, if i == 0 { START } else { &START[2..] })
        }
    })
}
#[clumsy_compute::kernel(launch = scan::sums_plan)]
/// # Safety
/// `scan::sums`'s contract.
pub unsafe fn clumsy_scan_sums(args: ScanArgs) {
    scan::sums(&args);
}
#[clumsy_compute::kernel(launch = scan::tiles_plan)]
/// # Safety
/// `scan::tiles`'s contract.
pub unsafe fn clumsy_scan_tiles(args: ScanArgs) {
    scan::tiles(&args);
}
#[clumsy_compute::kernel(launch = scan::apply_plan)]
/// # Safety
/// `scan::apply`'s contract.
pub unsafe fn clumsy_scan_apply(args: ScanArgs) {
    scan::apply(&args);
}
