//! This image's sort entries over `clumsy_compute::sort`, whose items the zstd
//! frame kernel fuses from here. The entries exist on device targets only: on
//! the host, clumsy-misc dispatches the data family's descriptors of the same
//! names, so one program never links two definitions of an entry.
pub use clumsy_compute::sort::*;

#[cfg(any(clumsy_cuda, clumsy_hip))]
#[clumsy_compute::kernel(launch = pairs::histogram_plan)]
/// # Safety
/// `pairs::histogram`'s contract.
pub unsafe fn clumsy_sort_histogram(args: pairs::PairArgs) {
    pairs::histogram(&args);
}
#[cfg(any(clumsy_cuda, clumsy_hip))]
#[clumsy_compute::kernel(launch = pairs::offsets_plan)]
/// # Safety
/// `pairs::offsets`'s contract.
pub unsafe fn clumsy_sort_offsets(args: pairs::PairArgs) {
    pairs::offsets(&args);
}
#[cfg(any(clumsy_cuda, clumsy_hip))]
#[clumsy_compute::kernel(launch = pairs::sweep_plan)]
/// # Safety
/// `pairs::sweep`'s contract.
pub unsafe fn clumsy_sort_sweep(args: pairs::PairArgs) {
    pairs::sweep(&args);
}
#[cfg(any(clumsy_cuda, clumsy_hip))]
#[clumsy_compute::kernel(launch = pairs::runs_plan)]
/// # Safety
/// `pairs::runs`'s contract.
pub unsafe fn clumsy_sort_runs(args: pairs::PairArgs) {
    pairs::runs(&args);
}
#[cfg(any(clumsy_cuda, clumsy_hip))]
#[clumsy_compute::kernel(launch = pairs::merge_plan)]
/// # Safety
/// `pairs::merge`'s contract.
pub unsafe fn clumsy_sort_merge(args: pairs::PairArgs) {
    pairs::merge(&args);
}
