//! This image's sort entries over `clumsy_compute::sort`, whose items the zstd
//! frame kernel fuses from here. The entries exist on device targets only: on
//! the host, clumsy-misc dispatches the data family's descriptors of the same
//! names, so one program never links two definitions of an entry.
pub use clumsy_compute::sort::*;

#[cfg(any(clumsy_cuda, clumsy_hip))]
#[clumsy_compute::kernel(launch = count_plan)]
/// # Safety
/// `count`'s contract.
pub unsafe fn clumsy_sort_count(args: SortArgs) {
    count(&args);
}
#[cfg(any(clumsy_cuda, clumsy_hip))]
#[clumsy_compute::kernel(launch = scan_plan)]
/// # Safety
/// `scan`'s contract.
pub unsafe fn clumsy_sort_scan(args: SortArgs) {
    scan(&args);
}
#[cfg(any(clumsy_cuda, clumsy_hip))]
#[clumsy_compute::kernel(launch = scatter_plan)]
/// # Safety
/// `scatter`'s contract.
pub unsafe fn clumsy_sort_scatter(args: SortArgs) {
    scatter(&args);
}
