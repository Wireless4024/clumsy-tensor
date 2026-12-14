//! Radix sort and prefix-scan entries over `clumsy_compute::{sort, scan}` for
//! CUDA, HIP and host builds with `alloc`.
use clumsy_compute::scan::{
    self,
    ScanArgs,
};
use clumsy_compute::sort::{
    self,
    SortArgs,
};

#[clumsy_compute::kernel(launch = sort::count_plan)]
/// # Safety
/// `sort::count`'s contract.
pub unsafe fn clumsy_sort_count(args: SortArgs) {
    sort::count(&args);
}
#[clumsy_compute::kernel(launch = sort::scan_plan)]
/// # Safety
/// `sort::scan`'s contract.
pub unsafe fn clumsy_sort_scan(args: SortArgs) {
    sort::scan(&args);
}
#[clumsy_compute::kernel(launch = sort::scatter_plan)]
/// # Safety
/// `sort::scatter`'s contract.
pub unsafe fn clumsy_sort_scatter(args: SortArgs) {
    sort::scatter(&args);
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
