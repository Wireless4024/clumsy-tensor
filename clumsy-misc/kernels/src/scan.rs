//! This image's scan entries over `clumsy_compute::scan`, whose items the BPE
//! kernels use from here. Like the sort entries they exist on device targets
//! only; the host dispatches the data family's descriptors.
pub use clumsy_compute::scan::*;

#[cfg(any(clumsy_cuda, clumsy_hip))]
#[clumsy_compute::kernel(launch = sums_plan)]
/// # Safety
/// `sums`'s contract.
pub unsafe fn clumsy_scan_sums(args: ScanArgs) {
    sums(&args);
}
#[cfg(any(clumsy_cuda, clumsy_hip))]
#[clumsy_compute::kernel(launch = tiles_plan)]
/// # Safety
/// `tiles`'s contract.
pub unsafe fn clumsy_scan_tiles(args: ScanArgs) {
    tiles(&args);
}
#[cfg(any(clumsy_cuda, clumsy_hip))]
#[clumsy_compute::kernel(launch = apply_plan)]
/// # Safety
/// `apply`'s contract.
pub unsafe fn clumsy_scan_apply(args: ScanArgs) {
    apply(&args);
}
