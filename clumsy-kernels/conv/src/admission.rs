//! Shared scalar conditions; no pointer reads or device resource checks.

/// Every sampled window has positive kernel, stride and dilation axes.
pub(crate) fn valid_window<const N: usize>(kernel: [u64; N], stride: [u64; N], dilation: [u64; N]) -> bool {
    !kernel.contains(&0) && !stride.contains(&0) && !dilation.contains(&0)
}

#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
pub(crate) unsafe fn dispatch<A>(
    args: A,
    kernel: clumsy_compute::TypedKernel<A>,
    admit: impl FnOnce(&A) -> Result<u64, clumsy_compute::launch::LaunchError>,
) -> Result<(), clumsy_compute::launch::LaunchError> {
    if admit(&args)? != 0 {
        kernel.dispatch(args);
    }
    Ok(())
}
