//! Focused native wrapper for the shared decimal qualification bodies.
#![no_std]
#![feature(stmt_expr_attributes)]
#![cfg_attr(target_arch = "nvptx64", feature(abi_ptx, asm_experimental_arch))]
#![cfg_attr(target_arch = "amdgpu", feature(abi_gpu_kernel))]
#![allow(unsafe_op_in_unsafe_fn)]
#[path = "cooperative-decimal.rs"]
mod decimal;
#[cfg(target_arch = "nvptx64")]
decimal::entries!("ptx-kernel", 32);
#[cfg(target_arch = "amdgpu")]
decimal::entries!("gpu-kernel", clumsy_compute::subgroup::DEFAULT_LANES);

#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn bigint_native_width(out: *mut u32) {
    out.write(32);
}
#[cfg(target_arch = "amdgpu")]
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn bigint_native_width(out: *mut u32) {
    out.write(clumsy_compute::subgroup::DEFAULT_LANES as u32);
}
#[cfg(target_arch = "amdgpu")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    clumsy_compute::kernel_panic("AMD cooperative fixture panic")
}
