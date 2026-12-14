//! Separate-crate CPU consumers; compare argument forwarding to existing traversal.
#![no_std]
#![allow(unsafe_op_in_unsafe_fn)]
use clumsy_kernels_binary::arguments::BinaryArgs;
#[unsafe(no_mangle)]
pub unsafe extern "C" fn add(a: *const f32, b: *const f32, out: *mut f32, len: u64) {
    clumsy_kernels_binary::map(&clumsy_compute::ops::Add, &BinaryArgs::new(a, b, out, len as usize));
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn direct(a: *const f32, b: *const f32, out: *mut f32, len: u64) {
    if len == 0 {
        return;
    }
    use clumsy_compute::{Contiguous, RawTensor, memory::Global};
    let layout = Contiguous::new(len as usize);
    RawTensor::new(Global::new(a), layout).map2(
        &RawTensor::new(Global::new(b), layout),
        &RawTensor::new(Global::new_mut(out), layout),
        &clumsy_compute::ops::Add,
    );
}
