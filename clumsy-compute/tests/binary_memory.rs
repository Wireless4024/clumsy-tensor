#![cfg(feature = "alloc")]
#[path = "support/stack_memory.rs"]
mod stack_memory;
use clumsy_compute::memory::Memory;
use clumsy_compute::{
    Contiguous,
    RawTensor,
    ops::Add,
};
use stack_memory::Buffer;

#[test]
fn shared_kernel_uses_caller_owned_stack_memory() {
    let mut a_storage = Buffer::<f32, 19>::new();
    let a = a_storage.memory();
    let mut b_storage = Buffer::<f32, 19>::new();
    let b = b_storage.memory();
    let mut out_storage = Buffer::<f32, 19>::new();
    let out = out_storage.memory();
    for i in 0..19 {
        unsafe {
            a.set(i, i as f32);
            b.set(i, 2.0f32);
        }
    }
    unsafe {
        RawTensor::new(a.read_only(), Contiguous::new(19)).map2(
            &RawTensor::new(b.read_only(), Contiguous::new(19)),
            &RawTensor::new(out, Contiguous::new(19)),
            &Add,
        );
    }
    for i in 0..19 {
        assert_eq!(unsafe { out.get(i) }, i as f32 + 2.0);
    }
}
