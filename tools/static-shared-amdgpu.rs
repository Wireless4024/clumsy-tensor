//! Static LDS through the production HSA builder and its aggregate argument ABI.
#![no_std]
#![feature(abi_gpu_kernel)]
#![allow(unsafe_op_in_unsafe_fn)]
use clumsy_compute::{
    execution::{
        local_id_x,
        workgroup_id_x,
    },
    memory::{
        AtomicOp,
        LaunchShared,
        Memory,
        MemoryInfo,
        RelativeOffset::Elements32,
        Scope,
        SharedMemory,
    },
    shared_memory,
};
use core::sync::atomic::Ordering;
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    clumsy_compute::kernel_panic("AMD static shared fixture panic")
}

// One lexical site, repeated uses and different generic extents. It must retain
// its identity through MIR/LLVM inlining without aliasing the different shapes.
#[inline(never)]
fn static_slot<const LEN: usize>() -> SharedMemory<u32> {
    shared_memory!(slot:[u32;LEN],align=128);
    slot
}
#[inline(always)]
unsafe fn static_probe<const DYNAMIC: bool>(out: *mut u32) {
    shared_memory!(left:[u32;128],align=64);
    shared_memory!(right:[u32;128],align=64);
    shared_memory!(count:[u32;1]);
    shared_memory!(empty:[u32;0]);
    let first = static_slot::<128>();
    let same = static_slot::<128>();
    let other = static_slot::<129>();
    let dynamic = if DYNAMIC {
        Some(LaunchShared::<u32>::first(128).view())
    } else {
        None
    };
    let t = local_id_x();
    let block = workgroup_id_x() as usize;
    let peer = (t + 1) % 128;
    let valid = left.is_aligned_by(64)
        && right.is_aligned_by(64)
        && count.is_aligned_by(16)
        && first.is_aligned_by(128)
        && other.is_aligned_by(128)
        && empty.as_ptr().is_null()
        && first.as_ptr() == same.as_ptr()
        && first.as_ptr() != other.as_ptr()
        && left.as_ptr() != right.as_ptr();
    for phase in 0..2 {
        let value = (1 + block * 100000 + phase * 10000 + t as usize) as u32;
        left.clone().offset_by(Elements32(t)).store(value + 1000);
        right.clone().offset_by(Elements32(t)).store(value + 2000);
        first.clone().offset_by(Elements32(t)).store(value + 3000);
        other.clone().offset_by(Elements32(t)).store(value + 4000);
        if let Some(slot) = &dynamic {
            slot.clone().offset_by(Elements32(t)).store(value + 5000);
        }
        if t == 0 {
            count.clone().store(0u32);
            other.clone().offset_elements(128).store(value + 6000);
        }
        clumsy_compute::workgroup::shared_barrier();
        count.atomic_rmw(AtomicOp::Add, 1u32, Ordering::Relaxed, Scope::Workgroup);
        clumsy_compute::workgroup::shared_barrier();
        let output = out.add(((block * 2 + phase) * 128 + t as usize) * 8);
        output.write(left.clone().offset_by(Elements32(peer)).load::<u32>());
        output.add(1).write(right.clone().offset_by(Elements32(peer)).load::<u32>());
        output
            .add(2)
            .write(same.clone().read_only().offset_by(Elements32(peer)).load::<u32>());
        output.add(3).write(other.clone().offset_by(Elements32(peer)).as_ptr().read());
        output.add(4).write(count.load::<u32>());
        output.add(5).write(
            dynamic
                .as_ref()
                .map_or(0, |slot| slot.clone().offset_by(Elements32(peer)).load::<u32>()),
        );
        output.add(6).write(valid as u32);
        output.add(7).write(other.clone().offset_elements(128).load::<u32>());
        clumsy_compute::workgroup::shared_barrier();
    }
}
#[repr(C)]
pub struct Args {
    out: *mut u32,
}
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn static_shared(args: Args) {
    static_probe::<false>(args.out);
}
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn static_dynamic_shared(args: Args) {
    static_probe::<true>(args.out);
}
