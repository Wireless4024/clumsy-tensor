//! GPU-only width/representation and shared-slot guard validation.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]
#![allow(unsafe_op_in_unsafe_fn)]
use clumsy_compute::{
    BF16,
    F16,
    F16x2,
    Simd128,
    execution::local_id_x,
    memory::{
        Global,
        Memory,
        MemoryValue,
    },
    shared_memory,
};

#[inline]
unsafe fn barrier() {
    core::arch::asm!("bar.sync 0;", options(nostack));
}
// Exactly 128 work-items. Two phases share/reuse scratch; consumers read peers.
// GUARDS additionally records the entire shared slot, exposing overwide stores.
#[inline]
unsafe fn roundtrip<V: MemoryValue, const GUARDS: bool>(input: *const u8, out: *mut u8, skew: u32) {
    let local = local_id_x();
    let slot = local * 16;
    let peer = ((local + 1) & 127) * 16;
    shared_memory!(scratch:[u8;2048]);
    for phase in 0..2 {
        let offset = (phase * 2048 + slot) as usize;
        if GUARDS {
            scratch
                .clone()
                .offset_elements(slot as usize)
                .store(Simd128::<u8>::splat_bits(0xa5));
        }
        let value: V = Global::from(input).offset_elements(offset + skew as usize).load();
        scratch
            .clone()
            .offset_elements(slot as usize + skew as usize)
            .store(value);
        barrier();
        let result: V = scratch.clone().offset_elements(peer as usize + skew as usize).load();
        Global::from(out).offset_elements(offset).store(result);
        if GUARDS {
            let whole: Simd128<u8> = scratch.clone().offset_elements(peer as usize).load();
            Global::from(out).offset_elements(4096 + offset).store(whole);
        }
        barrier();
    }
}
macro_rules! entries {
    ($plain:ident,$checked:ident,$ty:ty) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $plain(input: *const u8, out: *mut u8, skew: u32) {
            roundtrip::<$ty, false>(input, out, skew);
        }
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $checked(input: *const u8, out: *mut u8, skew: u32) {
            roundtrip::<$ty, true>(input, out, skew);
        }
    };
}
entries!(width_u8, guard_u8, u8);
entries!(width_u16, guard_u16, u16);
entries!(width_u32, guard_u32, u32);
entries!(width_u64, guard_u64, u64);
entries!(width_u128, guard_u128, u128);
entries!(width_f16, guard_f16, F16);
entries!(width_bf16, guard_bf16, BF16);
entries!(width_f32, guard_f32, f32);
entries!(width_f64, guard_f64, f64);
entries!(width_pair, guard_pair, F16x2);
entries!(width_array, guard_array, [u32; 4]);
entries!(width_packet, guard_packet, Simd128<F16x2>);

// One work-item: generic-pointer atomics and copies include shared-memory sources.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn native_pointer_memory(input: *const u32, out: *mut u32) {
    use clumsy_compute::memory::{
        AtomicOp,
        Scope,
    };
    use core::sync::atomic::Ordering;
    shared_memory!(scratch:[u32;4]);
    input.cp_async_zfill(&scratch, 4, 3);
    let pointer = scratch.as_mut_ptr();
    let value = pointer.read_only().atomic_load(Ordering::Relaxed, Scope::Workgroup);
    pointer.atomic_store(value, Ordering::Release, Scope::Workgroup);
    let previous = pointer.atomic_rmw(AtomicOp::Add, 1, Ordering::AcqRel, Scope::Workgroup);
    let exchanged = pointer.atomic_compare_exchange(value.wrapping_add(1), 23, Ordering::Relaxed, Scope::Workgroup);
    pointer
        .offset_elements(2)
        .cp_async(&scratch.clone().offset_elements(3), 1);
    out.offset_elements(0).store(previous);
    out.offset_elements(1).store(exchanged);
    out.offset_elements(2).store(pointer.offset_elements(3).load::<u32>());
    out.offset_elements(3)
        .store(pointer.cast::<u8>().offset_elements(1).load_unaligned::<u32>());
}

// Full and exact-tail copies at allocation ends. One work-item; all addresses are
// already offset views. Readback exposes destination guards and initialized zeros.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn copy_prefix(input: *const u8, out: *mut u8, bytes: u32, valid: u32) {
    use clumsy_compute::memory::CpAsync;
    shared_memory!(scratch:[u8;96],align=16);
    for i in 0..96 {
        scratch.clone().offset_elements(i).store(0xa5u8);
    }
    Global::from(input).cp_async_zfill(&scratch.clone().offset_elements(16), bytes as usize, valid as usize);
    CpAsync::commit_group().wait();
    for i in 0..96 {
        Global::from(out)
            .offset_elements(i)
            .store(scratch.clone().offset_elements(i).load::<u8>());
    }
}

// Three separately committed batches, two copies per batch, peer reads and reuse.
// Uniform phases cover 128 work-items; CPU reference execution stays sequential.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn copy_stages(input: *const u8, out: *mut u8) {
    use clumsy_compute::memory::CpAsync;
    let local = local_id_x();
    let peer = (local + 1) & 127;
    shared_memory!(scratch:[u8;12288]);
    for stage in 0..3 {
        let offset = (stage * 4096 + local * 32) as usize;
        let src = Global::from(input).offset_elements(offset);
        let dst = scratch.clone().offset_elements(offset);
        src.cp_async(&dst, 16);
        src.offset_elements(16).cp_async(&dst.offset_elements(16), 16);
        CpAsync::commit_raw();
    }
    for stage in 0..3 {
        match stage {
            0 => CpAsync::wait_group::<2>(),
            1 => CpAsync::wait_group::<1>(),
            _ => CpAsync::wait_group::<0>(),
        }
        barrier();
        let src = scratch.clone().offset_elements((stage * 4096 + peer * 32) as usize);
        let dst = Global::from(out).offset_elements((stage * 4096 + local * 32) as usize);
        dst.store(src.load::<Simd128<u8>>());
        dst.offset_elements(16)
            .store(src.offset_elements(16).load::<Simd128<u8>>());
        barrier();
    }
}
