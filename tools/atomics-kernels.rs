//! GPU-only atomic, fence and unaligned-IO validation through `Memory<T>`.
//! One workgroup of 128 work-items per entry. The same source builds for NVPTX (PTX
//! fixture) and AMDGPU (HSA code object); static shared-memory entries here stay
//! NVPTX-only. AMD LaunchShared coverage is in cooperative-shared-amdgpu.rs.
//! Runtime scope/order selectors make every instruction variant reach the
//! assembler, not only the ones a fixed call site would fold to.
#![no_std]
#![cfg_attr(target_arch = "nvptx64", feature(abi_ptx, asm_experimental_arch))]
#![cfg_attr(target_arch = "amdgpu", feature(abi_gpu_kernel, asm_experimental_arch))]
#![allow(unsafe_op_in_unsafe_fn)]
use clumsy_compute::execution::local_id_x;
use clumsy_compute::memory::{
    AtomicOp,
    AtomicValue,
    Global,
    Memory,
    RelativeOffset::Elements32,
    Scope,
    fence,
};
use core::sync::atomic::Ordering;

// AMD applications supply their own handler; trap instead of hanging the wave.
#[cfg(target_arch = "amdgpu")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe { core::arch::asm!("s_trap 2", options(noreturn)) }
}

macro_rules! entry {
    ($name:ident($($arg:ident: $ty:ty),*) $body:block) => {
        #[cfg(target_arch = "nvptx64")]
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name($($arg: $ty),*) $body
        #[cfg(target_arch = "amdgpu")]
        #[unsafe(no_mangle)]
        pub unsafe extern "gpu-kernel" fn $name($($arg: $ty),*) $body
    };
}
#[inline(always)]
fn scope_of(code: u32) -> Scope {
    match code {
        0 => Scope::Workgroup,
        1 => Scope::Device,
        _ => Scope::System,
    }
}
#[inline(always)]
fn order_of(code: u32) -> Ordering {
    match code {
        0 => Ordering::Relaxed,
        1 => Ordering::Acquire,
        2 => Ordering::Release,
        3 => Ordering::AcqRel,
        _ => Ordering::SeqCst,
    }
}

// Eight words: add, max, or, min, xor, sub, and, exchange. Every work-item records
// the previous value so the host can check the add results are a permutation.
#[inline(always)]
unsafe fn rmw<V: AtomicValue + core::ops::Not<Output = V> + From<u8>>(
    m: impl Memory<V, Access = clumsy_compute::memory::ReadWrite>,
    out: *mut V,
    scope: Scope,
    order: Ordering,
    index: impl Fn(u32) -> V,
) {
    let t = local_id_x();
    let o = Global::from(out).offset_by(Elements32(t * 8));
    o.clone()
        .offset_elements(0)
        .store(
            m.clone()
                .offset_elements(0)
                .atomic_rmw(AtomicOp::Add, V::from(1), order, scope),
        );
    o.clone()
        .offset_elements(1)
        .store(
            m.clone()
                .offset_elements(1)
                .atomic_rmw(AtomicOp::Max, index(t * 3), order, scope),
        );
    o.clone()
        .offset_elements(2)
        .store(
            m.clone()
                .offset_elements(2)
                .atomic_rmw(AtomicOp::Or, index(1 << (t % 32)), order, scope),
        );
    o.clone()
        .offset_elements(3)
        .store(
            m.clone()
                .offset_elements(3)
                .atomic_rmw(AtomicOp::Min, index(1000 - t), order, scope),
        );
    o.clone()
        .offset_elements(4)
        .store(
            m.clone()
                .offset_elements(4)
                .atomic_rmw(AtomicOp::Xor, index(1 << (t % 32)), order, scope),
        );
    o.clone()
        .offset_elements(5)
        .store(
            m.clone()
                .offset_elements(5)
                .atomic_rmw(AtomicOp::Sub, V::from(2), order, scope),
        );
    o.clone()
        .offset_elements(6)
        .store(
            m.clone()
                .offset_elements(6)
                .atomic_rmw(AtomicOp::And, !index(1 << (t % 32)), order, scope),
        );
    o.clone()
        .offset_elements(7)
        .store(
            m.clone()
                .offset_elements(7)
                .atomic_rmw(AtomicOp::Exchange, index(t + 1), order, scope),
        );
}
entry!(rmw_u32(table: *mut u32, out: *mut u32, scope: u32, order: u32) {
    rmw::<u32>(Global::from(table), out, scope_of(scope), order_of(order), |v| v);
});
entry!(rmw_u64(table: *mut u64, out: *mut u64, scope: u32, order: u32) {
    rmw::<u64>(Global::from(table), out, scope_of(scope), order_of(order), u64::from);
});
// Signed min/max around zero, then a negative add.
entry!(rmw_i32(table: *mut i32, out: *mut i32) {
    let t = local_id_x() as i32; let m = Global::from(table); let o = Global::from(out).offset_by(Elements32(local_id_x() * 3));
    o.clone().offset_elements(0).store(m.clone().offset_elements(0).atomic_rmw(AtomicOp::Max, t - 64, Ordering::Relaxed, Scope::Device));
    o.clone().offset_elements(1).store(m.clone().offset_elements(1).atomic_rmw(AtomicOp::Min, 64 - t, Ordering::Relaxed, Scope::Device));
    o.clone().offset_elements(2).store(m.clone().offset_elements(2).atomic_rmw(AtomicOp::Add, -1, Ordering::Relaxed, Scope::Device));
});
entry!(rmw_i64(table: *mut i64, out: *mut i64) {
    let t = local_id_x() as i64; let m = Global::from(table); let o = Global::from(out).offset_by(Elements32(local_id_x() * 3));
    o.clone().offset_elements(0).store(m.clone().offset_elements(0).atomic_rmw(AtomicOp::Max, t - 64, Ordering::Relaxed, Scope::Device));
    o.clone().offset_elements(1).store(m.clone().offset_elements(1).atomic_rmw(AtomicOp::Min, 64 - t, Ordering::Relaxed, Scope::Device));
    o.clone().offset_elements(2).store(m.clone().offset_elements(2).atomic_rmw(AtomicOp::Add, -1, Ordering::Relaxed, Scope::Device));
});
// Exactly representable sums: add t+0.5, subtract one, exchange t.
entry!(rmw_f32(table: *mut f32, out: *mut f32) {
    let t = local_id_x() as f32; let m = Global::from(table); let o = Global::from(out).offset_by(Elements32(local_id_x() * 3));
    o.clone().offset_elements(0).store(m.clone().offset_elements(0).atomic_rmw(AtomicOp::Add, t + 0.5, Ordering::Relaxed, Scope::Device));
    o.clone().offset_elements(1).store(m.clone().offset_elements(1).atomic_rmw(AtomicOp::Sub, 1.0, Ordering::Relaxed, Scope::Device));
    o.clone().offset_elements(2).store(m.clone().offset_elements(2).atomic_rmw(AtomicOp::Exchange, t, Ordering::Relaxed, Scope::Device));
});
entry!(rmw_f64(table: *mut f64, out: *mut f64) {
    let t = local_id_x() as f64; let m = Global::from(table); let o = Global::from(out).offset_by(Elements32(local_id_x() * 3));
    o.clone().offset_elements(0).store(m.clone().offset_elements(0).atomic_rmw(AtomicOp::Add, t + 0.5, Ordering::Relaxed, Scope::Device));
    o.clone().offset_elements(1).store(m.clone().offset_elements(1).atomic_rmw(AtomicOp::Sub, 1.0, Ordering::Relaxed, Scope::Device));
    o.clone().offset_elements(2).store(m.clone().offset_elements(2).atomic_rmw(AtomicOp::Exchange, t, Ordering::Relaxed, Scope::Device));
});
// Every work-item adds the smallest F32 subnormal to one word per scope: the sum,
// 2^-142 (bit pattern 128), is exact unless the instruction flushes subnormals.
entry!(subnormal_f32(table: *mut f32) {
    let m = Global::from(table); let v = f32::from_bits(1);
    let _ = m.clone().offset_elements(0).atomic_rmw(AtomicOp::Add, v, Ordering::Relaxed, Scope::Workgroup);
    let _ = m.clone().offset_elements(1).atomic_rmw(AtomicOp::Add, v, Ordering::Relaxed, Scope::Device);
    let _ = m.clone().offset_elements(2).atomic_rmw(AtomicOp::Add, v, Ordering::Relaxed, Scope::System);
});
// Every work-item claims one counter value through compare-exchange retries.
#[inline(always)]
unsafe fn claim<V: AtomicValue + PartialEq + core::ops::Add<Output = V> + From<u8>>(
    m: impl Memory<V, Access = clumsy_compute::memory::ReadWrite>,
    out: *mut V,
    scope: Scope,
) {
    loop {
        let current: V = m.atomic_load(Ordering::Relaxed, scope);
        if m.atomic_compare_exchange(current, current + V::from(1), Ordering::AcqRel, scope) == current {
            Global::from(out).offset_by(Elements32(local_id_x())).store(current);
            return;
        }
    }
}
entry!(cas_u32(counter: *mut u32, out: *mut u32, scope: u32) { claim::<u32>(Global::from(counter), out, scope_of(scope)); });
entry!(cas_u64(counter: *mut u64, out: *mut u64, scope: u32) { claim::<u64>(Global::from(counter), out, scope_of(scope)); });
// Atomic store then load of the work-item's own slot, with every fence variant.
entry!(load_store(table: *mut u32, out: *mut u32, scope: u32, order: u32) {
    let t = local_id_x(); let s = scope_of(scope);
    let (store_order, load_order) = match order {
        0 => (Ordering::Relaxed, Ordering::Relaxed), 4 => (Ordering::SeqCst, Ordering::SeqCst), _ => (Ordering::Release, Ordering::Acquire) };
    Global::from(table).offset_by(Elements32(t)).atomic_store(t * 7 + 1, store_order, s);
    for code in 0..5 { for scope in 0..3 { fence(order_of(code), scope_of(scope)); } }
    Global::from(out).offset_by(Elements32(t)).store(Global::from(table).offset_by(Elements32(t)).atomic_load(load_order, s));
});
// Unaligned byte-exact and word-spanning transfers at a runtime skew. Per
// work-item: u16 at 0, u32 at 2, u64 at 6, u128 at 14 and u32 at 30 of a 32-byte
// source row; the same values are stored unaligned into a 48-byte output row.
#[inline(always)]
unsafe fn unaligned(source: &impl Memory<u8>, out: *mut u8, skew: usize) {
    let s = source.clone().offset_elements((local_id_x() * 32) as usize + skew);
    let o = Global::from(out).offset_elements((local_id_x() * 48) as usize + skew);
    let a: u16 = s.clone().load_unaligned();
    let b: u32 = s.clone().offset_elements(2).load_unaligned();
    let c: u64 = s.clone().offset_elements(6).load_unaligned_spanning();
    let d: u128 = s.clone().offset_elements(14).load_unaligned_spanning();
    let e: u32 = s.clone().offset_elements(30).load_unaligned_spanning();
    o.clone().store_unaligned(a);
    o.clone().offset_elements(2).store_unaligned(b);
    o.clone().offset_elements(6).store_unaligned(c);
    o.clone().offset_elements(14).store_unaligned(d);
    o.clone().offset_elements(30).store_unaligned(e);
}
entry!(unaligned_global(input: *const u8, out: *mut u8, skew: u32) { unaligned(&Global::from(input), out, skew as usize); });

#[cfg(target_arch = "nvptx64")]
mod cuda_only {
    use super::*;
    use clumsy_compute::shared_memory;
    // Release store, workgroup barrier, acquire load of the next work-item's slot.
    entry!(handoff(table: *mut u32, out: *mut u32) {
        let t = local_id_x(); let m = Global::from(table);
        m.clone().offset_by(Elements32(t)).atomic_store(t * 7 + 1, Ordering::Release, Scope::Workgroup);
        clumsy_compute::workgroup::barrier();
        Global::from(out).offset_by(Elements32(t)).store(m.offset_by(Elements32((t + 1) % 128)).atomic_load(Ordering::Acquire, Scope::Workgroup));
    });
    // Shared-memory atomics at workgroup scope: eight u32 words as in rmw, two
    // u64 words (add, compare-exchange counter), previous add values per work-item.
    entry!(shared_atomics(out: *mut u32, out64: *mut u64) {
        let t = local_id_x();
        shared_memory!(words: [u32; 8]); shared_memory!(wide: [u64; 2]);
        if t == 0 {
            for i in 0..8 { words.clone().offset_elements(i).store(if i == 6 { u32::MAX } else if i == 3 { u32::MAX } else { 0u32 }); }
            wide.clone().offset_elements(0).store(0u64); wide.clone().offset_elements(1).store(0u64);
        }
        clumsy_compute::workgroup::barrier();
        let previous = words.clone().offset_elements(0).atomic_rmw(AtomicOp::Add, 1u32, Ordering::Relaxed, Scope::Workgroup);
        words.clone().offset_elements(1).atomic_rmw(AtomicOp::Max, t * 3, Ordering::AcqRel, Scope::Workgroup);
        words.clone().offset_elements(2).atomic_rmw(AtomicOp::Or, 1u32 << (t % 32), Ordering::Relaxed, Scope::Workgroup);
        words.clone().offset_elements(3).atomic_rmw(AtomicOp::Min, 1000 - t, Ordering::Relaxed, Scope::Workgroup);
        words.clone().offset_elements(4).atomic_rmw(AtomicOp::Xor, 1u32 << (t % 32), Ordering::Relaxed, Scope::Workgroup);
        words.clone().offset_elements(5).atomic_rmw(AtomicOp::Sub, 2u32, Ordering::Relaxed, Scope::Workgroup);
        words.clone().offset_elements(6).atomic_rmw(AtomicOp::And, !(1u32 << (t % 32)), Ordering::Relaxed, Scope::Workgroup);
        words.clone().offset_elements(7).atomic_rmw(AtomicOp::Exchange, t + 1, Ordering::Relaxed, Scope::Workgroup);
        wide.clone().offset_elements(0).atomic_rmw(AtomicOp::Add, u64::from(t + 1), Ordering::Relaxed, Scope::Workgroup);
        loop {
            let current: u64 = wide.clone().offset_elements(1).atomic_load(Ordering::Relaxed, Scope::Workgroup);
            if wide.clone().offset_elements(1).atomic_compare_exchange(current, current + 1, Ordering::Relaxed, Scope::Workgroup) == current { break; }
        }
        Global::from(out).offset_by(Elements32(8 + t)).store(previous);
        clumsy_compute::workgroup::barrier();
        if t == 0 {
            for i in 0..8 { Global::from(out).offset_elements(i).store(words.clone().offset_elements(i).load::<u32>()); }
            for i in 0..2 { Global::from(out64).offset_elements(i).store(wide.clone().offset_elements(i).load::<u64>()); }
        }
    });
    // Shared memory with runtime scope/order selectors: every shared-space
    // instruction form reaches the assembler. Per-work-item slots take an atomic
    // store/load pair; work-item 0 publishes the add count, compare-exchange
    // counter, f32 sum and signed minimum after the workgroup barrier.
    entry!(shared_scoped(out: *mut u32, scope: u32, order: u32) {
        let t = local_id_x(); let s = scope_of(scope); let o = order_of(order);
        let (store_order, load_order) = match order {
            0 => (Ordering::Relaxed, Ordering::Relaxed), 4 => (Ordering::SeqCst, Ordering::SeqCst), _ => (Ordering::Release, Ordering::Acquire) };
        shared_memory!(slots: [u32; 128]); shared_memory!(count: [u32; 1]); shared_memory!(claims: [u32; 1]);
        shared_memory!(sum: [f32; 1]); shared_memory!(lowest: [i32; 1]);
        if t == 0 { count.clone().store(0u32); claims.clone().store(0u32); sum.clone().store(0f32); lowest.clone().store(i32::MAX); }
        clumsy_compute::workgroup::barrier();
        slots.clone().offset_by(Elements32(t)).atomic_store(t * 7 + 1, store_order, s);
        fence(o, s);
        let own: u32 = slots.clone().offset_by(Elements32(t)).atomic_load(load_order, s);
        count.clone().atomic_rmw(AtomicOp::Add, 1u32, o, s);
        loop {
            let current: u32 = claims.clone().atomic_load(Ordering::Relaxed, s);
            if claims.clone().atomic_compare_exchange(current, current + 1, o, s) == current { break; }
        }
        sum.clone().atomic_rmw(AtomicOp::Add, t as f32 + 0.5, o, s);
        lowest.clone().atomic_rmw(AtomicOp::Min, 64 - t as i32, o, s);
        Global::from(out).offset_by(Elements32(t)).store(own);
        clumsy_compute::workgroup::barrier();
        if t == 0 {
            Global::from(out).offset_elements(128).store(count.clone().load::<u32>());
            Global::from(out).offset_elements(129).store(claims.clone().load::<u32>());
            Global::from(out).offset_elements(130).store(sum.clone().load::<f32>().to_bits());
            Global::from(out).offset_elements(131).store(lowest.clone().load::<i32>() as u32);
        }
    });
    // Stage the rows into shared memory, then run the same unaligned transfers.
    entry!(unaligned_shared(input: *const u8, out: *mut u8, skew: u32) {
        let t = local_id_x();
        shared_memory!(rows: [u8; 4160]);
        for i in 0..32 { rows.clone().offset_by(Elements32(t * 32 + i)).store(Global::from(input).offset_by(Elements32(t * 32 + i)).load::<u8>()); }
        if t == 0 { for i in 4096..4160 { rows.clone().offset_elements(i).store(Global::from(input).offset_elements(i).load::<u8>()); } }
        clumsy_compute::workgroup::barrier();
        unaligned(&rows, out, skew as usize);
    });
}
