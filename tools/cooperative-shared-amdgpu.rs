//! Native LDS handle checks, including separate MIR users and pointer escape.
//! This raw multi-argument ABI fixture intentionally builds without the AMD
//! plugin. Keep full barriers here: shared_barrier's LDS fence markers require
//! that plugin. The separate static-shared fixture exercises its scoped fences.
use clumsy_compute::{
    Simd128,
    execution::local_id_x,
    memory::{
        AtomicOp,
        CpAsync,
        Global,
        LaunchShared,
        Memory,
        MemoryInfo,
        ReadOnly,
        RelativeOffset::Elements32,
        Scope,
        SharedMemory,
    },
};
use core::sync::atomic::Ordering;
const N: usize = clumsy_compute::subgroup::DEFAULT_LANES;

macro_rules! stage {
    ($name:ident,$s:literal,$w:literal,$b:literal) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "gpu-kernel" fn $name(
            input: *const u8,
            out: *mut u8,
            steps: u32,
            rows: u32,
            cols: u32,
            swizzle: u32,
        ) {
            let scratch = LaunchShared::<u8>::first(12288).view();
            super::staged_copy::run::<$s, $w, $b, N>(&scratch, input, out, steps, rows, cols, swizzle);
        }
    };
}
stage!(stage1w1b4, 1, 1, 4);
stage!(stage2w3b8, 2, 3, 8);
stage!(stage3w4b16, 3, 4, 16);

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn copy_prefix(input: *const u8, out: *mut u8, bytes: u32, valid: u32) {
    let scratch = LaunchShared::<u8>::first(96).view();
    for i in 0..96 {
        scratch.clone().offset_elements(i).store(0xa5u8);
    }
    Global::from(input).cp_async_zfill(&scratch.clone().offset_elements(16), bytes as usize, valid as usize);
    CpAsync::commit_group().wait();
    CpAsync::wait_group::<2>();
    CpAsync::wait_all();
    for i in 0..96 {
        Global::from(out)
            .offset_elements(i)
            .store(scratch.clone().offset_elements(i).load::<u8>());
    }
}

// Keep handle users separate through MIR; AMD's LLVM always-inliner may inline
// them later, retaining the one launch-sized AS3 base rather than cloning it.
#[inline(never)]
unsafe fn write_shared(slot: SharedMemory<u8>, input: *const u8) {
    for i in 0..8 {
        slot.clone()
            .offset_elements(i * 16)
            .store(Simd128::<u8>::splat_bits(0xa5));
    }
    macro_rules! put {
        ($t:ty,$i:literal) => {
            slot.clone()
                .offset_elements($i)
                .store(Global::from(input).offset_elements($i).load::<$t>());
        };
    }
    put!(u8, 0);
    put!(u16, 2);
    put!(u32, 4);
    put!(u64, 8);
    put!(Simd128<u8>, 16);
    put!([u8; 3], 44);
    put!([u8; 32], 48);
    slot.clone()
        .offset_elements(33)
        .store_unaligned(Global::from(input).offset_elements(33).load_unaligned::<u64>());
    slot.offset_elements(80)
        .as_mut_ptr()
        .cast::<u32>()
        .write(input.add(80).cast::<u32>().read());
}
#[inline(never)]
unsafe fn read_shared(slot: SharedMemory<u8, ReadOnly>, out: *mut u8) {
    for i in 0..8 {
        Global::from(out)
            .offset_elements(i * 16)
            .store(slot.clone().offset_elements(i * 16).load::<Simd128<u8>>());
    }
    macro_rules! get {
        ($t:ty,$i:literal) => {
            Global::from(out)
                .offset_elements($i)
                .store(slot.clone().offset_elements($i).load::<$t>());
        };
    }
    get!(u8, 0);
    get!(u16, 2);
    get!(u32, 4);
    get!(u64, 8);
    get!(Simd128<u8>, 16);
    get!([u8; 3], 44);
    get!([u8; 32], 48);
    Global::from(out)
        .offset_elements(33)
        .store_unaligned(slot.clone().offset_elements(33).load_unaligned_spanning::<u64>());
    out.add(80)
        .cast::<u32>()
        .write(slot.clone().offset_elements(80).as_ptr().cast::<u32>().read());
    let mut aligned = true;
    for power in 0..10 {
        let bytes = 1usize << power;
        aligned &= slot.is_aligned_by(bytes) == slot.as_ptr().addr().is_multiple_of(bytes);
    }
    out.add(124).cast::<u32>().write(aligned as u32);
}
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn shared_io(input: *const u8, out: *mut u8) {
    let t = local_id_x();
    let scratch = LaunchShared::<u8>::new(16, 128 * 128).view();
    let peer = (t + 1) % 128;
    for phase in 0..2 {
        let at = ((phase * 128 + t) * 128) as usize;
        write_shared(
            scratch.clone().offset_by(Elements32(t * 128)),
            input.add(at),
        );
        clumsy_compute::workgroup::barrier();
        read_shared(
            scratch.clone().offset_by(Elements32(peer * 128)).read_only(),
            out.add(at),
        );
        clumsy_compute::workgroup::barrier();
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn shared_atomics(out: *mut u64) {
    const SLOTS: LaunchShared<u32> = LaunchShared::first(128);
    const WIDE: LaunchShared<u64> = LaunchShared::after(&SLOTS, 3);
    const SUM: LaunchShared<f32> = LaunchShared::after(&WIDE, 1);
    const LOW: LaunchShared<i32> = LaunchShared::after(&SUM, 1);
    let t = local_id_x();
    let slots = SLOTS.view();
    let wide = WIDE.view();
    let sum = SUM.view();
    let low = LOW.view();
    if t == 0 {
        for i in 0..3 {
            wide.clone().offset_elements(i).store(0u64);
        }
        sum.clone().store(0f32);
        low.clone().store(i32::MAX);
    }
    clumsy_compute::workgroup::barrier();
    slots
        .clone()
        .offset_by(Elements32(t))
        .atomic_store(t * 7 + 1, Ordering::Release, Scope::Workgroup);
    out.add(t as usize)
        .write(slots.offset_by(Elements32(t)).atomic_load(Ordering::Acquire, Scope::Workgroup) as u64);
    wide.clone()
        .atomic_rmw(AtomicOp::Add, 1u64, Ordering::Relaxed, Scope::Workgroup);
    loop {
        let old = wide
            .clone()
            .offset_elements(1)
            .atomic_load(Ordering::Relaxed, Scope::Workgroup);
        if wide
            .clone()
            .offset_elements(1)
            .atomic_compare_exchange(old, old + 1, Ordering::AcqRel, Scope::Workgroup)
            == old
        {
            out.add((128 + t) as usize).write(old);
            break;
        }
    }
    wide.clone().offset_elements(2).cast::<f64>().atomic_rmw(
        AtomicOp::Add,
        t as f64 + 0.5,
        Ordering::SeqCst,
        Scope::Workgroup,
    );
    sum.clone()
        .atomic_rmw(AtomicOp::Add, t as f32 + 0.5, Ordering::AcqRel, Scope::Workgroup);
    low.clone()
        .atomic_rmw(AtomicOp::Min, 64 - t as i32, Ordering::Relaxed, Scope::Workgroup);
    clumsy_compute::workgroup::barrier();
    if t == 0 {
        for i in 0..3 {
            out.add(256 + i).write(wide.clone().offset_elements(i).load::<u64>());
        }
        out.add(259).write(sum.load::<f32>().to_bits() as u64);
        out.add(260).write(low.load::<i32>() as u32 as u64);
    }
}
