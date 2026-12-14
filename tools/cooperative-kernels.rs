//! Production subgroup/tile/staged consumers. Independent controls are deliberately
//! explicit, while oracle algorithms are also compiled by CPU tests.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch, stmt_expr_attributes)]
#![allow(unsafe_op_in_unsafe_fn, dead_code)]
use clumsy_compute::{
    Simd128,
    workgroup::WorkgroupValue,
    layout::Layout,
    memory::{
        CpAsync,
        Global,
        Memory,
        TiledCopy,
    },
    shared_memory,
    subgroup::{
        self,
        ShuffleMode,
        SubgroupValue,
    },
};
#[path = "../clumsy-compute/tests/common/subgroup_value.rs"]
mod algorithms;
#[path = "cooperative-bigint.rs"]
mod bigint_product;
#[path = "../clumsy-compute/tests/common/byte_splat.rs"]
mod byte_splat;
#[path = "../clumsy-compute/tests/common/staged_copy.rs"]
mod staged_copy;
// One scalar thread probes the width compiled into this image before testing.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn bigint_native_width(out: *mut u32) {
    out.write(32);
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn bigint_mul_word(
    a: *const u32,
    out: *mut u32,
    high: *mut u32,
    n: usize,
    stored: usize,
    m: u32,
) {
    bigint_product::product::<32>(a, out, high, n, stored, m);
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn bigint_mul_word_chain(
    a: *mut u32,
    b: *mut u32,
    high: *mut u32,
    n: usize,
    stride: usize,
    count: usize,
    steps: u32,
    m: u32,
) {
    bigint_product::chain::<true, 32>(a, b, high, n, stride, count, steps, m);
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn bigint_mul_word_scalar_chain(
    a: *mut u32,
    b: *mut u32,
    high: *mut u32,
    n: usize,
    stride: usize,
    count: usize,
    steps: u32,
    m: u32,
) {
    bigint_product::chain::<false, 32>(a, b, high, n, stride, count, steps, m);
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn splat_bytes(input: *const u8, out: *mut u8, count: u32) {
    byte_splat::run(input, out, count);
}
#[inline(always)]
fn local_index() -> u32 {
    let (x, y, z, nx, ny): (u32, u32, u32, u32, u32);
    unsafe {
        core::arch::asm!("mov.u32 {x}, %tid.x; mov.u32 {y}, %tid.y; mov.u32 {z}, %tid.z; mov.u32 {nx}, %ntid.x; mov.u32 {ny}, %ntid.y;",
        x=out(reg32)x,y=out(reg32)y,z=out(reg32)z,nx=out(reg32)nx,ny=out(reg32)ny,options(pure,nomem,nostack));
    }
    x + nx * (y + ny * z)
}
macro_rules! exchange {
    ($name:ident,$ty:ty) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            input: *const u64,
            masks: *const u32,
            operands: *const u32,
            controls: *const u32,
            output: *mut u64,
            flags: *mut u32,
            executing: u32,
            mode: u32,
        ) {
            let mode = match mode {
                0 => ShuffleMode::Index,
                1 => ShuffleMode::Up,
                2 => ShuffleMode::Down,
                _ => ShuffleMode::Xor,
            };
            algorithms::exchange::<$ty>(input, masks, operands, controls, output, flags, executing, mode);
        }
    };
}
exchange!(exchange_u8, u8);
exchange!(exchange_u16, u16);
exchange!(exchange_u32, u32);
exchange!(exchange_u64, u64);
exchange!(exchange_half, clumsy_compute::F16);
exchange!(exchange_pair, clumsy_compute::F16x2);
exchange!(exchange_fp8x4, clumsy_compute::F8E4M3FNx4);
exchange!(exchange_fp4x4, clumsy_compute::F4E2M1FNx4);
exchange!(exchange_scale, clumsy_compute::F8E8M0FNU);
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn row_sum(input: *const f32, n: usize, out: *mut f32) {
    algorithms::row_sum(input, n, out);
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn scan(input: *const u32, out: *mut u32) {
    algorithms::scan(input, out);
}
macro_rules! bigint {
    ($name:ident,$operation:ident,$count:expr) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(a: *const u32, b: *const u32, out: *mut u32, flag: *mut u32, n: usize) {
            use clumsy_compute::big_integer::{
                UnsignedView,
                $operation,
            };
            let n = match $count {
                Some(limbs) => limbs,
                None => n,
            };
            $operation::<32>(
                &UnsignedView::new(Global::from(a), n),
                &UnsignedView::new(Global::from(b), n),
                &UnsignedView::new(Global::from(out), n),
            )
            .write_lane(flag, 0);
        }
    };
}
bigint!(bigint_add, add_into, None);
bigint!(bigint_sub, sub_into, None);
bigint!(bigint_add_4096, add_into, Some(128));
bigint!(bigint_sub_4096, sub_into, Some(128));
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn bigint_compare(a: *const u32, b: *const u32, out: *mut i32, n: usize) {
    use clumsy_compute::big_integer::{
        UnsignedView,
        compare,
    };
    compare::<32>(
        &UnsignedView::new(Global::from(a), n),
        &UnsignedView::new(Global::from(b), n),
    )
    .map(|order| order as i32)
    .write_lane(out, 0);
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn bigint_add_shared_4096(
    a: *const u32,
    b: *const u32,
    out: *mut u32,
    flag: *mut u32,
    _n: usize,
) {
    use clumsy_compute::big_integer::{
        UnsignedView,
        add_into,
    };
    shared_memory!(scratch:[u32;128]);
    add_into::<32>(
        &UnsignedView::new(Global::from(a), 128),
        &UnsignedView::new(Global::from(b), 128),
        &UnsignedView::new(scratch.clone(), 128),
    )
    .write_lane(flag, 0);
    SubgroupValue::<_, 32>::splat(u32::MAX).sync();
    SubgroupValue::<_, 32>::lanes().for_each(
        #[inline(always)]
        |lane, _| {
            for i in 0..4 {
                let index = lane as usize * 4 + i;
                Global::from(out)
                    .set(index, scratch.get(index));
            }
        },
    );
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn handoff(out: *mut u32, executing: u32) {
    shared_memory!(scratch:[u32;32]);
    algorithms::handoff(scratch.as_mut_ptr(), out, executing);
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn matching32(keys: *const u64, masks: *const u32, out: *mut u64, executing: u32) {
    algorithms::matching::<u32>(keys, masks, out, executing);
}
clumsy_compute::__cfg_if! {
 if #[cfg(target_feature="sm_80")] {
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn groups(keys:*const u64,input:*const i32,predicates:u32,out:*mut u64,executing:u32){algorithms::groups(keys,input,predicates,out,executing);}
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn unsigned(input:*const u32,masks:*const u32,out:*mut u32,executing:u32){algorithms::unsigned(input,masks,out,executing);}
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn filtered(out:*mut u32,executing:u32,predicates:u32){algorithms::filtered(out,executing,predicates);}
 }
}

#[inline(always)]
unsafe fn phase_exchange<const W: usize>(out: *mut u32) {
    shared_memory!(scratch:[u32;1024]);
    let mut values = WorkgroupValue::<_, W>::from_fn(|w| SubgroupValue::<_, 32>::from_fn(|l| 100 * w + l));
    for _ in 0..3 {
        values.for_each(|w, v| v.for_each(|l, x| scratch.set((w * 32 + l) as usize, x)));
        clumsy_compute::workgroup::barrier();
        values.for_each_mut(|w, v| {
            *v = SubgroupValue::<_, 32>::from_fn(|l| {
                scratch
                    .get((((w + 1) % W as u32) * 32 + l) as usize)
                    + 1
            })
        });
        clumsy_compute::workgroup::barrier();
    }
    values.for_each(|w, v| v.for_each(|l, x| out.add((w * 32 + l) as usize).write(x)));
}
macro_rules! phase {
    ($name:ident,$w:literal) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(out: *mut u32) {
            phase_exchange::<$w>(out);
        }
    };
}
phase!(phase1, 1);
phase!(phase3, 3);
phase!(phase4, 4);
phase!(phase8, 8);
phase!(phase32, 32);

// One fixed allocation, explicit slots. Byte maps adapt the Memory element view
// once; no hidden per-stage storage or dummy transactions.
#[inline(always)]
unsafe fn stage_run<const S: usize, const W: usize, const B: usize>(
    input: *const u8,
    out: *mut u8,
    steps: u32,
    rows: u32,
    cols: u32,
    swizzle: u32,
) {
    shared_memory!(scratch:[u8;12288]);
    staged_copy::run::<S, W, B, 32>(&scratch, input, out, steps, rows, cols, swizzle);
}
macro_rules! stage {
    ($name:ident,$s:literal,$w:literal,$b:literal) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            input: *const u8,
            out: *mut u8,
            steps: u32,
            rows: u32,
            cols: u32,
            swizzle: u32,
        ) {
            stage_run::<$s, $w, $b>(input, out, steps, rows, cols, swizzle);
        }
    };
}
stage!(stage1w1b4, 1, 1, 4);
stage!(stage2w3b8, 2, 3, 8);
stage!(stage3w4b16, 3, 4, 16);
stage!(stage1w4b16, 1, 4, 16);
stage!(stage2w4b16, 2, 4, 16);
stage!(stage3w1b16, 3, 1, 16);

// Fixed and runtime transaction loops compared with direct assignments. The
// direct control does not use TiledCopy or WorkgroupValue and follows identical
// round ordering. Both use production memory and completion leaves.
#[inline(always)]
unsafe fn copy_control<const TILE: bool>(input: *const u8, out: *mut u8, rows: usize) {
    shared_memory!(scratch:[u8;4096]);
    let count = rows * 4;
    let local = local_index();
    if TILE {
        TiledCopy::<u8, 4, 16>::new([rows, 64]).copy_async(
            &Global::from(input),
            Layout::row_major::<u8>([rows, 64]),
            &scratch,
            Layout::row_major::<u8>([rows, 64]),
        );
    } else {
        for round in 0..count.div_ceil(128) {
            let i = round * 128 + local as usize;
            if i < count {
                Global::from(input)
                    .offset_elements(i * 16)
                    .cp_async(&scratch.clone().offset_elements(i * 16), 16);
            }
        }
    }
    CpAsync::commit_group().wait();
    clumsy_compute::workgroup::barrier();
    if TILE {
        TiledCopy::<u8, 4, 16>::new([rows, 64]).copy(
            &scratch,
            Layout::row_major::<u8>([rows, 64]),
            &Global::from(out),
            Layout::row_major::<u8>([rows, 64]),
        );
    } else {
        for round in 0..count.div_ceil(128) {
            let i = round * 128 + local as usize;
            if i < count {
                Global::from(out)
                    .offset_elements(i * 16)
                    .store(scratch.clone().offset_elements(i * 16).load::<Simd128<u8>>());
            }
        }
    }
    clumsy_compute::workgroup::barrier();
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn copy_fixed_tile(a: *const u8, b: *mut u8) {
    copy_control::<true>(a, b, 8);
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn copy_fixed_direct(a: *const u8, b: *mut u8) {
    copy_control::<false>(a, b, 8);
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn copy_runtime_tile(a: *const u8, b: *mut u8, n: u32) {
    copy_control::<true>(a, b, n as usize);
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn copy_runtime_direct(a: *const u8, b: *mut u8, n: u32) {
    copy_control::<false>(a, b, n as usize);
}

// Straight-line independent scalar PTX control for a common full-warp shuffle.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn shuffle_direct(a: *const u32, b: *mut u32) {
    let i = subgroup::lane_id();
    let v = a.add(i as usize).read();
    let r: u32;
    core::arch::asm!("shfl.sync.bfly.b32 {r}, {v}, 1, 31, -1;",r=out(reg32)r,v=in(reg32)v,options(nostack));
    b.add(i as usize).write(r);
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn shuffle_port(a: *const u32, b: *mut u32) {
    let v = SubgroupValue::<_, 32>::from_fn(|i| a.add(i as usize).read());
    let v = v.shuffle_xor::<32>(SubgroupValue::splat(u32::MAX), SubgroupValue::splat(1));
    v.for_each(|i, x| b.add(i as usize).write(x));
}
