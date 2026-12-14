//! The algorithms in this file are compiled verbatim for host and CUDA.
//! No cfg branches, CPU fallback trees, launch runners or thread emulation.
use clumsy_compute::{
    memory::Global,
    subgroup::{
        FULL_MASK,
        ShuffleMode,
        ShuffleValue,
        SubgroupValue,
    },
};
type W<T> = SubgroupValue<T, 32>;

/// Full-subgroup row reduction; inactive input lanes start with +0.
/// # Safety
/// Valid disjoint buffers. CUDA: a complete warp calls with common row arguments.
#[inline(always)]
pub unsafe fn row_sum(input: *const f32, count: usize, output: *mut f32) {
    let mut sums = W::from_fn(|lane| {
        let mut sum = 0.0;
        let mut index = lane as usize;
        while index < count {
            sum += unsafe { input.add(index).read() };
            index += 32;
        }
        sum
    });
    for distance in [16, 8, 4, 2, 1] {
        let peers = unsafe { sums.shuffle_xor::<32>(W::splat(FULL_MASK), W::splat(distance)) };
        sums = sums + peers;
    }
    unsafe {
        sums.write_lane(Global::from(output), 0);
    }
}

/// Hillis-Steele inclusive scan using the shuffle's actual in-range predicate.
/// # Safety
/// At least 32 input/output values; full warp and disjoint storage on CUDA.
#[inline(always)]
pub unsafe fn scan(input: *const u32, output: *mut u32) {
    let mut values = W::from_fn(|lane| unsafe { input.add(lane as usize).read() });
    for distance in [1, 2, 4, 8, 16] {
        let (peers, inside) =
            unsafe { values.shuffle_control(W::splat(FULL_MASK), W::splat(distance), W::splat(0), ShuffleMode::Up) };
        let added = values.zip(peers, |a, b| a.wrapping_add(b));
        values = inside.select(added, values);
    }
    values.for_each(|lane, value| unsafe {
        output.add(lane as usize).write(value);
    });
}

/// Full PTX shuffle controls with independent lane masks, b/c and result predicates.
/// # Safety
/// Each buffer has 32 slots; live slots valid; physical source/group contract holds.
#[inline(always)]
#[allow(clippy::too_many_arguments, reason = "Preserve the same CPU/device oracle signature")]
pub unsafe fn exchange<T: ShuffleValue>(
    input: *const u64,
    masks: *const u32,
    operands: *const u32,
    controls: *const u32,
    output: *mut u64,
    flags: *mut u32,
    executing: u32,
    mode: ShuffleMode,
) {
    let values = W::from_mask(executing, |lane| {
        T::from_shuffle_bits(unsafe { input.add(lane as usize).read() })
    });
    let members = W::from_mask(executing, |lane| unsafe { masks.add(lane as usize).read() });
    let b = W::from_mask(executing, |lane| unsafe { operands.add(lane as usize).read() });
    let c = W::from_mask(executing, |lane| unsafe { controls.add(lane as usize).read() });
    let (values, predicates) = unsafe { values.shuffle_control(members, b, c, mode) };
    values.for_each(|lane, value| unsafe {
        output
            .add(lane as usize)
            .write(value.shuffle_bits() & (u64::MAX >> (64 - size_of::<T>() * 8)));
    });
    predicates.for_each(|lane, p| unsafe {
        flags.add(lane as usize).write(u32::from(p));
    });
}

/// Votes and grouped integer reductions composed with match-derived masks.
/// # Safety
/// 32 input slots and 32*18 output slots; executing lanes exist on CUDA.
#[inline(always)]
#[cfg(any(
    not(any(target_arch = "nvptx64", target_arch = "amdgpu")),
    all(target_arch = "nvptx64", target_feature = "sm_80")
))]
pub unsafe fn groups(keys: *const u64, input: *const i32, predicates: u32, output: *mut u64, executing: u32) {
    let keys = W::from_mask(executing, |lane| unsafe { keys.add(lane as usize).read() });
    let values = W::from_mask(executing, |lane| unsafe { input.add(lane as usize).read() });
    let masks = W::splat(executing);
    let members = unsafe { keys.match_any(masks) };
    let p = W::from_mask(executing, |lane| predicates & (1 << lane) != 0);
    let (all_keys, same) = unsafe { keys.match_all(masks) };
    let (matched, matched_p) = unsafe { keys.match_all(members) };
    let (first, leader) = unsafe { members.elect_first() };
    let write = |column: usize, column_values: W<u64>| {
        column_values.for_each(|lane, v| unsafe {
            output.add(lane as usize * 18 + column).write(v);
        });
    };
    write(0, members.map(u64::from));
    write(1, unsafe { p.ballot(members) }.map(u64::from));
    write(2, unsafe { p.any(members) }.map(u64::from));
    write(3, unsafe { p.all(members) }.map(u64::from));
    write(4, unsafe { p.uniform(members) }.map(u64::from));
    write(5, all_keys.map(u64::from));
    write(6, same.map(u64::from));
    write(7, matched.map(u64::from));
    write(8, matched_p.map(u64::from));
    write(9, first.map(u64::from));
    write(10, leader.map(u64::from));
    write(11, unsafe { values.reduce_add(members) }.map(|v| v as u32 as u64));
    write(12, unsafe { values.reduce_min(members) }.map(|v| v as u32 as u64));
    write(13, unsafe { values.reduce_max(members) }.map(|v| v as u32 as u64));
    write(14, unsafe { values.reduce_and(members) }.map(|v| v as u32 as u64));
    write(15, unsafe { values.reduce_or(members) }.map(|v| v as u32 as u64));
    write(16, unsafe { values.reduce_xor(members) }.map(|v| v as u32 as u64));
    let selected = unsafe { values.shuffle::<32>(members, first) };
    write(17, selected.map(|v| v as u32 as u64));
}

/// Ballot before restriction, then independent group work; unselected lanes never write.
/// # Safety
/// 32 output slots; executing describes the physical participants on CUDA.
#[inline(always)]
#[cfg(any(
    not(any(target_arch = "nvptx64", target_arch = "amdgpu")),
    all(target_arch = "nvptx64", target_feature = "sm_80")
))]
pub unsafe fn filtered(output: *mut u32, executing: u32, predicates: u32) {
    let lanes = W::from_mask(executing, |lane| lane);
    let p = lanes.map(|lane| predicates & (1 << lane) != 0);
    let members = unsafe { p.ballot(W::splat(executing)) };
    let live = lanes.restrict(p);
    let members = members.restrict(p);
    let sum = unsafe { live.reduce_add(members) };
    let count = members.map(u32::count_ones);
    (sum + count).for_each(|lane, v| unsafe {
        output.add(lane as usize).write(v);
    });
}

/// Same phase-structured memory algorithm on native CPU memory or CUDA shared
/// memory. Sync validates domains on CPU; GPU race freedom is tested separately.
/// # Safety
/// Live storage for 32 words and disjoint output; peer lanes exist in executing.
#[inline(always)]
pub unsafe fn handoff(memory: *mut u32, output: *mut u32, executing: u32) {
    let lanes = W::from_mask(executing, |lane| lane);
    let members = W::from_mask(executing, |_| executing);
    let peers = lanes.map(|lane| {
        let next = if lane == 31 {
            0
        } else {
            executing & (u32::MAX << (lane + 1))
        };
        if next == 0 {
            executing.trailing_zeros()
        } else {
            next.trailing_zeros()
        }
    });
    let mut sums = lanes.map(|_| 0u32);
    for round in 0..17 {
        lanes.for_each(|lane, _| unsafe {
            memory.add(lane as usize).write(lane ^ (round * 0x12345));
        });
        unsafe {
            members.sync();
        }
        let values = peers.map(|peer| unsafe { memory.add(peer as usize).read() });
        sums = sums.zip(values, |a, b| a.wrapping_add(b));
        unsafe {
            members.sync();
        }
    }
    sums.for_each(|lane, value| unsafe {
        output.add(lane as usize).write(value);
    });
}

#[inline(always)]
#[cfg(any(
    not(any(target_arch = "nvptx64", target_arch = "amdgpu")),
    all(target_arch = "nvptx64", target_feature = "sm_80")
))]
pub unsafe fn unsigned(input: *const u32, masks: *const u32, output: *mut u32, executing: u32) {
    let v = W::from_mask(executing, |lane| unsafe { input.add(lane as usize).read() });
    let m = W::from_mask(executing, |lane| unsafe { masks.add(lane as usize).read() });
    let write = |col: usize, values: W<u32>| {
        values.for_each(|lane, x| unsafe {
            output.add(lane as usize * 6 + col).write(x);
        })
    };
    unsafe {
        write(0, v.reduce_add(m));
        write(1, v.reduce_min(m));
        write(2, v.reduce_max(m));
        write(3, v.reduce_and(m));
        write(4, v.reduce_or(m));
        write(5, v.reduce_xor(m));
    }
}

#[inline(always)]
pub unsafe fn matching<T: ShuffleValue>(input: *const u64, masks: *const u32, output: *mut u64, executing: u32) {
    let v = W::from_mask(executing, |lane| {
        T::from_shuffle_bits(unsafe { input.add(lane as usize).read() })
    });
    let m = W::from_mask(executing, |lane| unsafe { masks.add(lane as usize).read() });
    let any = unsafe { v.match_any(m) };
    let (all, p) = unsafe { v.match_all(m) };
    any.zip(all, |a, b| (a, b))
        .zip(p, |(a, b), p| (a, b, p))
        .for_each(|lane, (a, b, p)| unsafe {
            output.add(lane as usize * 3).write(a as u64);
            output.add(lane as usize * 3 + 1).write(b as u64);
            output.add(lane as usize * 3 + 2).write(u64::from(p));
        });
}
