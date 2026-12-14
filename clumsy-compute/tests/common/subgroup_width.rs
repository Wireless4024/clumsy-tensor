//! Identical CPU/native algorithms for both physical extents. Only entry wrappers
//! choose storage and kernel ABI; references in the host tests do not call these.
use clumsy_compute::{
    memory::{
        Memory,
        Writable,
    },
    subgroup::{
        LaneMask,
        ShuffleValue,
        SubgroupValue as V,
        SubgroupWidth,
        Width,
    },
    workgroup::WorkgroupValue,
};

/// Exercise omitted widths through the public value and block interfaces.
#[inline(always)]
pub unsafe fn default_width(output: impl Memory<u64, Access: Writable>) {
    const N: usize = clumsy_compute::subgroup::DEFAULT_LANES;
    let _ = WorkgroupValue::<_, 2>::from_fn(
        #[inline(always)]
        |w| {
            let lanes = V::<u32>::lanes();
            let members = V::<_>::splat(V::<u32>::FULL_MASK);
            let votes = unsafe { lanes.map(|l| l == 0 || l == N as u32 - 1).ballot(members) };
            let peers = unsafe { lanes.shuffle_xor::<{ N as u32 }>(members, V::splat(N as u32 / 2)) };
            votes
                .map(Width::<N>::mask_bits)
                .zip(peers, |m, p| (m, p))
                .for_each(|l, (m, p)| unsafe {
                    let row = output.offset_elements(((w * N as u32 + l) as usize) * 4);
                    row.set(0, w as u64);
                    row.set(1, l as u64);
                    row.set(2, m);
                    row.set(3, u64::from(p));
                });
        },
    );
}

#[inline(always)]
pub unsafe fn lanes<const N: usize>(
    input: impl Memory<u64>,
    output: impl Memory<u64, Access: Writable>,
    executing: LaneMask<N>,
    predicates: u64,
    selected: u32,
) where
    Width<N>: SubgroupWidth,
{
    let values = V::<_, N>::from_mask(executing, |l| unsafe { input.get(l as usize) });
    let p = V::<_, N>::from_mask(executing, |l| predicates & (1 << l) != 0);
    let yes = values.restrict(p).map(|v| v ^ 0x123456789abcdef0);
    let no = values.restrict(!p).map(|v| v.wrapping_add(0x3141592653589793));
    let result = p.select(yes, no);
    result.for_each(|l, v| unsafe { output.set(l as usize, v) });
    let selected = selected & (N as u32 - 1);
    let terminal = V::<_, N>::from_fn(|l| unsafe { input.get(l as usize) });
    unsafe {
        terminal.write_lane(output.offset_elements(N), selected);
    }
    let one = terminal.restrict(V::<_, N>::from_fn(|l| l == selected));
    unsafe {
        one.write_lane(output.offset_elements(N + 1), selected);
    }
}

#[inline(always)]
pub unsafe fn controlled<T: ShuffleValue>(
    input: impl Memory<u64>,
    operands: impl Memory<u64>,
    output: impl Memory<u64, Access: Writable>,
    executing: u32,
    mode: u32,
) {
    use clumsy_compute::subgroup::ShuffleMode;
    let values = V::<_, 32>::from_mask(executing, |l| T::from_shuffle_bits(unsafe { input.get(l as usize) }));
    let packed = V::<_, 32>::from_mask(executing, |l| unsafe { operands.get(l as usize) });
    let mode = match mode {
        0 => ShuffleMode::Index,
        1 => ShuffleMode::Up,
        2 => ShuffleMode::Down,
        _ => ShuffleMode::Xor,
    };
    let (result, valid) = unsafe {
        values.shuffle_control(
            V::splat(executing),
            packed.map(|v| v as u32),
            packed.map(|v| (v >> 32) as u32),
            mode,
        )
    };
    result
        .zip(valid, |v, p| {
            (v.shuffle_bits() & (u64::MAX >> (64 - size_of::<T>() * 8)), p)
        })
        .for_each(|l, (v, p)| unsafe {
            output.set(l as usize * 2, v);
            output.set(l as usize * 2 + 1, u64::from(p));
        });
}

#[inline(always)]
pub unsafe fn exchange<T: ShuffleValue, const N: usize, const S: u32>(
    input: impl Memory<u64>,
    operands: impl Memory<u32>,
    output: impl Memory<u64, Access: Writable>,
    executing: LaneMask<N>,
    mode: u32,
) where
    Width<N>: SubgroupWidth,
{
    let values = V::<_, N>::from_mask(executing, |l| T::from_shuffle_bits(unsafe { input.get(l as usize) }));
    let b = V::<_, N>::from_mask(executing, |l| unsafe { operands.get(l as usize) });
    let members = V::<_, N>::splat(executing);
    let result = unsafe {
        match mode {
            0 => values.shuffle::<S>(members, b),
            1 => values.shuffle_up::<S>(members, b),
            2 => values.shuffle_down::<S>(members, b),
            _ => values.shuffle_xor::<S>(members, b),
        }
    };
    result
        .for_each(|l, v| unsafe { output.set(l as usize, v.shuffle_bits() & (u64::MAX >> (64 - size_of::<T>() * 8))) });
}

#[inline(always)]
pub unsafe fn groups<T: ShuffleValue, const N: usize, const S: u32>(
    keys: impl Memory<u64>,
    input: impl Memory<i32>,
    predicates: u64,
    output: impl Memory<u64, Access: Writable>,
    executing: LaneMask<N>,
) where
    Width<N>: SubgroupWidth,
{
    const {
        assert!(S as usize == N);
    }
    let keys = V::<_, N>::from_mask(executing, |l| T::from_shuffle_bits(unsafe { keys.get(l as usize) }));
    let values = V::<i32, N>::from_mask(executing, |l| unsafe { input.get(l as usize) });
    let masks = V::<_, N>::splat(executing);
    let members = unsafe { keys.match_any(masks) };
    let p = V::<_, N>::from_mask(executing, |l| predicates & (1 << l) != 0);
    let (all_keys, same) = unsafe { keys.match_all(masks) };
    let (matched, matched_p) = unsafe { keys.match_all(members) };
    let (first, leader) = unsafe { members.elect_first() };
    let write = #[inline(always)]
    |col: usize, v: V<u64, N>| v.for_each(|l, x| unsafe { output.set(l as usize * 18 + col, x) });
    write(0, members.map(Width::<N>::mask_bits));
    write(1, unsafe { p.ballot(members) }.map(Width::<N>::mask_bits));
    write(2, unsafe { p.any(members) }.map(u64::from));
    write(3, unsafe { p.all(members) }.map(u64::from));
    write(4, unsafe { p.uniform(members) }.map(u64::from));
    write(5, all_keys.map(Width::<N>::mask_bits));
    write(6, same.map(u64::from));
    write(7, matched.map(Width::<N>::mask_bits));
    write(8, matched_p.map(u64::from));
    write(9, first.map(u64::from));
    write(10, leader.map(u64::from));
    write(11, unsafe { values.reduce_add(members) }.map(|v| v as u32 as u64));
    write(12, unsafe { values.reduce_min(members) }.map(|v| v as u32 as u64));
    write(13, unsafe { values.reduce_max(members) }.map(|v| v as u32 as u64));
    write(14, unsafe { values.reduce_and(members) }.map(|v| v as u32 as u64));
    write(15, unsafe { values.reduce_or(members) }.map(|v| v as u32 as u64));
    write(16, unsafe { values.reduce_xor(members) }.map(|v| v as u32 as u64));
    write(
        17,
        unsafe { values.shuffle::<S>(members, first) }.map(|v| v as u32 as u64),
    );
}

#[inline(always)]
pub unsafe fn unsigned<const N: usize>(
    input: impl Memory<u32>,
    masks: impl Memory<u64>,
    output: impl Memory<u32, Access: Writable>,
    executing: LaneMask<N>,
) where
    Width<N>: SubgroupWidth,
{
    let v = V::<u32, N>::from_mask(executing, |l| unsafe { input.get(l as usize) });
    let m = V::<_, N>::from_mask(executing, |l| {
        Width::<N>::mask_from_bits(unsafe { masks.get(l as usize) })
    });
    let write = #[inline(always)]
    |col: usize, v: V<u32, N>| v.for_each(|l, x| unsafe { output.set(l as usize * 6 + col, x) });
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
pub unsafe fn filtered<const N: usize>(
    output: impl Memory<u32, Access: Writable>,
    executing: LaneMask<N>,
    predicates: u64,
) where
    Width<N>: SubgroupWidth,
{
    let lanes = V::<_, N>::from_mask(executing, |l| l);
    let p = lanes.map(|l| predicates & (1 << l) != 0);
    let members = unsafe { p.ballot(V::<_, N>::splat(executing)) };
    let live = lanes.restrict(p);
    let members = members.restrict(p);
    let sum = unsafe { live.reduce_add(members) };
    (sum + members.map(|m| Width::<N>::mask_bits(m).count_ones()))
        .for_each(|l, v| unsafe { output.set(l as usize, v) });
}

/// Each disjoint group publishes to its own slots, then reads the next physical
/// member. The second sync separates readers from the following round's writers.
#[inline(always)]
pub unsafe fn handoff<const N: usize>(
    memory: impl Memory<u32, Access: Writable>,
    masks: impl Memory<u64>,
    output: impl Memory<u32, Access: Writable>,
    executing: LaneMask<N>,
) where
    Width<N>: SubgroupWidth,
{
    let lanes = V::<_, N>::from_mask(executing, |l| l);
    let members = V::<_, N>::from_mask(executing, |l| {
        Width::<N>::mask_from_bits(unsafe { masks.get(l as usize) })
    });
    let peers = lanes.zip(members, |l, m| {
        let m = Width::<N>::mask_bits(m);
        let next = if l == 63 { 0 } else { m & (u64::MAX << (l + 1)) };
        if next == 0 {
            m.trailing_zeros()
        } else {
            next.trailing_zeros()
        }
    });
    let mut sums = lanes.map(|_| 0u32);
    for round in 0..17 {
        lanes.for_each(|l, _| unsafe { memory.set(l as usize, l ^ (round * 0x12345)) });
        unsafe {
            members.sync();
        }
        let values = peers.map(|p| unsafe { memory.get(p as usize) });
        sums = sums.zip(values, |a, b| a.wrapping_add(b));
        unsafe {
            members.sync();
        }
    }
    sums.for_each(|l, v| unsafe { output.set(l as usize, v) });
}

#[inline(always)]
pub unsafe fn phases<const N: usize>(
    memory: impl Memory<u32, Access: Writable>,
    output: impl Memory<u32, Access: Writable>,
) where
    Width<N>: SubgroupWidth,
{
    let mut values = WorkgroupValue::<_, 3, N>::from_fn(
        #[inline(always)]
        |w| V::<_, N>::from_fn(|l| 100 * w + l),
    );
    for _ in 0..17 {
        values.for_each(
            #[inline(always)]
            |w, v| v.for_each(|l, x| unsafe { memory.set((w * N as u32 + l) as usize, x) }),
        );
        unsafe {
            clumsy_compute::workgroup::barrier();
        }
        values.for_each_mut(
            #[inline(always)]
            |w, v| *v = V::<_, N>::from_fn(|l| unsafe { memory.get((((w + 1) % 3) * N as u32 + l) as usize) + 1 }),
        );
        unsafe {
            clumsy_compute::workgroup::barrier();
        }
    }
    values.for_each(
        #[inline(always)]
        |w, v| v.for_each(|l, x| unsafe { output.set((w * N as u32 + l) as usize, x) }),
    );
}
