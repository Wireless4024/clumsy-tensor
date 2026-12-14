//! CPU collective leaves read the same snapshot of the participating lanes.
use super::*;

#[inline(always)]
pub(super) unsafe fn shuffle<T: ShuffleValue, const N: usize, const W: u32>(
    values: &SubgroupValue<T, N>,
    lane: u32,
    _: T,
    mask: u64,
    operand: u32,
    mode: ShuffleMode,
) -> T
where
    Width<N>: SubgroupWidth,
{
    let peer = portable_source::<N, W>(lane, operand, mode);
    assert!(
        mask & (1 << peer) != 0,
        "lane {lane} shuffles from nonmember lane {peer}"
    );
    values.values[peer as usize].expect("shuffle source lane has no value")
}
#[inline(always)]
pub(super) unsafe fn control<T: ShuffleValue>(
    values: &SubgroupValue<T, 32>,
    lane: u32,
    _: T,
    mask: u64,
    b: u32,
    c: u32,
    mode: ShuffleMode,
) -> (T, bool) {
    let (peer, valid) = source(lane, b, c, mode);
    assert!(
        mask & (1 << peer) != 0,
        "lane {lane} shuffles from nonmember lane {peer}"
    );
    (
        values.values[peer as usize].expect("shuffle source lane has no value"),
        valid,
    )
}
#[inline(always)]
pub(super) unsafe fn match_any<T: ShuffleValue, const N: usize>(
    values: &SubgroupValue<T, N>,
    value: T,
    mask: u64,
) -> u64
where
    Width<N>: SubgroupWidth,
{
    let mut found = 0;
    for (peer, slot) in values.values.iter().enumerate() {
        if mask & (1 << peer) != 0 && slot.unwrap().shuffle_bits() == value.shuffle_bits() {
            found |= 1 << peer;
        }
    }
    found
}
#[inline(always)]
pub(super) unsafe fn match_all<T: ShuffleValue, const N: usize>(
    values: &SubgroupValue<T, N>,
    value: T,
    mask: u64,
) -> (u64, bool)
where
    Width<N>: SubgroupWidth,
{
    let equal = (0..N)
        .all(|peer| mask & (1 << peer) == 0 || values.values[peer].unwrap().shuffle_bits() == value.shuffle_bits());
    (if equal { mask } else { 0 }, equal)
}
#[inline(always)]
pub(super) unsafe fn ballot<const N: usize>(values: &SubgroupValue<bool, N>, _: bool, mask: u64) -> u64
where
    Width<N>: SubgroupWidth,
{
    let mut bits = 0;
    for (peer, slot) in values.values.iter().enumerate() {
        if mask & (1 << peer) != 0 && slot.unwrap() {
            bits |= 1 << peer;
        }
    }
    bits
}
#[inline(always)]
pub(super) unsafe fn vote<const N: usize>(values: &SubgroupValue<bool, N>, value: bool, mask: u64, op: Vote) -> bool
where
    Width<N>: SubgroupWidth,
{
    op.evaluate(unsafe { ballot(values, value, mask) }, mask)
}
#[inline(always)]
pub(super) unsafe fn reduce<T: ShuffleValue, const N: usize>(
    values: &SubgroupValue<T, N>,
    _: u32,
    _: T,
    mask: u64,
    op: Reduction,
) -> T
where
    Width<N>: SubgroupWidth,
{
    let first = mask.trailing_zeros() as usize;
    let mut result = values.values[first].unwrap().shuffle_bits() as u32;
    let mut rest = mask & !(1 << first);
    while rest != 0 {
        let peer = rest.trailing_zeros() as usize;
        rest &= rest - 1;
        result = op.combine(result, values.values[peer].unwrap().shuffle_bits() as u32);
    }
    T::from_shuffle_bits(result as u64)
}
#[inline(always)]
pub(super) unsafe fn sync<const N: usize>(members: SubgroupValue<LaneMask<N>, N>)
where
    Width<N>: SubgroupWidth,
{
    members.check_groups(&members);
}
