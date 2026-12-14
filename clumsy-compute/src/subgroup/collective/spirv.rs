//! Subgroup operations on the calling lane's logical subgroup. Membership is
//! applied to what the subgroup's executing lanes exchanged, in 32-bit words: a
//! subgroup of this target has 32 lanes, and a shader need not have wider integers.
use super::*;
use crate::subgroup::native;

#[inline(always)]
pub(super) unsafe fn shuffle<T: ShuffleValue, const N: usize, const W: u32>(
    _: &SubgroupValue<T, N>,
    lane: u32,
    value: T,
    _: u64,
    b: u32,
    mode: ShuffleMode,
) -> T
where
    Width<N>: SubgroupWidth,
{
    unsafe { native::shuffle(value, portable_source::<N, W>(lane, b, mode)) }
}
#[inline(always)]
pub(super) unsafe fn control<T: ShuffleValue>(
    _: &SubgroupValue<T, 32>,
    lane: u32,
    value: T,
    _: u64,
    b: u32,
    c: u32,
    mode: ShuffleMode,
) -> (T, bool) {
    let (peer, valid) = source(lane, b, c, mode);
    (unsafe { native::shuffle(value, peer) }, valid)
}
#[inline(always)]
pub(super) unsafe fn match_any<T: ShuffleValue, const N: usize>(_: &SubgroupValue<T, N>, value: T, mask: u64) -> u64
where
    Width<N>: SubgroupWidth,
{
    let mask = mask as u32;
    let mut found = 0u32;
    unsafe {
        native::for_each_active(
            value,
            #[inline(always)]
            |peer, v| {
                if mask & (1 << peer) != 0 && v.shuffle_bits() == value.shuffle_bits() {
                    found |= 1 << peer;
                }
            },
        );
    }
    found as u64
}
#[inline(always)]
pub(super) unsafe fn match_all<T: ShuffleValue, const N: usize>(
    _: &SubgroupValue<T, N>,
    value: T,
    mask: u64,
) -> (u64, bool)
where
    Width<N>: SubgroupWidth,
{
    let members = mask as u32;
    let mut equal = true;
    unsafe {
        native::for_each_active(
            value,
            #[inline(always)]
            |peer, v| {
                if members & (1 << peer) != 0 && v.shuffle_bits() != value.shuffle_bits() {
                    equal = false;
                }
            },
        );
    }
    (if equal { mask } else { 0 }, equal)
}
#[inline(always)]
pub(super) unsafe fn ballot<const N: usize>(_: &SubgroupValue<bool, N>, value: bool, mask: u64) -> u64
where
    Width<N>: SubgroupWidth,
{
    (unsafe { native::ballot(value) } & mask as u32) as u64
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
    _: &SubgroupValue<T, N>,
    lane: u32,
    value: T,
    mask: u64,
    op: Reduction,
) -> T
where
    Width<N>: SubgroupWidth,
{
    let mask = mask as u32;
    let mut acc = value.shuffle_bits() as u32;
    unsafe {
        native::for_each_active(
            value,
            #[inline(always)]
            |peer, v| {
                if peer != lane && mask & (1 << peer) != 0 {
                    acc = op.combine(acc, v.shuffle_bits() as u32);
                }
            },
        );
    }
    T::from_shuffle_bits(acc as u64)
}
/// LLVM's shader backend has no barrier of subgroup scope, so a subgroup cannot
/// order its memory here; the builder rejects an entry that asks.
#[inline(always)]
pub(super) unsafe fn sync<const N: usize>(_: SubgroupValue<LaneMask<N>, N>)
where
    Width<N>: SubgroupWidth,
{
    crate::spirv::unsupported_cooperative();
}
