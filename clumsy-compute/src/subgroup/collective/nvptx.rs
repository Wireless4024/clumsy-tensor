//! NVVM instructions operate on the calling lane and its declared member mask.
use super::*;
use crate::subgroup;
use clumsy_gpu_intrinsics::nvvm;

#[inline(always)]
pub(super) unsafe fn shuffle<T: ShuffleValue, const N: usize, const W: u32>(
    _: &SubgroupValue<T, N>,
    _: u32,
    value: T,
    mask: u64,
    b: u32,
    mode: ShuffleMode,
) -> T
where
    Width<N>: SubgroupWidth,
{
    let mask = mask as u32;
    let b = b & 31;
    unsafe {
        match mode {
            ShuffleMode::Index => subgroup::shuffle::<W, T>(mask, value, b),
            ShuffleMode::Up => subgroup::shuffle_up::<W, T>(mask, value, b),
            ShuffleMode::Down => subgroup::shuffle_down::<W, T>(mask, value, b),
            ShuffleMode::Xor => subgroup::shuffle_xor::<W, T>(mask, value, b),
        }
    }
}
#[inline(always)]
unsafe fn shuffle_word(mask: u32, value: u32, b: u32, c: u32, mode: ShuffleMode) -> (u32, bool) {
    let [out, valid] = unsafe {
        match mode {
            ShuffleMode::Index => nvvm::shfl_sync_idx_i32p(mask, value, b, c),
            ShuffleMode::Up => nvvm::shfl_sync_up_i32p(mask, value, b, c),
            ShuffleMode::Down => nvvm::shfl_sync_down_i32p(mask, value, b, c),
            ShuffleMode::Xor => nvvm::shfl_sync_bfly_i32p(mask, value, b, c),
        }
    };
    (out, valid != 0)
}
#[inline(always)]
pub(super) unsafe fn control<T: ShuffleValue>(
    _: &SubgroupValue<T, 32>,
    _: u32,
    value: T,
    mask: u64,
    b: u32,
    c: u32,
    mode: ShuffleMode,
) -> (T, bool) {
    let bits = value.shuffle_bits();
    let mask = mask as u32;
    let (low, valid) = unsafe { shuffle_word(mask, bits as u32, b, c, mode) };
    let high = if size_of::<T>() > 4 {
        (unsafe { shuffle_word(mask, (bits >> 32) as u32, b, c, mode) }.0 as u64) << 32
    } else {
        0
    };
    (T::from_shuffle_bits(low as u64 | high), valid)
}
#[inline(always)]
pub(super) unsafe fn match_any<T: ShuffleValue, const N: usize>(_: &SubgroupValue<T, N>, value: T, mask: u64) -> u64
where
    Width<N>: SubgroupWidth,
{
    let out = unsafe {
        if size_of::<T>() > 4 {
            nvvm::match_any_sync_i64(mask as u32, value.shuffle_bits())
        } else {
            nvvm::match_any_sync_i32(mask as u32, value.shuffle_bits() as u32)
        }
    };
    out as u64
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
    let [out, p] = unsafe {
        if size_of::<T>() > 4 {
            nvvm::match_all_sync_i64p(mask as u32, value.shuffle_bits())
        } else {
            nvvm::match_all_sync_i32p(mask as u32, value.shuffle_bits() as u32)
        }
    };
    (out as u64, p != 0)
}
#[inline(always)]
pub(super) unsafe fn ballot<const N: usize>(_: &SubgroupValue<bool, N>, value: bool, mask: u64) -> u64
where
    Width<N>: SubgroupWidth,
{
    (unsafe { subgroup::ballot(mask as u32, value) }) as u64
}
#[inline(always)]
pub(super) unsafe fn vote<const N: usize>(_: &SubgroupValue<bool, N>, value: bool, mask: u64, op: Vote) -> bool
where
    Width<N>: SubgroupWidth,
{
    let m = mask as u32;
    let v = u32::from(value);
    let result = unsafe {
        match op {
            Vote::Any => nvvm::vote_any_sync(m, v),
            Vote::All => nvvm::vote_all_sync(m, v),
            Vote::Uniform => nvvm::vote_uni_sync(m, v),
        }
    };
    result != 0
}
#[cfg(target_feature = "sm_80")]
#[inline(always)]
pub(super) unsafe fn reduce<T: ShuffleValue, const N: usize>(
    _: &SubgroupValue<T, N>,
    _: u32,
    value: T,
    mask: u64,
    op: Reduction,
) -> T
where
    Width<N>: SubgroupWidth,
{
    // NVVM redux is value-first; shuffle and vote are mask-first.
    let v = value.shuffle_bits() as u32;
    let m = mask as u32;
    let result = unsafe {
        match op {
            Reduction::Add => nvvm::redux_sync_add(v, m),
            Reduction::Min => nvvm::redux_sync_min(v, m),
            Reduction::Max => nvvm::redux_sync_max(v, m),
            Reduction::UMin => nvvm::redux_sync_umin(v, m),
            Reduction::UMax => nvvm::redux_sync_umax(v, m),
            Reduction::And => nvvm::redux_sync_and(v, m),
            Reduction::Or => nvvm::redux_sync_or(v, m),
            Reduction::Xor => nvvm::redux_sync_xor(v, m),
        }
    };
    T::from_shuffle_bits(result as u64)
}
#[inline(always)]
pub(super) unsafe fn sync<const N: usize>(members: SubgroupValue<LaneMask<N>, N>)
where
    Width<N>: SubgroupWidth,
{
    if let Some(mask) = members.values.get() {
        unsafe { subgroup::sync(Width::<N>::mask_bits(mask) as u32) }
    }
}
