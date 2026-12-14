//! Logical subgroup extent and its membership representation.
mod sealed {
    pub trait Sealed {}
}

/// A logical subgroup width. CPU and AMD support 32 or 64 lanes; CUDA and
/// shaders support only 32. This marker does not change the hardware mode.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Width<const LANES: usize>;

/// Width capability checked by SubgroupValue, WorkgroupValue and TiledCopy.
/// On AMD the width must match the compiled wave mode. A shuffle can select
/// a smaller segment without changing the subgroup or its membership mask.
#[allow(private_bounds)]
pub trait SubgroupWidth: sealed::Sealed {
    type Mask: Copy + core::fmt::Debug + Eq;
    const LANES: usize;
    const FULL_MASK: Self::Mask;
    #[doc(hidden)]
    fn mask_bits(mask: Self::Mask) -> u64;
    #[doc(hidden)]
    fn mask_from_bits(bits: u64) -> Self::Mask;
}

/// Membership bits in subgroup lane positions: u32 for 32 lanes, u64 for 64.
/// Lane IDs and shuffle source indices remain u32 at either width.
pub type LaneMask<const LANES: usize> = <Width<LANES> as SubgroupWidth>::Mask;

macro_rules! width {
    ($lanes:literal,$mask:ty) => {
        impl sealed::Sealed for Width<$lanes> {}
        impl SubgroupWidth for Width<$lanes> {
            type Mask = $mask;
            const LANES: usize = $lanes;
            const FULL_MASK: $mask = <$mask>::MAX;
            #[inline(always)]
            fn mask_bits(mask: $mask) -> u64 {
                mask as u64
            }
            #[inline(always)]
            fn mask_from_bits(bits: u64) -> $mask {
                bits as $mask
            }
        }
    };
}
width!(32, u32);
cfg_if::cfg_if! {
    if #[cfg(not(any(clumsy_cuda, clumsy_spirv)))] {
        width!(64,u64);
    }
}

#[inline(always)]
pub(crate) fn check_native<const LANES: usize>()
where
    Width<LANES>: SubgroupWidth,
{
    // wavefrontsize folds according to the compiled kernel. Rust cfg
    // does not reliably expose that mode; never silently truncate it.
    // A shader subgroup is logical, so its one width needs no check; each of its
    // cooperative operations decides whether the record has a form for it.
    #[cfg(clumsy_hip)]
    assert!(
        super::native_width() == LANES as u32,
        "subgroup width differs from the compiled AMD wave mode"
    );
}

pub(super) const fn check_segment<const LANES: usize, const W: u32>()
where
    Width<LANES>: SubgroupWidth,
{
    assert!(
        W > 0 && W <= LANES as u32 && W.is_power_of_two(),
        "invalid power-of-two shuffle segment width"
    );
}
