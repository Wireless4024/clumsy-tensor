//! Workgroup vector-copy partitions.
//! Mappings return byte offsets; Memory cursors retain stored-element offset units.
//! Copies issue transfers only. Commit/wait and publication/reuse are separate.
use super::{
    AsyncCopyTarget,
    L2Prefetch,
    Memory,
    MemoryValue,
    Writable,
};
use crate::{
    Simd128,
    layout::Mapping,
    subgroup::{
        SubgroupValue,
        SubgroupWidth,
        Width,
    },
    workgroup::WorkgroupValue,
};
use core::marker::PhantomData;

/// Row-major transactions across W complete subgroups of LANES work items (DEFAULT_LANES).
/// BYTES is 4, 8 or 16. AMD supports its native wave32/64 geometry.
/// Coordinates count stored T values; both mappings yield BYTE offsets. Each
/// transaction is visited exactly once. Source and destination mappings may be
/// different vector-preserving swizzles. No padding, implicit tails or allocation.
/// CPU visits all work items; a GPU invocation visits only its own transactions.
///
/// ```
/// use clumsy_compute::{layout::Layout,
///     memory::{Global, Memory, TiledCopy, CpAsync}};
/// #[repr(align(16))] struct Aligned([u32; 32]);
/// let input = Aligned(core::array::from_fn(|i| i as u32));
/// let mut storage = Aligned([0u32; 32]);
/// let scratch = storage.0.as_mut_ptr();
/// let copy = TiledCopy::<u32, 4, 16>::new([4, 8]);
/// let layout = Layout::row_major::<u32>([4, 8]);
/// unsafe {
///     copy.copy_async(&Global::from(&input.0), layout, &scratch, layout);
///     CpAsync::commit_group().wait();
///     clumsy_compute::workgroup::barrier();
/// }
/// for i in 0..32 { assert_eq!(unsafe { scratch.get(i) }, i as u32); }
/// ```
/// ```compile_fail
/// use clumsy_compute::memory::TiledCopy;
/// const BAD: TiledCopy<u16, 4, 16> = TiledCopy::new([2, 7]);
/// ```
/// ```compile_fail
/// use clumsy_compute::memory::TiledCopy;
/// const BAD: TiledCopy<u32, 4, 3> = TiledCopy::new([2, 8]);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct TiledCopy<T, const W: usize, const BYTES: usize, const LANES: usize = { crate::subgroup::DEFAULT_LANES }>
where
    Width<LANES>: SubgroupWidth,
{
    shape: [usize; 2],
    marker: PhantomData<fn() -> T>,
}
impl<T: MemoryValue, const W: usize, const BYTES: usize, const LANES: usize> TiledCopy<T, W, BYTES, LANES>
where
    Width<LANES>: SubgroupWidth,
{
    pub const fn new(shape: [usize; 2]) -> Self {
        crate::workgroup::validate_subgroups::<LANES>(W);
        assert!(
            BYTES == 4 || BYTES == 8 || BYTES == 16,
            "copy width must be 4,8,16 bytes"
        );
        assert!(
            size_of::<T>() != 0 && BYTES.is_multiple_of(size_of::<T>()),
            "transfer must contain whole stored elements"
        );
        if shape[0] != 0 && shape[1] != 0 {
            assert!(
                shape[1].is_multiple_of(BYTES / size_of::<T>()),
                "copy row must contain whole transactions"
            );
            let count = match shape[0].checked_mul(shape[1] / (BYTES / size_of::<T>())) {
                Some(n) => n,
                None => panic!("copy transaction count overflow"),
            };
            assert!(count <= isize::MAX as usize / BYTES, "copy byte count exceeds isize");
        }
        Self {
            shape,
            marker: PhantomData,
        }
    }
    pub const fn shape(&self) -> [usize; 2] {
        self.shape
    }
    pub const fn transactions(&self) -> usize {
        if self.shape[0] == 0 || self.shape[1] == 0 {
            0
        } else {
            self.shape[0] * (self.shape[1] / (BYTES / size_of::<T>()))
        }
    }
    pub const fn rounds(&self) -> usize {
        self.transactions().div_ceil(W * LANES)
    }
    #[inline(always)]
    fn at(&self, transaction: usize) -> [usize; 2] {
        let columns = self.shape[1] / (BYTES / size_of::<T>());
        [transaction / columns, transaction % columns * (BYTES / size_of::<T>())]
    }
    /// Visit lane-local transaction origins. No collectives in the callback.
    /// Preserve uniform rounds with predicated missing transactions: the oracle's
    /// per-work-item stride alternative retained extra address/control work in GEMMs.
    /// Callback inlining is independent of this wrapper's inline attribute; see
    /// [WorkgroupValue](crate::workgroup::WorkgroupValue#code-generation-and-callback-boundaries).
    #[inline(always)]
    pub fn for_each(&self, mut f: impl FnMut([usize; 2])) {
        let count = self.transactions();
        if count == 0 {
            return;
        }
        let _phase = WorkgroupValue::<(), W, LANES>::from_fn(
            #[inline(always)]
            |subgroup| {
                SubgroupValue::<_, LANES>::from_fn(
                    #[inline(always)]
                    |lane| subgroup * LANES as u32 + lane,
                )
                .for_each(
                    #[inline(always)]
                    |_, local_id| {
                        for round in 0..self.rounds() {
                            let i = round * (W * LANES) + local_id as usize;
                            if i < count {
                                f(self.at(i));
                            }
                        }
                    },
                );
            },
        );
    }
    /// Bitwise synchronous copy. Empty shapes do not inspect backings.
    /// Mapping diagnostics follow debug assertions on every backend.
    /// # Safety
    /// Exactly W complete subgroups participate with common metadata. Each mapped
    /// transfer is aligned, contiguous and valid in its memory space. Source is
    /// initialized/visible; destination is writable. Regions are disjoint and
    /// destination transactions do not overlap. Finish prior conflicting work;
    /// publish results to peers separately. No scalar encoding conversion occurs.
    /// Coordinates and intermediate offsets are in their mappings' domains.
    #[inline(always)]
    pub unsafe fn copy<S: Memory<T>, D: Memory<T>>(
        &self,
        source: &S,
        source_layout: impl Mapping<Input = [usize; 2], Output = usize>,
        destination: &D,
        destination_layout: impl Mapping<Input = [usize; 2], Output = usize>,
    ) where
        D::Access: Writable,
    {
        if self.transactions() == 0 {
            return;
        }
        let source = (*source).cast::<u8>();
        let destination = (*destination).cast::<u8>();
        self.for_each(
            #[inline(always)]
            |c| {
                let s = source.offset_elements(segment::<T, BYTES>(&source_layout, c));
                let d = destination.offset_elements(segment::<T, BYTES>(&destination_layout, c));
                match BYTES {
                    4 => d.store_aligned(s.load_aligned::<u32>()),
                    8 => d.store_aligned(s.load_aligned::<u64>()),
                    16 => d.store_aligned(s.load_aligned::<Simd128<u8>>()),
                    _ => unreachable!(),
                }
            },
        );
    }
    /// Issue pair-supported copies; no hidden commit, wait or barrier.
    /// # Safety
    /// copy's storage/participation rules and Memory::cp_async's pending-source,
    /// destination, lifetime and completion rules apply. CPU/pre-SM80 copies are
    /// blocking, without changing the algorithm's phase boundaries.
    #[inline(always)]
    pub unsafe fn copy_async<S: Memory<T>, D: Memory<T>>(
        &self,
        source: &S,
        source_layout: impl Mapping<Input = [usize; 2], Output = usize>,
        destination: &D,
        destination_layout: impl Mapping<Input = [usize; 2], Output = usize>,
    ) where
        D::Access: Writable,
        D::Rebind<u8>: AsyncCopyTarget<S::Rebind<u8>>,
    {
        self.copy_async_with_hint(L2Prefetch::None, source, source_layout, destination, destination_layout);
    }
    /// Issue the same transactions as [`Self::copy_async`] with an advisory
    /// source cache hint. Copy width, bounds and completion are unchanged.
    /// # Safety
    /// The storage and participation requirements of [`Self::copy_async`] apply.
    #[inline(always)]
    pub unsafe fn copy_async_with_hint<S: Memory<T>, D: Memory<T>>(
        &self,
        hint: L2Prefetch,
        source: &S,
        source_layout: impl Mapping<Input = [usize; 2], Output = usize>,
        destination: &D,
        destination_layout: impl Mapping<Input = [usize; 2], Output = usize>,
    ) where
        D::Access: Writable,
        D::Rebind<u8>: AsyncCopyTarget<S::Rebind<u8>>,
    {
        if self.transactions() == 0 {
            return;
        }
        let source = (*source).cast::<u8>();
        let destination = (*destination).cast::<u8>();
        self.for_each(
            #[inline(always)]
            |c| {
                let s = source.offset_elements(segment::<T, BYTES>(&source_layout, c));
                let d = destination.offset_elements(segment::<T, BYTES>(&destination_layout, c));
                D::Rebind::<u8>::copy(&s, &d, BYTES, BYTES, hint);
            },
        );
    }
}
impl<T: MemoryValue, const W: usize, const BYTES: usize, const LANES: usize> Mapping for TiledCopy<T, W, BYTES, LANES>
where
    Width<LANES>: SubgroupWidth,
{
    /// `[local_id, round]`: linear work-item index and its transaction round.
    type Input = [usize; 2];
    type Output = [usize; 2];
    #[inline(always)]
    fn map(&self, [local_id, round]: Self::Input) -> Self::Output {
        assert!(local_id < W * LANES, "work item outside copy partition");
        let i = round
            .checked_mul(W * LANES)
            .and_then(
                #[inline(always)]
                |v| v.checked_add(local_id),
            )
            .expect("copy round overflow");
        assert!(i < self.transactions(), "no transaction for this work item and round");
        self.at(i)
    }
    #[inline(always)]
    unsafe fn map_unchecked(&self, [local_id, round]: Self::Input) -> Self::Output {
        self.at(round * (W * LANES) + local_id)
    }
}
#[inline(always)]
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "T drives assertion-enabled vector contiguity validation"
)]
unsafe fn segment<T, const BYTES: usize>(
    layout: &impl Mapping<Input = [usize; 2], Output = usize>,
    c: [usize; 2],
) -> usize {
    cfg_if::cfg_if! {
        if #[cfg(not(debug_assertions))] {
            unsafe { layout.map_unchecked(c) }
        } else {
            let base=layout.map(c);
            for i in 0..BYTES/size_of::<T>() {
                let col=c[1].checked_add(i).expect("copy coordinate overflow");
                let got=layout.map([c[0],col]);
                let expected=base.checked_add(i*size_of::<T>()).expect("copy address overflow");
                crate::device_assert!(got==expected,"TiledCopy::contiguous_vector");
            }
            base
        }
    }
}
