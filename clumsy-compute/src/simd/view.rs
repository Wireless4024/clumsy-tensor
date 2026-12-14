//! Borrowed body/tail metadata; values are loaded through the original Memory.
use crate::encoding::DenseBlock;
use crate::memory::{
    Memory,
    MemoryValue,
};
use core::{
    marker::PhantomData,
    mem::size_of,
    ops::Range,
};

/// Indexed view returned by a packet's `split_simd` method.
///
/// The body counts packets; the tail counts stored elements, including whole
/// packed values. Copying or splitting a view copies only metadata. Each load
/// offsets a Copy memory handle so backend alignment and address-space access
/// are preserved without reading through an escaping payload reference.
///
/// This is not a Rust slice: no reference to the payload escapes, and scratch
/// may be rewritten between reads under Memory's access/synchronization rules.
/// The view borrows the handle, not proof that an external allocation stays live.
/// See <https://doc.rust-lang.org/core/slice/fn.from_raw_parts.html> for the
/// additional contracts a real payload slice would impose.
///
/// ```
/// use clumsy_compute::{Simd128, memory::Global};
/// #[repr(align(16))] struct Aligned([f32; 11]);
/// let input = Aligned(core::array::from_fn(|i| i as f32));
/// let memory = Global::from(&input.0);
/// let (body, tail) = unsafe { Simd128::split_simd::<true>(&memory, 11) };
/// assert_eq!((body.len(), tail.len()), (2, 3));
/// let job = body.subslice(1..2);
/// assert_eq!(unsafe { job.load(0) }.into_buffer(), [4.0, 5.0, 6.0, 7.0]);
/// assert_eq!(unsafe { tail.load(2) }, 10.0);
/// ```
/// ```compile_fail
/// use clumsy_compute::{Simd128, memory::Global};
/// #[repr(align(16))] struct Aligned([u32; 4]);
/// let input = Aligned([0; 4]);
/// let body = {
///     let memory = Global::from(&input.0);
///     unsafe { Simd128::split_simd::<true>(&memory, 4).0 }
/// };
/// let _ = unsafe { body.load(0) }; // The borrowed handle no longer exists.
/// ```
/// ```compile_fail
/// use clumsy_compute::{Simd128, memory::Global};
/// #[repr(align(16))] struct Aligned([u32; 4]);
/// let input = Aligned([0; 4]);
/// let memory = Global::from(&input.0);
/// let (body, _) = unsafe { Simd128::split_simd::<true>(&memory, 4) };
/// let _: &[Simd128<u32>] = &body; // No implicit payload slice or reference.
/// ```
pub struct SimdView<'a, T, V, M, const ALIGNED: bool> {
    memory: &'a M,
    start: usize,
    count: usize,
    marker: PhantomData<fn() -> (T, V)>,
}
impl<T, V, M, const A: bool> Copy for SimdView<'_, T, V, M, A> {}
impl<T, V, M, const A: bool> Clone for SimdView<'_, T, V, M, A> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: MemoryValue, V: MemoryValue, M: Memory<T>, const A: bool> SimdView<'_, T, V, M, A> {
    /// Number of V items, not bytes or unpacked logical lanes.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.count
    }
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Non-consuming lookup. Panics before any memory access if index >= len().
    /// # Safety
    /// The selected V must currently be initialized, readable and valid, with
    /// no conflicting accesses and the chosen alignment. Keep the backing live
    /// and complete pending producers/peer synchronization before reading.
    #[inline(always)]
    pub unsafe fn load(&self, index: usize) -> V {
        assert!(index < self.count, "view index out of bounds");
        self.load_unchecked(index)
    }
    /// Lookup for an already-bounded kernel loop; no index check.
    /// # Safety
    /// All of load's obligations apply, and index must be less than len().
    #[inline(always)]
    pub unsafe fn load_unchecked(&self, index: usize) -> V {
        let cursor = self
            .memory
            .offset_elements(self.start + index * (size_of::<V>() / size_of::<T>()));
        if A { cursor.load_aligned() } else { cursor.load() }
    }
    /// Partition in V items. No pointer query or payload access.
    /// Panics for a reversed or out-of-bounds range. Empty end ranges are valid.
    #[inline(always)]
    pub fn subslice(&self, range: Range<usize>) -> Self {
        assert!(
            range.start <= range.end && range.end <= self.count,
            "invalid view range"
        );
        Self {
            memory: self.memory,
            start: self.start + range.start * (size_of::<V>() / size_of::<T>()),
            count: range.end - range.start,
            marker: PhantomData,
        }
    }
    /// Split in V items. Panics if index > len(); neither view owns new storage.
    #[inline(always)]
    pub fn split_at(&self, index: usize) -> (Self, Self) {
        (self.subslice(0..index), self.subslice(index..self.count))
    }
}

// Only packet constructors can create the metadata. Their unsafe extent
// contract bounds all subsequent safe range arithmetic, including end ranges.
#[inline(always)]
pub(super) unsafe fn split<
    T: MemoryValue,
    P: DenseBlock<Element = T> + MemoryValue,
    M: Memory<T>,
    const ALIGNED: bool,
>(
    memory: &M,
    len: usize,
) -> (SimdView<'_, T, P, M, ALIGNED>, SimdView<'_, T, T, M, false>) {
    const {
        assert!(size_of::<T>() > 0);
        assert!(P::VALUES * size_of::<T>() == P::BYTES);
        assert!(size_of::<P>() == P::BYTES);
        assert!(
            ALIGNED || !cfg!(any(clumsy_cuda, clumsy_hip)),
            "GPU unaligned packet mode is unavailable"
        );
    }
    let count = len / P::VALUES;
    let tail_start = count * P::VALUES;
    (
        SimdView {
            memory,
            start: 0,
            count,
            marker: PhantomData,
        },
        SimdView {
            memory,
            start: tail_start,
            count: len - tail_start,
            marker: PhantomData,
        },
    )
}
