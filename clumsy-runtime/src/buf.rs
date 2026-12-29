//! Stable owned buffers and views. Linux DMA-BUF exports are not host buffers.
//!
//! Adapted from Monoio's buffer API and its Tokio-uring antecedent.
//! See THIRD-PARTY-LICENSES for provenance and license notices.

use std::{
    ops::{
        Bound,
        Deref,
        RangeBounds,
    },
    rc::Rc,
    sync::Arc,
};

mod access;
#[cfg(target_os = "linux")]
mod dma_buf;
mod pool;
mod region;
pub use access::{
    Access,
    AccessError,
    EnqueueGuard,
    RangeAccess,
    RangeLease,
};
#[cfg(target_os = "linux")]
pub use dma_buf::{
    DmaBuf,
    MappedDestination,
};
pub use pool::{
    BufferAllocation,
    ReadBuffer,
    ReadBufferStats,
    ReadBuffers,
    ReadBytes,
    ReadBytesMut,
};

/// An owned buffer with a contiguous initialized byte prefix.
///
/// # Safety
/// `read_ptr()` must be non-null and aligned, including for an empty buffer,
/// and valid for reads of `bytes_init()` bytes within one allocation. Those
/// bytes must be initialized and the length must fit in `isize::MAX`.
/// Their allocation must stay alive and at the same address when the buffer
/// value moves, until it is returned or the operation has finished accessing it.
/// Shared access must not invalidate the allocation or shrink its initialized
/// prefix, including through `Slice::get_ref`. Borrowed byte views remain valid
/// for their lifetime; aliases must not mutate bytes while viewed or in use by I/O.
/// Neither `Send` nor `Sync` is required.
pub unsafe trait IoBuf: Unpin + 'static {
    fn read_ptr(&self) -> *const u8;
    fn bytes_init(&self) -> usize;

    /// Borrow the initialized byte prefix.
    fn as_slice(&self) -> &[u8] {
        // The unsafe trait guarantees the initialized prefix and its lifetime.
        unsafe { std::slice::from_raw_parts(self.read_ptr(), self.bytes_init()) }
    }

    /// Restrict an owned buffer to an initialized byte range.
    fn slice(self, range: impl RangeBounds<usize>) -> Slice<Self>
    where
        Self: Sized,
    {
        let (begin, end) = bounds(range, self.bytes_init());
        Slice { buf: self, begin, end }
    }
}

/// An owned buffer whose allocation can receive bytes, including spare capacity.
///
/// # Safety
/// `write_ptr()` must address the same allocation as `read_ptr()` and be valid
/// for exclusive writes of `bytes_total()` bytes, with that capacity no larger
/// than `isize::MAX`. The initialized prefix must fit within the capacity.
/// Neither pointer nor capacity may change while an
/// operation accesses the allocation. No alias may access those bytes meanwhile.
/// `set_init` must expose the supplied initialized prefix without discarding
/// previously initialized bytes or changing the allocation.
pub unsafe trait IoBufMut: IoBuf {
    fn write_ptr(&mut self) -> *mut u8;
    fn bytes_total(&mut self) -> usize;

    /// Mutably borrow only initialized bytes, not spare capacity.
    fn as_mut_slice(&mut self) -> &mut [u8] {
        let initialized = self.bytes_init();
        // The unsafe trait guarantees exclusive access to the initialized prefix.
        unsafe { std::slice::from_raw_parts_mut(self.write_ptr(), initialized) }
    }

    /// Mark the first `n` bytes initialized, retaining any longer existing prefix.
    ///
    /// # Safety
    /// `n <= bytes_total()` and every byte in `0..n` must be initialized.
    unsafe fn set_init(&mut self, n: usize);

    /// Restrict writable capacity; the start must be within the initialized prefix.
    fn slice_mut(mut self, range: impl RangeBounds<usize>) -> Slice<Self>
    where
        Self: Sized,
    {
        let (begin, end) = bounds(range, self.bytes_total());
        assert!(begin <= self.bytes_init(), "slice starts beyond initialized bytes");
        Slice { buf: self, begin, end }
    }
}

fn bounds(range: impl RangeBounds<usize>, limit: usize) -> (usize, usize) {
    let begin = match range.start_bound() {
        Bound::Included(&n) => n,
        Bound::Excluded(&n) => n.checked_add(1).expect("slice bound overflow"),
        Bound::Unbounded => 0,
    };
    let end = match range.end_bound() {
        Bound::Included(&n) => n.checked_add(1).expect("slice bound overflow"),
        Bound::Excluded(&n) => n,
        Bound::Unbounded => limit,
    };
    assert!(begin <= end && end <= limit, "slice out of bounds");
    (begin, end)
}

/// A view that owns its backing buffer, including across an asynchronous operation.
///
/// The backing value is not mutably exposed while bounds are attached to it.
/// Recover it with [`Self::into_inner`] before resizing or replacing it.
pub struct Slice<T> {
    buf: T,
    begin: usize,
    end: usize,
}

impl<T> Slice<T> {
    pub fn begin(&self) -> usize {
        self.begin
    }
    pub fn end(&self) -> usize {
        self.end
    }
    pub fn get_ref(&self) -> &T {
        &self.buf
    }
    pub fn into_inner(self) -> T {
        self.buf
    }
}
impl<T: IoBuf> Deref for Slice<T> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}
impl<T: IoBuf> AsRef<[u8]> for Slice<T> {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}
// Construction checks the bounds; neither the allocation nor bounds can be changed.
unsafe impl<T: IoBuf> IoBuf for Slice<T> {
    fn read_ptr(&self) -> *const u8 {
        unsafe { self.buf.read_ptr().add(self.begin) }
    }
    fn bytes_init(&self) -> usize {
        self.buf.bytes_init().min(self.end) - self.begin
    }
}
unsafe impl<T: IoBufMut> IoBufMut for Slice<T> {
    fn write_ptr(&mut self) -> *mut u8 {
        unsafe { self.buf.write_ptr().add(self.begin) }
    }
    fn bytes_total(&mut self) -> usize {
        self.end - self.begin
    }
    unsafe fn set_init(&mut self, n: usize) {
        assert!(n <= self.end - self.begin);
        // The slice starts in the initialized prefix and the caller initialized n bytes.
        unsafe {
            self.buf.set_init(self.begin + n);
        }
    }
}

// These owning containers keep their allocations stable when their handles move.
unsafe impl IoBuf for Vec<u8> {
    fn read_ptr(&self) -> *const u8 {
        self.as_ptr()
    }
    fn bytes_init(&self) -> usize {
        self.len()
    }
}
unsafe impl IoBufMut for Vec<u8> {
    fn write_ptr(&mut self) -> *mut u8 {
        self.as_mut_ptr()
    }
    fn bytes_total(&mut self) -> usize {
        self.capacity()
    }
    unsafe fn set_init(&mut self, n: usize) {
        if n > self.len() {
            unsafe {
                self.set_len(n);
            }
        }
    }
}
unsafe impl IoBuf for Box<[u8]> {
    fn read_ptr(&self) -> *const u8 {
        self.as_ptr()
    }
    fn bytes_init(&self) -> usize {
        self.len()
    }
}
unsafe impl IoBufMut for Box<[u8]> {
    fn write_ptr(&mut self) -> *mut u8 {
        self.as_mut_ptr()
    }
    fn bytes_total(&mut self) -> usize {
        self.len()
    }
    unsafe fn set_init(&mut self, _n: usize) {}
}
unsafe impl IoBuf for String {
    fn read_ptr(&self) -> *const u8 {
        self.as_ptr()
    }
    fn bytes_init(&self) -> usize {
        self.len()
    }
}
unsafe impl IoBuf for &'static [u8] {
    fn read_ptr(&self) -> *const u8 {
        self.as_ptr()
    }
    fn bytes_init(&self) -> usize {
        self.len()
    }
}
unsafe impl IoBuf for &'static str {
    fn read_ptr(&self) -> *const u8 {
        self.as_ptr()
    }
    fn bytes_init(&self) -> usize {
        self.len()
    }
}
unsafe impl IoBuf for &'static mut [u8] {
    fn read_ptr(&self) -> *const u8 {
        self.as_ptr()
    }
    fn bytes_init(&self) -> usize {
        self.len()
    }
}
unsafe impl IoBufMut for &'static mut [u8] {
    fn write_ptr(&mut self) -> *mut u8 {
        self.as_mut_ptr()
    }
    fn bytes_total(&mut self) -> usize {
        self.len()
    }
    unsafe fn set_init(&mut self, _n: usize) {}
}
unsafe impl IoBuf for Rc<[u8]> {
    fn read_ptr(&self) -> *const u8 {
        self.as_ptr()
    }
    fn bytes_init(&self) -> usize {
        self.len()
    }
}
unsafe impl IoBuf for Arc<[u8]> {
    fn read_ptr(&self) -> *const u8 {
        self.as_ptr()
    }
    fn bytes_init(&self) -> usize {
        self.len()
    }
}

#[cfg(test)]
mod tests {
    use super::{
        IoBuf,
        IoBufMut,
    };

    #[test]
    fn owned_views_preserve_allocation_and_initialization() {
        let mut buf = Vec::with_capacity(8);
        assert!(IoBufMut::as_mut_slice(&mut buf).is_empty());
        buf.extend_from_slice(&[1, 2]);
        let pointer = buf.as_ptr();
        let mut view = buf.slice_mut(1..6);
        assert_eq!(view.as_slice(), [2]);
        assert_eq!(view.bytes_total(), 5);
        view.as_mut_slice().copy_from_slice(&[3]);
        assert_eq!(view.as_slice(), [3]);
        unsafe {
            view.write_ptr().copy_from_nonoverlapping([7, 8, 9].as_ptr(), 3);
            view.set_init(3);
            view.set_init(0);
        }
        let nested = view.slice_mut(1..3);
        assert_eq!(nested.as_slice(), [8, 9]);
        let buf = nested.into_inner().into_inner();
        assert_eq!(buf.as_ptr(), pointer);
        assert_eq!(buf, [1, 7, 8, 9]);
        assert_eq!(buf.slice(1..=2).as_slice(), [7, 8]);
    }

    #[test]
    fn views_reject_uninitialized_starts_and_invalid_bounds() {
        assert!(std::panic::catch_unwind(|| Vec::<u8>::with_capacity(8).slice_mut(1..2)).is_err());
        assert!(std::panic::catch_unwind(|| vec![1].slice(..2)).is_err());
        assert!(std::panic::catch_unwind(|| vec![1].slice(..=usize::MAX)).is_err());
    }
}
