//! Fixed stable backing with exclusive, splittable owned byte regions.
use super::{
    IoBuf,
    IoBufMut,
};
use crate::sync::pool::{
    Lease,
    Pool,
};
use std::{
    io,
    ops::Range,
    rc::Rc,
};

struct Memory {
    _mapping: memmap2::MmapMut,
    pointer: *mut u8,
    length: usize,
}
/// Retained mapping identity for registration. This handle grants no byte access
/// and holds no slot permit; submitted I/O must also own its exclusive region.
#[derive(Clone)]
pub struct BufferAllocation(Rc<Memory>);
impl BufferAllocation {
    pub fn same_allocation(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
    pub fn address(&self) -> *mut u8 {
        self.0.pointer
    }
    pub fn len(&self) -> usize {
        self.0.length
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
struct Buffers {
    memory: Vec<Rc<Memory>>,
    /// The slots to lease. A view that [leases none](ReadBuffers::unleased) has no pool.
    available: Option<Pool<Rc<Memory>>>,
    bytes: usize,
}
/// Requested allocation accounting, not RSS, page rounding or GPU registration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReadBufferStats {
    pub allocated_bytes: usize,
    pub slots: usize,
    pub checked_out: usize,
    pub peak_checked_out: usize,
}
/// One fixed byte budget shared by every clone. A split lease retains its original
/// slot until its last region is released. Allocation and registration are not
/// repeated for each read, and exhaustion never allocates a fallback buffer.
#[derive(Clone)]
pub struct ReadBuffers {
    inner: Rc<Buffers>,
}
impl ReadBuffers {
    fn sized(slot_bytes: usize, slots: usize) -> io::Result<()> {
        if slot_bytes == 0
            || slots == 0
            || slots > 1024
            || slot_bytes.checked_mul(slots).is_none_or(|n| n > isize::MAX as usize)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "read buffers require checked nonempty slots, at most 1024",
            ));
        }
        Ok(())
    }
    pub fn new(slot_bytes: usize, slots: usize) -> io::Result<Self> {
        Self::sized(slot_bytes, slots)?;
        let mut memory = Vec::with_capacity(slots);
        for _ in 0..slots {
            let mut mapping = memmap2::MmapOptions::new().len(slot_bytes).map_anon()?;
            let pointer = mapping.as_mut_ptr();
            memory.push(Rc::new(Memory {
                _mapping: mapping,
                pointer,
                length: slot_bytes,
            }));
        }
        let available = Some(Pool::new(memory.iter().cloned()));
        Ok(Self {
            inner: Rc::new(Buffers {
                memory,
                available,
                bytes: slot_bytes,
            }),
        })
    }
    /// Slots that are views of one file which another process maps too: slot `i` is the bytes
    /// `i * slot_bytes..(i + 1) * slot_bytes` of `file`, which holds at least all of them.
    /// `slot_bytes` is a multiple of the page size.
    ///
    /// # Safety
    /// The other process writes the bytes of a slot only while no lease of that slot is read or
    /// written here, and reads them only while none is written here. The file keeps its length
    /// for as long as a slot is mapped.
    #[cfg(target_os = "linux")]
    pub unsafe fn mapped(file: &std::fs::File, slot_bytes: usize, slots: usize) -> io::Result<Self> {
        Self::sized(slot_bytes, slots)?;
        // SAFETY: the page size is asked of the system and changes nothing.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        if !slot_bytes.is_multiple_of(page) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a slot of a mapped file is a whole number of pages",
            ));
        }
        let mut memory = Vec::with_capacity(slots);
        for slot in 0..slots {
            let mut options = memmap2::MmapOptions::new();
            options.offset((slot * slot_bytes) as u64).len(slot_bytes);
            // SAFETY: the caller keeps the file's length and the other process out of a leased slot.
            let mut mapping = unsafe { options.map_mut(file)? };
            let pointer = mapping.as_mut_ptr();
            memory.push(Rc::new(Memory {
                _mapping: mapping,
                pointer,
                length: slot_bytes,
            }));
        }
        let available = Some(Pool::new(memory.iter().cloned()));
        Ok(Self {
            inner: Rc::new(Buffers {
                memory,
                available,
                bytes: slot_bytes,
            }),
        })
    }
    /// The same slots with none to acquire: for an owner that registers their memory once or
    /// tells whether a lease is of them, while every lease is still made by `self` and goes
    /// back to it. Every slot counts as checked out there, and an acquisition fails.
    pub fn unleased(&self) -> Self {
        Self {
            inner: Rc::new(Buffers {
                memory: self.inner.memory.clone(),
                available: None,
                bytes: self.inner.bytes,
            }),
        }
    }
    /// Which slot `buffer` is a region of, counted as the slots were made. `None` for a
    /// buffer of other slots.
    pub fn number(&self, buffer: &ReadBuffer) -> Option<usize> {
        self.inner
            .memory
            .iter()
            .position(|memory| Rc::ptr_eq(memory, &buffer.lease))
    }
    pub fn slot_bytes(&self) -> usize {
        self.inner.bytes
    }
    pub fn slots(&self) -> usize {
        self.inner.memory.len()
    }
    fn check(&self, bytes: usize) -> io::Result<()> {
        if bytes > self.slot_bytes() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "read exceeds reusable slot capacity",
            ));
        }
        Ok(())
    }
    fn leased(&self, lease: Lease<Rc<Memory>>, bytes: usize) -> ReadBuffer {
        ReadBuffer {
            lease: Rc::new(lease),
            bounds: 0..self.slot_bytes(),
            range: 0..bytes,
        }
    }
    pub fn try_acquire(&self, bytes: usize) -> io::Result<Option<ReadBuffer>> {
        self.check(bytes)?;
        let lease = self.inner.available.as_ref().and_then(Pool::try_acquire);
        Ok(lease.map(|lease| self.leased(lease, bytes)))
    }
    pub fn acquire(&self, bytes: usize) -> io::Result<ReadBuffer> {
        self.try_acquire(bytes)?
            .ok_or_else(|| io::Error::new(io::ErrorKind::WouldBlock, "read buffer capacity exhausted"))
    }
    pub async fn acquire_async(&self, bytes: usize) -> io::Result<ReadBuffer> {
        self.check(bytes)?;
        let Some(available) = &self.inner.available else {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "read buffer slots are leased by their owner alone",
            ));
        };
        Ok(self.leased(available.acquire().await, bytes))
    }
    pub fn stats(&self) -> ReadBufferStats {
        let available = self.inner.available.as_ref();
        ReadBufferStats {
            allocated_bytes: self.slot_bytes() * self.slots(),
            slots: self.slots(),
            checked_out: available.map_or(self.slots(), Pool::checked_out),
            peak_checked_out: available.map_or(self.slots(), Pool::peak_checked_out),
        }
    }
    pub fn shares_memory(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.inner, &other.inner)
    }
    pub fn owns(&self, buffer: &ReadBuffer) -> bool {
        self.inner.memory.iter().any(|memory| Rc::ptr_eq(memory, &buffer.lease))
    }
    /// Retained mappings for external registration, independently of slot leases.
    pub fn allocations(&self) -> impl Iterator<Item = BufferAllocation> + '_ {
        self.inner.memory.iter().cloned().map(BufferAllocation)
    }
}

/// An exclusive initialized region. Splitting consumes its original view and
/// creates disjoint bounds; neither child can widen into its sibling. All regions
/// retain the same slot permit and mapping through asynchronous I/O completion.
/// This local owner needs no unsafe Send/Sync implementation or whole-map lock.
pub struct ReadBuffer {
    lease: Rc<Lease<Rc<Memory>>>,
    bounds: Range<usize>,
    range: Range<usize>,
}
pub type ReadBytes<'a> = &'a [u8];
pub type ReadBytesMut<'a> = &'a mut [u8];
impl ReadBuffer {
    pub fn len(&self) -> usize {
        self.range.len()
    }
    pub fn is_empty(&self) -> bool {
        self.range.is_empty()
    }
    pub fn range(&self) -> Range<usize> {
        self.range.clone()
    }
    pub fn truncate(&mut self, bytes: usize) {
        self.range.end = self.range.start + bytes.min(self.len());
    }
    pub fn set_range(&mut self, range: Range<usize>) -> io::Result<()> {
        if range.start > range.end || range.start < self.bounds.start || range.end > self.bounds.end {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "read buffer window exceeds its exclusive region",
            ));
        }
        self.range = range;
        Ok(())
    }
    pub fn split_at(mut self, at: usize) -> io::Result<(Self, Self)> {
        if at > self.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "split exceeds read buffer"));
        }
        let middle = self.range.start + at;
        let tail = middle..self.range.end;
        let other = Self {
            lease: self.lease.clone(),
            bounds: tail.clone(),
            range: tail,
        };
        self.range.end = middle;
        self.bounds = self.range.clone();
        Ok((self, other))
    }
    /// Rejoin adjacent, fully restored regions from the same original lease.
    pub fn join(mut self, other: Self) -> io::Result<Self> {
        if !Rc::ptr_eq(&self.lease, &other.lease)
            || self.range != self.bounds
            || other.range != other.bounds
            || self.bounds.end != other.bounds.start
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "join requires adjacent complete regions of one lease",
            ));
        }
        self.bounds.end = other.bounds.end;
        self.range = self.bounds.clone();
        Ok(self)
    }
    pub fn allocation(&self) -> BufferAllocation {
        BufferAllocation((**self.lease).clone())
    }
    pub fn as_bytes(&self) -> ReadBytes<'_> {
        // The lease owns these initialized bytes exclusively in this process; siblings
        // have disjoint bounds and cannot mutate or widen into this borrowed region. Where
        // another process maps them too, the contract of `ReadBuffers::mapped` keeps it
        // from writing them while a lease is read.
        unsafe { std::slice::from_raw_parts(self.lease.pointer.add(self.range.start), self.len()) }
    }
    pub fn as_bytes_mut(&mut self) -> ReadBytesMut<'_> {
        unsafe { std::slice::from_raw_parts_mut(self.lease.pointer.add(self.range.start), self.len()) }
    }
}
impl AsRef<[u8]> for ReadBuffer {
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}
// The backing starts initialized and is never resized: anonymous memory by itself, and a
// file by the contract of `ReadBuffers::mapped`, which also says when another process may
// write it. A region owns its bounds until returned by the backend or released after real
// I/O completion.
unsafe impl IoBuf for ReadBuffer {
    fn read_ptr(&self) -> *const u8 {
        unsafe { self.lease.pointer.add(self.range.start) }
    }
    fn bytes_init(&self) -> usize {
        self.len()
    }
}
unsafe impl IoBufMut for ReadBuffer {
    fn write_ptr(&mut self) -> *mut u8 {
        unsafe { self.lease.pointer.add(self.range.start) }
    }
    fn bytes_total(&mut self) -> usize {
        self.len()
    }
    unsafe fn set_init(&mut self, n: usize) {
        assert!(n <= self.len(), "read initialized beyond region");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::FutureExt;
    #[test]
    fn split_regions_rejoin_and_hold_one_slot() -> io::Result<()> {
        let pool = ReadBuffers::new(16, 1)?;
        let (mut left, mut right) = pool.acquire(16)?.split_at(8)?;
        assert_eq!(pool.stats().checked_out, 1);
        assert!(left.set_range(0..9).is_err());
        assert!(right.set_range(7..16).is_err());
        left.as_bytes_mut().fill(1);
        right.as_bytes_mut().fill(2);
        assert!(pool.acquire_async(16).now_or_never().is_none());
        let whole = left.join(right)?;
        assert_eq!(whole.as_bytes(), &[1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2]);
        assert!(pool.owns(&whole));
        drop(whole);
        assert!(pool.acquire_async(16).now_or_never().unwrap().is_ok());
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn slots_with_none_to_acquire_know_the_leases_of_their_owner() -> io::Result<()> {
        let owner = ReadBuffers::new(4096, 2)?;
        let view = owner.unleased();
        assert_eq!((view.slots(), view.slot_bytes()), (2, 4096));
        assert!(view.try_acquire(1)?.is_none() && view.acquire(1).is_err());
        assert!(crate::block_on(view.acquire_async(1)).is_err());
        assert_eq!(view.stats().checked_out, 2);
        let lease = owner.acquire(4096)?;
        assert!(view.owns(&lease) && view.number(&lease) == owner.number(&lease));
        assert!(
            view.allocations()
                .zip(owner.allocations())
                .all(|(seen, made)| seen.same_allocation(&made))
        );
        // The lease goes back to its owner, whose slots the view never held.
        drop(lease);
        assert_eq!(owner.stats().checked_out, 0);
        assert!(!view.owns(&ReadBuffers::new(4096, 1)?.acquire(1)?));
        Ok(())
    }

    #[test]
    fn slots_of_one_file_are_numbered_and_seen_through_another_mapping() -> io::Result<()> {
        use std::os::fd::FromRawFd;
        const SLOT: usize = 1 << 16;
        // SAFETY: the name is a C string, and the new descriptor is owned by the file alone.
        let file = unsafe {
            let made = libc::memfd_create(c"clumsy-slots".as_ptr(), libc::MFD_CLOEXEC);
            assert!(made >= 0, "{}", io::Error::last_os_error());
            std::fs::File::from_raw_fd(made)
        };
        file.set_len(3 * SLOT as u64)?;
        // SAFETY: both pools are this test's, which touches a slot through one of them at a time.
        let (ours, theirs) = unsafe {
            (
                ReadBuffers::mapped(&file, SLOT, 3)?,
                ReadBuffers::mapped(&file, SLOT, 3)?,
            )
        };
        let mut held: Vec<ReadBuffer> = (0..3).map(|_| ours.acquire(SLOT)).collect::<io::Result<_>>()?;
        held.sort_by_key(|slot| ours.number(slot));
        assert_eq!(
            held.iter().map(|slot| ours.number(slot)).collect::<Vec<_>>(),
            [Some(0), Some(1), Some(2)]
        );
        assert_eq!(theirs.number(&held[1]), None);
        held[1].as_bytes_mut().fill(7);
        held[2].as_bytes_mut()[0] = 9;
        drop(held);
        let mut seen: Vec<ReadBuffer> = (0..3).map(|_| theirs.acquire(SLOT)).collect::<io::Result<_>>()?;
        seen.sort_by_key(|slot| theirs.number(slot));
        assert!(seen[0].as_bytes().iter().all(|byte| *byte == 0));
        assert!(seen[1].as_bytes().iter().all(|byte| *byte == 7));
        assert_eq!(seen[2].as_bytes()[..2], [9, 0]);
        // A slot that does not start on a page is no mapping.
        assert!(unsafe { ReadBuffers::mapped(&file, 1000, 3) }.is_err());
        Ok(())
    }

    #[test]
    fn backing_identity_outlives_splits_and_reacquisition() -> io::Result<()> {
        let pool = ReadBuffers::new(16, 1)?;
        let allocation = pool.allocations().next().unwrap();
        let (left, mut last) = pool.acquire(16)?.split_at(15)?;
        assert!(allocation.same_allocation(&left.allocation()));
        assert!(allocation.same_allocation(&last.allocation()));
        last.as_bytes_mut()[0] = 23;
        drop(left);
        assert!(pool.try_acquire(16)?.is_none());
        drop(last);
        let whole = pool.acquire(16)?;
        assert!(allocation.same_allocation(&whole.allocation()));
        assert_eq!(whole.as_bytes()[15], 23);
        let separate = ReadBuffers::new(16, 1)?;
        assert!(!allocation.same_allocation(&separate.allocations().next().unwrap()));
        drop(whole);
        drop(pool);
        assert_eq!(allocation.len(), 16);
        assert!(!allocation.address().is_null());
        Ok(())
    }
}
