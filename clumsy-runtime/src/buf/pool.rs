//! Fixed stable backing with exclusive, splittable owned byte regions.
use super::{
    IoBuf,
    IoBufMut,
    region::Regions,
};
use crate::sync::{
    LocalSemaphore,
    OwnedPermit,
};
use std::{
    any::Any,
    cell::RefCell,
    io,
    ops::Range,
    rc::{
        Rc,
        Weak,
    },
};

struct Memory {
    _mapping: memmap2::MmapMut,
    pointer: *mut u8,
    length: usize,
    registrations: RefCell<Vec<Weak<dyn Any>>>,
}
/// Retained mapping identity for registration. This handle grants no byte access
/// and holds no slot permit; submitted I/O must also own its exclusive region.
#[derive(Clone)]
pub struct BufferAllocation(Rc<Memory>);
impl BufferAllocation {
    fn from_mapping(mut mapping: memmap2::MmapMut) -> Self {
        Self(Rc::new(Memory {
            pointer: mapping.as_mut_ptr(),
            length: mapping.len(),
            _mapping: mapping,
            registrations: RefCell::default(),
        }))
    }

    fn anonymous(bytes: usize) -> io::Result<Self> {
        Ok(Self::from_mapping(memmap2::MmapOptions::new().len(bytes).map_anon()?))
    }

    pub fn same_allocation(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
    /// Share a backend-wide registration of this mapping across its users.
    /// Use a distinct private guard type per backend. The mapping keeps only a
    /// weak reference: the last user unregisters even if other backends remain.
    /// `register` must not reenter registration on this mapping. Ring-specific
    /// registrations belong to the ring's table instead.
    pub fn registration<T: 'static, E>(&self, register: impl FnOnce() -> Result<T, E>) -> Result<Rc<T>, E> {
        let mut live = self.0.registrations.borrow_mut();
        live.retain(|entry| entry.strong_count() != 0);
        if let Some(guard) = live
            .iter()
            .filter_map(Weak::upgrade)
            .find_map(|guard| guard.downcast::<T>().ok())
        {
            return Ok(guard);
        }
        let guard = Rc::new(register()?);
        let erased: Rc<dyn Any> = guard.clone();
        live.push(Rc::downgrade(&erased));
        Ok(guard)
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
    memory: Box<[BufferAllocation]>,
    unit: usize,
    units: usize,
    limit: usize,
    regions: RefCell<Regions>,
    // Only equal-size reservations can promise a region to a waiter.
    permits: Option<LocalSemaphore>,
}

struct Reservation {
    owner: Rc<Buffers>,
    units: Range<usize>,
    _permit: Option<OwnedPermit>,
}

impl Reservation {
    fn allocation(&self) -> &BufferAllocation {
        let memory = &self.owner.memory;
        &memory[if memory.len() == 1 { 0 } else { self.units.start }]
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        // Release the borrow before dropping the permit: a wake can reenter.
        self.owner.regions.borrow_mut().release(self.units.clone());
    }
}
/// Requested allocation accounting, not RSS, page rounding or GPU registration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReadBufferStats {
    pub allocated_bytes: usize,
    /// Maximum simultaneous minimum-size reservations, not registration count.
    pub slots: usize,
    pub free_bytes: usize,
    pub checked_out: usize,
    pub peak_checked_out: usize,
}
/// A local budget of numbered reservations or variable, contiguous regions.
/// Clones share availability. A split retains just its original reservation
/// until the last view retires; no acquisition grows the pool.
#[derive(Clone)]
pub struct ReadBuffers {
    inner: Rc<Buffers>,
    can_lease: bool,
}
impl ReadBuffers {
    /// Allocation quantum for variable regions. Padding never enters an I/O request.
    pub const REGION_BYTES: usize = 8 << 10;

    /// One stable mapping. A request must fit `limit` even in an empty pool.
    pub fn regions(bytes: usize, limit: usize) -> io::Result<Self> {
        let unit = Self::REGION_BYTES;
        if limit == 0 || limit > bytes || bytes > isize::MAX as usize || !bytes.is_multiple_of(unit) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid staging arena or region limit",
            ));
        }
        Ok(Self::from_memory(
            Box::new([BufferAllocation::anonymous(bytes)?]),
            unit,
            bytes / unit,
            limit,
            None,
        ))
    }

    fn from_memory(
        memory: Box<[BufferAllocation]>,
        unit: usize,
        units: usize,
        limit: usize,
        permits: Option<LocalSemaphore>,
    ) -> Self {
        Self {
            inner: Rc::new(Buffers {
                memory,
                unit,
                units,
                limit,
                regions: RefCell::new(Regions::new(units)),
                permits,
            }),
            can_lease: true,
        }
    }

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
    /// Reserve `slots` numbered regions. Preserve alignment for odd strides
    /// without charging unrequested padding to the budget.
    pub fn new(slot_bytes: usize, slots: usize) -> io::Result<Self> {
        Self::sized(slot_bytes, slots)?;
        #[cfg(target_os = "linux")]
        let aligned = slot_bytes.is_multiple_of(crate::pages::page_size());
        #[cfg(not(target_os = "linux"))]
        let aligned = slot_bytes.is_multiple_of(align_of::<u128>());
        let count = if aligned { 1 } else { slots };
        let memory = (0..count)
            .map(|_| BufferAllocation::anonymous(slot_bytes * slots / count))
            .collect::<io::Result<Box<[_]>>>()?;
        Ok(Self::from_memory(
            memory,
            slot_bytes,
            slots,
            slot_bytes,
            Some(LocalSemaphore::new(slots)),
        ))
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
        if !slot_bytes.is_multiple_of(crate::pages::page_size()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a slot of a mapped file is a whole number of pages",
            ));
        }
        // SAFETY: the caller keeps the file's length and orders peer access by slot.
        let mapping = unsafe { memmap2::MmapOptions::new().len(slot_bytes * slots).map_mut(file)? };
        Ok(Self::from_memory(
            Box::new([BufferAllocation::from_mapping(mapping)]),
            slot_bytes,
            slots,
            slot_bytes,
            Some(LocalSemaphore::new(slots)),
        ))
    }
    /// The same slots with none to acquire: for an owner that registers their memory once or
    /// tells whether a lease is of them, while every lease is still made by `self` and goes
    /// back to it. Every slot counts as checked out there, and an acquisition fails.
    pub fn unleased(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            can_lease: false,
        }
    }
    /// The original slot number (first unit for variable regions), even after splitting.
    pub fn number(&self, buffer: &ReadBuffer) -> Option<usize> {
        self.owns(buffer).then_some(buffer.lease.units.start)
    }
    /// Largest exact request. For variable regions this spans multiple units.
    pub fn slot_bytes(&self) -> usize {
        self.inner.limit
    }
    /// Number of allocation units, not the number of mappings.
    pub fn slots(&self) -> usize {
        self.inner.units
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
    fn take(&self, bytes: usize, flexible: bool, permit: Option<OwnedPermit>) -> Option<ReadBuffer> {
        let unit = self.inner.unit;
        let wanted = bytes.div_ceil(unit).max(1);
        let units = self.inner.regions.borrow_mut().take(wanted, flexible)?;
        let start = if self.inner.memory.len() == 1 {
            units.start * unit
        } else {
            0
        };
        let len = bytes.min(units.len() * unit);
        // A numbered reservation may be refilled to its full length. No
        // variable-size lease can expose the allocator's rounding slack.
        let bound = if permit.is_some() { unit } else { len };
        Some(ReadBuffer {
            lease: Rc::new(Reservation {
                owner: self.inner.clone(),
                units,
                _permit: permit,
            }),
            bounds: start..start + bound,
            range: start..start + len,
        })
    }
    /// Take the whole request or return `None` without waiting for other owners.
    pub fn try_acquire(&self, bytes: usize) -> io::Result<Option<ReadBuffer>> {
        self.check(bytes)?;
        if !self.can_lease {
            return Ok(None);
        }
        let permit = if let Some(permits) = &self.inner.permits {
            let Some(permit) = permits.try_acquire() else {
                return Ok(None);
            };
            Some(permit)
        } else {
            None
        };
        Ok(self.take(bytes, false, permit))
    }
    /// Stream a prefix. A variable arena offers up to half the free units
    /// (at least one if available), capped by the largest run and request limit.
    /// A numbered pool lends one reservation, never a fraction of a credit.
    pub fn try_acquire_up_to(&self, bytes: usize) -> io::Result<Option<ReadBuffer>> {
        let bytes = bytes.min(self.slot_bytes());
        if self.inner.permits.is_some() || !self.can_lease {
            return self.try_acquire(bytes);
        }
        Ok(self.take(bytes, true, None))
    }
    pub fn acquire(&self, bytes: usize) -> io::Result<ReadBuffer> {
        self.try_acquire(bytes)?
            .ok_or_else(|| io::Error::new(io::ErrorKind::WouldBlock, "read buffer capacity exhausted"))
    }
    /// Wait only on a numbered pool whose owner drives the outstanding work.
    /// Variable regions and registration-only views never queue for capacity.
    pub async fn acquire_async(&self, bytes: usize) -> io::Result<ReadBuffer> {
        self.check(bytes)?;
        if self.can_lease
            && let Some(permits) = &self.inner.permits
        {
            let permit = permits.acquire().await;
            return Ok(self
                .take(bytes, false, Some(permit))
                .expect("permit reserves a numbered region"));
        }
        self.acquire(bytes)
    }
    pub fn stats(&self) -> ReadBufferStats {
        let regions = self.inner.regions.borrow();
        ReadBufferStats {
            allocated_bytes: self.inner.unit * self.slots(),
            slots: self.slots(),
            free_bytes: if self.can_lease {
                regions.free * self.inner.unit
            } else {
                0
            },
            checked_out: if self.can_lease {
                regions.checked_out
            } else {
                self.slots()
            },
            peak_checked_out: if self.can_lease { regions.peak } else { self.slots() },
        }
    }
    /// Largest free run, before the per-request limit. Scans only on demand.
    pub fn largest_free_bytes(&self) -> usize {
        if !self.can_lease {
            return 0;
        }
        let regions = self.inner.regions.borrow();
        if self.inner.memory.len() == 1 {
            regions.largest() * self.inner.unit
        } else {
            regions.free.min(1) * self.inner.unit
        }
    }
    pub fn shares_memory(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.inner, &other.inner)
    }
    pub fn owns(&self, buffer: &ReadBuffer) -> bool {
        Rc::ptr_eq(&self.inner, &buffer.lease.owner)
    }
    /// Retained mappings for external registration, independently of slot leases.
    pub fn allocations(&self) -> impl Iterator<Item = BufferAllocation> + '_ {
        self.inner.memory.iter().cloned()
    }
}

/// An exclusive initialized region. Splitting consumes its original view and
/// creates disjoint bounds; neither child can widen into its sibling. All regions
/// of a split retain their original reservation through asynchronous I/O completion.
/// This local owner needs no unsafe Send/Sync implementation or whole-map lock.
pub struct ReadBuffer {
    lease: Rc<Reservation>,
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
    /// Byte offsets in [`Self::allocation`], not offsets from the lease start.
    pub fn range(&self) -> Range<usize> {
        self.range.clone()
    }
    pub fn truncate(&mut self, bytes: usize) {
        self.range.end = self.range.start + bytes.min(self.len());
    }
    /// Select a mapping-relative window within this view's exclusive bounds.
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
        self.lease.allocation().clone()
    }
    pub fn as_bytes(&self) -> ReadBytes<'_> {
        // The lease owns these initialized bytes exclusively in this process; siblings
        // have disjoint bounds and cannot mutate or widen into this borrowed region. Where
        // another process maps them too, the contract of `ReadBuffers::mapped` keeps it
        // from writing them while a lease is read.
        unsafe { std::slice::from_raw_parts(self.read_ptr(), self.len()) }
    }
    pub fn as_bytes_mut(&mut self) -> ReadBytesMut<'_> {
        unsafe { std::slice::from_raw_parts_mut(self.write_ptr(), self.len()) }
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
        unsafe { self.lease.allocation().address().add(self.range.start) }
    }
    fn bytes_init(&self) -> usize {
        self.len()
    }
}
unsafe impl IoBufMut for ReadBuffer {
    fn write_ptr(&mut self) -> *mut u8 {
        unsafe { self.lease.allocation().address().add(self.range.start) }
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
    const UNIT: usize = ReadBuffers::REGION_BYTES;

    #[test]
    fn exact_regions_keep_the_last_half_and_release_independently() -> io::Result<()> {
        let pool = ReadBuffers::regions(32 << 20, 16 << 20)?;
        let first = pool.acquire(8 << 20)?;
        let mut second = pool.acquire(8 << 20)?;
        let third = pool.acquire(16 << 20)?;
        assert!(first.allocation().same_allocation(&third.allocation()));
        assert_eq!(third.range(), (16 << 20)..(32 << 20));
        assert!(pool.acquire((16 << 20) + 1).is_err());
        assert!(pool.try_acquire(1)?.is_none());
        second.as_bytes_mut().fill(71);
        let (left, right) = first.split_at(65552)?;
        drop(left);
        assert_eq!(pool.stats().free_bytes, 0);
        drop(right);
        let mut replacement = pool.acquire(65552)?;
        assert_eq!(pool.stats().free_bytes, (8 << 20) - 9 * UNIT);
        assert!(replacement.set_range(0..65553).is_err());
        replacement.as_bytes_mut().fill(15);
        assert!(second.as_bytes().iter().all(|&v| v == 71));
        drop((second, replacement));
        assert_eq!(pool.acquire(16 << 20)?.range(), 0..16 << 20);
        assert_eq!(pool.stats().checked_out, 1);
        drop(third);
        assert_eq!(pool.largest_free_bytes(), 32 << 20);
        Ok(())
    }

    #[test]
    fn smallest_fit_and_flexible_streams_respect_holes() -> io::Result<()> {
        let pool = ReadBuffers::regions(131 * UNIT, 100 * UNIT)?;
        let large = pool.acquire(65 * UNIT)?;
        let fence = pool.acquire(UNIT)?;
        let short = pool.acquire(61 * UNIT)?;
        let tail = pool.acquire(4 * UNIT)?;
        drop((large, short));
        assert_eq!(pool.largest_free_bytes(), 65 * UNIT);
        assert!(pool.try_acquire(66 * UNIT)?.is_none());
        assert!(pool.acquire_async(66 * UNIT).now_or_never().unwrap().is_err());
        let fit = pool.acquire(60 * UNIT)?;
        assert_eq!(fit.range().start, 66 * UNIT);
        let stream = pool.try_acquire_up_to(usize::MAX)?.unwrap();
        assert_eq!(stream.len(), 33 * UNIT);
        assert!(stream.join(fit).is_err());
        drop((fence, tail));
        assert_eq!(pool.stats().free_bytes, 131 * UNIT);
        let a = pool.acquire(UNIT)?;
        let b = pool.acquire(UNIT)?;
        assert!(a.join(b).is_err(), "adjacency is not lease identity");
        Ok(())
    }

    #[test]
    fn streams_take_the_last_unit_but_not_a_forgotten_neighbors_bytes() -> io::Result<()> {
        let pool = ReadBuffers::regions(8 * UNIT, 4 * UNIT)?;
        let mut held = Vec::new();
        for units in [4, 2, 1, 1] {
            let part = pool.try_acquire_up_to(8 * UNIT)?.unwrap();
            assert_eq!(part.len(), units * UNIT);
            held.push(part);
        }
        assert!(pool.try_acquire_up_to(1)?.is_none());
        std::mem::forget(held.remove(0));
        drop(held);
        assert_eq!(pool.acquire(4 * UNIT)?.range(), 4 * UNIT..8 * UNIT);
        Ok(())
    }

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
