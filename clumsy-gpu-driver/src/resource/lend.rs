//! Device memory one process lends to another on the same host.
//!
//! The lender allocates a slab and gets a descriptor that names it. The descriptor crosses to
//! the other process, over a unix socket or by inheritance, and the borrower maps the slab on
//! its own device. From then on both reach it with ordinary copies on their own streams, such
//! as [`Stream::copy`]. Either may drop its end first: a mapping keeps the memory, and neither
//! learns from the driver that the other has gone. The driver orders nothing between the two
//! processes, so who writes which bytes and when is theirs to agree.
//!
//! The memory goes back to the card once both have let go. A HIP borrower under ROCm older
//! than 7.12.0 that lets go still holds it until its process ends, which
//! [`Device::keeps_borrowed`] tells.
use super::*;
use std::os::fd::{
    AsFd,
    OwnedFd,
};

/// What names lent memory to the process that borrows it.
pub struct Lent {
    /// Names the memory from its first byte.
    pub descriptor: OwnedFd,
    pub bytes: usize,
}

impl<B: GpuBackend> Device<B> {
    /// This card's identity on its host: equal in two processes that opened one card, different
    /// for two cards of one vendor. The bytes of two vendors do not compare.
    pub fn card(&self) -> Result<[u8; 16]> {
        self.bind_to_thread()?;
        // SAFETY: the retained device is current.
        unsafe { B::card(&self.native) }
    }
    /// Whether memory that this process [borrows](Stream::borrow) stays allocated until the
    /// process ends, whatever the process lets go of before. CUDA never keeps it. HIP keeps it
    /// with ROCm older than 7.12.0, by the version its loaded runtime reports.
    pub fn keeps_borrowed(&self) -> Result<bool> {
        // SAFETY: the backend asks its loaded runtime, which the retained device keeps loaded.
        unsafe { B::keeps_borrowed(&self.native) }
    }
}

impl<B: GpuBackend> Stream<B> {
    /// Allocate device memory that another process on this host can map, and what names it to
    /// that process. The buffer is at least `bytes` long: a card shares whole units of its own
    /// granularity. Its bytes are not initialized, and any bytes are a value of theirs.
    pub fn lend(self: &Rc<Self>, bytes: usize) -> Result<(Buffer<B, u8>, Lent)> {
        self.shareable(bytes)?;
        // SAFETY: the retained device is current.
        let loan = unsafe { B::lend(&self.device.native, bytes)? };
        let lent = Lent {
            descriptor: loan.descriptor,
            bytes: loan.bytes,
        };
        Ok((self.mapped(loan.base, loan.bytes, loan.mapping, false), lent))
    }
    /// Map memory that another process lent. The driver refuses a card that cannot reach the
    /// one holding the memory. Dropping the buffer unmaps it and leaves the lender's memory as
    /// it is. Where [`Device::keeps_borrowed`] says so, which is HIP with ROCm older than
    /// 7.12.0, the memory still counts as held by this process until it ends, so such a
    /// process keeps what it borrowed rather than borrowing again.
    /// # Safety
    /// `lent` is what [`Self::lend`] returned in a process using this backend, with the
    /// descriptor that process passed on. The backend maps the stated extent unchecked. The
    /// leases of this buffer know nothing of the lender's mapping, or of another mapping of
    /// the same memory in this process.
    pub unsafe fn borrow(self: &Rc<Self>, lent: &Lent) -> Result<Buffer<B, u8>> {
        self.shareable(lent.bytes)?;
        // SAFETY: the retained device is current; the caller vouches for the description.
        let (base, owner) = unsafe { B::borrow(&self.device.native, lent.descriptor.as_fd(), lent.bytes)? };
        Ok(self.mapped(base, lent.bytes, Some(owner), true))
    }
    fn shareable(&self, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Err(Error::Invalid("shared device memory cannot be empty"));
        }
        self.device.bind_to_thread()?;
        if self.is_capturing()? {
            return Err(Error::Unsupported("shared device memory during graph capture"));
        }
        Ok(())
    }
    fn mapped(self: &Rc<Self>, base: u64, bytes: usize, mapping: Option<u64>, borrowed: bool) -> Buffer<B, u8> {
        Buffer {
            allocation: Allocation {
                access: RangeAccess::default(),
                captured: Cell::new(false),
                base,
                bytes,
                kind: AllocationKind::Synchronous,
                borrowed,
                mapping,
                stream: self.clone(),
            }
            .share(),
            offset: 0,
            len: bytes,
            _type: PhantomData,
        }
    }
}
