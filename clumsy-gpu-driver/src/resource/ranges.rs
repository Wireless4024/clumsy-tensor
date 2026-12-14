//! Owned permissions over a shared allocation, ordered after one producer point.
use super::*;
use clumsy_runtime::buf::RangeLease;

struct Permission<B: GpuBackend> {
    claim: RangeLease,
    producer: Rc<Event<B>>,
    retained: Option<Rc<dyn core::any::Any>>,
}
/// Immutable byte ranges of one retained allocation. Slices share the claim and
/// the recorded producer point; later home-stream writes cannot intersect it.
pub struct ReadLease<B: GpuBackend> {
    buffer: Buffer<B, u8>,
    permission: Permission<B>,
}
/// Exclusive destination bytes. Publication must wait for the submitted copy.
pub struct WriteLease<B: GpuBackend> {
    buffer: Buffer<B, u8>,
    permission: Permission<B>,
}
impl<B: GpuBackend, T: MemoryValue> Buffer<B, T> {
    /// Claim checked byte ranges relative to this view, then record readiness.
    /// Existing pointer guards must finish enqueueing before a lease is acquired.
    pub fn lease_read(&self, ranges: &[Range<usize>]) -> Result<ReadLease<B>> {
        let permission = self.permission(Access::Read, ranges)?;
        Ok(ReadLease {
            buffer: self.byte_view(),
            permission,
        })
    }
    pub fn lease_write(&self, range: Range<usize>) -> Result<WriteLease<B>> {
        let permission = self.permission(Access::Write, core::slice::from_ref(&range))?;
        Ok(WriteLease {
            buffer: self.byte_view().slice(range)?,
            permission,
        })
    }
    fn permission(&self, access: Access, ranges: &[Range<usize>]) -> Result<Permission<B>> {
        // Resource recording still executes ordinary awaited uploads. Only the
        // later native capture phase must reject event-producing range leases;
        // static uploads reuse their recorded bytes during that phase.
        if self.stream().is_capturing()? {
            return Err(Error::Unsupported("range lease during graph capture"));
        }
        let claim = self
            .allocation
            .access
            .lease(access, self.root_ranges(ranges)?, self.allocation.bytes)?;
        let producer = Rc::new(self.stream().record_event()?);
        Ok(Permission {
            claim,
            producer,
            retained: None,
        })
    }
    fn byte_view(&self) -> Buffer<B, u8> {
        Buffer {
            allocation: self.allocation.clone(),
            offset: self.offset,
            len: self.num_bytes(),
            _type: PhantomData,
        }
    }
}
impl<B: GpuBackend> ReadLease<B> {
    /// Retain a logical page/allocator owner through child DMA and failed drains.
    pub fn keep_alive(mut self, owner: impl core::any::Any) -> Self {
        self.permission.retained = Some(Rc::new((self.permission.retained.take(), owner)));
        self
    }
    /// A checked readable subrange; holes in a multi-range claim remain excluded.
    pub fn slice(&self, range: Range<usize>) -> Result<Self> {
        let buffer = self.buffer.slice(range)?;
        buffer
            .allocation
            .access
            .permits(&self.permission.claim, Access::Read, &buffer.byte_range())?;
        Ok(Self {
            buffer,
            permission: Permission {
                claim: self.permission.claim.share_read()?,
                producer: self.permission.producer.clone(),
                retained: self.permission.retained.clone(),
            },
        })
    }
    pub fn len(&self) -> usize {
        self.buffer.len()
    }
    pub fn is_empty(&self) -> bool {
        self.buffer.is_empty()
    }
    #[cfg(any(feature = "cuda", feature = "hip"))]
    pub(crate) fn into_parts(self) -> (Buffer<B, u8>, TransferPermission<B>) {
        (
            self.buffer,
            TransferPermission {
                permission: self.permission,
                access: Access::Read,
            },
        )
    }
}
#[cfg(all(
    target_os = "linux",
    target_pointer_width = "64",
    any(feature = "cuda", feature = "hip")
))]
impl<B: GpuBackend> Buffer<B, u8> {
    pub(crate) fn register_message<'a>(
        &self,
        endpoint: &'a clumsy_runtime::tagged::TaggedEndpoint,
        tag: u64,
        direction: clumsy_runtime::tagged::Direction,
    ) -> std::io::Result<clumsy_runtime::tagged::RegisteredMessage<'a>> {
        use clumsy_runtime::tagged::{
            DeviceMemory,
            DeviceRegistration,
            Direction,
        };
        use std::io;
        let memory = match endpoint.device_registration().ok_or(io::ErrorKind::Unsupported)? {
            DeviceRegistration::DmaBuf => {
                // ROCr exports claim exclusive access even for a send. The
                // export keeps both the allocation and the permission alive.
                let export = B::export_destination(self)?;
                // SAFETY: the export synchronizes this exact nonempty view.
                return unsafe {
                    endpoint.prepare_device(
                        tag,
                        direction,
                        DeviceMemory::RocrDmaBuf(export),
                        self.address(),
                        self.len(),
                        (),
                    )
                };
            }
            DeviceRegistration::Hmem => B::fabric_memory(&self.stream().context().native),
        };
        let range = 0..self.len();
        let (view, permission) = match direction {
            Direction::Send => self
                .lease_read(core::slice::from_ref(&range))
                .map_err(io::Error::other)?
                .into_parts(),
            Direction::Receive => self.lease_write(range).map_err(io::Error::other)?.into_parts(),
        };
        // A fabric endpoint cannot wait on a CUDA/HIP stream event. Finish
        // the producer before registration, with the claim already held.
        self.stream().synchronize().map_err(io::Error::other)?;
        // SAFETY: the view and its matching read/write claim travel together
        // to MR close, even if the transfer future is abandoned.
        unsafe { endpoint.prepare_device(tag, direction, memory, view.address(), view.len(), (view, permission)) }
    }
}
impl<B: GpuBackend> WriteLease<B> {
    pub fn keep_alive(mut self, owner: impl core::any::Any) -> Self {
        self.permission.retained = Some(Rc::new((self.permission.retained.take(), owner)));
        self
    }
    pub fn len(&self) -> usize {
        self.buffer.len()
    }
    pub fn is_empty(&self) -> bool {
        self.buffer.is_empty()
    }
    /// Bind this exclusive extent to a stream on the same execution owner,
    /// ordered after its producer. Retain the lease through submitted work's
    /// completion; the returned address alone does not retain that permission.
    /// Raw kernel use still requires its usual unsafe extent/aliasing contract.
    pub fn device_ptr(&self, stream: &Rc<Stream<B>>) -> Result<u64> {
        self.permission.prepare(&self.buffer, stream, Access::Write)
    }
    #[cfg(any(feature = "cuda", feature = "hip"))]
    pub(crate) fn into_parts(self) -> (Buffer<B, u8>, TransferPermission<B>) {
        (
            self.buffer,
            TransferPermission {
                permission: self.permission,
                access: Access::Write,
            },
        )
    }
}
impl<B: GpuBackend> Permission<B> {
    fn prepare(&self, buffer: &Buffer<B, u8>, stream: &Rc<Stream<B>>, access: Access) -> Result<u64> {
        if !Rc::ptr_eq(&buffer.stream().device, &stream.device) {
            return Err(Error::Invalid("range transfer owner or access mismatch"));
        }
        buffer
            .allocation
            .access
            .permits(&self.claim, access, &buffer.byte_range())?;
        if !Rc::ptr_eq(buffer.stream(), stream) {
            stream.wait_event(&self.producer)?;
        }
        Ok(buffer.address())
    }
}
#[cfg(any(feature = "cuda", feature = "hip"))]
pub(crate) struct TransferPermission<B: GpuBackend> {
    permission: Permission<B>,
    access: Access,
}
#[cfg(any(feature = "cuda", feature = "hip"))]
impl<B: GpuBackend> TransferPermission<B> {
    pub(crate) fn prepare(&self, buffer: &Buffer<B, u8>, stream: &Rc<Stream<B>>, upload: bool) -> Result<u64> {
        let access = if upload { Access::Write } else { Access::Read };
        if access != self.access {
            return Err(Error::Invalid("range transfer owner or access mismatch"));
        }
        self.permission.prepare(buffer, stream, access)
    }
}
