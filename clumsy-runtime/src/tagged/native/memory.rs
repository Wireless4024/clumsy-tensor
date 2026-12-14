//! One local MR per device message. The registration, not just the pointer,
//! follows the posted operation through cancellation and endpoint shutdown.
use super::{
    Api,
    Native,
    REQUESTED_API,
    check,
    close,
};
use crate::{
    buf::DmaBuf,
    tagged::{
        CompletionQueue,
        DeviceRegistration,
        Direction,
        Path,
        TaggedEndpoint,
        abi::{
            FI_RECV,
            FI_SEND,
            FI_TAGGED,
            fid,
        },
        transfer::exact,
    },
    transfer::TransferReport,
};
use std::{
    any::Any,
    ffi::c_void,
    io,
    mem,
    os::fd::{
        AsFd,
        AsRawFd,
    },
    ptr,
    rc::Rc,
};

pub(super) const DMA_BUF_API: u32 = (1 << 16) | 20;
const FI_HMEM: u64 = 1 << 47;
const FI_HMEM_DEVICE_ONLY: u64 = 1 << 46;
const FI_MR_DMABUF: u64 = 1 << 40;
const FI_MR_VIRT_ADDR: i32 = 1 << 4;
const FI_MR_ALLOCATED: i32 = 1 << 5;
pub(super) const FI_MR_PROV_KEY: i32 = 1 << 6;
const FI_MR_HMEM: i32 = 1 << 10;

pub(super) struct Request {
    pub version: u32,
    pub caps: u64,
    pub modes: i32,
}
impl Request {
    pub fn new(loaded: u32, kind: Option<DeviceRegistration>) -> io::Result<Self> {
        let mut request = Self {
            version: REQUESTED_API,
            caps: FI_TAGGED.into(),
            modes: 0,
        };
        if let Some(kind) = kind {
            if kind == DeviceRegistration::DmaBuf {
                request.version = DMA_BUF_API;
            }
            request.caps |= FI_HMEM;
            // Host messages still post ordinary unregistered storage. Do not
            // admit FI_MR_LOCAL, endpoint-bound MRs or application MMU tracking.
            request.modes = FI_MR_HMEM | FI_MR_VIRT_ADDR | FI_MR_ALLOCATED | FI_MR_PROV_KEY;
        }
        if loaded < request.version {
            return Err(io::ErrorKind::Unsupported.into());
        }
        Ok(request)
    }
    pub fn accepts(&self, caps: u64, modes: i32) -> bool {
        caps & self.caps == self.caps && modes & !self.modes == 0
    }
}

/// The device interface that owns this allocation. The CUDA value is a
/// `CUdevice`. A ROCr export owns the exclusive lease as well as the local FD.
pub enum DeviceMemory {
    Cuda(i32),
    Rocr,
    RocrDmaBuf(DmaBuf),
}
#[derive(Clone, Copy)]
pub(in crate::tagged) struct Payload {
    pub(super) address: *mut c_void,
    pub(super) len: usize,
    pub(super) descriptor: *mut c_void,
    pub(super) direction: Direction,
}
impl Payload {
    pub(in crate::tagged) fn host(ptr: *mut u8, len: usize, direction: Direction) -> Self {
        Self {
            address: ptr.cast(),
            len,
            descriptor: ptr::null_mut(),
            direction,
        }
    }
}

// libfabric fi_domain.h, LP64. Only the regattr slot of the opaque 1.17
// fi_ops_mr table is used. The 1.20 attribute extends the same prefix with
// a reserved pointer; its first field selects an iovec or DMA-BUF by flag.
#[repr(C)]
struct Mr {
    fid: fid,
    descriptor: *mut c_void,
    key: u64,
}
#[repr(C)]
struct DmaRange {
    fd: i32,
    offset: u64,
    len: usize,
    base: *mut c_void,
}
#[repr(C, align(8))]
#[derive(Default)]
struct DeviceId {
    cuda: i32,
    reserved: i32,
}
#[repr(C)]
#[derive(Default)]
struct Attributes {
    range: *const c_void,
    count: usize,
    access: u64,
    offset: u64,
    key: u64,
    context: *mut c_void,
    auth_size: usize,
    auth: *mut u8,
    interface: u32,
    device: DeviceId,
    hmem_data: *mut c_void,
}
type RegAttr = unsafe extern "C" fn(*mut fid, *const Attributes, u64, *mut *mut Mr) -> i32;
#[repr(C)]
struct MrOps {
    size: usize,
    reg: *const c_void,
    regv: *const c_void,
    regattr: Option<RegAttr>,
}
impl Native {
    pub(super) fn check_registration(&self) -> io::Result<()> {
        self.regattr().map(drop)
    }
    fn regattr(&self) -> io::Result<RegAttr> {
        // SAFETY: the domain is live; check the ops prefix size before
        // accessing the trailing function pointer.
        unsafe {
            let ops = (*self.domain).mr.cast::<MrOps>();
            if ops.is_null() || (*ops).size < size_of::<MrOps>() {
                return Err(io::ErrorKind::Unsupported.into());
            }
            (*ops).regattr.ok_or(io::ErrorKind::Unsupported.into())
        }
    }

    // The caller must supply the synchronized range and matching lease
    // described by prepare_device, with a live domain until MR release.
    unsafe fn register(&mut self, memory: DeviceMemory, payload: &Payload, owner: impl Any) -> io::Result<Region> {
        let Payload {
            address,
            len,
            direction,
            ..
        } = *payload;
        let iov = libc::iovec {
            iov_base: address,
            iov_len: len,
        };
        let mut attr = Attributes {
            range: ptr::from_ref(&iov).cast(),
            count: 1,
            access: u64::from(match direction {
                Direction::Send => FI_SEND,
                Direction::Receive => FI_RECV,
            }),
            key: self.next_key,
            ..Default::default()
        };
        let dma;
        let mut flags = FI_HMEM_DEVICE_ONLY;
        let (kind, export) = match memory {
            DeviceMemory::Cuda(device) => {
                attr.interface = 1; // FI_HMEM_CUDA
                attr.device.cuda = device;
                (DeviceRegistration::Hmem, None)
            }
            DeviceMemory::Rocr => {
                attr.interface = 2; // FI_HMEM_ROCR
                (DeviceRegistration::Hmem, None)
            }
            DeviceMemory::RocrDmaBuf(export) => {
                attr.interface = 2;
                dma = DmaRange::new(&export, address as u64, len)?;
                attr.range = ptr::from_ref(&dma).cast();
                flags |= FI_MR_DMABUF;
                (DeviceRegistration::DmaBuf, Some(export))
            }
        };
        if self.info.device_registration != Some(kind) {
            return Err(io::ErrorKind::Unsupported.into());
        }
        if self.next_key != 0 {
            self.next_key = self.next_key.checked_add(1).ok_or(io::ErrorKind::OutOfMemory)?;
        }
        // SAFETY: one range matching the selected interface, flags and
        // direction. No remote permissions or key exchange.
        unsafe { Region::register(self, &attr, flags, export, owner) }
    }
}
impl DmaRange {
    fn new(export: &DmaBuf, address: u64, len: usize) -> io::Result<Self> {
        // fi_mr(3): the posted device address is base_addr + offset, not
        // the beginning of the (possibly shared) exported slab.
        let offset = export.offset();
        let base = address.checked_sub(offset).ok_or(io::ErrorKind::InvalidInput)?;
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if page <= 0 || !base.is_multiple_of(page as u64) || len != export.num_bytes() {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        Ok(Self {
            fd: export.as_fd().as_raw_fd(),
            offset,
            len,
            base: base as *mut c_void,
        })
    }
}

struct Region {
    mr: *mut Mr,
    owners: Option<Owners>,
}
struct Owners {
    export: Option<DmaBuf>,
    _lease: Box<dyn Any>,
    _api: Rc<Api>,
}
impl Region {
    // The range in attr must remain valid under the supplied owners; the
    // registering domain must outlive this MR. No asynchronous registration.
    unsafe fn register(
        native: &Native,
        attr: &Attributes,
        flags: u64,
        export: Option<DmaBuf>,
        owner: impl Any,
    ) -> io::Result<Self> {
        let mut mr = ptr::null_mut();
        check(unsafe { native.regattr()?(native.domain.cast(), attr, flags, &mut mr) })?;
        if mr.is_null() {
            return Err(io::Error::other("libfabric returned no memory region"));
        }
        Ok(Self {
            mr,
            owners: Some(Owners {
                export,
                _lease: Box::new(owner),
                _api: native.api.clone(),
            }),
        })
    }

    fn release(&mut self) -> io::Result<()> {
        let Some(owners) = self.owners.take() else {
            return Ok(());
        };
        // SAFETY: either not submitted or past a terminal CQ/endpoint barrier.
        if !unsafe { close(self.mr) } {
            mem::forget(owners);
            return Err(io::Error::other("OFI MR close failed; device lease retained"));
        }
        if let Some(export) = owners.export {
            export.close()?;
        }
        Ok(())
    }
}
impl Drop for Region {
    fn drop(&mut self) {
        let _ = self.release();
    }
}

/// One preflighted message, tied to the registering local endpoint. Drop
/// before execution to release it without posting any payload.
pub struct RegisteredMessage<'a> {
    queue: &'a CompletionQueue,
    tag: u64,
    payload: Payload,
    region: Region,
    registration: DeviceRegistration,
}
impl TaggedEndpoint {
    /// Register a nonempty local device range. Only a preparation error may
    /// select a host route. No device address, key or FD is sent to the peer.
    ///
    /// # Safety
    /// `address..address+len` must be a synchronized allocation on `memory`'s
    /// device, matching the exact export when present. `owner` and `memory`
    /// together must keep it stable and readable/initialized for send, or
    /// exclusively writable for receive, until they are dropped. Moving the
    /// owners cannot move the allocation. Use device-only memory, not host
    /// or managed storage. Registration may reject the device interface.
    pub unsafe fn prepare_device(
        &self,
        tag: u64,
        direction: Direction,
        memory: DeviceMemory,
        address: u64,
        len: usize,
        owner: impl Any,
    ) -> io::Result<RegisteredMessage<'_>> {
        self.check_message(tag, len)?;
        if address == 0 || len == 0 || address.checked_add(len as u64).is_none() {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let Path::Ofi(queue) = &self.path else {
            return Err(io::ErrorKind::Unsupported.into());
        };
        let mut native = queue.native.borrow_mut();
        let registration = native.info.device_registration.ok_or(io::ErrorKind::Unsupported)?;
        let mut payload = Payload {
            address: address as *mut c_void,
            len,
            descriptor: ptr::null_mut(),
            direction,
        };
        // SAFETY: the caller supplies the lease. The borrowed queue owns the
        // domain and retains submitted regions independently of the waiter.
        let mut region = unsafe { native.register(memory, &payload, owner)? };
        // SAFETY: a successful registration returned a live fid_mr. Do not
        // post a device address as an ordinary, undescribed host buffer.
        payload.descriptor = unsafe { (*region.mr).descriptor };
        if payload.descriptor.is_null() {
            region.release()?;
            return Err(io::Error::new(io::ErrorKind::Unsupported, "no local MR descriptor"));
        }
        Ok(RegisteredMessage {
            queue,
            tag,
            payload,
            region,
            registration,
        })
    }
}
impl RegisteredMessage<'_> {
    /// Post once. An error, including a short receive or failed release, is
    /// terminal and may follow modification of the destination.
    pub async fn execute(self, report: &mut TransferReport) -> io::Result<()> {
        let Self {
            queue,
            tag,
            payload,
            region,
            registration,
        } = self;
        report.fabric_registration = Some(registration);
        // SAFETY: the operation table owns both the MR and its device lease,
        // independently of this waiter, through cancellation and shutdown.
        let (event, mut region) = unsafe { queue.transfer(tag, Rc::new(region), payload).await };
        let result = match payload.direction {
            Direction::Send => event.result.map(|()| report.completed_bytes = payload.len),
            Direction::Receive => event
                .received(payload.len, &mut report.completed_bytes)
                .and_then(|received| exact(received, payload.len)),
        };
        result.and(region.release())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires a tagged OFI provider supporting host fi_mr_regattr on loopback"]
    fn host_registration_retains_storage_until_close() -> io::Result<()> {
        let native = Native::open(std::net::Ipv4Addr::LOCALHOST.into(), None)?;
        let bytes = Rc::new([0u8; 4096]);
        let weak = Rc::downgrade(&bytes);
        let iov = libc::iovec {
            iov_base: bytes.as_ptr().cast_mut().cast(),
            iov_len: bytes.len(),
        };
        let attr = Attributes {
            range: ptr::from_ref(&iov).cast(),
            count: 1,
            access: FI_SEND.into(),
            key: native.next_key,
            ..Default::default()
        };
        // SAFETY: FI_HMEM_SYSTEM with a stable read-only region, no device flags.
        let mut region = unsafe { Region::register(&native, &attr, 0, None, bytes)? };
        assert!(weak.upgrade().is_some());
        region.release()?;
        assert!(weak.upgrade().is_none());
        Ok(())
    }

    #[test]
    fn device_capability_does_not_relax_host_or_abi_requirements() {
        let dma = Some(DeviceRegistration::DmaBuf);
        assert!(Request::new(REQUESTED_API, dma).is_err());
        let request = Request::new(DMA_BUF_API, dma).unwrap();
        let tagged = u64::from(FI_TAGGED);
        assert!(!request.accepts(tagged, 0));
        assert!(!request.accepts(tagged | FI_HMEM, FI_MR_HMEM | (1 << 2)));
        assert!(request.accepts(tagged | FI_HMEM, FI_MR_HMEM | FI_MR_PROV_KEY));
        assert!(
            Request::new(REQUESTED_API, Some(DeviceRegistration::Hmem))
                .unwrap()
                .accepts(tagged | FI_HMEM, 0)
        );
        assert_eq!(size_of::<Attributes>(), 88);
        assert_eq!(mem::offset_of!(Attributes, device), 72);
        assert_eq!(size_of::<DmaRange>(), 32);
    }
}
