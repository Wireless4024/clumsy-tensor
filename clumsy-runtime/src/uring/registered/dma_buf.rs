//! The kernel registers the entire object, but the exporter owns only a view.
//! SQE addresses here are object-relative byte offsets, never host pointers.
use super::{
    Backing,
    Entry,
    Registration,
    Uring,
};
use crate::{
    buf::DmaBuf,
    fs::registered::Observation,
    sync::pool::Lease,
    uring::{
        Prepared,
        Transfer,
        start,
    },
};
use io_uring::{
    IoUring,
    opcode,
    types,
};
use std::{
    cell::RefCell,
    fs::File,
    io,
    ops::Range,
    os::fd::{
        AsFd,
        AsRawFd,
    },
    rc::Rc,
    sync::Arc,
};

// Linux uapi/linux/io_uring.h. io-uring 0.7.16 only exposes iovec updates.
// One descriptor per synchronous update, without resource tags or extra CQEs.
#[repr(C)]
#[derive(Default)]
struct Descriptor {
    kind: u32,
    flags: u32,
    size: u64,
    address: u64,
    dma_buf_fd: i32,
    target_fd: i32,
    reserved: [u64; 6],
}
#[repr(C)]
struct Update {
    offset: u32,
    flags: u32,
    data: u64,
    tags: u64,
    count: u32,
    reserved: u32,
}
const _: () = assert!(size_of::<Descriptor>() == 80 && size_of::<Update>() == 32);

fn update(ring: &IoUring, index: u32, descriptor: Descriptor) -> io::Result<()> {
    const IORING_REGISTER_BUFFERS_UPDATE: u32 = 16;
    const IORING_RSRC_UPDATE_EXTENDED: u32 = 2;
    let update = Update {
        offset: index,
        flags: IORING_RSRC_UPDATE_EXTENDED,
        data: std::ptr::from_ref(&descriptor) as u64,
        tags: 0,
        count: 1,
        reserved: 0,
    };
    // SAFETY: both ABI records and their descriptors stay live through the
    // syscall. Only the ring's exclusive sparse table owner updates slots.
    let result = unsafe {
        libc::syscall(
            libc::SYS_io_uring_register,
            ring.as_raw_fd(),
            IORING_REGISTER_BUFFERS_UPDATE,
            &update,
            size_of::<Update>(),
        )
    };
    match result {
        1 => Ok(()),
        -1 => Err(io::Error::last_os_error()),
        _ => Err(io::Error::other("incomplete DMA-BUF slot update")),
    }
}
pub(super) fn clear(ring: &IoUring, index: u32) -> io::Result<()> {
    update(ring, index, Descriptor::default())
}

pub(crate) struct DmaRegistration {
    registration: Registration,
    active: RefCell<Vec<Range<usize>>>,
}
impl DmaRegistration {
    /// A completed one-shot read must hand access back to the device. A
    /// quarantined table entry still owns its export, even after the CQE.
    pub(crate) fn release(self: Rc<Self>) -> io::Result<()> {
        let Backing::Device(export) = &self.registration.entries[0].backing else {
            unreachable!()
        };
        let export = export.clone();
        drop(self);
        Rc::try_unwrap(export)
            .map_err(|_| io::Error::other("DMA-BUF registration still retains the destination"))?
            .close()
    }

    pub(crate) fn new(file: &File, buffer: DmaBuf) -> io::Result<Rc<Self>> {
        const IO_REGBUF_TYPE_DMABUF: u32 = 2;
        let driver = crate::driver::uring().ok_or(io::ErrorKind::Unsupported)?;
        let buffer = Rc::new(buffer);
        let registration = Registration::install(&driver, |table, ring| {
            table.prepare(ring)?;
            let index = table
                .slots
                .iter()
                .position(Option::is_none)
                .ok_or(io::ErrorKind::WouldBlock)?;
            let entry = Rc::new(Entry {
                backing: Backing::Device(buffer.clone()),
                offset: 0,
                length: buffer.num_bytes(),
                index: index as u16,
            });
            let descriptor = Descriptor {
                kind: IO_REGBUF_TYPE_DMABUF,
                dma_buf_fd: buffer.as_fd().as_raw_fd(),
                target_fd: file.as_raw_fd(),
                ..Descriptor::default()
            };
            update(ring, index as u32, descriptor)?;
            table.insert(entry.clone());
            Ok(vec![entry])
        })?;
        Ok(Rc::new(Self {
            registration,
            active: RefCell::default(),
        }))
    }

    fn driver(&self) -> io::Result<Rc<RefCell<Uring>>> {
        let driver = crate::driver::uring().ok_or(io::ErrorKind::Unsupported)?;
        if !self.registration.driver.ptr_eq(&Rc::downgrade(&driver)) {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "DMA-BUF belongs to another runtime",
            ));
        }
        Ok(driver)
    }

    pub(crate) fn reserve(self: &Rc<Self>, range: Range<usize>) -> io::Result<Option<Read>> {
        let entry = &self.registration.entries[0];
        let Backing::Device(buffer) = &entry.backing else {
            unreachable!()
        };
        if range.start > range.end || range.end > entry.length || range.len() > u32::MAX as usize {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        if range.is_empty() {
            return Ok(None);
        }
        // Reject foreign runtimes before waiting for a permit on the owning one.
        self.driver()?;
        let address = usize::try_from(buffer.offset() + range.start as u64).map_err(|_| io::ErrorKind::InvalidInput)?;
        let mut active = self.active.borrow_mut();
        if active
            .iter()
            .any(|other| range.start < other.end && other.start < range.end)
        {
            return Err(io::ErrorKind::WouldBlock.into());
        }
        active.push(range.clone());
        Ok(Some(Read {
            owner: self.clone(),
            range,
            address,
        }))
    }
}

// The driver owns this lease even after cancellation. Neither an abandoned
// future nor a cancellation CQE can make a live destination available again.
pub(crate) struct Read {
    owner: Rc<DmaRegistration>,
    range: Range<usize>,
    address: usize,
}
impl Drop for Read {
    fn drop(&mut self) {
        let mut active = self.owner.active.borrow_mut();
        let index = active.iter().position(|r| *r == self.range).expect("live DMA-BUF read");
        active.swap_remove(index);
    }
}
impl Read {
    pub(crate) async fn submit(
        self,
        file: Arc<File>,
        offset: u64,
        permit: Lease<()>,
        observation: Option<Observation<'static>>,
    ) -> io::Result<usize> {
        let driver = self.owner.driver()?;
        let registration = &self.owner.registration;
        let length = self.range.len();
        let entry = opcode::ReadFixed::new(
            types::Fd(file.as_raw_fd()),
            std::ptr::without_provenance_mut(self.address),
            length as u32,
            registration.entries[0].index,
        )
        .offset(offset)
        .build();
        start(
            driver,
            file,
            self,
            permit,
            Prepared {
                entry,
                limit: length,
                initialize: None,
                transfer: Transfer {
                    fixed: None,
                    observation,
                    dma_buf: true,
                },
                write: false,
                split: false,
            },
        )
        .await
        .0
    }
}
