//! One best-effort panic record per loaded code object, for post-mortem inspection.
//! No reset, polling, or host runtime dependency: a panic still terminates execution.
//! State 0 is empty, 1 claimed, 2 header ready, 3 message ready. Another wave may
//! trap before the writer finishes; inspect only the fields published by its state.
use super::message::Message;
use core::{
    cell::UnsafeCell,
    fmt::{
        self,
        Write,
    },
    sync::atomic::{
        AtomicU32,
        Ordering,
    },
};

#[repr(C)]
struct Header {
    file: u64,
    line: u32,
    column: u32,
    block: [u32; 3],
    thread: [u32; 3],
}
#[repr(C)]
struct Payload {
    header: Header,
    message: [u8; 256],
}
#[repr(C)]
struct PanicRecord {
    state: AtomicU32,
    payload: UnsafeCell<Payload>,
}
// The atomic claim permits one writer for the code object's lifetime. Payload
// inspection is external, with device execution stopped, not a concurrent Rust read.
unsafe impl Sync for PanicRecord {}
impl PanicRecord {
    const fn new() -> Self {
        Self {
            state: AtomicU32::new(0),
            payload: UnsafeCell::new(Payload {
                header: Header {
                    file: 0,
                    line: 0,
                    column: 0,
                    block: [0; 3],
                    thread: [0; 3],
                },
                message: [0; 256],
            }),
        }
    }
    fn record(&self, header: Header, arguments: fmt::Arguments<'_>) {
        if self
            .state
            .compare_exchange(0, 1, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
        let payload = self.payload.get();
        unsafe {
            core::ptr::addr_of_mut!((*payload).header).write_volatile(header);
        }
        self.state.store(2, Ordering::Release);
        let mut message = Message::new();
        let failed = message.write_fmt(arguments).is_err();
        message.finish(failed);
        unsafe {
            core::ptr::addr_of_mut!((*payload).message).write_volatile(message.bytes);
        }
        self.state.store(3, Ordering::Release);
    }
}

// Keep the no-debuginfo ROCgdb offsets in docs/src/development/hip-debugging.md valid.
const _: () = {
    assert!(core::mem::offset_of!(PanicRecord, payload) == 8);
    assert!(core::mem::offset_of!(Payload, message) == 40);
    assert!(core::mem::size_of::<PanicRecord>() == 304);
};

#[cfg(clumsy_hip)]
#[unsafe(no_mangle)]
static __clumsy_amdgpu_panic: PanicRecord = PanicRecord::new();

#[cfg(clumsy_hip)]
#[cold]
#[inline(never)]
pub(crate) fn report(info: &core::panic::PanicInfo<'_>) {
    use crate::execution;
    let (file, line, column) = match info.location() {
        Some(location) => (
            location.file_as_c_str().as_ptr() as u64,
            location.line(),
            location.column(),
        ),
        None => (c"<unknown>".as_ptr() as u64, 0, 0),
    };
    let header = Header {
        file,
        line,
        column,
        block: [
            execution::workgroup_id_x(),
            execution::workgroup_id_y(),
            execution::workgroup_id_z(),
        ],
        thread: [
            execution::local_id_x(),
            execution::local_id_y(),
            execution::local_id_z(),
        ],
    };
    __clumsy_amdgpu_panic.record(header, format_args!("{}", info.message()));
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn first_panic_keeps_its_context_and_message() {
        let record = PanicRecord::new();
        assert_eq!(record.state.load(Ordering::Relaxed), 0);
        let file = c"kernel.rs";
        let header = || Header {
            file: file.as_ptr() as u64,
            line: 42,
            column: 7,
            block: [3, 2, 1],
            thread: [9, 0, 0],
        };
        record.record(header(), format_args!("destination={} len={}", u32::MAX, 149_998));
        record.record(Header { line: 99, ..header() }, format_args!("later panic"));
        assert_eq!(record.state.load(Ordering::Acquire), 3);
        let payload = unsafe { &*record.payload.get() };
        assert_eq!(payload.header.file, file.as_ptr() as u64);
        assert_eq!((payload.header.line, payload.header.column), (42, 7));
        assert_eq!((payload.header.block, payload.header.thread), ([3, 2, 1], [9, 0, 0]));
        assert_eq!(
            core::ffi::CStr::from_bytes_until_nul(&payload.message)
                .unwrap()
                .to_bytes(),
            b"destination=4294967295 len=149998"
        );
    }
}
