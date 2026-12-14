//! Rust allocation backed by the CUDA/HIP device heap, not host-driver buffers.
//! A prefix retains the native pointer so every Rust Layout alignment is supported.
//! There is no private arena or size cap; native exhaustion returns null, and
//! infallible collections use alloc's default non-allocating panic path.
use core::{
    alloc::{
        GlobalAlloc,
        Layout,
    },
    mem::size_of,
    ptr,
};

struct DeviceAllocator;
#[global_allocator]
static ALLOCATOR: DeviceAllocator = DeviceAllocator;

#[cfg(clumsy_cuda)]
unsafe extern "C" {
    fn malloc(size: usize) -> *mut u8;
    fn free(pointer: *mut u8);
}
#[cfg(clumsy_hip)]
unsafe extern "C" {
    // The native HIP compiler wrapper uses this OCKL ABI for device malloc/free.
    fn __ockl_dm_alloc(size: u64) -> u64;
    fn __ockl_dm_dealloc(pointer: u64);
}

unsafe impl GlobalAlloc for DeviceAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let Some(bytes) = layout
            .size()
            .checked_add(size_of::<*mut u8>())
            .and_then(|bytes| bytes.checked_add(layout.align() - 1))
        else {
            return ptr::null_mut();
        };
        #[cfg(clumsy_cuda)]
        let base = unsafe { malloc(bytes) };
        #[cfg(clumsy_hip)]
        let base = ptr::with_exposed_provenance_mut::<u8>(unsafe { __ockl_dm_alloc(bytes as u64) } as usize);
        if base.is_null() {
            return base;
        }
        unsafe {
            let start = base.add(size_of::<*mut u8>());
            let pointer = start.add(start.align_offset(layout.align()));
            // Low-alignment Rust types need not leave an aligned prefix.
            pointer
                .sub(size_of::<*mut u8>())
                .cast::<*mut u8>()
                .write_unaligned(base);
            pointer
        }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, _: Layout) {
        let base = unsafe { pointer.sub(size_of::<*mut u8>()).cast::<*mut u8>().read_unaligned() };
        #[cfg(clumsy_cuda)]
        unsafe {
            free(base);
        }
        #[cfg(clumsy_hip)]
        unsafe {
            __ockl_dm_dealloc(base.expose_provenance() as u64);
        }
    }
}
