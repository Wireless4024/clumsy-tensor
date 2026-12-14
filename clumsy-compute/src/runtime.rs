//! One runtime owner for compute and all dependent kernel families.
//! CPU libraries defer to the application's panic handler and allocator. Only
//! the std feature opts into host runtime linkage; the core prelude stays in use.
//! GPU alloc uses the native device heap; AMDGPU applications supply their panic handler.
//! <https://doc.rust-lang.org/nomicon/panic-handler.html>
#[cfg(all(any(clumsy_cuda, clumsy_hip), feature = "panic-messages", panic = "immediate-abort"))]
compile_error!("device panic-messages requires -Cpanic=abort; immediate-abort bypasses the reporting handler");
#[cfg(all(feature = "alloc", any(clumsy_cuda, clumsy_hip)))]
mod allocator;
#[cfg(any(clumsy_cuda, clumsy_hip, clumsy_spirv))]
include!(concat!(env!("OUT_DIR"), "/device-link.rs"));

cfg_if::cfg_if! {
    if #[cfg(any(all(any(clumsy_cuda, clumsy_hip), feature = "panic-messages"), test))] { mod message; }
}
#[cfg(any(all(clumsy_hip, feature = "panic-messages"), test))]
pub(super) mod amdgpu;
cfg_if::cfg_if! {
    if #[cfg(all(clumsy_cuda, feature = "panic-messages"))] {
        #[panic_handler]
        #[cold]
        #[inline(never)]
        fn device_panic(info: &core::panic::PanicInfo<'_>) -> ! {
            use core::fmt::Write;
            // The bounded buffer belongs to this out-of-line failure frame, not
            // the kernel's normal frame. Never allocate or unwrap while reporting.
            let mut message = message::Message::new();
            let failed = write!(&mut message, "{}", info.message()).is_err();
            message.finish(failed);
            let (file, line) = match info.location() {
                Some(location) => (location.file_as_c_str().as_ptr().cast(), location.line()),
                None => (c"<unknown>".as_ptr().cast(), 0),
            };
            // Keep the local message alive throughout __assertfail and never
            // return from this scope; filename storage comes from PanicInfo.
            unsafe {
                crate::device_assert::__device_assert_fail(message.as_ptr(), file, line, c"Rust panic".as_ptr().cast());
                core::arch::nvptx::trap()
            }
        }
    } else if #[cfg(clumsy_cuda)] {
        #[panic_handler]
        #[cold]
        #[inline(never)]
        fn device_panic(_: &core::panic::PanicInfo<'_>) -> ! {
            unsafe { core::arch::nvptx::trap() }
        }
    } else if #[cfg(all(feature = "std", not(any(clumsy_cuda, clumsy_hip))))] {
        extern crate std;
    }
}

/// Standalone device builders use immediate-abort: checks trap without formatting
/// or a panic-handler call. Cargo's NVPTX artifacts use panic=abort to match the
/// installed target core; without `panic-messages`, their handler only traps.
/// With panic=abort, `panic-messages` reports the message and
/// file/line through NVPTX __assertfail.
/// With that feature, AMDGPU's `device_runtime!` records them in
/// `__clumsy_amdgpu_panic` before trapping.
/// CPU retains its runtime regardless of that feature. Checks remain enabled.
/// Unwinding is available on normal Rust calls, not non-unwinding C exports.
#[cold]
#[inline(never)]
#[track_caller]
pub fn kernel_panic(message: &str) -> ! {
    panic!("{message}")
}
