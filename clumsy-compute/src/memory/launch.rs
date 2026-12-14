//! Typed regions of the shared memory a launch sizes: `LaunchConfig::dynamic_shared_bytes`
//! on the host, the launch-sized workgroup memory of both GPU targets on the device.
//! CPU callers size their own stack arrays from these regions and pass pointers
//! to the same algorithm. Static GPU declarations stay with `shared_memory!`.
use core::marker::PhantomData;

/// Alignment of the launch-sized base on every target; a region's element type
/// may not need more.
pub const LAUNCH_SHARED_ALIGN: usize = 16;

/// `len` elements of `T` at byte `offset` of the launch-sized region. Lay a kernel's
/// regions out as constants, `first` then `after` the previous one, and request
/// `end()` of the last as the launch's `dynamic_shared_bytes`; regions laid out
/// that way never overlap. Nothing here can check that the launch was sized.
///
/// ```compile_fail
/// use clumsy_compute::memory::LaunchShared;
/// // Offsets are multiples of the element alignment.
/// const MISALIGNED: LaunchShared<u64> = LaunchShared::new(4, 1);
/// ```
pub struct LaunchShared<T> {
    offset: usize,
    len: usize,
    element: PhantomData<fn() -> T>,
}
impl<T> Clone for LaunchShared<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for LaunchShared<T> {}
impl<T> core::fmt::Debug for LaunchShared<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("LaunchShared")
            .field("offset", &self.offset)
            .field("len", &self.len)
            .finish()
    }
}
impl<T> LaunchShared<T> {
    pub const fn new(offset: usize, len: usize) -> Self {
        assert!(size_of::<T>() != 0, "zero-sized shared element");
        assert!(
            align_of::<T>() <= LAUNCH_SHARED_ALIGN,
            "shared element alignment above the launch-sized base alignment"
        );
        assert!(offset.is_multiple_of(align_of::<T>()), "misaligned launch-sized region");
        let Some(bytes) = len.checked_mul(size_of::<T>()) else {
            panic!("shared extent overflow");
        };
        let Some(end) = offset.checked_add(bytes) else {
            panic!("shared extent overflow");
        };
        assert!(
            end <= u32::MAX as usize,
            "launch-sized region beyond the 32-bit shared window"
        );
        Self {
            offset,
            len,
            element: PhantomData,
        }
    }
    pub const fn first(len: usize) -> Self {
        Self::new(0, len)
    }
    /// Directly after `previous`, rounded up to `T`'s alignment.
    pub const fn after<U>(previous: &LaunchShared<U>, len: usize) -> Self {
        Self::new(previous.end().next_multiple_of(align_of::<T>()), len)
    }
    pub const fn offset(&self) -> usize {
        self.offset
    }
    pub const fn len(&self) -> usize {
        self.len
    }
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub const fn bytes(&self) -> usize {
        self.len * size_of::<T>()
    }
    /// One past the region's last byte: the launch size that covers it.
    pub const fn end(&self) -> usize {
        self.offset + self.bytes()
    }
}

cfg_if::cfg_if! {
    if #[cfg(any(clumsy_cuda, clumsy_hip))] {
        #[repr(C, align(16))]
        struct Base([u8; LAUNCH_SHARED_ALIGN]);
        // The launch-sized region's generic pointer, the same for every call of a workgroup;
        // Base fixes the alignment the kernel declares for it.
        // Keep one AMD intrinsic site through MIR inlining: separate sites become
        // distinct LLVM globals even though they denote the same launch-sized LDS.
        // The AMD LLVM always-inliner then exposes this one AS3 base to all IO.
        #[cfg_attr(clumsy_cuda, inline(always))]
        #[cfg_attr(clumsy_hip, inline(never))]
        pub(super) fn base() -> *mut u8 { core::intrinsics::gpu::gpu_launch_sized_workgroup_mem::<Base>().cast() }
    }
}
#[cfg(any(clumsy_cuda, clumsy_hip))]
impl<T> LaunchShared<T> {
    /// The region as a shared handle, uninitialized until the kernel writes it. GPU
    /// calls within one workgroup view the same bytes: NVPTX through the shared window,
    /// AMDGPU through a pointer into the launch-sized LDS base. CPU callers own
    /// their scratch arrays and pass pointers instead; this method is GPU-only.
    /// # Safety
    /// On a GPU the launch sized shared memory to at least `end()` bytes. Work items
    /// publish and reuse the bytes through the usual barriers; no reference into
    /// them escapes.
    #[inline(always)]
    pub unsafe fn view(&self) -> super::SharedMemory<T> {
        cfg_if::cfg_if! {
            if #[cfg(clumsy_cuda)] {
                let shared = super::device::shared_address(base());
                super::SharedMemory::__from_shared(shared.wrapping_add(self.offset as u32))
            } else if #[cfg(clumsy_hip)] {
                super::SharedMemory::__from_shared(base().wrapping_add(self.offset))
            }
        }
    }
}

#[cfg(all(test, not(any(clumsy_cuda, clumsy_hip))))]
mod tests {
    extern crate std;
    use super::*;
    #[test]
    fn regions_follow_each_other_aligned() {
        const BYTES: LaunchShared<u8> = LaunchShared::first(5);
        const WORDS: LaunchShared<u64> = LaunchShared::after(&BYTES, 3);
        const TAIL: LaunchShared<u16> = LaunchShared::after(&WORDS, 0);
        assert_eq!((BYTES.offset(), BYTES.bytes(), BYTES.end()), (0, 5, 5));
        assert_eq!((WORDS.offset(), WORDS.len(), WORDS.end()), (8, 3, 32));
        assert_eq!((TAIL.offset(), TAIL.is_empty(), TAIL.end()), (32, true, 32));
        assert_eq!(std::format!("{WORDS:?}"), "LaunchShared { offset: 8, len: 3 }");
    }
}
