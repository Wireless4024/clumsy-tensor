use super::LaunchShared;

/// The non-owning handle passed to a cooperative scratch callback.
#[cfg(any(clumsy_cuda, clumsy_hip))]
pub type WorkgroupScratch<T> = super::SharedMemory<T>;
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
pub type WorkgroupScratch<T> = super::Global<T, super::ReadWrite>;

impl<T> LaunchShared<T> {
    /// Use this launch-sized region for the duration of `body`. On CPU, the
    /// region has its own aligned stack backing, with capacity in elements of `T`.
    /// Shaders support one fixed region starting at zero whose length equals
    /// the capacity. The builder must be able to prove both at compile time.
    /// This does not initialize storage, complete copies or synchronize peers.
    ///
    /// # Safety
    /// CUDA/HIP must launch with at least `self.end()` bytes. Access only the
    /// region's elements, initialize before reading, and synchronize conflicting
    /// accesses. No handle may outlive the callback. Overlapping regions must
    /// not be opened independently: derive aliases from the same handle.
    #[inline(always)]
    pub unsafe fn with_scratch<const CAP: usize>(&self, body: impl FnOnce(WorkgroupScratch<T>)) {
        #[cfg(any(clumsy_cuda, clumsy_hip))]
        body(unsafe { self.view() });
        #[cfg(clumsy_spirv)]
        {
            if self.offset() != 0 || self.len() != CAP {
                crate::spirv::unsupported_workgroup();
            }
            crate::shared_memory!(scratch: [T; CAP]);
            body(scratch);
        }
        #[cfg(clumsy_host)]
        {
            assert!(self.len() <= CAP, "launch region exceeds CPU scratch capacity");
            let mut storage = super::CpuScratch::<T, CAP>::uninit();
            body(storage.view_mut());
        }
    }
}

/// Use distinct, uninitialized, statically sized regions within a workgroup.
/// Each declaration names a static CUDA/HIP shared site or a shader's
/// workgroup one, or a 16-byte-aligned CPU stack owner kept alive for the
/// callback. Do not retain its views.
/// Callers initialize the regions and synchronize their accesses; the
/// declaration itself does neither. For launch-sized storage use
/// [`LaunchShared::with_scratch`](crate::memory::LaunchShared::with_scratch).
#[macro_export]
macro_rules! with_workgroup_scratch {
    (|$($name:ident : [$ty:ty; $len:expr]),+ $(,)?| $body:block) => {{
        $(
            #[cfg(any(target_arch = "nvptx64", target_arch = "amdgpu", clumsy_spirv))]
            $crate::shared_memory!($name: [$ty; $len]);
            #[cfg(not(any(target_arch = "nvptx64", target_arch = "amdgpu", clumsy_spirv)))]
            let mut $name = $crate::memory::CpuScratch::<$ty, { $len }>::uninit();
            #[cfg(not(any(target_arch = "nvptx64", target_arch = "amdgpu", clumsy_spirv)))]
            let $name = $name.view_mut();
        )+
        let () = (|$($name: $crate::memory::WorkgroupScratch<$ty>),+| $body)($($name),+);
    }};
}
