//! Copy completion only. Hooks are no-ops when the copy backend is synchronous.
use core::marker::PhantomData;

/// Non-bulk copy domain, not one group ID or one allocation. Native SM80+ CUDA
/// uses async copies; CPU, AMD and older CUDA targets use blocking copies and no-op
/// completion. The same statements work without queues or worker threads.
pub enum CpAsync {}
impl CpAsync {
    /// # Safety
    /// Issuing work item commits its pending copies; queue capacity and backing
    /// lifetimes remain valid. This neither waits nor synchronizes peer work items.
    #[inline(always)]
    pub unsafe fn commit_raw() {
        cfg_if::cfg_if! {
            if #[cfg(all(clumsy_cuda, target_feature = "sm_80"))] {
                clumsy_gpu_intrinsics::nvvm::cp_async_commit_group();
            }
        }
    }
    /// # Safety
    /// Same issuing work item and lifetime rules as commit_raw. Resources must remain
    /// valid until completion even if the returned guard is forgotten.
    #[inline(always)]
    pub unsafe fn commit_group() -> Completion {
        Self::commit_raw();
        Completion { marker: PhantomData }
    }
    /// Leave at most N newest committed groups pending. N is NOT an identifier.
    /// # Safety
    /// Same issuing work item; older data only is ready after a partial wait. Commit
    /// before waiting; synchronize peers separately. No unrelated operations complete.
    #[inline(always)]
    pub unsafe fn wait_group<const N: u32>() {
        const {
            assert!(N <= 7, "cp.async wait supports 0..=7 pending groups");
        }
        cfg_if::cfg_if! {
            if #[cfg(all(clumsy_cuda, target_feature = "sm_80"))] {
                clumsy_gpu_intrinsics::nvvm::cp_async_wait_group::<N>();
            }
        }
    }
    /// Commit the current group and drain all copy groups.
    /// # Safety
    /// Same issuer, lifetime and participation obligations as wait_group.
    #[inline(always)]
    pub unsafe fn wait_all() {
        cfg_if::cfg_if! {
            if #[cfg(all(clumsy_cuda, target_feature = "sm_80"))] { clumsy_gpu_intrinsics::nvvm::cp_async_wait_all(); }
        }
    }
}

/// Conservative wait-on-drop; !Copy/Clone/Send/Sync. No implicit workgroup barrier.
/// It owns neither storage nor an independent hardware group; mem::forget does
/// not cancel pending copies. Synchronous backends do no runtime work on Drop.
#[must_use = "bind the guard to overlap work; an unbound guard waits immediately"]
pub struct Completion {
    marker: PhantomData<*mut ()>,
}
impl Completion {
    #[inline(always)]
    pub fn wait(self) {
        drop(self);
    }
}
impl Drop for Completion {
    #[inline(always)]
    fn drop(&mut self) {
        unsafe {
            CpAsync::wait_group::<0>();
        }
    }
}
