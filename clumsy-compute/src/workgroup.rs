//! Cooperation within one workgroup, not a CPU launcher.
//!
//! Use [`WorkItemDomain`] for a stateless traversal, [`Workgroup`] to keep
//! state per work-item, or [`WorkgroupValue`] to keep a value per subgroup.
//! Put workgroup barriers between phases, never inside a phase callback.
//!
//! Work-item, subgroup and lane IDs are `u32`. Keep bounded local coordinates
//! in that type through helpers and callbacks. Widen at an array or address
//! consumer, or before arithmetic that can exceed `u32` for a large tensor.
//! Array lengths and CPU storage indices use `usize`.

use crate::subgroup::{
    SubgroupWidth,
    Width,
};
mod state;
pub use state::{
    WorkItem,
    Workgroup,
};

/// X workers participating in a stateless phase of a one-dimensional workgroup.
/// Put barriers between phases, never in the per-worker callback.
pub enum WorkItemDomain {
    /// Virtual workers assigned in workgroup-width strides (including on shader targets).
    Virtual(u32),
    /// Only the first `n` physical work-items participate on a device.
    Prefix(u32),
    /// Every physical work-item participates; the caller launches exactly `n` work-items.
    Full(u32),
}

impl WorkItemDomain {
    /// Each device work-item visits its assigned indices; the CPU visits `0..n` in order.
    #[inline(always)]
    pub fn for_each_item(self, mut body: impl FnMut(u32)) {
        use crate::execution::{
            local_id_x,
            workgroup_size_x,
        };
        match self {
            Self::Virtual(n) => virtual_items(local_id_x(), workgroup_size_x(), n, body),
            Self::Prefix(n) | Self::Full(n) => {
                if cfg!(any(clumsy_cuda, clumsy_hip, clumsy_spirv)) {
                    let x = local_id_x();
                    if matches!(self, Self::Full(_)) || x < n {
                        body(x);
                    }
                } else {
                    for x in 0..n {
                        body(x);
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn virtual_items(mut x: u32, stride: u32, n: u32, mut body: impl FnMut(u32)) {
    while x < n {
        body(x);
        // The last stride can overshoot even when every visited ID fits.
        x = x.saturating_add(stride);
    }
}

#[cfg(all(test, clumsy_host))]
#[test]
fn last_virtual_stride_does_not_wrap() {
    let mut visited = 0;
    virtual_items(u32::MAX - 5, 4, u32::MAX, |x| {
        assert_eq!(x, [u32::MAX - 5, u32::MAX - 1][visited]);
        visited += 1;
    });
    assert_eq!(visited, 2);
}

cfg_if::cfg_if! {
    if #[cfg(not(clumsy_host))] { type SubgroupStorage<T,const W:usize> = T; }
    else if #[cfg(feature = "alloc")] { type SubgroupStorage<T,const W:usize> = alloc::boxed::Box<[T;W]>; }
    else { type SubgroupStorage<T,const W:usize> = [T;W]; }
}
#[cfg(clumsy_host)]
#[inline(always)]
fn subgroup_storage<T, const W: usize>(f: impl FnMut(u32) -> T) -> SubgroupStorage<T, W> {
    // WorkgroupValue validates W * LANES <= 1024 before constructing storage.
    cfg_if::cfg_if! {
        if #[cfg(feature = "alloc")] {
            // Fill the heap buffer directly so the W oracle values never form a stack temporary.
            match (0..W as u32).map(f).collect::<alloc::vec::Vec<T>>().into_boxed_slice().try_into() {
                Ok(values) => values,
                Err(_) => unreachable!("a workgroup holds exactly W subgroup values"),
            }
        } else {
            let mut f = f;
            core::array::from_fn(|w| f(w as u32))
        }
    }
}

/// One `T` per subgroup. Each device invocation holds only its own subgroup's
/// local representation of `T`, often a [`SubgroupValue`](crate::subgroup::SubgroupValue)
/// fragment. The CPU keeps all `W` values on the heap with `alloc`, inline otherwise.
///
/// Each phase visits subgroups `0..W` on CPU, or just the calling work-item's
/// subgroup on a device. The callback may use subgroup collectives outside
/// its own lane-local closures. It must not
/// call a workgroup barrier or depend on another subgroup's side effects in the phase.
/// Put `barrier()` between phases, including before scratch reuse.
///
/// Native calls require exactly W complete subgroups in the workgroup, identical metadata
/// and convergent participation. The CPU oracle does not prove native
/// convergence or detect a missing barrier.
/// A shader entry holds its subgroup's T like the other devices, a subgroup being 32
/// consecutive invocations of the workgroup in row-major order. Its build
/// fails unless the workgroup is exactly those W subgroups, and its collectives
/// keep the [workgroup rule](crate::subgroup::SubgroupValue#shader-entries).
/// `LANES` defaults to the [target width](crate::subgroup::DEFAULT_LANES);
/// `W * LANES` must not exceed 1024. Every nested `SubgroupValue` must use
/// the same `LANES` specialization.
/// This is a local value with target-dependent size; never use it in launch args.
///
/// # Code generation and callback boundaries
/// These methods' inline attributes apply to the wrappers, not transitively to
/// every callback. A generic FnMut has static dispatch, but its body may still
/// become an out-of-line call. In particular, passing &T or &mut T to an outlined
/// callback can make accumulator arrays addressable in CUDA local memory.
/// "No heap allocation" and "zero register spills" do NOT prove register residency.
/// The fixed dense-GEMM store once used 432 local bytes for exactly this reason.
///
/// Keep register-heavy phases visible to the compiler. Where native inspection
/// identifies an outlined callback, a CUDA-only inline(always) on THAT closure
/// is the narrow fix; do not blindly annotate every closure or replace references
/// with copies. The inline hint is not a guarantee. Inspect the actual PTX/SASS,
/// local bytes, native calls, registers and spills after specialization/inlining.
/// Concrete fixed-metadata callers need checks as well as runtime-metadata callers.
/// <https://doc.rust-lang.org/reference/attributes/codegen.html#the-inline-attribute>
///
/// The installed nightly accepts the following expression attribute with
/// stmt_expr_attributes enabled in the crate containing the closure. This hint
/// changes no execution or synchronization contract; CPU still runs all subgroups.
/// ```
/// #![cfg_attr(target_arch="nvptx64", feature(stmt_expr_attributes))]
/// use clumsy_compute::{workgroup::WorkgroupValue, subgroup::SubgroupValue};
/// let mut sums = WorkgroupValue::<_, 4>::from_fn(|w| SubgroupValue::<_,32>::splat(w));
/// sums.for_each_mut(#[cfg_attr(target_arch="nvptx64", inline(always))] |_, v| {
///     *v = v.map(|x| x + 1);
/// });
/// sums.for_each(#[cfg_attr(target_arch="nvptx64", inline(always))] |w, v| {
///     v.for_each(|_, x| assert_eq!(x, w + 1));
/// });
/// ```
/// CPU-oracle arrays are genuinely larger than device fragments; without `alloc`
/// they are inline, so avoid inlining an entire many-specialization test
/// dispatcher into one debug stack frame and keep fixture invocation frames
/// separate instead of increasing test stack size.
///
/// # Basic use
/// ```
/// use clumsy_compute::{workgroup::WorkgroupValue, subgroup::SubgroupValue};
/// let mut sums = WorkgroupValue::<_, 4>::from_fn(|w| SubgroupValue::<_,32>::splat(w));
/// sums.for_each_mut(|w, v| *v = v.map(|x| x + w + 1));
/// sums.for_each(|w, v| v.for_each(|_, x| assert_eq!(x, 2*w+1)));
/// ```
/// ```compile_fail
/// use clumsy_compute::workgroup::WorkgroupValue;
/// let _ = WorkgroupValue::<_, 0>::from_fn(|_| 0);
/// ```
#[must_use = "consume or retain the workgroup's subgroup-local values"]
pub struct WorkgroupValue<T, const W: usize, const LANES: usize = { crate::subgroup::DEFAULT_LANES }>
where
    Width<LANES>: SubgroupWidth,
{
    values: SubgroupStorage<T, W>,
}

impl<T, const W: usize, const LANES: usize> WorkgroupValue<T, W, LANES>
where
    Width<LANES>: SubgroupWidth,
{
    pub const SUBGROUPS: usize = W;
    pub const LANES: usize = LANES;
    /// Establish one value for each workgroup-local `u32` subgroup ID. May be called again for independent
    /// state; this is not a process-global or per-workgroup allocation registry.
    /// Returning a fragment does not guarantee register residency; see
    /// [callback boundaries](WorkgroupValue#code-generation-and-callback-boundaries).
    #[inline(always)]
    pub fn from_fn(f: impl FnMut(u32) -> T) -> Self {
        const { validate_subgroups::<LANES>(W) }
        crate::subgroup::check_native::<LANES>();
        cfg_if::cfg_if! {
            if #[cfg(not(clumsy_host))] {
                check_launch::<W,LANES>();
                let mut f = f;
                Self { values: f(subgroup_index::<LANES>()) }
            } else {
                Self { values: subgroup_storage(f) }
            }
        }
    }
    /// One read-only subgroup-local phase, with no implicit synchronization.
    /// An outlined callback taking &T can force register state into local memory;
    /// this wrapper's inline hint does not propagate to the closure. See
    /// [callback boundaries](WorkgroupValue#code-generation-and-callback-boundaries).
    #[inline(always)]
    pub fn for_each(&self, mut f: impl FnMut(u32, &T)) {
        cfg_if::cfg_if! {
            if #[cfg(not(clumsy_host))] {
                f(subgroup_index::<LANES>(), &self.values);
            }
        }
        cfg_if::cfg_if! {
            if #[cfg(clumsy_host)] {
                for (w,v) in self.values.iter().enumerate() { f(w as u32,v); }
            }
        }
    }
    /// Update each subgroup's OWN state; changes persist across subsequent phases.
    /// Other subgroups' T values are intentionally not indexable from a GPU lane.
    /// The same [callback-boundary](WorkgroupValue#code-generation-and-callback-boundaries)
    /// check applies to &mut T. Mutation alone does not guarantee scalarization
    /// into registers, and this method introduces no publication/reuse barrier.
    #[inline(always)]
    pub fn for_each_mut(&mut self, mut f: impl FnMut(u32, &mut T)) {
        cfg_if::cfg_if! {
            if #[cfg(not(clumsy_host))] {
                f(subgroup_index::<LANES>(), &mut self.values);
            }
        }
        cfg_if::cfg_if! {
            if #[cfg(clumsy_host)] {
                for (w,v) in self.values.iter_mut().enumerate() { f(w as u32,v); }
            }
        }
    }
    /// Consume another phase's values while updating matching subgroup-local state.
    /// Neither value must be Copy. The callback receives the same subgroup ID for
    /// both values, and no workgroup synchronization or CPU allocation is performed.
    /// As with [`Self::for_each_mut`], keep register-heavy callbacks inline.
    #[inline(always)]
    pub fn zip_mut<U>(&mut self, mut other: WorkgroupValue<U, W, LANES>, mut f: impl FnMut(u32, &mut T, &mut U)) {
        cfg_if::cfg_if! {
            if #[cfg(not(clumsy_host))] {
                f(subgroup_index::<LANES>(), &mut self.values, &mut other.values);
            }
        }
        cfg_if::cfg_if! {
            if #[cfg(clumsy_host)] {
                for (w, (value, other)) in self.values.iter_mut().zip(other.values.iter_mut()).enumerate() {
                    f(w as u32, value, other);
                }
            }
        }
    }
}

#[inline(always)]
pub(crate) const fn validate_subgroups<const LANES: usize>(w: usize)
where
    Width<LANES>: SubgroupWidth,
{
    assert!(
        w >= 1 && w <= 1024 / LANES,
        "workgroup requires complete subgroups within 1024 work-items"
    );
}
cfg_if::cfg_if! {
    if #[cfg(not(clumsy_host))] {
        #[inline(always)]
        fn subgroup_index<const LANES:usize>() -> u32 {
            use crate::execution::{local_id_x, local_id_y, local_id_z, workgroup_size_x, workgroup_size_y};
            let (x,y,z,nx,ny) = (local_id_x(),local_id_y(),local_id_z(),workgroup_size_x(),workgroup_size_y());
            (x+nx*(y+ny*z)) / LANES as u32
        }
        #[inline(always)]
        fn check_launch<const W:usize,const LANES:usize>() {
            cfg_if::cfg_if! {
                if #[cfg(clumsy_hip)] {
                    use crate::execution::{workgroup_size_x, workgroup_size_y, workgroup_size_z};
                    assert!(workgroup_size_x()*workgroup_size_y()*workgroup_size_z()==(W*LANES) as u32,"WorkgroupValue::workgroup_size");
                } else if #[cfg(all(clumsy_cuda,debug_assertions))] {
                    use crate::execution::{workgroup_size_x, workgroup_size_y, workgroup_size_z};
                    crate::device_assert!(workgroup_size_x()*workgroup_size_y()*workgroup_size_z()==(W*LANES) as u32,"WorkgroupValue::workgroup_size");
                } else if #[cfg(clumsy_spirv)] {
                    // A workgroup's extents are constants of its shader's
                    // build, which this either folds away in or fails.
                    use crate::execution::{workgroup_size_x, workgroup_size_y, workgroup_size_z};
                    if workgroup_size_x()*workgroup_size_y()*workgroup_size_z()!=(W*LANES) as u32 {
                        crate::spirv::unsupported_workgroup();
                    }
                }
            }
        }
    }
}

/// Finish one workgroup-wide phase. CPU reference phases already run synchronously.
/// On CUDA/HIP this orders shared and global accesses between participating
/// work-items. Use [`shared_barrier`] when only workgroup-shared storage crosses the
/// phase boundary; general HIP fences can otherwise add global cache ordering.
/// Cross-workgroup publication still requires a separate device-wide protocol.
/// The shader target emits a workgroup barrier, which also orders accesses to
/// workgroup memory.
/// # Safety
/// All non-exited work-items of the workgroup must reach this barrier in the same order.
/// No Rust ownership/aliasing rights are established by synchronization.
/// On the shader target the call must also sit in uniform control flow: no
/// branch, loop exit or early return that only some invocations take may
/// enclose it. The artifact build does not check this; a shader compiler that
/// applies WGSL's uniformity analysis rejects a violation.
#[inline(always)]
pub unsafe fn barrier() {
    cfg_if::cfg_if! {
        if #[cfg(clumsy_cuda)] {
            // Preserve support's convergent intrinsic. Raw barrier assembly can
            // be duplicated into different divergent paths by LLVM optimizations.
            core::arch::nvptx::_syncthreads();
        } else if #[cfg(clumsy_hip)] {
            core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
            unsafe { clumsy_gpu_intrinsics::amdgpu::s_barrier(); }
            core::sync::atomic::fence(core::sync::atomic::Ordering::Acquire);
        } else if #[cfg(clumsy_spirv)] {
            unsafe { crate::spirv::workgroup_barrier(); }
        }
    }
}

/// Synchronize shared-memory accesses by this workgroup. This does not publish
/// global-memory writes. AMD requires the same LLVM plugin as static shared
/// allocations, to express workgroup-scoped LDS release/acquire fences.
/// # Safety
/// All non-exited work-items of the workgroup must reach this barrier in the same order.
/// Outside HIP this is [`barrier`] and carries its whole contract, including
/// the shader target's uniform control flow rule.
#[inline(always)]
pub unsafe fn shared_barrier() {
    #[cfg(clumsy_hip)]
    {
        unsafe extern "C" {
            fn __clumsy_amdgpu_lds_release_requires_plugin();
            fn __clumsy_amdgpu_lds_acquire_requires_plugin();
        }
        // Keep the convergent execution intrinsic visible to every LLVM pass;
        // only the surrounding, conservatively effectful fence markers lower.
        __clumsy_amdgpu_lds_release_requires_plugin();
        clumsy_gpu_intrinsics::amdgpu::s_barrier();
        __clumsy_amdgpu_lds_acquire_requires_plugin();
    }
    #[cfg(not(clumsy_hip))]
    barrier();
}
