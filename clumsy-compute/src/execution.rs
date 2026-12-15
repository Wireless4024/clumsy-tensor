//! Launch-coordinate queries, with a CPU reference that reads one worker.
//!
//! NVPTX reads the real CUDA launch through core's NVVM-backed intrinsics.
//! AMDGPU IDs come from nightly `core::arch::amdgpu`. Workgroup sizes and
//! counts come from the HSA dispatch packet through the compiler's
//! `core::intrinsics::gpu::amdgpu_dispatch_ptr` intrinsic. Workgroup counts
//! round up the work-item grid by the nominal workgroup size.
//! SPIR-V reads shader invocation/workgroup builtins through linked LLVM leaves;
//! the artifact builder supplies the declared workgroup dimensions.
//! Per-axis IDs, sizes and counts are `u32`. Global X coordinates and strides
//! use `usize` because their products can exceed `u32` even on a valid launch.
//!
//! CPU indices are zero and dimensions are one. This does not create threads,
//! simulate a subgroup, or serialize independently spawned host threads. Each host
//! invocation runs the whole reference loop; cooperative algorithms still use
//! SubgroupValue/WorkgroupValue phases and their existing participation contracts.
//!
//! A CPU launch is parallel through [`Share`] instead: a launcher runs the
//! unchanged entry once per share and the RawTensor mapping traversals give
//! each call one contiguous part of their jobs. The queries above stay
//! constants, so a loop written on them still visits everything on every call.
//!
//! `clock` reads the device's nanosecond clock, for bounding a wait or timing
//! a phase: `%globaltimer` on NVPTX, LLVM's steady counter on AMDGPU scaled by
//! its constant rate; the CPU reference and SPIR-V path read zero.
//!
//! [`global_id_x`] and [`global_size_x`] use X only, matching a one-dimensional
//! grid-stride loop. They do not flatten Y/Z: those coordinates remain available
//! for caller-owned row/tile partitioning. Use unit Y/Z dimensions when the loop
//! must assign each flat output exactly once across the entire launch.
//! <https://doc.rust-lang.org/nightly/core/arch/nvptx/index.html>
//! <https://doc.rust-lang.org/nightly/core/arch/amdgpu/index.html>
//! <https://llvm.org/docs/AMDGPUUsage.html>
//! <https://developer.nvidia.com/blog/cuda-pro-tip-write-flexible-kernels-grid-stride-loops/>
//!
//! ```
//! use clumsy_compute::execution::{global_id_x, global_size_x};
//! let mut values = [0usize; 7];
//! for i in (global_id_x()..values.len()).step_by(global_size_x()) {
//!     values[i] = i + 1;
//! }
//! assert_eq!(values, [1, 2, 3, 4, 5, 6, 7]); // CPU visits every element.
//! ```

// HSA kernel dispatch packet: workgroup_size_{x,y,z} at byte offsets 4,6,8;
// grid_size_{x,y,z} at offsets 12,16,20. LLVM's AMDGPU kernel attributes
// lowering uses those same offsets. This is the nominal dispatch group size,
// not OpenCL's possibly smaller final-group `get_local_size()` value.
#[cfg(clumsy_hip)]
mod amdgpu_packet {
    #[repr(C)]
    struct Header {
        header: u16,
        setup: u16,
        group_size: [u16; 3],
        reserved: u16,
        grid_size: [u32; 3],
    }

    // Keep our packet prefix consistent with the HSA dispatch ABI and LLVM's
    // AMDGPULowerKernelAttributes field offsets. This covers both axes and
    // the field width without requiring a duplicated full 64-byte packet.
    const _: () = {
        assert!(core::mem::offset_of!(Header, group_size) == 4);
        assert!(core::mem::offset_of!(Header, grid_size) == 12);
        assert!(core::mem::size_of::<Header>() == 24);
    };

    #[inline(always)]
    fn pointer() -> *const Header {
        core::intrinsics::gpu::amdgpu_dispatch_ptr().cast::<Header>()
    }

    #[inline(always)]
    fn group_size<const AXIS: usize>() -> u32 {
        // The dispatch packet is live and immutable for the kernel lifetime.
        // AXIS is fixed to 0/1/2 by the callers. The 16-bit fields are aligned
        // to two bytes in HSA, so a typed aligned load is valid here.
        unsafe {
            u32::from(
                core::ptr::addr_of!((*pointer()).group_size)
                    .cast::<u16>()
                    .add(AXIS)
                    .read(),
            )
        }
    }

    #[inline(always)]
    pub(super) fn work_items<const AXIS: usize>() -> u32 {
        unsafe {
            core::ptr::addr_of!((*pointer()).grid_size)
                .cast::<u32>()
                .add(AXIS)
                .read()
        }
    }

    #[inline(always)]
    fn num_groups<const AXIS: usize>() -> u32 {
        // HSA workgroup sizes are nonzero for a valid dispatch. The dispatch
        // grid can contain a partial last workgroup, hence ceiling division.
        work_items::<AXIS>().div_ceil(group_size::<AXIS>())
    }

    #[inline(always)]
    pub(super) fn workgroup_size_x() -> u32 {
        group_size::<0>()
    }
    #[inline(always)]
    pub(super) fn workgroup_size_y() -> u32 {
        group_size::<1>()
    }
    #[inline(always)]
    pub(super) fn workgroup_size_z() -> u32 {
        group_size::<2>()
    }
    #[inline(always)]
    pub(super) fn num_workgroups_x() -> u32 {
        num_groups::<0>()
    }
    #[inline(always)]
    pub(super) fn num_workgroups_y() -> u32 {
        num_groups::<1>()
    }
    #[inline(always)]
    pub(super) fn num_workgroups_z() -> u32 {
        num_groups::<2>()
    }
}

#[cfg(clumsy_spirv)]
mod spirv {
    unsafe extern "C" {
        pub(super) fn __clumsy_spv_local_invocation_id_x() -> u32;
        pub(super) fn __clumsy_spv_local_invocation_id_y() -> u32;
        pub(super) fn __clumsy_spv_local_invocation_id_z() -> u32;
        pub(super) fn __clumsy_spv_workgroup_id_x() -> u32;
        pub(super) fn __clumsy_spv_workgroup_id_y() -> u32;
        pub(super) fn __clumsy_spv_workgroup_id_z() -> u32;
        pub(super) fn __clumsy_spv_workgroup_size_x() -> u32;
        pub(super) fn __clumsy_spv_workgroup_size_y() -> u32;
        pub(super) fn __clumsy_spv_workgroup_size_z() -> u32;
        pub(super) fn __clumsy_spv_num_workgroups_x() -> u32;
        pub(super) fn __clumsy_spv_num_workgroups_y() -> u32;
        pub(super) fn __clumsy_spv_num_workgroups_z() -> u32;
    }
}

macro_rules! query {
    ($name:ident, $intrinsic:ident, $amd:path, $spirv:ident, $cpu:literal, $doc:literal) => {
        #[doc = $doc]
        #[inline(always)]
        pub fn $name() -> u32 {
            cfg_if::cfg_if! {
                if #[cfg(clumsy_cuda)] {
                    // Reading this launch's coordinates has no memory/participation precondition.
                    unsafe { core::arch::nvptx::$intrinsic() }
                } else if #[cfg(clumsy_hip)] {
                    $amd()
                } else if #[cfg(clumsy_spirv)] {
                    unsafe { spirv::$spirv() }
                } else { $cpu }
            }
        }
    };
}
query!(
    local_id_x,
    _thread_idx_x,
    core::arch::amdgpu::workitem_id_x,
    __clumsy_spv_local_invocation_id_x,
    0,
    "Work-item X coordinate within its workgroup; CPU returns zero."
);
query!(
    local_id_y,
    _thread_idx_y,
    core::arch::amdgpu::workitem_id_y,
    __clumsy_spv_local_invocation_id_y,
    0,
    "Work-item Y coordinate within its workgroup; CPU returns zero."
);
query!(
    local_id_z,
    _thread_idx_z,
    core::arch::amdgpu::workitem_id_z,
    __clumsy_spv_local_invocation_id_z,
    0,
    "Work-item Z coordinate within its workgroup; CPU returns zero."
);
query!(
    workgroup_id_x,
    _block_idx_x,
    core::arch::amdgpu::workgroup_id_x,
    __clumsy_spv_workgroup_id_x,
    0,
    "Workgroup X coordinate within the dispatch; CPU returns zero."
);
query!(
    workgroup_id_y,
    _block_idx_y,
    core::arch::amdgpu::workgroup_id_y,
    __clumsy_spv_workgroup_id_y,
    0,
    "Workgroup Y coordinate within the dispatch; CPU returns zero."
);
query!(
    workgroup_id_z,
    _block_idx_z,
    core::arch::amdgpu::workgroup_id_z,
    __clumsy_spv_workgroup_id_z,
    0,
    "Workgroup Z coordinate within the dispatch; CPU returns zero."
);
query!(
    workgroup_size_x,
    _block_dim_x,
    amdgpu_packet::workgroup_size_x,
    __clumsy_spv_workgroup_size_x,
    1,
    "Work-items along the workgroup's X axis; CPU returns one."
);
query!(
    workgroup_size_y,
    _block_dim_y,
    amdgpu_packet::workgroup_size_y,
    __clumsy_spv_workgroup_size_y,
    1,
    "Work-items along the workgroup's Y axis; CPU returns one."
);
query!(
    workgroup_size_z,
    _block_dim_z,
    amdgpu_packet::workgroup_size_z,
    __clumsy_spv_workgroup_size_z,
    1,
    "Work-items along the workgroup's Z axis; CPU returns one."
);
query!(
    num_workgroups_x,
    _grid_dim_x,
    amdgpu_packet::num_workgroups_x,
    __clumsy_spv_num_workgroups_x,
    1,
    "Workgroups along the X axis of the dispatch; CPU returns one."
);
query!(
    num_workgroups_y,
    _grid_dim_y,
    amdgpu_packet::num_workgroups_y,
    __clumsy_spv_num_workgroups_y,
    1,
    "Workgroups along the Y axis of the dispatch; CPU returns one."
);
query!(
    num_workgroups_z,
    _grid_dim_z,
    amdgpu_packet::num_workgroups_z,
    __clumsy_spv_num_workgroups_z,
    1,
    "Workgroups along the Z axis of the dispatch; CPU returns one."
);

#[inline(always)]
fn linear_x(group: u32, size: u32, local: u32) -> usize {
    // Widen before arithmetic: a valid large CUDA grid can exceed u32 elements.
    group as usize * size as usize + local as usize
}

/// `workgroup_id_x * workgroup_size_x + local_id_x`, calculated in `usize`; CPU is zero.
/// Y/Z are not flattened. See the module's one-dimensional launch contract.
#[inline(always)]
pub fn global_id_x() -> usize {
    linear_x(workgroup_id_x(), workgroup_size_x(), local_id_x())
}

/// Actual X work-item count; CPU is one, never zero. AMD reads the dispatch
/// grid size directly, including a partial final group; CUDA uses
/// `num_workgroups_x * workgroup_size_x`. Work items may be scalars, packets or tiles.
#[inline(always)]
pub fn global_size_x() -> usize {
    cfg_if::cfg_if! {
        if #[cfg(clumsy_hip)] { amdgpu_packet::work_items::<0>() as usize }
        else {
            let size = linear_x(num_workgroups_x(), workgroup_size_x(), 0);
            // Shader entry glue admits 1..=65535 groups per axis, and the
            // builder admits 1..=1024 work items per group. Their X product
            // fits the donor's usize and is nonzero. Keep the raw count query
            // unconstrained: glue uses it before rejecting invalid dispatches.
            #[cfg(clumsy_spirv)]
            unsafe { core::hint::assert_unchecked(size != 0) };
            size
        }
    }
}

cfg_if::cfg_if! {
    if #[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))] {
        /// The calling thread's part of a CPU launch: share `index` of `count`.
        ///
        /// It is to a CPU launch what the work-item coordinates are to a GPU
        /// launch, with one difference in how a traversal uses it. A GPU
        /// work-item strides over single jobs. A CPU thread takes consecutive
        /// jobs, because neighbouring outputs written by different cores
        /// would share cache lines and a stride read at run time would stop
        /// the element loop from vectorizing. [`Share::range`] is that rule.
        ///
        /// Outside a launch every thread is share 0 of 1, the whole domain.
        /// The value is 64-byte aligned so it never shares a line with
        /// another thread-local.
        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        #[repr(C, align(64))]
        pub struct Share {
            index: u32,
            count: u32,
        }

        impl Share {
            /// Share 0 of 1: the calling thread maps everything.
            pub const WHOLE: Self = Self { index: 0, count: 1 };

            /// This share's position, below [`Self::count`].
            #[inline(always)]
            pub const fn index(self) -> u32 {
                self.index
            }

            /// Shares in the launch; never zero.
            #[inline(always)]
            pub const fn count(self) -> u32 {
                self.count
            }

            /// The jobs of `0..len` this share maps: block `index` of
            /// consecutive blocks holding `ceil(len / count)` jobs each.
            ///
            /// The ranges of all shares of one launch cover `0..len` exactly
            /// once, for every `len`, so a traversal that runs several loops
            /// (packets, then a scalar tail) may ask once per loop. Shares
            /// past the last job get an empty range. The lone share skips the
            /// division.
            #[inline(always)]
            pub const fn range(self, len: usize) -> core::ops::Range<usize> {
                if self.count == 1 {
                    return 0..len;
                }
                let block = len.div_ceil(self.count as usize);
                // index < count bounds the product by len + count, which usize
                // cannot hold for every length: a product past len starts there.
                let start = (self.index as u64).saturating_mul(block as u64);
                let start = if start < len as u64 { start as usize } else { len };
                let rest = len - start;
                start..start + if block < rest { block } else { rest }
            }
        }

        // A traversal loop loads it once and writes it only inside a launch.
        // An executable reaches it relative to the thread pointer, with no
        // call into the dynamic loader.
        #[thread_local]
        static SHARE: core::cell::Cell<Share> = core::cell::Cell::new(Share::WHOLE);

        /// The share the calling thread maps; [`Share::WHOLE`] outside a launch.
        #[inline(always)]
        pub fn share() -> Share {
            SHARE.get()
        }

        /// The share a traversal maps, taken from the calling thread: until
        /// the guard drops the thread is the whole domain again. Whatever the
        /// traversal's jobs call (a nested traversal, an operation that runs
        /// other work, a job a pool hands a waiting thread) is then mapped
        /// completely instead of inheriting a part.
        ///
        /// A thread that holds the whole domain has nothing to hand over, so
        /// a call outside a launch costs one load and no store.
        #[inline(always)]
        pub(crate) fn take_share() -> (Share, Taken) {
            let share = SHARE.get();
            if share.count != 1 {
                SHARE.set(Share::WHOLE);
            }
            (share, Taken(share))
        }

        /// Puts a taken share back, also when a job unwinds.
        pub(crate) struct Taken(Share);
        impl Drop for Taken {
            #[inline(always)]
            fn drop(&mut self) {
                if self.0.count != 1 {
                    SHARE.set(self.0);
                }
            }
        }

        /// Run `body` on this thread as share `index` of `count`, then restore
        /// the share that was current, also when `body` unwinds.
        ///
        /// This is the whole CPU launch interface: call it once per share from
        /// any threads, with the same entry and the same argument packet, as a
        /// GPU launch runs one entry in every workgroup. It creates no thread and
        /// does not wait for the other shares.
        ///
        /// # Panics
        /// When `index` is not below `count`.
        ///
        /// # Safety
        /// Inside `body` a RawTensor mapping, selection, generation, fill or
        /// copy, in its flat, strided and prepared inline-strided forms, and a
        /// contiguous block encode or decode, maps only this share's jobs, so
        /// on return its output is complete only where this share's ranges
        /// lie. The caller
        /// - runs every share `0..count` of the launch to completion before
        ///   anything reads the outputs or treats the work as done;
        /// - calls only entries whose work is divided by those traversals. A
        ///   loop written on the coordinate queries of this module (the row
        ///   loops of the FP8 grid encoders among them) maps its whole domain
        ///   in every share: that is a data race on the outputs;
        /// - keeps each entry's own contract for every call. Calls of one
        ///   launch may run at the same time on different threads, so the
        ///   entry, its captures and its operands must allow that.
        /// - runs no other work on this thread between the traversals of
        ///   `body`. A traversal takes the share for itself and its jobs see
        ///   the whole domain, so an operation may start work of its own; code
        ///   that runs outside a traversal still sees the share.
        #[inline]
        pub unsafe fn with_share<R>(index: u32, count: u32, body: impl FnOnce() -> R) -> R {
            assert!(index < count, "a share lies below its count");
            struct Restore(Share);
            impl Drop for Restore {
                fn drop(&mut self) {
                    SHARE.set(self.0);
                }
            }
            let _restore = Restore(SHARE.replace(Share { index, count }));
            body()
        }
    }
}

/// Nanoseconds of a clock that runs at one constant rate for every workgroup on
/// the device and never goes backwards within a launch, from an origin that means
/// nothing: differences bound a wait or time a phase. NVPTX reads
/// `%globaltimer`; AMDGPU reads the steady counter (`s_memrealtime` where it
/// exists, otherwise the real-time message return) and scales it by the
/// 100 MHz rate `hipDeviceAttributeWallClockRate` reports (a processor with
/// another rate needs that attribute in place of the constant). The CPU
/// reference and the SPIR-V path read zero; shader timing is not exposed.
#[inline(always)]
pub fn clock() -> u64 {
    cfg_if::cfg_if! {
        if #[cfg(clumsy_cuda)] {
            unsafe { clumsy_gpu_intrinsics::nvvm::read_ptx_sreg_globaltimer() }
        } else if #[cfg(clumsy_hip)] {
            clumsy_gpu_intrinsics::amdgpu::read_steady_counter().wrapping_mul(10)
        } else { 0 }
    }
}

cfg_if::cfg_if! {
    if #[cfg(all(test, not(any(clumsy_cuda, clumsy_hip)), target_pointer_width = "64"))] {
        #[cfg(not(clumsy_spirv))]
        #[test]
        fn shares_cover_every_length_exactly_once() {
            for count in [1u32, 2, 3, 7, 16, 64, u32::MAX] {
                for len in [0usize, 1, 2, 15, 16, 17, 1000, 262_144, usize::MAX] {
                    // Walk the shares that can own a job; the rest must be empty.
                    let block = len.div_ceil(count as usize).max(1);
                    let owners = (len.div_ceil(block) as u64).min(u64::from(count)) as u32;
                    let mut next = 0;
                    for index in 0..owners.min(4096) {
                        let range = Share { index, count }.range(len);
                        assert_eq!(range.start, next, "share {index} of {count} over {len}");
                        assert!(range.end > range.start && range.end <= len);
                        next = range.end;
                    }
                    if owners <= 4096 {
                        assert_eq!(next, len, "{count} shares over {len}");
                    } else {
                        let last = Share { index: owners - 1, count }.range(len);
                        assert!(last.start < last.end && last.end == len, "{count} shares over {len}");
                    }
                    for index in [owners, count - 1] {
                        if index >= owners && index < count {
                            assert!(Share { index, count }.range(len).is_empty());
                        }
                    }
                }
            }
            assert_eq!(Share::WHOLE.range(usize::MAX), 0..usize::MAX);
        }

        #[cfg(not(clumsy_spirv))]
        #[test]
        fn a_share_is_scoped_to_its_body_and_restored_on_unwind() {
            extern crate std;
            assert_eq!(share(), Share::WHOLE);
            // SAFETY: the bodies run no traversal.
            unsafe {
                with_share(2, 5, || {
                    assert_eq!((share().index(), share().count()), (2, 5));
                    with_share(0, 3, || assert_eq!((share().index(), share().count()), (0, 3)));
                    assert_eq!((share().index(), share().count()), (2, 5));
                });
            }
            assert_eq!(share(), Share::WHOLE);
            let unwound = std::panic::catch_unwind(|| unsafe { with_share(1, 2, || panic!("inside a share")) });
            assert!(unwound.is_err());
            assert_eq!(share(), Share::WHOLE);
            // Another thread starts as the whole domain whatever this one is.
            unsafe {
                with_share(3, 4, || {
                    std::thread::spawn(|| assert_eq!(share(), Share::WHOLE)).join().unwrap();
                });
            }
        }

        #[test]
        fn x_arithmetic_widens_before_multiply() {
            assert_eq!(linear_x(1 << 22, 1024, 31), (1usize << 32) + 31);
            assert_eq!(linear_x(1 << 22, 1024, 0), 1usize << 32);
            assert_eq!(linear_x(0x7fff_fffe, 1024, 1023), (0x7fff_ffffusize * 1024) - 1);
            assert_eq!(linear_x(0x7fff_ffff, 1024, 0), 0x7fff_ffffusize * 1024);
        }
    }
}
