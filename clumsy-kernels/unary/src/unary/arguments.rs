//! Compact one-input ABI, with an optional by-value scalar parameter.
pub use clumsy_compute::element::INLINE_AXIS_CAP;
use clumsy_compute::{
    element::packet::Axes,
    launch::{
        Backend,
        LaunchError,
    },
    memory::{
        Global,
        ReadWrite,
    },
    raw_tensor::MapWork,
};
use core::ffi::c_void;
pub(crate) mod sealed {
    pub trait Export<T, U = T> {}
}

/// One by-value argument: 128 bytes for (), 136 bytes for F32/F64/U32 parameters
/// on 64-bit targets. The shared axis packet is dense, inline-six, or uses
/// externally borrowed U64 dimensions/strides. Counts and offsets remain wide.
/// The last two inline rows hold prepared dividers only when count and source
/// span fit signed 32 bits; the packet carries the prepared/span proofs.
/// The uniform exponent has its actual type and is never narrowed to input T.
/// Offsets in the axes count `T` elements. Each job writes one `U` to the
/// dense output, even when a complex input maps to a smaller real result.
#[repr(C)]
#[derive(clumsy_compute::ShaderArg)]
pub struct UnaryArgs<T, P = (), U = T> {
    pub input: Global<T>,
    pub output: Global<U, ReadWrite>,
    pub len: u64,
    pub(crate) axes: Axes<4>,
    pub parameter: P,
}
impl<T, P: Copy, U> Copy for UnaryArgs<T, P, U> {}
impl<T, P: Copy, U> Clone for UnaryArgs<T, P, U> {
    fn clone(&self) -> Self {
        *self
    }
}
pub type Kernel<T, P = (), U = T> = clumsy_compute::TypedKernel<UnaryArgs<T, P, U>, MapWork>;
impl<T, P, U> UnaryArgs<T, P, U> {
    pub const fn new(input: *const T, output: *mut U, len: usize, parameter: P) -> Self {
        Self {
            input: Global::new(input),
            output: Global::new_mut(output),
            len: len as u64,
            axes: Axes::flat(),
            parameter,
        }
    }
    pub fn with_inline(mut self, axes: Axes<4>) -> Self {
        self.axes = if self.len > i32::MAX as u64 {
            axes.without_dividers()
        } else {
            axes
        };
        self
    }
    /// Describe rank U64 dimensions followed by rank U64 source strides.
    pub fn with_strides(mut self, axes: *const u64, rank: usize) -> Self {
        self.axes = Axes::external(Global::new(axes), rank);
        self
    }
    /// Rebind only external metadata after upload; this never dereferences it.
    pub fn with_metadata(mut self, axes: *const u8) -> Self {
        self.axes = self.axes.with_metadata(Global::new(axes.cast()));
        self
    }
    pub const fn is_contiguous(&self) -> bool {
        self.axes.is_contiguous()
    }
    pub const fn is_indirect(&self) -> bool {
        self.axes.is_indirect()
    }
    pub const fn rank(&self) -> usize {
        self.axes.rank()
    }
    /// # Safety
    /// Inline metadata has rank <= INLINE_AXIS_CAP and describes valid extents.
    pub unsafe fn inline_axes(&self) -> [(usize, &[u32; INLINE_AXIS_CAP]); 2] {
        let rank = self.rank();
        let planes = self.axes.inline_planes();
        [(rank, &planes[0]), (rank, &planes[1])]
    }
    /// # Safety
    /// External metadata is readable on this processor and holds 2*rank U64
    /// values with valid count/strides; its allocation outlives these borrows.
    pub unsafe fn axes_external(&self) -> [&[u64]; 2] {
        self.axes.external_planes()
    }
    pub fn kernel_params(&self) -> [*mut c_void; 1] {
        clumsy_compute::kernel_params(self)
    }
    pub fn kernel<O: UnaryKernel<T, U, Parameter = P>>(&self, _: &O) -> Kernel<T, P, U> {
        if self.is_contiguous() {
            O::CONTIGUOUS
        } else {
            O::STRIDED
        }
    }
    /// Resolve the shared layout proof against effective addresses, without
    /// reading tensor data or metadata (which may already live on the device).
    /// HIP may specialize dense grouped IO; eligibility and fallbacks are shared.
    /// Select by the execution device, not the host's enabled Cargo features.
    pub fn kernel_for<O: UnaryKernel<T, U, Parameter = P>>(
        &self,
        backend: Backend,
        op: &O,
        work: &MapWork,
    ) -> Result<Kernel<T, P, U>, LaunchError> {
        let grouped = if self.is_contiguous() {
            let standard = O::CONTIGUOUS_GROUPED.or(O::GROUPED);
            match backend {
                #[cfg(not(any(clumsy_spirv, clumsy_cuda)))]
                Backend::Hip => O::HIP_CONTIGUOUS_GROUPED.or(standard),
                _ => standard,
            }
        } else {
            O::GROUPED
        };
        self.select_grouped(op, work, grouped)
    }
    fn select_grouped<O: UnaryKernel<T, U, Parameter = P>>(
        &self,
        op: &O,
        work: &MapWork,
        grouped: Option<Kernel<T, P, U>>,
    ) -> Result<Kernel<T, P, U>, LaunchError> {
        if work.elements() != self.len {
            return Err(LaunchError::InvalidWork("unary work count differs from arguments"));
        }
        // 256Ki is the first measured size with grouped gains for both dense and
        // row-broadcast F32 on sm_89 and gfx1201. Keep smaller launches scalar.
        if self.len >= 256 * 1024
            && let Some(grouped) = grouped
            && work.for_memories::<T, U>(&[&self.input], &self.output)?.packet_jobs() != 0
        {
            return Ok(grouped);
        }
        Ok(self.kernel(op))
    }
}
/// One tensor-input catalogue; value arity can be unary or binary with a uniform
/// parameter. Scalar layout roles remain available; native F32 forward
/// operations can additionally select the shared grouped traversal.
pub trait UnaryKernel<T, U = T>: sealed::Export<T, U> {
    type Parameter: Copy;
    /// Copy the captured value into launch arguments, never into tensor storage.
    fn parameter(&self) -> Self::Parameter;
    const CONTIGUOUS: Kernel<T, Self::Parameter, U>;
    const STRIDED: Kernel<T, Self::Parameter, U>;
    const GROUPED: Option<Kernel<T, Self::Parameter, U>> = None;
    /// Dense-layout specialization of the shared grouped traversal.
    const CONTIGUOUS_GROUPED: Option<Kernel<T, Self::Parameter, U>> = None;
    /// AMD-only export with a host descriptor; never selected for CUDA.
    #[cfg(not(any(clumsy_spirv, clumsy_cuda)))]
    const HIP_CONTIGUOUS_GROUPED: Option<Kernel<T, Self::Parameter, U>> = None;
}

impl<T, P, U> crate::mapping::MappingAxes<2> for UnaryArgs<T, P, U> {
    type Inline<'a>
        = (usize, &'a [u32; INLINE_AXIS_CAP])
    where
        Self: 'a;
    type External<'a>
        = &'a [u64]
    where
        Self: 'a;
    #[inline(always)]
    fn len(&self) -> u64 {
        self.len
    }
    #[inline(always)]
    fn is_contiguous(&self) -> bool {
        self.is_contiguous()
    }
    #[inline(always)]
    fn is_indirect(&self) -> bool {
        self.is_indirect()
    }
    #[inline(always)]
    unsafe fn inline_axes(&self) -> [Self::Inline<'_>; 2] {
        self.inline_axes()
    }
    #[inline(always)]
    unsafe fn axes_external(&self) -> [Self::External<'_>; 2] {
        self.axes_external()
    }
}
impl<T, P, U> crate::mapping::UnaryMapping<T, P, U> for UnaryArgs<T, P, U> {
    type Input = Global<T>;
    type Output = Global<U, ReadWrite>;
    #[inline(always)]
    fn input(&self) -> Self::Input {
        self.input
    }
    #[inline(always)]
    fn output(&self) -> Self::Output {
        self.output
    }
    #[inline(always)]
    fn prepared_axes(&self) -> Option<(usize, &[[u32; INLINE_AXIS_CAP]; 4])> {
        if self.axes.has_narrow_dividers() {
            Some((self.rank(), unsafe { self.axes.inline_planes() }))
        } else {
            None
        }
    }
}
