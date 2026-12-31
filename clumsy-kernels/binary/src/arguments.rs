//! Three execution roles share one argument ABI. Metadata storage is not an
//! exported specialization.
use clumsy_compute::{
    element::packet::Axes,
    memory::{
        Global,
        MemoryValue,
        ReadWrite,
    },
    ops::BinaryOp,
    raw_tensor::MapWork,
};
use core::ffi::c_void;

pub(crate) mod sealed {
    pub trait Export<T, R> {}
}
pub use clumsy_compute::element::INLINE_AXIS_CAP;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum BinaryEntry {
    Contiguous,
    InlineStrided,
    Strided,
}
impl BinaryEntry {
    pub const ALL: [Self; 3] = [Self::Contiguous, Self::InlineStrided, Self::Strided];
}

/// One by-value parameter of 160 bytes plus the 8-byte-padded launch parameter
/// on 64-bit targets. The shared axis packet stores inline planes or an external
/// U64 metadata handle; a flat packet denotes contiguous traversal.
/// The last two inline planes hold prepared dividers when the logical domain
/// fits signed 32 bits; the packet carries that count proof explicitly.
/// Input offsets stay wide even on the inline path. No enum, owner or host slice
/// crosses the CUDA ABI.
/// [`crate::mapping::BinaryMapping::with_tensors`] consumes typed tensor views
/// without changing this transport representation.
#[repr(C)]
#[derive(clumsy_compute::ShaderArg)]
pub struct BinaryArgs<T, U = T, P = (), R = T> {
    pub lhs: Global<T>,
    pub rhs: Global<R>,
    pub output: Global<U, ReadWrite>,
    pub len: u64,
    pub(crate) axes: Axes<5>,
    pub parameter: P,
}
impl<T, U, P: Copy, R> Copy for BinaryArgs<T, U, P, R> {}
impl<T, U, P: Copy, R> Clone for BinaryArgs<T, U, P, R> {
    fn clone(&self) -> Self {
        *self
    }
}
pub type BoundBinaryArgs<T, U = T, R = T> = BinaryArgs<T, U, (), R>;
pub type Kernel<A> = clumsy_compute::TypedKernel<A, MapWork>;

impl<T, U, R> BinaryArgs<T, U, (), R> {
    pub const fn new(lhs: *const T, rhs: *const R, output: *mut U, len: usize) -> Self {
        Self {
            lhs: Global::new(lhs),
            rhs: Global::new(rhs),
            output: Global::new_mut(output),
            len: len as u64,
            axes: Axes::flat(),
            parameter: (),
        }
    }
}
impl<T, U, P, R> BinaryArgs<T, U, P, R> {
    /// Copy a configured operation's launch parameter beside the operands.
    pub fn with_parameter<Q>(self, parameter: Q) -> BinaryArgs<T, U, Q, R> {
        BinaryArgs {
            lhs: self.lhs,
            rhs: self.rhs,
            output: self.output,
            len: self.len,
            axes: self.axes,
            parameter,
        }
    }
    pub fn with_inline(mut self, axes: Axes<5>) -> Self {
        self.axes = axes;
        self
    }
    /// Describe external U64 dimensions, then lhs and rhs strides. No dereference.
    pub fn with_strides(mut self, axes: *const u64, rank: usize) -> Self {
        self.axes = Axes::external(Global::new(axes), rank);
        self
    }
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
    pub const fn is_inline_strided(&self) -> bool {
        self.len <= i32::MAX as u64 && self.axes.has_dividers()
    }
    pub const fn entry(&self) -> BinaryEntry {
        if self.is_contiguous() {
            BinaryEntry::Contiguous
        } else if self.is_inline_strided() {
            BinaryEntry::InlineStrided
        } else {
            BinaryEntry::Strided
        }
    }
    /// Inline axes keep their static bound instead of materializing rank arrays.
    /// # Safety
    /// The packet is inline with rank <= INLINE_AXIS_CAP and valid count/strides.
    pub unsafe fn inline_axes(&self) -> [(usize, &[u32; INLINE_AXIS_CAP]); 3] {
        let rank = self.rank();
        let planes = self.axes.inline_planes();
        [(rank, &planes[0]), (rank, &planes[1]), (rank, &planes[2])]
    }
    /// # Safety
    /// External metadata is readable on this processor, has 3*rank U64 entries,
    /// valid count/strides, and stays alive for the returned borrows.
    pub unsafe fn axes_external(&self) -> [&[u64]; 3] {
        self.axes.external_planes()
    }
    pub fn kernel_params(&self) -> [*mut c_void; 1] {
        const {
            assert!(
                size_of::<Self>() == (160 + size_of::<P>()).next_multiple_of(8)
                    && align_of::<Self>() == 8
                    && align_of::<P>() <= 8
            );
        }
        clumsy_compute::kernel_params(self)
    }
}
impl<T: Copy, R: Copy, U, Op: BinaryKernel<T, R, Output = U>> BinaryArgs<T, U, Op, R> {
    /// Contiguous first, then prepared inline indexing, then full-width strided.
    pub fn kernel(&self) -> Kernel<Self> {
        Op::KERNELS[self.entry() as usize]
    }
    /// Select the execution role after checking the work count; metadata and
    /// tensor data are never dereferenced.
    pub fn kernel_with_work(&self, work: &MapWork) -> Result<Kernel<Self>, clumsy_compute::launch::LaunchError> {
        if work.elements() != self.len {
            return Err(clumsy_compute::launch::LaunchError::InvalidWork(
                "binary work count differs from arguments",
            ));
        }
        Ok(self.kernel())
    }
}

/// One declaration supplies ordinary contiguous/inline-strided/strided descriptors
/// and explicit recipe entries per numerical signature. The operation travels
/// by value beside the operands, so a unit operation costs nothing; the device body selects its configuration
/// once and preserves the operation's value rules.
pub trait BinaryKernel<T: Copy, R: Copy = T>: BinaryOp<T, R> + Copy + sealed::Export<T, R> {
    /// Dense process-local signature ordinal for indexed runtime-owned storage.
    /// This is not a persistent operation or cache identity.
    const TUNING_SLOT: usize;
    const KERNELS: [Kernel<BinaryArgs<T, Self::Output, Self, R>>; 3];
    /// Explicit prepared-index traversal alternatives; ordinary selection keeps
    /// the three scalar roles in KERNELS.
    const INLINE_GRID_STRIDE1: Kernel<BinaryArgs<T, Self::Output, Self, R>>;
    const INLINE_GRID_STRIDE2: Kernel<BinaryArgs<T, Self::Output, Self, R>>;
    /// Packet IO with scalar lane arithmetic. None means that this signature has
    /// no equal-width packet entry; effective-address proof is separate.
    const PACKET128: Option<Kernel<BinaryArgs<T, Self::Output, Self, R>>>;
}

/// Number of process-local BinaryKernel signature slots, including host-only
/// decimal signatures when enabled. Device export filters do not remove slots.
pub const BINARY_TUNING_SLOTS: usize = 111 + if cfg!(feature = "bigdecimal") { 24 } else { 0 };

impl<T, U, P> BinaryArgs<T, U, P> {
    /// Inline CPU/custom-operation path; retains the normal SIMD adapter.
    /// The operation's configuration is selected once before the traversal.
    /// The caller's operation runs; the packet's own parameter is not read.
    /// # Safety
    /// binary::map's storage, metadata, alignment and execution contract.
    #[inline(always)]
    pub unsafe fn dispatch(&self, op: &impl BinaryOp<T, Output = U>)
    where
        T: MemoryValue,
        U: MemoryValue,
    {
        op.unswitch(
            #[inline(always)]
            |op| unsafe { crate::binary::map(op, self) },
        );
    }
}

impl<T, U, P, R> crate::mapping::MappingAxes<3> for BinaryArgs<T, U, P, R> {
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
    unsafe fn inline_axes(&self) -> [Self::Inline<'_>; 3] {
        self.inline_axes()
    }
    #[inline(always)]
    unsafe fn axes_external(&self) -> [Self::External<'_>; 3] {
        self.axes_external()
    }
}
impl<T, U, P, R> crate::mapping::BinaryMapping<T, U, R> for BinaryArgs<T, U, P, R> {
    type Lhs = Global<T>;
    type Rhs = Global<R>;
    type Output = Global<U, ReadWrite>;
    #[inline(always)]
    fn lhs(&self) -> Self::Lhs {
        self.lhs
    }
    #[inline(always)]
    fn rhs(&self) -> Self::Rhs {
        self.rhs
    }
    #[inline(always)]
    fn output(&self) -> Self::Output {
        self.output
    }
    #[inline(always)]
    fn is_inline_strided(&self) -> bool {
        self.is_inline_strided()
    }
    #[inline(always)]
    fn prepared_axes(&self) -> (usize, &[[u32; INLINE_AXIS_CAP]; 5]) {
        assert!(!self.is_indirect(), "external axes are not inline");
        (self.rank(), unsafe { self.axes.inline_planes() })
    }
}
