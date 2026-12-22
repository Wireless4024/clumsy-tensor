//! Concrete by-value arguments shared by host and device data entries.
pub use clumsy_compute::TypedKernel as Kernel;
use clumsy_compute::{
    Axes as AxisValues,
    CastImpl,
    element::{
        MemoryAxes,
        packet::{
            Axes,
            BoundAxes,
        },
    },
    memory::{
        Global,
        Memory,
        MemoryValue,
        ReadWrite,
    },
    shader_arg::{
        ShaderArg,
        ShaderArgSink,
        ShaderArgSource,
        decode_full_width_u64,
    },
};
use core::ffi::c_void;

pub(crate) mod sealed {
    pub trait Layout {}
    pub trait Fill {}
    pub trait Copy<L> {}
    pub trait Random {}
    pub trait Stored {}
}

pub trait CopyLayout: sealed::Layout + Copy + 'static {
    type Axes<'a>: AxisValues;
    /// # Safety
    /// Non-flat metadata contains exactly rank dimensions followed by rank
    /// source strides, remains live for the returned borrows, and each value
    /// fits usize on the executing target. The packet mode matches the entry:
    /// `Axes<2, 4>` is inline, `BoundAxes<2>` is external, and `()` is dense.
    unsafe fn with_axes(&self, len: usize, run: impl FnOnce([Self::Axes<'_>; 2]));
}
impl sealed::Layout for () {}
impl CopyLayout for () {
    type Axes<'a> = [usize; 1];
    #[inline(always)]
    unsafe fn with_axes(&self, len: usize, run: impl FnOnce([Self::Axes<'_>; 2])) {
        run([[len], [1]]);
    }
}
impl sealed::Layout for Axes<2, 4> {}
impl CopyLayout for Axes<2, 4> {
    type Axes<'a> = (usize, &'a [u32; 4]);
    #[inline(always)]
    unsafe fn with_axes(&self, _: usize, run: impl FnOnce([Self::Axes<'_>; 2])) {
        let planes = self.inline_planes();
        run([(self.rank(), &planes[0]), (self.rank(), &planes[1])]);
    }
}
impl sealed::Layout for BoundAxes<2> {}
impl CopyLayout for BoundAxes<2> {
    type Axes<'a> = MemoryAxes<'a, Global<u64>>;
    #[inline(always)]
    unsafe fn with_axes(&self, _: usize, run: impl FnOnce([Self::Axes<'_>; 2])) {
        let rank = self.rank();
        let dims = self.external_handle();
        let strides = dims.offset_elements(rank);
        run([MemoryAxes::new(&dims, rank), MemoryAxes::new(&strides, rank)]);
    }
}

/// The stored word is data, not an extent. In particular the upper half of
/// an F64 fill carries the sign and exponent. Keep the native word layout.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct FillValue<T>(pub T);

impl<T: FillKernel + ShaderArg> ShaderArg for FillValue<T>
where
    u64: CastImpl<T>,
{
    const BINDINGS: u32 = T::BINDINGS;

    #[inline(always)]
    unsafe fn decode<S: ShaderArgSource>(source: &S, byte: u32, binding: u32) -> Option<Self> {
        // SAFETY: the field covers a complete T. The sealed shader fill
        // words are U8/U16/U32/U64; only U64 spans both packet words.
        if size_of::<T>() == size_of::<u64>() {
            Some(Self(unsafe { decode_full_width_u64(source, byte) }.cast_into()))
        } else {
            unsafe { T::decode(source, byte, binding) }.map(Self)
        }
    }

    fn encode<K: ShaderArgSink + ?Sized>(&self, sink: &mut K, byte: u32) {
        self.0.encode(sink, byte);
    }
}

#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct FillArgs<T> {
    pub output: Global<T, ReadWrite>,
    pub len: u64,
    pub value: FillValue<T>,
}
impl<W> FillArgs<W> {
    /// Fill `len` values of `T` with `value`, as the word of its width.
    pub fn new<T: StoredWord<Word = W>>(output: *mut T, len: usize, value: T) -> Self {
        const { assert!(size_of::<T>() == size_of::<W>() && align_of::<T>() == align_of::<W>()) };
        Self {
            output: Global::new_mut(output.cast()),
            len: len as u64,
            // SAFETY: a `StoredWord` is a plain scalar, checked above to be as
            // wide as its word. That word is the scalar itself or an unsigned
            // integer, every bit pattern of which is a value.
            value: FillValue(unsafe { core::mem::transmute_copy(&value) }),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct CopyArgs<T, L = ()> {
    pub source: Global<T>,
    pub output: Global<T, ReadWrite>,
    pub len: u64,
    pub layout: L,
}
impl<T> CopyArgs<T> {
    pub const fn new(source: *const T, output: *mut T, len: usize) -> Self {
        Self {
            source: Global::new(source),
            output: Global::new_mut(output),
            len: len as u64,
            layout: (),
        }
    }
    pub fn with_strides(self, axes: *const u64, rank: usize) -> CopyArgs<T, BoundAxes<2>> {
        CopyArgs {
            source: self.source,
            output: self.output,
            len: self.len,
            layout: Axes::external(Global::new(axes), rank),
        }
    }
    /// Bind inline geometry to the inline-only copy entry.
    pub fn with_inline(self, layout: Axes<2, 4>) -> CopyArgs<T, Axes<2, 4>> {
        assert!(!layout.is_indirect());
        CopyArgs {
            source: self.source,
            output: self.output,
            len: self.len,
            layout,
        }
    }
}
impl<T> CopyArgs<T, BoundAxes<2>> {
    #[inline]
    pub fn with_metadata(mut self, axes: *const u64) -> Self {
        self.layout = self.layout.with_metadata(Global::new(axes));
        self
    }
}

pub enum BoundCopyArgs<T> {
    Flat(CopyArgs<T>),
    Inline32(CopyArgs<T, Axes<2, 4>>),
    Strided64(CopyArgs<T, BoundAxes<2>>),
}
impl<T> BoundCopyArgs<T> {
    pub fn len(&self) -> u64 {
        match self {
            Self::Flat(a) => a.len,
            Self::Inline32(a) => a.len,
            Self::Strided64(a) => a.len,
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn with_metadata(self, axes: *const u8) -> Self {
        match self {
            Self::Flat(args) => Self::Flat(args),
            Self::Inline32(args) => Self::Inline32(args),
            Self::Strided64(args) => Self::Strided64(args.with_metadata(axes.cast())),
        }
    }
}

/// A storage scalar as the unsigned words fill and copy move it by. Neither
/// reads a value's meaning, so the entries of one word serve every scalar of
/// its width.
pub trait Stored: MemoryValue + sealed::Stored {
    /// The scalar whose entries move this one: the word of its width, a byte
    /// for the three-byte U24, or itself where it has entries of its own.
    type Word: FillKernel + CopyKernel<()> + CopyKernel<Axes<2, 4>> + CopyKernel<BoundAxes<2>>;
    /// Words in one value.
    const WORDS: usize;
}

/// A scalar one word wide, which a fill stores by value.
pub trait StoredWord: Stored {}

/// A word with a fill entry.
pub trait FillKernel: MemoryValue + sealed::Fill {
    const KERNEL: Kernel<FillArgs<Self>>;
}

/// Output storage and distribution arithmetic are separate. BF16 uses F32.
pub trait RandomKernel: MemoryValue + sealed::Random {
    type Compute: Copy;
    const LANES: u64;
    const UNIFORM: Kernel<UniformArgs<Self, Self::Compute>>;
    const NORMAL: Kernel<NormalArgs<Self, Self::Compute>>;
}

/// A contiguous destination and an absolute sample range in one Philox stream.
/// Bounds are finite and min < max with a finite difference in C.
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct UniformArgs<T, C> {
    pub output: Global<T, ReadWrite>,
    pub len: u64,
    #[shader_arg(full_width)]
    pub seed: u64,
    #[shader_arg(full_width)]
    pub stream: u64,
    #[shader_arg(full_width)]
    pub offset: u64,
    pub min: C,
    pub max: C,
}
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct NormalArgs<T, C> {
    pub output: Global<T, ReadWrite>,
    pub len: u64,
    #[shader_arg(full_width)]
    pub seed: u64,
    #[shader_arg(full_width)]
    pub stream: u64,
    #[shader_arg(full_width)]
    pub offset: u64,
    pub mean: C,
    pub std: C,
}
impl<T: RandomKernel> UniformArgs<T, T::Compute> {
    pub fn kernel(&self) -> Kernel<Self> {
        T::UNIFORM
    }
}
impl<T: RandomKernel> NormalArgs<T, T::Compute> {
    pub fn kernel(&self) -> Kernel<Self> {
        T::NORMAL
    }
}
/// A word with a copy entry for the layout form `L`.
pub trait CopyKernel<L: CopyLayout = ()>: MemoryValue + sealed::Copy<L> {
    const KERNEL: Kernel<CopyArgs<Self, L>>;
}

impl<T: FillKernel> FillArgs<T> {
    pub fn kernel(&self) -> Kernel<Self> {
        T::KERNEL
    }
    pub fn kernel_params(&self) -> [*mut c_void; 1] {
        clumsy_compute::kernel_params(self)
    }
}
impl<T: CopyKernel<L>, L: CopyLayout> CopyArgs<T, L> {
    pub fn kernel(&self) -> Kernel<Self> {
        T::KERNEL
    }
    pub fn kernel_params(&self) -> [*mut c_void; 1] {
        clumsy_compute::kernel_params(self)
    }
}
impl<T> BoundCopyArgs<T>
where
    T: CopyKernel<()> + CopyKernel<Axes<2, 4>> + CopyKernel<BoundAxes<2>>,
{
    pub fn kernel_name(&self) -> &'static str {
        match self {
            Self::Flat(args) => args.kernel().name(),
            Self::Inline32(args) => args.kernel().name(),
            Self::Strided64(args) => args.kernel().name(),
        }
    }
    pub fn parameter_size(&self) -> usize {
        match self {
            Self::Flat(args) => args.kernel().parameter_size(),
            Self::Inline32(args) => args.kernel().parameter_size(),
            Self::Strided64(args) => args.kernel().parameter_size(),
        }
    }
    pub fn kernel_params(&self) -> [*mut c_void; 1] {
        match self {
            Self::Flat(args) => args.kernel_params(),
            Self::Inline32(args) => args.kernel_params(),
            Self::Strided64(args) => args.kernel_params(),
        }
    }
    #[cfg(clumsy_host)]
    /// # Safety
    /// Source, destination and optional metadata satisfy the selected copy
    /// entry's complete extent, lifetime, alignment and aliasing contract.
    pub unsafe fn dispatch(self) {
        match self {
            Self::Flat(args) => args.kernel().dispatch(args),
            Self::Inline32(args) => args.kernel().dispatch(args),
            Self::Strided64(args) => args.kernel().dispatch(args),
        }
    }
}
