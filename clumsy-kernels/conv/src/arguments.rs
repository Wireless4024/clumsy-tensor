use clumsy_compute::memory::{
    Global,
    MemoryValue,
    ReadWrite,
};

/// All pointers include their logical start offset. Source/weight strides count
/// elements; output is dense NCL and disjoint. Scalar extents are validated by
/// PreparedConv1d; raw callers retain the same obligations and native owners.
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct Conv1dArgs<T> {
    pub source: Global<T>,
    pub weight: Global<T>,
    pub output: Global<T, ReadWrite>,
    pub len: u64,
    pub input_length: u64,
    pub output_length: u64,
    pub input_channels_per_group: u64,
    pub output_channels: u64,
    pub output_channels_per_group: u64,
    pub kernel_length: u64,
    pub stride: u64,
    pub dilation: u64,
    pub padding_left: u64,
    pub source_strides: [u64; 3],
    pub weight_strides: [u64; 3],
}

/// Dense NCHW output, arbitrary checked NCHW/OIHW input strides. All pointers
/// include their logical start offset. Spatial arrays use height then width;
/// padding_before is top then left. PreparedConv2d validates scalar extents.
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct Conv2dArgs<T> {
    pub source: Global<T>,
    pub weight: Global<T>,
    pub output: Global<T, ReadWrite>,
    pub len: u64,
    pub input_size: [u64; 2],
    pub output_size: [u64; 2],
    pub input_channels_per_group: u64,
    pub output_channels: u64,
    pub output_channels_per_group: u64,
    pub kernel_size: [u64; 2],
    pub stride: [u64; 2],
    pub dilation: [u64; 2],
    pub padding_before: [u64; 2],
    pub source_strides: [u64; 4],
    pub weight_strides: [u64; 4],
}

/// NCL source/output and IOK weights. Unlike Conv1dArgs, the first weight axis
/// is the absolute input channel; the second is the group's output channel.
/// Origins are applied by callers. Output length includes output_padding and
/// both cropping sides; padding_left shifts output coordinates into that domain.
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct ConvTranspose1dArgs<T> {
    pub source: Global<T>,
    pub weight: Global<T>,
    pub output: Global<T, ReadWrite>,
    pub len: u64,
    pub input_length: u64,
    pub output_length: u64,
    pub input_channels_per_group: u64,
    pub output_channels: u64,
    pub output_channels_per_group: u64,
    pub kernel_length: u64,
    pub stride: u64,
    pub dilation: u64,
    pub padding_left: u64,
    pub source_strides: [u64; 3],
    pub weight_strides: [u64; 3],
}

/// Products and ordered accumulation use the stored floating dtype, except
/// F16/BF16 widen to F32 and round once at output. Integers wrap at their width.
/// Fast pointwise workers may partition/reassociate floating sums; the BF16
/// matrix worker keeps BF16 operands and F32 accumulators until its final store.
pub trait ConvValue: MemoryValue {
    /// Whether this storage type supplies the BF16 pointwise matrix worker.
    const POINTWISE_MATRIX: bool = false;
    type Accumulator: Copy;
    fn zero() -> Self::Accumulator;
    fn accumulate(sum: Self::Accumulator, x: Self, w: Self) -> Self::Accumulator;
    fn combine(a: Self::Accumulator, b: Self::Accumulator) -> Self::Accumulator;
    fn finish(sum: Self::Accumulator) -> Self;
    /// Try the cooperative pointwise path. Wide accumulators cannot be shuffled.
    /// # Safety
    /// The view and launch must satisfy the ordinary convolution contract.
    #[cfg(not(clumsy_spirv))]
    unsafe fn pointwise(_args: &impl Conv2dArgsView<Self>) -> bool {
        false
    }
    /// # Safety
    /// POINTWISE_MATRIX is true, and the view satisfies the selected pointwise
    /// matrix layout, complete-subgroup launch and shared-memory contract.
    #[cfg(not(clumsy_spirv))]
    unsafe fn pointwise_matrix(_args: &impl Conv2dArgsView<Self>) {
        unreachable!("this convolution dtype has no matrix worker");
    }
}
macro_rules! cooperative {
    () => {
        #[cfg(not(clumsy_spirv))]
        #[inline(always)]
        unsafe fn pointwise(args: &impl Conv2dArgsView<Self>) -> bool {
            crate::pointwise::dispatch(args)
        }
    };
}
macro_rules! integers {($($ty:ty),+) => {$(impl ConvValue for $ty {
    cooperative!();
    type Accumulator=Self;
    #[inline(always)] fn zero()->Self {0}
    #[inline(always)] fn accumulate(sum:Self,x:Self,w:Self)->Self {sum.wrapping_add(x.wrapping_mul(w))}
    #[inline(always)] fn combine(a:Self,b:Self)->Self {a.wrapping_add(b)}
    #[inline(always)] fn finish(sum:Self)->Self {sum}
})+};}
integers!(u8, u16, u32, i64);
macro_rules! floats {($($ty:ty),+) => {$(impl ConvValue for $ty {
    cooperative!();
    type Accumulator=Self;
    #[inline(always)] fn zero()->Self {0.}
    #[inline(always)] fn accumulate(sum:Self,x:Self,w:Self)->Self {sum+x*w}
    #[inline(always)] fn combine(a:Self,b:Self)->Self {a+b}
    #[inline(always)] fn finish(sum:Self)->Self {sum}
})+};}
floats!(f32, f64);
#[cfg(clumsy_host)]
impl<const N: usize> ConvValue for clumsy_compute::BigDecimal<N> {
    type Accumulator = Self;
    fn zero() -> Self {
        Self::ZERO
    }
    fn accumulate(sum: Self, x: Self, w: Self) -> Self {
        sum + x * w
    }
    fn combine(a: Self, b: Self) -> Self {
        a + b
    }
    fn finish(sum: Self) -> Self {
        sum
    }
}
macro_rules! narrow {($($ty:ty),+) => {$(impl ConvValue for $ty {
    cooperative!();
    type Accumulator=f32;
    #[inline(always)] fn zero()->f32 {0.}
    #[inline(always)] fn accumulate(sum:f32,x:Self,w:Self)->f32 {sum+x.to_f32()*w.to_f32()}
    #[inline(always)] fn combine(a:f32,b:f32)->f32 {a+b}
    #[inline(always)] fn finish(sum:f32)->Self {Self::from_f32(sum)}
})+};}
narrow!(clumsy_compute::F16);
impl ConvValue for clumsy_compute::BF16 {
    cooperative!();
    const POINTWISE_MATRIX: bool = true;
    type Accumulator = f32;
    #[inline(always)]
    fn zero() -> f32 {
        0.
    }
    #[inline(always)]
    fn accumulate(sum: f32, x: Self, w: Self) -> f32 {
        sum + x.to_f32() * w.to_f32()
    }
    #[inline(always)]
    fn combine(a: f32, b: f32) -> f32 {
        a + b
    }
    #[inline(always)]
    fn finish(sum: f32) -> Self {
        Self::from_f32(sum)
    }
    #[cfg(not(clumsy_spirv))]
    #[inline(always)]
    unsafe fn pointwise_matrix(args: &impl Conv2dArgsView<Self>) {
        crate::pointwise::matrix(args);
    }
}

/// NCHW output and IOHW weights. Starts are included in pointers, strides are
/// in elements; resolved extents satisfy PreparedConvTranspose2d's contract.
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct ConvTranspose2dArgs<T> {
    pub source: Global<T>,
    pub weight: Global<T>,
    pub output: Global<T, ReadWrite>,
    pub len: u64,
    pub input_size: [u64; 2],
    pub output_size: [u64; 2],
    pub input_channels_per_group: u64,
    pub output_channels: u64,
    pub output_channels_per_group: u64,
    pub kernel_size: [u64; 2],
    pub stride: [u64; 2],
    pub dilation: [u64; 2],
    pub padding_before: [u64; 2],
    pub source_strides: [u64; 4],
    pub weight_strides: [u64; 4],
}
