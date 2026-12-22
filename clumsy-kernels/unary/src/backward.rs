//! Shared first-order unary VJP. Three saved inputs, one dense gradient target.
use crate::unary::UnaryKernel;
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchError,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::{
    BF16,
    Cast,
    CastImpl,
    Contiguous,
    RawTensor,
    TypedKernel,
    element::packet::Axes,
    memory::{
        Global,
        Memory,
        MemoryValue,
        ReadWrite,
    },
    ops::UnaryBackward,
    shader_arg::{
        ShaderArg,
        ShaderArgSink,
        ShaderArgSource,
    },
};

#[cfg(all(feature = "alloc", clumsy_host))]
mod prepare;
#[cfg(all(feature = "alloc", clumsy_host))]
pub use prepare::{
    PrepareError,
    Prepared,
};

/// Slot state, not a test of its numerical contents. Overwrite never reads the
/// destination; Add requires initialized values and fuses accumulation.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WriteMode {
    Overwrite,
    Add,
}

impl ShaderArg for WriteMode {
    const BINDINGS: u32 = 0;

    #[inline(always)]
    unsafe fn decode<S: ShaderArgSource>(source: &S, byte: u32, binding: u32) -> Option<Self> {
        // The entire repr(u32) discriminant is significant, including its high bytes.
        match unsafe { <u32 as ShaderArg>::decode(source, byte, binding) }? {
            0 => Some(Self::Overwrite),
            1 => Some(Self::Add),
            _ => None,
        }
    }

    #[inline(always)]
    fn encode<K: ShaderArgSink + ?Sized>(&self, sink: &mut K, byte: u32) {
        (*self as u32).encode(sink, byte);
    }
}

/// Handles include logical origins. Flat axes describe dense inputs; external
/// axes contain rank dimensions followed by input/output/gradient strides.
/// The shader form accepts flat axes only; external metadata has no shader binding
/// and makes packet decoding fail before execution.
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct BackwardArgs<T, P = (), G = T> {
    pub input: Global<T>,
    pub output: Global<T>,
    pub gradient: Global<G>,
    pub destination: Global<G, ReadWrite>,
    pub axes: Axes<4, 0>,
    pub len: u64,
    pub parameter: P,
    pub mode: WriteMode,
}
impl<T, P: Copy, G> Copy for BackwardArgs<T, P, G> {}
impl<T, P: Copy, G> Clone for BackwardArgs<T, P, G> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T, P, G> BackwardArgs<T, P, G> {
    pub fn with_metadata(mut self, axes: *const u64) -> Self {
        self.axes = self.axes.with_metadata(Global::new(axes));
        self
    }
}
// Retain UnaryKernel's parameter and codec instead of a second operation table.
pub trait BackwardKernel<T, G = T>: UnaryKernel<T> {
    const BACKWARD: TypedKernel<BackwardArgs<T, Self::Parameter, G>>;
}

#[clumsy_compute::kernel(plan)]
pub fn plan<T, P, G>(args: &BackwardArgs<T, P, G>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::linear(args.len, 128, 4, context)
}

/// The shader has only the four value bindings. Native plans also accept external axes.
#[clumsy_compute::kernel(plan)]
pub(crate) fn admit<T, P, G>(args: &BackwardArgs<T, P, G>) -> Result<u64, LaunchError> {
    if !args.axes.is_contiguous() {
        return Err(LaunchError::InvalidWork("unary backward shader requires flat axes"));
    }
    Ok(args.len)
}

/// Evaluate the supplied saved output/configuration directly, without running
/// the forward operation again.
/// # Safety
/// len/rank and every address/stride product fit usize/isize. Nonempty metadata
/// has positive dimensions with product len and 4*rank initialized u64 words.
/// All selected input/output/gradient values are readable and naturally aligned.
/// Destination owns len writable T values, disjoint from all inputs/metadata;
/// Add also requires initialized destination values. Read inputs may overlap.
/// One CPU caller per share or one-dimensional GPU grid-stride workers execute independent jobs.
/// Empty work touches no payload or metadata. No cooperative launch is required.
#[inline(always)]
pub unsafe fn map<T, P: Copy>(
    op: &impl UnaryBackward<T, Output = T, InputGrad = T, OutputGrad = T>,
    args: &impl BackwardArgsView<T, P>,
) where
    T: MemoryValue + core::ops::Add<Output = T>,
{
    op.unswitch(
        #[inline(always)]
        |op| map_values(&|x, y, g| op.backward(x, y, g), args),
    );
}
/// BF16 saved values widen at load; F32 derivative math rounds only at the
/// declared gradient boundary. The actual saved output is never recomputed.
/// # Safety
/// Same layout/lifetime contract as `map`, with G gradient/destination storage.
#[inline(always)]
pub unsafe fn map_bf16<G, P: Copy>(
    op: &impl UnaryBackward<f32, Output = f32, InputGrad = f32, OutputGrad = f32>,
    args: &impl BackwardArgsView<BF16, P, G>,
) where
    G: MemoryValue + core::ops::Add<Output = G> + CastImpl<f32>,
    f32: CastImpl<G>,
{
    op.unswitch(
        #[inline(always)]
        |op| {
            map_values(
                &|x: BF16, y: BF16, g: G| op.backward(x.to_f32(), y.to_f32(), g.conv()).conv(),
                args,
            )
        },
    );
}
/// Use the narrow operation's configured derivative and adapt only the gradient storage.
/// # Safety
/// Same layout and lifetime contract as `map_bf16`.
#[inline(always)]
pub unsafe fn map_narrow<T: MemoryValue, G, P: Copy>(
    op: &impl UnaryBackward<T, Output = T, InputGrad = f32, OutputGrad = f32>,
    args: &impl BackwardArgsView<T, P, G>,
) where
    G: MemoryValue + core::ops::Add<Output = G> + CastImpl<f32>,
    f32: CastImpl<G>,
{
    op.unswitch(
        #[inline(always)]
        |op| map_values(&|x, y, g: G| op.backward(x, y, g.conv()).conv(), args),
    );
}
#[inline(always)]
unsafe fn map_values<T, G, P: Copy>(backward: &impl Fn(T, T, G) -> G, args: &impl BackwardArgsView<T, P, G>)
where
    T: MemoryValue,
    G: MemoryValue + core::ops::Add<Output = G>,
{
    if args.len() == 0 {
        return;
    }
    match args.mode() {
        WriteMode::Overwrite => traverse::<false, T, G, P>(backward, args),
        WriteMode::Add => traverse::<true, T, G, P>(backward, args),
    }
}
#[inline(always)]
unsafe fn traverse<const ADD: bool, T, G, P: Copy>(
    backward: &impl Fn(T, T, G) -> G,
    args: &impl BackwardArgsView<T, P, G>,
) where
    T: MemoryValue,
    G: MemoryValue + core::ops::Add<Output = G>,
{
    let destination = RawTensor::new(args.destination(), Contiguous::new(args.len() as usize));
    let axes = args.axes();
    destination.generate(
        #[inline(always)]
        |index| {
            let [x, y, g] = axes.offsets::<3>(index, args.len() as usize);
            let value = backward(args.input().get(x), args.output().get(y), args.gradient().get(g));
            if ADD {
                args.destination().get(index) + value
            } else {
                value
            }
        },
    );
}
