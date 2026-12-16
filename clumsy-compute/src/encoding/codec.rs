//! Typed packets and launch policies for direct block encoders and decoders.
use crate::launch::LaunchContext;
use crate::{
    element::packet::Axes,
    encoding::{
        Block,
        Encode,
        IndexedDecode,
        traversal,
    },
    memory::{
        Global,
        Memory,
        MemoryValue,
        ReadWrite,
    },
};
use core::marker::PhantomData;

#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct EncodeArgs<X, B: Block> {
    pub source: Global<X>,
    pub parameters: Global<B::Parameter>,
    pub output: Global<B, ReadWrite>,
    pub status: Global<u32, ReadWrite>,
    pub blocks: u64,
}
/// The view of an encoded source that a decode reads: flat for consecutive
/// logical values, otherwise the view's dimensions and its strides in values.
pub type DecodeAxes = Axes<2>;

/// Dense `X` output of `len` logical values of encoded storage. `source` is
/// the start of that storage, so a format's header precedes its blocks there;
/// `origin` counts values from the first block.
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct DecodeArgs<X, B: Block> {
    pub source: Global<u8>,
    pub output: Global<X, ReadWrite>,
    pub len: u64,
    pub origin: u64,
    pub layout: DecodeAxes,
    pub block: PhantomData<B>,
}
impl<X, B: Block> DecodeArgs<X, B> {
    /// `len` consecutive values from logical value `origin`.
    pub fn new(source: *const u8, output: *mut X, origin: usize, len: usize) -> Self {
        Self {
            source: Global::new(source),
            output: Global::new_mut(output),
            len: len as u64,
            origin: origin as u64,
            layout: Axes::flat(),
            block: PhantomData,
        }
    }
    /// The same values under a view's `layout`, whose offsets add to `origin`.
    pub fn with_layout(mut self, layout: DecodeAxes) -> Self {
        self.layout = layout;
        self
    }
    /// Whether the decode takes whole blocks in storage order.
    fn whole_blocks(&self) -> bool
    where
        X: MemoryValue,
        B: IndexedDecode<X>,
    {
        let width = B::VALUES_PER_BLOCK as u64;
        self.layout.is_contiguous() && self.origin.is_multiple_of(width) && self.len.is_multiple_of(width)
    }
}

/// Independent capabilities: decode-only prepared formats need no fake
/// per-block encoder. The source type and format still select static kernels.
pub trait EncodeKernel<B: Block, Family>: MemoryValue {
    const ENCODE: clumsy_compute::TypedKernel<EncodeArgs<Self, B>>;
}
pub trait DecodeKernel<B: Block, Family>: MemoryValue {
    const DECODE: clumsy_compute::TypedKernel<DecodeArgs<Self, B>>;
}
/// One independent work item per physical block, not per input value.
pub fn encode_jobs<X, B: Block>(args: &EncodeArgs<X, B>) -> Result<u64, clumsy_compute::launch::LaunchError> {
    Ok(args.blocks)
}
pub fn encode_plan<X, B: Block>(
    args: &EncodeArgs<X, B>,
    _: &(),
    context: &LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    clumsy_compute::launch::LaunchPlan::linear(encode_jobs(args)?, 256, 4, context)
}
/// Metadata-only predicate: one job for each block of a run of whole blocks,
/// otherwise one for each decoded value. It never dereferences external axes.
pub fn decode_jobs<X: MemoryValue, B: IndexedDecode<X>>(
    args: &DecodeArgs<X, B>,
) -> Result<u64, clumsy_compute::launch::LaunchError> {
    Ok(if args.whole_blocks() {
        args.len / B::VALUES_PER_BLOCK as u64
    } else {
        args.len
    })
}
/// Metadata-only policy over the admitted jobs.
pub fn decode_plan<X: MemoryValue, B: IndexedDecode<X>>(
    args: &DecodeArgs<X, B>,
    _: &(),
    context: &LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    clumsy_compute::launch::LaunchPlan::linear(decode_jobs(args)?, 256, 4, context)
}

/// # Safety
/// The packet satisfies traversal::encode_blocks, including initialized atomic
/// status and complete disjoint regions. Fields fit the target address space.
#[inline(always)]
pub unsafe fn encode<X: MemoryValue, B: Encode<X>>(args: &impl EncodeArgsView<X, B>) {
    unsafe {
        traversal::encode_blocks::<B, X>(
            &args.source(),
            &args.parameters(),
            &args.output(),
            args.blocks() as usize,
            &args.status(),
        );
    }
}
/// # Safety
/// `source` is aligned for `B` and `B::Parameter` and holds the format's
/// initialized header, then initialized, readable blocks of `B` through the
/// block of every logical value the packet selects: `origin` plus an index
/// below `len` for a flat layout, otherwise `origin` plus the offset the
/// layout gives that index. Each such value index fits the target's `usize`.
/// A layout that is not flat describes `len` elements with positive
/// dimensions, and its external words are readable. `output` covers `len`
/// writable `X`s disjoint from the source. A `len` of zero reads and writes
/// nothing. See Decode.
#[inline(always)]
pub unsafe fn decode<X: MemoryValue, B: IndexedDecode<X>>(args: &impl DecodeArgsView<X, B>) {
    let len = args.len() as usize;
    let origin = args.origin() as usize;
    let layout = args.layout();
    let source = args.source().offset_elements(B::HEADER_BYTES).cast::<B>();
    let parameters = args.source().cast::<B::Parameter>();
    if layout.is_contiguous() && origin.is_multiple_of(B::VALUES_PER_BLOCK) && len.is_multiple_of(B::VALUES_PER_BLOCK) {
        unsafe {
            traversal::decode_blocks_from::<B, X>(
                &source,
                &parameters,
                &args.output(),
                origin / B::VALUES_PER_BLOCK,
                len / B::VALUES_PER_BLOCK,
            );
        }
    } else {
        unsafe {
            traversal::decode_indexed::<B, X>(&source, &parameters, &args.output(), len, |index| {
                let [offset] = layout.offsets::<1>(index, len);
                origin + offset
            });
        }
    }
}

#[doc(hidden)]
pub use clumsy_compute_macros::__register_block_codecs;
