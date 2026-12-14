//! Shared block traversal over physical Memory. No Tensor, allocation or backend
//! selection. Decoded values never masquerade as a raw pointer or writable scalar.
use super::{
    Block,
    BlockError,
    Decode,
    Encode,
    IndexedDecode,
};
use crate::{
    Contiguous,
    KernelStatus,
    RawTensor,
    memory::{
        Memory,
        MemoryValue,
        Writable,
    },
};
use core::{
    marker::PhantomData,
    mem::size_of,
};

/// Checked canonical byte extent, including a format's fixed byte header.
/// The caller initializes parameters separately; encoding below writes payload only.
pub fn encoded_bytes<B: Decode<X>, X: MemoryValue>(values: usize) -> Result<usize, BlockError> {
    super::validate_layout::<B>()?;
    let (block, header) = (size_of::<B>(), B::HEADER_BYTES);
    if B::ITEMS == 0 || !values.is_multiple_of(B::ITEMS) {
        return Err(BlockError::Length);
    }
    (values / B::ITEMS)
        .checked_mul(block)
        .and_then(|n| n.checked_add(header))
        .filter(|n| *n <= isize::MAX as usize)
        .ok_or(BlockError::Overflow)
}

/// A value-producing interpretation of physical blocks. Offset units for read()
/// are logical X values; the underlying `Memory<B>` still advances by stored blocks.
/// This is not `Memory<X>`: there is no pointer to a nonexistent decoded array.
pub struct Decoded<B: Block, X: MemoryValue, M: Memory<B>, P: Memory<B::Parameter>> {
    source: M,
    parameters: P,
    view: PhantomData<fn() -> (B, X)>,
}
impl<B: IndexedDecode<X>, X: MemoryValue, M: Memory<B>, P: Memory<B::Parameter>> Decoded<B, X, M, P> {
    pub const fn new(source: M, parameters: P) -> Self {
        Self {
            source,
            parameters,
            view: PhantomData,
        }
    }
    /// Select another decoder over the same stored blocks, without accessing them.
    pub fn as_type<Y: MemoryValue>(&self) -> Decoded<B, Y, M, P>
    where
        B: IndexedDecode<Y>,
    {
        Decoded::new(self.source, self.parameters)
    }
    /// # Safety
    /// index addresses a valid logical X in initialized blocks. Source/parameters
    /// satisfy [`IndexedDecode::prepare_group_at`]'s backing requirements.
    #[inline(always)]
    pub unsafe fn read(&self, index: usize) -> X {
        const {
            assert!(B::VALUES_PER_BLOCK > 0);
        }
        let block = index / B::VALUES_PER_BLOCK;
        let group = (index % B::VALUES_PER_BLOCK) / B::GROUP_ITEMS;
        unsafe {
            let prepared = B::prepare_group_at(&self.source, &self.parameters, block, group);
            B::read_indexed(&self.source, &self.parameters, &prepared, index)
        }
    }
    /// Decode one physical block directly into caller-owned working memory.
    /// # Safety
    /// [`IndexedDecode::decode_block_at`]'s backing requirements apply. `output`
    /// covers `B::VALUES_PER_BLOCK` writable `X`s disjoint from the source and parameters.
    #[inline(always)]
    pub unsafe fn block_into(
        &self,
        block: usize,
        output: &impl Memory<X, Access: Writable>,
        mut op: impl FnMut(X) -> X,
    ) {
        unsafe {
            B::decode_block_at(&self.source, &self.parameters, block, |index, value| {
                output.set(index, op(value))
            });
        }
    }
}

/// Decode accumulated codec bits: NonFinite takes precedence over Scale, and
/// any other nonzero word is `EncoderStatus` carrying the raw bits. The shared
/// status protocol owns publication and success.
pub fn status_error(status: KernelStatus<u32>) -> Option<BlockError> {
    let status = status.raw();
    if status & 1 != 0 {
        Some(BlockError::NonFinite)
    } else if status & 2 != 0 {
        Some(BlockError::Scale)
    } else if status != 0 {
        Some(BlockError::EncoderStatus(status))
    } else {
        None
    }
}

/// Encode contiguous logical input to contiguous payload blocks. CPU and GPU
/// use the existing grid-stride worker traversal, with one writer per block.
/// # Safety
/// Source covers blocks*B::ITEMS initialized Xs; output covers blocks writable Bs;
/// parameters satisfy `Encode<X>`. Regions are disjoint. All extents and final
/// worker increments fit usize/isize. status is an initialized aligned writable
/// atomic U32. No output is published if any worker reports failure; generic
/// encoders may partially write their own block on error. No header is written.
#[inline(always)]
pub unsafe fn encode_blocks<B: Encode<X>, X: MemoryValue>(
    source: &impl Memory<X>,
    parameters: &impl Memory<B::Parameter>,
    output: &impl Memory<B, Access: Writable>,
    blocks: usize,
    status: &impl Memory<u32, Access: Writable>,
) {
    const {
        assert!(B::ITEMS > 0);
    }
    crate::raw_tensor::mapping::linear(
        blocks,
        #[inline(always)]
        |block| {
            if let Err(error) = unsafe {
                B::encode_into(
                    parameters,
                    &source.offset_elements(block * B::ITEMS),
                    &output.offset_elements(block),
                )
            } {
                let code = match error {
                    BlockError::NonFinite => 1,
                    BlockError::Scale => 2,
                    _ => 4,
                };
                unsafe {
                    KernelStatus::from_raw(code).accumulate(status);
                }
            }
        },
    );
}

/// Contiguous decode prepares each group of a block and writes directly to
/// the caller's dense storage without a whole-tensor temporary.
/// # Safety
/// Source/parameters satisfy `IndexedDecode<X>`; output covers `blocks * B::VALUES_PER_BLOCK` disjoint `X`s.
/// All bounds and worker increments fit the address space. See encode_blocks.
#[inline(always)]
pub unsafe fn decode_blocks<B: IndexedDecode<X>, X: MemoryValue>(
    source: &impl Memory<B>,
    parameters: &impl Memory<B::Parameter>,
    output: &impl Memory<X, Access: Writable>,
    blocks: usize,
) {
    decode_blocks_from::<B, X>(source, parameters, output, 0, blocks)
}

/// Decode a contiguous range while retaining the original parameter coordinates.
/// # Safety
/// decode_blocks' contract, with first_block + blocks inside the source backing.
#[inline(always)]
pub unsafe fn decode_blocks_from<B: IndexedDecode<X>, X: MemoryValue>(
    source: &impl Memory<B>,
    parameters: &impl Memory<B::Parameter>,
    output: &impl Memory<X, Access: Writable>,
    first_block: usize,
    blocks: usize,
) {
    const {
        assert!(B::VALUES_PER_BLOCK > 0);
    }
    let decoded = Decoded::<B, X, _, _>::new(*source, *parameters);
    crate::raw_tensor::mapping::linear(
        blocks,
        #[inline(always)]
        |block| unsafe {
            decoded.block_into(
                first_block + block,
                &output.offset_elements(block * B::VALUES_PER_BLOCK),
                |x| x,
            );
        },
    );
}

/// Decode a logical strided/sliced input into a dense RawTensor output. The
/// caller supplies the same layout-to-logical-index mapping used by its views.
/// # Safety
/// Each source_index addresses an initialized readable logical X; output covers
/// count disjoint writable Xs. Source/parameters remain valid through execution.
/// The mapping permits independent workers; no callback mutates shared state.
#[inline(always)]
pub unsafe fn decode_indexed<B: IndexedDecode<X>, X: MemoryValue>(
    source: &impl Memory<B>,
    parameters: &impl Memory<B::Parameter>,
    output: &impl Memory<X, Access: Writable>,
    count: usize,
    source_index: impl Fn(usize) -> usize,
) {
    let decoded = Decoded::<B, X, _, _>::new(*source, *parameters);
    unsafe {
        RawTensor::new(*output, Contiguous::new(count)).generate(
            #[inline(always)]
            |i| decoded.read(source_index(i)),
        );
    }
}
