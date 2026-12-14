//! Stored blocks, independent of GPU workgroups and SIMD instruction width.
//! The direct kernels use [`codec::encode`] to encode whole blocks via
//! [`Encode::encode_into`], and [`codec::decode`] to traverse them with [`Decoded`].
//! A decoded view reads working values without allocating an expanded array:
//!
//! ```
//! use clumsy_compute::{encoding::{Decoded, Encode, Q8_0, empty}, memory::Global};
//!
//! let values = [127.0f32; 32];
//! let mut block = Q8_0::default();
//! // One complete block, disjoint from the input. Q8_0 has no external header.
//! unsafe { Q8_0::encode_into(&empty(), &Global::from(&values), &Global::new_mut(&raw mut block))? };
//! let decoded = Decoded::<Q8_0, f32, _, _>::new(Global::new(&block), empty());
//! assert_eq!(unsafe { decoded.read(31) }, 127.0);
//! # Ok::<(), clumsy_compute::encoding::BlockError>(())
//! ```
use crate::memory::{
    Global,
    Memory,
    MemoryValue,
    ReadWrite,
    Writable,
};
use core::{
    marker::PhantomData,
    mem::{
        align_of,
        size_of,
    },
    ops::Range,
};

pub mod codec;
mod dense;
pub use dense::DenseBlock;
pub mod ggml;
pub mod turboquant;
pub use ggml::{
    IQ1_M,
    IQ1_S,
    IQ2_S,
    IQ2_XS,
    IQ2_XXS,
    IQ3_S,
    IQ3_XXS,
    IQ4_XS,
    Q2_K,
    Q4_K,
    Q5_K,
    Q6_K,
    Q8_0,
};
mod q8;
#[allow(
    dead_code,
    reason = "private scalar S8 codecs have no archive or Tensor registration"
)]
mod scalar;
pub use scalar::QuantizationStrategy;
mod fp8;
pub use fp8::{
    BlockScaledF8E4M3FN,
    FP8_GRID_HEADER_BYTES,
    Fp8BlockHeader,
    Fp8BlockLayout,
    Fp8Grid,
    Fp8Header,
    ScaledF8E4M3FN,
    ScaledF8E5M2,
    ScaledFp8,
};
pub use fp8::{
    E5M2Source,
    FP8_TRANSCODE_CHUNK,
    e5m2_absmax,
    e5m2_to_e4,
    encode_grid,
};
mod format;
pub use format::{
    FormatDescriptor,
    QuantizedBlock,
    QuantizedFormat,
};
pub mod traversal;
pub use traversal::Decoded;

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum BlockError {
    #[error("invalid block or fixed-header size")]
    HeaderSize,
    #[error("header memory does not establish Parameter alignment")]
    HeaderAlignment,
    #[error("payload base or fragment offset does not meet the format's alignment")]
    PayloadAlignment,
    #[error("storage length or value count does not match the block layout")]
    Length,
    #[error("{format} requires a multiple of {block} weights per row; got {row}")]
    RowLength {
        format: &'static str,
        block: usize,
        row: usize,
    },
    #[error("block storage extent exceeds the addressable range")]
    Overflow,
    #[error("block slice index or range is out of bounds")]
    Index,
    #[error("block encoding requires finite input values")]
    NonFinite,
    #[error("quantized scale or reciprocal is outside the supported finite range")]
    Scale,
    #[error("encoded blocks require a little-endian host")]
    UnsupportedEndianness,
    #[error("encoded header does not match the declared block layout")]
    HeaderMismatch,
    #[error("encoded payload padding must be zero")]
    NonZeroPadding,
    #[error("this operation does not support the supplied block layout")]
    UnsupportedLayout,
    #[error("block encoder reported status {0:#x}")]
    EncoderStatus(u32),
}

/// Static physical representation. HEADER_BYTES reserves one fixed byte prefix,
/// including padding; Parameter describes its contents. Headers are never
/// runtime-sized. Variable-sized auxiliary data requires a separate owner.
/// No Copy, Scalar, MemoryValue or whole-object transfer is implied.
/// A parameter schema intended for serialized bytes must specify its field layout.
pub trait Block: Sized {
    type Parameter;
    const HEADER_BYTES: usize;

    /// Borrow a native value as a non-owning memory cursor. Its later IO is unsafe:
    /// keep this value and any parameter backing alive and unchanged while read.
    #[inline(always)]
    fn with_parameter<P: Memory<Self::Parameter>>(&self, parameters: P) -> BlockRef<Self, Global<Self>, P> {
        BlockRef::new(Global::new(core::ptr::from_ref(self)), parameters)
    }
    #[inline(always)]
    fn as_block(&self) -> BlockRef<Self, Global<Self>, Global<(), ReadWrite>>
    where
        Self: Block<Parameter = ()>,
    {
        self.with_parameter(empty())
    }
    /// Return the same representation using explicit caller-owned workspace.
    ///
    /// ```compile_fail
    /// use clumsy_compute::{Block, F16, encoding::{Q8_0, empty}, memory::Global};
    /// let mut wrong = [0.0f32; 32]; // An F16 map requires F16 scratch.
    /// let _ = unsafe { Q8_0::default().map_with::<F16>(&empty(), &Global::new_mut(&raw mut wrong), |x| x) };
    /// ```
    /// ```compile_fail
    /// use clumsy_compute::{Block, F16, encoding::{Q8_0, empty}, memory::Global};
    /// let scratch = [F16::ZERO; 32]; // A read-only workspace cannot be used for mapping.
    /// let _ = unsafe { Q8_0::default().map_with::<F16>(&empty(), &Global::new(&scratch), |x| x) };
    /// ```
    ///
    /// # Safety
    /// Parameters and scratch meet Encode's contracts. Scratch is disjoint from
    /// self/parameters; self stays alive. No temporary heap or device allocation.
    #[inline(always)]
    unsafe fn map_with<X: MemoryValue>(
        &self,
        parameters: &impl Memory<Self::Parameter>,
        scratch: &impl Memory<<Self as Encode<X>>::Scratch, Access = ReadWrite>,
        operation: impl FnMut(X) -> X,
    ) -> Result<Self, BlockError>
    where
        Self: Encode<X> + Copy,
    {
        let mut output = *self;
        unsafe {
            Self::map_memory(
                &Global::new(core::ptr::from_ref(self)),
                parameters,
                scratch,
                &Global::new_mut(core::ptr::from_mut(&mut output)),
                operation,
            )?;
        }
        Ok(output)
    }
}

/// Shared geometry check for storage, traversal and the format catalogue.
pub(crate) fn validate_layout<B: Block>() -> Result<(), BlockError> {
    if size_of::<B>() == 0 || size_of::<B::Parameter>() > B::HEADER_BYTES {
        return Err(BlockError::HeaderSize);
    }
    if !B::HEADER_BYTES.is_multiple_of(align_of::<B>()) {
        return Err(BlockError::PayloadAlignment);
    }
    Ok(())
}

/// One explicitly supported working-value view. `ITEMS` counts `X` values, not bytes:
/// a packed SIMD block may expose either pairs or individual logical scalars.
///
/// A *group* is a run of working values that share prepared state
/// (for example, one quantization scale). Its size is independent of IO width.
/// Implement [`prepare_group`](Self::prepare_group) and [`read_memory`](Self::read_memory).
/// Override [`decode_group`](Self::decode_group) for packed reads; inherit
/// [`decode`](Self::decode) to prepare and visit each group in order.
pub trait Decode<X: MemoryValue>: Block {
    /// State for one group of one payload, not for the whole block.
    type Prepared = ();
    const ITEMS: usize;

    /// Working values per group. Defaults to one group covering the block;
    /// must be nonzero for a nonempty block.
    const GROUP_ITEMS: usize = Self::ITEMS;
    /// Number of groups covering the block, including a possibly short final group.
    const GROUPS: usize = if Self::ITEMS == 0 {
        0
    } else {
        Self::ITEMS.div_ceil(Self::GROUP_ITEMS)
    };

    /// # Safety
    /// `index < ITEMS` and `prepared` comes from `prepare_group` for
    /// `index / GROUP_ITEMS` on this same, unchanged payload and parameters.
    /// All `Memory` extent, alignment, lifetime and race rules apply.
    unsafe fn read_memory(
        source: &impl Memory<Self>,
        parameters: &impl Memory<Self::Parameter>,
        prepared: &Self::Prepared,
        index: usize,
    ) -> X;

    /// Prepare the state shared by the working values of `group`.
    /// # Safety
    /// `group < GROUPS`; `source` covers one initialized valid payload and
    /// `parameters` its valid schema. All `Memory` IO requirements apply.
    unsafe fn prepare_group(
        source: &impl Memory<Self>,
        parameters: &impl Memory<Self::Parameter>,
        group: usize,
    ) -> Self::Prepared;

    /// Visit one group in order. With `LOCAL_INDEX = true`, callback indices start at
    /// zero within the group; with `false`, they start at `group * GROUP_ITEMS` within
    /// the block. `read_memory` always receives the block-relative index.
    /// # Safety
    /// Pass state prepared for this `group` on the same source and parameters.
    /// `prepare_group`'s requirements apply; keep the backing unchanged during callbacks.
    #[inline(always)]
    unsafe fn decode_group<O: FnMut(usize, X), const LOCAL_INDEX: bool>(
        source: &impl Memory<Self>,
        parameters: &impl Memory<Self::Parameter>,
        prepared: &Self::Prepared,
        group: usize,
        mut operation: O,
    ) {
        let first = group * Self::GROUP_ITEMS;
        for (local_index, block_index) in (first..Self::ITEMS).take(Self::GROUP_ITEMS).enumerate() {
            let idx = if LOCAL_INDEX { local_index } else { block_index };
            operation(idx, unsafe {
                Self::read_memory(source, parameters, prepared, block_index)
            });
        }
    }

    /// Visit the whole block, calling `operation(block_index, value)` once per value in order.
    /// The default prepares each group once, just before visiting it.
    /// # Safety
    /// Source and parameters must satisfy `prepare_group` and remain valid and unchanged
    /// throughout decoding, including during callbacks.
    #[inline(always)]
    unsafe fn decode(
        source: &impl Memory<Self>,
        parameters: &impl Memory<Self::Parameter>,
        mut operation: impl FnMut(usize, X),
    ) {
        #[rustc_unroll(never)]
        for group in 0..Self::GROUPS {
            let prepared = unsafe { Self::prepare_group(source, parameters, group) };
            unsafe {
                Self::decode_group::<_, false>(
                    source,
                    parameters,
                    &prepared,
                    group,
                    #[inline(always)]
                    |index, value| {
                        operation(index, value);
                    },
                );
            }
        }
    }
}

/// Decode a block using the original payload and parameter origins. Runtime scale
/// grids need these coordinates even when visiting a single group. Every [`Decode`]
/// already has an indexed adapter; implement this trait directly only for codecs
/// that need the allocation origin.
///
/// Implement [`prepare_group_at`](Self::prepare_group_at) and [`read_indexed`](Self::read_indexed).
/// Group geometry follows [`Decode`]; override [`decode_group_at`](Self::decode_group_at)
/// for packed reads and inherit [`decode_block_at`](Self::decode_block_at).
pub trait IndexedDecode<X: MemoryValue>: Block {
    /// State for one group at its original block coordinates.
    type Prepared = ();
    const VALUES_PER_BLOCK: usize;
    /// Working values per group; must be nonzero for a nonempty block.
    const GROUP_ITEMS: usize = Self::VALUES_PER_BLOCK;
    /// Number of groups covering the block, including a possibly short final group.
    const GROUPS: usize = if Self::VALUES_PER_BLOCK == 0 {
        0
    } else {
        Self::VALUES_PER_BLOCK.div_ceil(Self::GROUP_ITEMS)
    };

    /// Prepare `group` within the physical `block` numbered from the payload origin.
    /// # Safety
    /// Source and parameters retain their original allocation origins and valid,
    /// initialized backing. The block and its absolute values are in bounds, and `group < GROUPS`.
    unsafe fn prepare_group_at(
        source: &impl Memory<Self>,
        parameters: &impl Memory<Self::Parameter>,
        block: usize,
        group: usize,
    ) -> Self::Prepared;

    /// Read one value at an absolute logical index from the payload origin.
    /// # Safety
    /// `index` is in bounds. `prepared` belongs to block `index / VALUES_PER_BLOCK`,
    /// group `(index % VALUES_PER_BLOCK) / GROUP_ITEMS`, on the same unchanged backing.
    unsafe fn read_indexed(
        source: &impl Memory<Self>,
        parameters: &impl Memory<Self::Parameter>,
        prepared: &Self::Prepared,
        index: usize,
    ) -> X;

    /// Visit one group of `block` in order. Callback indices are group-local when
    /// `LOCAL_INDEX` is true, otherwise block-relative; only the read index is absolute.
    /// # Safety
    /// `prepare_group_at`'s requirements apply. `prepared` belongs to this `block`
    /// and `group` on the same backing, which stays valid and unchanged during callbacks.
    #[inline(always)]
    unsafe fn decode_group_at<O: FnMut(usize, X), const LOCAL_INDEX: bool>(
        source: &impl Memory<Self>,
        parameters: &impl Memory<Self::Parameter>,
        prepared: &Self::Prepared,
        block: usize,
        group: usize,
        mut operation: O,
    ) {
        let block_start = block * Self::VALUES_PER_BLOCK;
        let first = group * Self::GROUP_ITEMS;
        for (local_index, block_index) in (first..Self::VALUES_PER_BLOCK).take(Self::GROUP_ITEMS).enumerate() {
            let index = if LOCAL_INDEX { local_index } else { block_index };
            operation(index, unsafe {
                Self::read_indexed(source, parameters, prepared, block_start + block_index)
            });
        }
    }

    /// Prepare each group of `block` once and visit its values with block-relative indices.
    /// # Safety
    /// `prepare_group_at`'s requirements apply and the backing stays valid and unchanged
    /// throughout decoding, including during callbacks.
    #[inline(always)]
    unsafe fn decode_block_at(
        source: &impl Memory<Self>,
        parameters: &impl Memory<Self::Parameter>,
        block: usize,
        mut operation: impl FnMut(usize, X),
    ) {
        #[rustc_unroll(never)]
        for group in 0..Self::GROUPS {
            let prepared = unsafe { Self::prepare_group_at(source, parameters, block, group) };
            unsafe {
                Self::decode_group_at::<_, false>(source, parameters, &prepared, block, group, &mut operation);
            }
        }
    }
}
impl<B: Decode<X>, X: MemoryValue> IndexedDecode<X> for B {
    type Prepared = <B as Decode<X>>::Prepared;
    const VALUES_PER_BLOCK: usize = <B as Decode<X>>::ITEMS;
    const GROUP_ITEMS: usize = <B as Decode<X>>::GROUP_ITEMS;
    const GROUPS: usize = <B as Decode<X>>::GROUPS;

    #[inline(always)]
    unsafe fn prepare_group_at(
        source: &impl Memory<Self>,
        parameters: &impl Memory<Self::Parameter>,
        block: usize,
        group: usize,
    ) -> <B as Decode<X>>::Prepared {
        unsafe { <B as Decode<X>>::prepare_group(&source.offset_elements(block), parameters, group) }
    }

    #[inline(always)]
    unsafe fn read_indexed(
        source: &impl Memory<Self>,
        parameters: &impl Memory<Self::Parameter>,
        prepared: &<B as Decode<X>>::Prepared,
        index: usize,
    ) -> X {
        let items = <B as Decode<X>>::ITEMS;
        let block = source.offset_elements(index / items);
        unsafe { <B as Decode<X>>::read_memory(&block, parameters, prepared, index % items) }
    }

    #[inline(always)]
    unsafe fn decode_group_at<O: FnMut(usize, X), const LOCAL_INDEX: bool>(
        source: &impl Memory<Self>,
        parameters: &impl Memory<Self::Parameter>,
        prepared: &<B as Decode<X>>::Prepared,
        block: usize,
        group: usize,
        operation: O,
    ) {
        unsafe {
            <B as Decode<X>>::decode_group::<O, LOCAL_INDEX>(
                &source.offset_elements(block),
                parameters,
                prepared,
                group,
                operation,
            );
        }
    }
}

/// Encoding and same-representation mapping for one working type. Scratch is a
/// complete workspace layout, never an instruction-width requirement. It may be
/// (), an array, or a struct. The codec owns its IO and may make multiple value
/// passes when encoding, but map must call the supplied callback only once/item.
pub trait Encode<X: MemoryValue>: Decode<X> {
    /// The provided map uses the first `ITEMS` slots of scratch as an array of
    /// `X`. Override [`Self::map_memory`] for other layouts or no workspace.
    type Scratch;
    /// # Safety
    /// input covers ITEMS initialized Xs, parameters are valid, and output covers
    /// one writable Self. Regions are disjoint. Write a complete valid payload on
    /// success, leaving parameters unchanged. Failure need not be transactional.
    unsafe fn encode_into(
        parameters: &impl Memory<Self::Parameter>,
        input: &impl Memory<X>,
        output: &impl Memory<Self, Access: Writable>,
    ) -> Result<(), BlockError>;
    /// Encode with an explicit scale-selection policy. Scalar S8 codecs use
    /// this instead of their build default; single-algorithm codecs ignore it.
    /// The strategy is not part of the physical block or its parameters.
    /// # Safety
    /// Same memory and publication contract as [`Self::encode_into`].
    #[inline(always)]
    unsafe fn encode_into_with_strategy(
        parameters: &impl Memory<Self::Parameter>,
        input: &impl Memory<X>,
        output: &impl Memory<Self, Access: Writable>,
        _strategy: QuantizationStrategy,
    ) -> Result<(), BlockError> {
        unsafe { Self::encode_into(parameters, input, output) }
    }
    /// Transform each value once, in order, and encode under the same parameters.
    /// The default stages all transformed values before writing the destination.
    /// # Safety
    /// Source/parameter and destination contracts above. Scratch is writable for
    /// `size_of::<Scratch>()` bytes at its required alignment, exclusive to this
    /// active map, and disjoint from source/parameters/output. Source and output
    /// may be the exact same payload, but may not partially overlap. For the
    /// default, scratch must permit writing and reading `ITEMS` consecutive `X`s
    /// at offset zero. No barriers.
    #[inline(always)]
    unsafe fn map_memory(
        source: &impl Memory<Self>,
        parameters: &impl Memory<Self::Parameter>,
        scratch: &impl Memory<Self::Scratch, Access = ReadWrite>,
        output: &impl Memory<Self, Access: Writable>,
        operation: impl FnMut(X) -> X,
    ) -> Result<(), BlockError> {
        const {
            assert!(align_of::<Self::Scratch>() >= align_of::<X>());
            assert!(Self::ITEMS <= size_of::<Self::Scratch>() / size_of::<X>());
        }
        let values = scratch.cast::<X>();
        unsafe {
            BlockRef::new(*source, *parameters).decode_map_into(&values, operation);
            Self::encode_into(parameters, &values, output)
        }
    }
}

/// Zero-storage context for Parameter=() or Scratch=(). Never load, store or
/// offset it. No allocation or dummy shared-memory region is made.
#[inline(always)]
pub fn empty() -> Global<(), ReadWrite> {
    Global::dangling()
}

/// Non-owning payload/context binding. Copied handles alias the same storage
/// without extending its lifetime or proving initialization or exclusivity.
pub struct BlockRef<B: Block, M: Memory<B>, P: Memory<B::Parameter>> {
    source: M,
    parameters: P,
    block: PhantomData<B>,
}
impl<B: Block, M: Memory<B>, P: Memory<B::Parameter>> BlockRef<B, M, P> {
    #[inline(always)]
    pub fn new(source: M, parameters: P) -> Self {
        Self {
            source,
            parameters,
            block: PhantomData,
        }
    }
    pub fn source(&self) -> &M {
        &self.source
    }
    pub fn parameters(&self) -> &P {
        &self.parameters
    }
    /// Checked logical index, but not a check of device address validity.
    /// # Safety
    /// [`Decode::prepare_group`]'s backing contract. Out-of-range indices perform no IO.
    #[inline(always)]
    pub unsafe fn get<X: MemoryValue>(&self, index: usize) -> Option<X>
    where
        B: Decode<X>,
    {
        if index < B::ITEMS {
            let group = index / <B as Decode<X>>::GROUP_ITEMS;
            unsafe {
                let prepared = B::prepare_group(&self.source, &self.parameters, group);
                Some(B::read_memory(&self.source, &self.parameters, &prepared, index))
            }
        } else {
            None
        }
    }
    /// # Safety
    /// [`Self::decode_map_into`]'s backing and disjointness requirements apply.
    #[inline(always)]
    pub unsafe fn decode_into<X: MemoryValue>(&self, output: &impl Memory<X, Access: Writable>)
    where
        B: Decode<X>,
    {
        unsafe {
            self.decode_map_into(output, |x| x);
        }
    }
    /// # Safety
    /// [`Decode::decode`]'s source and parameter requirements apply. `output`
    /// covers `B::ITEMS` writable `X`s and is disjoint from source and parameters.
    #[inline(always)]
    pub unsafe fn decode_map_into<X: MemoryValue>(
        &self,
        output: &impl Memory<X, Access: Writable>,
        mut operation: impl FnMut(X) -> X,
    ) where
        B: Decode<X>,
    {
        unsafe {
            B::decode(&self.source, &self.parameters, |index, value| {
                output.set(index, operation(value))
            });
        }
    }
    /// Decode -> callback -> encode. Interpret output with these same parameters.
    /// The header is never changed or emitted here.
    /// # Safety
    /// Encode::map_memory's backing, workspace and exact-alias contract.
    #[inline(always)]
    pub unsafe fn map_into<X: MemoryValue>(
        &self,
        scratch: &impl Memory<<B as Encode<X>>::Scratch, Access = ReadWrite>,
        output: &impl Memory<B, Access: Writable>,
        operation: impl FnMut(X) -> X,
    ) -> Result<(), BlockError>
    where
        B: Encode<X>,
    {
        unsafe { B::map_memory(&self.source, &self.parameters, scratch, output, operation) }
    }
}

type ParameterMemory<B, M> =
    <<M as Memory<B>>::Rebind<<B as Block>::Parameter> as Memory<<B as Block>::Parameter>>::ReadOnly;
/// A fixed byte header followed by complete payload blocks. Byte
/// extent is supplied explicitly; construction checks geometry, not allocation
/// validity. A slice retains the original parameter view, never invents a header.
pub struct BlockSlice<B: Block, M: Memory<B>> {
    payload: M,
    parameters: ParameterMemory<B, M>,
    len: usize,
}
impl<B: Block, M: Memory<B>> BlockSlice<B, M> {
    pub fn new(memory: M, byte_len: usize) -> Result<Self, BlockError> {
        validate_layout::<B>()?;
        let (block, header) = (size_of::<B>(), B::HEADER_BYTES);
        if byte_len > isize::MAX as usize {
            return Err(BlockError::Overflow);
        }
        let payload = byte_len.checked_sub(header).ok_or(BlockError::Length)?;
        if !payload.is_multiple_of(block) {
            return Err(BlockError::Length);
        }
        if size_of::<B::Parameter>() != 0 && !memory.is_aligned_by(align_of::<B::Parameter>()) {
            return Err(BlockError::HeaderAlignment);
        }
        if !memory.is_aligned_by(align_of::<B>()) {
            return Err(BlockError::PayloadAlignment);
        }
        let parameters = memory.cast::<B::Parameter>().read_only();
        // Geometry preserves B alignment; this cursor move performs no storage IO.
        let payload_memory = unsafe { memory.offset_bytes(header) };
        Ok(Self {
            payload: payload_memory,
            parameters,
            len: payload / block,
        })
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn parameters(&self) -> &ParameterMemory<B, M> {
        &self.parameters
    }
    pub fn block(&self, index: usize) -> Option<BlockRef<B, M, ParameterMemory<B, M>>> {
        if index < self.len {
            Some(BlockRef::new(self.payload.offset_elements(index), self.parameters))
        } else {
            None
        }
    }
    pub fn slice(&self, range: Range<usize>) -> Result<Self, BlockError> {
        if range.start > range.end || range.end > self.len {
            return Err(BlockError::Index);
        }
        Ok(Self {
            payload: self.payload.offset_elements(range.start),
            parameters: self.parameters,
            len: range.end - range.start,
        })
    }
}
