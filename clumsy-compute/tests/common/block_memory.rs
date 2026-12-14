//! Shared block-memory fixture. Native runners supply LDS/shared views for all
//! four temporaries.
use clumsy_compute::{
    F16,
    F16x2,
    Simd128,
    encoding::{
        BlockError,
        BlockRef,
        BlockSlice,
        Q8S8G8,
        empty,
    },
    memory::{
        Memory,
        ReadWrite,
    },
};
#[path = "lookup_block.rs"]
mod lookup;
pub use lookup::{
    LookupBlock,
    LookupParameters,
};
pub const WORDS: usize = 112;
pub const SOURCE: usize = 4;
pub const ENCODED: usize = 40;
pub const SCRATCH: usize = 80;
pub const EXPANDED: usize = 144;
pub const SIMD: usize = 208;
pub const HEADER: usize = 224;
pub const LOOKUP_OUT: usize = 320;
pub const COUNTS: usize = 360;
pub const LOOKUP_SCRATCH: usize = 384;

/// # Safety
/// row covers WORDS writable words initially filled with a guard pattern. Each
/// temporary is exclusive to this invocation and covers its complete declared
/// layout. Simultaneously live regions are disjoint; lookup_scratch may reuse
/// scratch after the Q8 results are copied. Caller owns publication/scratch reuse.
#[inline(always)]
pub unsafe fn run(
    input: [u32; 4],
    row: &impl Memory<u32, Access = ReadWrite>,
    scratch: &impl Memory<[F16; 32], Access = ReadWrite>,
    encoded: &impl Memory<Q8S8G8, Access = ReadWrite>,
    expanded: &impl Memory<F16, Access = ReadWrite>,
    parameters: &impl Memory<LookupParameters, Access = ReadWrite>,
    lookup_scratch: &impl Memory<[F16; 24], Access = ReadWrite>,
) -> Result<(), BlockError> {
    let bytes = row.cast::<u8>();
    let source = bytes.offset_elements(SOURCE).cast::<Q8S8G8>();
    let scale = 96 + (input[0] % 24) as u8;
    for i in 0..4 {
        unsafe {
            source.cast::<u8>().set(32 + i, scale);
        }
    }
    for i in 0..32 {
        let code = input[1].wrapping_add(i as u32 * 19) as u8 as i8;
        unsafe {
            source.cast::<i8>().set(i, code);
        }
    }
    let bound = BlockRef::new(source, empty());
    let mut count = 0u32;
    unsafe {
        bound.map_into::<F16>(
            scratch,
            encoded,
            #[inline(always)]
            |x| {
                let i = count;
                count += 1;
                x * F16::from_f32(0.5) + F16::from_f32((i % 3) as f32 * 0.25)
            },
        )?;
    }
    for i in 0..36 {
        let byte = unsafe { encoded.cast::<u8>().get(i) };
        unsafe {
            bytes.set(ENCODED + i, byte);
        }
    }
    unsafe {
        BlockRef::new(*encoded, empty()).decode_map_into::<F16>(
            expanded,
            #[inline(always)]
            |x| x * F16::from_f32(0.5),
        );
    }
    for i in 0..32 {
        let a = unsafe { scratch.cast::<F16>().get(i) };
        let b = unsafe { expanded.get(i) };
        unsafe {
            bytes.offset_elements(SCRATCH + 2 * i).store_unaligned(a);
            bytes.offset_elements(EXPANDED + 2 * i).store_unaligned(b);
        }
    }
    // This path stays a value operation; no workspace is requested by SIMD.
    let pair = F16x2::from_bits(input[2]);
    let result = Simd128::splat(pair).map(
        #[inline(always)]
        |x| x + x,
    );
    for (i, value) in result.into_buffer().into_iter().enumerate() {
        unsafe {
            bytes.offset_elements(SIMD + 4 * i).store_unaligned(value.to_bits());
        }
    }
    // The parameter view is independent of the serialized prefix. Native callers
    // stage it in shared memory, then pass that same schema to the lookup codec.
    for i in 0..16 {
        let value = F16::from_f32(i as f32 - 8.0);
        unsafe {
            parameters.cast::<F16>().set(i, value);
            bytes.offset_elements(HEADER + 2 * i).store_unaligned(value);
        }
    }
    for i in 0..24 {
        unsafe {
            bytes.set(HEADER + 36 + i, (input[3].wrapping_add(i as u32) & 15) as u8);
        }
    }
    let blocks = BlockSlice::<LookupBlock, _>::new(bytes.offset_elements(HEADER).cast(), 60)?;
    let source = blocks.block(0).ok_or(BlockError::Index)?;
    let bound = BlockRef::new(*source.source(), parameters.read_only());
    let mut lookup_count = 0u32;
    unsafe {
        bound.map_into::<F16>(
            lookup_scratch,
            &bytes.offset_elements(LOOKUP_OUT).cast::<LookupBlock>(),
            #[inline(always)]
            |x| {
                lookup_count += 1;
                x + F16::ONE
            },
        )?;
    }
    for i in 0..24 {
        let value = unsafe { lookup_scratch.cast::<F16>().get(i) };
        unsafe {
            bytes.offset_elements(LOOKUP_SCRATCH + 2 * i).store_unaligned(value);
        }
    }
    unsafe {
        bytes.offset_elements(COUNTS).store_unaligned(count);
        bytes.offset_elements(COUNTS + 4).store_unaligned(lookup_count);
    }
    Ok(())
}
