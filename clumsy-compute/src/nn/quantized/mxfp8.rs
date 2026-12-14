//! BF16 activations and MXFP8 weights, decoded into shared BF16 matrix tiles.
use super::Matmul;
pub use super::matrix::{
    BK,
    BM,
    BN,
    SHARED,
    SUBGROUPS,
};
use crate::{
    BF16,
    Cast,
    encoding::{
        Block,
        BlockScaledF8E4M3FN,
        Fp8BlockHeader,
    },
    matrix::MatrixEngine,
    memory::{
        Memory,
        ReadWrite,
        Writable,
    },
};

/// Decode MX32 weights with cached physical scale geometry, then stage BF16
/// matrix tiles. Matrix products accumulate into persistent F32 fragments and
/// narrow once at output.
///
/// # Safety
/// `super::matrix::run`'s memory and execution contract applies. The original
/// MX32 header, codes and scale grid are initialized and valid for every selected
/// logical weight index, including cropped views and broadcast batches.
#[inline(always)]
pub unsafe fn run<E: MatrixEngine<Input = BF16>, const NT: usize>(
    args: &Matmul<impl Memory<BF16>, impl Memory<u8>, impl Memory<BF16, Access: Writable>, impl Memory<u64>>,
    scratch: impl Memory<BF16, Access = ReadWrite>,
) {
    if args.len == 0 {
        return;
    }
    let payload = args
        .rhs
        .offset_elements(BlockScaledF8E4M3FN::HEADER_BYTES)
        .cast::<BlockScaledF8E4M3FN>();
    // Format selection guarantees row-group one and K groups of 32. Read the
    // immutable physical geometry once; logical views still use absolute code
    // offsets so a cropped K range may cross groups or physical rows.
    let header = unsafe { args.rhs.cast::<Fp8BlockHeader>().get(0) };
    let physical_columns = unsafe { core::num::NonZeroUsize::new_unchecked(header.columns as usize) }.get();
    let scale_columns = physical_columns.div_ceil(32);
    let complete_groups = physical_columns.is_multiple_of(32);
    let scales = args.rhs.offset_elements(header.scale_offset as usize).cast::<f32>();
    unsafe {
        super::matrix::run::<E, NT>(
            args,
            scratch,
            #[inline(always)]
            |physical| {
                // Complete physical rows make the scale grid linear in absolute
                // code offsets, even for unaligned views.
                let cell = if complete_groups {
                    physical / 32
                } else {
                    physical / physical_columns * scale_columns + physical % physical_columns / 32
                };
                (payload.get(physical).0.conv::<f32>() * scales.get(cell)).conv::<BF16>()
            },
        );
    }
}
