//! Shared logical-coordinate decoding, without tensor headers or storage access.
//! Adapted from kernel-support pointer_cursor.rs::TensorCursor::offsets and
//! lib.rs::strided_index. Decode once for all operands, not once per pointer.
use super::Layout;

/// ATen's unsigned divider for dividends at most INT32_MAX.
/// Adapted from cuda/detail/IntegerDivider.cuh; see LICENSE-PYTORCH.
pub const fn prepare_divisor(divisor: u32) -> (u32, u32) {
    assert!(divisor != 0 && divisor <= i32::MAX as u32);
    let shift = 32 - (divisor - 1).leading_zeros();
    let multiplier = ((1u64 << 32) * ((1u64 << shift) - divisor as u64) / divisor as u64 + 1) as u32;
    (multiplier, shift)
}

#[inline(always)]
pub(crate) fn divide_prepared(index: u32, divisor: u32, multiplier: u32, shift: u32) -> (u32, u32) {
    let high = ((u64::from(index) * u64::from(multiplier)) >> 32) as u32;
    let quotient = high.wrapping_add(index).wrapping_shr(shift);
    (quotient, index.wrapping_sub(quotient.wrapping_mul(divisor)))
}

/// Prepared inline projection shared by one-, two- and three-input mappings.
/// `RANK == 0` uses the runtime rank; otherwise the rank is specialized.
/// Active axes are visited from innermost to outermost.
///
/// The effective rank is at most six, dimensions and index fit positive i32
/// (index may be zero), and each divisor pair equals [`prepare_divisor`].
/// Strides include explicit broadcasting. Logical bounds are not checked.
/// Offset arithmetic must fit `O`, whose default is zero. Callers select u32
/// for proven narrow spans or usize for full-width offsets; no width is inferred
/// from the logical count. Rank zero returns zero offsets without reading axes.
/// This calculates numbers only; memory validity remains the IO caller's contract.
#[inline(always)]
pub fn prepared_offsets<const N: usize, const RANK: usize, O>(
    index: u32,
    rank: usize,
    dim: impl Fn(usize) -> u32,
    divisors: [&[u32; 6]; 2],
    strides: impl Fn(usize) -> [O; N],
) -> [O; N]
where
    O: Copy + Default + TryFrom<u32> + core::ops::AddAssign + core::ops::Mul<Output = O>,
{
    let mut offsets = [O::default(); N];
    prepared_coordinates::<RANK>(
        index,
        rank,
        dim,
        divisors,
        #[inline(always)]
        |axis, coordinate| {
            let coordinate = O::try_from(coordinate)
                .ok()
                .expect("prepared coordinate exceeds offset width");
            let steps = strides(axis);
            for input in 0..N {
                offsets[input] += coordinate * steps[input];
            }
        },
    );
    offsets
}

// Keep each quotient narrow until its coordinate reaches the offset consumer.
// The caller supplies the same count/rank/divider proof as prepared_offsets.
#[inline(always)]
pub(super) fn prepared_coordinates<const RANK: usize>(
    mut index: u32,
    rank: usize,
    dim: impl Fn(usize) -> u32,
    divisors: [&[u32; 6]; 2],
    mut coordinate: impl FnMut(usize, u32),
) {
    const {
        assert!(RANK <= 6);
    }
    let rank = if RANK == 0 { rank } else { RANK };
    // Fixed bounds expose constant metadata indices when the loop is unrolled.
    #[rustc_unroll(full)]
    for axis in (1..6).rev() {
        if axis < rank {
            let (quotient, remainder) = divide_prepared(index, dim(axis), divisors[0][axis], divisors[1][axis]);
            index = quotient;
            coordinate(axis, remainder);
        }
    }
    if rank != 0 {
        coordinate(0, index);
    }
}

/// Project one row-major logical index into M operand element offsets.
///
/// `domain` supplies the full logical shape. For each axis, `strides` supplies
/// one element stride per operand, from innermost to outermost. Broadcast axes
/// must already have stride zero; shape broadcasting is not inferred here.
/// Only M accumulators are formed, never a rank-sized coordinate array. The
/// remaining quotient is the leading coordinate, avoiding its division/remainder.
///
/// Returns None for invalid domain metadata/count, empty shapes, an out-of-range
/// index, or overflow in the shape product or any selected offset. Rank zero
/// has one scalar point (index zero) and zero offsets. Validation never depends
/// on debug assertions. The callback is not called for an invalid
/// domain/index; offset overflow may stop it after a suffix of axes.
///
/// This checks numbers, not allocations, alignment, operand shape agreement or
/// writable non-overlap. Those remain the caller's responsibility before IO.
/// A successful result does not validate the entire addressed storage span.
///
/// ```
/// use clumsy_compute::{Strided, Layout, element::offsets};
/// let lhs = Strided::new([2, 3], [5, 1]); // Pitched rows.
/// let rhs = Strided::new([2, 3], [0, 1]); // Row broadcast, already prepared.
/// let position = offsets(5, &lhs, |axis| [lhs.stride(axis), rhs.stride(axis)]);
/// assert_eq!(position, Some([7, 2])); // Offsets for Memory::offset_elements, not bytes.
/// assert_eq!(offsets(6, &lhs, |_| [1]), None);
/// ```
#[inline(always)]
pub fn offsets<const M: usize>(
    index: usize,
    domain: &impl Layout,
    strides: impl FnMut(usize) -> [usize; M],
) -> Option<[usize; M]> {
    if !domain.metadata_valid() {
        return None;
    }
    let mut count = 1usize;
    for axis in 0..domain.rank() {
        let dim = domain.dim(axis);
        if dim == 0 {
            return None;
        }
        count = count.checked_mul(dim)?;
    }
    if index >= count || domain.numel() != count {
        return None;
    }
    // The domain is valid, nonempty, and the index is in bounds. This variant
    // also checks offset arithmetic before returning a numerical result.
    unsafe { project::<M, true>(index, domain, strides) }
}

/// Project a prevalidated index, without shape/count/overflow scans or diagnostics.
/// The same decoder as [`offsets`], with checks eliminated at compile time.
///
/// # Safety
/// The domain metadata must be valid and its stored count must equal the shape
/// product. Every dimension must be nonzero, the product must fit usize, and
/// index must be below it. Each mathematical offset must fit usize. The callback
/// must supply valid element strides for the intended logical operands.
/// These preconditions apply in every feature/profile, including rank-zero
/// domains (whose sole valid index is zero). IO has separate safety obligations.
///
/// ```compile_fail
/// use clumsy_compute::{Contiguous, element::offsets_unchecked};
/// let _ = offsets_unchecked(0, &Contiguous::new(1), |_| [1]);
/// ```
#[inline(always)]
pub unsafe fn offsets_unchecked<const M: usize>(
    index: usize,
    domain: &impl Layout,
    strides: impl FnMut(usize) -> [usize; M],
) -> [usize; M] {
    // CHECKED=false has no failure return, so the result is always Some.
    project::<M, false>(index, domain, strides).unwrap_unchecked()
}

// CHECKED changes only accumulator arithmetic. In both variants, callers have
// established valid/nonzero shape metadata and a valid logical index.
#[inline(always)]
unsafe fn project<const M: usize, const CHECKED: bool>(
    index: usize,
    domain: &impl Layout,
    mut strides: impl FnMut(usize) -> [usize; M],
) -> Option<[usize; M]> {
    let mut result = [0usize; M];
    let mut valid = true;
    domain.coordinates_unchecked(
        index,
        #[inline(always)]
        |axis, coordinate| {
            if !valid {
                return;
            }
            let axis_strides = strides(axis);
            // Keep support's fixed-arity indexed loop. The zipped IntoIter form
            // retains a 72-byte iterator plus two 24-byte arrays in the GPU probe.
            for operand in 0..M {
                if CHECKED {
                    match coordinate.checked_mul(axis_strides[operand]).and_then(
                        #[inline(always)]
                        |v| result[operand].checked_add(v),
                    ) {
                        Some(value) => result[operand] = value,
                        None => {
                            valid = false;
                            return;
                        }
                    }
                } else {
                    result[operand] = result[operand].wrapping_add(coordinate.wrapping_mul(axis_strides[operand]));
                }
            }
        },
    );
    if valid { Some(result) } else { None }
}
