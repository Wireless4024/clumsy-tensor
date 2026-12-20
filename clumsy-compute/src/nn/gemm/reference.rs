//! Shared batched/strided traversal for primitive reference and decimal arithmetic.
use super::Dense;
use crate::{
    ArithmeticIdentity,
    Contiguous,
    FloatConstants,
    FusedMulAdd,
    RawTensor,
    memory::{
        Memory,
        MemoryValue,
    },
    nn::dot,
};
use core::ops::{
    Add,
    Mul,
};

/// Write a contiguous batch of `M × N` products from strided inputs.
///
/// # Safety
/// `len == 0` touches no backing memory. Otherwise `output` must cover `len`
/// contiguous, writable `T` elements. When `K == 0` only that output is
/// accessed: each element is set to zero.
///
/// For a nonempty batch of `batches` products, `M` and `N` must be nonzero,
/// with `len = batches * M * N`, and [`Dense::batch_offsets`] must give both
/// origins of every batch below `batches`. Its provided form reads `axes`:
/// for batch rank `r`, three consecutive arrays of `r` initialized `u64`s,
/// nonzero dimensions whose product is `batches`, LHS batch strides, then RHS
/// batch strides. Rank zero reads no metadata and is one batch. A packet that
/// overrides it meets the contract from the batch metadata it carries.
/// From each batch origin, the strided `M × K` LHS and `K × N` RHS elements
/// must be initialized and readable. Strides count elements, not bytes; a zero
/// batch stride reuses the same input. Counts and offsets must fit `usize`.
///
/// Keep accessed storage live and aligned for its `Memory` accesses until the
/// worker finishes. Do not modify inputs or metadata while they are read, and
/// keep the output disjoint from them and free of competing reads or writes.
#[inline(always)]
pub unsafe fn map<T: FloatConstants + FusedMulAdd + MemoryValue + Add<Output = T> + Mul<Output = T>>(
    args: &impl Dense<T, Dim = u64>,
) {
    unsafe {
        map_with_epilogue(args, |_, value| value);
    }
}

/// Apply `finish(column, product)` after the ordered dot product, before its
/// only store. An empty contraction still calls `finish` with positive zero.
///
/// # Safety
/// The complete [`map`] contract applies. `finish` must allow independent
/// evaluation per output. Its operands must stay readable and disjoint from
/// the output for the entire traversal.
#[inline(always)]
pub unsafe fn map_with_epilogue<T>(args: &impl Dense<T, Dim = u64>, finish: impl Fn(usize, T) -> T)
where
    T: FloatConstants + FusedMulAdd + MemoryValue + Add<Output = T> + Mul<Output = T>,
{
    unsafe {
        generate_with(args, |left, right, k, strides| dot(left, right, k, strides), finish);
    }
}

/// Ordered GEMM with a storage-independent accumulator. Each reference output
/// uses one lane; unused pair arithmetic is eliminated by monomorphization.
/// # Safety
/// Identical complete address, stride and metadata contract as `map`.
#[inline(always)]
pub unsafe fn map_alu<M: super::arithmetic::AluMath>(args: &impl Dense<M::Storage, Dim = u64>) {
    unsafe {
        generate(args, |left, right, k, strides| {
            let mut sum = M::zero();
            for p in 0..k {
                let a = left.get(p * strides[0]);
                let b = right.get(p * strides[1]);
                sum = M::madd(M::splat(a), M::splat(b), sum);
            }
            M::finish(sum)[0]
        });
    }
}

#[inline(always)]
pub(super) unsafe fn generate<
    T: ArithmeticIdentity + MemoryValue,
    A: Dense<T, Dim = u64>,
    F: Fn(A::LhsMemory, A::RhsMemory, usize, [usize; 2]) -> T,
>(
    args: &A,
    reduction: F,
) {
    unsafe { generate_with(args, reduction, |_, value| value) }
}

#[inline(always)]
unsafe fn generate_with<T: ArithmeticIdentity + MemoryValue, A: Dense<T, Dim = u64>>(
    args: &A,
    reduction: impl Fn(A::LhsMemory, A::RhsMemory, usize, [usize; 2]) -> T,
    finish: impl Fn(usize, T) -> T,
) {
    if args.len() == 0 {
        return;
    }
    let output = RawTensor::new(args.output(), Contiguous::new(args.len() as usize));
    let (m, n, k) = (args.m() as usize, args.n() as usize, args.k() as usize);
    // Nonempty output guarantees N > 0 even for the empty contraction's column lookup.
    let n = core::num::NonZeroUsize::new_unchecked(n).get();
    if k == 0 {
        output.generate(|index| finish(index % n, T::ZERO));
        return;
    }
    let m = core::num::NonZeroUsize::new_unchecked(m).get();
    output.generate(
        #[inline(always)]
        |index| {
            let column = index % n;
            let row = (index / n) % m;
            let (lhs_batch, rhs_batch) = args.batch_offsets((index / n) / m);
            let lhs = row * args.lhs_strides()[0] as usize + lhs_batch;
            let rhs = column * args.rhs_strides()[1] as usize + rhs_batch;
            let left = args.lhs().offset_elements(lhs);
            let right = args.rhs().offset_elements(rhs);
            let product = reduction(
                left,
                right,
                k,
                [args.lhs_strides()[1] as usize, args.rhs_strides()[0] as usize],
            );
            finish(column, product)
        },
    );
}
