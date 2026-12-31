//! Untuned numerical primitives shared by CPU references and device kernels.
use crate::{
    FloatConstants,
    memory::{
        Memory,
        MemoryValue,
    },
};
use core::ops::{
    Add,
    Mul,
};
pub mod quantized;
pub mod tile;

/// Element offsets of a flattened, last-axis-fastest batch in the two operands.
/// Rank zero reads nothing; zero strides independently broadcast either operand.
///
/// # Safety
/// `axes` holds three readable `rank`-word planes: positive dimensions, LHS strides,
/// and RHS strides. `batch` is in range; metadata indices, values and accumulated
/// offsets fit `usize`. Matrix origins and within-matrix strides belong to the caller.
#[inline(always)]
pub unsafe fn batch_offsets(axes: impl Memory<u64>, rank: usize, mut batch: usize) -> (usize, usize) {
    let (mut left, mut right) = (0, 0);
    for axis in (0..rank).rev() {
        let dim = unsafe { core::num::NonZeroUsize::new_unchecked(axes.get(axis) as usize) }.get();
        let coordinate = batch % dim;
        batch /= dim;
        left += coordinate * unsafe { axes.get(rank + axis) } as usize;
        right += coordinate * unsafe { axes.get(2 * rank + axis) } as usize;
    }
    (left, right)
}

/// The storage-independent matrix view of a matrix product. A concrete
/// NN kernel argument supplies its fields, but no kernel ABI is required here.
#[allow(
    clippy::len_without_is_empty,
    reason = "kernel matrix descriptor, not a collection API"
)]
pub trait Dense<T> {
    /// Logical M/N/K coordinates, independent of storage lengths and strides.
    type Dim: Copy;
    type LhsMemory: Memory<T>;
    type RhsMemory: Memory<T>;
    type OutputMemory: Memory<T, Access: crate::memory::Writable>;
    type AxesMemory: Memory<u64>;
    fn lhs(&self) -> Self::LhsMemory;
    fn rhs(&self) -> Self::RhsMemory;
    fn output(&self) -> Self::OutputMemory;
    fn len(&self) -> u64;
    fn m(&self) -> Self::Dim;
    fn n(&self) -> Self::Dim;
    fn k(&self) -> Self::Dim;
    fn lhs_strides(&self) -> [u64; 2];
    fn rhs_strides(&self) -> [u64; 2];
    fn axes(&self) -> Self::AxesMemory;
    fn batch_rank(&self) -> u64;
    /// Element offsets of matrix `batch` in the two operands, counting
    /// matrices in the flattened batch order with the last axis fastest. A
    /// packet that keeps its batch axes anywhere but in `axes` answers from
    /// where it keeps them.
    ///
    /// # Safety
    /// `batch` is in range and the packet's batch metadata is readable and
    /// describes both operands.
    #[inline(always)]
    unsafe fn batch_offsets(&self, batch: usize) -> (usize, usize) {
        unsafe { batch_offsets(self.axes(), self.batch_rank() as usize, batch) }
    }
}

/// Sum a strided dot product in increasing reduction order, accumulating in T.
/// No numerical-zero shortcut is taken; empty products return positive zero.
///
/// # Safety
/// Each selected source offset addresses an initialized, aligned T. Both source
/// domains remain readable without conflicting mutation. All offsets fit usize
/// and the addressed allocations. Empty work touches neither pointer.
#[inline(always)]
pub unsafe fn dot<T: FloatConstants + crate::FusedMulAdd + MemoryValue + Add<Output = T> + Mul<Output = T>>(
    lhs: impl Memory<T>,
    rhs: impl Memory<T>,
    len: usize,
    strides: [usize; 2],
) -> T {
    let mut sum = T::ZERO;
    for k in 0..len {
        sum = crate::FusedMulAdd::mul_add(lhs.get(k * strides[0]), rhs.get(k * strides[1]), sum);
    }
    sum
}

/// Numerical policy for general dense GEMM. These controls are resolved once
/// before dispatch, never checked inside a matrix multiply/accumulation loop.
/// `reduced_precision` permits TF32 for F32 operands when supported; an
/// unavailable native route may retain full F32 precision instead.
/// `reduced_accumulator_precision` changes only F16/FP8 accumulation to F16.
/// Other types ignore these controls. Ordinary GEMM uses the type's configured
/// `FusedMulAdd::mul_add` leaf. Quantized weight-only GEMM remains independently
/// selected.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Gemm {
    pub reduced_precision: bool,
    pub reduced_accumulator_precision: bool,
}

/// Requested numerical specialization. This describes arithmetic, not
/// hardware availability: Tensor/driver dispatch selects an available kernel
/// for the dtype/device/shape once, before entering any GEMM hot loop. Tf32 is
/// permission to reduce input precision; full F32 remains a valid fallback.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GemmMode {
    F32,
    Tf32,
    F64,
    F16F32,
    F16F16,
    BF16F32,
    FP8F32,
    FP8F16,
}
impl Gemm {
    /// Resolve only numerically meaningful flags for the input scalar type.
    /// FP8 includes both finite E4M3FN and E5M2 variants. The returned mode
    /// does not promise that a given backend exports an appropriate kernel.
    pub const fn mode(self, dtype: crate::DType) -> Option<GemmMode> {
        use crate::DType;
        Some(match dtype {
            DType::F32 => {
                if self.reduced_precision {
                    GemmMode::Tf32
                } else {
                    GemmMode::F32
                }
            }
            DType::F64 => GemmMode::F64,
            DType::F16 => {
                if self.reduced_accumulator_precision {
                    GemmMode::F16F16
                } else {
                    GemmMode::F16F32
                }
            }
            DType::BF16 => GemmMode::BF16F32,
            DType::F8E4M3FN | DType::F8E5M2 => {
                if self.reduced_accumulator_precision {
                    GemmMode::FP8F16
                } else {
                    GemmMode::FP8F32
                }
            }
            _ => return None,
        })
    }
}

#[cfg(test)]
mod batch_tests {
    use super::batch_offsets;
    use crate::memory::Global;

    #[test]
    fn independent_broadcasts_use_last_axis_first() {
        assert_eq!(unsafe { batch_offsets(Global::new(core::ptr::null()), 0, 0) }, (0, 0));
        // Singleton axes separate the first and last coordinates. Offsets are
        // numbers, so a wide stride needs no correspondingly large allocation.
        const RANK: usize = 129;
        let stride = usize::MAX / 4;
        let mut axes = [0u64; 3 * RANK];
        axes[..RANK].fill(1);
        axes[0] = 2;
        axes[RANK - 1] = 3;
        axes[RANK] = stride as u64;
        axes[RANK + 1] = 99;
        axes[3 * RANK - 1] = 7;
        let expected = [(0, 0), (0, 7), (0, 14), (stride, 0), (stride, 7), (stride, 14)];
        for (batch, pair) in expected.into_iter().enumerate() {
            assert_eq!(unsafe { batch_offsets(Global::new(axes.as_ptr()), RANK, batch) }, pair);
        }
    }
}
