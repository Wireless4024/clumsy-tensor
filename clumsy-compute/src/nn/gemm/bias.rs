//! Dense BF16 affine product with one output conversion after the bias addition.
use super::Dense;
use crate::{
    BF16,
    Cast,
    Contiguous,
    FusedMulAdd,
    RawTensor,
    memory::Memory,
};

/// Shared CPU/CUDA/HIP fallback. Each output owns an ordered F32 dot product,
/// then adds its column's BF16 bias in F32 before the sole BF16 conversion.
/// # Safety
/// The complete matrix, metadata, stride and nonaliasing contract of
/// reference::map applies. Bias covers N readable elements at bias_stride and
/// is disjoint from output. Empty K reads only bias; empty output reads nothing.
#[inline(always)]
pub unsafe fn map(args: &impl Dense<BF16, Dim = u64>, bias: impl Memory<BF16>, bias_stride: usize) {
    let (m, n, k) = (args.m() as usize, args.n() as usize, args.k() as usize);
    if args.len() == 0 || m == 0 || n == 0 {
        return;
    }
    let rank = args.batch_rank() as usize;
    unsafe {
        RawTensor::new(args.output(), Contiguous::new(args.len() as usize)).generate(
            #[inline(always)]
            |index| {
                let column = index % n;
                let offset = column * bias_stride;
                if k == 0 {
                    return bias.get(offset);
                }
                let row = (index / n) % m;
                let (lhs_batch, rhs_batch) = crate::nn::batch_offsets(args.axes(), rank, (index / n) / m);
                let lhs = row * args.lhs_strides()[0] as usize + lhs_batch;
                let rhs = column * args.rhs_strides()[1] as usize + rhs_batch;
                let mut sum = 0f32;
                for p in 0..k {
                    let a = args.lhs().get(lhs + p * args.lhs_strides()[1] as usize).conv::<f32>();
                    let b = args.rhs().get(rhs + p * args.rhs_strides()[0] as usize).conv::<f32>();
                    sum = FusedMulAdd::mul_add(a, b, sum);
                }
                (sum + bias.get(offset).conv::<f32>()).conv::<BF16>()
            },
        );
    }
}
