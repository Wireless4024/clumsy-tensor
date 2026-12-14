//! NN's scaled E4M3FN matmul entries on the native image: dense activations times an
//! encoded weight view, held against the CPU dispatch of the same entries.
use super::*;
use clumsy_compute::{
    Cast,
    CastImpl,
    DType,
    encoding::QuantizedFormat,
    memory::{
        Global,
        MemoryValue,
    },
};
use clumsy_kernels_nn::quantized::{
    QuantizedMatmulArgs,
    QuantizedMatmulKernel,
};

/// Guard bytes after the result, so an empty result still has a buffer and a tail to check.
const TAIL: usize = 16;

/// Keep the tensor-wide scale and the following one-byte codes in one aligned allocation.
fn encode(values: &[f32]) -> Vec<u128> {
    const SCALE: f32 = 0.5;
    let mut header = [0; 16];
    header[..4].copy_from_slice(&SCALE.to_le_bytes());
    std::iter::once(u128::from_ne_bytes(header))
        .chain(values.chunks(16).map(|chunk| {
            let mut codes = [0; 16];
            for (out, &value) in codes.iter_mut().zip(chunk) {
                *out = F8E4M3FN::from_f32_saturating(value / SCALE).to_bits();
            }
            u128::from_ne_bytes(codes)
        }))
        .collect()
}
fn matmul<A: MemoryValue + Copy + QuantizedMatmulKernel>(runner: &mut Runner, decode: DType, label: &str) -> Result<()>
where
    f32: CastImpl<A>,
{
    let kernels = A::kernels(QuantizedFormat::ScaledF8E4M3FN, decode).expect("supported reconstruction dtype");
    for case in 0..8 {
        // Every case keeps K contiguous in both operands and at least 64 long,
        // the layouts the MMVQ and MMQ exports take: a plain product, a K tail
        // behind an offset weight view, a batch whose weights are broadcast,
        // an empty output, a batch with dense weight strides, a single row,
        // and a full and a batched tile of rows.
        let (m, n, k, dims, rhs_offset) = match case {
            0 => (2usize, 32usize, 64usize, Vec::<u64>::new(), 0usize),
            1 => (3, 7, 65, vec![], 37),
            2 => (3, 9, 64, vec![2u64], 0),
            3 => (0, 7, 64, vec![], 0),
            4 => (2, 5, 96, vec![3u64], 0),
            5 => (1, 5, 64, vec![], 0),
            6 => (16, 5, 64, vec![], 0),
            _ => (17, 5, 65, vec![2u64], 0),
        };
        let batches = dims.iter().product::<u64>() as usize;
        let len = batches * m * n;
        let lhs_strides = [k as u64, 1];
        let rhs_strides = [1, k as u64];
        let rhs_batch_stride = if case == 2 { 0 } else { (k * n) as u64 };
        let lhs_batch = vec![(m * k) as u64; dims.len()];
        let rhs_batch = vec![rhs_batch_stride; dims.len()];
        // An empty output reads nothing; one element keeps the uploads non-empty.
        let lhs: Vec<A> = (0..(batches * m * k).max(1))
            .map(|i| ((((i * 29 + 3) % 23) as f32 - 11.) * 0.25).conv::<A>())
            .collect();
        let weights: Vec<f32> = (0..rhs_offset
            + (batches.saturating_sub(1) * rhs_batch_stride as usize + k * n).max(1))
            .map(|i| (((i * 17 + 5) % 19) as f32 - 9.) * 0.5)
            .collect();
        let rhs = encode(&weights);
        let metadata: Vec<u64> = [dims.clone(), lhs_batch, rhs_batch].concat();
        let args = QuantizedMatmulArgs::<A> {
            lhs: Global::new(std::ptr::null()),
            rhs: Global::new(std::ptr::null()),
            output: Global::new_mut(std::ptr::null_mut()),
            len: len as u64,
            m: m as u64,
            n: n as u64,
            k: k as u64,
            lhs_strides,
            rhs_strides,
            axes: Global::new(std::ptr::null()),
            batch_rank: dims.len() as u64,
            rhs_offset: rhs_offset as u64,
        };
        let kernel = kernels
            .optimized(&args)
            .expect("contiguous K of at least 64 has an entry");
        let initial = padded(len * size_of::<A>() + TAIL, 0xa7);
        let mut expected = initial.clone();
        // The host run of the same entry over the same vectors is the oracle; it writes the leading len values.
        unsafe {
            kernel.dispatch(QuantizedMatmulArgs {
                lhs: Global::new(lhs.as_ptr()),
                rhs: Global::new(rhs.as_ptr().cast::<u8>()),
                output: Global::new_mut(expected.as_mut_ptr().cast::<A>()),
                axes: Global::new(metadata.as_ptr()),
                ..args
            });
        }
        let output = runner.dispatch(
            &clumsy_kernels::NN,
            kernel,
            &[(0, bytes(&lhs)), (1, bytes(&rhs)), (2, initial)],
            &bytes(&metadata),
            &[Step { work: len as u64 }],
            |_, p, axes| QuantizedMatmulArgs {
                lhs: Global::new(p[0] as *const A),
                rhs: Global::new(p[1] as *const u8),
                output: Global::new_mut(p[2] as *mut A),
                axes: Global::new(axes as *const u64),
                ..args
            },
        )?;
        runner.bytes(&output[0], &bytes(&lhs), &format!("{label}: case {case} lhs unchanged"));
        runner.bytes(&output[1], &bytes(&rhs), &format!("{label}: case {case} rhs unchanged"));
        runner.bytes(
            &output[2],
            &expected,
            &format!("{label}: case {case}, {m}x{n}x{k}, {batches} batches, decode {decode:?}"),
        );
    }
    Ok(())
}
pub fn run(runner: &mut Runner) -> Result<()> {
    for decode in [DType::F32, DType::F16, DType::BF16] {
        matmul::<f32>(runner, decode, "f32 activations")?;
        matmul::<F16>(runner, decode, "f16 activations")?;
        matmul::<BF16>(runner, decode, "bf16 activations")?;
    }
    eprintln!("FP8 matmul fixture: {} dispatches so far", runner.dispatches);
    Ok(())
}
