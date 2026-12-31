//! Guarded dense and encoded products through the same NN entries on CPU and device.
use super::{
    Runner,
    Step,
    bytes,
};
use anyhow::Result;
use clumsy_compute::{
    TypedKernel,
    memory::{
        Global,
        MemoryValue,
    },
};
use clumsy_kernels::NN;
use clumsy_kernels_nn::gemm::{
    Fp8WeightArgs,
    Fp8WeightProduct,
    GemmArgs,
    select_f32_tiled,
    select_f64,
};

#[path = "../../nn/tests/support/weight.rs"]
mod weight;

fn product<T: MemoryValue, B: MemoryValue, A>(
    runner: &mut Runner,
    lhs: &[T],
    rhs: &[B],
    axes: &[u64],
    out: &mut [T],
    bind: impl Fn(*const T, *const B, *const u64, *mut T) -> A,
    select: impl FnOnce(&A) -> (TypedKernel<A>, u64),
) -> Result<()> {
    let initial = [(0, bytes(lhs)), (1, bytes(rhs)), (2, bytes(out))];
    let cpu = bind(lhs.as_ptr(), rhs.as_ptr(), axes.as_ptr(), out.as_mut_ptr());
    let (entry, work) = select(&cpu);
    if let Some(admit) = entry.admission() {
        admit(&cpu).unwrap();
    }
    // SAFETY: the fixtures back both broadcast views and the guarded output.
    // The encoded view starts at its aligned header, not the first code.
    unsafe { entry.dispatch(cpu) };
    let actual = runner.dispatch(&NN, entry, &initial, &bytes(axes), &[Step { work }], |_, p, axes| {
        bind(p[0] as *const T, p[1] as *const B, axes as *const u64, p[2] as *mut T)
    })?;
    runner.bytes(&actual[0], &initial[0].1, "GEMM lhs unchanged");
    runner.bytes(&actual[1], &initial[1].1, "GEMM rhs unchanged");
    runner.bytes(&actual[2], &bytes(out), entry.name());
    Ok(())
}

impl weight::Runner for Runner {
    fn run<T: MemoryValue>(&mut self, case: &weight::Case<'_, T>, out: &mut [T])
    where
        Fp8WeightArgs<T>: Fp8WeightProduct,
    {
        product(
            self,
            case.lhs,
            case.rhs,
            &case.axes,
            out,
            |a, b, axes, out| case.bind(a, b, axes, out),
            |args| (args.select().unwrap(), args.gemm.len),
        )
        .unwrap();
    }
}

fn dense<T: MemoryValue + From<u8> + PartialEq>(
    runner: &mut Runner,
    select: impl Fn(&GemmArgs<T>) -> TypedKernel<GemmArgs<T>>,
) -> Result<()> {
    // Opposite broadcast axes, a transposed RHS, both square tile sizes,
    // an empty result and an empty contraction. Integer products are exact.
    for [m, n, k] in [[3u32, 7, 5], [256, 256, 3], [0, 7, 5], [3, 7, 0]] {
        let lhs: Box<[T]> = (0..(2 * m * k).max(1)).map(|i| T::from((i % 11) as u8)).collect();
        let rhs: Box<[T]> = (0..(2 * n * k).max(1)).map(|i| T::from((i % 7) as u8)).collect();
        let axes = [2, 2, u64::from(m * k), 0, 0, u64::from(n * k)];
        let len = 4 * m * n;
        let guard = T::from(255);
        let mut output = vec![guard; len as usize + 2];
        product(
            runner,
            &lhs,
            &rhs,
            &axes,
            &mut output,
            |a, b, axes, out| GemmArgs {
                lhs: Global::new(a),
                rhs: Global::new(b),
                axes: Global::new(axes),
                output: Global::new_mut(out.wrapping_add(1)),
                len: u64::from(len),
                m,
                n,
                k,
                batch_rank: 2,
                lhs_strides: [k, 1],
                rhs_strides: [1, k],
            },
            |args| (select(args), args.len),
        )?;
        assert!(output[0] == guard && output[output.len() - 1] == guard);
    }
    Ok(())
}

pub fn run(runner: &mut Runner) -> Result<()> {
    dense(runner, select_f32_tiled)?;
    dense(runner, |args| select_f64(args, None))?;
    weight::check(runner);
    Ok(())
}
