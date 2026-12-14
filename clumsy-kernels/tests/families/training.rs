//! Every native normalization derivative, class loss and dropout export. The CPU
//! dispatch is the numerical oracle; untouched sentinels independently guard it.
use super::*;
use clumsy_compute::{
    Cast,
    CastImpl,
    TypedKernel,
    memory::{
        Global,
        MemoryValue,
    },
};
use clumsy_kernels_data::dropout::{
    DropoutArgs,
    DropoutKernel,
};
use clumsy_kernels_reduce::arguments::{
    NormArgs,
    RowArgs,
    RowKernel,
};
use clumsy_kernels_reduce::backward::{
    NormGradArgs,
    NormStatsArgs,
    RowBackwardKernel,
    SoftmaxGradArgs,
};
use clumsy_kernels_reduce::cross_entropy::{
    ClassArgs,
    ClassKernel,
    CrossEntropyArgs,
    CrossEntropyKernel,
};

fn check_wire<T: Copy, A>(
    runner: &mut Runner,
    module: &'static clumsy_kernels::Module,
    kernel: TypedKernel<A>,
    sources: &[Vec<u8>],
    extent: (usize, u64),
    comparison: (fn(T) -> f64, Option<f64>),
    bindings: &[u32],
    bind: impl Fn(&[usize]) -> A,
) -> Result<Vec<T>> {
    let (count, work) = extent;
    let (wide, tolerance) = comparison;
    let prefix = 32;
    let end = prefix + count * size_of::<T>();
    let mut initial = sources
        .iter()
        .map(|source| {
            let mut buffer = padded(prefix + source.len() + 19, 0x53);
            buffer[prefix..prefix + source.len()].copy_from_slice(source);
            buffer
        })
        .collect::<Vec<_>>();
    initial.push(padded(end + 19, 0xa7));
    let last = initial.len() - 1;
    let mut cpu = initial.clone();
    let addresses = cpu
        .iter_mut()
        .map(|v| v.as_mut_ptr() as usize + prefix)
        .collect::<Vec<_>>();
    unsafe {
        kernel.dispatch(bind(&addresses));
    }
    for i in 0..last {
        runner.bytes(&cpu[i], &initial[i], "training CPU input unchanged");
    }
    runner.bytes(
        &cpu[last][..prefix],
        &initial[last][..prefix],
        "training CPU output prefix",
    );
    runner.bytes(&cpu[last][end..], &initial[last][end..], "training CPU output suffix");
    let buffers = initial
        .iter()
        .enumerate()
        .map(|(i, b)| (bindings.get(i).copied().unwrap_or(i as u32), b.clone()))
        .collect::<Vec<_>>();
    let output = runner.dispatch(
        module,
        kernel,
        &buffers,
        &[],
        &[Step { work }, Step { work }],
        |_, p, _| bind(&p.iter().map(|p| p + prefix).collect::<Vec<_>>()),
    )?;
    for i in 0..last {
        runner.bytes(&output[i], &initial[i], "training native input unchanged");
    }
    runner.bytes(
        &output[last][..prefix],
        &initial[last][..prefix],
        "training output prefix",
    );
    runner.bytes(&output[last][end..], &initial[last][end..], "training output suffix");
    let expected = cpu[last][prefix..end]
        .chunks_exact(size_of::<T>())
        .map(|v| unsafe { v.as_ptr().cast::<T>().read_unaligned() })
        .collect::<Vec<_>>();
    if let Some(tolerance) = tolerance {
        for (actual, &expected) in output[last][prefix..end].chunks_exact(size_of::<T>()).zip(&expected) {
            let actual = wide(unsafe { actual.as_ptr().cast::<T>().read_unaligned() });
            let expected = wide(expected);
            runner.close(actual, expected, tolerance * expected.abs().max(1.), kernel.name());
        }
    } else {
        runner.bytes(&output[last][prefix..end], &cpu[last][prefix..end], kernel.name());
    }
    Ok(expected)
}
/// Compare the bound forward entries, including the statistics consumed by backward.
pub(super) fn layernorm<T: MemoryValue + RowKernel>(
    runner: &mut Runner,
    [rows, cols]: [usize; 2],
    inputs: [&[T]; 3],
    eps: T,
    wide: impl Fn(T) -> f64,
    tolerance: f64,
) -> Result<Vec<T>> {
    use clumsy_kernels_reduce::LayerNormPlan;
    let plan = LayerNormPlan::new(rows, cols)?;
    let guard = 32;
    let guarded = |data: &[u8]| {
        let mut buffer = padded(guard + data.len() + guard, 0xa7);
        buffer[guard..guard + data.len()].copy_from_slice(data);
        buffer
    };
    let mut initial = inputs.map(|x| guarded(&bytes(x))).to_vec();
    for len in [rows * cols, plan.scratch_len()] {
        initial.push(padded(2 * guard + len * size_of::<T>(), 0xa7));
    }
    let bind = |p: &[usize]| {
        assert!(p.iter().all(|base| base.is_multiple_of(align_of::<T>())));
        plan.bind(
            (p[0] + guard) as *const T,
            (p[1] + guard) as *const T,
            (p[2] + guard) as *const T,
            (p[3] + guard) as *mut T,
            (p[4] + guard) as *mut T,
            eps,
        )
    };
    let mut cpu = initial.clone();
    let passes = bind(&cpu.iter_mut().map(|b| b.as_mut_ptr() as usize).collect::<Vec<_>>());
    let mut buffers: Vec<_> = initial.iter().enumerate().map(|(i, b)| (i as u32, b.clone())).collect();
    for (i, (entry, packet)) in passes.into_iter().enumerate() {
        unsafe { entry.dispatch(packet) };
        let output = runner.dispatch(
            &clumsy_kernels::REDUCE,
            entry,
            &buffers,
            &[],
            &[Step {
                work: if cols == 0 { 0 } else { rows as u64 },
            }],
            |_, p, _| {
                let (selected, args) = bind(p).into_iter().nth(i).unwrap();
                assert_eq!(selected.name(), entry.name(), "host/device fixture layout");
                args
            },
        )?;
        for ((_, buffer), next) in buffers.iter_mut().zip(output) {
            *buffer = next;
        }
    }
    for (i, ((_, native), host)) in buffers.iter().zip(&cpu).enumerate() {
        if i < 3 {
            runner.bytes(native, &initial[i], "LayerNorm native input");
            runner.bytes(host, &initial[i], "LayerNorm host input");
            continue;
        }
        let end = host.len() - guard;
        for data in [native, host] {
            runner.bytes(&data[..guard], &initial[i][..guard], "LayerNorm prefix");
            runner.bytes(&data[end..], &initial[i][end..], "LayerNorm suffix");
        }
        if rows == 0 || cols == 0 {
            runner.bytes(native, &initial[i], "empty LayerNorm leaves buffers untouched");
            continue;
        }
        for (got, want) in native[guard..end]
            .chunks_exact(size_of::<T>())
            .zip(host[guard..end].chunks_exact(size_of::<T>()))
        {
            let read = |v: &[u8]| wide(unsafe { v.as_ptr().cast::<T>().read_unaligned() });
            let expected = read(want);
            runner.close(
                read(got),
                expected,
                tolerance * expected.abs().max(1.),
                "planned LayerNorm",
            );
        }
    }
    // Forward stores two planes; backward reads a mean/rstd pair per row.
    let stats = &cpu[4][guard..];
    Ok((0..rows)
        .flat_map(|r| [r, rows + r])
        .map(|i| unsafe { stats.as_ptr().cast::<T>().add(i).read_unaligned() })
        .collect())
}

fn normalization_type<T: MemoryValue + Copy + RowKernel + RowBackwardKernel>(
    runner: &mut Runner,
    convert: fn(f64) -> T,
    wide: fn(T) -> f64,
    tolerance: f64,
) -> Result<()> {
    for (rows, cols) in [(1usize, 1usize), (2, 4), (3, 5), (2, 257), (0, 5), (0, 0)] {
        let count = rows * cols;
        let x = (0..count)
            .map(|i| convert((i % 11) as f64 * 0.2 - 1.))
            .collect::<Vec<_>>();
        let grad = (0..count)
            .map(|i| convert((i % 7) as f64 * 0.25 - 0.6))
            .collect::<Vec<_>>();
        let weights = (0..cols)
            .map(|i| convert((i % 5) as f64 * 0.3 - 0.5))
            .collect::<Vec<_>>();
        let bias = (0..cols)
            .map(|i| convert((i % 3) as f64 * 0.2 - 0.1))
            .collect::<Vec<_>>();
        for layer in [true, false] {
            let stats = if layer {
                layernorm(
                    runner,
                    [rows, cols],
                    [&x, &weights, &bias],
                    convert(0.03),
                    wide,
                    tolerance,
                )?
            } else {
                check_wire(
                    runner,
                    &clumsy_kernels::REDUCE,
                    T::RMSNORM,
                    &[bytes(&x), bytes(&weights), bytes(&bias)],
                    (count, rows as u64),
                    (wide, Some(tolerance)),
                    &[0, 1, 4, 2],
                    |p| NormArgs {
                        source: Global::new(p[0] as *const T),
                        weight: Global::new(p[1] as *const T),
                        bias: Global::new(std::ptr::null()),
                        output: Global::new_mut(p[3] as *mut T),
                        rows: rows as u64,
                        cols: cols as u64,
                        eps: convert(0.03),
                    },
                )?;
                check_wire(
                    runner,
                    &clumsy_kernels::REDUCE,
                    T::RMS_STATS,
                    &[bytes(&x)],
                    (rows * 2, rows as u64),
                    (wide, Some(tolerance)),
                    &[0, 2],
                    |p| NormStatsArgs {
                        source: Global::new(p[0] as *const T),
                        output: Global::new_mut(p[1] as *mut T),
                        rows: rows as u64,
                        cols: cols as u64,
                        eps: convert(0.03),
                    },
                )?
            };
            for parameter in [false, true] {
                let kernel = match (layer, parameter) {
                    (true, false) => T::LAYER_INPUT,
                    (false, false) => T::RMS_INPUT,
                    (_, true) => T::NORM_WEIGHT,
                };
                let expected = check_wire(
                    runner,
                    &clumsy_kernels::REDUCE,
                    kernel,
                    &[bytes(&x), bytes(&weights), bytes(&grad), bytes(&stats)],
                    (
                        if parameter { cols } else { count },
                        if parameter { cols } else { rows } as u64,
                    ),
                    (wide, Some(tolerance)),
                    &[0, 1, 4, 5, 2],
                    |p| NormGradArgs {
                        source: Global::new(p[0] as *const T),
                        weight: Global::new(p[1] as *const T),
                        grad: Global::new(p[2] as *const T),
                        stats: Global::new(p[3] as *const T),
                        output: Global::new_mut(p[4] as *mut T),
                        rows: rows as u64,
                        cols: cols as u64,
                    },
                )?;
                if parameter && rows == 0 {
                    runner.bytes(
                        &bytes(&expected),
                        &bytes(&vec![convert(0.); cols]),
                        "empty-row positive-zero parameter gradient",
                    );
                }
            }
        }
    }
    Ok(())
}
pub fn normalization(runner: &mut Runner) -> Result<()> {
    normalization_type::<f32>(runner, |v| v as f32, f64::from, 3e-5)?;
    normalization_type::<f64>(runner, |v| v, |v| v, 2e-12)?;
    Ok(())
}
fn loss<T: MemoryValue + Copy + CrossEntropyKernel<I>, I: MemoryValue + Copy + ClassKernel>(
    runner: &mut Runner,
    convert: fn(f64) -> T,
    index: fn(u64) -> I,
    wide: fn(T) -> f64,
    tolerance: f64,
) -> Result<()> {
    for (rows, cols) in [(3usize, 5usize), (2, 1), (2, 257), (0, 4)] {
        let count = rows * cols;
        let x = (0..count)
            .map(|i| convert((i % 17) as f64 * 0.3 - 2.))
            .collect::<Vec<_>>();
        let labels = (0..rows).map(|i| index((i % cols) as u64)).collect::<Vec<_>>();
        let grad = (0..rows).map(|i| convert(i as f64 * 0.3 - 0.7)).collect::<Vec<_>>();
        for backward in [false, true] {
            check_wire(
                runner,
                &clumsy_kernels::REDUCE,
                if backward { T::BACKWARD } else { T::FORWARD },
                &[bytes(&x), bytes(&labels), bytes(&grad)],
                (if backward { count } else { rows }, rows as u64),
                (wide, Some(tolerance)),
                &[0, 1, 4, 2],
                |p| CrossEntropyArgs {
                    logits: Global::new(p[0] as *const T),
                    labels: Global::new(p[1] as *const I),
                    grad: Global::new(p[2] as *const T),
                    output: Global::new_mut(p[3] as *mut T),
                    rows: rows as u64,
                    cols: cols as u64,
                },
            )?;
        }
    }
    Ok(())
}
fn labels<I: MemoryValue + Copy + ClassKernel>(runner: &mut Runner, index: fn(u64) -> I) -> Result<()> {
    for values in [vec![index(0), index(2)], vec![index(2), index(u64::MAX)], vec![]] {
        check_wire(
            runner,
            &clumsy_kernels::REDUCE,
            I::VALIDATE,
            &[bytes(&values)],
            (1, 1),
            (|x: u64| x as f64, None),
            &[0, 2],
            |p| ClassArgs {
                labels: Global::new(p[0] as *const I),
                output: Global::new_mut(p[1] as *mut u64),
                rows: values.len() as u64,
                cols: 3,
            },
        )?;
    }
    Ok(())
}
fn dropout_type<T: MemoryValue + Copy + DropoutKernel>(
    runner: &mut Runner,
    convert: fn(f64) -> T,
    wide: fn(T) -> f64,
) -> Result<()>
where
    f64: CastImpl<T::Compute>,
{
    for (len, offset, p) in [
        (1usize, 0u64, 0.5f64),
        (7, 3, 0.25),
        (259, 5, 0.3),
        (0, 0, 0.3),
        (17, 0, 0.),
        (17, 0, 1.),
    ] {
        let values = (0..len)
            .map(|i| convert((i % 17) as f64 * 0.25 - 2.))
            .collect::<Vec<_>>();
        let cutoff = (p * 4_294_967_296.).ceil() as u64;
        let scale = if p == 1. { 0. } else { 1. / (1. - p) };
        let expected = check_wire(
            runner,
            &clumsy_kernels::DATA,
            T::KERNEL,
            &[bytes(&values)],
            (len, clumsy_compute::rng::groups(offset, len as u64, 4).unwrap()),
            (wide, None),
            &[0, 2],
            |a| DropoutArgs {
                source: Global::new(a[0] as *const T),
                output: Global::new_mut(a[1] as *mut T),
                len: len as u64,
                seed: 73,
                stream: 11,
                offset,
                cutoff,
                scale: scale.conv::<T::Compute>(),
            },
        )?;
        for (i, value) in expected.into_iter().enumerate() {
            let at = offset + i as u64;
            let word = clumsy_compute::rng::block(73, 11, at / 4)[at as usize % 4];
            if (word as f64) / 4_294_967_296. < p {
                assert_eq!(wide(value), 0.);
            }
        }
    }
    Ok(())
}
pub fn dropout(runner: &mut Runner) -> Result<()> {
    dropout_type::<f32>(runner, |v| v as f32, f64::from)?;
    dropout_type::<f64>(runner, |v| v, |v| v)?;
    dropout_type::<F16>(runner, |v| F16::from_f32(v as f32), |v| v.to_f32() as f64)?;
    dropout_type::<BF16>(runner, |v| BF16::from_f32(v as f32), |v| v.to_f32() as f64)?;
    Ok(())
}
pub fn run(runner: &mut Runner) -> Result<()> {
    macro_rules! index {
        ($I:ty) => {{
            labels::<$I>(runner, |i| i as $I)?;
            loss::<f32, $I>(runner, |v| v as f32, |i| i as $I, f64::from, 3e-5)?;
            loss::<f64, $I>(runner, |v| v, |i| i as $I, |v| v, 2e-12)?;
        }};
    }
    index!(u8);
    index!(u16);
    index!(u32);
    index!(i64);
    Ok(())
}

fn softmax_type<T: MemoryValue + Copy + RowKernel + RowBackwardKernel>(
    runner: &mut Runner,
    convert: fn(f64) -> T,
    wide: fn(T) -> f64,
    tolerance: f64,
) -> Result<()> {
    for (rows, cols) in [(1usize, 1usize), (3, 5), (2, 257), (0, 5), (1, 0)] {
        let count = rows * cols;
        let x = (0..count)
            .map(|i| convert((i % 17) as f64 * 0.3 - 2.))
            .collect::<Vec<_>>();
        let grad = (0..count)
            .map(|i| convert((i % 11) as f64 * 0.2 - 0.7))
            .collect::<Vec<_>>();
        let y = check_wire(
            runner,
            &clumsy_kernels::REDUCE,
            T::SOFTMAX,
            &[bytes(&x)],
            // Every forward softmax plan skips empty rows; the backward row plan runs them.
            (count, if cols == 0 { 0 } else { rows as u64 }),
            (wide, Some(tolerance)),
            &[0, 2],
            |p| RowArgs {
                source: Global::new(p[0] as *const T),
                output: Global::new_mut(p[1] as *mut T),
                rows: rows as u64,
                cols: cols as u64,
            },
        )?;
        check_wire(
            runner,
            &clumsy_kernels::REDUCE,
            T::SOFTMAX_BACKWARD,
            &[bytes(&y), bytes(&grad)],
            (count, rows as u64),
            (wide, Some(tolerance)),
            &[0, 1, 2],
            |p| SoftmaxGradArgs {
                values: Global::new(p[0] as *const T),
                grad: Global::new(p[1] as *const T),
                output: Global::new_mut(p[2] as *mut T),
                rows: rows as u64,
                cols: cols as u64,
            },
        )?;
    }
    Ok(())
}
pub fn softmax(runner: &mut Runner) -> Result<()> {
    softmax_type::<f32>(runner, |x| x as f32, f64::from, 1e-6)?;
    softmax_type::<f64>(runner, |x| x, |x| x, 1e-13)?;
    Ok(())
}
