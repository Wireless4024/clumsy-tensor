//! NN random generation and matmul, the AdamW optimizer step and a unary VJP on
//! the native owners, held against the shared CPU entries and closed forms.
use super::*;
use clumsy_compute::memory::Global;
use clumsy_compute::rng;
use clumsy_kernels_nn::arguments::{
    MatmulKernel,
    WideMatmulArgs,
};
use clumsy_kernels_optim::{
    AdamWConfig,
    arguments::AdamWArgs,
};

fn read<T: Copy>(bytes: &[u8]) -> T {
    assert_eq!(bytes.len(), size_of::<T>());
    unsafe { bytes.as_ptr().cast::<T>().read_unaligned() }
}
fn normal32(w: [u32; 4], lane: usize) -> f64 {
    let a = (w[2 * (lane / 2)] as i32) as f32 * 2f32.powi(-31) + 2f32.powi(-32);
    let u = w[2 * (lane / 2) + 1] as f32 * 2f32.powi(-32) + 2f32.powi(-33);
    let (sin, cos) = (std::f64::consts::PI * f64::from(a)).sin_cos();
    (-2. * f64::from(u).ln()).sqrt() * if lane % 2 == 0 { sin } else { cos }
}
fn normal64(w: [u32; 4], lane: usize) -> f64 {
    let a = (rng::join(w[0], w[1]) as i64) as f64 * 2f64.powi(-63) + 2f64.powi(-64);
    let u = rng::join(w[2], w[3]) as f64 * 2f64.powi(-64) + 2f64.powi(-65);
    let (sin, cos) = (std::f64::consts::PI * a).sin_cos();
    (-2. * u.ln()).sqrt() * if lane == 0 { sin } else { cos }
}
fn random<T: RandomKernel + Copy>(
    runner: &mut Runner,
    convert: impl Fn(f64) -> T,
    wide: impl Fn(T) -> f64,
    uniform: impl Fn([u32; 4], usize) -> f64,
    normal_sample: impl Fn([u32; 4], usize) -> f64,
    tolerance: f64,
) -> Result<Vec<T>>
where
    T::Compute: From<u8>,
{
    let width = size_of::<T>();
    let prefix = 16 + width;
    let seed = 0x123456789abcdef0;
    let stream = 0x100000001;
    let mut samples = Vec::new();
    for normal in [false, true] {
        for len in [0usize, 1, 17, 257] {
            for offset in [
                0u64,
                1,
                3,
                4 * u32::MAX as u64 - 3,
                u64::MAX - len.saturating_sub(1) as u64,
            ] {
                let initial = padded(prefix + len * width + 17, 0xa7);
                let run = |runner: &mut Runner, partitions: &[(usize, usize)]| -> Result<Vec<u8>> {
                    let steps = partitions
                        .iter()
                        .map(|&(first, count)| Step {
                            work: rng::groups(offset + first as u64, count as u64, T::LANES).unwrap(),
                        })
                        .collect::<Vec<_>>();
                    let output = if normal {
                        runner.dispatch(
                            &clumsy_kernels::DATA,
                            T::NORMAL,
                            &[(2, initial.clone())],
                            &[],
                            &steps,
                            |step, p, _| {
                                let (first, count) = partitions[step];
                                NormalArgs {
                                    output: Global::new_mut((p[0] + prefix + first * width) as *mut T),
                                    len: count as u64,
                                    seed,
                                    stream,
                                    offset: offset + first as u64,
                                    mean: 0.into(),
                                    std: 1.into(),
                                }
                            },
                        )?
                    } else {
                        runner.dispatch(
                            &clumsy_kernels::DATA,
                            T::UNIFORM,
                            &[(2, initial.clone())],
                            &[],
                            &steps,
                            |step, p, _| {
                                let (first, count) = partitions[step];
                                UniformArgs {
                                    output: Global::new_mut((p[0] + prefix + first * width) as *mut T),
                                    len: count as u64,
                                    seed,
                                    stream,
                                    offset: offset + first as u64,
                                    min: 0.into(),
                                    max: 1.into(),
                                }
                            },
                        )?
                    };
                    Ok(output.into_iter().next().unwrap())
                };
                let whole = run(runner, &[(0, len)])?;
                let first = len / 2 + usize::from(len > 0);
                let partitions = if first < len {
                    vec![(0, first), (first, len - first)]
                } else {
                    vec![(0, len)]
                };
                let split = run(runner, &partitions)?;
                runner.bytes(&split, &whole, "partitioned RNG");
                runner.bytes(&whole[..prefix], &initial[..prefix], "RNG prefix");
                runner.bytes(
                    &whole[prefix + len * width..],
                    &initial[prefix + len * width..],
                    "RNG suffix",
                );
                for (i, actual) in whole[prefix..prefix + len * width].chunks_exact(width).enumerate() {
                    let logical = offset + i as u64;
                    let words = rng::block(seed, stream, logical / T::LANES);
                    let lane = (logical % T::LANES) as usize;
                    let value = read::<T>(actual);
                    samples.push(value);
                    if normal {
                        runner.close(
                            wide(value),
                            normal_sample(words, lane),
                            tolerance,
                            &format!("normal scalar oracle offset={offset} sample={i} words={words:08x?} lane={lane}"),
                        );
                    } else {
                        runner.bytes(actual, &bytes(&[convert(uniform(words, lane))]), "unit uniform bits");
                    }
                }
            }
        }
    }
    Ok(samples)
}

fn matmul<T: MatmulKernel + Copy>(
    runner: &mut Runner,
    convert: impl Fn(f64) -> T,
    wide: impl Fn(T) -> f64,
) -> Result<()> {
    let width = size_of::<T>();
    let prefix = 16 + width;
    for case in 0..6 {
        let (m, n, k, dims) = match case {
            0 => (2usize, 2usize, 3usize, vec![]),
            1 => (3, 7, 5, vec![]),
            2 => (3, 23, 5, vec![2u64, 2, 2, 1, 1]),
            3 => (3, 171, 0, vec![]),
            4 => (0, 7, 5, vec![]),
            _ => (1, 1, 1, vec![]),
        };
        let batches = dims.iter().product::<u64>() as usize;
        let len = batches * m * n;
        let lhs_strides = if case == 1 { [1, 5] } else { [k as u64, 1] };
        let rhs_strides = if case == 1 { [11, 1] } else { [n as u64, 1] };
        let lhs_span =
            (m.saturating_sub(1) * lhs_strides[0] as usize + k.saturating_sub(1) * lhs_strides[1] as usize + 1).max(1);
        let rhs_span =
            (k.saturating_sub(1) * rhs_strides[0] as usize + n.saturating_sub(1) * rhs_strides[1] as usize + 1).max(1);
        let mut lhs_batch = vec![0u64; dims.len()];
        let mut rhs_batch = lhs_batch.clone();
        if case == 2 {
            lhs_batch[0] = lhs_span as u64;
            rhs_batch[1] = rhs_span as u64;
        }
        let mut a: Vec<f64> = (0..lhs_span * 2).map(|i| (i % 11) as f64 - 5.).collect();
        let mut b: Vec<f64> = (0..rhs_span * 2).map(|i| (i % 7) as f64 + 1.).collect();
        if case == 0 {
            a[..6].copy_from_slice(&[1., 2., 3., 4., 5., 6.]);
            b[..6].copy_from_slice(&[7., 8., 9., 10., 11., 12.]);
        }
        if case == 5 {
            a[0] = 0.;
            b[0] = f64::INFINITY;
        }
        let mut expected = Vec::new();
        for batch in 0..batches {
            let mut coordinate = batch;
            let mut a_base = 0;
            let mut b_base = 0;
            for axis in (0..dims.len()).rev() {
                let index = coordinate % dims[axis] as usize;
                coordinate /= dims[axis] as usize;
                a_base += index * lhs_batch[axis] as usize;
                b_base += index * rhs_batch[axis] as usize;
            }
            for row in 0..m {
                for column in 0..n {
                    let mut sum = 0.;
                    for inner in 0..k {
                        sum += a[a_base + row * lhs_strides[0] as usize + inner * lhs_strides[1] as usize]
                            * b[b_base + inner * rhs_strides[0] as usize + column * rhs_strides[1] as usize];
                    }
                    expected.push(sum);
                }
            }
        }
        if case == 0 {
            assert_eq!(expected, [58., 64., 139., 154.]);
        }
        let a = bytes(&a.into_iter().map(&convert).collect::<Vec<_>>());
        let b = bytes(&b.into_iter().map(&convert).collect::<Vec<_>>());
        let mut lhs = padded(prefix + a.len() + 17, 0x53);
        lhs[prefix..prefix + a.len()].copy_from_slice(&a);
        let mut rhs = padded(prefix + b.len() + 17, 0x67);
        rhs[prefix..prefix + b.len()].copy_from_slice(&b);
        let initial = padded(prefix + len * width + 17, 0xa7);
        let metadata = bytes(&[dims.clone(), lhs_batch, rhs_batch].concat());
        let args = WideMatmulArgs::<T> {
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
        };
        let output = runner.dispatch(
            &clumsy_kernels::NN,
            T::KERNEL,
            &[(0, lhs.clone()), (1, rhs.clone()), (2, initial.clone())],
            &metadata,
            &[Step { work: len as u64 }],
            |_, p, axes| WideMatmulArgs {
                lhs: Global::new((p[0] + prefix) as *const T),
                rhs: Global::new((p[1] + prefix) as *const T),
                output: Global::new_mut((p[2] + prefix) as *mut T),
                axes: Global::new(axes as *const u64),
                ..args
            },
        )?;
        runner.bytes(&output[0], &lhs, "matmul lhs");
        runner.bytes(&output[1], &rhs, "matmul rhs");
        runner.bytes(&output[2][..prefix], &initial[..prefix], "matmul prefix");
        runner.bytes(
            &output[2][prefix + len * width..],
            &initial[prefix + len * width..],
            "matmul suffix",
        );
        for (actual, expected) in output[2][prefix..prefix + len * width]
            .chunks_exact(width)
            .zip(expected)
        {
            runner.close(
                wide(read::<T>(actual)),
                expected,
                0.,
                "matmul independent scalar oracle",
            );
            if k == 0 {
                runner.bytes(actual, &bytes(&[convert(0.)]), "empty K positive zero");
            }
        }
    }
    Ok(())
}

fn adamw(runner: &mut Runner) -> Result<()> {
    let config = AdamWConfig {
        nesterov: false,
        learning_rate: 0.1,
        beta1: 0.5,
        beta2: 0.25,
        epsilon: 1.,
        weight_decay: 0.2,
    };
    let prefix = 20;
    let width = 4;
    for len in [0usize, 1, 17, 257] {
        let mut p: Vec<f64> = (0..len).map(|i| 2. + (i % 7) as f64 * 0.25).collect();
        let mut first = vec![0.; len];
        let mut second = vec![0.; len];
        let gradients: Vec<f32> = (0..3)
            .flat_map(|step| (0..len).map(move |i| [3., -1., 2.][step] + (i % 5) as f32 * 0.125))
            .collect();
        let packed = |values: &[f32]| {
            let mut storage = padded(prefix + values.len() * width + 17, 0xa7);
            storage[prefix..prefix + values.len() * width].copy_from_slice(&bytes(values));
            storage
        };
        let initial = [
            (0, packed(&p.iter().map(|&x| x as f32).collect::<Vec<_>>())),
            (1, packed(&vec![0.; len])),
            (2, packed(&vec![0.; len])),
            (4, packed(&gradients)),
        ];
        let steps: Vec<_> = (0..3).map(|_| Step { work: len as u64 }).collect();
        let output = runner.dispatch(
            &clumsy_kernels::OPTIM,
            clumsy_kernels_optim::exports::clumsy_adamw_f32::TYPED,
            &initial,
            &[],
            &steps,
            |step, address, _| AdamWArgs {
                parameter: Global::new_mut((address[0] + prefix) as *mut f32),
                first: Global::new_mut((address[1] + prefix) as *mut f32),
                second: Global::new_mut((address[2] + prefix) as *mut f32),
                gradient: Global::new((address[3] + prefix + step * len * width) as *const f32),
                len: len as u64,
                coefficients: config.prepare(step as u64 + 1).unwrap(),
            },
        )?;
        for step in 0..3 {
            for i in 0..len {
                let g = f64::from(gradients[step * len + i]);
                first[i] = 0.5 * first[i] + 0.5 * g;
                second[i] = 0.25 * second[i] + 0.75 * g * g;
                let corrected_m = first[i] / (1. - 0.5f64.powi(step as i32 + 1));
                let corrected_v = second[i] / (1. - 0.25f64.powi(step as i32 + 1));
                p[i] = p[i] * (1. - 0.1 * 0.2) - 0.1 * corrected_m / (corrected_v.sqrt() + 1.);
                if step == 0 && i == 0 {
                    assert!((p[i] - 377. / 200.).abs() < 1e-15);
                    assert_eq!((first[i], second[i]), (1.5, 6.75));
                }
            }
        }
        for (binding, expected) in [p, first, second].iter().enumerate() {
            runner.bytes(
                &output[binding][..prefix],
                &initial[binding].1[..prefix],
                "AdamW prefix",
            );
            runner.bytes(
                &output[binding][prefix + len * width..],
                &initial[binding].1[prefix + len * width..],
                "AdamW suffix",
            );
            for (actual, &expected) in output[binding][prefix..prefix + len * width]
                .chunks_exact(width)
                .zip(expected)
            {
                runner.close(
                    f64::from(read::<f32>(actual)),
                    expected,
                    2e-6 * (1. + expected.abs()),
                    "queued AdamW recurrence",
                );
            }
        }
        runner.bytes(&output[3], &initial[3].1, "AdamW gradient");
    }
    Ok(())
}

fn backward(runner: &mut Runner) -> Result<()> {
    use clumsy_compute::ops::UMul;
    use clumsy_kernels_unary::backward::BackwardArgs;
    use clumsy_kernels_unary::backward::BackwardKernel;
    use clumsy_kernels_unary::backward::WriteMode;
    let kernel = <UMul<f32> as BackwardKernel<f32>>::BACKWARD;
    let prefix = 20;
    for len in [0usize, 1, 17, 257] {
        for stride in [1usize, 2] {
            let gradient: Vec<f32> = (0..len * stride).map(|i| (i as i32 % 17 - 8) as f32 * 0.25).collect();
            let mut source = padded(prefix + gradient.len() * 4 + 17, 0x53);
            source[prefix..prefix + gradient.len() * 4].copy_from_slice(&bytes(&gradient));
            let mut initial = padded(prefix + len * 4 + 17, 0xa7);
            initial[prefix..prefix + len * 4].copy_from_slice(&bytes(&vec![f32::NAN; len]));
            let mut expected = initial.clone();
            expected[prefix..prefix + len * 4]
                .copy_from_slice(&bytes(&(0..len).map(|i| 4. * gradient[i * stride]).collect::<Vec<_>>()));
            let axes = [len as u64, 0, 0, stride as u64];
            let metadata = bytes(&axes);
            let args = BackwardArgs::<f32, f32> {
                input: Global::new(std::ptr::null()),
                output: Global::new(std::ptr::null()),
                gradient: Global::new(std::ptr::null()),
                destination: Global::new_mut(std::ptr::null_mut()),
                axes: clumsy_compute::element::packet::Axes::external(Global::new(std::ptr::null()), 1),
                len: len as u64,
                parameter: 2.,
                mode: WriteMode::Overwrite,
            };
            let steps = [Step { work: len as u64 }, Step { work: len as u64 }];
            let saved = padded(4, 0x53);
            let output = runner.dispatch(
                &clumsy_kernels::UNARY,
                kernel,
                &[
                    (0, saved.clone()),
                    (1, saved.clone()),
                    (4, source.clone()),
                    (2, initial),
                ],
                &metadata,
                &steps,
                |step, p, axes| BackwardArgs {
                    input: Global::new(p[0] as *const f32),
                    output: Global::new(p[1] as *const f32),
                    gradient: Global::new((p[2] + prefix) as *const f32),
                    destination: Global::new_mut((p[3] + prefix) as *mut f32),
                    axes: args.axes.with_metadata(Global::new(axes as *const u64)),
                    mode: if step == 0 {
                        WriteMode::Overwrite
                    } else {
                        WriteMode::Add
                    },
                    ..args
                },
            )?;
            runner.bytes(&output[0], &saved, "backward saved input");
            runner.bytes(&output[1], &saved, "backward saved output");
            runner.bytes(&output[2], &source, "backward gradient source");
            runner.bytes(&output[3], &expected, "backward overwrite then accumulation");
        }
    }
    Ok(())
}

pub fn run(runner: &mut Runner) -> Result<()> {
    let single = random::<f32>(
        runner,
        |x| x as f32,
        f64::from,
        |w, lane| (w[lane] >> 8) as f64 * 2f64.powi(-24),
        normal32,
        1e-5,
    )?;
    let narrow = random::<BF16>(
        runner,
        |x| BF16::from_f32(x as f32),
        |x| f64::from(x.to_f32()),
        |w, lane| (w[lane] >> 8) as f64 * 2f64.powi(-24),
        normal32,
        0.03125,
    )?;
    for (wide, narrow) in single.into_iter().zip(narrow) {
        runner.bytes(
            &bytes(&[BF16::from_f32(wide)]),
            &bytes(&[narrow]),
            "same-backend BF16 rounding",
        );
    }
    random::<f64>(
        runner,
        |x| x,
        |x| x,
        |w, lane| (rng::join(w[2 * lane], w[2 * lane + 1]) >> 11) as f64 * 2f64.powi(-53),
        normal64,
        2e-12,
    )?;
    matmul::<f64>(runner, |x| x, |x| x)?;
    matmul::<f32>(runner, |x| x as f32, f64::from)?;
    adamw(runner)?;
    backward(runner)
}
