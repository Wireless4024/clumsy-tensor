//! Conv2D catalogue coverage with an independent padded-array oracle. Native
//! and CPU dispatch share the production body; guards retain untouched sentinels.
use super::*;
use clumsy_compute::DynLayout;
use clumsy_kernels::conv::{
    Conv2dConfig,
    PreparedConv2d,
    arguments::{
        Conv2dArgs,
        ConvValue,
    },
};

fn reference<T: ConvValue>(runner: &mut Runner, convert: impl Fn(f64) -> T, wide: impl Fn(T) -> f64) -> Result<()>
where
    Conv2dArgs<T>: clumsy_compute::Entry,
{
    let cases = [
        ([2, 2, 4, 5], [3, 2, 2, 3], Conv2dConfig::default()),
        (
            [2, 4, 5, 7],
            [6, 2, 2, 3],
            Conv2dConfig {
                groups: 2,
                stride: [2, 3],
                dilation: [2, 1],
                padding: [[1, 2], [2, 1]],
            },
        ),
        (
            [1, 3, 4, 7],
            [6, 1, 3, 2],
            Conv2dConfig {
                groups: 3,
                stride: [1, 2],
                dilation: [1, 3],
                padding: [[2, 0], [1, 3]],
            },
        ),
        (
            [1, 2, 3, 5],
            [4, 1, 1, 1],
            Conv2dConfig {
                groups: 2,
                stride: [2, 3],
                dilation: [17, 1],
                padding: [[1, 0], [2, 1]],
            },
        ),
        ([1, 2, 3, 257], [2, 2, 2, 2], Conv2dConfig::default()),
        ([2, 0, 3, 4], [3, 0, 2, 2], Conv2dConfig::default()),
        (
            [2, 1, 0, 3],
            [2, 1, 2, 2],
            Conv2dConfig {
                padding: [[1, 1], [0, 0]],
                ..Default::default()
            },
        ),
        (
            [2, 1, 3, 0],
            [2, 1, 2, 2],
            Conv2dConfig {
                padding: [[0, 0], [1, 1]],
                ..Default::default()
            },
        ),
        ([0, 2, 3, 4], [3, 2, 2, 2], Conv2dConfig::default()),
        ([2, 2, 3, 4], [0, 2, 2, 2], Conv2dConfig::default()),
        ([1, 2, 2, 5], [3, 2, 3, 2], Conv2dConfig::default()),
        ([1, 2, 5, 2], [3, 2, 2, 3], Conv2dConfig::default()),
    ];
    let width = size_of::<T>();
    let prefix = 16 + width;
    for (shape, kernel, config) in cases {
        for layout_kind in 0..3 {
            let (sl, wl) = match layout_kind {
                0 => (DynLayout::contiguous(&shape)?, DynLayout::contiguous(&kernel)?),
                1 => (
                    DynLayout::strided(&shape, &[191, 1, 31, 4])?,
                    DynLayout::strided(&kernel, &[1, 101, 23, 5])?,
                ),
                _ => (
                    DynLayout::strided(&shape, &[0, 0, 0, 1])?,
                    DynLayout::strided(&kernel, &[0, 0, 0, 1])?,
                ),
            };
            let source = (0..sl.span_elements().max(1))
                .map(|i| convert((i % 5) as f64))
                .collect::<Vec<_>>();
            let weight = (0..wl.span_elements().max(1))
                .map(|i| convert((i % 3) as f64))
                .collect::<Vec<_>>();
            let [[top, bottom], [left, right]] = config.padding;
            let ph = shape[2] + top + bottom;
            let pw = shape[3] + left + right;
            let mut padded_input = vec![0f64; shape[0] * shape[1] * ph * pw];
            for b in 0..shape[0] {
                for c in 0..shape[1] {
                    for y in 0..shape[2] {
                        for x in 0..shape[3] {
                            padded_input[((b * shape[1] + c) * ph + y + top) * pw + x + left] =
                                wide(source[b * sl.stride(0) + c * sl.stride(1) + y * sl.stride(2) + x * sl.stride(3)]);
                        }
                    }
                }
            }
            let ys = (0..ph)
                .step_by(config.stride[0])
                .take_while(|at| at + (kernel[2] - 1) * config.dilation[0] < ph)
                .collect::<Vec<_>>();
            let xs = (0..pw)
                .step_by(config.stride[1])
                .take_while(|at| at + (kernel[3] - 1) * config.dilation[1] < pw)
                .collect::<Vec<_>>();
            let mut wanted = Vec::new();
            for b in 0..shape[0] {
                for c in 0..kernel[0] {
                    for &y in &ys {
                        for &x in &xs {
                            let group = c / (kernel[0] / config.groups);
                            let mut sum = 0f64;
                            for ky in 0..kernel[2] {
                                for kx in 0..kernel[3] {
                                    for ic in 0..kernel[1] {
                                        sum += padded_input[((b * shape[1] + group * kernel[1] + ic) * ph
                                            + y
                                            + ky * config.dilation[0])
                                            * pw
                                            + x
                                            + kx * config.dilation[1]]
                                            * wide(
                                                weight[c * wl.stride(0)
                                                    + ic * wl.stride(1)
                                                    + ky * wl.stride(2)
                                                    + kx * wl.stride(3)],
                                            );
                                    }
                                }
                            }
                            wanted.push(convert(sum));
                        }
                    }
                }
            }
            let prepared = PreparedConv2d::new(&sl, &wl, config)?;
            assert!(
                prepared
                    .output_layout()
                    .dims()
                    .eq([shape[0], kernel[0], ys.len(), xs.len()])
            );
            let len = wanted.len();
            assert_eq!(len, prepared.output_layout().numel());
            let initial = padded(prefix + len * width + 17, 0xa7);
            let mut expected = initial.clone();
            let mut x = padded(prefix + source.len() * width + 17, 0x53);
            x[prefix..prefix + source.len() * width].copy_from_slice(&bytes(&source));
            let mut w = padded(prefix + weight.len() * width + 17, 0x67);
            w[prefix..prefix + weight.len() * width].copy_from_slice(&bytes(&weight));
            unsafe {
                <Conv2dArgs<T> as clumsy_compute::Entry>::KERNEL.dispatch(prepared.bind(
                    x.as_ptr().add(prefix).cast::<T>(),
                    w.as_ptr().add(prefix).cast::<T>(),
                    expected.as_mut_ptr().add(prefix).cast::<T>(),
                ));
            }
            runner.bytes(&expected[..prefix], &initial[..prefix], "CPU Conv2D prefix");
            runner.bytes(
                &expected[prefix + len * width..],
                &initial[prefix + len * width..],
                "CPU Conv2D suffix",
            );
            runner.bytes(
                &expected[prefix..prefix + len * width],
                &bytes(&wanted),
                "Conv2D padded-array oracle",
            );
            let output = runner.dispatch(
                &clumsy_kernels::CONV,
                <Conv2dArgs<T> as clumsy_compute::Entry>::KERNEL,
                &[(0, x.clone()), (1, w.clone()), (2, initial.clone())],
                &[],
                &[Step { work: len as u64 }, Step { work: len as u64 }],
                |_, p, _| {
                    prepared.bind(
                        (p[0] + prefix) as *const T,
                        (p[1] + prefix) as *const T,
                        (p[2] + prefix) as *mut T,
                    )
                },
            )?;
            runner.bytes(&output[0], &x, "Conv2D source unchanged");
            runner.bytes(&output[1], &w, "Conv2D weights unchanged");
            runner.bytes(&output[2][..prefix], &initial[..prefix], "native Conv2D prefix");
            runner.bytes(
                &output[2][prefix + len * width..],
                &initial[prefix + len * width..],
                "native Conv2D suffix",
            );
            runner.bytes(&output[2], &expected, "native Conv2D shared CPU body");
        }
    }
    Ok(())
}
pub fn run(runner: &mut Runner) -> Result<()> {
    let before = runner.dispatches;
    reference::<f32>(runner, |x| x as f32, f64::from)?;
    reference::<f64>(runner, |x| x, |x| x)?;
    reference::<F16>(runner, |x| F16::from_f32(x as f32), |x| x.to_f32() as f64)?;
    reference::<BF16>(runner, |x| BF16::from_f32(x as f32), |x| x.to_f32() as f64)?;
    reference::<u8>(runner, |x| x as u8, f64::from)?;
    reference::<u16>(runner, |x| x as u16, f64::from)?;
    reference::<u32>(runner, |x| x as u32, f64::from)?;
    reference::<i64>(runner, |x| x as i64, |x| x as f64)?;
    eprintln!("Conv2D: {} nonempty dispatches", runner.dispatches - before);
    Ok(())
}
