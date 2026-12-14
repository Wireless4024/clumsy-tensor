//! Every Conv1D export: shared CPU body, independent padded-array oracle, native
//! output, immutable inputs and guards. No throughput qualification.
use super::*;
use clumsy_compute::DynLayout;
use clumsy_kernels::conv::{
    Conv1dConfig,
    Conv1dPadding,
    PreparedConv1d,
    arguments::{
        Conv1dArgs,
        ConvValue,
    },
};

fn reference<T: ConvValue>(runner: &mut Runner, convert: impl Fn(f64) -> T, wide: impl Fn(T) -> f64) -> Result<()>
where
    Conv1dArgs<T>: clumsy_compute::Entry,
{
    let cases = [
        ([2, 2, 7], [3, 2, 3], Conv1dConfig::default()),
        (
            [2, 4, 9],
            [6, 2, 2],
            Conv1dConfig {
                groups: 2,
                stride: 2,
                dilation: 2,
                padding: Conv1dPadding::Explicit([1, 2]),
            },
        ),
        (
            [1, 4, 7],
            [8, 1, 3],
            Conv1dConfig {
                groups: 4,
                stride: 2,
                dilation: 3,
                padding: Conv1dPadding::Causal,
            },
        ),
        (
            [1, 2, 5],
            [4, 1, 1],
            Conv1dConfig {
                groups: 2,
                stride: 3,
                dilation: 17,
                padding: Conv1dPadding::Explicit([2, 1]),
            },
        ),
        (
            [1, 2, 257],
            [2, 2, 2],
            Conv1dConfig {
                padding: Conv1dPadding::Causal,
                ..Default::default()
            },
        ),
        ([2, 0, 5], [3, 0, 2], Conv1dConfig::default()),
        (
            [3, 1, 0],
            [2, 1, 2],
            Conv1dConfig {
                padding: Conv1dPadding::Explicit([1, 2]),
                ..Default::default()
            },
        ),
        ([0, 2, 5], [3, 2, 2], Conv1dConfig::default()),
        ([2, 2, 5], [0, 2, 2], Conv1dConfig::default()),
        ([1, 2, 2], [3, 2, 4], Conv1dConfig::default()),
    ];
    let width = size_of::<T>();
    let prefix = 16 + width;
    for (shape, kernel, config) in cases {
        for layout_kind in 0..3 {
            let (source_layout, weight_layout) = match layout_kind {
                0 => (DynLayout::contiguous(&shape)?, DynLayout::contiguous(&kernel)?),
                1 => (
                    DynLayout::strided(&shape, &[53, 1, 6])?,
                    DynLayout::strided(&kernel, &[1, 37, 8])?,
                ),
                _ => (
                    DynLayout::strided(&shape, &[0, 0, 1])?,
                    DynLayout::strided(&kernel, &[0, 0, 1])?,
                ),
            };
            let source = (0..source_layout.span_elements().max(1))
                .map(|i| convert((i % 6) as f64))
                .collect::<Vec<_>>();
            let weight = (0..weight_layout.span_elements().max(1))
                .map(|i| convert((i % 3) as f64))
                .collect::<Vec<_>>();
            // Independent finite oracle: populate zero padding first, then slide
            // complete windows. Small integer-valued operands make all stores exact.
            let effective = (kernel[2] - 1) * config.dilation + 1;
            let [left, right] = match config.padding {
                Conv1dPadding::Explicit(p) => p,
                Conv1dPadding::Causal => [effective - 1, 0],
            };
            let padded_len = shape[2] + left + right;
            let mut padded_input = vec![0f64; shape[0] * shape[1] * padded_len];
            for b in 0..shape[0] {
                for c in 0..shape[1] {
                    for x in 0..shape[2] {
                        padded_input[(b * shape[1] + c) * padded_len + left + x] = wide(
                            source[b * source_layout.stride(0)
                                + c * source_layout.stride(1)
                                + x * source_layout.stride(2)],
                        );
                    }
                }
            }
            let starts = (0..padded_len)
                .step_by(config.stride)
                .take_while(|&at| at + effective <= padded_len)
                .collect::<Vec<_>>();
            let mut wanted = Vec::new();
            for b in 0..shape[0] {
                for c in 0..kernel[0] {
                    for &at in &starts {
                        let group = c / (kernel[0] / config.groups);
                        let mut sum = 0f64;
                        for tap in 0..kernel[2] {
                            for ic in 0..kernel[1] {
                                sum += padded_input
                                    [(b * shape[1] + group * kernel[1] + ic) * padded_len + at + tap * config.dilation]
                                    * wide(
                                        weight[c * weight_layout.stride(0)
                                            + ic * weight_layout.stride(1)
                                            + tap * weight_layout.stride(2)],
                                    );
                            }
                        }
                        wanted.push(convert(sum));
                    }
                }
            }
            let prepared = PreparedConv1d::new(&source_layout, &weight_layout, config)?;
            assert!(prepared.output_layout().dims().eq([shape[0], kernel[0], starts.len()]));
            let len = wanted.len();
            assert_eq!(len, prepared.output_layout().numel());
            let initial = padded(prefix + len * width + 17, 0xa7);
            let mut expected = initial.clone();
            let mut x = padded(prefix + source.len() * width + 17, 0x53);
            x[prefix..prefix + source.len() * width].copy_from_slice(&bytes(&source));
            let mut w = padded(prefix + weight.len() * width + 17, 0x67);
            w[prefix..prefix + weight.len() * width].copy_from_slice(&bytes(&weight));
            unsafe {
                <Conv1dArgs<T> as clumsy_compute::Entry>::KERNEL.dispatch(prepared.bind(
                    x.as_ptr().add(prefix).cast::<T>(),
                    w.as_ptr().add(prefix).cast::<T>(),
                    expected.as_mut_ptr().add(prefix).cast::<T>(),
                ));
            }
            runner.bytes(&expected[..prefix], &initial[..prefix], "CPU conv prefix");
            runner.bytes(
                &expected[prefix + len * width..],
                &initial[prefix + len * width..],
                "CPU conv suffix",
            );
            runner.bytes(
                &expected[prefix..prefix + len * width],
                &bytes(&wanted),
                "conv padded-array oracle",
            );
            let output = runner.dispatch(
                &clumsy_kernels::CONV,
                <Conv1dArgs<T> as clumsy_compute::Entry>::KERNEL,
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
            runner.bytes(&output[0], &x, "conv input unchanged");
            runner.bytes(&output[1], &w, "conv weights unchanged");
            runner.bytes(&output[2][..prefix], &initial[..prefix], "native conv prefix");
            runner.bytes(
                &output[2][prefix + len * width..],
                &initial[prefix + len * width..],
                "native conv suffix",
            );
            runner.bytes(&output[2], &expected, "native conv shared CPU reference");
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
    eprintln!("Conv1D: {} nonempty dispatches", runner.dispatches - before);
    Ok(())
}
