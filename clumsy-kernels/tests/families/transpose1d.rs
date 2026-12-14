//! Every transposed Conv1D export: input-scatter oracle, shared CPU body and
//! native output, untouched input/guard bytes, and repeated output writes.
use super::*;
use clumsy_compute::DynLayout;
use clumsy_kernels::conv::{
    ConvTranspose1dConfig as Config,
    PreparedConvTranspose1d,
    arguments::{
        ConvTranspose1dArgs,
        ConvValue,
    },
};

fn reference<T: ConvValue>(runner: &mut Runner, convert: impl Fn(f64) -> T, wide: impl Fn(T) -> f64) -> Result<()>
where
    ConvTranspose1dArgs<T>: clumsy_compute::Entry,
{
    let cases = [
        ([2, 2, 4], [2, 3, 3], Config::default()),
        (
            [2, 4, 5],
            [4, 3, 3],
            Config {
                groups: 2,
                stride: 3,
                dilation: 2,
                padding: [1, 2],
                output_padding: 2,
            },
        ),
        (
            [1, 3, 4],
            [3, 2, 2],
            Config {
                groups: 3,
                stride: 2,
                dilation: 3,
                padding: [2, 1],
                output_padding: 1,
            },
        ),
        (
            [2, 2, 3],
            [2, 3, 3],
            Config {
                dilation: 3,
                output_padding: 2,
                padding: [1, 2],
                ..Default::default()
            },
        ),
        (
            [1, 2, 257],
            [2, 2, 2],
            Config {
                stride: 2,
                ..Default::default()
            },
        ),
        (
            [2, 0, 3],
            [0, 2, 2],
            Config {
                groups: 2,
                ..Default::default()
            },
        ),
        (
            [1, 1, 3],
            [1, 2, 1],
            Config {
                stride: 4,
                output_padding: 3,
                ..Default::default()
            },
        ),
        (
            [1, 1, 3],
            [1, 1, 3],
            Config {
                stride: 2,
                padding: [1, 1],
                output_padding: 1,
                ..Default::default()
            },
        ),
        (
            [2, 1, 0],
            [1, 2, 3],
            Config {
                stride: 2,
                output_padding: 1,
                ..Default::default()
            },
        ),
        ([0, 2, 3], [2, 3, 2], Config::default()),
        ([2, 2, 3], [2, 0, 2], Config::default()),
        (
            [1, 2, 3],
            [2, 3, 2],
            Config {
                padding: [7, 0],
                ..Default::default()
            },
        ),
    ];
    let width = size_of::<T>();
    let prefix = 16 + width;
    for (shape, kernel, c) in cases {
        for layout_kind in 0..3 {
            let (sl, wl) = match layout_kind {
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
            let source = (0..sl.span_elements().max(1))
                .map(|i| convert((i % 5) as f64))
                .collect::<Vec<_>>();
            let weight = (0..wl.span_elements().max(1))
                .map(|i| convert((i % 3) as f64))
                .collect::<Vec<_>>();
            // Independent input-directed scatter into an expanded zero-filled row.
            // Small integer values are exact in all eight supported dtypes.
            let co = kernel[1] * c.groups;
            let span = if shape[2] == 0 {
                0
            } else {
                (shape[2] - 1) * c.stride + (kernel[2] - 1) * c.dilation + 1 + c.output_padding
            };
            let length = span.saturating_sub(c.padding[0] + c.padding[1]);
            let mut full = vec![0f64; shape[0] * co * span];
            for b in 0..shape[0] {
                for ic in 0..shape[1] {
                    for at in 0..shape[2] {
                        for oc in 0..kernel[1] {
                            for tap in 0..kernel[2] {
                                let group = ic / (shape[1] / c.groups);
                                let out = at * c.stride + tap * c.dilation;
                                full[(b * co + group * kernel[1] + oc) * span + out] +=
                                    wide(source[b * sl.stride(0) + ic * sl.stride(1) + at * sl.stride(2)])
                                        * wide(weight[ic * wl.stride(0) + oc * wl.stride(1) + tap * wl.stride(2)]);
                            }
                        }
                    }
                }
            }
            let mut wanted = Vec::new();
            for b in 0..shape[0] {
                for oc in 0..co {
                    for at in 0..length {
                        wanted.push(convert(full[(b * co + oc) * span + c.padding[0] + at]));
                    }
                }
            }
            let prepared = PreparedConvTranspose1d::new(&sl, &wl, c)?;
            assert!(prepared.output_layout().dims().eq([shape[0], co, length]));
            let len = wanted.len();
            assert_eq!(len, prepared.output_layout().numel());
            let initial = padded(prefix + len * width + 17, 0xa7);
            let mut expected = initial.clone();
            let mut x = padded(prefix + source.len() * width + 17, 0x53);
            x[prefix..prefix + source.len() * width].copy_from_slice(&bytes(&source));
            let mut w = padded(prefix + weight.len() * width + 17, 0x67);
            w[prefix..prefix + weight.len() * width].copy_from_slice(&bytes(&weight));
            unsafe {
                <ConvTranspose1dArgs<T> as clumsy_compute::Entry>::KERNEL.dispatch(prepared.bind(
                    x.as_ptr().add(prefix).cast::<T>(),
                    w.as_ptr().add(prefix).cast::<T>(),
                    expected.as_mut_ptr().add(prefix).cast::<T>(),
                ));
            }
            runner.bytes(&expected[..prefix], &initial[..prefix], "CPU transpose prefix");
            runner.bytes(
                &expected[prefix + len * width..],
                &initial[prefix + len * width..],
                "CPU transpose suffix",
            );
            runner.bytes(
                &expected[prefix..prefix + len * width],
                &bytes(&wanted),
                "transpose input-scatter oracle",
            );
            let output = runner.dispatch(
                &clumsy_kernels::CONV,
                <ConvTranspose1dArgs<T> as clumsy_compute::Entry>::KERNEL,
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
            runner.bytes(&output[0], &x, "transpose source unchanged");
            runner.bytes(&output[1], &w, "transpose weight unchanged");
            runner.bytes(&output[2][..prefix], &initial[..prefix], "native transpose prefix");
            runner.bytes(
                &output[2][prefix + len * width..],
                &initial[prefix + len * width..],
                "native transpose suffix",
            );
            runner.bytes(&output[2], &expected, "native transpose shared CPU body");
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
    eprintln!("ConvTranspose1D: {} nonempty dispatches", runner.dispatches - before);
    Ok(())
}
