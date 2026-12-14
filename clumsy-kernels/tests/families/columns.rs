//! Exact extraction and deterministic overlap summation through all sixteen
//! native entries. Independent window scatter and immutable output guards.
use super::*;
use clumsy_compute::DynLayout;
use clumsy_kernels::conv::{
    Patch2dConfig,
    PreparedColumns,
    columns::{
        ColumnValue,
        ColumnsArgs,
        Fold,
        Unfold,
    },
};

fn reference<T: ColumnValue>(runner: &mut Runner, convert: impl Fn(f64) -> T, wide: impl Fn(T) -> f64) -> Result<()>
where
    ColumnsArgs<T>: clumsy_compute::Entry<Fold> + clumsy_compute::Entry<Unfold>,
{
    for (shape, c) in [
        ([2, 2, 3, 4], Patch2dConfig::new([2, 2])),
        (
            [1, 2, 5, 7],
            Patch2dConfig {
                kernel: [2, 3],
                stride: [2, 3],
                dilation: [2, 1],
                padding: [[1, 2], [2, 1]],
            },
        ),
        ([1, 1, 3, 257], Patch2dConfig::new([2, 2])),
        (
            [2, 1, 0, 3],
            Patch2dConfig {
                padding: [[1, 1], [0, 0]],
                ..Patch2dConfig::new([2, 2])
            },
        ),
        (
            [2, 1, 3, 0],
            Patch2dConfig {
                padding: [[0, 0], [1, 1]],
                ..Patch2dConfig::new([2, 2])
            },
        ),
        ([2, 0, 3, 4], Patch2dConfig::new([2, 2])),
        ([0, 2, 3, 4], Patch2dConfig::new([2, 2])),
        ([1, 2, 1, 1], Patch2dConfig::new([2, 2])),
    ] {
        for variant in 0..3 {
            let layout = match variant {
                0 => DynLayout::contiguous(&shape)?,
                1 => DynLayout::strided(&shape, &[401, 1, 37, 5])?,
                _ => DynLayout::strided(&shape, &[0, 0, 0, 1])?,
            };
            let image = (0..layout.span_elements().max(1))
                .map(|i| convert((i % 3) as f64))
                .collect::<Vec<_>>();
            let ph = shape[2] + c.padding[0][0] + c.padding[0][1];
            let pw = shape[3] + c.padding[1][0] + c.padding[1][1];
            let ys = (0..ph)
                .step_by(c.stride[0])
                .take_while(|y| y + (c.kernel[0] - 1) * c.dilation[0] < ph)
                .collect::<Vec<_>>();
            let xs = (0..pw)
                .step_by(c.stride[1])
                .take_while(|x| x + (c.kernel[1] - 1) * c.dilation[1] < pw)
                .collect::<Vec<_>>();
            let taps = c.kernel[0] * c.kernel[1];
            let windows = ys.len() * xs.len();
            let dims = [shape[0], shape[1] * taps, windows];
            let mut columns = vec![convert(0.); dims.iter().product()];
            let mut folded = vec![0f64; shape.iter().product()];
            for b in 0..shape[0] {
                for ch in 0..shape[1] {
                    for (gy, &y) in ys.iter().enumerate() {
                        for (gx, &x) in xs.iter().enumerate() {
                            for ky in 0..c.kernel[0] {
                                for kx in 0..c.kernel[1] {
                                    let py = y + ky * c.dilation[0];
                                    let px = x + kx * c.dilation[1];
                                    if py < c.padding[0][0] || px < c.padding[1][0] {
                                        continue;
                                    }
                                    let iy = py - c.padding[0][0];
                                    let ix = px - c.padding[1][0];
                                    if iy >= shape[2] || ix >= shape[3] {
                                        continue;
                                    }
                                    let value = image[b * layout.stride(0)
                                        + ch * layout.stride(1)
                                        + iy * layout.stride(2)
                                        + ix * layout.stride(3)];
                                    columns[((b * shape[1] + ch) * taps + ky * c.kernel[1] + kx) * windows
                                        + gy * xs.len()
                                        + gx] = value;
                                    folded[((b * shape[1] + ch) * shape[2] + iy) * shape[3] + ix] += wide(value);
                                }
                            }
                        }
                    }
                }
            }
            let cl = if variant == 1 {
                DynLayout::strided(&dims, &[(dims[1] + 2) * dims[2] + 3, 1, dims[1] + 2])?
            } else {
                DynLayout::contiguous(&dims)?
            };
            let mut column_storage = vec![convert(0.); cl.span_elements().max(1)];
            for b in 0..dims[0] {
                for row in 0..dims[1] {
                    for window in 0..dims[2] {
                        column_storage[b * cl.stride(0) + row * cl.stride(1) + window * cl.stride(2)] =
                            columns[(b * dims[1] + row) * dims[2] + window];
                    }
                }
            }
            for fold in [false, true] {
                let (p, input, want, kernel) = if fold {
                    (
                        PreparedColumns::fold2d(&cl, [shape[2], shape[3]], c)?,
                        &column_storage,
                        folded.iter().map(|&v| convert(v)).collect::<Vec<_>>(),
                        <ColumnsArgs<T> as clumsy_compute::Entry<Fold>>::KERNEL,
                    )
                } else {
                    (
                        PreparedColumns::unfold2d(&layout, c)?,
                        &image,
                        columns.clone(),
                        <ColumnsArgs<T> as clumsy_compute::Entry<Unfold>>::KERNEL,
                    )
                };
                assert_eq!(p.output_layout().numel(), want.len());
                let width = size_of::<T>();
                let prefix = 16 + width;
                let mut source = padded(prefix + input.len() * width + 17, 0x53);
                source[prefix..prefix + input.len() * width].copy_from_slice(&bytes(input));
                let initial = padded(prefix + want.len() * width + 17, 0xa7);
                let mut expected = initial.clone();
                unsafe {
                    kernel.dispatch(p.bind(
                        source.as_ptr().add(prefix).cast::<T>(),
                        expected.as_mut_ptr().add(prefix).cast::<T>(),
                    ));
                }
                runner.bytes(&expected[..prefix], &initial[..prefix], "host columns prefix");
                runner.bytes(
                    &expected[prefix + want.len() * width..],
                    &initial[prefix + want.len() * width..],
                    "host columns suffix",
                );
                runner.bytes(
                    &expected[prefix..prefix + want.len() * width],
                    &bytes(&want),
                    "independent patch scatter",
                );
                let output = runner.dispatch(
                    &clumsy_kernels::CONV,
                    kernel,
                    &[(0, source.clone()), (2, initial.clone())],
                    &[],
                    &[
                        Step {
                            work: want.len() as u64,
                        },
                        Step {
                            work: want.len() as u64,
                        },
                    ],
                    |_, ptr, _| p.bind((ptr[0] + prefix) as *const T, (ptr[1] + prefix) as *mut T),
                )?;
                runner.bytes(&output[0], &source, "columns input unchanged");
                runner.bytes(&output[1][..prefix], &initial[..prefix], "native columns prefix");
                runner.bytes(
                    &output[1][prefix + want.len() * width..],
                    &initial[prefix + want.len() * width..],
                    "native columns suffix",
                );
                runner.bytes(&output[1], &expected, "columns CPU/native bytes");
            }
        }
    }
    Ok(())
}
pub fn run(runner: &mut Runner) -> Result<()> {
    let before = runner.dispatches;
    reference::<f32>(runner, |v| v as f32, f64::from)?;
    reference::<f64>(runner, |v| v, |v| v)?;
    reference::<F16>(runner, |v| F16::from_f32(v as f32), |v| v.to_f32() as f64)?;
    reference::<BF16>(runner, |v| BF16::from_f32(v as f32), |v| v.to_f32() as f64)?;
    reference::<u8>(runner, |v| v as u8, f64::from)?;
    reference::<u16>(runner, |v| v as u16, f64::from)?;
    reference::<u32>(runner, |v| v as u32, f64::from)?;
    reference::<i64>(runner, |v| v as i64, |v| v as f64)?;
    eprintln!("Columns: {} nonempty dispatches", runner.dispatches - before);
    Ok(())
}
