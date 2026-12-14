//! Input/weight adjoints against independent forward-term scatter oracles.
use super::*;
use clumsy_compute::{
    DynLayout,
    memory::Global,
};
use clumsy_kernels::conv::{
    Conv2dConfig,
    ConvTranspose2dConfig,
    PreparedConv2d,
    PreparedConvTranspose2d,
    backward::{
        ConvBackwardArgs,
        Input,
        Weight,
    },
};

fn run_type<T: clumsy_kernels::conv::arguments::ConvValue>(
    runner: &mut Runner,
    convert: impl Fn(f64) -> T,
    wide: impl Fn(T) -> f64,
) -> Result<()>
where
    ConvBackwardArgs<T>: clumsy_compute::Entry<Input> + clumsy_compute::Entry<Weight>,
{
    for transposed in [false, true] {
        for flat in [false, true] {
            for empty in [false, true] {
                let shape = [if empty { 0 } else { 2 }, 4, if flat { 1 } else { 4 }, 5];
                let kernel = [if flat { 1 } else { 2 }, 2];
                let stride = [if flat { 1 } else { 2 }, 2];
                let dilation = [1, 2];
                let padding = [[if flat { 0 } else { 1 }, 0], [1, 1]];
                let wshape = if transposed {
                    [4, 3, kernel[0], kernel[1]]
                } else {
                    [6, 2, kernel[0], kernel[1]]
                };
                let sl = DynLayout::strided(&shape, &[211, 1, 37, 6])?;
                let wl = DynLayout::strided(&wshape, &[1, 71, 17, 5])?;
                let output = if transposed {
                    PreparedConvTranspose2d::new(
                        &sl,
                        &wl,
                        ConvTranspose2dConfig {
                            groups: 2,
                            stride,
                            dilation,
                            padding,
                            output_padding: [0, 1],
                        },
                    )?
                    .into_output_layout()
                } else {
                    PreparedConv2d::new(
                        &sl,
                        &wl,
                        Conv2dConfig {
                            groups: 2,
                            stride,
                            dilation,
                            padding,
                        },
                    )?
                    .into_output_layout()
                };
                let os = output.dims().collect::<Vec<_>>();
                let gl = DynLayout::strided(&os, &[313, 1, 53, 7])?;
                let x = (0..sl.span_elements())
                    .map(|i| convert((i % 3) as f64))
                    .collect::<Vec<_>>();
                let w = (0..wl.span_elements())
                    .map(|i| convert((i % 5) as f64))
                    .collect::<Vec<_>>();
                let g = (0..gl.span_elements())
                    .map(|i| convert((i % 4) as f64 - 1.))
                    .collect::<Vec<_>>();
                let mut dx = vec![0f64; sl.numel()];
                let mut dw = vec![0f64; wl.numel()];
                let idx = |b: usize, c: usize, y: usize, x: usize, s: &DynLayout| {
                    b * s.stride(0) + c * s.stride(1) + y * s.stride(2) + x * s.stride(3)
                };
                if transposed {
                    for b in 0..shape[0] {
                        for ci in 0..4 {
                            for iy in 0..shape[2] {
                                for ix in 0..shape[3] {
                                    for ky in 0..kernel[0] {
                                        for kx in 0..kernel[1] {
                                            let oy =
                                                (iy * stride[0] + ky * dilation[0]) as isize - padding[0][0] as isize;
                                            let ox =
                                                (ix * stride[1] + kx * dilation[1]) as isize - padding[1][0] as isize;
                                            if oy < 0 || ox < 0 || oy >= os[2] as isize || ox >= os[3] as isize {
                                                continue;
                                            }
                                            for co in 0..3 {
                                                let gv =
                                                    wide(g[idx(b, ci / 2 * 3 + co, oy as usize, ox as usize, &gl)]);
                                                dx[((b * 4 + ci) * shape[2] + iy) * shape[3] + ix] +=
                                                    gv * wide(w[idx(ci, co, ky, kx, &wl)]);
                                                dw[((ci * 3 + co) * kernel[0] + ky) * kernel[1] + kx] +=
                                                    wide(x[idx(b, ci, iy, ix, &sl)]) * gv;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for b in 0..shape[0] {
                        for co in 0..6 {
                            for oy in 0..os[2] {
                                for ox in 0..os[3] {
                                    for ky in 0..kernel[0] {
                                        for kx in 0..kernel[1] {
                                            let iy =
                                                (oy * stride[0] + ky * dilation[0]) as isize - padding[0][0] as isize;
                                            let ix =
                                                (ox * stride[1] + kx * dilation[1]) as isize - padding[1][0] as isize;
                                            if iy < 0 || ix < 0 || iy >= shape[2] as isize || ix >= shape[3] as isize {
                                                continue;
                                            }
                                            for ci in 0..2 {
                                                let channel = co / 3 * 2 + ci;
                                                let gv = wide(g[idx(b, co, oy, ox, &gl)]);
                                                dx[((b * 4 + channel) * shape[2] + iy as usize) * shape[3]
                                                    + ix as usize] += gv * wide(w[idx(co, ci, ky, kx, &wl)]);
                                                dw[((co * 2 + ci) * kernel[0] + ky) * kernel[1] + kx] +=
                                                    wide(x[idx(b, channel, iy as usize, ix as usize, &sl)]) * gv;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                let prefix = 16 + size_of::<T>();
                let wrap = |v: &[T]| {
                    let mut a = padded(prefix + size_of_val(v) + 17, 0x53);
                    a[prefix..prefix + size_of_val(v)].copy_from_slice(&bytes(v));
                    a
                };
                let xb = wrap(&x);
                let wb = wrap(&w);
                let gb = wrap(&g);
                for (input, wanted) in [(true, &dx), (false, &dw)] {
                    let wanted = wanted.iter().map(|&v| convert(v)).collect::<Vec<_>>();
                    let count = wanted.len();
                    let initial = padded(prefix + count * size_of::<T>() + 17, 0xa7);
                    let mut expected = initial.clone();
                    let bind = |p: &[usize], out: usize| ConvBackwardArgs {
                        source: Global::new((p[0] + prefix) as *const T),
                        weight: Global::new((p[1] + prefix) as *const T),
                        gradient: Global::new((p[2] + prefix) as *const T),
                        output: Global::new_mut((out + prefix) as *mut T),
                        len: count as u64,
                        batch: shape[0] as u64,
                        input_channels: 4,
                        output_channels: 6,
                        groups: 2,
                        input_size: [shape[2] as u64, shape[3] as u64],
                        output_size: [os[2] as u64, os[3] as u64],
                        kernel_size: kernel.map(|n| n as u64),
                        stride: stride.map(|n| n as u64),
                        dilation: dilation.map(|n| n as u64),
                        padding_before: padding.map(|p| p[0] as u64),
                        transposed: u32::from(transposed),
                        source_strides: core::array::from_fn(|a| sl.stride(a) as u64),
                        weight_strides: core::array::from_fn(|a| wl.stride(a) as u64),
                        gradient_strides: core::array::from_fn(|a| gl.stride(a) as u64),
                        reserved: 0,
                    };
                    let entry = if input {
                        <ConvBackwardArgs<T> as clumsy_compute::Entry<Input>>::KERNEL
                    } else {
                        <ConvBackwardArgs<T> as clumsy_compute::Entry<Weight>>::KERNEL
                    };
                    unsafe {
                        entry.dispatch(bind(
                            &[xb.as_ptr() as usize, wb.as_ptr() as usize, gb.as_ptr() as usize],
                            expected.as_mut_ptr() as usize,
                        ));
                    }
                    runner.bytes(
                        &expected[prefix..prefix + count * size_of::<T>()],
                        &bytes(&wanted),
                        "convolution derivative independent scatter",
                    );
                    runner.bytes(
                        &expected[..prefix],
                        &initial[..prefix],
                        "convolution derivative CPU prefix",
                    );
                    runner.bytes(
                        &expected[prefix + count * size_of::<T>()..],
                        &initial[prefix + count * size_of::<T>()..],
                        "convolution derivative CPU suffix",
                    );
                    let out = runner.dispatch(
                        &clumsy_kernels::CONV,
                        entry,
                        &[(0, xb.clone()), (1, wb.clone()), (2, gb.clone()), (4, initial.clone())],
                        &[],
                        &[Step { work: count as u64 }, Step { work: count as u64 }],
                        |_, p, _| bind(p, p[3]),
                    )?;
                    runner.bytes(&out[0], &xb, "source unchanged");
                    runner.bytes(&out[1], &wb, "weights unchanged");
                    runner.bytes(&out[2], &gb, "cotangent unchanged");
                    runner.bytes(&out[3], &expected, "convolution native derivative and guards");
                }
            }
        }
    }
    Ok(())
}
pub fn run(runner: &mut Runner) -> Result<()> {
    run_type::<f32>(runner, |v| v as f32, f64::from)?;
    run_type::<f64>(runner, |v| v, |v| v)
}
