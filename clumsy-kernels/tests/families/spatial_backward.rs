//! Pooling/resize adjoints; independent output-scatter expectations and guards.
use super::*;
use clumsy_compute::{
    DynLayout,
    memory::Global,
};
use clumsy_kernels::conv::{
    pool_backward::{
        PoolBackwardArgs,
        Tangent,
    },
    resize_backward::{
        ResizeBackwardArgs,
        ResizeGradient,
    },
};

fn wrap<T: Copy>(values: &[T], prefix: usize) -> Vec<u8> {
    let mut out = padded(prefix + size_of_val(values) + 17, 0x53);
    out[prefix..prefix + size_of_val(values)].copy_from_slice(&bytes(values));
    out
}
fn pool<T: clumsy_kernels::conv::pool::PoolValue<Sum = T>>(
    r: &mut Runner,
    convert: impl Fn(f64) -> T,
    wide: impl Fn(T) -> f64,
) -> Result<()>
where
    PoolBackwardArgs<T>: clumsy_compute::Entry<clumsy_kernels::conv::pool::Average>
        + clumsy_compute::Entry<clumsy_kernels::conv::pool::Maximum>,
{
    let sl = DynLayout::strided(&[2, 2, 3, 4], &[67, 1, 17, 3])?;
    let gl = DynLayout::strided(&[2, 2, 2, 3], &[47, 1, 13, 4])?;
    let x = (0..sl.span_elements())
        .map(|i| convert((i % 17) as f64 - 8.))
        .collect::<Vec<_>>();
    let g = (0..gl.span_elements())
        .map(|i| convert((i % 3) as f64 - 1.))
        .collect::<Vec<_>>();
    let prefix = 16 + size_of::<T>();
    let xb = wrap(&x, prefix);
    let gb = wrap(&g, prefix);
    for maximum in [false, true] {
        let mut wanted = vec![0f64; 48];
        for b in 0..2 {
            for c in 0..2 {
                for y in 0..2 {
                    for x_pos in 0..3 {
                        let grad = wide(g[b * 47 + c + y * 13 + x_pos * 4]);
                        let mut best = f64::NEG_INFINITY;
                        let mut winner = 0;
                        for dy in 0..2 {
                            for dx in 0..2 {
                                let value = wide(x[b * 67 + c + (y + dy) * 17 + (x_pos + dx) * 3]);
                                if value > best {
                                    best = value;
                                    winner = dy * 2 + dx;
                                }
                            }
                        }
                        for dy in 0..2 {
                            for dx in 0..2 {
                                if !maximum || dy * 2 + dx == winner {
                                    wanted[((b * 2 + c) * 3 + y + dy) * 4 + x_pos + dx] +=
                                        if maximum { grad } else { grad / 4. };
                                }
                            }
                        }
                    }
                }
            }
        }
        let entry = if maximum {
            <PoolBackwardArgs<T> as clumsy_compute::Entry<clumsy_kernels::conv::pool::Maximum>>::KERNEL
        } else {
            <PoolBackwardArgs<T> as clumsy_compute::Entry<clumsy_kernels::conv::pool::Average>>::KERNEL
        };
        let initial = padded(prefix + 48 * size_of::<T>() + 17, 0xa7);
        let mut expected = initial.clone();
        let bind = |p: &[usize], out: usize| PoolBackwardArgs {
            source: Global::new((p[0] + prefix) as *const T),
            gradient: Global::new((p[1] + prefix) as *const T),
            output: Global::new_mut((out + prefix) as *mut T),
            len: 48,
            input_size: [3, 4],
            output_size: [2, 3],
            channels: 2,
            kernel: [2, 2],
            stride: [1, 1],
            source_strides: [67, 1, 17, 3],
            gradient_strides: [47, 1, 13, 4],
        };
        unsafe {
            entry.dispatch(bind(
                &[xb.as_ptr() as usize, gb.as_ptr() as usize],
                expected.as_mut_ptr() as usize,
            ));
        }
        let out = r.dispatch(
            &clumsy_kernels::CONV,
            entry,
            &[(0, xb.clone()), (1, gb.clone()), (2, initial.clone())],
            &[],
            &[Step { work: 48 }, Step { work: 48 }],
            |_, p, _| bind(p, p[2]),
        )?;
        r.bytes(&out[0], &xb, "pool adjoint source unchanged");
        r.bytes(&out[1], &gb, "pool adjoint seed unchanged");
        for values in [&expected, &out[2]] {
            r.bytes(&values[..prefix], &initial[..prefix], "pool derivative prefix");
            r.bytes(
                &values[prefix + 48 * size_of::<T>()..],
                &initial[prefix + 48 * size_of::<T>()..],
                "pool derivative suffix",
            );
            for (i, &want) in wanted.iter().enumerate() {
                let actual = unsafe {
                    values
                        .as_ptr()
                        .add(prefix + i * size_of::<T>())
                        .cast::<T>()
                        .read_unaligned()
                };
                r.close(wide(actual), want, 0., "pool independent scatter");
            }
        }
    }
    Ok(())
}
fn pool_tangent<T: clumsy_kernels::conv::pool::PoolValue<Sum = T>>(
    r: &mut Runner,
    convert: impl Fn(f64) -> T,
    wide: impl Fn(T) -> f64,
) -> Result<()>
where
    PoolBackwardArgs<T>: clumsy_compute::Entry<Tangent>,
{
    let sl = DynLayout::strided(&[2, 2, 3, 4], &[67, 1, 17, 3])?;
    let vl = DynLayout::strided(&[2, 2, 3, 4], &[83, 1, 19, 4])?;
    let x = (0..sl.span_elements())
        .map(|i| convert((i % 17) as f64 - 8.))
        .collect::<Vec<_>>();
    let v = (0..vl.span_elements())
        .map(|i| convert((i % 11) as f64 - 5.))
        .collect::<Vec<_>>();
    let mut wanted = Vec::new();
    for b in 0..2 {
        for c in 0..2 {
            for y in 0..2 {
                for ox in 0..3 {
                    let mut best = wide(x[b * 67 + c + y * 17 + ox * 3]);
                    let mut winner = [0, 0];
                    for ky in 0..2 {
                        for kx in 0..2 {
                            let value = wide(x[b * 67 + c + (y + ky) * 17 + (ox + kx) * 3]);
                            if value > best {
                                best = value;
                                winner = [ky, kx];
                            }
                        }
                    }
                    wanted.push(v[b * 83 + c + (y + winner[0]) * 19 + (ox + winner[1]) * 4]);
                }
            }
        }
    }
    let prefix = 16 + size_of::<T>();
    let xb = wrap(&x, prefix);
    let vb = wrap(&v, prefix);
    let initial = padded(prefix + 24 * size_of::<T>() + 17, 0xa7);
    let mut expected = initial.clone();
    let bind = |p: &[usize], out: usize| PoolBackwardArgs {
        source: Global::new((p[0] + prefix) as *const T),
        gradient: Global::new((p[1] + prefix) as *const T),
        output: Global::new_mut((out + prefix) as *mut T),
        len: 24,
        input_size: [3, 4],
        output_size: [2, 3],
        channels: 2,
        kernel: [2, 2],
        stride: [1, 1],
        source_strides: [67, 1, 17, 3],
        gradient_strides: [83, 1, 19, 4],
    };
    unsafe {
        <PoolBackwardArgs<T> as clumsy_compute::Entry<Tangent>>::KERNEL.dispatch(bind(
            &[xb.as_ptr() as usize, vb.as_ptr() as usize],
            expected.as_mut_ptr() as usize,
        ));
    }
    let out = r.dispatch(
        &clumsy_kernels::CONV,
        <PoolBackwardArgs<T> as clumsy_compute::Entry<Tangent>>::KERNEL,
        &[(0, xb.clone()), (1, vb.clone()), (2, initial.clone())],
        &[],
        &[Step { work: 24 }, Step { work: 24 }],
        |_, p, _| bind(p, p[2]),
    )?;
    r.bytes(&out[0], &xb, "pool tangent source unchanged");
    r.bytes(&out[1], &vb, "pool tangent direction unchanged");
    for values in [&expected, &out[2]] {
        r.bytes(&values[..prefix], &initial[..prefix], "pool tangent prefix");
        r.bytes(
            &values[prefix + 24 * size_of::<T>()..],
            &initial[prefix + 24 * size_of::<T>()..],
            "pool tangent suffix",
        );
        r.bytes(
            &values[prefix..prefix + 24 * size_of::<T>()],
            &bytes(&wanted),
            "pool independent selected direction",
        );
    }
    Ok(())
}
fn resize<T: ResizeGradient>(
    r: &mut Runner,
    convert: impl Fn(f64) -> T,
    wide: impl Fn(T) -> f64,
    tol: f64,
) -> Result<()>
where
    ResizeBackwardArgs<T>: clumsy_compute::Entry<clumsy_kernels::conv::resize::Nearest>
        + clumsy_compute::Entry<clumsy_kernels::conv::resize::Bilinear>,
{
    let prefix = 16 + size_of::<T>();
    for size in [[3, 5], [1, 1], [2, 3], [0, 4]] {
        for mode in [0, 1, 2] {
            let gl = DynLayout::strided(&[2, 2, size[0], size[1]], &[103, 1, 23, 4])?;
            let g = (0..gl.span_elements())
                .map(|i| convert((i % 5) as f64 - 2.))
                .collect::<Vec<_>>();
            let gb = wrap(&g, prefix);
            let mut wanted = [0f64; 24];
            for b in 0..2 {
                for c in 0..2 {
                    for y in 0..size[0] {
                        for x in 0..size[1] {
                            let value = wide(g[b * 103 + c + y * 23 + x * 4]);
                            if mode == 0 {
                                wanted[((b * 2 + c) * 2 + y * 2 / size[0]) * 3 + x * 3 / size[1]] += value;
                            } else {
                                let coordinate = |pos: usize, input: usize, output: usize| {
                                    let at = if mode == 2 {
                                        if output == 1 {
                                            0.
                                        } else {
                                            pos as f64 * (input - 1) as f64 / (output - 1) as f64
                                        }
                                    } else {
                                        (pos as f64 + 0.5) * input as f64 / output as f64 - 0.5
                                    };
                                    let at = at.max(0.).min((input - 1) as f64);
                                    let lo = at.floor() as usize;
                                    (lo, (lo + 1).min(input - 1), at - lo as f64)
                                };
                                let (y0, y1, ty) = coordinate(y, 2, size[0]);
                                let (x0, x1, tx) = coordinate(x, 3, size[1]);
                                for (iy, wy) in [(y0, 1. - ty), (y1, ty)] {
                                    for (ix, wx) in [(x0, 1. - tx), (x1, tx)] {
                                        wanted[((b * 2 + c) * 2 + iy) * 3 + ix] += value * wy * wx;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let entry = if mode == 0 {
                <ResizeBackwardArgs<T> as clumsy_compute::Entry<clumsy_kernels::conv::resize::Nearest>>::KERNEL
            } else {
                <ResizeBackwardArgs<T> as clumsy_compute::Entry<clumsy_kernels::conv::resize::Bilinear>>::KERNEL
            };
            let initial = padded(prefix + 24 * size_of::<T>() + 17, 0xa7);
            let mut expected = initial.clone();
            let bind = |grad: usize, out: usize| ResizeBackwardArgs {
                gradient: Global::new((grad + prefix) as *const T),
                output: Global::new_mut((out + prefix) as *mut T),
                len: 24,
                input_size: [2, 3],
                output_size: size.map(|n| n as u64),
                channels: 2,
                gradient_strides: core::array::from_fn(|a| gl.stride(a) as u64),
                align_corners: u32::from(mode == 2),
                reserved: 0,
            };
            unsafe {
                entry.dispatch(bind(gb.as_ptr() as usize, expected.as_mut_ptr() as usize));
            }
            let out = r.dispatch(
                &clumsy_kernels::CONV,
                entry,
                &[(0, gb.clone()), (2, initial.clone())],
                &[],
                &[Step { work: 24 }, Step { work: 24 }],
                |_, p, _| bind(p[0], p[1]),
            )?;
            r.bytes(&out[0], &gb, "resize cotangent unchanged");
            for values in [&expected, &out[1]] {
                r.bytes(&values[..prefix], &initial[..prefix], "resize adjoint prefix");
                r.bytes(
                    &values[prefix + 24 * size_of::<T>()..],
                    &initial[prefix + 24 * size_of::<T>()..],
                    "resize adjoint suffix",
                );
                for (i, &want) in wanted.iter().enumerate() {
                    let actual = unsafe {
                        values
                            .as_ptr()
                            .add(prefix + i * size_of::<T>())
                            .cast::<T>()
                            .read_unaligned()
                    };
                    r.close(wide(actual), want, tol, "resize independent scatter");
                }
            }
        }
    }
    Ok(())
}
pub fn run(r: &mut Runner) -> Result<()> {
    pool::<f32>(r, |x| x as f32, f64::from)?;
    pool::<f64>(r, |x| x, |x| x)?;
    pool_tangent::<f32>(r, |x| x as f32, f64::from)?;
    pool_tangent::<f64>(r, |x| x, |x| x)?;
    resize::<f32>(r, |x| x as f32, f64::from, 2e-6)?;
    resize::<f64>(r, |x| x, |x| x, 1e-13)
}
