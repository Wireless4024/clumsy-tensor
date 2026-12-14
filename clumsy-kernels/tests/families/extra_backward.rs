//! All expanded unary VJPs, including strided saved values and overwrite/add.
use super::*;
use clumsy_compute::{
    memory::{
        Global,
        MemoryValue,
    },
    ops::{
        Affine,
        Clamp,
        Elu,
        Erf,
        NormCdf,
        UnaryBackward,
    },
};
use clumsy_kernels::unary::backward::BackwardArgs;
use clumsy_kernels::unary::backward::BackwardKernel;
use clumsy_kernels::unary::backward::WriteMode;

fn unary<T, O>(
    r: &mut Runner,
    op: O,
    convert: impl Fn(f64) -> T,
    wide: impl Fn(T) -> f64,
    factor: impl Fn(f64) -> f64,
    tolerance: f64,
) -> Result<()>
where
    T: MemoryValue + core::ops::Add<Output = T>,
    O: BackwardKernel<T> + UnaryBackward<T, Output = T, InputGrad = T, OutputGrad = T>,
{
    let n = 17;
    let width = size_of::<T>();
    let prefix = 16 + width;
    let axes = [n as u64, 2, 1, 3];
    let x = (0..n * 2)
        .map(|i| convert((i % 9) as f64 * 0.25 - 1.))
        .collect::<Vec<_>>();
    let y = (0..n).map(|i| op.scalar(x[2 * i])).collect::<Vec<_>>();
    let g = (0..n * 3)
        .map(|i| convert((i % 7) as f64 * 0.5 - 1.))
        .collect::<Vec<_>>();
    let mut buffers = Vec::new();
    for values in [&x, &y, &g] {
        let mut b = padded(prefix + values.len() * width + 16, 0x57);
        b[prefix..prefix + values.len() * width].copy_from_slice(&bytes(values));
        buffers.push(b);
    }
    let initial = padded(prefix + n * width + 16, 0x71);
    let mut expected = initial.clone();
    let bind = |p: &[usize], out, metadata, mode| BackwardArgs {
        input: Global::new((p[0] + prefix) as *const T),
        output: Global::new((p[1] + prefix) as *const T),
        gradient: Global::new((p[2] + prefix) as *const T),
        destination: Global::new_mut((out + prefix) as *mut T),
        axes: clumsy_compute::element::packet::Axes::external(Global::new(metadata as *const u64), 1),
        len: n as u64,

        parameter: op.parameter(),
        mode,
    };
    let addresses = buffers.iter().map(|b| b.as_ptr() as usize).collect::<Vec<_>>();
    for mode in [WriteMode::Overwrite, WriteMode::Add] {
        unsafe {
            O::BACKWARD.dispatch(bind(
                &addresses,
                expected.as_mut_ptr() as usize,
                axes.as_ptr() as usize,
                mode,
            ));
        }
    }
    let steps = [Step { work: n as u64 }, Step { work: n as u64 }];
    let output = r.dispatch(
        &clumsy_kernels::UNARY,
        O::BACKWARD,
        &[
            (0, buffers[0].clone()),
            (1, buffers[1].clone()),
            (4, buffers[2].clone()),
            (2, initial.clone()),
        ],
        &bytes(&axes),
        &steps,
        |step, p, a| {
            bind(
                p,
                p[3],
                a,
                if step == 0 {
                    WriteMode::Overwrite
                } else {
                    WriteMode::Add
                },
            )
        },
    )?;
    for i in 0..3 {
        r.bytes(&output[i], &buffers[i], "extra backward immutable inputs");
    }
    for b in [&expected, &output[3]] {
        r.bytes(&b[..prefix], &initial[..prefix], "extra backward prefix");
        r.bytes(
            &b[prefix + n * width..],
            &initial[prefix + n * width..],
            "extra backward suffix",
        );
        for i in 0..n {
            let got = unsafe { b.as_ptr().add(prefix + i * width).cast::<T>().read_unaligned() };
            r.close(
                wide(got),
                2. * wide(g[3 * i]) * factor(wide(x[2 * i])),
                tolerance,
                "extra backward independent factor",
            );
        }
    }
    Ok(())
}
pub fn run(r: &mut Runner) -> Result<()> {
    macro_rules! dtype {
        ($ty:ty,$convert:expr,$wide:expr,$tolerance:expr) => {{
            unary::<$ty, _>(
                r,
                Erf,
                $convert,
                $wide,
                |x| 2. / core::f64::consts::PI.sqrt() * (-x * x).exp(),
                $tolerance,
            )?;
            unary::<$ty, _>(
                r,
                NormCdf,
                $convert,
                $wide,
                |x| (-0.5 * x * x).exp() / (2. * core::f64::consts::PI).sqrt(),
                $tolerance,
            )?;
            unary::<$ty, _>(
                r,
                Elu(1.7 as $ty),
                $convert,
                $wide,
                |x| if x >= 0. { 1. } else { 1.7 * x.exp() },
                $tolerance,
            )?;
            unary::<$ty, _>(
                r,
                Affine {
                    mul: -2.3 as $ty,
                    add: 0.7 as $ty,
                },
                $convert,
                $wide,
                |_| -2.3,
                $tolerance,
            )?;
            unary::<$ty, _>(
                r,
                Clamp::new(-0.5 as $ty, 0.5 as $ty)?,
                $convert,
                $wide,
                |x| if (-0.5..=0.5).contains(&x) { 1.0 } else { 0.0 },
                0.0,
            )?;
        }};
    }
    dtype!(f32, |x| x as f32, f64::from, 2e-6);
    dtype!(f64, |x| x, |x| x, 3e-14);
    Ok(())
}
