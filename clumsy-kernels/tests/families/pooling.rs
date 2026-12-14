//! All average/max pooling entries with explicit window expectations and guards.
use super::*;
use clumsy_compute::DynLayout;
use clumsy_kernels::conv::{
    Pool2dConfig as Config,
    PreparedPool2d,
    pool::{
        Average,
        Maximum,
        Pool2dArgs,
        PoolValue,
    },
};
fn reference<T: PoolValue>(r: &mut Runner, convert: impl Fn(f64) -> T, wide: impl Fn(T) -> f64) -> Result<()>
where
    Pool2dArgs<T>: clumsy_compute::Entry<Average> + clumsy_compute::Entry<Maximum>,
{
    let width = size_of::<T>();
    let prefix = 16 + width;
    for (s, kernel, stride) in [
        ([2, 2, 3, 5], [2, 3], [1, 2]),
        ([1, 3, 5, 7], [3, 2], [2, 3]),
        ([1, 1, 2, 257], [1, 2], [1, 1]),
        ([1, 1, 3, 5], [1, 1], [2, 3]),
        ([0, 2, 3, 5], [2, 3], [1, 2]),
        ([2, 0, 3, 5], [2, 3], [1, 2]),
        ([1, 2, 0, 5], [2, 3], [1, 2]),
        ([1, 2, 3, 0], [2, 3], [1, 2]),
        ([1, 1, 2, 3], [3, 2], [1, 1]),
    ] {
        for mode in 0..3 {
            let sl = match mode {
                0 => DynLayout::contiguous(&s)?,
                1 => DynLayout::strided(&s, &[191, 1, 31, 4])?,
                _ => DynLayout::strided(&s, &[0, 0, 0, 1])?,
            };
            let source = (0..sl.span_elements().max(1))
                .map(|i| convert((i % 5) as f64))
                .collect::<Vec<_>>();
            let ys = (0..s[2])
                .step_by(stride[0])
                .filter(|&y| kernel[0] <= s[2] - y)
                .collect::<Vec<_>>();
            let xs = (0..s[3])
                .step_by(stride[1])
                .filter(|&x| kernel[1] <= s[3] - x)
                .collect::<Vec<_>>();
            let mut means = Vec::new();
            let mut maxima = Vec::new();
            for b in 0..s[0] {
                for c in 0..s[1] {
                    for &y in &ys {
                        for &x in &xs {
                            let mut window = Vec::new();
                            for ky in 0..kernel[0] {
                                for kx in 0..kernel[1] {
                                    window.push(wide(
                                        source[b * sl.stride(0)
                                            + c * sl.stride(1)
                                            + (y + ky) * sl.stride(2)
                                            + (x + kx) * sl.stride(3)],
                                    ));
                                }
                            }
                            means.push(convert(window.iter().sum::<f64>() / window.len() as f64));
                            maxima.push(convert(window.into_iter().reduce(f64::max).unwrap()));
                        }
                    }
                }
            }
            let p = PreparedPool2d::new(&sl, Config { kernel, stride })?;
            assert!(p.output_layout().dims().eq([s[0], s[1], ys.len(), xs.len()]));
            let mut input = padded(prefix + size_of_val(&source[..]) + 17, 0x53);
            input[prefix..prefix + size_of_val(&source[..])].copy_from_slice(&bytes(&source));
            for (kernel, want) in [
                (<Pool2dArgs<T> as clumsy_compute::Entry<Average>>::KERNEL, &means),
                (<Pool2dArgs<T> as clumsy_compute::Entry<Maximum>>::KERNEL, &maxima),
            ] {
                let len = want.len();
                let initial = padded(prefix + len * width + 17, 0xa7);
                let mut expected = initial.clone();
                unsafe {
                    kernel.dispatch(p.bind(
                        input.as_ptr().add(prefix).cast(),
                        expected.as_mut_ptr().add(prefix).cast(),
                    ));
                }
                r.bytes(&expected[..prefix], &initial[..prefix], "pool host prefix");
                r.bytes(
                    &expected[prefix + len * width..],
                    &initial[prefix + len * width..],
                    "pool host suffix",
                );
                r.bytes(
                    &expected[prefix..prefix + len * width],
                    &bytes(want),
                    "pool independent window",
                );
                let out = r.dispatch(
                    &clumsy_kernels::CONV,
                    kernel,
                    &[(0, input.clone()), (2, initial)],
                    &[],
                    &[Step { work: len as u64 }, Step { work: len as u64 }],
                    |_, a, _| p.bind((a[0] + prefix) as *const T, (a[1] + prefix) as *mut T),
                )?;
                r.bytes(&out[0], &input, "pool unchanged input");
                r.bytes(&out[1], &expected, "pool native value and guards");
            }
        }
    }
    Ok(())
}
pub fn run(r: &mut Runner) -> Result<()> {
    let before = r.dispatches;
    reference::<f32>(r, |x| x as f32, f64::from)?;
    reference::<f64>(r, |x| x, |x| x)?;
    reference::<F16>(r, |x| F16::from_f32(x as f32), |x| x.to_f32() as f64)?;
    reference::<BF16>(r, |x| BF16::from_f32(x as f32), |x| x.to_f32() as f64)?;
    reference::<u8>(r, |x| x as u8, f64::from)?;
    reference::<u16>(r, |x| x as u16, f64::from)?;
    reference::<u32>(r, |x| x as u32, f64::from)?;
    reference::<i64>(r, |x| x as i64, |x| x as f64)?;
    eprintln!("Pooling: {} dispatches", r.dispatches - before);
    Ok(())
}
