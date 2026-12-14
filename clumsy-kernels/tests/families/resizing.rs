//! Nearest and bilinear exports; independent indices/weights and untouched guards.
use super::*;
use clumsy_compute::DynLayout;
use clumsy_kernels::conv::{
    PreparedResize2d,
    Resize2dMode as Mode,
    resize::{
        Bilinear,
        LinearValue,
        Nearest,
        Resize2dArgs,
    },
};

fn dispatch<T: Copy>(
    r: &mut Runner,
    p: &PreparedResize2d,
    kernel: clumsy_compute::TypedKernel<Resize2dArgs<T>>,
    source: &[T],
    wanted: &[T],
) -> Result<()> {
    let width = size_of::<T>();
    let prefix = 16 + width;
    let len = wanted.len();
    let end = prefix + size_of_val(wanted);
    let mut input = padded(prefix + size_of_val(source) + 17, 0x53);
    input[prefix..prefix + size_of_val(source)].copy_from_slice(&bytes(source));
    let initial = padded(end + 17, 0xa7);
    let mut expected = initial.clone();
    unsafe {
        kernel.dispatch(p.bind(
            input.as_ptr().add(prefix).cast(),
            expected.as_mut_ptr().add(prefix).cast(),
        ));
    }
    r.bytes(&expected[..prefix], &initial[..prefix], "resize host prefix");
    r.bytes(&expected[end..], &initial[end..], "resize host suffix");
    r.bytes(
        &expected[prefix..end],
        &bytes(wanted),
        "resize independent sample oracle",
    );
    let out = r.dispatch(
        &clumsy_kernels::CONV,
        kernel,
        &[(0, input.clone()), (2, initial)],
        &[],
        &[Step { work: len as u64 }, Step { work: len as u64 }],
        |_, a, _| p.bind((a[0] + prefix) as *const T, (a[1] + prefix) as *mut T),
    )?;
    r.bytes(&out[0], &input, "resize unchanged input");
    r.bytes(&out[1], &expected, "resize native values and guards");
    Ok(())
}
fn nearest<T: clumsy_compute::memory::MemoryValue>(r: &mut Runner, convert: impl Fn(usize) -> T) -> Result<()>
where
    Resize2dArgs<T>: clumsy_compute::Entry<Nearest>,
{
    for (s, size) in [
        ([2, 2, 2, 3], [5, 7]),
        ([1, 2, 5, 7], [2, 3]),
        ([1, 1, 1, 3], [3, 8]),
        ([1, 1, 3, 1], [8, 3]),
        ([1, 1, 2, 3], [1, 1]),
        ([1, 1, 2, 3], [2, 3]),
        ([0, 1, 2, 3], [4, 5]),
        ([1, 0, 2, 3], [4, 5]),
        ([1, 1, 0, 3], [0, 5]),
    ] {
        for mode in 0..3 {
            let sl = match mode {
                0 => DynLayout::contiguous(&s)?,
                1 => DynLayout::strided(&s, &[191, 1, 31, 4])?,
                _ => DynLayout::strided(&s, &[0, 0, 0, 1])?,
            };
            let source = (0..sl.span_elements().max(1))
                .map(|i| convert(i % 17))
                .collect::<Vec<_>>();
            let mut wanted = Vec::new();
            for b in 0..s[0] {
                for c in 0..s[1] {
                    for y in 0..size[0] {
                        for x in 0..size[1] {
                            wanted.push(
                                source[b * sl.stride(0)
                                    + c * sl.stride(1)
                                    + (y * s[2] / size[0]) * sl.stride(2)
                                    + (x * s[3] / size[1]) * sl.stride(3)],
                            );
                        }
                    }
                }
            }
            let p = PreparedResize2d::new(&sl, size, Mode::Nearest)?;
            assert!(p.output_layout().dims().eq([s[0], s[1], size[0], size[1]]));
            dispatch(
                r,
                &p,
                <Resize2dArgs<T> as clumsy_compute::Entry<Nearest>>::KERNEL,
                &source,
                &wanted,
            )?;
        }
    }
    Ok(())
}
fn coordinate(p: usize, i: usize, o: usize, align: bool) -> (usize, usize, f64) {
    let (n, d) = if align {
        if o == 1 {
            (0, 1)
        } else {
            ((p * (i - 1)) as i64, (o - 1) as i64)
        }
    } else {
        (((2 * p + 1) * i) as i64 - o as i64, (2 * o) as i64)
    };
    let n = n.max(0).min((i - 1) as i64 * d);
    let lo = (n / d) as usize;
    (lo, (lo + 1).min(i - 1), (n % d) as f64 / d as f64)
}
fn linear<T: LinearValue>(r: &mut Runner, convert: impl Fn(f64) -> T, wide: impl Fn(T) -> f64) -> Result<()>
where
    Resize2dArgs<T>: clumsy_compute::Entry<Bilinear>,
{
    // Dyadic interpolation weights make exact checks valid even for integer
    // truncation. Irregular-ratio floating checks live in the Tensor fixture.
    for (s, size, align) in [
        ([2, 2, 2, 2], [3, 3], true),
        ([2, 2, 2, 2], [4, 4], false),
        ([1, 3, 4, 4], [2, 2], false),
        ([1, 2, 2, 2], [1, 1], false),
        ([1, 2, 2, 2], [1, 1], true),
        ([1, 1, 1, 2], [3, 4], false),
        ([1, 1, 2, 1], [3, 3], true),
        ([1, 2, 2, 3], [2, 3], true),
        ([0, 1, 2, 2], [3, 3], true),
        ([1, 1, 0, 2], [0, 3], false),
    ] {
        for mode in 0..3 {
            let sl = match mode {
                0 => DynLayout::contiguous(&s)?,
                1 => DynLayout::strided(&s, &[191, 1, 31, 4])?,
                _ => DynLayout::strided(&s, &[0, 0, 0, 1])?,
            };
            let source = (0..sl.span_elements().max(1))
                .map(|i| convert((i % 13) as f64))
                .collect::<Vec<_>>();
            let mut wanted = Vec::new();
            for b in 0..s[0] {
                for c in 0..s[1] {
                    for y in 0..size[0] {
                        for x in 0..size[1] {
                            let (y0, y1, ty) = coordinate(y, s[2], size[0], align);
                            let (x0, x1, tx) = coordinate(x, s[3], size[1], align);
                            let read = |y: usize, x: usize| {
                                wide(source[b * sl.stride(0) + c * sl.stride(1) + y * sl.stride(2) + x * sl.stride(3)])
                            };
                            wanted.push(convert(
                                read(y0, x0) * (1. - tx) * (1. - ty)
                                    + read(y0, x1) * tx * (1. - ty)
                                    + read(y1, x0) * (1. - tx) * ty
                                    + read(y1, x1) * tx * ty,
                            ));
                        }
                    }
                }
            }
            let p = PreparedResize2d::new(&sl, size, Mode::Bilinear { align_corners: align })?;
            assert!(p.output_layout().dims().eq([s[0], s[1], size[0], size[1]]));
            dispatch(
                r,
                &p,
                <Resize2dArgs<T> as clumsy_compute::Entry<Bilinear>>::KERNEL,
                &source,
                &wanted,
            )?;
        }
    }
    Ok(())
}
pub fn run(r: &mut Runner) -> Result<()> {
    let before = r.dispatches;
    nearest::<f32>(r, |i| i as f32)?;
    nearest::<f64>(r, |i| i as f64)?;
    nearest::<F16>(r, |i| F16::from_f32(i as f32))?;
    nearest::<BF16>(r, |i| BF16::from_f32(i as f32))?;
    nearest::<u8>(r, |i| i as u8)?;
    nearest::<u16>(r, |i| i as u16)?;
    nearest::<u32>(r, |i| i as u32)?;
    nearest::<i64>(r, |i| i as i64)?;
    linear::<f32>(r, |x| x as f32, f64::from)?;
    linear::<f64>(r, |x| x, |x| x)?;
    linear::<F16>(r, |x| F16::from_f32(x as f32), |x| x.to_f32() as f64)?;
    linear::<BF16>(r, |x| BF16::from_f32(x as f32), |x| x.to_f32() as f64)?;
    linear::<u8>(r, |x| x as u8, f64::from)?;
    linear::<u32>(r, |x| x as u32, f64::from)?;
    eprintln!("Resizing: {} dispatches", r.dispatches - before);
    Ok(())
}
