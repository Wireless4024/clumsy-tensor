//! All transposed-2D exports, with input-directed scatter expectations.
use super::*;
use clumsy_compute::DynLayout;
use clumsy_kernels::conv::{
    ConvTranspose2dConfig as Config,
    PreparedConvTranspose2d,
    arguments::{
        ConvTranspose2dArgs,
        ConvValue,
    },
};
fn reference<T: ConvValue>(r: &mut Runner, convert: impl Fn(f64) -> T, wide: impl Fn(T) -> f64) -> Result<()>
where
    ConvTranspose2dArgs<T>: clumsy_compute::Entry,
{
    let cases = [
        ([2, 2, 3, 4], [2, 3, 2, 3], Config::default()),
        (
            [2, 4, 3, 4],
            [4, 3, 2, 3],
            Config {
                groups: 2,
                stride: [3, 2],
                dilation: [2, 3],
                padding: [[1, 2], [3, 1]],
                output_padding: [2, 1],
            },
        ),
        (
            [1, 3, 2, 3],
            [3, 2, 3, 2],
            Config {
                groups: 3,
                stride: [2, 1],
                dilation: [1, 3],
                padding: [[0, 1], [2, 1]],
                output_padding: [1, 2],
            },
        ),
        (
            [1, 1, 1, 257],
            [1, 1, 1, 2],
            Config {
                stride: [1, 2],
                ..Default::default()
            },
        ),
        (
            [1, 0, 2, 3],
            [0, 2, 2, 2],
            Config {
                groups: 2,
                ..Default::default()
            },
        ),
        (
            [1, 1, 1, 1],
            [1, 1, 2, 2],
            Config {
                stride: [2; 2],
                padding: [[0, 1]; 2],
                output_padding: [1; 2],
                ..Default::default()
            },
        ),
        ([0, 1, 2, 3], [1, 1, 2, 2], Config::default()),
        ([1, 1, 0, 3], [1, 1, 2, 2], Config::default()),
        ([1, 1, 2, 0], [1, 1, 2, 2], Config::default()),
        ([1, 1, 2, 3], [1, 0, 2, 2], Config::default()),
        (
            [1, 1, 2, 3],
            [1, 2, 2, 2],
            Config {
                padding: [[99, 0], [0, 0]],
                ..Default::default()
            },
        ),
    ];
    let width = size_of::<T>();
    let prefix = 16 + width;
    for (s, k, c) in cases {
        for mode in 0..3 {
            let (sl, wl) = match mode {
                0 => (DynLayout::contiguous(&s)?, DynLayout::contiguous(&k)?),
                1 => (
                    DynLayout::strided(&s, &[191, 1, 31, 4])?,
                    DynLayout::strided(&k, &[1, 101, 23, 5])?,
                ),
                _ => (
                    DynLayout::strided(&s, &[0, 0, 0, 1])?,
                    DynLayout::strided(&k, &[0, 0, 0, 1])?,
                ),
            };
            let source = (0..sl.span_elements().max(1))
                .map(|i| convert((i % 5) as f64))
                .collect::<Vec<_>>();
            let weights = (0..wl.span_elements().max(1))
                .map(|i| convert((i % 3) as f64))
                .collect::<Vec<_>>();
            let span = core::array::from_fn::<_, 2, _>(|a| {
                if s[a + 2] == 0 {
                    0
                } else {
                    (s[a + 2] - 1) * c.stride[a] + (k[a + 2] - 1) * c.dilation[a] + 1 + c.output_padding[a]
                }
            });
            let size = core::array::from_fn::<_, 2, _>(|a| span[a].saturating_sub(c.padding[a][0] + c.padding[a][1]));
            let co = k[1] * c.groups;
            let mut full = vec![0f64; s[0] * co * span[0] * span[1]];
            for b in 0..s[0] {
                for ic in 0..s[1] {
                    for y in 0..s[2] {
                        for x in 0..s[3] {
                            for oc in 0..k[1] {
                                for ky in 0..k[2] {
                                    for kx in 0..k[3] {
                                        let group = ic / (s[1] / c.groups);
                                        let oy = y * c.stride[0] + ky * c.dilation[0];
                                        let ox = x * c.stride[1] + kx * c.dilation[1];
                                        full[((b * co + group * k[1] + oc) * span[0] + oy) * span[1] + ox] += wide(
                                            source[b * sl.stride(0)
                                                + ic * sl.stride(1)
                                                + y * sl.stride(2)
                                                + x * sl.stride(3)],
                                        ) * wide(
                                            weights[ic * wl.stride(0)
                                                + oc * wl.stride(1)
                                                + ky * wl.stride(2)
                                                + kx * wl.stride(3)],
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let mut wanted = Vec::new();
            for b in 0..s[0] {
                for oc in 0..co {
                    for y in 0..size[0] {
                        for x in 0..size[1] {
                            wanted.push(convert(
                                full[((b * co + oc) * span[0] + y + c.padding[0][0]) * span[1] + x + c.padding[1][0]],
                            ));
                        }
                    }
                }
            }
            let p = PreparedConvTranspose2d::new(&sl, &wl, c)?;
            assert!(p.output_layout().dims().eq([s[0], co, size[0], size[1]]));
            let len = wanted.len();
            let mut x = padded(prefix + size_of_val(&source[..]) + 17, 0x53);
            x[prefix..prefix + size_of_val(&source[..])].copy_from_slice(&bytes(&source));
            let mut w = padded(prefix + size_of_val(&weights[..]) + 17, 0x67);
            w[prefix..prefix + size_of_val(&weights[..])].copy_from_slice(&bytes(&weights));
            let initial = padded(prefix + len * width + 17, 0xa7);
            let mut expected = initial.clone();
            unsafe {
                <ConvTranspose2dArgs<T> as clumsy_compute::Entry>::KERNEL.dispatch(p.bind(
                    x.as_ptr().add(prefix).cast(),
                    w.as_ptr().add(prefix).cast(),
                    expected.as_mut_ptr().add(prefix).cast(),
                ));
            }
            r.bytes(&expected[..prefix], &initial[..prefix], "transpose2d host prefix");
            r.bytes(
                &expected[prefix + len * width..],
                &initial[prefix + len * width..],
                "transpose2d host suffix",
            );
            r.bytes(
                &expected[prefix..prefix + len * width],
                &bytes(&wanted),
                "transpose2d scatter oracle",
            );
            let out = r.dispatch(
                &clumsy_kernels::CONV,
                <ConvTranspose2dArgs<T> as clumsy_compute::Entry>::KERNEL,
                &[(0, x.clone()), (1, w.clone()), (2, initial)],
                &[],
                &[Step { work: len as u64 }, Step { work: len as u64 }],
                |_, a, _| {
                    p.bind(
                        (a[0] + prefix) as *const T,
                        (a[1] + prefix) as *const T,
                        (a[2] + prefix) as *mut T,
                    )
                },
            )?;
            r.bytes(&out[0], &x, "transpose2d source");
            r.bytes(&out[1], &w, "transpose2d weights");
            r.bytes(&out[2], &expected, "transpose2d native guards and result");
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
    eprintln!("ConvTranspose2D: {} dispatches", r.dispatches - before);
    Ok(())
}
