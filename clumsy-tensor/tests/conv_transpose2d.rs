use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::spatial;
use clumsy_tensor::{
    BF16,
    Conv2dConfig,
    ConvTranspose2dConfig as Config,
    Device,
    DynLayout,
    F16,
    Result,
    Tensor,
};

// Input-directed scatter into a physically expanded array, then crop. Deliberately
// independent of the per-output gather, its argument record and shape preparer.
fn reference(x: &Tensor, w: &Tensor, c: Config) -> Result<([usize; 4], Vec<f32>)> {
    let s = x.layout();
    let k = w.layout();
    let ci = s.dim(1);
    let oc = k.dim(1);
    let co = oc * c.groups;
    let span = core::array::from_fn::<_, 2, _>(|a| {
        if s.dim(a + 2) == 0 {
            0
        } else {
            (s.dim(a + 2) - 1) * c.stride[a] + (k.dim(a + 2) - 1) * c.dilation[a] + 1 + c.output_padding[a]
        }
    });
    let size = core::array::from_fn::<_, 2, _>(|a| span[a].saturating_sub(c.padding[a][0] + c.padding[a][1]));
    let mut full = vec![0f32; s.dim(0) * co * span[0] * span[1]];
    for b in 0..s.dim(0) {
        for ic in 0..ci {
            for y in 0..s.dim(2) {
                for x0 in 0..s.dim(3) {
                    for out in 0..oc {
                        for ky in 0..k.dim(2) {
                            for kx in 0..k.dim(3) {
                                let group = ic / (ci / c.groups);
                                let oy = y * c.stride[0] + ky * c.dilation[0];
                                let ox = x0 * c.stride[1] + kx * c.dilation[1];
                                full[((b * co + group * oc + out) * span[0] + oy) * span[1] + ox] +=
                                    x.get::<f32>(&[b, ic, y, x0])? * w.get::<f32>(&[ic, out, ky, kx])?;
                            }
                        }
                    }
                }
            }
        }
    }
    let mut out = Vec::new();
    for b in 0..s.dim(0) {
        for c0 in 0..co {
            for y in 0..size[0] {
                for x0 in 0..size[1] {
                    out.push(full[((b * co + c0) * span[0] + y + c.padding[0][0]) * span[1] + x0 + c.padding[1][0]]);
                }
            }
        }
    }
    Ok(([s.dim(0), co, size[0], size[1]], out))
}
async fn host(x: &Tensor) -> Result<Vec<f32>> {
    Ok(x.to_device(&Device::Cpu).await?.as_slice::<f32>()?.to_vec())
}
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn clumsy_reference_phase(phase: u32) {
    std::hint::black_box(phase);
}
async fn contract(d: &Device) -> Result<()> {
    let cases = [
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
            [1, 2, 2, 3],
            [2, 1, 1, 1],
            Config {
                stride: [3, 4],
                output_padding: [2, 3],
                dilation: [usize::MAX; 2],
                ..Default::default()
            },
        ),
        (
            [2, 0, 3, 4],
            [0, 2, 2, 3],
            Config {
                groups: 2,
                ..Default::default()
            },
        ),
        ([1, 1, 0, 3], [1, 2, 2, 2], Config::default()),
        ([1, 1, 3, 0], [1, 2, 2, 2], Config::default()),
        ([0, 1, 2, 3], [1, 2, 2, 2], Config::default()),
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
    for (i, (shape, kernel, c)) in cases.into_iter().enumerate() {
        let sl = DynLayout::strided(&shape, &[191, 1, 31, 4])?;
        let wl = DynLayout::strided(&kernel, &[1, 101, 23, 5])?;
        let x = Tensor::from_slice(
            &(0..sl.span_elements() + 3)
                .map(|n| (n % 5) as f32 - 2.)
                .collect::<Vec<_>>(),
            &[sl.span_elements() + 3],
        )?
        .view(sl, 2)?;
        let w = Tensor::from_slice(
            &(0..wl.span_elements() + 2)
                .map(|n| (n % 3) as f32 - 1.)
                .collect::<Vec<_>>(),
            &[wl.span_elements() + 2],
        )?
        .view(wl, 1)?;
        let (shape, want) = reference(&x, &w, c)?;
        let a = x.to_device(d).await?;
        let b = w.to_device(d).await?;
        let before = [to_le_bytes(&a).await?, to_le_bytes(&b).await?];
        if i == 0 {
            clumsy_reference_phase(1);
        }
        let out = spatial::conv_transpose2d(&a, &b, c).await?;
        if i == 0 {
            clumsy_reference_phase(2);
        }
        assert!(out.layout().dims().eq(shape));
        assert_eq!(host(&out).await?, want);
        assert!(out.layout().is_contiguous());
        assert_eq!(out.start_offset(), 0);
        assert!(out.device().same_device(&d.as_ref()));
        assert!(!out.shares_storage(&a) && !out.shares_storage(&b));
        assert_eq!([to_le_bytes(&a).await?, to_le_bytes(&b).await?], before);
    }
    let x = Tensor::from_slice_on(&[2f32], &[1; 4], d).await?;
    let w = Tensor::from_slice_on(&[1f32, 2., 3., 4.], &[1, 1, 2, 2], d).await?;
    let c = Config {
        stride: [2; 2],
        padding: [[0, 1]; 2],
        ..Default::default()
    };
    assert_eq!(host(&spatial::conv_transpose2d(&x, &w, c).await?).await?, [2.]);
    assert_eq!(
        host(
            &spatial::conv_transpose2d(
                &x,
                &w,
                Config {
                    output_padding: [1; 2],
                    ..c
                }
            )
            .await?
        )
        .await?,
        [2., 4., 6., 8.]
    );
    let x = x.broadcast_as(&[2, 2, 2, 2])?;
    let w = Tensor::from_slice_on(&[3f32], &[1; 4], d)
        .await?
        .broadcast_as(&[2, 1, 2, 2])?;
    assert_eq!(
        host(
            &spatial::conv_transpose2d(
                &x,
                &w,
                Config {
                    groups: 2,
                    ..Default::default()
                }
            )
            .await?
        )
        .await?,
        [6., 12., 6., 12., 24., 12., 6., 12., 6.].repeat(4)
    );
    let x = Tensor::from_slice_on(&[1f32, 2., 3., 4.], &[1, 1, 2, 2], d).await?;
    assert_eq!(
        host(&spatial::conv_transpose2d(&x, &x, Config::default()).await?).await?,
        [1., 4., 4., 6., 20., 16., 9., 24., 16.]
    );
    let x = Tensor::from_slice_on::<f32>(&[], &[2, 0, 2, 3], d)
        .await?
        .view(DynLayout::strided(&[2, 0, 2, 3], &[usize::MAX; 4])?, 0)?;
    let w = Tensor::from_slice_on::<f32>(&[], &[0, 1, 2, 2], d).await?;
    assert_eq!(
        to_le_bytes(
            &spatial::conv_transpose2d(
                &x,
                &w,
                Config {
                    groups: 2,
                    ..Default::default()
                }
            )
            .await?
        )
        .await?,
        [0u8; 192]
    );
    // A grouped transpose is the exact dot-product adjoint for these small integers.
    let x = Tensor::from_slice_on(
        &(0..140).map(|n| (n % 7) as f64 - 3.).collect::<Vec<_>>(),
        &[1, 4, 5, 7],
        d,
    )
    .await?;
    let w = Tensor::from_slice_on(
        &(0..72).map(|n| (n % 3) as f64 - 1.).collect::<Vec<_>>(),
        &[6, 2, 2, 3],
        d,
    )
    .await?;
    let c = Conv2dConfig {
        groups: 2,
        stride: [2, 3],
        dilation: [2, 1],
        padding: [[1, 2], [2, 1]],
    };
    let y = spatial::conv2d(&x, &w, c).await?;
    let u = Tensor::from_slice_on(
        &(0..y.numel()).map(|n| (n % 5) as f64 - 2.).collect::<Vec<_>>(),
        &y.layout().dims().collect::<Vec<_>>(),
        d,
    )
    .await?;
    let t = spatial::conv_transpose2d(
        &u,
        &w,
        Config {
            groups: c.groups,
            stride: c.stride,
            dilation: c.dilation,
            padding: c.padding,
            output_padding: [1, 1],
        },
    )
    .await?;
    assert!(t.layout().dims().eq(x.layout().dims()));
    assert_eq!(
        to_le_bytes(&y.mul(&u).await?.sum(.., false).await?).await?,
        to_le_bytes(&x.mul(&t).await?.sum(.., false).await?).await?
    );
    d.synchronize().await
}
async fn arithmetic(d: &Device) -> Result<()> {
    let c = Config {
        padding: [[0, 0], [1, 1]],
        ..Default::default()
    };
    macro_rules! floats {($($ty:ty=>$big:expr),+) => {$(
        let x=Tensor::from_slice_on(&[-$big,$big,1.,1.],&[1,2,1,2],d).await?;
        let w=Tensor::from_slice_on(&[1. as $ty;4],&[2,1,1,2],d).await?;
        assert_eq!(spatial::conv_transpose2d(&x, &w,c).await?.to_device(&Device::Cpu).await?.as_slice::<$ty>()?,[1.]);
    )+};}
    floats!(f32=>16_777_216f32,f64=>9_007_199_254_740_992f64);
    macro_rules! narrow {($($ty:ty=>$big:expr),+) => {$(
        let x=Tensor::from_slice_on(&[-$big,1.,$big].map(<$ty>::from_f32),&[1,1,1,3],d).await?;
        let w=Tensor::from_slice_on(&[<$ty>::from_f32(1.);3],&[1,1,1,3],d).await?;
        let c=Config {padding:[[0,0],[2,2]],..Default::default()};
        assert_eq!(spatial::conv_transpose2d(&x, &w,c).await?.to_device(&Device::Cpu).await?.as_slice::<$ty>()?,[<$ty>::from_f32(1.)]);
    )+};}
    narrow!(F16=>2048.,BF16=>256.);
    macro_rules! ints {($($ty:ty),+) => {$(
        let x=Tensor::from_slice_on(&[<$ty>::MAX,2],&[1,1,1,2],d).await?;let w=Tensor::from_slice_on(&[2 as $ty;2],&[1,1,1,2],d).await?;
        assert_eq!(spatial::conv_transpose2d(&x, &w,c).await?.to_device(&Device::Cpu).await?.as_slice::<$ty>()?,[2]);
    )+};}
    ints!(u8, u16, u32, i64);
    let x = Tensor::from_slice_on(&[0f32], &[1; 4], d).await?;
    let w = Tensor::from_slice_on(&[f32::INFINITY], &[1; 4], d).await?;
    let out = host(
        &spatial::conv_transpose2d(
            &x,
            &w,
            Config {
                stride: [3, 2],
                output_padding: [2, 1],
                ..Default::default()
            },
        )
        .await?,
    )
    .await?;
    assert!(out[0].is_nan());
    assert!(out[1..].iter().all(|x| x.to_bits() == 0));
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_conv_transpose2d() -> Result<()> {
    contract(&Device::Cpu).await?;
    arithmetic(&Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA convolution image"]
async fn cuda_conv_transpose2d() -> Result<()> {
    let d = Device::cuda(0)?;
    contract(&d).await?;
    arithmetic(&d).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires rebuilt HIP convolution image"]
async fn hip_conv_transpose2d() -> Result<()> {
    let d = clumsy_tensor::DeviceSelector::Hip(0).open_with_env_images()?;
    contract(&d).await?;
    arithmetic(&d).await
}
#[clumsy_compute_macros::test]
async fn invalid_transpose2d() -> Result<()> {
    let x = Tensor::from_slice(&[1f32; 12], &[1, 2, 2, 3])?;
    let w = Tensor::from_slice(&[1f32; 24], &[2, 3, 2, 2])?;
    let c = Config::default();
    for bad in [
        Config { groups: 0, ..c },
        Config { groups: 3, ..c },
        Config { stride: [0, 1], ..c },
        Config { dilation: [1, 0], ..c },
        Config {
            output_padding: [1, 0],
            ..c
        },
        Config {
            output_padding: [0, 1],
            ..c
        },
        Config {
            stride: [usize::MAX, 1],
            ..c
        },
        Config {
            dilation: [1, usize::MAX],
            ..c
        },
        Config {
            padding: [[0, 0], [usize::MAX, 1]],
            ..c
        },
    ] {
        assert!(spatial::conv_transpose2d(&x, &w, bad).await.is_err());
    }
    assert!(spatial::conv_transpose2d(&x.reshape(&[2, 2, 3])?, &w, c).await.is_err());
    assert!(
        spatial::conv_transpose2d(&x, &w.reshape(&[3, 2, 2, 2])?, c)
            .await
            .is_err()
    );
    assert!(
        spatial::conv_transpose2d(&x, &Tensor::from_slice::<f32>(&[], &[2, 3, 0, 2])?, c)
            .await
            .is_err()
    );
    assert!(
        spatial::conv_transpose2d(&x, &Tensor::from_slice(&[1f64; 24], &[2, 3, 2, 2])?, c)
            .await
            .is_err()
    );
    {
        assert!(spatial::conv_transpose2d(&x.with_grad()?, &w, c).await?.requires_grad());
        assert!(spatial::conv_transpose2d(&x, &w.with_grad()?, c).await?.requires_grad());
    }
    assert!(
        clumsy_tensor::capture::with_capture(async { spatial::conv_transpose2d(&x, &w, c).await })
            .await
            .is_err()
    );
    let one = Tensor::from_slice(&[1u8], &[1; 4])?;
    assert!(
        spatial::conv_transpose2d(&one.broadcast_as(&[usize::MAX, 1, 1, 1])?, &one, c)
            .await
            .is_err()
    );
    let q = clumsy_tensor::quantized::with_fp8_scale(
        &Tensor::from_slice(&[clumsy_tensor::F8E4M3FN::ONE; 32], &[1, 1, 4, 8])?,
        1.,
    )
    .await?;
    assert!(spatial::conv_transpose2d(&q, &q, c).await.is_err());
    Ok(())
}
#[cfg(all(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "native owners without numerical images"]
async fn empty_transpose2d_no_images() -> Result<()> {
    for d in [
        Device::cuda_with_images(0, Vec::new())?,
        Device::hip_with_images(0, Vec::new())?,
    ] {
        let w = Tensor::from_slice_on(&[1f32; 8], &[1, 2, 2, 2], &d).await?;
        for (shape, c) in [
            ([0, 1, 2, 3], Config::default()),
            ([1, 1, 0, 3], Config::default()),
            ([1, 1, 2, 0], Config::default()),
            (
                [1, 1, 2, 3],
                Config {
                    padding: [[100, 0], [0, 0]],
                    ..Default::default()
                },
            ),
        ] {
            let x = Tensor::from_slice_on(&vec![0f32; shape.iter().product()], &shape, &d).await?;
            assert_eq!(spatial::conv_transpose2d(&x, &w, c).await?.numel(), 0);
        }
        let x = Tensor::from_slice_on::<f32>(&[], &[0, 1, 2, 3], &d).await?;
        assert!(
            spatial::conv_transpose2d(&x, &Tensor::from_slice(&[1f32; 4], &[1, 1, 2, 2])?, Config::default())
                .await
                .is_err()
        );
        assert!(
            spatial::conv_transpose2d(
                &x,
                &w,
                Config {
                    stride: [1, 0],
                    ..Default::default()
                }
            )
            .await
            .is_err()
        );
        #[cfg(not(feature = "built-in"))]
        {
            let x = Tensor::from_slice_on::<f32>(&[], &[1, 0, 2, 3], &d).await?;
            let w = Tensor::from_slice_on::<f32>(&[], &[0, 1, 2, 2], &d).await?;
            assert!(spatial::conv_transpose2d(&x, &w, Config::default()).await.is_err());
        }
    }
    Ok(())
}
