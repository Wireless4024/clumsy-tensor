use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::spatial;
use clumsy_tensor::{
    BF16,
    Device,
    DynLayout,
    F16,
    Pool2dConfig as Config,
    Result,
    Tensor,
};
async fn host(x: &Tensor) -> Result<Vec<f32>> {
    Ok(x.to_device(&Device::Cpu).await?.as_slice::<f32>()?.to_vec())
}
fn means_match(_device: &Device, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    assert_eq!(actual, expected);
}
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn clumsy_reference_phase(phase: u32) {
    std::hint::black_box(phase);
}
async fn contract(d: &Device) -> Result<()> {
    for (case, (shape, kernel, stride)) in [
        ([2, 2, 3, 5], [2, 3], [1, 2]),
        ([1, 3, 5, 7], [3, 2], [2, 3]),
        ([1, 1, 2, 257], [1, 2], [1, 1]),
        ([0, 2, 3, 5], [2, 3], [1, 2]),
        ([2, 0, 3, 5], [2, 3], [1, 2]),
        ([1, 2, 0, 5], [2, 3], [1, 2]),
        ([1, 2, 3, 0], [2, 3], [1, 2]),
        ([1, 1, 2, 3], [3, 2], [1, 1]),
    ]
    .into_iter()
    .enumerate()
    {
        let layout = DynLayout::strided(&shape, &[191, 1, 31, 4])?;
        let x = Tensor::from_slice(
            &(0..layout.span_elements() + 3)
                .map(|n| (n % 17) as f32 - 8.)
                .collect::<Vec<_>>(),
            &[layout.span_elements() + 3],
        )?
        .view(layout, 2)?;
        // Collect complete windows independently of the production preparer.
        let ys = (0..shape[2])
            .step_by(stride[0])
            .filter(|&y| kernel[0] <= shape[2] - y)
            .collect::<Vec<_>>();
        let xs = (0..shape[3])
            .step_by(stride[1])
            .filter(|&x| kernel[1] <= shape[3] - x)
            .collect::<Vec<_>>();
        let mut means = Vec::new();
        let mut maxima = Vec::new();
        for b in 0..shape[0] {
            for c in 0..shape[1] {
                for &y in &ys {
                    for &x0 in &xs {
                        let mut window = Vec::new();
                        for ky in 0..kernel[0] {
                            for kx in 0..kernel[1] {
                                window.push(x.get::<f32>(&[b, c, y + ky, x0 + kx])?);
                            }
                        }
                        means.push(window.iter().sum::<f32>() / window.len() as f32);
                        maxima.push(window.into_iter().reduce(f32::max).unwrap());
                    }
                }
            }
        }
        let input = x.to_device(d).await?;
        let before = to_le_bytes(&input).await?;
        let config = Config { kernel, stride };
        if case == 0 {
            clumsy_reference_phase(1);
        }
        let avg = spatial::avg_pool2d(&input, config).await?;
        let max = spatial::max_pool2d(&input, config).await?;
        if case == 0 {
            clumsy_reference_phase(2);
        }
        let dims = [shape[0], shape[1], ys.len(), xs.len()];
        assert!(avg.layout().dims().eq(dims) && max.layout().dims().eq(dims));
        means_match(d, &host(&avg).await?, &means);
        assert_eq!(host(&max).await?, maxima);
        assert!(avg.layout().is_contiguous() && max.layout().is_contiguous());
        assert!(!avg.shares_storage(&input) && !max.shares_storage(&input));
        assert!(avg.device().same_device(&d.as_ref()));
        assert_eq!(to_le_bytes(&input).await?, before);
    }
    let x = Tensor::from_slice_on(&[3f32], &[1; 4], d)
        .await?
        .broadcast_as(&[2, 3, 4, 5])?;
    assert_eq!(
        host(&spatial::avg_pool2d(&x, Config::new([2, 2])).await?).await?,
        [3.; 24]
    );
    assert_eq!(
        host(&spatial::max_pool2d(&x, Config::new([2, 2])).await?).await?,
        [3.; 24]
    );
    let nan = f32::from_bits(0x7fc12345);
    let other = f32::from_bits(0x7fc54321);
    let x = Tensor::from_slice_on(&[-0f32, 0., 0., -0., nan, -4., nan, other], &[4, 1, 1, 2], d).await?;
    let max = spatial::max_pool2d(&x, Config::new([1, 2])).await?;
    assert_eq!(
        to_le_bytes(&max).await?,
        [-0f32, 0., nan, other]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>()
    );
    let avg = spatial::avg_pool2d(&x, Config::new([1, 2])).await?;
    let v = host(&avg).await?;
    assert!(v[2].is_nan() && v[3].is_nan());
    let x = Tensor::from_slice_on(&[f32::NEG_INFINITY, -9.], &[1, 1, 1, 2], d).await?;
    assert_eq!(host(&spatial::max_pool2d(&x, Config::new([1, 2])).await?).await?, [-9.]);
    let cases: [(u16, u16, u16); 11] = [
        (0x7e01, 0x3c00, 0x7e01),
        (0x3c00, 0x7e01, 0x7e01),
        (0xfe23, 0x7c01, 0x7c01),
        (0x7c01, 0xfe23, 0xfe23),
        (0x7c00, 0xfc00, 0x7c00),
        (0x7e01, 0xfc00, 0x7e01),
        (0xfc00, 0x7c01, 0x7c01),
        (0x8000, 0, 0x8000),
        (0, 0x8000, 0),
        (0x8001, 1, 1),
        (0x03ff, 0x0400, 0x0400),
    ];
    let values = cases
        .iter()
        .flat_map(|&(a, b, _)| [F16::from_bits(a), F16::from_bits(b)])
        .collect::<Vec<_>>();
    let x = Tensor::from_slice_on(&values, &[cases.len(), 1, 1, 2], d).await?;
    let max = spatial::max_pool2d(&x, Config::new([1, 2])).await?;
    assert_eq!(
        to_le_bytes(&max).await?,
        cases
            .iter()
            .flat_map(|&(_, _, want)| want.to_le_bytes())
            .collect::<Vec<_>>()
    );
    let cases: [(u16, u16, u16); 4] = [
        (0x7fc1, 0x3f80, 0x7fc1),
        (0x3f80, 0x7fc1, 0x7fc1),
        (0xffe3, 0x7f81, 0x7f81),
        (0x7f81, 0xffe3, 0xffe3),
    ];
    let values = cases
        .iter()
        .flat_map(|&(a, b, _)| [BF16::from_bits(a), BF16::from_bits(b)])
        .collect::<Vec<_>>();
    let x = Tensor::from_slice_on(&values, &[cases.len(), 1, 1, 2], d).await?;
    let max = spatial::max_pool2d(&x, Config::new([1, 2])).await?;
    assert_eq!(
        to_le_bytes(&max).await?,
        cases
            .iter()
            .flat_map(|&(_, _, want)| want.to_le_bytes())
            .collect::<Vec<_>>()
    );
    let x = Tensor::from_slice_on(&[250u8, 10], &[1, 1, 1, 2], d).await?;
    assert_eq!(
        spatial::avg_pool2d(&x, Config::new([1, 2]))
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<u8>()?,
        [130]
    );
    let x = Tensor::from_slice_on(&[u16::MAX, u16::MAX - 2], &[1, 1, 1, 2], d).await?;
    assert_eq!(
        spatial::avg_pool2d(&x, Config::new([1, 2]))
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<u16>()?,
        [u16::MAX - 1]
    );
    let x = Tensor::from_slice_on(&[i64::MIN], &[1; 4], d).await?;
    assert_eq!(
        to_le_bytes(&spatial::avg_pool2d(&x, Config::new([1; 2])).await?).await?,
        to_le_bytes(&x).await?
    );
    let x = Tensor::from_slice_on(&[-9i64, 2], &[1, 1, 1, 2], d).await?;
    assert_eq!(
        spatial::avg_pool2d(&x, Config::new([1, 2]))
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<i64>()?,
        [-3]
    );
    macro_rules! narrow {($($ty:ty=>$large:expr),+) => {$(
        let x=Tensor::from_slice_on(&[$large,1.,-$large].map(<$ty>::from_f32),&[1,1,1,3],d).await?;
        assert_eq!(spatial::avg_pool2d(&x, Config::new([1,3])).await?.to_device(&Device::Cpu).await?.as_slice::<$ty>()?,[<$ty>::from_f32(1./3.)]);
    )+};}
    narrow!(F16=>2048.,BF16=>256.);
    let x = Tensor::from_slice_on(
        &[9_007_199_254_740_992f64, 1., -9_007_199_254_740_992.],
        &[1, 1, 1, 3],
        d,
    )
    .await?;
    assert_eq!(
        spatial::avg_pool2d(&x, Config::new([1, 3]))
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f64>()?,
        [0.]
    );
    d.synchronize().await
}
#[clumsy_compute_macros::test]
async fn cpu_pooling() -> Result<()> {
    contract(&Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA pooling exports"]
async fn cuda_pooling() -> Result<()> {
    contract(&clumsy_tensor::DeviceSelector::Cuda(0).open_with_env_images()?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires rebuilt HIP pooling exports"]
async fn hip_pooling() -> Result<()> {
    contract(&clumsy_tensor::DeviceSelector::Hip(0).open_with_env_images()?).await
}
#[clumsy_compute_macros::test]
async fn invalid_pooling() -> Result<()> {
    let x = Tensor::from_slice(&[1f32; 12], &[1, 1, 3, 4])?;
    for c in [
        Config::new([0, 1]),
        Config::new([1, 0]),
        Config {
            kernel: [1; 2],
            stride: [0, 1],
        },
        Config {
            kernel: [1; 2],
            stride: [1, 0],
        },
        Config::new([usize::MAX, 2]),
    ] {
        assert!(spatial::avg_pool2d(&x, c).await.is_err());
        assert!(spatial::max_pool2d(&x, c).await.is_err());
    }
    let c = Config::new([2, 2]);
    assert!(spatial::max_pool2d(&x.reshape(&[1, 3, 4])?, c).await.is_err());
    let one = Tensor::from_slice(&[1u8], &[1; 4])?;
    assert!(
        spatial::avg_pool2d(&one.broadcast_as(&[usize::MAX, 1, 1, 1])?, Config::new([1; 2]))
            .await
            .is_err()
    );
    assert!(
        spatial::max_pool2d(&Tensor::from_slice(&[1u64], &[1; 4])?, Config::new([1; 2]))
            .await
            .is_err()
    );
    {
        assert!(spatial::avg_pool2d(&x.with_grad()?, c).await?.requires_grad());
        assert!(spatial::max_pool2d(&x.with_grad()?, c).await?.requires_grad());
    }
    assert!(
        clumsy_tensor::capture::with_capture(async { spatial::avg_pool2d(&x, c).await })
            .await
            .is_err()
    );
    let q = clumsy_tensor::quantized::with_fp8_scale(
        &Tensor::from_slice(&[clumsy_tensor::F8E4M3FN::ONE; 32], &[1, 1, 4, 8])?,
        1.,
    )
    .await?;
    assert!(spatial::avg_pool2d(&q, c).await.is_err());
    Ok(())
}
#[cfg(all(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "native owners without numerical images"]
async fn empty_pooling_no_images() -> Result<()> {
    for d in [
        Device::cuda_with_images(0, Vec::new())?,
        Device::hip_with_images(0, Vec::new())?,
    ] {
        for shape in [[0, 1, 3, 4], [1, 0, 3, 4], [1, 1, 0, 4], [1, 1, 3, 0], [1, 1, 1, 1]] {
            let x = Tensor::from_slice_on(&vec![0f32; shape.iter().product()], &shape, &d).await?;
            assert_eq!(spatial::avg_pool2d(&x, Config::new([2; 2])).await?.numel(), 0);
            assert_eq!(spatial::max_pool2d(&x, Config::new([2; 2])).await?.numel(), 0);
        }
        let x = Tensor::from_slice_on::<f32>(&[], &[0, 1, 2, 3], &d)
            .await?
            .view(DynLayout::strided(&[0, 1, 2, 3], &[usize::MAX; 4])?, 0)?;
        assert_eq!(spatial::max_pool2d(&x, Config::new([1; 2])).await?.numel(), 0);
        assert!(spatial::avg_pool2d(&x, Config::new([0, 1])).await.is_err());
    }
    Ok(())
}
