use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::spatial;
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    GradStore,
    Patch1dConfig,
    Patch2dConfig,
    Pool2dConfig,
    Result,
    Tensor,
};

#[derive(Clone, Copy, Debug)]
enum Operation {
    Avg,
    Max,
    Nearest,
    Bilinear(bool),
    Unfold1,
    Fold1,
    Unfold2,
    Fold2,
}
impl Operation {
    fn shape(self) -> Vec<usize> {
        match self {
            Self::Unfold1 => vec![1, 2, 5],
            Self::Fold1 => vec![1, 6, 4],
            Self::Fold2 => vec![1, 4, 6],
            _ => vec![1, 1, 3, 4],
        }
    }
    async fn run(self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Avg => {
                spatial::avg_pool2d(
                    x,
                    Pool2dConfig {
                        kernel: [2, 2],
                        stride: [1, 2],
                    },
                )
                .await
            }
            Self::Max => {
                spatial::max_pool2d(
                    x,
                    Pool2dConfig {
                        kernel: [2, 3],
                        stride: [1, 1],
                    },
                )
                .await
            }
            Self::Nearest => spatial::upsample_nearest2d(x, [4, 5]).await,
            Self::Bilinear(align) => spatial::upsample_bilinear2d(x, [4, 5], align).await,
            Self::Unfold1 => {
                spatial::unfold1d(
                    x,
                    Patch1dConfig {
                        kernel: 3,
                        stride: 1,
                        dilation: 1,
                        padding: [1, 0],
                    },
                )
                .await
            }
            Self::Fold1 => {
                spatial::fold1d(
                    x,
                    5,
                    Patch1dConfig {
                        kernel: 3,
                        stride: 1,
                        dilation: 1,
                        padding: [1, 0],
                    },
                )
                .await
            }
            Self::Unfold2 => {
                spatial::unfold2d(
                    x,
                    Patch2dConfig {
                        kernel: [2, 2],
                        stride: [1, 1],
                        dilation: [1, 2],
                        padding: [[1, 0], [0, 1]],
                    },
                )
                .await
            }
            Self::Fold2 => {
                spatial::fold2d(
                    x,
                    [3, 4],
                    Patch2dConfig {
                        kernel: [2, 2],
                        stride: [1, 1],
                        dilation: [1, 1],
                        padding: [[0, 0], [0, 0]],
                    },
                )
                .await
            }
        }
    }
}
async fn values(t: &Tensor) -> Result<Vec<f64>> {
    Ok(t.detach()
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F64)
        .await?
        .as_slice::<f64>()?
        .to_vec())
}
fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        assert!((a - b).abs() <= tol, "at {i}: {a} != {b}");
    }
}
async fn strided(v: &[f64], dims: &[usize], device: &Device, dtype: DType) -> Result<Tensor> {
    let mut data = vec![23f64; 2 * v.len() + 3];
    for (i, &v) in v.iter().enumerate() {
        data[1 + i * 2] = v;
    }
    let x = Tensor::from_slice_on(&data, &[data.len()], device)
        .await?
        .to_dtype(dtype)
        .await?;
    let strides = DynLayout::contiguous(dims)?
        .strides()
        .map(|s| s * 2)
        .collect::<Vec<_>>();
    x.view(DynLayout::strided(dims, &strides)?, 1)
}
async fn finite(op: Operation, x: &[f64], dims: &[usize], seed: &Tensor) -> Result<Vec<f64>> {
    let loss = async |v: &[f64]| -> Result<f64> {
        Ok(op
            .run(&Tensor::from_slice(v, dims)?)
            .await?
            .mul(seed)
            .await?
            .sum(.., false)
            .await?
            .as_slice::<f64>()?[0])
    };
    let mut out = Vec::new();
    let eps = 1e-5;
    for i in 0..x.len() {
        let mut lo = x.to_vec();
        let mut hi = x.to_vec();
        lo[i] -= eps;
        hi[i] += eps;
        out.push((loss(&hi).await? - loss(&lo).await?) / (2. * eps));
    }
    Ok(out)
}
async fn contract(device: &Device) -> Result<()> {
    for op in [
        Operation::Avg,
        Operation::Max,
        Operation::Nearest,
        Operation::Bilinear(false),
        Operation::Bilinear(true),
        Operation::Unfold1,
        Operation::Fold1,
        Operation::Unfold2,
        Operation::Fold2,
    ] {
        let dims = op.shape();
        let data = (0..dims.iter().product())
            .map(|i| ((i * 7) % 29) as f64 * 0.25 - 3.)
            .collect::<Vec<_>>();
        let y = op.run(&Tensor::from_slice(&data, &dims)?).await?;
        let shape = y.layout().dims().collect::<Vec<_>>();
        let seed = (0..y.numel())
            .map(|i| ((i % 7) as f64 - 3.) * 0.125)
            .collect::<Vec<_>>();
        let g = Tensor::from_slice(&seed, &shape)?;
        let expected = finite(op, &data, &dims, &g).await?;
        for dtype in [DType::F64, DType::F32] {
            let x = strided(&data, &dims, device, dtype).await?.with_grad()?;
            let g = strided(&seed, &shape, device, dtype).await?;
            let y = op.run(&x).await?;
            close(
                &values(
                    backward(&y, Some(&g), BackwardMode::Recorded)
                        .await?
                        .get(&x)
                        .unwrap()
                        .unwrap(),
                )
                .await?,
                &expected,
                if dtype == DType::F64 { 2e-8 } else { 2e-5 },
            );
            let mut store = GradStore::new();
            store.accumulate(&y, Some(&g)).await?;
            let tol = if dtype == DType::F64 { 2e-8 } else { 2e-5 };
            close(&values(store.get(&x).unwrap().unwrap()).await?, &expected, tol);
            let held = store.get(&x).unwrap().unwrap().clone();
            store.accumulate(&y, Some(&g)).await?;
            close(
                &values(&held).await?,
                &expected.iter().map(|x| x * 2.).collect::<Vec<_>>(),
                tol * 2.,
            );
            store.reset();
            store.accumulate(&y, Some(&g)).await?;
            assert!(held.shares_storage(store.get(&x).unwrap().unwrap()));
            close(&values(&held).await?, &expected, tol);
        }
    }
    // Max selects the first equal value and the last NaN in each window.
    for (data, want) in [
        ([2f64, 2., 1., 2.], [7., 0., 0., 0.]),
        ([-0., 0., -1., -2.], [7., 0., 0., 0.]),
        ([f64::NAN; 4], [0., 0., 0., 7.]),
        ([f64::NAN, -1., -2., -1.], [7., 0., 0., 0.]),
    ] {
        let x = Tensor::from_slice_on(&data, &[1, 1, 2, 2], device).await?.with_grad()?;
        let y = spatial::max_pool2d(
            &x,
            Pool2dConfig {
                kernel: [2, 2],
                stride: [1, 1],
            },
        )
        .await?;
        let g = Tensor::from_slice_on(&[7f64], &[1, 1, 1, 1], device).await?;
        assert_eq!(
            values(
                backward(&y, Some(&g), BackwardMode::Detached)
                    .await?
                    .get(&x)
                    .unwrap()
                    .unwrap()
            )
            .await?,
            want
        );
    }
    // Identity resizing must not mix cotangents from different input positions.
    for align in [false, true] {
        let x = Tensor::from_slice_on(&[1f32, 2.], &[1, 1, 1, 2], device)
            .await?
            .with_grad()?;
        let g = Tensor::from_slice_on(&[f32::NAN, 7.], &[1, 1, 1, 2], device).await?;
        let dx = values(
            backward(
                &spatial::upsample_bilinear2d(&x, [1, 2], align).await?,
                Some(&g),
                BackwardMode::Detached,
            )
            .await?
            .get(&x)
            .unwrap()
            .unwrap(),
        )
        .await?;
        assert!(dx[0].is_nan());
        assert_eq!(dx[1], 7.);
        let x = Tensor::from_slice_on(&[2f64], &[1, 1, 1, 1], device)
            .await?
            .with_grad()?;
        assert_eq!(
            values(
                backward(
                    &spatial::upsample_bilinear2d(&x, [2, 3], align).await?,
                    None,
                    BackwardMode::Detached
                )
                .await?
                .get(&x)
                .unwrap()
                .unwrap()
            )
            .await?,
            [6.]
        );
    }
    // Broadcast/view adjoints still reduce logical gradients to original leaves.
    let x = Tensor::from_slice_on(&[2f64], &[1, 1, 1, 1], device)
        .await?
        .with_grad()?;
    let y = spatial::avg_pool2d(
        &x.broadcast_as(&[1, 1, 3, 4])?.permute(&[0, 1, 3, 2])?,
        Pool2dConfig {
            kernel: [2, 2],
            stride: [1, 1],
        },
    )
    .await?;
    assert_eq!(
        values(
            backward(&y, None, BackwardMode::Detached)
                .await?
                .get(&x)
                .unwrap()
                .unwrap()
        )
        .await?,
        [6.]
    );
    let x = Tensor::from_slice_on(&[1f64; 4], &[1, 1, 2, 2], device)
        .await?
        .with_grad()?;
    for y in [
        spatial::avg_pool2d(
            &x,
            Pool2dConfig {
                kernel: [3, 3],
                stride: [1, 1],
            },
        )
        .await?,
        spatial::upsample_nearest2d(&x, [0, 3]).await?,
        spatial::upsample_bilinear2d(&x, [3, 0], false).await?,
    ] {
        assert_eq!(
            values(
                backward(&y, None, BackwardMode::Detached)
                    .await?
                    .get(&x)
                    .unwrap()
                    .unwrap()
            )
            .await?,
            [0.; 4]
        );
    }
    audit_graph(device).await?;
    device.synchronize().await
}
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn clumsy_spatial_backward_phase(phase: u32) {
    std::hint::black_box(phase);
}
async fn audit_graph(device: &Device) -> Result<()> {
    let x = Tensor::from_slice_on(&[1f32; 9], &[1, 1, 3, 3], device)
        .await?
        .with_grad()?;
    let w = Tensor::from_slice_on(&[1f32; 4], &[1, 1, 2, 2], device)
        .await?
        .with_grad()?;
    let patches = Patch2dConfig {
        kernel: [2, 2],
        stride: [1, 1],
        dilation: [1, 1],
        padding: [[0, 0], [0, 0]],
    };
    let features = spatial::conv2d(&x, &w, clumsy_tensor::Conv2dConfig::default()).await?;
    let pooled = spatial::max_pool2d(
        &features,
        Pool2dConfig {
            kernel: [2, 2],
            stride: [1, 1],
        },
    )
    .await?;
    let image = spatial::upsample_bilinear2d(&pooled, [2, 3], false).await?;
    let columns = spatial::unfold2d(&image, patches).await?;
    let y = spatial::fold2d(&columns, [2, 3], patches).await?;
    let seed = Tensor::from_slice_on(&[1f32; 6], &[1, 1, 2, 3], device).await?;
    clumsy_spatial_backward_phase(1);
    let gradients = backward(&y, Some(&seed), BackwardMode::Detached).await?;
    clumsy_spatial_backward_phase(2);
    assert_eq!(
        values(gradients.get(&x).unwrap().unwrap()).await?,
        [8., 8., 0., 8., 8., 0., 0., 0., 0.]
    );
    assert_eq!(values(gradients.get(&w).unwrap().unwrap()).await?, [8.; 4]);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_spatial_gradients() -> Result<()> {
    contract(&Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA spatial forward/backward entries"]
async fn cuda_spatial_gradients() -> Result<()> {
    contract(&clumsy_tensor::DeviceSelector::Cuda(0).open_with_env_images()?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires rebuilt HIP spatial forward/backward entries"]
async fn hip_spatial_gradients() -> Result<()> {
    contract(&clumsy_tensor::DeviceSelector::Hip(0).open_with_env_images()?).await
}
#[cfg(all(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires native owners deliberately without images"]
async fn empty_spatial_gradients_need_no_images() -> Result<()> {
    for d in [
        Device::cuda_with_images(0, Vec::new())?,
        Device::hip_with_images(0, Vec::new())?,
    ] {
        let x = Tensor::from_slice_on::<f32>(&[], &[0, 1, 3, 4], &d)
            .await?
            .with_grad()?;
        let config = Patch2dConfig {
            kernel: [2, 2],
            stride: [1, 1],
            dilation: [1, 1],
            padding: [[0, 0], [0, 0]],
        };
        for y in [
            spatial::avg_pool2d(
                &x,
                Pool2dConfig {
                    kernel: [2, 2],
                    stride: [1, 1],
                },
            )
            .await?,
            spatial::max_pool2d(
                &x,
                Pool2dConfig {
                    kernel: [2, 2],
                    stride: [1, 1],
                },
            )
            .await?,
            spatial::upsample_nearest2d(&x, [4, 5]).await?,
            spatial::upsample_bilinear2d(&x, [4, 5], false).await?,
            spatial::fold2d(&spatial::unfold2d(&x, config).await?, [3, 4], config).await?,
        ] {
            assert_eq!(
                backward(&y, None, BackwardMode::Detached)
                    .await?
                    .get(&x)
                    .unwrap()
                    .unwrap()
                    .numel(),
                0
            );
        }
    }
    Ok(())
}
