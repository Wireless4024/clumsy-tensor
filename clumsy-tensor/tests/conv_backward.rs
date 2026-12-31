use clumsy_compute::{
    BigDecimal,
    BigInteger,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    ConstantOutputs,
    backward,
    grad_graph,
    jvp,
};
use clumsy_tensor::operation::spatial;
use clumsy_tensor::{
    Conv1dConfig,
    Conv1dPadding,
    Conv2dConfig,
    ConvTranspose1dConfig,
    ConvTranspose2dConfig,
    Device,
    DynLayout,
    GradStore,
    Result,
    Tensor,
    TensorElement,
};

#[derive(Clone, Copy, Debug)]
enum Operation {
    Conv1,
    Conv2,
    Transpose1,
    Transpose2,
}
impl Operation {
    fn shapes(self) -> (Vec<usize>, Vec<usize>) {
        match self {
            Self::Conv1 => (vec![1, 2, 4], vec![4, 1, 2]),
            Self::Conv2 => (vec![1, 2, 3, 4], vec![4, 1, 2, 2]),
            Self::Transpose1 => (vec![1, 2, 3], vec![2, 2, 2]),
            Self::Transpose2 => (vec![1, 2, 2, 3], vec![2, 2, 2, 2]),
        }
    }
    async fn run(self, x: &Tensor, w: &Tensor) -> Result<Tensor> {
        match self {
            Self::Conv1 => {
                spatial::conv1d(
                    x,
                    w,
                    Conv1dConfig {
                        groups: 2,
                        stride: 2,
                        dilation: 2,
                        padding: Conv1dPadding::Causal,
                    },
                )
                .await
            }
            Self::Conv2 => {
                spatial::conv2d(
                    x,
                    w,
                    Conv2dConfig {
                        groups: 2,
                        stride: [1, 2],
                        dilation: [2, 1],
                        padding: [[1, 0], [0, 1]],
                    },
                )
                .await
            }
            Self::Transpose1 => {
                spatial::conv_transpose1d(
                    x,
                    w,
                    ConvTranspose1dConfig {
                        groups: 2,
                        stride: 2,
                        dilation: 2,
                        padding: [1, 1],
                        output_padding: 1,
                    },
                )
                .await
            }
            Self::Transpose2 => {
                spatial::conv_transpose2d(
                    x,
                    w,
                    ConvTranspose2dConfig {
                        groups: 2,
                        stride: [2, 2],
                        dilation: [1, 2],
                        padding: [[1, 0], [0, 1]],
                        output_padding: [1, 1],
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
        .to_dtype(clumsy_tensor::DType::F64)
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
fn data(dims: &[usize], phase: usize) -> Vec<f64> {
    (0..dims.iter().product())
        .map(|i| (((i + phase) % 11) as f64 - 5.) * 0.125)
        .collect()
}
async fn strided(v: &[f64], dims: &[usize], device: &Device, narrow: bool) -> Result<Tensor> {
    let mut bytes = vec![13f64; v.len() * 2 + 3];
    for (i, &v) in v.iter().enumerate() {
        bytes[1 + i * 2] = v;
    }
    let base = Tensor::from_slice_on(&bytes, &[bytes.len()], device).await?;
    let base = if narrow {
        base.to_dtype(clumsy_tensor::DType::F32).await?
    } else {
        base
    };
    let strides = DynLayout::contiguous(dims)?
        .strides()
        .map(|s| s * 2)
        .collect::<Vec<_>>();
    base.view(DynLayout::strided(dims, &strides)?, 1)
}
async fn finite(
    op: Operation,
    x: &[f64],
    sx: &[usize],
    w: &[f64],
    sw: &[usize],
    g: &Tensor,
    input: bool,
) -> Result<Vec<f64>> {
    let loss = async |a: &[f64], b: &[f64]| -> Result<f64> {
        Ok(op
            .run(&Tensor::from_slice(a, sx)?, &Tensor::from_slice(b, sw)?)
            .await?
            .mul(g)
            .await?
            .sum(.., false)
            .await?
            .as_slice::<f64>()?[0])
    };
    let base = if input { x } else { w };
    let eps = 1e-5;
    let mut result = Vec::new();
    for i in 0..base.len() {
        let mut lo = base.to_vec();
        let mut hi = base.to_vec();
        lo[i] -= eps;
        hi[i] += eps;
        result.push(if input {
            (loss(&hi, w).await? - loss(&lo, w).await?) / (2. * eps)
        } else {
            (loss(x, &hi).await? - loss(x, &lo).await?) / (2. * eps)
        });
    }
    Ok(result)
}
async fn contract(device: &Device) -> Result<()> {
    for op in [
        Operation::Conv1,
        Operation::Conv2,
        Operation::Transpose1,
        Operation::Transpose2,
    ] {
        let (sx, sw) = op.shapes();
        let a = data(&sx, 1);
        let b = data(&sw, 3);
        let output = op
            .run(&Tensor::from_slice(&a, &sx)?, &Tensor::from_slice(&b, &sw)?)
            .await?;
        let dims = output.layout().dims().collect::<Vec<_>>();
        let seed = data(&dims, 7);
        let g = Tensor::from_slice(&seed, &dims)?;
        let dx = finite(op, &a, &sx, &b, &sw, &g, true).await?;
        let dw = finite(op, &a, &sx, &b, &sw, &g, false).await?;
        for narrow in [false, true] {
            let x = strided(&a, &sx, device, narrow).await?.with_grad()?;
            let w = strided(&b, &sw, device, narrow).await?.with_grad()?;
            let g = strided(&seed, &dims, device, narrow).await?;
            let y = op.run(&x, &w).await?;
            let graph = backward(&y, Some(&g), BackwardMode::Recorded).await?;
            let mut store = GradStore::new();
            store.accumulate(&y, Some(&g)).await?;
            let tol = if narrow { 2e-5 } else { 2e-8 };
            close(&values(graph.get(&x).unwrap().unwrap()).await?, &dx, tol);
            close(&values(graph.get(&w).unwrap().unwrap()).await?, &dw, tol);
            close(&values(store.get(&x).unwrap().unwrap()).await?, &dx, tol);
            close(&values(store.get(&w).unwrap().unwrap()).await?, &dw, tol);
            let held = store.get(&x).unwrap().unwrap().clone();
            store.accumulate(&y, Some(&g)).await?;
            close(
                &values(&held).await?,
                &dx.iter().map(|v| v * 2.).collect::<Vec<_>>(),
                tol * 2.,
            );
            store.reset();
            store.accumulate(&y, Some(&g)).await?;
            assert!(held.shares_storage(store.get(&x).unwrap().unwrap()));
            close(&values(&held).await?, &dx, tol);
            let input_only = backward(&op.run(&x, &w.detach()).await?, Some(&g), BackwardMode::Detached).await?;
            assert!(input_only.get(&w).unwrap().is_none());
            close(&values(input_only.get(&x).unwrap().unwrap()).await?, &dx, tol);
            let weight_only = backward(&op.run(&x.detach(), &w).await?, Some(&g), BackwardMode::Detached).await?;
            assert!(weight_only.get(&x).unwrap().is_none());
            close(&values(weight_only.get(&w).unwrap().unwrap()).await?, &dw, tol);
        }
        use clumsy_tensor::DType::{
            BF16,
            F32,
        };
        for (dx_dtype, dw_dtype) in [(BF16, BF16), (F32, F32), (BF16, F32), (F32, BF16)] {
            let x = strided(&a, &sx, device, true)
                .await?
                .to_dtype(BF16)
                .await?
                .with_grad_dtype(dx_dtype)?;
            let w = strided(&b, &sw, device, true)
                .await?
                .to_dtype(BF16)
                .await?
                .with_grad_dtype(dw_dtype)?;
            let g = strided(&seed, &dims, device, true)
                .await?
                .to_dtype(if dx_dtype == F32 || dw_dtype == F32 { F32 } else { BF16 })
                .await?;
            let y = op.run(&x, &w).await?;
            let gradients = backward(&y, Some(&g), BackwardMode::Detached).await?;
            for (value, expected, dtype) in [(&x, &dx, dx_dtype), (&w, &dw, dw_dtype)] {
                let gradient = gradients.get(value)?.unwrap();
                assert_eq!(gradient.dtype(), dtype);
                assert!(gradient.device().same_device(&value.device()));
                let expected = expected
                    .iter()
                    .map(|&v| {
                        if dtype == clumsy_tensor::DType::BF16 {
                            clumsy_tensor::BF16::from_f32(v as f32).to_f32() as f64
                        } else {
                            v
                        }
                    })
                    .collect::<Vec<_>>();
                close(&values(gradient).await?, &expected, 2e-5);
            }
            assert!(backward(&y, Some(&g), BackwardMode::Recorded).await.is_err());
        }
    }
    // The same tracked value in both roles contributes twice, not once per allocation.
    let x = Tensor::from_slice_on(&[1f64, 2., 3., 4.], &[1, 1, 2, 2], device)
        .await?
        .with_grad()?;
    let repeated = backward(
        &spatial::conv2d(&x, &x, Conv2dConfig::default()).await?,
        None,
        BackwardMode::Detached,
    )
    .await?;
    assert_eq!(values(repeated.get(&x).unwrap().unwrap()).await?, [2., 4., 6., 8.]);
    // Semantic broadcast/permutation adjoints remain connected to original leaves.
    let leaf = Tensor::from_slice_on(&[2f64], &[1, 1, 1, 1], device)
        .await?
        .with_grad()?;
    let weight = Tensor::from_slice_on(&[3f64; 4], &[1, 1, 2, 2], device).await?;
    let y = spatial::conv2d(
        &leaf.broadcast_as(&[1, 1, 2, 3])?.permute(&[0, 1, 3, 2])?,
        &weight,
        Conv2dConfig::default(),
    )
    .await?;
    assert_eq!(
        values(
            backward(&y, None, BackwardMode::Detached)
                .await?
                .get(&leaf)
                .unwrap()
                .unwrap()
        )
        .await?,
        [24.]
    );
    // No windows still produce explicit zero gradients for nonempty operands.
    let x = Tensor::from_slice_on(&[1f64], &[1, 1, 1], device).await?.with_grad()?;
    let w = Tensor::from_slice_on(&[2f64; 3], &[1, 1, 3], device)
        .await?
        .with_grad()?;
    let z = backward(
        &spatial::conv1d(&x, &w, Conv1dConfig::default()).await?,
        None,
        BackwardMode::Detached,
    )
    .await?;
    assert_eq!(values(z.get(&x).unwrap().unwrap()).await?, [0.]);
    assert_eq!(values(z.get(&w).unwrap().unwrap()).await?, [0.; 3]);
    let x = Tensor::from_slice_on::<f64>(&[], &[0, 1, 3, 4], device)
        .await?
        .with_grad()?;
    let w = Tensor::from_slice_on(&[2f64; 4], &[1, 1, 2, 2], device)
        .await?
        .with_grad()?;
    let z = backward(
        &spatial::conv2d(&x, &w, Conv2dConfig::default()).await?,
        None,
        BackwardMode::Detached,
    )
    .await?;
    assert_eq!(z.get(&x).unwrap().unwrap().numel(), 0);
    assert_eq!(values(z.get(&w).unwrap().unwrap()).await?, [0.; 4]);
    device.synchronize().await
}
#[clumsy_tensor::test]
async fn decimal_conv1d_preserves_both_adjoint_histories() -> Result<()> {
    async fn check<const N: usize>() -> Result<()>
    where
        BigDecimal<N>: TensorElement,
    {
        let zero = BigDecimal::<N>::ZERO;
        let r =
            BigDecimal::ONE + BigDecimal::<N>::from_parts(BigInteger::ONE, BigDecimal::<N>::max_precision() as i32 - 1);
        let input = Tensor::from_slice(&[r, zero, r + r], &[1, 1, 3])?.with_grad()?;
        let weight = Tensor::from_slice(&[r, -r], &[1, 1, 2])?.with_grad()?;
        let y = spatial::conv1d(&input, &weight, Conv1dConfig::default()).await?;
        let gradients = grad_graph(&y.sum(.., false).await?, &[&input, &weight]).await?;
        let (dx, dw) = (&gradients[0], &gradients[1]);
        assert_eq!(dx.as_slice::<BigDecimal<N>>()?, [r, zero, -r]);
        assert_eq!(dw.as_slice::<BigDecimal<N>>()?, [r, r + r]);
        // The gradient of either operand still depends on the other one.
        let mixed = jvp(&[dx, dw], &[&input, &weight], &[dx, dw], ConstantOutputs::Reject).await?;
        assert_eq!(mixed[0].as_slice::<BigDecimal<N>>()?, [r, r + r + r, r + r]);
        assert_eq!(mixed[1].as_slice::<BigDecimal<N>>()?, [r, -r]);
        Ok(())
    }
    check::<3>().await?;
    check::<15>().await
}

#[clumsy_compute_macros::test]
async fn cpu_convolution_gradients() -> Result<()> {
    contract(&Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA convolution forward/backward entries"]
async fn cuda_convolution_gradients() -> Result<()> {
    let device = Device::from_env()?;
    anyhow::ensure!(matches!(device, Device::Cuda(_)), "expected native CUDA");
    contract(&device).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires rebuilt HIP convolution forward/backward entries"]
async fn hip_convolution_gradients() -> Result<()> {
    contract(&clumsy_tensor::DeviceSelector::Hip(0).open_with_env_images()?).await
}

#[cfg(all(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires native owners without images"]
async fn empty_convolution_gradients_need_no_images() -> Result<()> {
    for d in [
        Device::cuda_with_images(0, Vec::new())?,
        Device::hip_with_images(0, Vec::new())?,
    ] {
        let x = Tensor::from_slice_on::<f32>(&[], &[1, 0, 3], &d).await?.with_grad()?;
        let w = Tensor::from_slice_on::<f32>(&[], &[0, 0, 2], &d).await?.with_grad()?;
        for y in [
            spatial::conv1d(&x, &w, Conv1dConfig::default()).await?,
            spatial::conv_transpose1d(&x, &w, ConvTranspose1dConfig::default()).await?,
        ] {
            let z = backward(&y, None, BackwardMode::Detached).await?;
            assert_eq!(z.get(&x).unwrap().unwrap().numel(), 0);
            assert_eq!(z.get(&w).unwrap().unwrap().numel(), 0);
        }
        let x = x.reshape(&[1, 0, 1, 3])?;
        let w = w.reshape(&[0, 0, 1, 2])?;
        for y in [
            spatial::conv2d(&x, &w, Conv2dConfig::default()).await?,
            spatial::conv_transpose2d(&x, &w, ConvTranspose2dConfig::default()).await?,
        ] {
            assert!(backward(&y, None, BackwardMode::Detached).await.is_ok());
        }
    }
    Ok(())
}
