//! First-order checks shared by the CPU and WebGPU workers. The references
//! are scalar formulas and small hand-computed products, not another Tensor run.
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_kernels::backend::UnsupportedOperation;
use clumsy_tensor::{
    ArithmeticIdentity,
    BF16,
    DType,
    Device,
    DynLayout,
    GradStore,
    Silu,
    SiluVariant,
    Tensor,
    TensorElement,
    autograd::{
        BackwardMode,
        backward,
    },
    transfer,
};

pub(super) async fn check(device: &Device) -> Result<()> {
    let _no_fallback = transfer::auto_transfer_scope(false);
    for stride in [1, 2] {
        unary(device, stride)
            .await
            .with_context(|| format!("unary stride {stride}"))?;
    }
    broadcast(device).await.context("broadcast and reduction")?;
    indexing(device).await.context("index validation")?;
    matmul(device).await.context("matmul")?;
    wide_square(device).await.context("F64 square")?;
    ensure!(!transfer::auto_transfer_enabled());
    Ok(())
}

pub(super) async fn read(device: &Device, value: &Tensor, shape: &[usize]) -> Result<Tensor> {
    ensure!(
        value.device().same_device(&device.as_ref()),
        "unexpected execution owner"
    );
    ensure!(value.shape() == shape, "shape {:?}, expected {shape:?}", value.shape());
    value.detach().to_device(&Device::Cpu).await?.contiguous().await
}

async fn exact<T: TensorElement + PartialEq + std::fmt::Debug>(
    device: &Device,
    value: &Tensor,
    shape: &[usize],
    expected: &[T],
) -> Result<()> {
    let host = read(device, value, shape).await?;
    let actual = host.as_slice::<T>()?;
    ensure!(&*actual == expected, "got {actual:?}, expected {expected:?}");
    Ok(())
}

fn gradient<'a>(grads: &'a GradStore, x: &Tensor) -> Result<&'a Tensor> {
    grads.get(x)?.context("missing leaf gradient")
}

// Both the primal and the cotangent start one element into an allocation.
async fn vector<T: TensorElement + ArithmeticIdentity>(
    device: &Device,
    values: [T; 3],
    stride: usize,
) -> Result<Tensor> {
    let mut padded = vec![T::ZERO; 1 + values.len() * stride].into_boxed_slice();
    for (i, value) in values.into_iter().enumerate() {
        padded[1 + i * stride] = value;
    }
    Tensor::from_slice_on(&padded, &[padded.len()], device)
        .await?
        .view(DynLayout::strided(&[values.len()], &[stride])?, 1)
}

async fn unary(device: &Device, stride: usize) -> Result<()> {
    let values = [-2f32, 0.5, 3.];
    let weights = [0.5f32, -3., 2.];
    let seed = vector(device, weights, stride).await?;
    let x = vector(device, values, stride).await?.with_grad()?;
    let narrow = vector(device, values.map(BF16::from_f32), stride).await?.with_grad()?;
    for input in [&x, &narrow] {
        let y = input.sqr().await?;
        let squares = [4f32, 0.25, 9.];
        if input.dtype() == DType::BF16 {
            exact(device, &y, &[3], &squares.map(BF16::from_f32)).await?;
        } else {
            exact(device, &y, &[3], &squares).await?;
        }
        let grads = backward(&y, Some(&seed), BackwardMode::Detached).await?;
        exact(device, gradient(&grads, input)?, &[3], &[-2f32, -3., 12.]).await?;
    }

    let y = x.apply(Silu::new(SiluVariant::Accurate)).await?;
    let grads = backward(&y, Some(&seed), BackwardMode::Detached).await?;
    let output = read(device, &y, &[3]).await?;
    let dx = read(device, gradient(&grads, &x)?, &[3]).await?;
    let (output, dx) = (output.as_slice::<f32>()?, dx.as_slice::<f32>()?);
    for (i, x) in values.map(f64::from).into_iter().enumerate() {
        let s = 1. / (1. + (-x).exp());
        let derivative = f64::from(weights[i]) * s * (1. + x * (1. - s));
        for (actual, expected) in [(output[i], x * s), (dx[i], derivative)] {
            ensure!(
                (f64::from(actual) - expected).abs() <= 3e-6 * expected.abs().max(1.),
                "SiLU at {x}: got {actual}, expected {expected}"
            );
        }
    }
    Ok(())
}

async fn broadcast(device: &Device) -> Result<()> {
    let x = Tensor::from_slice_on(&[1f32, 4., 2., 5., 3., 6.], &[3, 2], device)
        .await?
        .transpose(0, 1)?
        .with_grad()?;
    let bias = Tensor::from_slice_on(&[-1f32, 2., 0.5], &[3], device)
        .await?
        .with_grad()?;
    let product = x.mul(&bias).await?;
    exact(device, &product, &[2, 3], &[-1f32, 4., 1.5, -4., 10., 3.]).await?;
    let shifted = product.add(&bias).await?;
    exact(device, &shifted, &[2, 3], &[-2f32, 6., 2., -5., 12., 3.5]).await?;
    let sum = shifted.sum(0, false).await?;
    let mean = x.mean(0, false).await?;
    exact(device, &sum, &[3], &[-7f32, 18., 5.5]).await?;
    exact(device, &mean, &[3], &[2.5f32, 3.5, 4.5]).await?;
    let y = sum.add(&mean).await?;
    exact(device, &y, &[3], &[-4.5f32, 21.5, 10.]).await?;

    // Each leaf receives two contributions: dx = g * (bias + 1/2),
    // dbias = g * (column_sum(x) + 2), including both broadcast rows.
    let seed = Tensor::from_slice_on(&[2f32, -4., 8.], &[3], device).await?;
    let grads = backward(&y, Some(&seed), BackwardMode::Detached).await?;
    exact(
        device,
        gradient(&grads, &x)?,
        &[2, 3],
        &[-1f32, -10., 8., -1., -10., 8.],
    )
    .await?;
    exact(device, gradient(&grads, &bias)?, &[3], &[14f32, -36., 88.]).await
}

// Portable ballot uses barriers: later rounds must run without replacing
// the first error, and a masked index is not an error at all.
async fn indexing(device: &Device) -> Result<()> {
    let x = Tensor::from_slice_on(&[3f32, 7.], &[2], device).await?;
    let mut ids = [u32::MAX; 65];
    ids[31] = 2;
    ids[64] = 4;
    let indices = Tensor::from_slice_on(&ids, &[ids.len()], device).await?;
    let error = x
        .index_select(&indices, 0)
        .await
        .err()
        .context("invalid IDs accepted")?;
    ensure!(format!("{error:#}").contains("logical position 31 "), "{error:#}");
    Ok(())
}

async fn matmul(device: &Device) -> Result<()> {
    let x = Tensor::from_slice_on(&[1f32, 2., 3., 4., 5., 6.], &[2, 3], device)
        .await?
        .with_grad()?;
    let w = Tensor::from_slice_on(&[1f32, 2., 0., -1., 0., 3.], &[2, 3], device)
        .await?
        .transpose(0, 1)?
        .with_grad()?;
    let y = x.matmul(&w, None).await?;
    exact(device, &y, &[2, 2], &[5f32, 8., 14., 14.]).await?;
    let seed = Tensor::from_slice_on(&[1f32, 2., -3., 4.], &[2, 2], device).await?;
    let grads = backward(&y, Some(&seed), BackwardMode::Detached).await?;
    exact(device, gradient(&grads, &x)?, &[2, 3], &[-1f32, 2., 6., -7., -6., 12.]).await?;
    exact(
        device,
        gradient(&grads, &w)?,
        &[3, 2],
        &[-11f32, 18., -13., 24., -15., 30.],
    )
    .await
}

async fn wide_square(device: &Device) -> Result<()> {
    let x = Tensor::from_slice_on(&[-1.5f64, 2.], &[2], device).await?;
    let tracked = x.with_grad()?;
    let expected = [2.25f64, 4.];
    if matches!(device, Device::Cpu) {
        let y = tracked.sqr().await?;
        exact(device, &y, &[2], &expected).await?;
        let seed = Tensor::from_slice_on(&[2f64, -1.], &[2], device).await?;
        let grads = backward(&y, Some(&seed), BackwardMode::Detached).await?;
        return exact(device, gradient(&grads, &tracked)?, &[2], &[-6f64, -4.]).await;
    }

    // WGSL has no F64 arithmetic. A result on the original device alone
    // would not distinguish GPU execution from the CPU round trip.
    let refused = |outcome: Result<Tensor>, operation| {
        let error = outcome.err().context("expected WGPU to refuse F64 square")?;
        ensure!(
            error.downcast_ref::<UnsupportedOperation>()
                == Some(&UnsupportedOperation {
                    backend: clumsy_wgpu_backend::KEY,
                    operation,
                }),
            "unexpected refusal: {error:#}"
        );
        Ok::<_, anyhow::Error>(())
    };
    refused(x.sqr().await, "clumsy_sqr_f64_contiguous")?;
    let _permit = transfer::auto_transfer_scope(true);
    refused(tracked.sqr().await, "clumsy_sqr_f64_backward")?;
    exact(device, &x.sqr().await?, &[2], &expected).await
}
