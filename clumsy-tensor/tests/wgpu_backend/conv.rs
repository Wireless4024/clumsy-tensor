//! Typed convolution entries and their public value / cotangent signatures.
use super::*;
use clumsy_compute::{
    Entry,
    Scalar,
};
use clumsy_kernels::conv::{
    arguments::{
        Conv1dArgs,
        Conv2dArgs,
        ConvTranspose1dArgs,
        ConvTranspose2dArgs,
    },
    backward::{
        ConvBackwardArgs,
        Input as InputGradient,
        Weight,
    },
};
use clumsy_tensor::{
    Conv1dConfig,
    Conv1dPadding,
    Conv2dConfig,
    ConvTranspose1dConfig,
    ConvTranspose2dConfig,
    GradStore,
    Patch1dConfig,
    Patch2dConfig,
    Pool2dConfig,
    autograd::{
        ConstantOutputs,
        jvp,
    },
    operation::spatial::{
        avg_pool2d,
        conv_transpose1d,
        conv_transpose2d,
        conv1d,
        conv2d,
        fold1d,
        fold2d,
        max_pool2d,
        resize_bicubic2d_aa,
        unfold1d,
        unfold2d,
        upsample_bilinear2d,
        upsample_nearest2d,
    },
};
use coverage::{
    Routes,
    exact,
};

#[derive(Default)]
struct Cases {
    routes: Routes,
    values: Vec<DType>,
}

fn cases() -> Cases {
    use clumsy_kernels::conv::{
        bicubic::BicubicArgs,
        columns::{
            ColumnsArgs,
            Fold,
            Unfold,
        },
        pool::{
            Average,
            Maximum,
            Pool2dArgs,
            WithWinners,
        },
        pool_backward::{
            PoolBackwardArgs,
            Tangent,
        },
        resize::{
            Bilinear,
            Nearest,
            Resize2dArgs,
        },
        resize_backward::ResizeBackwardArgs,
    };
    let mut cases = Cases::default();
    let routes = &mut cases.routes;
    macro_rules! forward {
        ($($T:ty),+) => {$(
            cases.values.push(<$T as Scalar>::DTYPE);
            routes.insert(<Conv1dArgs<$T> as Entry>::KERNEL.name(), "conv1d");
            routes.insert(<Conv2dArgs<$T> as Entry>::KERNEL.name(), "conv2d");
            routes.insert(<ConvTranspose1dArgs<$T> as Entry>::KERNEL.name(), "conv_transpose1d");
            routes.insert(<ConvTranspose2dArgs<$T> as Entry>::KERNEL.name(), "conv_transpose2d");
            routes.insert(<Pool2dArgs<$T> as Entry<Average>>::KERNEL.name(), "avg_pool2d");
            routes.insert(<Pool2dArgs<$T> as Entry<Maximum>>::KERNEL.name(), "max_pool2d");
            routes.insert(<ColumnsArgs<$T> as Entry<Unfold>>::KERNEL.name(), "unfold1d/2d and floating fold VJP");
            routes.insert(<ColumnsArgs<$T> as Entry<Fold>>::KERNEL.name(), "fold1d/2d and floating unfold VJP");
            routes.insert(<Resize2dArgs<$T> as Entry<Nearest>>::KERNEL.name(), "upsample_nearest2d");
        )+};
    }
    macro_rules! adjoints {
        ($($A:ty),+) => {$(
            routes.insert(<$A as Entry<InputGradient>>::KERNEL.name(), "convolution input VJP");
            routes.insert(<$A as Entry<Weight>>::KERNEL.name(), "convolution weight VJP");
        )+};
    }
    forward!(f32, f64, F16, BF16, u8, u16, u32, i64);
    adjoints!(
        ConvBackwardArgs<f32>, ConvBackwardArgs<f64>, ConvBackwardArgs<F16, f32, f32>,
        ConvBackwardArgs<BF16>, ConvBackwardArgs<BF16, f32, f32>, ConvBackwardArgs<BF16, f32, BF16>
    );
    macro_rules! entries {
        ($route:expr, $role:ty; $($A:ty),+) => {$(routes.insert(<$A as Entry<$role>>::KERNEL.name(), $route);)+};
    }
    entries!("max_pool2d with saved winners", WithWinners; Pool2dArgs<f32>, Pool2dArgs<f64>, Pool2dArgs<F16>, Pool2dArgs<BF16>);
    entries!("avg_pool2d VJP", Average; PoolBackwardArgs<f32>, PoolBackwardArgs<f64>);
    entries!("max_pool2d JVP", Tangent; PoolBackwardArgs<f32>, PoolBackwardArgs<f64>);
    entries!("max_pool2d replay VJP", Maximum; PoolBackwardArgs<f32>, PoolBackwardArgs<f64>, PoolBackwardArgs<BF16>,
        PoolBackwardArgs<f32, F16>, PoolBackwardArgs<f32, BF16>);
    entries!("max_pool2d saved VJP", Maximum; PoolBackwardArgs<f32, u8>, PoolBackwardArgs<f64, u8>, PoolBackwardArgs<BF16, u8>);
    entries!("upsample_bilinear2d", Bilinear; Resize2dArgs<f32>, Resize2dArgs<f64>, Resize2dArgs<F16>,
        Resize2dArgs<BF16>, Resize2dArgs<u8>, Resize2dArgs<u32>);
    entries!("upsample_bilinear2d VJP", Bilinear; ResizeBackwardArgs<f32>, ResizeBackwardArgs<f64>);
    entries!("upsample_nearest2d VJP", Nearest; ResizeBackwardArgs<f32>, ResizeBackwardArgs<f64>);
    entries!("resize_bicubic2d_aa and transpose", (); BicubicArgs<f32, f32>, BicubicArgs<f64, f64>);
    entries!("resize_bicubic2d_aa fixed-point", (); BicubicArgs<u8, i16>);
    cases
}

#[test]
#[ignore = "requires the all-generated conv inventory and embedded bundle"]
fn inventory() -> Result<()> {
    coverage::verify(&clumsy_kernels::CONV, cases().routes, &[], Routes::new())
}

async fn operand(owner: &Device, dtype: DType, shape: &[usize], step: usize) -> Result<[Tensor; 2]> {
    let n = shape.iter().product::<usize>() * step + 1;
    let raw = match dtype {
        DType::I64 => {
            let data: Vec<_> = (0..n).map(|i| i64::MIN + (i % 17) as i64).collect();
            Tensor::from_slice(&data, &[n])?
        }
        DType::U8 | DType::U16 | DType::U32 => {
            let data: Vec<_> = (0..n).map(|i| u32::MAX - (i % 17) as u32).collect();
            Tensor::from_slice(&data, &[n])?.to_dtype(dtype).await?
        }
        _ => {
            let data: Vec<_> = (0..n).map(|i| ((i % 17) as f32 - 8.) / 8.).collect();
            Tensor::from_slice(&data, &[n])?.to_dtype(dtype).await?
        }
    };
    let strides: Vec<_> = DynLayout::contiguous(shape)?.strides().map(|s| s * step).collect();
    let layout = DynLayout::strided(shape, &strides)?;
    let moved = raw.to_device(owner).await?;
    Ok([raw.view(layout.clone(), 1)?, moved.view(layout, 1)?])
}

async fn check(
    owner: &Device,
    dtype: DType,
    x_shape: &[usize],
    w_shape: &[usize],
    op: impl AsyncFn(&Tensor, &Tensor) -> Result<Tensor>,
) -> Result<()> {
    let [x, gpu_x] = operand(owner, dtype, x_shape, 2).await?;
    let [w, gpu_w] = operand(owner, dtype, w_shape, 3).await?;
    let gradients: &[_] = match dtype {
        DType::BF16 => &[
            (DType::BF16, DType::BF16),
            (DType::F32, DType::F32),
            (DType::BF16, DType::F32),
            (DType::F32, DType::BF16),
        ],
        DType::F16 | DType::F32 => &[(DType::F32, DType::F32)],
        DType::F64 => &[(DType::F64, DType::F64)],
        _ => return exact(&op(&x, &w).await?, &op(&gpu_x, &gpu_w).await?, owner).await,
    };
    for &(dx, dw) in gradients {
        let (x, w) = (x.with_grad_dtype(dx)?, w.with_grad_dtype(dw)?);
        let (gpu_x, gpu_w) = (gpu_x.with_grad_dtype(dx)?, gpu_w.with_grad_dtype(dw)?);
        let expected = op(&x, &w).await?;
        let actual = op(&gpu_x, &gpu_w).await?;
        exact(&expected, &actual, owner).await?;
        let (mut reference, mut store) = (GradStore::new(), GradStore::new());
        for (seed, moved) in coverage::stepped_seeds(&expected, owner).await? {
            reference.accumulate(&expected, Some(&seed)).await?;
            store.accumulate(&actual, Some(&moved)).await?;
            for (cpu, gpu) in [(&x, &gpu_x), (&w, &gpu_w)] {
                exact(reference.get(cpu)?.unwrap(), store.get(gpu)?.unwrap(), owner).await?;
            }
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V and Float64"]
async fn convolutions() -> Result<()> {
    let owner = vulkan(&["conv", "data", "binary"])?;
    for dtype in cases().values {
        let c = Conv1dConfig {
            groups: 2,
            stride: 2,
            dilation: 2,
            padding: Conv1dPadding::Causal,
        };
        check(&owner, dtype, &[1, 4, 9], &[6, 2, 3], async |x, w| {
            conv1d(x, w, c).await
        })
        .await?;
        let c = Conv2dConfig {
            groups: 2,
            stride: [2, 1],
            dilation: [1, 2],
            padding: [[1, 0], [1, 2]],
        };
        check(&owner, dtype, &[1, 4, 4, 7], &[6, 2, 2, 3], async |x, w| {
            conv2d(x, w, c).await
        })
        .await?;
        let c = ConvTranspose1dConfig {
            groups: 2,
            stride: 2,
            dilation: 2,
            padding: [1, 2],
            output_padding: 1,
        };
        check(&owner, dtype, &[1, 4, 5], &[4, 3, 3], async |x, w| {
            conv_transpose1d(x, w, c).await
        })
        .await?;
        let c = ConvTranspose2dConfig {
            groups: 2,
            stride: [1, 2],
            dilation: [2, 1],
            padding: [[1, 0], [2, 1]],
            output_padding: [0, 1],
        };
        check(&owner, dtype, &[1, 4, 3, 4], &[4, 3, 2, 3], async |x, w| {
            conv_transpose2d(x, w, c).await
        })
        .await?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V"]
async fn empty_and_coordinates() -> Result<()> {
    let owner = vulkan(&["conv", "data", "binary"])?;
    check(&owner, DType::F32, &[1, 2, 2], &[3, 2, 3], async |x, w| {
        conv1d(x, w, Default::default()).await
    })
    .await?;
    check(&owner, DType::F32, &[1, 0, 3], &[3, 0, 2], async |x, w| {
        conv1d(x, w, Default::default()).await
    })
    .await?;
    // Tiny results; all individual fields fit, but not the stride plus the last tap.
    let x = Tensor::from_slice_on(&[1f32, 2.], &[1, 1, 2], &owner).await?;
    let max = u32::MAX as usize;
    let ordinary = Conv1dConfig {
        stride: max,
        dilation: 2,
        padding: Conv1dPadding::Explicit([max, 1]),
        groups: 1,
    };
    let transpose = ConvTranspose1dConfig {
        stride: max,
        dilation: 2,
        padding: [max, 0],
        ..Default::default()
    };
    for result in [
        conv1d(&x, &x, ordinary).await,
        conv_transpose1d(&x.with_grad()?, &x, transpose).await,
    ] {
        let err = result.unwrap_err();
        assert!(err.is::<UnsupportedOperation>(), "{err:#}");
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V with features=none"]
async fn no_float64() -> Result<()> {
    let owner = vulkan(&["conv"])?;
    let x = Tensor::from_slice_on(&[1f64, 2.], &[1, 1, 2], &owner).await?;
    for source in [x.clone(), x.with_grad()?] {
        let err = conv1d(&source, &x, Default::default()).await.unwrap_err();
        assert!(err.is::<UnsupportedOperation>(), "{err:#}");
        let input = source.reshape(&[1, 1, 1, 2])?;
        let config = Pool2dConfig::new([1, 2]);
        for result in [avg_pool2d(&input, config).await, max_pool2d(&input, config).await] {
            let err = result.unwrap_err();
            assert!(err.is::<UnsupportedOperation>(), "{err:#}");
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires the filtered conv bundle documented in backends/wgpu"]
async fn filtered_backward() -> Result<()> {
    let owner = vulkan(&["conv"])?;
    let x = Tensor::from_slice_on(&[1f32, 2.], &[1, 1, 2], &owner)
        .await?
        .with_grad()?;
    let w = Tensor::from_slice_on(&[3f32], &[1, 1, 1], &owner).await?.with_grad()?;
    let c = Conv1dConfig::default();
    let y = clumsy_tensor::no_grad(conv1d(&x, &w, c)).await?;
    assert!(!y.requires_grad());
    let y = conv1d(&x, &w.detach(), c).await?;
    let grad = backward(&y, Some(&x.detach()), BackwardMode::Detached).await?;
    exact(
        &Tensor::from_slice(&[3f32, 6.], &[1, 1, 2])?,
        grad.get(&x)?.unwrap(),
        &owner,
    )
    .await?;
    let b = Tensor::from_slice_on(&[BF16::from_f32(1.)], &[1, 1, 1, 1], &owner).await?;
    let wide = b.with_grad()?;
    let narrow = b.with_grad_dtype(DType::BF16)?;
    let t = ConvTranspose2dConfig::default();
    conv_transpose2d(&b, &wide, t).await?;
    for (result, name) in [
        (conv1d(&x, &w, c).await, "clumsy_conv_weight_backward_f32"),
        (
            conv1d(&x.narrow(2, 0, 0)?, &w, c).await,
            "clumsy_conv_weight_backward_f32",
        ),
        (
            conv_transpose2d(&narrow, &wide, t).await,
            "clumsy_conv_input_backward_bf16_f32_bf16",
        ),
        (
            conv_transpose2d(&b, &narrow, t).await,
            "clumsy_conv_weight_backward_bf16",
        ),
    ] {
        let err = result.unwrap_err();
        assert_eq!(
            err.downcast_ref::<UnsupportedOperation>().map(|e| e.operation),
            Some(name),
            "{err:#}"
        );
    }
    Ok(())
}

async fn check_pool(
    owner: &Device,
    inputs: &[Tensor; 2],
    config: Pool2dConfig,
    maximum: bool,
    gradient: Option<DType>,
) -> Result<()> {
    let apply = async |x: &Tensor| {
        if maximum {
            max_pool2d(x, config).await
        } else {
            avg_pool2d(x, config).await
        }
    };
    let check = async |expected: &Tensor, actual: &Tensor, adjoint: bool| -> Result<()> {
        if maximum {
            return exact(expected, actual, owner).await;
        }
        // Division need not round identically on Vulkan. Use the spatial
        // JVP bound for F64 and the WGPU gradient bound for F32 overlaps.
        if expected.dtype() == DType::F64 {
            assert!(actual.device().same_device(&owner.as_ref()));
            assert_eq!(actual.shape(), expected.shape());
            let actual = actual.detach().to_device(&Device::Cpu).await?;
            for (&a, &b) in actual.as_slice::<f64>()?.iter().zip(expected.as_slice::<f64>()?.iter()) {
                assert!((a - b).abs() <= 3e-11 * b.abs().max(1.), "{a} vs CPU {b}");
            }
            Ok(())
        } else if adjoint {
            coverage::compare(actual, expected, owner, true).await
        } else {
            exact(expected, actual, owner).await
        }
    };
    check_spatial(owner, inputs, gradient, apply, check).await
}

async fn check_spatial(
    owner: &Device,
    [cpu, gpu]: &[Tensor; 2],
    gradient: Option<DType>,
    apply: impl AsyncFn(&Tensor) -> Result<Tensor>,
    check: impl AsyncFn(&Tensor, &Tensor, bool) -> Result<()>,
) -> Result<()> {
    let Some(dtype) = gradient else {
        return exact(&apply(cpu).await?, &apply(gpu).await?, owner).await;
    };
    let (x, gpu_x) = (cpu.with_grad_dtype(dtype)?, gpu.with_grad_dtype(dtype)?);
    let (y, gpu_y) = (apply(&x).await?, apply(&gpu_x).await?);
    check(&y, &gpu_y, false).await?;
    let (mut reference, mut store) = (GradStore::new(), GradStore::new());
    for (seed, moved) in coverage::stepped_seeds(&y, owner).await? {
        reference.accumulate(&y, Some(&seed)).await?;
        store.accumulate(&gpu_y, Some(&moved)).await?;
        check(reference.get(&x)?.unwrap(), store.get(&gpu_x)?.unwrap(), true).await?;
    }
    if matches!(x.dtype(), DType::F32 | DType::F64) {
        let [v, gpu_v] = operand(owner, dtype, &x.shape(), 3).await?;
        let expected = jvp(&[&y], &[&x], &[&v], ConstantOutputs::Reject).await?;
        let actual = jvp(&[&gpu_y], &[&gpu_x], &[&gpu_v], ConstantOutputs::Reject).await?;
        check(&expected[0], &actual[0], false).await?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V and Float64"]
async fn pooling() -> Result<()> {
    let owner = vulkan(&["conv", "data", "binary"])?;
    let overlap = Pool2dConfig {
        kernel: [3, 3],
        stride: [1, 2],
    };
    for dtype in cases().values {
        let x = operand(&owner, dtype, &[1, 3, 7, 11], 2).await?;
        let real = matches!(dtype, DType::F32 | DType::F64);
        check_pool(&owner, &x, overlap, false, real.then_some(dtype)).await?;
        check_pool(&owner, &x, overlap, true, None).await?;
        let gradients: &[_] = match dtype {
            DType::F32 | DType::F16 => &[DType::F32],
            DType::F64 => &[DType::F64],
            DType::BF16 => &[DType::F32, DType::BF16],
            _ => continue,
        };
        let wide = operand(&owner, dtype, &[1, 1, 2, 265], 2).await?;
        let replay = Pool2dConfig {
            kernel: [1, 257],
            stride: [1, 3],
        };
        for &grad in gradients {
            check_pool(&owner, &x, overlap, true, Some(grad)).await?;
            check_pool(&owner, &wide, replay, true, Some(grad)).await?;
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V"]
async fn pool_boundaries() -> Result<()> {
    let owner = vulkan(&["conv", "data", "binary"])?;
    // First equal (including -0), last NaN. Byte offset 255 is a winner, not a sentinel.
    let mut data = [0f32; 512];
    data[0] = -0.;
    data[510] = f32::from_bits(0x7fc0_0001);
    data[511] = f32::from_bits(0x7fc0_0002);
    let x = Tensor::from_slice(&data, &[1, 2, 1, 256])?;
    let pair = [x.clone(), x.to_device(&owner).await?];
    for width in [1, 256, 257] {
        check_pool(&owner, &pair, Pool2dConfig::new([1, width]), true, Some(DType::F32)).await?;
    }
    check_pool(&owner, &pair, Pool2dConfig::new([2, 1]), false, Some(DType::F32)).await?;
    let max = u32::MAX as usize;
    let x = pair[1]
        .narrow(1, 0, 1)?
        .narrow(3, 0, 1)?
        .broadcast_as(&[1, 1, 1, max + 2])?;
    let config = Pool2dConfig {
        kernel: [1, 2],
        stride: [1, max],
    };
    let err = max_pool2d(&x, config).await.unwrap_err();
    assert!(err.is::<UnsupportedOperation>(), "{err:#}");
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires the filtered pooling bundle documented in backends/wgpu"]
async fn filtered_pooling() -> Result<()> {
    let owner = vulkan(&["conv"])?;
    let x = Tensor::from_slice_on(&[1f32, 2.], &[1, 1, 1, 2], &owner)
        .await?
        .with_grad()?;
    let c = Pool2dConfig::new([1, 2]);
    assert!(!clumsy_tensor::no_grad(avg_pool2d(&x, c)).await?.requires_grad());
    assert!(!clumsy_tensor::no_grad(max_pool2d(&x, c)).await?.requires_grad());
    let b = Tensor::from_slice_on(&[BF16::ONE; 2], &[1, 1, 1, 2], &owner).await?;
    let wide = b.with_grad()?;
    let y = max_pool2d(&wide, c).await?;
    let seed = x.detach().narrow(3, 1, 1)?;
    let store = backward(&y, Some(&seed), BackwardMode::Detached).await?;
    exact(
        &Tensor::from_slice(&[2f32, 0.], &[1, 1, 1, 2])?,
        store.get(&wide)?.unwrap(),
        &owner,
    )
    .await?;
    for (result, name) in [
        (avg_pool2d(&x, c).await, "clumsy_avg_pool2d_backward_f32"),
        (
            max_pool2d(&x, Pool2dConfig::new([1, 1])).await,
            "clumsy_max_pool2d_backward_f32",
        ),
        (
            max_pool2d(&x.narrow(3, 0, 1)?, c).await,
            "clumsy_max_pool2d_backward_f32",
        ),
        (
            max_pool2d(&b.with_grad_dtype(DType::BF16)?, c).await,
            "clumsy_max_pool2d_saved_backward_bf16",
        ),
    ] {
        let err = result.unwrap_err();
        assert_eq!(
            err.downcast_ref::<UnsupportedOperation>().map(|e| e.operation),
            Some(name),
            "{err:#}"
        );
    }
    Ok(())
}

async fn check_map(
    owner: &Device,
    inputs: &[Tensor; 2],
    interpolate: bool,
    apply: impl AsyncFn(&Tensor) -> Result<Tensor>,
) -> Result<()> {
    let dtype = inputs[0].dtype();
    let gradient = matches!(dtype, DType::F32 | DType::F64).then_some(dtype);
    let check = async |expected: &Tensor, actual: &Tensor, _: bool| -> Result<()> {
        if !interpolate {
            return exact(expected, actual, owner).await;
        }
        // Use the bilinear fixture and F64 spatial JVP bounds for both
        // interpolators. Integer and narrow forwards above are bit-exact.
        assert!(actual.device().same_device(&owner.as_ref()));
        assert_eq!(actual.shape(), expected.shape());
        assert_eq!(actual.dtype(), dtype);
        let tolerance = if dtype == DType::F64 { 3e-11 } else { 3e-6 };
        let actual = actual
            .detach()
            .to_device(&Device::Cpu)
            .await?
            .to_dtype(DType::F64)
            .await?;
        let expected = expected.detach().to_dtype(DType::F64).await?;
        for (&a, &b) in actual.as_slice::<f64>()?.iter().zip(expected.as_slice::<f64>()?.iter()) {
            assert!((a - b).abs() <= tolerance * b.abs().max(1.), "{a} vs CPU {b}");
        }
        Ok(())
    };
    check_spatial(owner, inputs, gradient, apply, check).await
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V and Float64"]
async fn columns() -> Result<()> {
    let owner = vulkan(&["conv", "data", "binary"])?;
    let line = Patch1dConfig {
        padding: [2, 1],
        dilation: 2,
        ..Patch1dConfig::new(3)
    };
    let patch = Patch2dConfig {
        kernel: [2, 3],
        stride: [2, 1],
        dilation: [1, 2],
        padding: [[1, 0], [2, 1]],
    };
    for dtype in cases().values {
        let x = operand(&owner, dtype, &[2, 3, 11], 2).await?;
        check_map(&owner, &x, false, async |x| unfold1d(x, line).await).await?;
        let cols = operand(&owner, dtype, &[2, 9, 10], 3).await?;
        check_map(&owner, &cols, false, async |x| fold1d(x, 11, line).await).await?;
        let x = operand(&owner, dtype, &[1, 3, 5, 9], 2).await?;
        check_map(&owner, &x, false, async |x| unfold2d(x, patch).await).await?;
        let cols = operand(&owner, dtype, &[1, 18, 24], 3).await?;
        check_map(&owner, &cols, false, async |x| fold2d(x, [5, 9], patch).await).await?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V and Float64"]
async fn resize() -> Result<()> {
    let owner = vulkan(&["conv", "data", "binary"])?;
    for dtype in cases().values {
        let x = operand(&owner, dtype, &[2, 3, 5, 7], 2).await?;
        check_map(&owner, &x, false, async |x| upsample_nearest2d(x, [7, 4]).await).await?;
        if !matches!(dtype, DType::I64 | DType::U16) {
            for align in [false, true] {
                check_map(&owner, &x, true, async |x| upsample_bilinear2d(x, [3, 9], align).await).await?;
            }
        }
        if matches!(dtype, DType::F32 | DType::F64 | DType::U8) {
            check_map(&owner, &x, true, async |x| resize_bicubic2d_aa(x, [8, 3]).await).await?;
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V"]
async fn spatial_boundaries() -> Result<()> {
    let owner = vulkan(&["conv", "data", "binary"])?;
    let x = operand(&owner, DType::F32, &[1, 1, 2, 2], 2).await?;
    check_map(&owner, &x, false, async |x| {
        unfold2d(x, Patch2dConfig::new([3, 3])).await
    })
    .await?;
    check_map(&owner, &x, false, async |x| upsample_nearest2d(x, [0, 3]).await).await?;
    check_map(&owner, &x, false, async |x| upsample_bilinear2d(x, [0, 3], true).await).await?;
    check_map(&owner, &x, false, async |x| resize_bicubic2d_aa(x, [0, 3]).await).await?;
    check_map(&owner, &x, true, async |x| resize_bicubic2d_aa(x, [5, 5]).await).await?;
    let max = u32::MAX as usize;
    let wide = x[1].view(DynLayout::strided(&[1, 1, 1, max], &[0; 4])?, 0)?;
    let oversized = Patch1dConfig {
        kernel: 2,
        stride: max,
        dilation: 2,
        padding: [max, 1],
    };
    for result in [
        upsample_nearest2d(&wide, [1, 3]).await,
        unfold1d(&x[1].view(DynLayout::contiguous(&[1, 1, 4])?, 0)?, oversized).await,
        fold1d(&x[1].view(DynLayout::contiguous(&[1, 2, 2])?, 0)?, 4, oversized).await,
    ] {
        let err = result.unwrap_err();
        assert!(err.is::<UnsupportedOperation>(), "{err:#}");
    }
    let half = operand(&owner, DType::F16, &[1, 1, 2, 2], 2).await?[1].with_grad()?;
    assert!(unfold2d(&half, Patch2dConfig::new([1, 2])).await.is_err());
    assert!(upsample_nearest2d(&half, [2, 3]).await.is_err());
    assert!(upsample_bilinear2d(&half, [2, 3], true).await.is_err());
    assert!(resize_bicubic2d_aa(&half.detach(), [2, 3]).await.is_err());
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V with features=none"]
async fn spatial_no_float64() -> Result<()> {
    let owner = vulkan(&["conv"])?;
    let x = Tensor::from_slice_on(&[1f64, 2.], &[1, 1, 1, 2], &owner).await?;
    let patch = Patch2dConfig::new([1, 2]);
    // Exact copies don't need Float64 arithmetic, but their adjoints do.
    let cols = unfold2d(&x, patch).await?;
    upsample_nearest2d(&x, [1, 3]).await?;
    let u = Tensor::from_slice_on(&[1u8, 2], &[1, 1, 1, 2], &owner).await?;
    for result in [
        unfold2d(&x.with_grad()?, patch).await,
        fold2d(&cols, [1, 2], patch).await,
        upsample_nearest2d(&x.with_grad()?, [1, 3]).await,
        upsample_bilinear2d(&x, [1, 3], false).await,
        upsample_bilinear2d(&u, [1, 3], false).await,
        resize_bicubic2d_aa(&x, [1, 3]).await,
    ] {
        let err = result.unwrap_err();
        assert!(err.is::<UnsupportedOperation>(), "{err:#}");
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires the filtered spatial bundle documented in backends/wgpu"]
async fn filtered_spatial() -> Result<()> {
    let owner = vulkan(&["conv"])?;
    let x = Tensor::from_slice_on(&[1f32, 2.], &[1, 1, 1, 2], &owner)
        .await?
        .with_grad()?;
    let cols = Tensor::from_slice_on(&[1f64, 2.], &[1, 2, 1], &owner)
        .await?
        .with_grad()?;
    let patch = Patch2dConfig::new([1, 2]);
    clumsy_tensor::no_grad(unfold2d(&x, patch)).await?;
    clumsy_tensor::no_grad(fold2d(&cols, [1, 2], patch)).await?;
    clumsy_tensor::no_grad(upsample_nearest2d(&x, [1, 3])).await?;
    clumsy_tensor::no_grad(upsample_bilinear2d(&x, [1, 3], false)).await?;
    for (result, name) in [
        (unfold2d(&x, patch).await, "clumsy_col2im_f32"),
        (unfold2d(&x, Patch2dConfig::new([2, 2])).await, "clumsy_col2im_f32"),
        (fold2d(&cols, [1, 2], patch).await, "clumsy_im2col_f64"),
        (upsample_nearest2d(&x, [1, 3]).await, "clumsy_nearest2d_backward_f32"),
        (
            upsample_bilinear2d(&x, [0, 3], true).await,
            "clumsy_bilinear2d_backward_f32",
        ),
        (resize_bicubic2d_aa(&x, [1, 3]).await, "clumsy_resize_bicubic_axis_f32"),
    ] {
        let err = result.unwrap_err();
        assert_eq!(
            err.downcast_ref::<UnsupportedOperation>().map(|e| e.operation),
            Some(name),
            "{err:#}"
        );
    }
    Ok(())
}
