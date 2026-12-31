#![cfg(any(feature = "cublaslt", feature = "hipblaslt"))]
use clumsy_gpu_driver::blaslt::Stats;
use clumsy_tensor::{
    BF16,
    Cast,
    CastImpl,
    Device,
    DynLayout,
    F8E4M3FN,
    F8E5M2,
    F16,
    Gemm,
    Result,
    Tensor,
    TensorElement,
};

fn stats(device: &Device) -> Stats {
    match device {
        #[cfg(feature = "cublaslt")]
        Device::Cuda(device) => device.vendor_gemm_stats(),
        #[cfg(feature = "hipblaslt")]
        Device::Hip(device) => device.vendor_gemm_stats(),
        _ => Stats::default(),
    }
}
fn device(cuda: bool) -> Result<Device> {
    let images = if let Some(path) = std::env::var_os("CLUMSY_GEMM_IMAGES") {
        clumsy_tensor::Image::from_directory(std::path::Path::new(&path))?
    } else {
        Vec::new()
    };
    if cuda {
        #[cfg(feature = "cublaslt")]
        {
            Ok(Device::Cuda(clumsy_tensor::CudaDevice::with_images(0, images)?))
        }
        #[cfg(not(feature = "cublaslt"))]
        {
            anyhow::bail!("CUDA vendor backend is not enabled")
        }
    } else {
        #[cfg(feature = "hipblaslt")]
        {
            Ok(Device::Hip(clumsy_tensor::HipDevice::with_images(0, images)?))
        }
        #[cfg(not(feature = "hipblaslt"))]
        {
            anyhow::bail!("HIP vendor backend is not enabled")
        }
    }
}
async fn matrix<T: TensorElement + CastImpl<f64>>(
    device: &Device,
    operation: Gemm,
    bt: bool,
    required: bool,
) -> Result<()>
where
    f64: CastImpl<T>,
{
    let (m, n, k) = (64usize, 96usize, 128usize);
    let before = stats(device);
    // Distinct allocations and values with the same plan must never retain
    // stale operand/output addresses. Dyadic values keep the oracle exact.
    for revision in 0..2 {
        let av: Vec<T> = (0..m * k)
            .map(|i| (((i * 17 % 5) as f64 - 2. + revision as f64) / 8.).conv())
            .collect();
        let bv: Vec<T> = (0..n * k).map(|i| (((i * 23 % 7) as f64 - 3.) / 8.).conv()).collect();
        let a = Tensor::from_slice_on(&av, &[m, k], device).await?;
        let b = Tensor::from_slice_on(&bv, &[bv.len()], device)
            .await?
            .view(DynLayout::strided(&[k, n], &if bt { [1, k] } else { [n, 1] })?, 0)?;
        let out = clumsy_tensor::operation::linalg::gemm(&a, &b, operation)
            .await?
            .to_device(&Device::Cpu)
            .await?;
        assert!(out.layout().dims().eq([m, n]));
        assert_eq!(out.dtype(), T::DTYPE);
        for row in 0..m {
            for col in 0..n {
                let sum = (0..k)
                    .map(|p| {
                        av[row * k + p].conv::<f64>() * bv[if bt { col * k + p } else { p * n + col }].conv::<f64>()
                    })
                    .sum::<f64>();
                assert_eq!(
                    out.as_slice::<T>()?[row * n + col].conv::<f64>(),
                    sum.conv::<T>().conv::<f64>(),
                    "{:?} {device:?} {operation:?} bt={bt} revision={revision} at {row}/{col}",
                    T::DTYPE
                );
            }
        }
    }
    let after = stats(device);
    let calls = after.executions - before.executions;
    if required {
        assert_eq!(
            calls,
            2,
            "{:?} {operation:?} bt={bt} silently bypassed the vendor library",
            T::DTYPE
        );
    }
    if calls == 2 {
        assert!(
            after.cache_hits > before.cache_hits,
            "equal problems did not reuse a vendor plan"
        );
    }
    println!(
        "VENDOR_ROUTE dtype={:?} operation={operation:?} bt={bt} executions={calls} cache_hits={} workspace={}",
        T::DTYPE,
        after.cache_hits - before.cache_hits,
        after.workspace_bytes
    );
    Ok(())
}
async fn layouts(device: &Device) -> Result<()> {
    let a = Tensor::from_slice_on(&vec![0.5f32; 2 * 16 * 32], &[2, 1, 16, 32], device).await?;
    let b = Tensor::from_slice_on(&vec![0.25f32; 3 * 32 * 16], &[1, 3, 32, 16], device).await?;
    let before = stats(device);
    let output = a.matmul(&b, None).await?.to_device(&Device::Cpu).await?;
    assert!(output.layout().dims().eq([2, 3, 16, 16]));
    assert!(output.as_slice::<f32>()?.iter().all(|&x| x == 4.));

    assert_eq!(
        stats(device).executions - before.executions,
        6,
        "broadcast batch did not use vendor plans"
    );

    let a = Tensor::from_slice_on(&[0.5f32; 43], &[43], device)
        .await?
        .view(DynLayout::strided(&[3, 7], &[14, 2])?, 1)?;
    let b = Tensor::from_slice_on(&[0.25f32; 35], &[7, 5], device).await?;
    let before = stats(device).executions;
    let output = a.matmul(&b, None).await?.to_device(&Device::Cpu).await?;
    assert_eq!(output.as_slice::<f32>()?, [0.875; 15]);
    assert_eq!(
        stats(device).executions,
        before,
        "unsupported strides should retain the custom implementation"
    );
    // The first HIP batch is aligned and enqueues; the second has only 4-byte
    // alignment. Falling back must rebind device metadata and overwrite both.
    let mut values = vec![99f32; 1025];
    values[..512].fill(0.5);
    values[513..].fill(0.75);
    let a = Tensor::from_slice_on(&values, &[1025], device)
        .await?
        .view(DynLayout::strided(&[2, 16, 32], &[513, 32, 1])?, 0)?;
    let b = Tensor::from_slice_on(&vec![0.25f32; 32 * 16], &[32, 16], device).await?;
    let before = stats(device).executions;
    let output = a.matmul(&b, None).await?.to_device(&Device::Cpu).await?;
    assert!(output.as_slice::<f32>()?[..256].iter().all(|&x| x == 4.));
    assert!(output.as_slice::<f32>()?[256..].iter().all(|&x| x == 6.));
    #[cfg(feature = "hipblaslt")]
    if matches!(device, Device::Hip(_)) {
        assert_eq!(
            stats(device).executions - before,
            1,
            "expected a later-batch alignment fallback"
        );
    }
    let _ = before;
    for (a, b) in [([3, 0], [0, 7]), ([0, 3], [3, 2])] {
        let lhs = Tensor::from_slice_on(&vec![0f32; a.iter().product()], &a, device).await?;
        let rhs = Tensor::from_slice_on(&vec![0f32; b.iter().product()], &b, device).await?;
        let output = lhs.matmul(&rhs, None).await?.to_device(&Device::Cpu).await?;
        assert_eq!(output.numel(), a[0] * b[1]);
        assert!(output.as_slice::<f32>()?.iter().all(|&x| x == 0.));
    }
    Ok(())
}
async fn replay_batches(device: &Device) -> Result<()> {
    use clumsy_tensor::{
        NativeGraphCapture,
        TensorMut,
    };

    for stride in [1, 2] {
        let mut values = vec![0.5f32; 4 * 16 * 32];
        let mut lhs = TensorMut::from_slice_on(&values, &[4, 16, 32], device).await?;
        let rhs = Tensor::from_slice_on(&vec![0.25f32; 4 * 32 * 16 * stride], &[4 * 32 * 16 * stride], device)
            .await?
            .view(
                DynLayout::strided(&[4, 32, 16], &[512 * stride, 16 * stride, stride])?,
                0,
            )?;
        drop(lhs.matmul(&rhs, None).await?);
        let mut frame = NativeGraphCapture::record(device)?;
        drop(lhs.matmul(&rhs, None).await?);
        let before = stats(device).executions;
        // SAFETY: no provisional outputs escape; this stream runs only the recorded product.
        unsafe { frame.begin_capture()? };
        let output = lhs.matmul(&rhs, None).await;
        let graph = frame.finish();
        let output = output?;
        let mut graph = graph?;
        // Only the non-unit inner stride requires a custom launch and device axes.
        assert_eq!(stats(device).executions - before, u64::from(stride == 1));
        for sign in [1., -1.] {
            for (i, row) in values.chunks_mut(16 * 32).enumerate() {
                row.fill(sign * i as f32);
            }
            lhs.set_slice(&values).await?;
            // SAFETY: both operands stay live; updates and readbacks use the same stream.
            unsafe { graph.launch()? };
            let host = output.to_device(&Device::Cpu).await?;
            for (i, matrix) in host.as_slice::<f32>()?.chunks(16 * 16).enumerate() {
                assert!(matrix.iter().all(|&x| x == sign * i as f32 * 8.));
            }
        }
    }
    Ok(())
}
async fn all(cuda: bool) -> Result<()> {
    let device = device(cuda)?;
    let full = Gemm::default();
    let half = Gemm {
        reduced_accumulator_precision: true,
        ..full
    };
    for bt in [false, true] {
        matrix::<f32>(&device, full, bt, true).await?;
        matrix::<f64>(&device, full, bt, cuda).await?;
        matrix::<F16>(&device, full, bt, true).await?;
        matrix::<BF16>(&device, full, bt, true).await?;
        matrix::<F16>(&device, half, bt, false).await?;
        matrix::<F8E4M3FN>(&device, full, bt, !cuda || bt).await?;
        matrix::<F8E5M2>(&device, full, bt, !cuda).await?;
        matrix::<F8E4M3FN>(&device, half, bt, false).await?;
        matrix::<F8E5M2>(&device, half, bt, false).await?;
    }
    matrix::<f32>(
        &device,
        Gemm {
            reduced_precision: true,
            ..full
        },
        false,
        true,
    )
    .await?;
    layouts(&device).await?;
    replay_batches(&device).await?;
    device.synchronize().await
}
async fn strided_batches<T: TensorElement + CastImpl<f32> + PartialEq + core::fmt::Debug>(
    device: &Device,
    operation: Gemm,
) -> Result<()>
where
    f32: CastImpl<T>,
{
    let values = |len: usize| {
        (0..len)
            .map(|i| (1. + (i % 13) as f32 / 8.).conv::<T>())
            .collect::<Vec<_>>()
    };
    let left = Tensor::from_slice(&values(3 * 528), &[3 * 528])?;
    let right = Tensor::from_slice(&values(3 * 16 * 32), &[3, 16, 32])?;
    let left_gpu = Tensor::from_slice_on(&values(3 * 528), &[3 * 528], device).await?;
    let right_gpu = Tensor::from_slice_on(&values(3 * 16 * 32), &[3, 16, 32], device).await?;
    let layout = DynLayout::strided(&[3, 16, 32], &[528, 32, 1])?;
    for (count, broadcast) in [(1, false), (3, false), (2, true)] {
        let lhs = left.view(layout.clone(), 0)?.narrow(0, 0, count)?;
        let rhs = right
            .narrow(0, 0, if broadcast { 1 } else { count })?
            .permute(&[0, 2, 1])?;
        let expected = clumsy_tensor::operation::linalg::gemm(&lhs, &rhs, operation).await?;
        let lhs = left_gpu.view(layout.clone(), 0)?.narrow(0, 0, count)?;
        let rhs = right_gpu
            .narrow(0, 0, if broadcast { 1 } else { count })?
            .permute(&[0, 2, 1])?;
        let before = stats(device).executions;
        let actual = clumsy_tensor::operation::linalg::gemm(&lhs, &rhs, operation)
            .await?
            .to_device(&Device::Cpu)
            .await?;
        assert_eq!(&*actual.as_slice::<T>()?, &*expected.as_slice::<T>()?);

        assert_eq!(
            stats(device).executions - before,
            1,
            "strided batch should be one native operation"
        );
    }
    Ok(())
}
#[cfg(feature = "cublaslt")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and cuBLASLt"]
async fn cuda_vendor_strided_batches() -> Result<()> {
    let device = device(true)?;
    strided_batches::<BF16>(&device, Gemm::default()).await?;
    strided_batches::<f32>(
        &device,
        Gemm {
            reduced_precision: true,
            ..Gemm::default()
        },
    )
    .await?;
    layouts(&device).await
}
#[cfg(feature = "hipblaslt")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP and hipBLASLt"]
async fn hip_vendor_strided_batches() -> Result<()> {
    strided_batches::<BF16>(&device(false)?, Gemm::default()).await
}
#[cfg(feature = "cublaslt")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA, cuBLASLt and NN images for fallback cases"]
async fn cuda_vendor_gemm_preserves_precision_layout_and_plan_ownership() -> Result<()> {
    all(true).await
}
#[cfg(all(feature = "cublaslt", not(feature = "built-in")))]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and cuBLASLt; deliberately supplies no custom NN images"]
async fn cuda_vendor_f64_preflight_allows_implicit_transfer_without_images() -> Result<()> {
    let device = Device::cuda(0)?;
    let a = Tensor::from_slice_on(&vec![0.5f64; 64 * 128], &[64, 128], &device).await?;
    let b = Tensor::from_slice(&vec![0.25f64; 128 * 96], &[128, 96])?;
    let previous = clumsy_tensor::transfer::auto_transfer_enabled();
    clumsy_tensor::transfer::set_auto_transfer(true);
    let result = a.matmul(&b, None).await;
    clumsy_tensor::transfer::set_auto_transfer(previous);
    let output = result?.to_device(&Device::Cpu).await?;
    assert!(output.as_slice::<f64>()?.iter().all(|&x| x == 16.));
    assert_eq!(
        stats(&device).executions,
        1,
        "FP64 preflight should permit cuBLASLt without custom images"
    );
    Ok(())
}
#[cfg(feature = "hipblaslt")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP, hipBLASLt and NN images for fallback cases"]
async fn hip_vendor_gemm_preserves_precision_layout_and_plan_ownership() -> Result<()> {
    all(false).await
}
