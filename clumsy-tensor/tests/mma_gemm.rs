use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
#[cfg(all(feature = "hip", not(feature = "hipblaslt")))]
use clumsy_tensor::operation::{
    creation,
    shape,
};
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

async fn storage<T: TensorElement + CastImpl<f32>>(device: &Device) -> Result<()>
where
    f32: CastImpl<T>,
{
    for half in [false, true] {
        let operation = Gemm {
            reduced_precision: false,
            reduced_accumulator_precision: half,
        };
        for (m, n, k, bt, stride) in [(3, 5, 7, false, 2), (64, 128, 128, false, 1), (64, 128, 128, true, 1)] {
            let av: Vec<T> = (0..m * k).map(|i| (((i * 17 % 5) as f32 - 2.) / 8.).conv()).collect();
            let bv: Vec<T> = (0..n * k).map(|i| (((i * 23 % 7) as f32 - 3.) / 8.).conv()).collect();
            let offset = usize::from(stride == 2);
            let mut padded = vec![0f32.conv::<T>(); m * k * stride + offset];
            for (i, &x) in av.iter().enumerate() {
                padded[offset + i * stride] = x;
            }
            let a = Tensor::from_slice_on(&padded, &[padded.len()], device)
                .await?
                .view(DynLayout::strided(&[m, k], &[k * stride, stride])?, offset)?;
            let b = Tensor::from_slice_on(&bv, &[bv.len()], device)
                .await?
                .view(DynLayout::strided(&[k, n], &if bt { [1, k] } else { [n, 1] })?, 0)?;
            let out = clumsy_tensor::operation::linalg::gemm(&a, &b, operation).await?;
            assert_eq!(out.dtype(), T::DTYPE);
            assert!(out.layout().dims().eq([m, n]));
            let cpu = out.to_device(&Device::Cpu).await?;
            let got = cpu.as_slice::<T>()?;
            for row in 0..m {
                for col in 0..n {
                    let sum = (0..k)
                        .map(|p| {
                            av[row * k + p].conv::<f32>() * bv[if bt { col * k + p } else { p * n + col }].conv::<f32>()
                        })
                        .sum::<f32>();
                    assert_eq!(
                        got[row * n + col].conv::<f32>(),
                        sum.conv::<T>().conv::<f32>(),
                        "{:?} {device:?} half={half} bt={bt} at {row}/{col}",
                        T::DTYPE
                    );
                }
            }
        }
        let av: Vec<T> = (0..24)
            .map(|i| if i < 12 { 0.25f32 } else { 0.5f32 })
            .map(Cast::conv)
            .collect();
        let a = Tensor::from_slice_on(&av, &[2, 1, 3, 4], device).await?;
        let b = Tensor::from_slice_on(&[0.5f32.conv::<T>(); 24], &[1, 3, 4, 2], device).await?;
        let out = clumsy_tensor::operation::linalg::gemm(&a, &b, operation)
            .await?
            .to_device(&Device::Cpu)
            .await?;
        assert!(out.layout().dims().eq([2, 3, 3, 2]));
        for (i, &x) in out.as_slice::<T>()?.iter().enumerate() {
            assert_eq!(x.conv::<f32>(), if i < 18 { 0.5 } else { 1. });
        }
        for (ashape, bshape, yshape) in [([3, 0], [0, 7], [3, 7]), ([0, 3], [3, 2], [0, 2])] {
            let a = Tensor::from_slice_on(&vec![0f32.conv::<T>(); ashape.iter().product()], &ashape, device).await?;
            let b = Tensor::from_slice_on(&vec![0f32.conv::<T>(); bshape.iter().product()], &bshape, device).await?;
            let out = clumsy_tensor::operation::linalg::gemm(&a, &b, operation)
                .await?
                .to_device(&Device::Cpu)
                .await?;
            assert!(out.layout().dims().eq(yshape));
            assert!(out.as_slice::<T>()?.iter().all(|&x| x.conv::<f32>() == 0.));
        }
    }
    Ok(())
}
async fn all(device: &Device) -> Result<()> {
    storage::<F16>(device).await?;
    storage::<BF16>(device).await?;
    storage::<F8E4M3FN>(device).await?;
    storage::<F8E5M2>(device).await?;
    accumulator::<F16>(device).await?;
    accumulator::<F8E4M3FN>(device).await?;
    accumulator::<F8E5M2>(device).await?;
    device.synchronize().await
}
async fn accumulator<T: TensorElement + CastImpl<f32>>(device: &Device) -> Result<()>
where
    f32: CastImpl<T>,
{
    // Positive prefixes overflow an FP16 accumulator before later cancellation.
    // The FP32 accumulator preserves a zero result. Output storage alone cannot
    // identify the accumulator, so exercise the actual arithmetic selection.
    let av: Vec<T> = (0..64 * 128)
        .map(|i| if i % 128 < 64 { 256f32 } else { -256f32 })
        .map(Cast::conv)
        .collect();
    let a = Tensor::from_slice_on(&av, &[64, 128], device).await?;
    let bvalues = vec![256f32.conv::<T>(); 128 * 128];
    let b = Tensor::from_slice_on(&bvalues, &[128, 128], device).await?;
    for half in [false, true] {
        let output = clumsy_tensor::operation::linalg::gemm(
            &a,
            &b,
            Gemm {
                reduced_precision: false,
                reduced_accumulator_precision: half,
            },
        )
        .await?
        .to_device(&Device::Cpu)
        .await?;
        let expected = if half {
            f32::INFINITY.conv::<T>().conv::<f32>()
        } else {
            0.
        };
        assert!(
            output.as_slice::<T>()?.iter().all(|&x| x.conv::<f32>() == expected),
            "{:?} {device:?} half={half}",
            T::DTYPE
        );
    }
    Ok(())
}
#[cfg(feature = "cuda")]
fn cuda() -> Result<Device> {
    if let Some(path) = std::env::var_os("CLUMSY_GEMM_IMAGES") {
        return Ok(Device::Cuda(clumsy_tensor::CudaDevice::with_images(
            0,
            clumsy_tensor::Image::from_directory(std::path::Path::new(&path))?,
        )?));
    }
    Device::cuda(0)
}
#[cfg(feature = "hip")]
fn hip() -> Result<Device> {
    if let Some(path) = std::env::var_os("CLUMSY_GEMM_IMAGES") {
        return Ok(Device::Hip(clumsy_tensor::HipDevice::with_images(
            0,
            clumsy_tensor::Image::from_directory(std::path::Path::new(&path))?,
        )?));
    }
    Device::hip(0)
}
#[clumsy_compute_macros::test]
async fn cpu_configurable_dense_storage_and_layouts() -> Result<()> {
    all(&Device::Cpu).await
}

async fn default_f64(device: &Device) -> Result<()> {
    for (m, n, k, bt, stride, offset) in [
        (65, 131, 17, false, 1, 0),
        (65, 131, 17, true, 1, 0),
        (64, 128, 32, true, 1, 0),
        (65, 132, 20, false, 1, 1),
        (65, 132, 20, true, 1, 1),
        (3, 5, 7, false, 1, 0),
        (65, 131, 17, true, 2, 1),
    ] {
        let mut av: Vec<f64> = (0..m * k).map(|i| ((i * 17 % 29) as f64 - 14.) / 13.).collect();
        let mut bv: Vec<f64> = (0..n * k).map(|i| ((i * 23 % 31) as f64 - 15.) / 17.).collect();
        av[..k].fill(0.);
        av[0] = -1.;
        av[1] = 1. + f64::EPSILON;
        bv[0] = 1.;
        bv[if bt { 1 } else { n }] = 1. - f64::EPSILON;
        let mut a_backing = vec![99.; offset + m * k * stride];
        for (i, &value) in av.iter().enumerate() {
            a_backing[offset + i * stride] = value;
        }
        let mut b_backing = vec![99.; offset + n * k];
        b_backing[offset..].copy_from_slice(&bv);
        let a = Tensor::from_slice_on(&a_backing, &[a_backing.len()], device)
            .await?
            .view(DynLayout::strided(&[m, k], &[k * stride, stride])?, offset)?;
        let b = Tensor::from_slice_on(&b_backing, &[b_backing.len()], device)
            .await?
            .view(DynLayout::strided(&[k, n], &if bt { [1, k] } else { [n, 1] })?, offset)?;
        for explicit in [false, true] {
            let out = if explicit {
                clumsy_tensor::operation::linalg::gemm(&a, &b, Gemm::default()).await?
            } else {
                a.matmul(&b, None).await?
            }
            .to_device(&Device::Cpu)
            .await?;
            assert!(out.layout().dims().eq([m, n]));
            for (index, &actual) in out.as_slice::<f64>()?.iter().enumerate() {
                let (row, col) = (index / n, index % n);
                let mut expected = 0f64;
                for p in 0..k {
                    expected = av[row * k + p].mul_add(bv[if bt { col * k + p } else { p * n + col }], expected);
                }
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "{device:?} {m}/{n}/{k} bt={bt} stride={stride} offset={offset} explicit={explicit} at {row}/{col}"
                );
            }
            assert_eq!(out.as_slice::<f64>()?[0], -f64::EPSILON * f64::EPSILON);
        }
    }
    let a = Tensor::from_slice_on(&[0.25f64; 24], &[2, 1, 3, 4], device).await?;
    let b = Tensor::from_slice_on(&[0.5f64; 24], &[1, 3, 4, 2], device).await?;
    let out = a.matmul(&b, None).await?.to_device(&Device::Cpu).await?;
    assert!(out.layout().dims().eq([2, 3, 3, 2]));
    assert_eq!(out.as_slice::<f64>()?, &[0.5; 36]);
    let a = Tensor::from_slice_on::<f64>(&[], &[3, 0], device).await?;
    let b = Tensor::from_slice_on::<f64>(&[], &[0, 7], device).await?;
    let out = a.matmul(&b, None).await?.to_device(&Device::Cpu).await?;
    assert_eq!(out.as_slice::<f64>()?, &[0.; 21]);
    device.synchronize().await
}

#[clumsy_compute_macros::test]
async fn cpu_default_f64_preserves_layouts_and_fused_order() -> Result<()> {
    default_f64(&Device::Cpu).await
}

#[cfg(all(feature = "cuda", not(feature = "cublaslt")))]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and the current NN image"]
async fn cuda_default_f64_preserves_layouts_and_fused_order() -> Result<()> {
    default_f64(&cuda()?).await
}

#[cfg(all(feature = "hip", not(feature = "hipblaslt")))]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP and the current NN image"]
async fn hip_default_f64_preserves_layouts_and_fused_order() -> Result<()> {
    default_f64(&hip()?).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires SM89+ and the current NN CUDA image"]
async fn cuda_configurable_dense_storage_and_layouts() -> Result<()> {
    all(&cuda()?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP and a matching NN image"]
async fn hip_configurable_dense_storage_and_layouts() -> Result<()> {
    all(&hip()?).await
}
#[cfg(all(feature = "hip", not(feature = "hipblaslt")))]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP BF16 MMA, matching images and 8 GiB free VRAM"]
async fn hip_bf16_large_activation_projection() -> Result<()> {
    let device = hip()?;
    let (m, n, k) = (262144, 11008, 4096);
    let a = creation::full(BF16::from_f32(0.5), &[m, k], &device).await?;
    let w = creation::full(BF16::from_f32(-0.5), &[n, k], &device).await?;
    let b = w.view(DynLayout::strided(&[k, n], &[1, k])?, 0)?;
    let out = clumsy_tensor::operation::linalg::gemm(&a, &b, Gemm::default()).await?;
    assert!(out.layout().dims().eq([m, n]));
    // Sample both ends of the multi-GiB backing without transferring it to CPU.
    let rows = shape::gather_rows(&out, &[0, m / 2, m - 1])
        .await?
        .to_device(&Device::Cpu)
        .await?;
    assert!(rows.as_slice::<BF16>()?.iter().all(|v| v.to_f32() == -1024.));
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires SM80+ and the current NN CUDA image"]
async fn cuda_tf32_input_rounding_obeys_precision_permission() -> Result<()> {
    tf32_input_rounding(&cuda()?, true).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires the current NN HIP image"]
async fn hip_tf32_permission_keeps_full_fp32_inputs() -> Result<()> {
    tf32_input_rounding(&hip()?, false).await
}
#[cfg(any(feature = "cuda", feature = "hip"))]
async fn tf32_input_rounding(device: &Device, native: bool) -> Result<()> {
    let mut av = vec![0f32; 64 * 32];
    let mut bv = vec![0f32; 32 * 64];
    let values = [0x3f801000, 0x3f803000, 0xbf801000, 0xbf803000];
    for row in 0..64 {
        av[row * 32] = f32::from_bits(values[row % 4]);
    }
    bv[..64].fill(1.);
    let a = Tensor::from_slice_on(&av, &[64, 32], device).await?;
    let b = Tensor::from_slice_on(&bv, &[32, 64], device).await?;
    let output = clumsy_tensor::operation::linalg::gemm(
        &a,
        &b,
        Gemm {
            reduced_precision: true,
            reduced_accumulator_precision: false,
        },
    )
    .await?
    .to_device(&Device::Cpu)
    .await?;
    for row in 0..64 {
        for col in 0..64 {
            let expected = if !native
                || (!cfg!(feature = "cublaslt")
                    && clumsy_compute::nn::GEMM_MODE == clumsy_compute::nn::GemmKernelMode::Alu)
            {
                av[row * 32].to_bits()
            } else {
                let round: fn(f32) -> u32 = clumsy_compute::mma::Tf32Rne::convert;
                #[cfg(feature = "cuda")]
                let round = if !clumsy_compute::math::STRICT_MATH
                    && matches!(device, Device::Cuda(d) if d.gpu().compute_capability.0 == 8)
                {
                    clumsy_compute::mma::Tf32Rna::convert
                } else {
                    round
                };
                round(av[row * 32])
            };
            let actual = output.as_slice::<f32>()?[row * 64 + col];
            if native && cfg!(feature = "cublaslt") {
                // A reduced-precision permission permits native TF32 or F32.
                // One nonzero product isolates input conversion; either nearest
                // tie direction is within half a TF32 significand step.
                let input = av[row * 32];
                assert!((actual - input).abs() <= input.abs() / 2048.);
            } else {
                assert_eq!(actual.to_bits(), expected);
            }
        }
    }
    Ok(())
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires SM89+ and the current NN CUDA image"]
fn cuda_dynamic_shared_optin_preserves_requested_grid() -> Result<()> {
    use clumsy_compute::launch::LaunchDecision;
    use clumsy_kernels::nn::matmul::mma::{
        MmaLaunch,
        MmaMatmulKernel,
        MmaTile,
    };
    let Device::Cuda(device) = cuda()? else { unreachable!() };
    let kernel = F16::mma_kernel(Gemm::default(), MmaTile::Deep).unwrap();
    let bytes = MmaTile::Deep.shared_bytes::<F16>();
    assert_eq!(bytes, 72 << 10);
    let resources = device.set_max_dynamic_shared_bytes(&clumsy_kernels::NN, &kernel, bytes)?;
    assert!(resources.max_dynamic_shared_bytes >= bytes);
    let layout = DynLayout::contiguous(&[128, 128])?;
    let prepared = clumsy_kernels::nn::PreparedMatmul::new(&layout, &layout)?;
    let args = prepared.bind::<F16>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut());
    let LaunchDecision::Run(plan) =
        device.plan(&clumsy_kernels::NN, &kernel, &args, &MmaLaunch { workgroup_count: 7 })?
    else {
        panic!()
    };
    assert_eq!(plan.config.workgroup_count, [7, 1, 1]);
    assert_eq!(plan.config.workgroup_size, [128, 1, 1]);
    assert_eq!(plan.config.dynamic_shared_bytes, bytes);
    Ok(())
}
#[cfg(all(feature = "cuda", not(feature = "cublaslt")))]
#[clumsy_compute_macros::test]
#[ignore = "requires SM80+, custom MMA mode and the current NN CUDA image"]
async fn cuda_dense_gemm_falls_back_from_a_resource_limited_tile() -> Result<()> {
    use clumsy_kernels::nn::{
        PreparedMatmul,
        matmul::{
            GemmLaunch,
            MatmulChoice,
            mma::{
                MmaMatmulKernel,
                MmaTile,
            },
        },
    };
    let device = cuda()?;
    let Device::Cuda(cuda) = &device else { unreachable!() };
    // Cover at least one Large tile per SM, so that geometry prefers it.
    let (m, n, k) = (512, 128 * (cuda.gpu().compute_unit_count as usize).div_ceil(4), 4096);
    let layout = |rows, cols| DynLayout::contiguous(&[rows, cols]);
    let prepared = PreparedMatmul::new(&layout(m, k)?, &layout(k, n)?)?;
    let args = prepared.bind::<F16>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut());
    let op = Gemm::default();
    let selected = || {
        cuda.with_module(&clumsy_kernels::NN, |rt| {
            Ok(match rt.dense_kernel(&args, op)? {
                Some(MatmulChoice::Mma { tile, .. }) => Some(tile),
                _ => None,
            })
        })
    };
    let large = F16::mma_kernel(op, MmaTile::Large).unwrap();
    assert_eq!(selected()?, Some(MmaTile::Large));
    cuda.set_max_dynamic_shared_bytes(&clumsy_kernels::NN, &large, 40 << 10)?;
    let err = cuda
        .plan(&clumsy_kernels::NN, &large, &args, &GemmLaunch::default())
        .unwrap_err();
    assert!(matches!(
        err.downcast_ref(),
        Some(clumsy_compute::launch::LaunchError::InvalidGeometry(_))
    ));
    assert_eq!(selected()?, Some(MmaTile::Wide));
    let ones = |len| vec![F16::from_f32(1.); len];
    let a = Tensor::from_slice_on(&ones(m * k), &[m, k], &device).await?;
    let b = Tensor::from_slice_on(&ones(k * n), &[k, n], &device).await?;
    let out = clumsy_tensor::operation::linalg::gemm(&a, &b, op)
        .await?
        .to_device(&Device::Cpu)
        .await?;
    assert!(out.as_slice::<F16>()?.iter().all(|&v| v == F16::from_f32(k as f32)));
    Ok(())
}
#[clumsy_compute_macros::test]
async fn narrow_forward_records_tracked_inputs() -> Result<()> {
    let a = Tensor::from_slice(&[F16::from_f32(1.); 4], &[2, 2])?.with_grad()?;
    let b = Tensor::from_slice(&[F16::from_f32(1.); 4], &[2, 2])?;
    let grads = backward(
        &clumsy_tensor::operation::linalg::gemm(&a, &b, Gemm::default()).await?,
        None,
        BackwardMode::Detached,
    )
    .await?;
    assert_eq!(grads.get(&a)?.unwrap().as_slice::<f32>()?, [2.; 4]);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn narrow_forward_rejects_capture() -> Result<()> {
    let a = Tensor::from_slice(&[F16::from_f32(1.); 4], &[2, 2])?;
    let result = clumsy_tensor::capture::with_capture(async {
        clumsy_tensor::capture::input("a", &a)?;
        clumsy_tensor::operation::linalg::gemm(&a, &a, Gemm::default()).await
    })
    .await;
    assert!(result.is_err());
    Ok(())
}
