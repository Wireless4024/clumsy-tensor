//! One-time precision dispatch; the Tensor hot loop never evaluates the flags.
#[cfg(feature = "cuda")]
use clumsy_tensor::Device;
use clumsy_tensor::{
    DType,
    F16,
    Gemm,
    GemmMode,
    Tensor,
};

#[test]
fn numerical_flags_do_not_narrow_unrelated_dtypes() {
    let settings = Gemm {
        reduced_precision: true,
        reduced_accumulator_precision: true,
    };
    assert_eq!(settings.mode(DType::F32), Some(GemmMode::Tf32));
    assert_eq!(settings.mode(DType::F16), Some(GemmMode::F16F16));
    assert_eq!(settings.mode(DType::F64), Some(GemmMode::F64));
    assert_eq!(settings.mode(DType::BF16), Some(GemmMode::BF16F32));
    assert_eq!(settings.mode(DType::F8E4M3FN), Some(GemmMode::FP8F16));
    assert_eq!(settings.mode(DType::F8E5M2), Some(GemmMode::FP8F16));
}

#[test]
fn gemm_build_selection_is_reachable_without_a_file() {
    if let Ok(sets) = std::env::var("CLUMSY_CONFIG_SET") {
        for setting in sets.split(',') {
            let Some((key, value)) = setting.trim().split_once('=') else {
                continue;
            };
            match key.trim() {
                "clumsy.gemm.mode" => assert_eq!(
                    clumsy_compute::nn::GEMM_MODE,
                    if value.trim() == "Alu" {
                        clumsy_tensor::GemmKernelMode::Alu
                    } else {
                        clumsy_tensor::GemmKernelMode::Mma
                    },
                    "CLUMSY_CONFIG_SET must rebuild custom GEMM selection"
                ),
                "clumsy.math.ftz" => assert_eq!(
                    clumsy_compute::math::FTZ,
                    value.trim() == "On",
                    "CLUMSY_CONFIG_SET must apply multiple independent keys"
                ),
                _ => {}
            }
        }
    }
    println!("GEMM_BUILD_CONFIG mode={:?}", clumsy_compute::nn::GEMM_MODE);
}

#[clumsy_compute_macros::test]
async fn cpu_fp32_uses_canonical_fma() {
    // (-1*1) + ((1+eps)*(1-eps)) rounds to zero under two-step mul/add,
    // but a fused second step preserves -eps^2 exactly.
    let a = Tensor::from_slice(&[-1f32, 1. + f32::EPSILON], &[1, 2]).unwrap();
    let b = Tensor::from_slice(&[1f32, 1. - f32::EPSILON], &[2, 1]).unwrap();
    let expected = -f32::EPSILON * f32::EPSILON;
    let ordinary = a.matmul(&b).await.unwrap();
    let precise = a
        .matmul_with(
            &b,
            Gemm {
                reduced_precision: false,
                reduced_accumulator_precision: false,
            },
        )
        .await
        .unwrap();
    let relaxed = a
        .matmul_with(
            &b,
            Gemm {
                reduced_precision: true,
                reduced_accumulator_precision: false,
            },
        )
        .await
        .unwrap();
    for (name, result) in [("matmul", ordinary), ("F32", precise), ("TF32 fallback", relaxed)] {
        let got = result.as_slice::<f32>().unwrap()[0];
        assert_eq!(
            got.to_bits(),
            expected.to_bits(),
            "{name} did not use full-precision FMA"
        );
    }
}

#[clumsy_compute_macros::test]
async fn cpu_dispatch_keeps_consistent_small_matrix_results() {
    let a = Tensor::from_slice(&[1f32, 2., 3., 4., 5., 6.], &[2, 3]).unwrap();
    let b = Tensor::from_slice(&[7f32, 8., 9., 10., 11., 12.], &[3, 2]).unwrap();
    let baseline = a.matmul(&b).await.unwrap().as_slice::<f32>().unwrap().to_vec();
    for rp in [false, true] {
        for ra in [false, true] {
            let output = a
                .matmul_with(
                    &b,
                    Gemm {
                        reduced_precision: rp,
                        reduced_accumulator_precision: ra,
                    },
                )
                .await
                .unwrap();
            assert_eq!(output.as_slice::<f32>().unwrap(), baseline);
        }
    }
    let a = Tensor::from_slice(&[F16::from_f32(1.); 4], &[2, 2]).unwrap();
    let b = Tensor::from_slice(&[F16::from_f32(2.); 4], &[2, 2]).unwrap();
    assert_eq!(
        a.matmul(&b).await.unwrap().as_slice::<F16>().unwrap(),
        [F16::from_f32(4.); 4]
    );
    for reduced_accumulator_precision in [false, true] {
        let result = a
            .matmul_with(
                &b,
                Gemm {
                    reduced_precision: true,
                    reduced_accumulator_precision,
                },
            )
            .await
            .unwrap();
        assert_eq!(result.as_slice::<F16>().unwrap(), [F16::from_f32(4.); 4]);
    }
}

#[cfg(feature = "cuda")]
fn cuda() -> clumsy_tensor::Result<Device> {
    if let Some(path) = std::env::var_os("CLUMSY_GEMM_IMAGES") {
        return Ok(Device::Cuda(clumsy_tensor::CudaDevice::with_images(
            0,
            clumsy_tensor::Image::from_directory(std::path::Path::new(&path))?,
        )?));
    }
    Device::cuda(0)
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires SM80+ device and current NN CUDA image"]
async fn native_cuda_dispatch_selects_tf32_once_or_falls_back() {
    let cuda = cuda().unwrap();
    for (m, n, k) in [
        (64usize, 64usize, 32usize),
        (64, 128, 64),
        (128, 64, 64),
        (128, 128, 64),
        (128, 256, 128),
    ] {
        let av: Vec<f32> = (0..m * k).map(|i| ((i * 47 % 131) as f32 - 65.) / 83.).collect();
        let bv: Vec<f32> = (0..k * n).map(|i| ((i * 31 % 113) as f32 - 55.) / 113.).collect();
        let a = Tensor::from_slice(&av, &[m, k])
            .unwrap()
            .to_device(&cuda)
            .await
            .unwrap();
        let b = Tensor::from_slice(&bv, &[k, n])
            .unwrap()
            .to_device(&cuda)
            .await
            .unwrap();
        let tf32 = a
            .matmul_with(
                &b,
                Gemm {
                    reduced_precision: true,
                    reduced_accumulator_precision: false,
                },
            )
            .await
            .unwrap();
        let both = a
            .matmul_with(
                &b,
                Gemm {
                    reduced_precision: true,
                    reduced_accumulator_precision: true,
                },
            )
            .await
            .unwrap();
        let fp32 = a
            .matmul_with(
                &b,
                Gemm {
                    reduced_precision: false,
                    reduced_accumulator_precision: true,
                },
            )
            .await
            .unwrap();
        let tf32 = tf32.to_device(&Device::Cpu).await.unwrap();
        let both = both.to_device(&Device::Cpu).await.unwrap();
        let fp32 = fp32.to_device(&Device::Cpu).await.unwrap();
        let x = tf32.as_slice::<f32>().unwrap();
        let y = both.as_slice::<f32>().unwrap();
        let z = fp32.as_slice::<f32>().unwrap();
        assert_eq!(x, y, "F32 accumulator flag must not change TF32 arithmetic");
        let mut squared = 0f64;
        let mut energy = 0f64;
        for (&u, &v) in x.iter().zip(z.iter()) {
            squared += ((u - v) as f64).powi(2);
            energy += (v as f64).powi(2);
        }
        assert!(
            (squared / energy).sqrt() < 0.003,
            "TF32 excessive error for shape ({m},{n},{k})"
        );
    }
    // Non-tile-aligned shapes fall back to full-F32 arithmetic without OOB reads.
    let a = Tensor::from_slice(&vec![1f32; 96 * 96], &[96, 96])
        .unwrap()
        .to_device(&cuda)
        .await
        .unwrap();
    let b = Tensor::from_slice(&vec![2f32; 96 * 96], &[96, 96])
        .unwrap()
        .to_device(&cuda)
        .await
        .unwrap();
    let expected = a.matmul(&b).await.unwrap().to_device(&Device::Cpu).await.unwrap();
    let actual = a
        .matmul_with(
            &b,
            Gemm {
                reduced_precision: true,
                reduced_accumulator_precision: true,
            },
        )
        .await
        .unwrap()
        .to_device(&Device::Cpu)
        .await
        .unwrap();
    assert_eq!(actual.as_slice::<f32>().unwrap(), expected.as_slice::<f32>().unwrap());
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires SM80+ NN CUDA image with both F32 ALU variants"]
async fn cuda_large_fp32_chooses_configured_arithmetic() {
    let cuda = cuda().unwrap();
    for (m, n, k) in [
        (256usize, 512usize, 512usize),
        (256, 1024, 256),
        (1024, 256, 1024),
        (512, 1024, 1024),
        (2048, 256, 2048),
        (512, 2048, 1024),
        (512, 2304, 2048),
        (1024, 1024, 1024),
        (3072, 1024, 1024),
        (1024, 3072, 2048),
    ] {
        let mut av = vec![0f32; m * k];
        let mut bv = vec![0f32; k * n];
        av[0] = -1.;
        av[1] = 1. + f32::EPSILON;
        bv[0] = 1.;
        bv[n] = 1. - f32::EPSILON;
        let a = Tensor::from_slice(&av, &[m, k])
            .unwrap()
            .to_device(&cuda)
            .await
            .unwrap();
        let b = Tensor::from_slice(&bv, &[k, n])
            .unwrap()
            .to_device(&cuda)
            .await
            .unwrap();
        let got = a
            .matmul(&b)
            .await
            .unwrap()
            .to_device(&Device::Cpu)
            .await
            .unwrap()
            .as_slice::<f32>()
            .unwrap()[0];
        let expected = -f32::EPSILON * f32::EPSILON;
        if cfg!(feature = "cublaslt") {
            // Full-F32 vendor reductions may group the two nonzero terms differently.
            assert!(
                got.is_finite() && got.abs() <= f32::EPSILON * f32::EPSILON,
                "cuBLASLt lost full-F32 precision: {got}"
            );
        } else {
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "large CUDA GEMM routed to wrong FP32 variant"
            );
        }
    }
}

#[clumsy_compute_macros::test]
async fn cpu_fp64_uses_canonical_fma() {
    let a = Tensor::from_slice(&[-1f64, 1. + f64::EPSILON], &[1, 2]).unwrap();
    let b = Tensor::from_slice(&[1f64, 1. - f64::EPSILON], &[2, 1]).unwrap();
    let actual = a.matmul(&b).await.unwrap();
    assert_eq!(actual.as_slice::<f64>().unwrap()[0], -f64::EPSILON * f64::EPSILON);
}
