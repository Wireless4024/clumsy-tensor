//! TF32 policy through regular MMA GEMM, with ALU fallback where required.
use clumsy_tensor::{
    Device,
    Gemm,
    Tensor,
};
async fn check(device: &Device, m: usize, n: usize, k: usize) {
    let av: Vec<f32> = (0..m * k).map(|i| ((i * 47 % 131) as f32 - 65.) / 83.).collect();
    let bv: Vec<f32> = (0..k * n).map(|i| ((i * 31 % 113) as f32 - 55.) / 113.).collect();
    let a = Tensor::from_slice(&av, &[m, k])
        .unwrap()
        .to_device(device)
        .await
        .unwrap();
    let b = Tensor::from_slice(&bv, &[k, n])
        .unwrap()
        .to_device(device)
        .await
        .unwrap();
    let got = a
        .matmul_with(
            &b,
            Gemm {
                reduced_precision: true,
                reduced_accumulator_precision: false,
            },
        )
        .await
        .unwrap()
        .to_device(&Device::Cpu)
        .await
        .unwrap();
    let got = got.as_slice::<f32>().unwrap();
    let mut squared = 0f64;
    let mut power = 0f64;
    let mut max_abs = 0f32;
    for row in 0..m {
        for col in 0..n {
            let mut exact = 0f32;
            for t in 0..k {
                exact = av[row * k + t].mul_add(bv[t * n + col], exact);
            }
            let observed = got[row * n + col];
            assert!(observed.is_finite());
            let delta = (observed - exact).abs();
            max_abs = max_abs.max(delta);
            squared += (delta as f64).powi(2);
            power += (exact as f64).powi(2);
        }
    }
    let rel = (squared / power).sqrt();
    println!("TF32 shape=({m},{n},{k}) RMS(relative)={rel:.8} max_abs={max_abs:.8}");
    assert!(rel < 0.003, "TF32 input rounding exceeds expected tolerance");
}
#[clumsy_compute_macros::test]
async fn cpu_reduced_precision_gemm_fallback() {
    check(&Device::Cpu, 64, 64, 32).await;
    check(&Device::Cpu, 128, 128, 64).await;
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires rebuilt clumsy-kernels-nn SM89 artifact"]
async fn cuda_tf32_native() {
    let cuda = if let Some(path) = std::env::var_os("CLUMSY_GEMM_IMAGES") {
        Device::Cuda(
            clumsy_tensor::CudaDevice::with_images(
                0,
                clumsy_tensor::Image::from_directory(std::path::Path::new(&path)).unwrap(),
            )
            .unwrap(),
        )
    } else {
        Device::cuda(0).unwrap()
    };
    check(&cuda, 64, 64, 32).await;
    check(&cuda, 128, 128, 64).await;
    check(&cuda, 64, 192, 96).await;
    check(&cuda, 128, 64, 64).await;
    check(&cuda, 256, 256, 256).await;
    check(&cuda, 512, 1024, 512).await;
}
