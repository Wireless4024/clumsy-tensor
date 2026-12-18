//! GEMM quality is FP64-oracle accuracy, not bitwise equality with another GEMM.
use clumsy_tensor::{
    Device,
    Gemm,
    Result,
    Tensor,
};

async fn validate(device: &Device, m: usize, n: usize, k: usize, reduced_precision: bool) -> Result<()> {
    let a = (0..m * k)
        .map(|i| ((i * 17 + 3) % 61) as f32 / 173. - 0.18)
        .collect::<Vec<_>>();
    let b = (0..k * n)
        .map(|i| ((i * 11 + 9) % 67) as f32 / 211. - 0.13)
        .collect::<Vec<_>>();
    let aa = Tensor::from_slice_on(&a, &[m, k], device).await?;
    let bb = Tensor::from_slice_on(&b, &[k, n], device).await?;
    let actual = clumsy_tensor::operation::linalg::gemm(
        &aa,
        &bb,
        Gemm {
            reduced_precision,
            reduced_accumulator_precision: false,
        },
    )
    .await?
    .to_device(&Device::Cpu)
    .await?;
    let found = actual.as_slice::<f32>()?;
    let mut max_abs = 0f64;
    let mut max_scaled = 0f64;
    for row in 0..m {
        for col in 0..n {
            let mut reference = 0f64;
            let mut sum_abs = 0f64;
            for p in 0..k {
                let product = (a[row * k + p] as f64) * (b[p * n + col] as f64);
                reference += product;
                sum_abs += product.abs();
            }
            let value = found[row * n + col] as f64;
            let error = (value - reference).abs();
            let tolerance = 2.5e-6 + 2.5e-6 * (reference.abs() + sum_abs);
            max_abs = max_abs.max(error);
            max_scaled = max_scaled.max(error / tolerance);
            assert!(
                value.is_finite() && error <= tolerance,
                "GEMM FP32 accuracy failed: device={device:?} shape={m}x{n}x{k} cell=({row},{col}) \
            got={value} FP64={reference} abs_err={error} tolerance={tolerance}"
            );
        }
    }
    println!(
        "ALU_GEMM_FP64_PASS device={device:?} M={m} N={n} K={k} max_abs={max_abs:.9e} max_error_ratio={max_scaled:.5}"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_fp32_meets_fp64_error_budget() -> Result<()> {
    for (m, n, k) in [(4, 32, 32), (8, 64, 63), (9, 33, 48), (31, 96, 33)] {
        validate(&Device::Cpu, m, n, k, false).await?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires NVIDIA NN CUDA artifact with the FP32 ALU GEMM entry"]
async fn cuda_alu_gemm_meets_fp64_error_budget() -> Result<()> {
    let device = Device::cuda(0)?;
    for (m, n, k) in [
        (4, 32, 32),
        (8, 32, 64),
        (9, 33, 48),
        (16, 64, 64),
        (31, 96, 33),
        (64, 256, 128),
        (128, 128, 256),
        (64, 513, 257),
        (256, 384, 320),
        (256, 256, 256),
        (256, 320, 264),
        (320, 256, 256),
        (256, 1024, 256),
        (263, 1001, 257),
        (512, 512, 512),
        (1, 32, 64),
        (8, 31, 64),
        (16, 64, 1),
    ] {
        validate(&device, m, n, k, false).await?;
    }
    device.synchronize().await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires a gfx1201 NN HIP artifact"]
async fn hip_tf32_permission_uses_full_fp32_alu_error_budget() -> Result<()> {
    let device = if let Some(path) = std::env::var_os("CLUMSY_GEMM_IMAGES") {
        Device::Hip(clumsy_tensor::HipDevice::with_images(
            0,
            clumsy_tensor::Image::from_directory(std::path::Path::new(&path))?,
        )?)
    } else {
        Device::hip(0)?
    };
    for (m, n, k) in [
        (8, 32, 64),
        (64, 64, 64),
        (256, 1024, 256),
        (263, 1001, 257),
        (512, 512, 512),
    ] {
        validate(&device, m, n, k, true).await?;
    }
    device.synchronize().await
}

/// Larger F32 shapes: validate a deterministic FP64 sample without doing
/// O(M*N*K) CPU oracle work inside a native GPU smoke test.
#[cfg(feature = "cuda")]
async fn validate_sampled(device: &Device, m: usize, n: usize, k: usize) -> Result<()> {
    let a = (0..m * k)
        .map(|i| ((i * 31 + 17) % 251) as f32 / 1009. - 0.12)
        .collect::<Vec<_>>();
    let b = (0..k * n)
        .map(|i| ((i * 37 + 9) % 271) as f32 / 1031. - 0.13)
        .collect::<Vec<_>>();
    let aa = Tensor::from_slice_on(&a, &[m, k], device).await?;
    let bb = Tensor::from_slice_on(&b, &[k, n], device).await?;
    let output = aa.matmul(&bb, None).await?.to_device(&Device::Cpu).await?;
    let values = output.as_slice::<f32>()?;
    assert!(
        values.iter().all(|v| v.is_finite()),
        "nonfinite result in large ALU GEMM"
    );
    let mut max_abs = 0f64;
    for sample in 0..128usize {
        let index = (sample * 104729) % (m * n);
        let row = index / n;
        let col = index % n;
        let mut reference = 0f64;
        let mut sum_abs = 0f64;
        for p in 0..k {
            let product = (a[row * k + p] as f64) * (b[p * n + col] as f64);
            reference += product;
            sum_abs += product.abs();
        }
        let err = ((values[index] as f64) - reference).abs();
        let tolerance = 2.5e-6 + 2.5e-6 * (reference.abs() + sum_abs);
        max_abs = max_abs.max(err);
        assert!(
            err <= tolerance,
            "large F32 GEMM FP64 budget: M={m} N={n} K={k} sample={sample} err={err} tolerance={tolerance}"
        );
    }
    println!("LARGE_ALU_FP64_PASS M={m} N={n} K={k} samples=128 max_abs={max_abs:.9e}");
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires SM80+ and the split-K/large NN CUDA artifacts"]
async fn cuda_large_selected_fragment_meets_fp64_error_budget() -> Result<()> {
    let gpu = Device::cuda(0)?;
    for (m, n, k) in [
        (128, 128, 4096),
        (128, 1024, 512),
        (768, 768, 768),
        (1024, 1024, 128),
        (128, 4096, 128),
        (256, 1024, 256),
        (256, 512, 1024),
        (1024, 256, 1024),
        (512, 1024, 1024),
        (2048, 256, 2048),
        (512, 2048, 2048),
        (512, 1792, 1024),
        (512, 2048, 1024),
        (512, 2304, 2048),
        (512, 3072, 2048),
        (512, 3584, 2048),
        (512, 3584, 3584),
        (2048, 512, 2048),
        (1024, 1024, 1024),
        (1024, 2048, 1024),
        (3072, 1024, 1024),
        (1024, 3072, 2048),
        (1024, 3584, 3584),
        (2048, 2048, 1024),
    ] {
        validate_sampled(&gpu, m, n, k).await?;
    }
    gpu.synchronize().await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires SM80+ with the direct-A and shared FMA NN CUDA artifacts"]
async fn cuda_large_direct_a_unaligned_view_uses_safe_fallback() -> Result<()> {
    // Both direct-A kernels require 128-bit-aligned input source vectors.
    // A one-element-offset view in the long-K overlap regime must instead
    // select the scalar-load tiled fallback, never issue a misaligned load.
    let device = Device::cuda(0)?;
    let (m, n, k) = (1024usize, 3072usize, 2048usize);
    let a = (0..m * k + 1)
        .map(|i| ((i * 31 + 17) % 251) as f32 / 1009. - 0.12)
        .collect::<Vec<_>>();
    let b = (0..k * n)
        .map(|i| ((i * 37 + 9) % 271) as f32 / 1031. - 0.13)
        .collect::<Vec<_>>();
    let base = Tensor::from_slice_on(&a, &[m * k + 1], &device).await?;
    let aa = base.narrow(0, 1, m * k)?.reshape(&[m, k])?;
    assert_eq!(
        aa.start_offset(),
        1,
        "unaligned source must remain a nonzero-offset storage view"
    );
    let bb = Tensor::from_slice_on(&b, &[k, n], &device).await?;
    let output = aa.matmul(&bb, None).await?.to_device(&Device::Cpu).await?;
    let found = output.as_slice::<f32>()?;
    assert!(
        found.iter().all(|x| x.is_finite()),
        "unaligned fallback produced nonfinite F32 values"
    );
    let mut max_abs = 0f64;
    for sample in 0..64usize {
        let index = (sample * 104729) % (m * n);
        let row = index / n;
        let col = index % n;
        let mut oracle = 0f64;
        let mut abs_sum = 0f64;
        for p in 0..k {
            let product = (a[1 + row * k + p] as f64) * (b[p * n + col] as f64);
            oracle += product;
            abs_sum += product.abs();
        }
        let error = ((found[index] as f64) - oracle).abs();
        let tolerance = 2.5e-6 + 2.5e-6 * (oracle.abs() + abs_sum);
        max_abs = max_abs.max(error);
        assert!(
            error <= tolerance,
            "unaligned F32 GEMM FP64 budget sample={sample} error={error} tolerance={tolerance}"
        );
    }
    println!("LARGE_UNALIGNED_FALLBACK_FP64_PASS M={m} N={n} K={k} samples=64 max_abs={max_abs:.9e}");
    device.synchronize().await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires SM80+ CUDA NN cubin with fused last-CTA split-K"]
async fn cuda_fused_splitk_last_arrival_reuses_counters_safely() -> Result<()> {
    use clumsy_compute::memory::Global;
    use clumsy_kernels::nn::matmul::fused::{
        SplitKFusedArgs,
        clumsy_gemm_alu_splitk_fused_vec4_unroll8_f32,
    };
    use clumsy_tensor::{
        CudaAllocation,
        CudaDevice,
    };
    let gpu = CudaDevice::new(0)?;
    for (m, n, k, parts) in [
        (512usize, 256usize, 1024usize, 8usize),
        (2048, 256, 2048, 8),
        (256, 512, 1024, 4),
    ] {
        let a = (0..m * k)
            .map(|i| ((i * 31 + 17) % 251) as f32 / 1009. - 0.12)
            .collect::<Vec<_>>();
        let b = (0..k * n)
            .map(|i| ((i * 37 + 9) % 271) as f32 / 1031. - 0.13)
            .collect::<Vec<_>>();
        let aa = CudaAllocation::copy(
            unsafe { core::slice::from_raw_parts(a.as_ptr().cast(), a.len() * 4) },
            &gpu,
        )?;
        let bb = CudaAllocation::copy(
            unsafe { core::slice::from_raw_parts(b.as_ptr().cast(), b.len() * 4) },
            &gpu,
        )?;
        let elements = m * n;
        let counters = (m / 64) * (n / 128);
        let partial_bytes = parts * elements * 4;
        let mut scratch = CudaAllocation::new(partial_bytes + counters * 4, &gpu)?;
        let mut output = CudaAllocation::new(elements * 4, &gpu)?;
        for repeat in 0..48usize {
            {
                let (pa, _a) = aa.read();
                let (pb, _b) = bb.read();
                let (pp, _scratch) = scratch.write();
                let (pc, _output) = output.write();
                let flags = pp + partial_bytes as u64;
                // Even when reused scratch carries arbitrary previous data, every
                // invocation has a fresh, stream-ordered all-zero counter state.
                if repeat % 5 == 0 {
                    unsafe {
                        gpu.stream().memset_d32(flags, u32::MAX, counters)?;
                    }
                }
                unsafe {
                    gpu.stream().memset_d32(flags, 0, counters)?;
                }
                let args = SplitKFusedArgs {
                    lhs: Global::new(pa as *const f32),
                    rhs: Global::new(pb as *const f32),
                    partial: Global::new_mut(pp as *mut f32),
                    m: m as u64,
                    n: n as u64,
                    k: k as u64,
                    partitions: parts as u64,
                    output: Global::new_mut(pc as *mut f32),
                    completed: Global::new_mut(flags as *mut u32),
                };
                unsafe {
                    gpu.launch(
                        &clumsy_kernels::NN,
                        &clumsy_gemm_alu_splitk_fused_vec4_unroll8_f32::TYPED,
                        &args,
                        &(),
                    )?;
                }
            }
            if repeat % 12 == 11 {
                let host = unsafe { output.download().await? };
                let found = unsafe { host.slice::<f32>() };
                assert!(found.iter().all(|v| v.is_finite()));
                let mut max_abs = 0f64;
                for sample in 0..128usize {
                    let index = sample * 104729 % elements;
                    let row = index / n;
                    let col = index % n;
                    let mut oracle = 0f64;
                    let mut sum_abs = 0f64;
                    for p in 0..k {
                        let product = (a[row * k + p] as f64) * (b[p * n + col] as f64);
                        oracle += product;
                        sum_abs += product.abs();
                    }
                    let err = ((found[index] as f64) - oracle).abs();
                    let tol = 2.5e-6 + 2.5e-6 * (oracle.abs() + sum_abs);
                    max_abs = max_abs.max(err);
                    assert!(
                        err <= tol,
                        "fused split-K failed after {repeat} launches at ({row},{col}): {err} > {tol}"
                    );
                }
                println!(
                    "FUSED_SPLITK_REUSE_FP64_PASS M={m} N={n} K={k} parts={parts} repeats={} samples=128 max_abs={max_abs:.9e}",
                    repeat + 1
                );
            }
        }
    }
    gpu.synchronize().await
}
