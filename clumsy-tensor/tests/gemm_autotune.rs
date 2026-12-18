//! Exercise scoped tuning and graph capture through the ordinary Tensor GEMM path.
#![cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_kernels::{
    NN,
    gemm::{
        GemmImpl,
        GemmKey,
    },
};
use clumsy_tensor::{
    Device,
    NativeGraphCapture,
    Result,
    Tensor,
    TuningLevel,
    do_tuning,
    without_tuning,
};

fn images() -> Result<Vec<clumsy_tensor::Image>> {
    let path = std::env::var_os("CLUMSY_GEMM_IMAGES")
        .ok_or_else(|| anyhow::anyhow!("set CLUMSY_GEMM_IMAGES to the exact NN artifacts under test"))?;
    clumsy_tensor::Image::from_directory(std::path::Path::new(&path))
}
fn key(m: u64, n: u64, k: u64) -> GemmKey {
    GemmKey {
        m,
        n,
        k,
        lhs_strides: [k, 1],
        rhs_strides: [n, 1],
        aligned: [true; 3],
    }
}
fn cache(device: &Device) -> Result<std::rc::Rc<std::cell::RefCell<clumsy_kernels::autotune::TuningCache<GemmImpl>>>> {
    Ok(match device {
        #[cfg(feature = "cuda")]
        Device::Cuda(d) => d.module_tuning(&NN)?,
        #[cfg(feature = "hip")]
        Device::Hip(d) => d.module_tuning(&NN)?,
        _ => unreachable!(),
    }
    .cache())
}

#[cfg(feature = "fastrace")]
fn tuning_counts() -> [u64; 10] {
    let counts = clumsy_kernels::profiling::discovery_counters();
    [
        counts.tuning_module_lookups,
        counts.tuning_family_lookups,
        counts.tuning_keys,
        counts.tuning_candidates,
        counts.tuning_fingerprints,
        counts.tuning_disk_setups,
        counts.tuning_disk_reads,
        counts.tuning_disk_writes,
        counts.tuning_timers,
        counts.tuning_measurements,
    ]
}

#[expect(
    clippy::await_holding_refcell_ref,
    reason = "the intentionally borrowed tuning bucket must remain untouched by bypassed dispatch"
)]
async fn check_bypass(device: Device) -> Result<()> {
    let (m, n, k) = (128, 128, 512);
    let a = Tensor::from_slice_on(&vec![2f32; m * k], &[m, k], &device).await?;
    let b = Tensor::from_slice_on(&vec![0.5f32; k * n], &[k, n], &device).await?;
    #[cfg(feature = "fastrace")]
    let cold = tuning_counts();
    let first = without_tuning(|| a.matmul(&b, None)).await?;
    let mut frame = NativeGraphCapture::record(&device)?;
    drop(without_tuning(|| a.matmul(&b, None)).await?);
    // SAFETY: capture repeats the just-recorded operation on this exclusive
    // stream; provisional outputs are neither published nor accessed elsewhere.
    unsafe { frame.begin_capture()? };
    let captured = without_tuning(|| a.matmul(&b, None)).await;
    let graph = frame.finish();
    let captured = captured?;
    let mut graph = graph?;
    // SAFETY: both initialized inputs stay live and unchanged through replay.
    unsafe { graph.launch()? };
    #[cfg(feature = "fastrace")]
    assert_eq!(tuning_counts(), cold, "cold bypass must not enroll or enter tuning");
    for output in [first, captured] {
        assert!(
            output
                .to_device(&Device::Cpu)
                .await?
                .as_slice::<f32>()?
                .iter()
                .all(|&value| value == 512.)
        );
    }
    drop(graph);

    let choices = cache(&device)?;
    choices.borrow_mut().clear();
    drop(do_tuning(TuningLevel::Plans, || a.matmul(&b, None)).await?);
    let shape = key(m as u64, n as u64, k as u64);
    let record = *choices.borrow().get(&shape).unwrap();
    assert_eq!(record.searched_level, TuningLevel::Plans);
    // Holding this mutable borrow proves bypass does not touch the owner's
    // already-enrolled bucket, even within a surrounding higher-effort scope.
    let held = choices.borrow_mut();
    #[cfg(feature = "fastrace")]
    let warm = tuning_counts();
    let output = do_tuning(TuningLevel::Parameters, || without_tuning(|| a.matmul(&b, None))).await?;
    #[cfg(feature = "fastrace")]
    assert_eq!(tuning_counts(), warm, "warm bypass must not inspect tuning state");
    assert_eq!(held.get(&shape), Some(&record));
    drop(held);
    assert!(
        output
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?
            .iter()
            .all(|&value| value == 512.)
    );
    device.synchronize().await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and current NN images in CLUMSY_GEMM_IMAGES"]
async fn cuda_explicit_bypass_skips_enrollment_and_survives_capture() -> Result<()> {
    check_bypass(Device::cuda_with_images(0, images()?)?).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP and current NN images in CLUMSY_GEMM_IMAGES"]
async fn hip_explicit_bypass_skips_enrollment_and_survives_capture() -> Result<()> {
    check_bypass(Device::hip_with_images(0, images()?)?).await
}

async fn check(device: Device, reload: Device) -> Result<()> {
    let choices = cache(&device)?;
    choices.borrow_mut().clear();
    // A non-square weight view exposes a mistaken row-major read; the odd
    // dimensions also exercise all three partial tile edges.
    for (m, n, k, expected) in [
        (16, 97, 33, GemmImpl::Reference),
        (65, 97, 33, GemmImpl::Shared64),
        (128, 256, 48, GemmImpl::Direct),
    ] {
        let weights: Vec<_> = (0..n * k).map(|i| (i / k) as f32).collect();
        let b = Tensor::from_slice_on(&weights, &[n, k], &device)
            .await?
            .permute([1, 0])?;
        let a = Tensor::from_slice_on(&vec![1f32; m * k], &[m, k], &device).await?;
        let output = a.matmul(&b, None).await?.to_device(&Device::Cpu).await?;
        assert!(
            output
                .as_slice::<f32>()?
                .iter()
                .enumerate()
                .all(|(i, &x)| x == ((i % n) * k) as f32)
        );
        let mut transposed = key(m as u64, n as u64, k as u64);
        transposed.rhs_strides = [1, k as u64];
        assert_eq!(choices.borrow().get(&transposed).unwrap().parameters, expected);
    }
    let (m, n, k) = (128, 128, 512);
    let shape = key(m as u64, n as u64, k as u64);
    let run = |x: f32| {
        let device = &device;
        async move {
            let a = Tensor::from_slice_on(&vec![x; m * k], &[m, k], device).await?;
            let b = Tensor::from_slice_on(&vec![0.5f32; k * n], &[k, n], device).await?;
            a.matmul(&b, None).await
        }
    };
    let first = run(1.).await?;
    assert_eq!(
        choices.borrow().get(&shape).unwrap().searched_level,
        TuningLevel::Heuristic
    );
    #[cfg(feature = "fastrace")]
    let discovery = clumsy_kernels::profiling::discovery_counters();
    let second = do_tuning(TuningLevel::Plans, || run(3.)).await?;
    #[cfg(feature = "fastrace")]
    {
        let after = clumsy_kernels::profiling::discovery_counters();
        assert_eq!(
            (after.tuning_module_lookups, after.tuning_family_lookups),
            (discovery.tuning_module_lookups, discovery.tuning_family_lookups),
            "the initialized owner must retain its typed tuning bucket"
        );
    }
    let tuned = *choices.borrow().get(&shape).unwrap();
    assert_eq!(tuned.searched_level, TuningLevel::Plans);
    for (value, expected) in [(first, 256.), (second, 768.)] {
        assert!(
            value
                .to_device(&Device::Cpu)
                .await?
                .as_slice::<f32>()?
                .iter()
                .all(|&x| x == expected)
        );
    }
    // A new context loading identical NN bytes gets the same plans, not old pointers.
    let reloaded = cache(&reload)?;
    assert_eq!(reloaded.borrow().get(&shape), Some(&tuned));
    for rows in [m, m + 1] {
        let a = Tensor::from_slice_on(&vec![5f32; rows * k], &[rows, k], &reload).await?;
        let b = Tensor::from_slice_on(&vec![0.5f32; k * n], &[k, n], &reload).await?;
        let mut frame = NativeGraphCapture::record(&reload)?;
        // An enclosing higher effort must not add trials even on a cold shape.
        drop(do_tuning(TuningLevel::Parameters, || a.matmul(&b, None)).await?);
        if rows != m {
            reloaded.borrow_mut().clear();
        } // Force a miss during capture itself.
        unsafe {
            frame.begin_capture()?;
        }
        let result = do_tuning(TuningLevel::Parameters, || a.matmul(&b, None)).await;
        let graph = frame.finish();
        let output = result?;
        let mut graph = graph?;
        unsafe {
            graph.launch()?;
        }
        assert!(
            output
                .to_device(&Device::Cpu)
                .await?
                .as_slice::<f32>()?
                .iter()
                .all(|&x| x == 1280.)
        );
        let record = *reloaded.borrow().get(&key(rows as u64, n as u64, k as u64)).unwrap();
        if rows == m {
            assert_eq!(record, tuned);
        } else {
            assert_eq!(record.searched_level, TuningLevel::Heuristic);
        }
    }
    Ok(())
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and the current NN artifact"]
async fn cuda_scoped_tuning_and_capture() -> Result<()> {
    check(
        Device::cuda_with_images(0, images()?)?,
        Device::cuda_with_images(0, images()?)?,
    )
    .await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP and the current NN artifact"]
async fn hip_scoped_tuning_and_capture() -> Result<()> {
    check(
        Device::hip_with_images(0, images()?)?,
        Device::hip_with_images(0, images()?)?,
    )
    .await
}

/// Run twice with the same empty-then-populated cache: effort 2, then effort 0.
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA, NN images, CLUMSY_KERNEL_AUTOTUNE_CACHE_DIR and explicit effort 2 or 0"]
async fn cuda_persistent_winner() -> Result<()> {
    let level = TuningLevel::from_env()?.expect("set tuning effort");
    assert!(matches!(level, TuningLevel::Parameters | TuningLevel::Heuristic));
    let device = Device::cuda_with_images(0, images()?)?;
    let a = Tensor::from_slice_on(&[2f32; 64 * 128], &[64, 128], &device).await?;
    let b = Tensor::from_slice_on(&[0.5f32; 128 * 128], &[128, 128], &device).await?;
    let c = do_tuning(level, || a.matmul(&b, None)).await?;
    assert!(
        c.to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?
            .iter()
            .all(|&x| x == 128.)
    );
    let record = *cache(&device)?.borrow().get(&key(64, 128, 128)).unwrap();
    assert_eq!(record.searched_level, TuningLevel::Parameters);
    println!("requested={level:?} record={record:?}");
    Ok(())
}
