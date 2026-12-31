//! Dense selection and native graph replay with and without tuning scopes.
#![cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_tensor::{
    BF16,
    Cast,
    CastImpl,
    Device,
    F8E4M3FN,
    F8E5M2,
    F16,
    Gemm,
    NativeGraph,
    NativeGraphCapture,
    Result,
    Tensor,
    TensorElement,
    TensorMut,
    TuningLevel,
    do_tuning,
    operation::linalg::gemm,
    tuning::{
        ModelProfile,
        ProfileCounts,
        ProfileFamily,
    },
    without_tuning,
};

fn images() -> Result<Vec<clumsy_tensor::Image>> {
    anyhow::ensure!(
        std::env::var_os("CLUMSY_KERNEL_AUTOTUNE_CACHE_DIR").is_none_or(|path| path.is_empty()),
        "unset CLUMSY_KERNEL_AUTOTUNE_CACHE_DIR: the search checks require a cold cache"
    );
    let path = std::env::var_os("CLUMSY_GEMM_IMAGES")
        .ok_or_else(|| anyhow::anyhow!("set CLUMSY_GEMM_IMAGES to the exact NN artifacts under test"))?;
    clumsy_tensor::Image::from_directory(std::path::Path::new(&path))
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

async fn capture(device: &Device, lhs: &Tensor, rhs: &Tensor, bias: Option<&Tensor>) -> Result<(Tensor, NativeGraph)> {
    // Warm the image and workspace, but leave the requested tuning effort
    // unsatisfied. A cache hit alone cannot prove capture prevents timing.
    drop(without_tuning(|| lhs.matmul(rhs, bias)).await?);
    #[cfg(feature = "fastrace")]
    let before = tuning_counts();
    let mut frame = NativeGraphCapture::record(device)?;
    drop(lhs.matmul(rhs, bias).await?);
    // SAFETY: repeat the same warmed product on the exclusive stream. No
    // provisional output escapes the resource recording.
    unsafe { frame.begin_capture()? };
    let output = lhs.matmul(rhs, bias).await;
    let graph = frame.finish();
    #[cfg(feature = "fastrace")]
    assert_eq!(
        &tuning_counts()[8..],
        &before[8..],
        "timing during recording or capture"
    );
    Ok((output?, graph?))
}

async fn replay<T: TensorElement + CastImpl<f32>>(device: &Device, [m, n, k]: [usize; 3]) -> Result<()>
where
    f32: CastImpl<T>,
{
    let mut values = vec![1f32.conv::<T>(); m * k];
    let mut lhs = TensorMut::from_slice_on(&values, &[m, k], device).await?;
    // Non-square transposed weights expose a mistaken row-major binding.
    let weights: Vec<T> = (0..n * k).map(|i| (0.5 * (i / k % 5 + 1) as f32).conv()).collect();
    let rhs = Tensor::from_slice_on(&weights, &[n, k], device)
        .await?
        .permute([1, 0])?;
    let (output, mut graph) = capture(device, &lhs, &rhs, None).await?;
    assert!(output.device().same_device(&device.as_ref()));
    assert_eq!(output.shape(), [m, n]);

    // Neither replay can pass by reading the provisional result or a stale input.
    for scale in [3f32, -2.] {
        values.fill(scale.conv());
        lhs.set_slice(&values).await?;
        // SAFETY: both addresses stay fixed. The upload completes before launch
        // and the result is read back before the next mutation.
        unsafe { graph.launch()? };
        let host = output.to_device(&Device::Cpu).await?;
        for (index, &value) in host.as_slice::<T>()?.iter().enumerate() {
            let expected = scale * k as f32 * 0.5 * (index % n % 5 + 1) as f32;
            assert_eq!(value.conv::<f32>(), expected, "{m}x{n}x{k} at {index}");
        }
    }
    Ok(())
}

async fn replay_split(device: &Device) -> Result<()> {
    use clumsy_compute::{
        launch::Backend,
        ops::NumericalPolicy,
    };
    use clumsy_kernels::{
        NN,
        nn::gemm::HalfImage,
    };

    let image = device.with_module(&NN, |rt| Ok(*rt.image_fact::<HalfImage>()?))?;
    let vendor = match image.gpu.backend {
        Backend::Cuda => cfg!(feature = "cublaslt"),
        Backend::Hip => cfg!(feature = "hipblaslt"),
    };
    if vendor
        || !matches!(NumericalPolicy::default(), NumericalPolicy::Fast)
        || !image.split_bf16
        || !image.split_packed_bf16_f32
        || image.gpu.compute_unit_count < 2
    {
        return Ok(());
    }
    // A smaller BT product can legitimately prefer the streaming HIP
    // vector reduction. Keep more than 16 outputs per CU for this split.
    let (m, n, k) = (32, 32 * (1 + image.gpu.compute_unit_count as usize / 64), 4096);
    let mut values = vec![BF16::from_f32(1.); m * k];
    let mut lhs = TensorMut::from_slice_on(&values, &[m, k], device).await?;
    let mut weights = vec![BF16::from_f32(0.); n * k];
    // A direct product cancels the large terms, then adds one. A split
    // loses that unit in the last plane. Column one still reads the input.
    weights[0] = BF16::from_f32(-33554432.);
    weights[k - 32] = BF16::from_f32(33554432.);
    weights[k - 1] = BF16::from_f32(1.);
    weights[k] = BF16::from_f32(1.);
    weights[2 * k - 1] = BF16::from_f32(1. / 256.);
    let rhs = Tensor::from_slice_on(&weights, &[n, k], device)
        .await?
        .permute([1, 0])?;
    let bias = Tensor::from_slice_on(&vec![BF16::from_f32(1. / 256.); n], &[n], device).await?;
    for bias in [None, Some(&bias)] {
        let (output, mut graph) = capture(device, &lhs, &rhs, bias).await?;
        let add = if bias.is_some() { 1. / 256. } else { 0. };
        for scale in [-1., 1.] {
            values.fill(BF16::from_f32(scale));
            lhs.set_slice(&values).await?;
            // SAFETY: all addresses stay fixed, mutations and readbacks
            // are serialized with replay on the capture stream.
            unsafe { graph.launch()? };
            let host = output.to_device(&Device::Cpu).await?;
            for row in host.as_slice::<BF16>()?.chunks_exact(n) {
                assert_eq!(row[0].to_f32(), add, "expected the split, not the direct kernel");
                assert_eq!(row[1], BF16::from_f32(scale * (1. + 1. / 256.) + add));
            }
        }
    }
    Ok(())
}

async fn search(device: &Device) -> Result<()> {
    use clumsy_kernels::{
        NN,
        ProfileProvenance,
        nn::gemm::HalfImage,
    };

    let image = device.with_module(&NN, |rt| Ok(*rt.image_fact::<HalfImage>()?))?;
    let (m, n, k) = (32, 64, 1024);
    let lhs = Tensor::from_slice_on(&vec![BF16::from_f32(1.); m * k], &[m, k], device).await?;
    let fresh = Tensor::from_slice_on(&vec![BF16::from_f32(-2.); m * k], &[m, k], device).await?;
    let rhs = Tensor::from_slice_on(&vec![BF16::from_f32(0.5); n * k], &[n, k], device)
        .await?
        .permute([1, 0])?;
    let bias = Tensor::from_slice_on(&vec![BF16::from_f32(8.); n], &[n], device).await?;
    let profile = ModelProfile::new();
    let context = profile.context().child("dense");
    let run = || lhs.matmul(&rhs, None);
    #[cfg(feature = "fastrace")]
    let before = tuning_counts();
    let cold = context
        .scope(|| do_tuning(TuningLevel::Parameters, || without_tuning(run)))
        .await?;
    assert!(profile.report().groups.is_empty());
    #[cfg(feature = "fastrace")]
    assert_eq!(tuning_counts(), before);

    let heuristic = context.scope(run).await?;
    #[cfg(feature = "fastrace")]
    let ranked = tuning_counts();
    #[cfg(feature = "fastrace")]
    assert_eq!(&ranked[8..], &before[8..]);
    let plans = context.scope(|| do_tuning(TuningLevel::Plans, run)).await?;
    #[cfg(feature = "fastrace")]
    let short = tuning_counts();
    let full = context.scope(|| do_tuning(TuningLevel::Parameters, run)).await?;
    #[cfg(feature = "fastrace")]
    let searched = tuning_counts();
    let rebind = || fresh.matmul(&rhs, None);
    let hit = context.scope(rebind).await?;
    let again = context.scope(|| do_tuning(TuningLevel::Parameters, rebind)).await?;
    let vendor = match image.gpu.backend {
        clumsy_compute::launch::Backend::Cuda => cfg!(feature = "cublaslt"),
        clumsy_compute::launch::Backend::Hip => cfg!(feature = "hipblaslt"),
    };
    if !vendor {
        let report = profile.report();
        let product = &report.groups[0].families[0];
        assert_eq!(product.family, ProfileFamily::Matmul);
        assert_eq!(
            product.counts,
            ProfileCounts {
                heuristic: 1,
                measured: 2,
                exact_cache: 2,
                ..Default::default()
            }
        );
        assert_eq!(
            product.last,
            Some(ProfileProvenance::ExactCache {
                searched_level: TuningLevel::Parameters
            })
        );
        #[cfg(feature = "fastrace")]
        {
            let warm = tuning_counts();
            assert!(short[9] > ranked[9]);
            if image.packed_bf16 {
                assert!(searched[9] - short[9] > short[9] - ranked[9]);
            }
            assert_eq!(&warm[..2], &searched[..2], "warm owner repeated discovery");
            assert_eq!(&warm[3..], &searched[3..], "hit rebuilt the menu or timed");
            eprintln!(
                "BF16 timed batches: Plans={} Parameters={} warm={}",
                short[9] - ranked[9],
                searched[9] - short[9],
                warm[9] - searched[9]
            );
        }
    }
    let biased = context
        .scope(|| do_tuning(TuningLevel::Parameters, || lhs.matmul(&rhs, Some(&bias))))
        .await?;
    if !vendor {
        assert_eq!(
            profile.report().groups[0].families[0].counts.measured,
            3,
            "bias must not inherit the plain winner"
        );
    }
    for (output, value) in [
        (cold, 512.),
        (heuristic, 512.),
        (plans, 512.),
        (full, 512.),
        (hit, -1024.),
        (again, -1024.),
        (biased, 520.),
    ] {
        let host = output.to_device(&Device::Cpu).await?;
        assert!(host.as_slice::<BF16>()?.iter().all(|x| x.to_f32() == value));
    }
    Ok(())
}

async fn precision<T: TensorElement + CastImpl<f32>>(device: &Device, half_sums: bool) -> Result<()>
where
    f32: CastImpl<T>,
{
    // Complete panels admit the raw FP8 128×128 tile with F32 sums in both orders.
    // Alternating columns distinguish the two layouts even on a square.
    let (m, n, k) = (128, 128, 128);
    let a = Tensor::from_slice_on(&vec![0.5f32.conv::<T>(); m * k], &[m, k], device).await?;
    let values = [1f32.conv::<T>(), (-1f32).conv::<T>()].repeat(k * n / 2);
    let b = Tensor::from_slice_on(&values, &[k, n], device).await?;
    let op = Gemm {
        reduced_precision: true,
        reduced_accumulator_precision: half_sums,
    };
    let bt = b.permute([1, 0])?;
    for (rhs, pair) in [(&b, [64., -64.]), (&bt, [0., 0.])] {
        let output = gemm(&a, rhs, op).await?.to_device(&Device::Cpu).await?;
        for (i, &value) in output.as_slice::<T>()?.iter().enumerate() {
            assert_eq!(value.conv::<f32>(), pair[i % 2], "{:?} at {i}", T::DTYPE);
        }
    }
    Ok(())
}

async fn check(device: Device) -> Result<()> {
    #[cfg(feature = "fastrace")]
    let before = tuning_counts();
    do_tuning(TuningLevel::Parameters, || async {
        without_tuning(|| replay::<f32>(&device, [65, 97, 33])).await?;
        replay::<f32>(&device, [128, 256, 48]).await?;
        without_tuning(|| replay_split(&device)).await
    })
    .await?;
    #[cfg(feature = "fastrace")]
    assert_eq!(tuning_counts(), before, "full F32 and bypass must skip tuning");
    search(&device).await?;
    do_tuning(TuningLevel::Parameters, || async {
        replay::<BF16>(&device, [63, 128, 256]).await?;
        precision::<F16>(&device, false).await?;
        precision::<F16>(&device, true).await?;
        precision::<F8E4M3FN>(&device, false).await?;
        precision::<F8E5M2>(&device, true).await?;
        precision::<f32>(&device, false).await
    })
    .await?;
    device.synchronize().await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and the NN image in CLUMSY_GEMM_IMAGES"]
async fn cuda_dense_selection_and_capture() -> Result<()> {
    check(Device::cuda_with_images(0, images()?)?).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP and the NN image in CLUMSY_GEMM_IMAGES"]
async fn hip_dense_selection_and_capture() -> Result<()> {
    check(Device::hip_with_images(0, images()?)?).await
}
