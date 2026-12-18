//! Native model profiles over Q8 SwiGLU, residuals and the observed F32 GEMM path.
#![cfg(all(feature = "ggml", feature = "fastrace", any(feature = "cuda", feature = "hip")))]

#[path = "../examples/support/axis_profile_mlp.rs"]
mod fixture;

use clumsy_kernels::{
    GGML,
    NN,
    autotune::profile::ProfileProvenance,
    gemm::GemmImpl,
    ggml::PackedRecipe,
};
use clumsy_nn::{
    tuning::{
        ModelProfile,
        ModelProfileReport,
    },
    *,
};
use clumsy_tensor::{
    TuningLevel,
    do_tuning,
    tuning::{
        PredictionCoordinate,
        ProfileCounts,
        ProfileFamily,
        WorkloadReport,
    },
    without_tuning,
};

fn images() -> Result<Vec<clumsy_tensor::Image>> {
    let path = std::env::var_os("CLUMSY_TEST_KERNEL_IMAGES").ok_or_else(|| {
        anyhow::anyhow!("set CLUMSY_TEST_KERNEL_IMAGES to qualified GGML/UNARY/BINARY/NN/DATA images")
    })?;
    clumsy_tensor::Image::from_directory(std::path::Path::new(&path))
}

fn tuning_counters() -> [u64; 10] {
    let counts = clumsy_tensor::profiling::discovery_counters();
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
fn no_measurements(before: [u64; 10]) {
    assert_eq!(
        &tuning_counters()[8..],
        &before[8..],
        "default reuse/prediction must not start a timer or search"
    );
}
fn workload<'a>(report: &'a ModelProfileReport, phase: &str) -> &'a WorkloadReport {
    report
        .workloads
        .iter()
        .find(|workload| workload.partition.phase == phase)
        .unwrap()
}
fn samples(report: &ModelProfileReport, phase: &str, expected: &[u64]) {
    let workload = workload(report, phase);
    assert_eq!(workload.axis, "tokens");
    assert_eq!(
        workload.packed.len(),
        2,
        "compatible gate/up share one full signature; down owns another"
    );
    let mut signatures: Vec<_> = workload
        .packed
        .iter()
        .map(|profile| (profile.fixed.n, profile.fixed.k))
        .collect();
    signatures.sort_unstable();
    assert_eq!(signatures, [(32, 64), (64, 32)]);
    for profile in &workload.packed {
        assert_eq!(profile.rows_per_root, 2);
        assert_eq!(
            profile
                .observations
                .iter()
                .map(|entry| entry.extent)
                .collect::<Vec<_>>(),
            expected
        );
        assert!(profile.observations.iter().all(|entry| !entry.ranked.is_empty()));
    }
}
fn last_packed(report: &ModelProfileReport, phase: &str, extent: u64) -> Vec<ProfileProvenance> {
    let point = workload(report, phase)
        .points
        .iter()
        .find(|point| point.extent == extent)
        .unwrap();
    point
        .groups
        .iter()
        .flat_map(|group| &group.families)
        .filter(|family| family.family == ProfileFamily::PackedMatmul)
        .map(|family| {
            let provenance = family.last.expect("successful packed selection has provenance");
            if matches!(provenance, ProfileProvenance::Prediction { .. }) {
                assert_eq!(family.prediction_coordinate, Some(PredictionCoordinate::WorkloadRoot));
            }
            provenance
        })
        .collect()
}

async fn exercise(device: Device) -> Result<()> {
    anyhow::ensure!(
        std::env::var_os("CLUMSY_KERNEL_AUTOTUNE_CACHE_DIR").is_none(),
        "unset disk caching for fresh model-profile observations"
    );
    #[cfg(feature = "cuda")]
    if let Device::Cuda(owner) = &device {
        owner.inspect_image(&GGML, |source, image| {
            assert_eq!(source, clumsy_kernels::cuda::ModuleSource::SuppliedCubin);
            assert!(!image.is_empty());
        })?;
        owner.module_tuning(&GGML)?.cache::<PackedRecipe>().borrow_mut().clear();
    }
    #[cfg(feature = "hip")]
    if let Device::Hip(owner) = &device {
        owner.inspect_image(&GGML, |image| assert!(!image.is_empty()))?;
        owner.module_tuning(&GGML)?.cache::<PackedRecipe>().borrow_mut().clear();
    }
    let profile = ModelProfile::new();
    let model = fixture::AxisMlp::new(&device, &profile).await?;
    let sweep = fixture::capture_sweep(&model, &device).await?;
    let prefill = sweep.bind(&profile, fixture::partition("prefill"))?;
    assert_eq!(prefill.row_bindings().len(), 3);
    assert!(prefill.row_bindings().iter().all(|binding| binding.scale == 2));
    for tokens in fixture::ANCHORS {
        let input = fixture::input(&device, tokens).await?;
        let before = tuning_counters();
        let output = do_tuning(TuningLevel::Plans, || {
            prefill.scope_at(tokens, std::slice::from_ref(&input), || model.forward_single(&input))
        })
        .await?;
        assert!(
            tuning_counters()[9] > before[9],
            "anchor must measure actual native alternatives"
        );
        fixture::check_output(&model, &input, output).await?;
    }
    samples(&profile.report(), "prefill", &[32, 512]);

    let input = fixture::input(&device, 100).await?;
    let before = tuning_counters();
    let output = prefill
        .scope_at(100, std::slice::from_ref(&input), || model.forward_single(&input))
        .await?;
    no_measurements(before);
    assert_eq!(output.layout().dims().collect::<Vec<_>>(), [2, 100, 32]);
    fixture::check_output(&model, &input, output).await?;
    let report = profile.report();
    samples(&report, "prefill", &[32, 512]);
    let selected = last_packed(&report, "prefill", 100);
    assert_eq!(selected.len(), 3);
    assert!(
        selected
            .iter()
            .all(|selection| matches!(selection, ProfileProvenance::Prediction { measured_at: 32 | 512 }))
    );
    println!("MODEL_PROFILE_PREDICTION root_tokens=100 actual_m=200 selections={selected:?}");

    // Same numerical shape in another phase may reuse ordinary exact records,
    // but it must not inherit the prefill workload's sparse observations.
    let decode = sweep.bind(&profile, fixture::partition("decode"))?;
    let before = tuning_counters();
    let output = decode
        .scope_at(100, std::slice::from_ref(&input), || model.forward_single(&input))
        .await?;
    no_measurements(before);
    fixture::check_output(&model, &input, output).await?;
    let report = profile.report();
    assert!(
        workload(&report, "decode")
            .packed
            .iter()
            .all(|entry| entry.observations.is_empty())
    );
    assert!(last_packed(&report, "decode", 100).iter().all(|selection| !matches!(
        selection,
        ProfileProvenance::Prediction { .. } | ProfileProvenance::Measured { .. }
    )));
    samples(&report, "prefill", &[32, 512]);

    let before = tuning_counters();
    let output = do_tuning(TuningLevel::Plans, || {
        prefill.scope_at(100, std::slice::from_ref(&input), || model.forward_single(&input))
    })
    .await?;
    assert!(tuning_counters()[9] > before[9]);
    fixture::check_output(&model, &input, output).await?;
    samples(&profile.report(), "prefill", &[32, 100, 512]);
    assert!(
        last_packed(&profile.report(), "prefill", 100)
            .iter()
            .any(|selection| matches!(selection, ProfileProvenance::Measured { .. }))
    );

    let before = tuning_counters();
    let output = prefill
        .scope_at(100, std::slice::from_ref(&input), || model.forward_single(&input))
        .await?;
    no_measurements(before);
    fixture::check_output(&model, &input, output).await?;
    assert!(
        last_packed(&profile.report(), "prefill", 100)
            .iter()
            .all(|selection| matches!(
                selection,
                ProfileProvenance::ExactCache {
                    searched_level: TuningLevel::Plans
                }
            ))
    );

    let before_report = format!("{:?}", profile.report());
    let before = tuning_counters();
    let output =
        without_tuning(|| prefill.scope_at(700, std::slice::from_ref(&input), || model.forward_single(&input))).await?;
    assert_eq!(
        tuning_counters(),
        before,
        "bypass must skip every tuning lookup and timer"
    );
    assert_eq!(format!("{:?}", profile.report()), before_report);
    fixture::check_output(&model, &input, output).await?;
    println!("MODEL_PROFILE_NATIVE_PASS anchors=[32,512] held_out=100 rows_per_token=2 promoted=100 profiles=2");
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires supplied native model-profile images and an exclusive CUDA device"]
async fn cuda_model_profile_coordinates() -> Result<()> {
    exercise(Device::cuda_with_images(0, images()?)?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires supplied native model-profile images and an exclusive HIP device"]
async fn hip_model_profile_coordinates() -> Result<()> {
    exercise(Device::hip_with_images(0, images()?)?).await
}

async fn exercise_dense_profile(device: Device) -> Result<()> {
    anyhow::ensure!(
        std::env::var_os("CLUMSY_KERNEL_AUTOTUNE_CACHE_DIR").is_none(),
        "unset disk caching for a fresh dense model-profile observation"
    );
    let choices = match &device {
        #[cfg(feature = "cuda")]
        Device::Cuda(owner) => {
            owner.inspect_image(&NN, |source, image| {
                assert_eq!(source, clumsy_kernels::cuda::ModuleSource::SuppliedCubin);
                assert!(!image.is_empty());
            })?;
            owner.module_tuning(&NN)?.cache::<GemmImpl>()
        }
        #[cfg(feature = "hip")]
        Device::Hip(owner) => {
            owner.inspect_image(&NN, |image| assert!(!image.is_empty()))?;
            owner.module_tuning(&NN)?.cache::<GemmImpl>()
        }
        _ => unreachable!("dense profile acceptance requires a native device"),
    };
    choices.borrow_mut().clear();

    let (m, n, k) = (128, 128, 512);
    let rhs = Tensor::from_slice_on(
        &(0..k * n)
            .map(|i| 0.5f32 * ((i % n) % 5 + 1) as f32)
            .collect::<Vec<_>>(),
        &[k, n],
        &device,
    )
    .await?;
    let mut lhs = Vec::with_capacity(4);
    for base in [1f32, 3., 5., 7.] {
        let values: Vec<_> = (0..m * k).map(|i| base + ((i / k) % 7) as f32).collect();
        lhs.push(Tensor::from_slice_on(&values, &[m, k], &device).await?);
    }
    let profile = ModelProfile::new();
    let context = profile.context().child("dense");

    let before = tuning_counters();
    let cold = without_tuning(|| lhs[0].matmul(&rhs, None)).await?;
    assert_eq!(tuning_counters(), before, "unprofiled bypass must not enter tuning");
    assert!(profile.report().groups.is_empty());

    let before = tuning_counters();
    let measured = do_tuning(TuningLevel::Plans, || context.scope(|| lhs[1].matmul(&rhs, None))).await?;
    assert!(
        tuning_counters()[9] > before[9],
        "dense Plans must time native alternatives"
    );
    let report = profile.report();
    assert_eq!(report.groups.len(), 1);
    assert_eq!(report.groups[0].name, "dense");
    assert_eq!(
        report.groups[0].families.len(),
        1,
        "Matmul must not duplicate the observed GEMM"
    );
    let selected = &report.groups[0].families[0];
    assert_eq!(selected.family, ProfileFamily::GemmF32);
    assert_eq!(
        selected.counts,
        ProfileCounts {
            measured: 1,
            ..Default::default()
        }
    );
    assert_eq!(
        selected.last,
        Some(ProfileProvenance::Measured {
            searched_level: TuningLevel::Plans
        })
    );

    // The prior operands remain live: exact reuse must bind these different
    // input buffers, not any addresses retained while measuring the recipe.
    let before = tuning_counters();
    let exact = context.scope(|| lhs[2].matmul(&rhs, None)).await?;
    no_measurements(before);
    let report = profile.report();
    assert_eq!(report.groups.len(), 1);
    assert_eq!(report.groups[0].families.len(), 1);
    let selected = &report.groups[0].families[0];
    assert_eq!(selected.family, ProfileFamily::GemmF32);
    assert_eq!(
        selected.counts,
        ProfileCounts {
            measured: 1,
            exact_cache: 1,
            ..Default::default()
        }
    );
    assert_eq!(
        selected.last,
        Some(ProfileProvenance::ExactCache {
            searched_level: TuningLevel::Plans
        })
    );
    assert!(report.workloads.is_empty());
    assert_eq!((report.packed_profiles, report.packed_observations), (0, 0));

    let before_report = format!("{report:?}");
    let before = tuning_counters();
    let bypassed = context.scope(|| without_tuning(|| lhs[3].matmul(&rhs, None))).await?;
    assert_eq!(
        tuning_counters(),
        before,
        "profiled bypass must skip every tuning lookup and timer"
    );
    assert_eq!(format!("{:?}", profile.report()), before_report);

    // Row/column-varying operands produce exactly representable F32 results
    // for every eligible schedule, with no numerical tolerance or timing gate.
    for (base, output) in [(1f32, cold), (3., measured), (5., exact), (7., bypassed)] {
        assert_eq!(output.layout().dims().collect::<Vec<_>>(), [m, n]);
        let output = output.to_device(&Device::Cpu).await?;
        for (index, &value) in output.as_slice::<f32>()?.iter().enumerate() {
            let row = index / n;
            let column = index % n;
            let expected = 0.5 * k as f32 * (base + (row % 7) as f32) * (column % 5 + 1) as f32;
            assert_eq!(value, expected, "base={base}, row={row}, column={column}");
        }
    }
    println!(
        "DENSE_MODEL_PROFILE_NATIVE_PASS measured=Plans reused=ExactCache current_inputs=true bypass_unchanged=true"
    );
    Ok(())
}

async fn exercise_automatic_rows(device: Device) -> Result<()> {
    async fn input(device: &Device, tokens: usize) -> Result<Tensor> {
        // All block scales and the saturated-SiLU result are exactly
        // representable in both vector and matrix recipes. This retention
        // check is independent of cross-recipe activation rounding.
        Tensor::from_slice_on(&vec![127f32; 2 * tokens * 32], &[2, tokens, 32], device).await
    }
    let profile = ModelProfile::new();
    let model = without_tuning(|| fixture::AxisMlp::new(&device, &profile)).await?;
    for tokens in 1..=17 {
        let input = input(&device, tokens).await?;
        let effort = if tokens == 1 {
            TuningLevel::Parameters
        } else {
            TuningLevel::Plans
        };
        do_tuning(effort, || model.forward_single(&input)).await?;
    }
    let report = profile.report();
    assert!(report.workloads.is_empty());
    assert_eq!(report.automatic_packed.len(), 2);
    assert_eq!(report.packed_observations, 32);
    assert_eq!(report.automatic_sample_evictions, 2);
    for entry in &report.automatic_packed {
        let extents: Vec<_> = entry.observations.iter().map(|sample| sample.extent).collect();
        assert_eq!(extents, [2].into_iter().chain((6..=34).step_by(2)).collect::<Vec<_>>());
        assert_eq!(entry.observations[0].searched_level, TuningLevel::Parameters);
    }
    let input = input(&device, 27).await?;
    let before = tuning_counters();
    let actual = model.forward_single(&input).await?;
    no_measurements(before);
    assert!(
        actual
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?
            .iter()
            .all(|&value| value == 8191.5)
    );
    fixture::check_output(&model, &input, actual).await?;
    let predicted = profile.report();
    assert_eq!(predicted.packed_observations, 32);
    assert!(predicted.automatic_packed.iter().all(|entry| matches!(
        entry.last.as_ref().unwrap().provenance,
        ProfileProvenance::Prediction { .. }
    )));
    let exact_only = clumsy_tensor::tuning::ModelTuning::Exact
        .scope(|| model.forward_single(&input))
        .await?;
    no_measurements(before);
    fixture::check_output(&model, &input, exact_only).await?;
    assert!(
        profile
            .report()
            .groups
            .iter()
            .flat_map(|group| &group.families)
            .filter(|family| family.family == ProfileFamily::PackedMatmul)
            .all(|family| !matches!(family.last, Some(ProfileProvenance::Prediction { .. })))
    );
    assert_eq!(profile.report().packed_observations, 32);
    println!(
        "AUTOMATIC_ROWS_PASS profiles=2 observations=32 retired=2 deeper_anchor_preserved=true serving_measurements=0"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires supplied native model-profile images and an exclusive CUDA device"]
async fn cuda_automatic_row_profile_bounds() -> Result<()> {
    let device = Device::cuda_with_images(0, images()?)?;
    do_tuning(TuningLevel::Heuristic, || exercise_automatic_rows(device)).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires supplied native model-profile images and an exclusive HIP device"]
async fn hip_automatic_row_profile_bounds() -> Result<()> {
    let device = Device::hip_with_images(0, images()?)?;
    do_tuning(TuningLevel::Heuristic, || exercise_automatic_rows(device)).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires supplied native model-profile images and an exclusive CUDA device"]
async fn cuda_dense_model_profile() -> Result<()> {
    exercise_dense_profile(Device::cuda_with_images(0, images()?)?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires supplied native model-profile images and an exclusive HIP device"]
async fn hip_dense_model_profile() -> Result<()> {
    exercise_dense_profile(Device::hip_with_images(0, images()?)?).await
}
