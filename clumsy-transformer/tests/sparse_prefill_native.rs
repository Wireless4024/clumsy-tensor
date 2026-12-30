//! Real Auto/Q8_0 initial prefill: sparse reuse, current state and actual TTFT.
#![cfg(all(feature = "ggml", feature = "fastrace", any(feature = "cuda", feature = "hip")))]

#[path = "../examples/support/sparse_prefill_model.rs"]
mod fixture;

use anyhow::ensure;
use clumsy_kernels::{
    GGML,
    ProfileProvenance,
    ggml::PackedRecipe,
};
use clumsy_nn::{
    DType,
    Device,
    Result,
    Tensor,
    U24,
};
use clumsy_tensor::{
    TuningLevel,
    do_tuning,
    tuning::{
        ModelProfile,
        ModelProfileReport,
        PredictionCoordinate,
        ProfileFamily,
        WorkloadReport,
    },
    without_tuning,
};
use clumsy_transformer::decoder::Submission;
use clumsy_transformer::{
    AutoGenerator,
    AutoTransformerModel,
    Logits,
    decoder::{
        LaneInput,
        PreparationCase,
        ReplayStats,
    },
};
use std::num::NonZeroUsize;
use std::time::Instant;

fn counters() -> [u64; 10] {
    let c = clumsy_tensor::profiling::discovery_counters();
    [
        c.tuning_module_lookups,
        c.tuning_family_lookups,
        c.tuning_keys,
        c.tuning_candidates,
        c.tuning_fingerprints,
        c.tuning_disk_setups,
        c.tuning_disk_reads,
        c.tuning_disk_writes,
        c.tuning_timers,
        c.tuning_measurements,
    ]
}
fn no_measurement(before: [u64; 10]) {
    assert_eq!(&counters()[8..], &before[8..], "serving started tuning measurements");
}
fn prefill(report: &ModelProfileReport) -> &WorkloadReport {
    report
        .workloads
        .iter()
        .find(|workload| {
            workload
                .partition
                .context
                .iter()
                .any(|(key, value)| key == "owner" && value == "smollm3.initial_text")
        })
        .unwrap()
}
fn observations(profile: &ModelProfile, expected: &[u64]) {
    let report = profile.report();
    let workload = prefill(&report);
    let mut geometry = workload
        .packed
        .iter()
        .map(|packed| (packed.fixed.n, packed.fixed.k))
        .collect::<Vec<_>>();
    geometry.sort_unstable();
    geometry.dedup();
    assert_eq!(geometry, [(64, 128), (128, 128), (128, 256), (256, 128)]);
    for packed in &workload.packed {
        assert_eq!(packed.rows_per_root, 1);
        assert_eq!(
            packed
                .observations
                .iter()
                .map(|sample| sample.extent)
                .collect::<Vec<_>>(),
            expected
        );
    }
}
fn selections(profile: &ModelProfile, extent: u64) -> Vec<ProfileProvenance> {
    let report = profile.report();
    let point = prefill(&report)
        .points
        .iter()
        .find(|point| point.extent == extent)
        .unwrap();
    let outcomes = point
        .groups
        .iter()
        .flat_map(|group| &group.families)
        .filter(|family| family.family == ProfileFamily::PackedMatmul)
        .map(|family| {
            let outcome = family.last.unwrap();
            if matches!(outcome, ProfileProvenance::Prediction { .. }) {
                assert_eq!(family.prediction_coordinate, Some(PredictionCoordinate::WorkloadRoot));
            }
            outcome
        })
        .collect::<Vec<_>>();
    assert_eq!(outcomes.len(), 7, "all seven concrete projections must participate");
    outcomes
}
fn recipes(profile: &ModelProfile) -> Vec<((u64, u64), PackedRecipe)> {
    prefill(&profile.report())
        .packed
        .iter()
        .map(|packed| {
            let last = packed.last.as_ref().unwrap();
            assert_eq!(last.extent, 100);
            ((packed.fixed.n, packed.fixed.k), last.parameters)
        })
        .collect()
}
async fn values(tensor: Tensor) -> Result<Vec<f32>> {
    let tensor = tensor.to_device(&Device::Cpu).await?.to_dtype(DType::F32).await?;
    Ok(tensor.as_slice::<f32>()?.to_vec())
}
fn close(actual: &[f32], expected: &[f32]) -> Result<()> {
    ensure!(actual.len() == expected.len(), "logit count differs");
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        ensure!(
            actual.is_finite() && expected.is_finite() && (actual - expected).abs() <= 3e-5 + 3e-5 * expected.abs(),
            "logit {index}: {actual} versus {expected}"
        );
    }
    Ok(())
}
async fn append(model: &mut AutoTransformerModel, tokens: &[U24]) -> Result<Vec<f32>> {
    values(model.append(&[LaneInput { lane: 0, tokens }], Logits::Last).await?).await
}
async fn generate(generator: &mut AutoGenerator, device: &Device, prompt: &[U24]) -> Result<f64> {
    generator.evict_prefix(prompt, 0);
    generator.submit(Submission::new(prompt.to_vec(), 1))?;
    device.synchronize().await?;
    let started = Instant::now();
    let (mut processed, mut emitted) = (0, 0);
    while !generator.is_idle() {
        let step = generator.step().await?;
        ensure!(step.failed.is_empty(), "generation failed: {:?}", step.failed);
        ensure!(
            step.admitted.iter().all(|event| event.cached_tokens == 0),
            "unexpected prefix hit"
        );
        processed += step.processed_tokens;
        emitted += step.tokens.len();
    }
    device.synchronize().await?;
    let ms = started.elapsed().as_secs_f64() * 1000.;
    ensure!((processed, emitted) == (prompt.len(), 1), "incomplete eager prefill");
    assert_eq!(generator.replay_stats(), ReplayStats::default());
    Ok(ms)
}
fn median(samples: &mut [f64]) -> f64 {
    samples.sort_by(f64::total_cmp);
    (samples[(samples.len() - 1) / 2] + samples[samples.len() / 2]) * 0.5
}

async fn exercise(device: Device) -> Result<()> {
    ensure!(
        std::env::var_os("CLUMSY_KERNEL_AUTOTUNE_CACHE_DIR").is_none(),
        "unset disk caching for isolated observations"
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
    println!("SPARSE_PREFILL_DEVICE {device:?}");
    let prompt = fixture::prompt(100, 11);
    let changed = fixture::prompt(100, 37);
    let continuation = fixture::prompt(3, 83);
    let heuristic_profile = ModelProfile::new();
    let mut heuristic = fixture::model(device.clone(), Some(heuristic_profile.clone())).await?;
    let before = counters();
    let reference = append(&mut heuristic, &prompt).await?;
    let reference_continuation = append(&mut heuristic, &continuation).await?;
    heuristic.reset(0)?;
    let reference_changed = append(&mut heuristic, &changed).await?;
    heuristic.reset(0)?;
    no_measurement(before);
    assert_ne!(reference, reference_changed, "fixture must distinguish changed tokens");
    assert!(
        selections(&heuristic_profile, 100)
            .iter()
            .all(|p| matches!(p, ProfileProvenance::Heuristic))
    );
    observations(&heuristic_profile, &[]);
    let heuristic_recipes = recipes(&heuristic_profile);

    let profile = ModelProfile::new();
    let mut model = without_tuning(|| fixture::model(device.clone(), Some(profile.clone()))).await?;
    let cases = fixture::ANCHORS.map(|length| PreparationCase {
        prompts: vec![fixture::prompt(length, 0)],
        prefill_chunk_size: NonZeroUsize::new(512).unwrap(),
        decode_steps: 0,
    });
    let before = counters();
    let started = Instant::now();
    let prepared = do_tuning(TuningLevel::Plans, || model.prepare_inference(&cases)).await?;
    device.synchronize().await?;
    let preparation_ms = started.elapsed().as_secs_f64() * 1000.;
    assert!(counters()[9] > before[9]);
    assert_eq!(
        prepared
            .cases
            .iter()
            .map(|case| case.prefill_tokens)
            .collect::<Vec<_>>(),
        fixture::ANCHORS
    );
    assert_eq!(prepared.replay, ReplayStats::default());
    assert_eq!(model.info(0)?.seq_len, 0);
    observations(&profile, &[32, 512]);

    let before = counters();
    close(&append(&mut model, &prompt).await?, &reference)?;
    close(&append(&mut model, &continuation).await?, &reference_continuation)?;
    model.reset(0)?;
    close(&append(&mut model, &changed).await?, &reference_changed)?;
    model.reset(0)?;
    no_measurement(before);
    assert!(
        selections(&profile, 100)
            .iter()
            .all(|p| matches!(p, ProfileProvenance::Prediction { measured_at: 32 | 512 }))
    );
    observations(&profile, &[32, 512]);
    let predicted_recipes = recipes(&profile);
    let saved_prefill = format!("{:?}", prefill(&profile.report()));
    let before = counters();
    model
        .append(
            &[
                LaneInput {
                    lane: 0,
                    tokens: &fixture::prompt(5, 14),
                },
                LaneInput {
                    lane: 1,
                    tokens: &fixture::prompt(9, 43),
                },
            ],
            Logits::Last,
        )
        .await?;
    model.reset(0)?;
    model.reset(1)?;
    no_measurement(before);
    assert_eq!(format!("{:?}", prefill(&profile.report())), saved_prefill);

    let mut heuristic = heuristic.into_generator(NonZeroUsize::new(512).unwrap())?;
    let mut predicted = model.into_generator(NonZeroUsize::new(512).unwrap())?;
    let before = counters();
    generate(&mut heuristic, &device, &prompt).await?;
    generate(&mut predicted, &device, &prompt).await?;
    let (mut heuristic_ms, mut predicted_ms) = (Vec::new(), Vec::new());
    for round in 0..12 {
        if round % 2 == 0 {
            heuristic_ms.push(generate(&mut heuristic, &device, &prompt).await?);
            predicted_ms.push(generate(&mut predicted, &device, &prompt).await?);
        } else {
            predicted_ms.push(generate(&mut predicted, &device, &prompt).await?);
            heuristic_ms.push(generate(&mut heuristic, &device, &prompt).await?);
        }
    }
    no_measurement(before);
    observations(&profile, &[32, 512]);
    assert!(
        selections(&profile, 100)
            .iter()
            .all(|p| matches!(p, ProfileProvenance::Prediction { measured_at: 32 | 512 }))
    );
    // A different model profile cannot borrow the prepared model's sparse bank.
    assert!(
        selections(&heuristic_profile, 100)
            .iter()
            .all(|p| matches!(p, ProfileProvenance::Heuristic))
    );

    let actual_profile = ModelProfile::new();
    let mut actual = fixture::model(device.clone(), Some(actual_profile.clone())).await?;
    let before = counters();
    let searched = do_tuning(TuningLevel::Plans, || append(&mut actual, &prompt)).await?;
    close(&searched, &reference)?;
    assert!(counters()[9] > before[9]);
    observations(&actual_profile, &[100]);
    let actual_recipes = recipes(&actual_profile);
    close(&append(&mut actual, &continuation).await?, &reference_continuation)?;
    actual.reset(0)?;
    let mut actual = actual.into_generator(NonZeroUsize::new(512).unwrap())?;
    let before = counters();
    generate(&mut actual, &device, &prompt).await?;
    let mut actual_ms = Vec::new();
    for _ in 0..12 {
        actual_ms.push(generate(&mut actual, &device, &prompt).await?);
    }
    no_measurement(before);

    // Filling this model's missing 100-token observation requires a real search,
    // even after another model populated the compatible exact operation cache.
    let before = counters();
    do_tuning(TuningLevel::Plans, || generate(&mut predicted, &device, &prompt)).await?;
    assert!(counters()[9] > before[9]);
    observations(&profile, &[32, 100, 512]);
    let before = counters();
    generate(&mut predicted, &device, &prompt).await?;
    no_measurement(before);
    assert!(selections(&profile, 100).iter().all(|p| matches!(
        p,
        ProfileProvenance::ExactCache {
            searched_level: TuningLevel::Plans
        }
    )));
    let before_report = format!("{:?}", profile.report());
    let before = counters();
    without_tuning(|| generate(&mut predicted, &device, &prompt)).await?;
    assert_eq!(counters(), before);
    assert_eq!(format!("{:?}", profile.report()), before_report);
    println!(
        "SPARSE_PREFILL_RECIPES heuristic={heuristic_recipes:?} predicted={predicted_recipes:?} searched={actual_recipes:?}"
    );
    println!(
        "SPARSE_PREFILL_TIMING tokens=100 preparation_ms={preparation_ms:.3} heuristic_median_ms={:.3} predicted_median_ms={:.3} searched_median_ms={:.3} heuristic_samples={heuristic_ms:?} predicted_samples={predicted_ms:?} searched_samples={actual_ms:?}",
        median(&mut heuristic_ms),
        median(&mut predicted_ms),
        median(&mut actual_ms)
    );
    println!(
        "SPARSE_PREFILL_NATIVE_PASS anchors=[32,512] held_out=100 projections=7 numerical_atol_rtol=3e-5 serving_measurements=0"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires supplied CUDA GGML/NN/pointwise/indexing images"]
async fn cuda_sparse_prefill() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "set CLUMSY_DEVICE=cuda(0)");
    do_tuning(TuningLevel::Heuristic, || exercise(device)).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires supplied HIP GGML/NN/pointwise/indexing images"]
async fn hip_sparse_prefill() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "set CLUMSY_DEVICE=hip(0)");
    do_tuning(TuningLevel::Heuristic, || exercise(device)).await
}
