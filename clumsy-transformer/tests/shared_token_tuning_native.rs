//! Real Qwen execution with no model-specific sparse binding. Projection M is
//! the concatenated query count; a last-logit head instead receives M = lanes.
#![cfg(all(feature = "ggml", feature = "fastrace", any(feature = "cuda", feature = "hip")))]
#![recursion_limit = "256"]

#[path = "../examples/support/shared_token_model.rs"]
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
};
use clumsy_tensor::{
    TuningLevel,
    do_tuning,
    tuning::{
        ModelProfile,
        PredictionCoordinate,
        ProfileFamily,
    },
    without_tuning,
};
use clumsy_transformer::{
    Logits,
    TransformerModel,
    decoder::{
        LaneInput,
        PreparationCase,
    },
};
use std::num::NonZeroUsize;

fn measurements() -> [u64; 2] {
    let counters = clumsy_tensor::profiling::discovery_counters();
    [counters.tuning_timers, counters.tuning_measurements]
}
async fn values(tensor: Tensor) -> Result<Vec<f32>> {
    Ok(tensor
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F32)
        .await?
        .as_slice::<f32>()?
        .to_vec())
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

fn prepare(device: &Device) -> Result<()> {
    ensure!(
        std::env::var_os("CLUMSY_KERNEL_AUTOTUNE_CACHE_DIR").is_none(),
        "unset disk caching"
    );
    #[cfg(feature = "cuda")]
    if let Device::Cuda(owner) = device {
        owner.inspect_image(&GGML, |source, bytes| {
            assert_eq!(source, clumsy_kernels::cuda::ModuleSource::SuppliedCubin);
            assert!(!bytes.is_empty());
        })?;
        owner.module_tuning(&GGML)?.cache::<PackedRecipe>().borrow_mut().clear();
    }
    #[cfg(feature = "hip")]
    if let Device::Hip(owner) = device {
        owner.inspect_image(&GGML, |bytes| assert!(!bytes.is_empty()))?;
        owner.module_tuning(&GGML)?.cache::<PackedRecipe>().borrow_mut().clear();
    }
    Ok(())
}

async fn exercise(device: Device) -> Result<()> {
    prepare(&device)?;
    let profile = ModelProfile::new();
    let mut model = without_tuning(|| fixture::model(device.clone(), Some(profile.clone()))).await?;
    let mut reference = without_tuning(|| fixture::model(device.clone(), None)).await?;
    let direct = direct_model(device, &profile).await?;
    let cases = [32, 64].map(|tokens| PreparationCase {
        prompts: vec![fixture::prompt(tokens, 0)],
        prefill_chunk_size: NonZeroUsize::new(64).unwrap(),
        decode_steps: 2,
    });
    let before = measurements();
    let prepared = do_tuning(TuningLevel::Plans, || model.prepare_inference(&cases)).await?;
    assert!(measurements()[1] > before[1]);
    assert!(prepared.cases.iter().all(|case| case.generated_steps == 2));
    let prepared = profile.report();
    assert!(!prepared.automatic_packed.is_empty());
    assert!(prepared.workloads.iter().all(|workload| workload.packed.is_empty()));
    let head = prepared
        .automatic_packed
        .iter()
        .find(|entry| entry.fixed.n == fixture::VOCAB as u64)
        .unwrap();
    assert_eq!(
        head.observations.iter().map(|sample| sample.extent).collect::<Vec<_>>(),
        [1]
    );
    let sample_count = prepared.packed_observations;
    let before = measurements();
    for offset in [11, 47] {
        let prompts = [fixture::prompt(7, offset), fixture::prompt(11, offset + 5)];
        let inputs = [
            LaneInput {
                lane: 0,
                tokens: &prompts[0],
            },
            LaneInput {
                lane: 1,
                tokens: &prompts[1],
            },
        ];
        let expected = values(without_tuning(|| reference.append(&inputs, Logits::Last)).await?).await?;
        let actual = values(model.append(&inputs, Logits::Last).await?).await?;
        println!(
            "SHARED_TOKEN_SELECTION offset={offset} {:?}",
            profile
                .report()
                .automatic_packed
                .iter()
                .map(|entry| ((entry.fixed.n, entry.fixed.k), &entry.last))
                .collect::<Vec<_>>()
        );
        close(&actual, &expected)?;
        let report = profile.report();
        assert_eq!(report.packed_observations, sample_count);
        for entry in &report.automatic_packed {
            let last = entry.last.as_ref().unwrap();
            let expected_m = if entry.fixed.n == fixture::VOCAB as u64 { 2 } else { 18 };
            assert_eq!(last.extent, expected_m, "actual operation M: {:?}", entry.fixed);
            assert!(matches!(last.provenance, ProfileProvenance::Prediction { .. }));
        }
        assert!(
            report
                .groups
                .iter()
                .flat_map(|group| &group.families)
                .filter(|family| family.family == ProfileFamily::PackedMatmul)
                .all(|family| family.prediction_coordinate == Some(PredictionCoordinate::PackedRows))
        );
        for lane in 0..2 {
            model.reset(lane)?;
            reference.reset(lane)?;
        }
    }
    // A fresh-state all-logits forward has M = Q at the head as well, and does
    // not borrow any cached decoder positions or manufacture a root relation.
    // Compare the wrapper with a direct model using the same retained recipes:
    // vector/matrix packed arithmetic is not universally equal to bypass.
    let prompt = fixture::prompt(13, 29);
    let expected = values(direct.forward(&prompt, Logits::All).await?).await?;
    let actual = values(model.forward(&prompt, Logits::All).await?).await?;
    println!(
        "SHARED_TOKEN_FULL {:?}",
        profile
            .report()
            .automatic_packed
            .iter()
            .map(|entry| ((entry.fixed.n, entry.fixed.k), &entry.last))
            .collect::<Vec<_>>()
    );
    close(&actual, &expected)?;
    assert!(
        profile
            .report()
            .automatic_packed
            .iter()
            .all(|entry| entry.last.as_ref().unwrap().extent == 13)
    );
    assert_eq!(profile.report().packed_observations, sample_count);
    assert_eq!(measurements(), before, "serving may reuse but must not measure");
    println!(
        "SHARED_TOKEN_TUNING_PASS model=qwen3_5 layers=1 format=Q8_0 anchors=[32,64,1] ragged_projection_m=18 head_m=2 full_m=13 ragged_reference=bypass full_reference=direct_same_recipes native_atol_rtol=3e-5 serving_measurements=0"
    );
    Ok(())
}

async fn direct_model(device: Device, profile: &ModelProfile) -> Result<clumsy_transformer::qwen::qwen3_5::Model> {
    use clumsy_nn::{
        GgufArchive,
        tuning::with_tuning_profile,
    };
    use clumsy_transformer::qwen::qwen3_5;
    let (config, bytes) = fixture::archive()?;
    let config = config.downcast_ref::<qwen3_5::Config>().unwrap().clone();
    let source = GgufArchive::from_bytes(&bytes)?.into_inference_weight_source()?;
    without_tuning(|| {
        with_tuning_profile(profile, || {
            qwen3_5::Model::from_archive(config, source, device, 64 << 20, None)
        })
    })
    .await
}

async fn refinement(device: Device) -> Result<()> {
    use clumsy_transformer::decoder::workload::{
        PreparationBudget,
        SeedReservation,
        WorkloadConfig,
        WorkloadIdentity,
        WorkloadLane,
        WorkloadObserver,
        WorkloadRoute,
        WorkloadShape,
    };
    prepare(&device)?;
    let profile = ModelProfile::new();
    let mut model = without_tuning(|| fixture::model(device.clone(), Some(profile.clone()))).await?;
    let direct = direct_model(device, &profile).await?;
    let observer = WorkloadObserver::new(
        WorkloadIdentity::new("qwen-fixture", model.lane_config()?),
        WorkloadConfig::default(),
    )?;
    model.set_workload_observer(Some(observer.clone()))?;
    let snapshot = observer.snapshot();
    let cases = [32, 64].map(|tokens| PreparationCase {
        prompts: vec![fixture::prompt(tokens, 0)],
        prefill_chunk_size: NonZeroUsize::new(64).unwrap(),
        decode_steps: 2,
    });
    do_tuning(TuningLevel::Plans, || model.prepare_inference(&cases)).await?;
    for entry in &profile.report().automatic_packed {
        println!(
            "TOKEN_REFINEMENT_SUGGESTION fixed={:?} points={:?}",
            entry.fixed,
            clumsy_tensor::tuning::suggest_refinements(&entry.observations, 2)?
        );
    }
    // These are explicit fixture workloads. An arbitrary operation M cannot be
    // mapped to Q: the Last head receives only one row in either seed case.
    let seeds = [8, 16].map(|new_tokens| WorkloadShape {
        route: WorkloadRoute::Append,
        all_logits: false,
        conditioned: false,
        lanes: Box::new([WorkloadLane {
            new_tokens,
            ..Default::default()
        }]),
    });
    let plan = snapshot.plan_with_seeds(
        PreparationBudget {
            max_cases: 2,
            max_tokens: 24,
            max_lanes: 1,
            prefill_chunk_size: NonZeroUsize::new(16).unwrap(),
        },
        &seeds,
        Some(SeedReservation {
            max_cases: NonZeroUsize::new(2).unwrap(),
            max_tokens: std::num::NonZeroU64::new(24).unwrap(),
        }),
    )?;
    assert_eq!(plan.tokens, 24);
    assert_eq!(plan.seeds.covered, 2);
    let cases = plan.materialize(|n| Ok(fixture::prompt(n, 17)))?;
    do_tuning(TuningLevel::Plans, || model.prepare_inference(&cases)).await?;
    assert_eq!(
        observer.snapshot(),
        snapshot,
        "seed preparation is not observed traffic"
    );
    let prepared = profile.report();
    let mut geometries = prepared
        .automatic_packed
        .iter()
        .map(|entry| (entry.fixed.n, entry.fixed.k))
        .collect::<Vec<_>>();
    geometries.sort_unstable();
    assert_eq!(geometries, [(64, 128), (128, 128), (128, 256), (256, 128), (384, 128)]);
    for entry in &prepared.automatic_packed {
        let samples = entry
            .observations
            .iter()
            .map(|sample| sample.extent)
            .collect::<Vec<_>>();
        if entry.fixed.n == fixture::VOCAB as u64 {
            assert_eq!(samples, [1], "Last preparation cannot cover multirow heads");
        } else {
            assert!(samples.contains(&8) && samples.contains(&16));
        }
    }
    // Full-All is a separate explicit experiment on fresh state, outside the
    // text preparation planner. Disable traffic collection for these lab calls.
    model.set_workload_observer(None)?;
    for tokens in [8, 16] {
        let prompt = fixture::prompt(tokens, 17);
        let output = do_tuning(TuningLevel::Plans, || model.forward(&prompt, Logits::All)).await?;
        assert!(values(output).await?.iter().all(|value| value.is_finite()));
        assert!(
            profile
                .report()
                .automatic_packed
                .iter()
                .all(|entry| entry.last.as_ref().unwrap().extent == tokens as u64)
        );
    }
    let prepared = profile.report();
    assert!(prepared.automatic_packed.iter().all(|entry| {
        [8, 16]
            .iter()
            .all(|extent| entry.observations.iter().any(|sample| sample.extent == *extent))
    }));
    let sample_count = prepared.packed_observations;
    let before = measurements();
    for offset in [29, 47] {
        let prompt = fixture::prompt(13, offset);
        let expected = values(direct.forward(&prompt, Logits::Last).await?).await?;
        let actual = values(
            model
                .append(
                    &[LaneInput {
                        lane: 0,
                        tokens: &prompt,
                    }],
                    Logits::Last,
                )
                .await?,
        )
        .await?;
        close(&actual, &expected)?;
        model.reset(0)?;
        let expected = values(direct.forward(&prompt, Logits::All).await?).await?;
        let actual = values(model.forward(&prompt, Logits::All).await?).await?;
        close(&actual, &expected)?;
        let report = profile.report();
        assert_eq!(report.packed_observations, sample_count);
        assert!(report.automatic_packed.iter().all(|entry| {
            let last = entry.last.as_ref().unwrap();
            last.extent == 13 && matches!(last.provenance, ProfileProvenance::Prediction { .. })
        }));
        println!(
            "TOKEN_REFINEMENT_FULL offset={offset} selections={:?}",
            report
                .automatic_packed
                .iter()
                .map(|entry| ((entry.fixed.n, entry.fixed.k), &entry.last))
                .collect::<Vec<_>>()
        );
    }
    assert_eq!(measurements(), before, "refined serving must not measure");
    println!(
        "TOKEN_REFINEMENT_PASS seeds=[8,16] seed_tokens=24 head_last=[1] head_all=[1,8,16] held_out=13 serving_measurements=0 native_atol_rtol=3e-5"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires supplied CUDA images"]
async fn cuda_token_refinement() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "set CLUMSY_DEVICE=cuda(0)");
    do_tuning(TuningLevel::Heuristic, || refinement(device)).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires supplied HIP images"]
async fn hip_token_refinement() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "set CLUMSY_DEVICE=hip(0)");
    do_tuning(TuningLevel::Heuristic, || refinement(device)).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires supplied CUDA images"]
async fn cuda_shared_token_tuning() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "set CLUMSY_DEVICE=cuda(0)");
    do_tuning(TuningLevel::Heuristic, || exercise(device)).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires supplied HIP images"]
async fn hip_shared_token_tuning() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "set CLUMSY_DEVICE=hip(0)");
    do_tuning(TuningLevel::Heuristic, || exercise(device)).await
}
