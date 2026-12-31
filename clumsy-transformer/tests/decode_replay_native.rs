//! B=1 generated feedback, prepared packed choices and bounded graph growth.
#![cfg(all(feature = "cuda", feature = "ggml", feature = "fastrace"))]

#[path = "../examples/support/sparse_prefill_model.rs"]
#[allow(dead_code)]
mod fixture;

use anyhow::{
    Context,
    ensure,
};
use clumsy_kernels::{
    GGML,
    ProfileProvenance,
    ggml::PackedRecipe,
    packed_ggml::PackedKey,
};
use clumsy_nn::{
    DType,
    Device,
    EncodedCodec,
    EncodedLayout,
    Result,
    Tensor,
    U24,
};
use clumsy_tensor::{
    TuningLevel,
    do_tuning,
    tuning::{
        ModelProfile,
        ProfileCounts,
        ProfileFamily,
    },
    without_tuning,
};
use clumsy_transformer::decoder::Submission;
use clumsy_transformer::{
    AutoTransformerModel,
    Logits,
    decoder::{
        LaneInput,
        PreparationCase,
        ReplayStats,
    },
};
use std::collections::BTreeMap;
use std::num::NonZeroUsize;

fn tuning_counts() -> (u64, u64) {
    let counts = clumsy_tensor::profiling::discovery_counters();
    (counts.tuning_timers, counts.tuning_measurements)
}

fn packed_counts(profile: &ModelProfile) -> BTreeMap<String, ProfileCounts> {
    let mut counts = BTreeMap::new();
    for group in profile.report().groups {
        for family in group.families {
            if family.family == ProfileFamily::PackedMatmul {
                assert_eq!(
                    family.counts.predicted, 0,
                    "prepared M=1 decode must reuse exact selections"
                );
                counts.insert(group.name.clone(), family.counts);
            }
        }
    }
    assert_eq!(counts.len(), 7, "all seven packed projections must participate");
    counts
}

// Project the actual prepared matrix identities to M=1, then inspect the native
// exact cache used by decode. Provenance below verifies these choices are
// selected again while recording/capturing, rather than inferred from replay.
fn decode_recipes(device: &Device, profile: &ModelProfile) -> Result<Vec<(PackedKey, PackedRecipe)>> {
    let Device::Cuda(owner) = device else {
        anyhow::bail!("CUDA required")
    };
    let cache = owner.module_tuning(&GGML)?.cache::<PackedRecipe>();
    let cache = cache.borrow();
    let report = profile.report();
    let workload = report
        .workloads
        .iter()
        .find(|workload| {
            workload
                .partition
                .context
                .iter()
                .any(|(key, value)| key == "owner" && value == "smollm3.initial_text")
        })
        .context("missing prepared prefill identities")?;
    let mut recipes = Vec::new();
    for packed in &workload.packed {
        let fixed = &packed.fixed;
        let key = PackedKey {
            format: fixed.format.clone(),
            reconstruction: fixed.reconstruction,
            dtype: fixed.dtype,
            len: fixed.n,
            m: 1,
            n: fixed.n,
            k: fixed.k,
            lhs_strides: fixed.lhs_strides,
            rhs_strides: fixed.rhs_strides,
            batch_rank: 0,
            rhs_offset: fixed.rhs_offset,
            axes: Box::new([]),
            alignment: fixed.alignment,
        };
        let record = cache.get(&key).context("missing prepared M=1 packed recipe")?;
        assert_eq!(record.searched_level, TuningLevel::Plans);
        recipes.push((key, record.parameters));
    }
    assert_eq!(recipes.len(), 4, "expected four fixed N/K geometries");
    Ok(recipes)
}

async fn append(model: &mut AutoTransformerModel, tokens: &[U24]) -> Result<Vec<f32>> {
    let logits = model.append(&[LaneInput { lane: 0, tokens }], Logits::Last).await?;
    values(logits).await
}
async fn values(logits: Tensor) -> Result<Vec<f32>> {
    let logits = logits.to_device(&Device::Cpu).await?.to_dtype(DType::F32).await?;
    Ok(logits.as_slice::<f32>()?.to_vec())
}
fn fixture_capacity(device: &Device, end: usize) -> Result<u32> {
    let layout = EncodedLayout {
        version: 1,
        codec: EncodedCodec::Bf16,
        block_size: 16,
        heads: 2,
        dim: fixture::HIDDEN / 4,
    };
    Ok(clumsy_transformer::decoder::attention_replay_capacity(device, layout, end as u32)?.min(fixture::LIMIT as u32))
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

async fn numerical_trajectory(device: &Device) -> Result<()> {
    let mut eager = fixture::model(device.clone(), None).await?;
    let mut graph = fixture::model(device.clone(), None).await?.with_native_replay().await?;
    let allocated = graph.cache_usage()?.allocated_bytes;
    for offset in [11, 79] {
        let prompt = fixture::prompt(14, offset);
        close(&append(&mut graph, &prompt).await?, &append(&mut eager, &prompt).await?)?;
        // Reach the configured context limit, including attention split changes.
        // The inputs vary on every step rather than accepting a constant greedy
        // trajectory from this initialized model. SmolLM3's generated hook uses
        // this same one-token forward; the generator check below owns scheduling.
        let feedback = fixture::prompt(fixture::LIMIT - prompt.len(), offset + 41);
        let mut distinct = false;
        let mut previous = Vec::new();
        for token in feedback {
            let actual = append(&mut graph, &[token]).await?;
            let expected = append(&mut eager, &[token]).await?;
            close(&actual, &expected)?;
            distinct |= !previous.is_empty() && actual != previous;
            previous = actual;
        }
        assert!(distinct, "fixture must distinguish current feedback tokens");
        assert_eq!(graph.info(0)?.seq_len, fixture::LIMIT as u32);
        assert_eq!(graph.cache_usage()?.allocated_bytes, allocated);
        graph.reset(0)?;
        eager.reset(0)?;
    }
    // The longer lane determines the required attention bound.
    let prompts = [fixture::prompt(30, 9), fixture::prompt(46, 17)];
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
    close(
        &values(graph.append(&inputs, Logits::Last).await?).await?,
        &values(eager.append(&inputs, Logits::Last).await?).await?,
    )?;
    let before = graph.session(0)?.replay_stats();
    for index in 0..3 {
        let tokens = [fixture::prompt(1, 31 + index), fixture::prompt(1, 71 + index)];
        let inputs = [
            LaneInput {
                lane: 0,
                tokens: &tokens[0],
            },
            LaneInput {
                lane: 1,
                tokens: &tokens[1],
            },
        ];
        close(
            &values(graph.append(&inputs, Logits::Last).await?).await?,
            &values(eager.append(&inputs, Logits::Last).await?).await?,
        )?;
    }
    let after = graph.session(0)?.replay_stats();
    let capacities = [47, 48, 49]
        .map(|end| fixture_capacity(device, end))
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
    let captures = 1 + capacities.windows(2).filter(|w| w[0] != w[1]).count() as u64;
    assert_eq!(after.captures - before.captures, captures);
    assert_eq!(after.replays - before.replays, 3 - captures);
    println!("DECODE_NUMERICAL_PASS contexts=1024 requests=2 atol_rtol=3e-5 unchanged_kv_bytes={allocated}");
    Ok(())
}

async fn prompt_tail(device: &Device) -> Result<()> {
    let mut outputs = Vec::new();
    for native in [false, true] {
        let model = fixture::model(device.clone(), None).await?;
        let model = if native {
            model.with_native_replay().await?
        } else {
            model
        };
        let mut generator = model
            .without_eos_stops()
            .into_generator(NonZeroUsize::new(13).unwrap())?;
        generator.submit(Submission::new(fixture::prompt(14, 11), 3))?;
        let partial = generator.step().await?;
        assert!(partial.tokens.is_empty() && partial.failed.is_empty());
        assert_eq!(partial.processed_tokens, 13);
        assert_eq!(generator.replay_stats(), ReplayStats::default());
        let tail = generator.step().await?;
        assert!(tail.failed.is_empty());
        assert_eq!(tail.processed_tokens, 1);
        assert_eq!(tail.tokens.len(), 1);
        assert_eq!(generator.replay_stats().captures, u64::from(native));
        let mut tokens = tail.tokens.into_iter().map(|token| token.token).collect::<Vec<_>>();
        while !generator.is_idle() {
            let step = generator.step().await?;
            assert!(step.failed.is_empty());
            tokens.extend(step.tokens.into_iter().map(|token| token.token));
        }
        assert_eq!(generator.replay_stats().replays, if native { 2 } else { 0 });
        outputs.push(tokens);
    }
    assert_eq!(outputs[0], outputs[1]);
    println!("DECODE_EXISTING_ROUTES_PASS supplied_prompt_tail=true two_lane_attention_capacity=true");
    Ok(())
}

async fn exercise(device: Device) -> Result<()> {
    ensure!(
        std::env::var_os("CLUMSY_KERNEL_AUTOTUNE_CACHE_DIR").is_none(),
        "unset disk caching for isolated preparation"
    );
    let Device::Cuda(owner) = &device else {
        anyhow::bail!("set CLUMSY_DEVICE=cuda(0)")
    };
    owner.inspect_image(&GGML, |source, image| {
        assert_eq!(source, clumsy_kernels::cuda::ModuleSource::SuppliedCubin);
        assert!(!image.is_empty());
    })?;
    owner.module_tuning(&GGML)?.cache::<PackedRecipe>().borrow_mut().clear();
    let profile = ModelProfile::new();
    let mut model = without_tuning(|| fixture::model(device.clone(), Some(profile.clone())))
        .await?
        .with_native_replay()
        .await?;
    let usage = model.cache_usage()?;
    use clumsy_transformer::decoder::workload::{
        WorkloadConfig,
        WorkloadIdentity,
        WorkloadObserver,
    };
    let traffic = WorkloadObserver::new(
        WorkloadIdentity::new("smol-q8-bf16", model.lane_config()?),
        WorkloadConfig::default(),
    )?;
    model.set_workload_observer(Some(traffic.clone()))?;
    let cases = [PreparationCase {
        prompts: vec![fixture::prompt(14, 0)],
        prefill_chunk_size: NonZeroUsize::new(14).unwrap(),
        decode_steps: 2,
    }];
    let before = tuning_counts();
    let prepared = do_tuning(TuningLevel::Plans, || model.prepare_inference(&cases)).await?;
    assert!(tuning_counts().1 > before.1, "explicit preparation did not measure");
    assert_eq!(
        prepared.replay,
        ReplayStats {
            captures: 1,
            replays: 1
        }
    );
    assert_eq!(model.cache_usage()?, usage);
    assert_eq!(model.info(0)?.seq_len, 0);
    let recipes = decode_recipes(&device, &profile)?;
    let measured = packed_counts(&profile);

    let before = tuning_counts();
    let repeated = do_tuning(TuningLevel::Plans, || model.prepare_inference(&cases)).await?;
    assert_eq!(
        repeated.replay, prepared.replay,
        "re-preparation must invalidate the retained graph"
    );
    assert_eq!(tuning_counts(), before, "compatible re-preparation searched again");
    assert_eq!(decode_recipes(&device, &profile)?, recipes);
    for (name, counts) in packed_counts(&profile) {
        assert_eq!(counts.measured, measured[&name].measured);
        assert!(counts.exact_cache > measured[&name].exact_cache);
    }

    let mut generator = model
        .without_eos_stops()
        .into_generator(NonZeroUsize::new(14).unwrap())?;
    assert_eq!(traffic.snapshot().totals.steps, 0, "preparation contaminated traffic");
    let prompt = fixture::prompt(14, 11);
    let first_capacity = fixture_capacity(&device, prompt.len() + 1)? as usize;
    ensure!(
        first_capacity + 2 < fixture::LIMIT,
        "fixture must cross an attention boundary"
    );
    let feedback = fixture::prompt(first_capacity + 3 - prompt.len(), 53);
    let request = generator.submit(Submission::new(prompt.clone(), feedback.len() as u32))?;
    generator.force_tokens(request, &feedback)?;
    let start = generator.replay_stats();
    let before = tuning_counts();
    let mut emitted = Vec::new();
    let mut expected_captures = 0;
    while !generator.is_idle() {
        let old_stats = generator.replay_stats();
        let old_counts = packed_counts(&profile);
        let step = generator.step().await?;
        assert!(step.failed.is_empty());
        assert_eq!(step.tokens.len(), 1);
        assert!(step.admitted.iter().all(|event| event.cached_tokens == 0));
        let stats = generator.replay_stats();
        let counts = packed_counts(&profile);
        if !emitted.is_empty() {
            let context = prompt.len() + emitted.len() - 1;
            let capture = fixture_capacity(&device, context)? != fixture_capacity(&device, context + 1)?;
            expected_captures += u64::from(capture);
            assert_eq!(stats.captures - old_stats.captures, u64::from(capture));
            assert_eq!(stats.replays - old_stats.replays, u64::from(!capture));
            if capture {
                for (name, current) in &counts {
                    assert_eq!(current.measured, old_counts[name].measured);
                    assert_eq!(current.heuristic, old_counts[name].heuristic);
                    assert!(current.exact_cache > old_counts[name].exact_cache);
                }
                assert_eq!(decode_recipes(&device, &profile)?, recipes);
                for group in profile.report().groups {
                    for family in group.families {
                        if family.family == ProfileFamily::PackedMatmul {
                            assert_eq!(
                                family.last,
                                Some(ProfileProvenance::ExactCache {
                                    searched_level: TuningLevel::Plans
                                })
                            );
                        }
                    }
                }
            } else {
                assert_eq!(counts, old_counts, "replay must not manufacture operation selections");
            }
        }
        emitted.push(step.tokens[0].token);
    }
    assert_eq!(emitted, feedback);
    assert_eq!(tuning_counts(), before, "Heuristic serving measured tuning candidates");
    let end = generator.replay_stats();
    assert!(expected_captures > 0, "must exercise exact recipe reuse at recapture");
    let expected_replays = feedback.len() as u64 - 1 - expected_captures;
    assert_eq!(end.captures - start.captures, expected_captures);
    assert_eq!(end.replays - start.replays, expected_replays);
    let observed = traffic.snapshot();
    assert_eq!(observed.totals.steps, feedback.len() as u64);
    assert_eq!(
        observed.totals.appended_tokens,
        (prompt.len() + feedback.len() - 1) as u64
    );
    assert_eq!(observed.entries.iter().map(|entry| entry.counts.eager).sum::<u64>(), 1);
    assert_eq!(
        observed.entries.iter().map(|entry| entry.counts.captures).sum::<u64>(),
        expected_captures
    );
    assert_eq!(
        observed.entries.iter().map(|entry| entry.counts.replays).sum::<u64>(),
        expected_replays
    );
    assert_eq!(generator.cache_usage().allocated_bytes, usage.allocated_bytes);
    assert_eq!(generator.cache_usage().live_blocks, 0);

    // A cancelled request and a different request reuse the same decoder safely.
    let cancelled = generator.submit(Submission::new(fixture::prompt(14, 19), 8))?;
    generator.step().await?;
    assert!(generator.cancel(cancelled));
    assert!(generator.is_idle());
    assert_eq!(generator.cache_usage().live_blocks, 0);
    let request = generator.submit(Submission::new(fixture::prompt(14, 71), 5))?;
    let changed = fixture::prompt(5, 103);
    generator.force_tokens(request, &changed)?;
    let mut emitted = Vec::new();
    while !generator.is_idle() {
        let step = generator.step().await?;
        assert!(step.failed.is_empty());
        emitted.extend(step.tokens.into_iter().map(|token| token.token));
    }
    assert_eq!(emitted, changed);
    assert_eq!(tuning_counts(), before);
    println!(
        "DECODE_PREPARED_PASS captures={expected_captures} replays={expected_replays} projections=7 serving_measurements=0 recipes={recipes:?}"
    );
    numerical_trajectory(&device).await?;
    prompt_tail(&device).await?;
    assert_eq!(tuning_counts(), before, "new capacities started serving measurements");
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires supplied CUDA GGML/NN/pointwise/indexing images"]
async fn cuda_prepared_single_stream_decode() -> Result<()> {
    let device = Device::from_env()?;
    do_tuning(TuningLevel::Heuristic, || exercise(device)).await
}
