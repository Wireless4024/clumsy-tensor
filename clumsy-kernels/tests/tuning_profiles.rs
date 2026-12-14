#![cfg(feature = "autotune")]

use anyhow::{
    Result,
    ensure,
};
use clumsy_kernels::{
    BackendKey,
    TuningLevel,
    autotune::{
        AutotunableImpl,
        Measurement,
        ModuleTuning,
        NoMeasurement,
        TuningCache,
        TuningNamespace,
        TuningOptions,
        profile::{
            AxisProfile,
            PROFILE_OBSERVATION_VERSION,
            ProfileOutcome,
            ProfilePoint,
            ProfileProvenance,
        },
    },
};
use serde::{
    Deserialize,
    Serialize,
};
use std::{
    cell::Cell,
    rc::Rc,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
enum Choice {
    Ordinary,
    Small,
    Large,
    Detail,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Axis {
    Rows,
    Batch,
}

struct Args {
    fixed: u32,
    axis: Axis,
    rows: u64,
    input: i64,
}
impl Args {
    fn point(&self) -> ProfilePoint<u32, Axis> {
        ProfilePoint {
            fixed: self.fixed,
            axis: self.axis,
            extent: self.rows,
        }
    }
}

#[derive(Default)]
struct Runtime {
    rejected: Vec<Choice>,
    omitted: Vec<Choice>,
    fail_preparation: Option<Choice>,
    live: Rc<Cell<usize>>,
    singleton: bool,
    preparations: Vec<(Choice, u64)>,
    runs: Vec<(Choice, u64, i64)>,
    output: i64,
}
struct Prepared {
    rows: u64,
    input: i64,
    live: Rc<Cell<usize>>,
}
impl Drop for Prepared {
    fn drop(&mut self) {
        assert_eq!(self.live.replace(0), 1);
    }
}
impl AutotunableImpl for Choice {
    const CACHE_FAMILY: &'static str = "profile-host-choice-v1";
    type Key = (u32, u64);
    type Args = Args;
    type Runtime<'a> = Runtime;
    type Prepared = Prepared;

    fn key(args: &Args) -> Self::Key {
        (args.fixed, args.rows)
    }
    fn heuristic(runtime: &mut Runtime, args: &Args) -> Result<(Self, Prepared)> {
        Ok((Self::Ordinary, Self::Ordinary.prepare(runtime, args)?.unwrap()))
    }
    fn candidates(runtime: &Runtime, _: &Args, level: TuningLevel) -> Result<Vec<Self>> {
        let mut candidates = if runtime.singleton || level == TuningLevel::Heuristic {
            vec![Self::Ordinary]
        } else if level == TuningLevel::Plans {
            vec![Self::Ordinary, Self::Small, Self::Large]
        } else {
            vec![Self::Ordinary, Self::Small, Self::Large, Self::Detail]
        };
        candidates.retain(|choice| !runtime.omitted.contains(choice));
        Ok(candidates)
    }
    fn prepare(&self, runtime: &mut Runtime, args: &Args) -> Result<Option<Prepared>> {
        runtime.preparations.push((*self, args.rows));
        assert_eq!(runtime.live.get(), 0, "another preparation still owns scratch");
        ensure!(runtime.fail_preparation != Some(*self), "test preparation failed");
        if runtime.rejected.contains(self) {
            return Ok(None);
        }
        runtime.live.set(1);
        Ok(Some(Prepared {
            rows: args.rows,
            input: args.input,
            live: Rc::clone(&runtime.live),
        }))
    }
    unsafe fn run(&self, runtime: &mut Runtime, prepared: &mut Prepared) -> Result<()> {
        runtime.runs.push((*self, prepared.rows, prepared.input));
        runtime.output = prepared.input + prepared.rows as i64;
        Ok(())
    }
}

#[derive(Default)]
struct Timer {
    calls: usize,
    fail: bool,
    favor_large: bool,
    measured: Vec<Choice>,
    reject_after_samples: Option<Choice>,
}
impl Measurement<Choice> for Timer {
    fn is_available(&mut self) -> Result<bool> {
        Ok(true)
    }
    unsafe fn measure(
        &mut self,
        runtime: &mut Runtime,
        choice: &Choice,
        prepared: &mut Prepared,
        repeats: usize,
    ) -> Result<f32> {
        self.calls += 1;
        ensure!(!self.fail, "test timer failed");
        for _ in 0..repeats {
            unsafe { choice.run(runtime, prepared)? };
        }
        self.measured.push(*choice);
        if self.reject_after_samples == Some(*choice)
            && self.measured.iter().filter(|measured| *measured == choice).count() == 4
        {
            runtime.rejected.push(*choice);
        }
        Ok(match choice {
            Choice::Ordinary => 8.,
            Choice::Small if prepared.rows <= 16 => 1.,
            Choice::Small => 9.,
            Choice::Large if self.favor_large => 0.25,
            Choice::Large => 3.,
            Choice::Detail if prepared.rows >= 64 => 0.5,
            Choice::Detail => 7.,
        })
    }
}

type Profile = AxisProfile<u32, Axis, Choice>;

fn args(rows: u64, input: i64) -> Args {
    Args {
        fixed: 4096,
        axis: Axis::Rows,
        rows,
        input,
    }
}

fn profile(cache: &TuningCache<Choice>, limit: usize) -> Profile {
    cache.axis_profile(4096, Axis::Rows, 1..=2048, limit).unwrap()
}

fn run<M: Measurement<Choice>>(
    cache: &mut TuningCache<Choice>,
    runtime: &mut Runtime,
    profile: &mut Profile,
    args: &Args,
    level: TuningLevel,
    timer: &mut M,
) -> Result<ProfileOutcome<Choice>> {
    // This host family has no pointers or external effects, and point() is its
    // exact key projection with only rows removed from the fixed signature.
    unsafe { cache.execute_profiled(runtime, args, profile, &args.point(), TuningOptions::new(level), timer) }
}

#[test]
fn sample_pressure_is_bounded_and_failed_search_does_not_retire_anchors() -> Result<()> {
    let mut cache = TuningCache::default();
    let mut profile = profile(&cache, 4);
    profile.set_sample_limit(2);
    let mut runtime = Runtime::default();
    let mut timer = Timer::default();
    for (extent, effort) in [
        (8, TuningLevel::Parameters),
        (16, TuningLevel::Plans),
        (32, TuningLevel::Plans),
    ] {
        run(
            &mut cache,
            &mut runtime,
            &mut profile,
            &args(extent, 1),
            effort,
            &mut timer,
        )?;
    }
    assert_eq!(
        profile.observations().map(|sample| sample.extent).collect::<Vec<_>>(),
        [8, 32]
    );
    assert_eq!(profile.stats().evictions, 1);
    let before = profile.stats();
    timer.fail = true;
    assert!(
        run(
            &mut cache,
            &mut runtime,
            &mut profile,
            &args(64, 2),
            TuningLevel::Parameters,
            &mut timer
        )
        .is_err()
    );
    assert_eq!(profile.stats(), before);
    timer.fail = false;
    profile.clear();
    assert_eq!(profile.stats().samples, 0);
    assert!(profile.stats().estimated_bytes < before.estimated_bytes);
    profile.set_sample_limit(0);
    let outcome = run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(65, 3),
        TuningLevel::Parameters,
        &mut timer,
    )?;
    assert_eq!(
        outcome.provenance,
        ProfileProvenance::Measured {
            searched_level: TuningLevel::Parameters
        }
    );
    assert!(profile.is_empty());
    let calls = timer.calls;
    let reused = run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(65, 4),
        TuningLevel::Parameters,
        &mut timer,
    )?;
    assert_eq!(
        reused.provenance,
        ProfileProvenance::ExactCache {
            searched_level: TuningLevel::Parameters
        }
    );
    assert_eq!(timer.calls, calls);
    assert_eq!(runtime.live.get(), 0);
    Ok(())
}

#[test]
fn repeated_sparse_prediction_disk_probe() -> Result<()> {
    let module = ModuleTuning::for_namespace(TuningNamespace::new(
        BackendKey::new("disk-prediction-probe"),
        "probe",
        b"host-v1",
        b"code-v1",
    ));
    let bucket = module.cache::<Choice>();
    let mut cache = bucket.borrow_mut();
    let mut profile = profile(&cache, 4);
    let mut runtime = Runtime::default();
    let mut timer = Timer::default();
    run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(8, 1),
        TuningLevel::Parameters,
        &mut timer,
    )?;
    let measured = timer.calls;
    for input in 2..=4 {
        let outcome = run(
            &mut cache,
            &mut runtime,
            &mut profile,
            &args(9, input),
            TuningLevel::Heuristic,
            &mut timer,
        )?;
        assert_eq!(outcome.provenance, ProfileProvenance::Prediction { measured_at: 8 });
    }
    assert!(cache.get(&(4096, 9)).is_none());
    assert!(profile.observation(9).is_none());
    assert_eq!(timer.calls, measured);
    let disk_enabled = std::env::var_os("CLUMSY_KERNEL_AUTOTUNE_CACHE_DIR").is_some_and(|value| !value.is_empty());
    assert_eq!(cache.stats().disk_misses, usize::from(disk_enabled));
    println!(
        "disk_probe: disk={disk_enabled} predictions=3 extra_measurements=0 records={} samples={} misses={}",
        cache.len(),
        profile.len(),
        cache.stats().disk_misses
    );
    Ok(())
}

#[test]
fn explicit_search_compares_the_legal_inherited_serving_choice() {
    let mut cache = TuningCache::default();
    let mut profile = profile(&cache, 4);
    let mut runtime = Runtime::default();
    let mut timer = Timer::default();
    run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(1, 1),
        TuningLevel::Plans,
        &mut timer,
    )
    .unwrap();
    runtime.omitted.push(Choice::Small);
    let input = args(13, 7);
    let predicted = run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &input,
        TuningLevel::Heuristic,
        &mut timer,
    )
    .unwrap();
    assert_eq!(predicted.parameters, Choice::Small);
    assert_eq!(predicted.provenance, ProfileProvenance::Prediction { measured_at: 1 });
    let before = timer.calls;
    let searched = run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &input,
        TuningLevel::Plans,
        &mut timer,
    )
    .unwrap();
    assert_eq!(searched.parameters, predicted.parameters);
    assert_eq!(
        searched.provenance,
        ProfileProvenance::Measured {
            searched_level: TuningLevel::Plans,
        }
    );
    let observation = profile.observation(13).unwrap();
    assert_eq!(observation.ranked.len(), 3);
    for choice in [Choice::Ordinary, Choice::Small, Choice::Large] {
        assert!(observation.ranked.iter().any(|rank| rank.parameters == choice));
    }
    assert_eq!(timer.calls - before, 3 * 4);
    assert_eq!(runtime.output, 20);
}

#[test]
fn profile_search_adds_only_the_first_eligible_bounded_prediction() {
    for (limit, rejected, admitted) in [
        (4, vec![], Some(Choice::Small)),
        (4, vec![Choice::Small], Some(Choice::Large)),
        (1, vec![Choice::Small], None),
    ] {
        let mut cache = TuningCache::default();
        let mut profile = profile(&cache, limit);
        let mut runtime = Runtime::default();
        let mut timer = Timer::default();
        run(
            &mut cache,
            &mut runtime,
            &mut profile,
            &args(16, 1),
            TuningLevel::Parameters,
            &mut timer,
        )
        .unwrap();
        runtime.singleton = true;
        runtime.rejected = rejected;
        runtime.preparations.clear();
        runtime.runs.clear();
        timer.measured.clear();
        let before = timer.calls;
        let outcome = run(
            &mut cache,
            &mut runtime,
            &mut profile,
            &args(129, 5),
            TuningLevel::Plans,
            &mut timer,
        )
        .unwrap();
        assert_eq!(runtime.output, 134);
        assert_eq!(runtime.live.get(), 0);
        assert!(!runtime.preparations.iter().any(|(choice, _)| *choice == Choice::Detail));
        assert!(
            runtime
                .runs
                .iter()
                .all(|(choice, rows, input)| { !runtime.rejected.contains(choice) && *rows == 129 && *input == 5 })
        );
        if let Some(admitted) = admitted {
            let observation = profile.observation(129).unwrap();
            assert_eq!(observation.ranked.len(), 2);
            assert!(observation.ranked.iter().any(|rank| rank.parameters == admitted));
            assert!(
                observation
                    .ranked
                    .iter()
                    .any(|rank| rank.parameters == Choice::Ordinary)
            );
            assert!(
                timer
                    .measured
                    .iter()
                    .all(|choice| *choice == admitted || *choice == Choice::Ordinary)
            );
        } else {
            assert_eq!(outcome.provenance, ProfileProvenance::Heuristic);
            assert!(profile.observation(129).is_none());
            assert_eq!(timer.calls, before);
            assert_eq!(runtime.preparations, [(Choice::Small, 129), (Choice::Ordinary, 129)]);
        }
    }
}

#[test]
fn an_enumerated_prediction_does_not_admit_another_recipe() {
    let mut cache = TuningCache::default();
    let mut profile = profile(&cache, 4);
    let mut runtime = Runtime::default();
    let mut timer = Timer::default();
    run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(16, 1),
        TuningLevel::Parameters,
        &mut timer,
    )
    .unwrap();
    runtime.preparations.clear();
    let outcome = run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(129, 2),
        TuningLevel::Plans,
        &mut timer,
    )
    .unwrap();
    assert_eq!(outcome.parameters, Choice::Large);
    assert_eq!(profile.observation(129).unwrap().ranked.len(), 3);
    assert!(!runtime.preparations.iter().any(|(choice, _)| *choice == Choice::Detail));
}

#[test]
fn inherited_preparation_errors_propagate_and_final_rejection_falls_back() {
    let mut cache = TuningCache::default();
    let mut profile = profile(&cache, 4);
    let mut runtime = Runtime::default();
    let mut timer = Timer::default();
    run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(64, 1),
        TuningLevel::Parameters,
        &mut timer,
    )
    .unwrap();
    let anchor = profile.observation(64).unwrap().clone();
    runtime.fail_preparation = Some(Choice::Detail);
    let before = timer.calls;
    let error = run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(129, 2),
        TuningLevel::Plans,
        &mut timer,
    )
    .unwrap_err();
    assert_eq!(error.to_string(), "test preparation failed");
    assert_eq!(timer.calls, before);
    assert!(cache.get(&(4096, 129)).is_none());
    assert!(profile.observation(129).is_none());
    assert_eq!(profile.observation(64), Some(&anchor));
    assert_eq!(runtime.live.get(), 0);

    runtime.fail_preparation = None;
    timer.measured.clear();
    timer.reject_after_samples = Some(Choice::Detail);
    let outcome = run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(129, 3),
        TuningLevel::Plans,
        &mut timer,
    )
    .unwrap();
    assert_eq!(outcome.parameters, Choice::Large);
    assert_eq!(runtime.runs.last(), Some(&(Choice::Large, 129, 3)));
    let observation = profile.observation(129).unwrap();
    assert_eq!(observation.ranked[0].parameters, Choice::Detail);
    assert_eq!(observation.selected, Choice::Large);
    assert_eq!(cache.get(&(4096, 129)).unwrap().parameters, Choice::Large);
    assert_eq!(runtime.live.get(), 0);
}

#[test]
fn retiring_sparse_observations_preserves_exact_winners_and_search_effort() -> Result<()> {
    let mut cache = TuningCache::default();
    let mut profile = profile(&cache, 4);
    let mut runtime = Runtime::default();
    let mut timer = Timer::default();
    for extent in [16, 64] {
        run(
            &mut cache,
            &mut runtime,
            &mut profile,
            &args(extent, 1),
            TuningLevel::Parameters,
            &mut timer,
        )?;
    }
    profile.retain_observations(|sample| sample.extent == 16);
    assert_eq!(profile.len(), 1);
    assert_eq!(cache.get(&(4096, 64)).unwrap().searched_level, TuningLevel::Parameters);
    let calls = timer.calls;
    let exact = run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(64, 2),
        TuningLevel::Heuristic,
        &mut timer,
    )?;
    assert_eq!(
        exact.provenance,
        ProfileProvenance::ExactCache {
            searched_level: TuningLevel::Parameters
        }
    );
    let predicted = run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(65, 3),
        TuningLevel::Heuristic,
        &mut timer,
    )?;
    assert_eq!(predicted.provenance, ProfileProvenance::Prediction { measured_at: 16 });
    assert_eq!(timer.calls, calls);
    assert_eq!(profile.len(), 1);
    assert!(cache.get(&(4096, 65)).is_none());
    let measured = run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(64, 4),
        TuningLevel::Plans,
        &mut timer,
    )?;
    assert_eq!(
        measured.provenance,
        ProfileProvenance::Measured {
            searched_level: TuningLevel::Plans
        }
    );
    assert_eq!(profile.observation(64).unwrap().searched_level, TuningLevel::Plans);
    assert_eq!(cache.get(&(4096, 64)).unwrap().searched_level, TuningLevel::Parameters);
    assert_eq!(runtime.output, 68);
    Ok(())
}

#[test]
fn ordinary_observed_execution_reports_actual_effort_without_creating_a_profile() -> Result<()> {
    let mut cache = TuningCache::<Choice>::default();
    let mut runtime = Runtime::default();
    let mut timer = Timer::default();
    // This fixture has no external resources; preparation snapshots its current
    // scalar input so exact reuse must still execute the latest invocation.
    let measured = unsafe {
        cache.execute_observed(
            &mut runtime,
            &args(16, 10),
            TuningOptions::new(TuningLevel::Plans),
            &mut timer,
        )?
    };
    assert_eq!(
        measured.provenance,
        ProfileProvenance::Measured {
            searched_level: TuningLevel::Plans
        }
    );
    assert!(timer.calls > 0);
    let timings = timer.calls;
    let cached = unsafe {
        cache.execute_observed(
            &mut runtime,
            &args(16, 70),
            TuningOptions::new(TuningLevel::Heuristic),
            &mut timer,
        )?
    };
    assert_eq!(
        cached.provenance,
        ProfileProvenance::ExactCache {
            searched_level: TuningLevel::Plans
        }
    );
    assert_eq!(runtime.output, 86);
    assert_eq!(timer.calls, timings);
    let unavailable = unsafe {
        cache.execute_observed(
            &mut runtime,
            &args(17, 4),
            TuningOptions::new(TuningLevel::Parameters),
            &mut NoMeasurement,
        )?
    };
    assert_eq!(unavailable.provenance, ProfileProvenance::Heuristic);
    runtime.singleton = true;
    let singleton = unsafe {
        cache.execute_observed(
            &mut runtime,
            &args(18, 5),
            TuningOptions::new(TuningLevel::Parameters),
            &mut timer,
        )?
    };
    assert_eq!(singleton.provenance, ProfileProvenance::Heuristic);
    assert_eq!(timer.calls, timings);
    Ok(())
}

#[test]
fn root_token_profiles_bracket_root_anchors_and_prepare_actual_scaled_rows() -> Result<()> {
    let mut cache = TuningCache::<Choice>::default();
    let mut runtime = Runtime::default();
    let mut timer = Timer::default();
    // The owner explicitly declares M = 2 * tokens. The family fixed identity
    // retains that scale; these points are not inferred by matching extents.
    let fixed = (4096u32, 2u64, "prefill");
    let mut profile = cache.axis_profile(fixed, "tokens", 1..=512, 4)?;
    for tokens in [32, 512] {
        let invocation = args(2 * tokens, 9);
        let point = ProfilePoint {
            fixed,
            axis: "tokens",
            extent: tokens,
        };
        let selected = unsafe {
            cache.execute_profiled(
                &mut runtime,
                &invocation,
                &mut profile,
                &point,
                TuningOptions::new(TuningLevel::Parameters),
                &mut timer,
            )?
        };
        assert_eq!(
            selected.provenance,
            ProfileProvenance::Measured {
                searched_level: TuningLevel::Parameters
            }
        );
    }
    assert_eq!(
        profile.observations().map(|sample| sample.extent).collect::<Vec<_>>(),
        [32, 512]
    );
    assert!(profile.observation(64).is_none());
    assert!(profile.observation(1024).is_none());
    let timings = timer.calls;
    let invocation = args(200, 71);
    let point = ProfilePoint {
        fixed,
        axis: "tokens",
        extent: 100,
    };
    let selected = unsafe {
        cache.execute_profiled(
            &mut runtime,
            &invocation,
            &mut profile,
            &point,
            TuningOptions::new(TuningLevel::Heuristic),
            &mut timer,
        )?
    };
    assert_eq!(selected.provenance, ProfileProvenance::Prediction { measured_at: 32 });
    assert_eq!(runtime.output, 271);
    assert_eq!(runtime.runs.last().unwrap().1, 200);
    assert_eq!(timer.calls, timings);
    assert!(profile.observation(100).is_none());
    assert!(cache.get(&(4096, 200)).is_none());

    // A separate phase has no neighboring observations. Compatible exact caches
    // remain shared, but a prediction never populated this unsampled key.
    let other_fixed = (4096u32, 2u64, "decode");
    let mut other = cache.axis_profile(other_fixed, "tokens", 1..=512, 4)?;
    let other_point = ProfilePoint {
        fixed: other_fixed,
        axis: "tokens",
        extent: 100,
    };
    let other_selection = unsafe {
        cache.execute_profiled(
            &mut runtime,
            &invocation,
            &mut other,
            &other_point,
            TuningOptions::new(TuningLevel::Heuristic),
            &mut timer,
        )?
    };
    assert_eq!(other_selection.provenance, ProfileProvenance::Heuristic);
    assert!(other.is_empty());
    let promoted = unsafe {
        cache.execute_profiled(
            &mut runtime,
            &invocation,
            &mut profile,
            &point,
            TuningOptions::new(TuningLevel::Parameters),
            &mut timer,
        )?
    };
    assert_eq!(
        promoted.provenance,
        ProfileProvenance::Measured {
            searched_level: TuningLevel::Parameters
        }
    );
    assert_eq!(profile.observation(100).unwrap().extent, 100);
    assert!(other.is_empty());
    assert!(timer.calls > timings);
    Ok(())
}

#[test]
fn sparse_predictions_preserve_provenance_and_real_search_promotes_a_miss() {
    let mut cache = TuningCache::default();
    let mut profile = profile(&cache, 4);
    let mut runtime = Runtime::default();
    let mut timer = Timer::default();
    for rows in [1, 16, 64, 2048] {
        let outcome = run(
            &mut cache,
            &mut runtime,
            &mut profile,
            &args(rows, 100),
            TuningLevel::Parameters,
            &mut timer,
        )
        .unwrap();
        assert_eq!(
            outcome.provenance,
            ProfileProvenance::Measured {
                searched_level: TuningLevel::Parameters
            }
        );
        let observed = profile.observation(rows).unwrap();
        assert_eq!((observed.version, observed.extent), (PROFILE_OBSERVATION_VERSION, rows));
        assert_eq!(observed.ranked.len(), 4);
        assert_eq!(observed.selected, outcome.parameters);
        assert!(
            observed
                .ranked
                .windows(2)
                .all(|pair| pair[0].median_ms <= pair[1].median_ms)
        );
    }
    assert_eq!(profile.len(), 4);
    assert_eq!(
        profile.observations().map(|sample| sample.extent).collect::<Vec<_>>(),
        [1, 16, 64, 2048]
    );

    // An earlier ordinary call may have populated a Heuristic record. It must
    // not suppress the explicitly requested prediction at an unseen extent.
    unsafe {
        cache.execute(
            &mut runtime,
            &args(33, 200),
            TuningOptions::new(TuningLevel::Heuristic),
            &mut NoMeasurement,
        )
    }
    .unwrap();
    let before = timer.calls;
    let predicted = run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(33, 300),
        TuningLevel::Heuristic,
        &mut timer,
    )
    .unwrap();
    assert_eq!(predicted.parameters, Choice::Small);
    assert_eq!(predicted.provenance, ProfileProvenance::Prediction { measured_at: 16 });
    assert_eq!(runtime.output, 333);
    assert_eq!(timer.calls, before);
    assert_eq!(profile.len(), 4);
    assert!(profile.observation(33).is_none());
    assert_eq!(cache.get(&(4096, 33)).unwrap().parameters, Choice::Ordinary);
    assert_eq!(cache.get(&(4096, 33)).unwrap().searched_level, TuningLevel::Heuristic);

    // The nearest anchor is deliberately wrong here. Actual full search must
    // expose that miss and turn only this measured extent into an observation.
    let measured = run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(33, 400),
        TuningLevel::Parameters,
        &mut timer,
    )
    .unwrap();
    assert_eq!(measured.parameters, Choice::Large);
    assert_eq!(
        measured.provenance,
        ProfileProvenance::Measured {
            searched_level: TuningLevel::Parameters
        }
    );
    assert_eq!(profile.len(), 5);
    assert_eq!(profile.observation(33).unwrap().selected, Choice::Large);
    let before = timer.calls;
    let reused = run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(33, 500),
        TuningLevel::Heuristic,
        &mut timer,
    )
    .unwrap();
    assert_eq!(
        reused.provenance,
        ProfileProvenance::ExactCache {
            searched_level: TuningLevel::Parameters
        }
    );
    assert_eq!(reused.parameters, Choice::Large);
    assert_eq!(runtime.output, 533);
    assert_eq!(timer.calls, before);
}

#[test]
fn bounded_bracketing_revalidates_recipes_and_retains_the_ordinary_fallback() {
    let mut cache = TuningCache::default();
    let mut profile = profile(&cache, 2);
    let mut runtime = Runtime::default();
    let mut timer = Timer::default();
    for rows in [8, 64] {
        run(
            &mut cache,
            &mut runtime,
            &mut profile,
            &args(rows, 1),
            TuningLevel::Parameters,
            &mut timer,
        )
        .unwrap();
    }
    runtime.preparations.clear();
    runtime.rejected = vec![Choice::Small];
    let predicted = run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(36, 2),
        TuningLevel::Heuristic,
        &mut timer,
    )
    .unwrap();
    assert_eq!(runtime.preparations, [(Choice::Small, 36), (Choice::Detail, 36)]);
    assert_eq!(predicted.parameters, Choice::Detail);
    assert_eq!(predicted.provenance, ProfileProvenance::Prediction { measured_at: 64 });
    assert_eq!(profile.len(), 2);
    assert!(cache.get(&(4096, 36)).is_none());

    runtime.preparations.clear();
    runtime.rejected.push(Choice::Detail);
    let fallback = run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(36, 3),
        TuningLevel::Heuristic,
        &mut timer,
    )
    .unwrap();
    assert_eq!(fallback.parameters, Choice::Ordinary);
    assert_eq!(fallback.provenance, ProfileProvenance::Heuristic);
    assert_eq!(
        runtime.preparations,
        [(Choice::Small, 36), (Choice::Detail, 36), (Choice::Ordinary, 36)]
    );
    assert_eq!(runtime.output, 39);
    assert_eq!(profile.len(), 2);
}

#[test]
fn explicit_search_fills_missing_observations_without_clearing_exact_winners() {
    let mut cache = TuningCache::default();
    let mut runtime = Runtime::default();
    let mut timer = Timer::default();
    let input = args(64, 1);
    unsafe {
        cache.execute(
            &mut runtime,
            &input,
            TuningOptions::new(TuningLevel::Parameters),
            &mut timer,
        )
    }
    .unwrap();
    let mut profile = profile(&cache, 4);
    let before = timer.calls;
    let no_search = run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &input,
        TuningLevel::Heuristic,
        &mut timer,
    )
    .unwrap();
    assert_eq!(
        no_search.provenance,
        ProfileProvenance::ExactCache {
            searched_level: TuningLevel::Parameters
        }
    );
    assert!(profile.is_empty());
    assert_eq!(timer.calls, before);
    let fill = run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &input,
        TuningLevel::Parameters,
        &mut timer,
    )
    .unwrap();
    assert_eq!(
        fill.provenance,
        ProfileProvenance::Measured {
            searched_level: TuningLevel::Parameters
        }
    );
    assert!(timer.calls > before);
    assert_eq!(profile.len(), 1);
    let before = timer.calls;
    let cached = run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &input,
        TuningLevel::Parameters,
        &mut timer,
    )
    .unwrap();
    assert_eq!(
        cached.provenance,
        ProfileProvenance::ExactCache {
            searched_level: TuningLevel::Parameters
        }
    );
    assert_eq!(timer.calls, before);
}

#[test]
fn shallower_observation_preserves_the_deeper_exact_record() {
    let mut cache = TuningCache::default();
    let mut runtime = Runtime::default();
    let mut timer = Timer::default();
    let input = args(64, 1);
    unsafe {
        cache.execute(
            &mut runtime,
            &input,
            TuningOptions::new(TuningLevel::Parameters),
            &mut timer,
        )
    }
    .unwrap();
    assert_eq!(cache.get(&(4096, 64)).unwrap().parameters, Choice::Detail);
    let mut profile = profile(&cache, 4);
    timer.favor_large = true;
    let selected = run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &input,
        TuningLevel::Plans,
        &mut timer,
    )
    .unwrap();
    assert_eq!(selected.parameters, Choice::Large);
    assert_eq!(
        selected.provenance,
        ProfileProvenance::Measured {
            searched_level: TuningLevel::Plans,
        }
    );
    let observation = profile.observation(64).unwrap();
    assert_eq!(observation.selected, Choice::Large);
    assert_eq!(observation.searched_level, TuningLevel::Plans);
    let retained = cache.get(&(4096, 64)).unwrap();
    assert_eq!(retained.searched_level, TuningLevel::Parameters);
    assert_eq!(retained.parameters, Choice::Detail);
}

#[test]
fn shallower_search_after_clear_preserves_deeper_profile_observation() {
    let mut cache = TuningCache::default();
    let mut profile = profile(&cache, 4);
    let mut runtime = Runtime::default();
    let mut timer = Timer::default();
    run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(64, 1),
        TuningLevel::Parameters,
        &mut timer,
    )
    .unwrap();
    let deeper = profile.observation(64).unwrap().clone();
    assert_eq!(deeper.selected, Choice::Detail);
    assert_eq!(deeper.ranked[0].parameters, Choice::Detail);

    cache.clear();
    timer.favor_large = true;
    let selected = run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(64, 2),
        TuningLevel::Plans,
        &mut timer,
    )
    .unwrap();
    assert_eq!(selected.parameters, Choice::Large);
    assert_eq!(
        selected.provenance,
        ProfileProvenance::Measured {
            searched_level: TuningLevel::Plans,
        }
    );
    assert_eq!(cache.get(&(4096, 64)).unwrap().searched_level, TuningLevel::Plans);
    assert_eq!(cache.get(&(4096, 64)).unwrap().parameters, Choice::Large);
    assert_eq!(profile.observation(64).unwrap().searched_level, TuningLevel::Parameters);
    assert_eq!(profile.observation(64).unwrap(), &deeper);

    let before = timer.calls;
    let predicted = run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(65, 3),
        TuningLevel::Heuristic,
        &mut timer,
    )
    .unwrap();
    assert_eq!(predicted.parameters, Choice::Detail);
    assert_eq!(predicted.provenance, ProfileProvenance::Prediction { measured_at: 64 });
    assert_eq!(runtime.output, 68);
    assert_eq!(timer.calls, before);
    assert_eq!(profile.len(), 1);
    assert!(cache.get(&(4096, 65)).is_none());
}

#[test]
fn inherited_deeper_recipe_does_not_promote_the_requested_effort() {
    let mut cache = TuningCache::default();
    let mut profile = profile(&cache, 4);
    let mut runtime = Runtime::default();
    let mut timer = Timer::default();
    run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(64, 1),
        TuningLevel::Parameters,
        &mut timer,
    )
    .unwrap();
    assert_eq!(profile.observation(64).unwrap().selected, Choice::Detail);
    runtime.preparations.clear();
    let outcome = run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(129, 2),
        TuningLevel::Plans,
        &mut timer,
    )
    .unwrap();
    assert_eq!(outcome.parameters, Choice::Detail);
    assert_eq!(
        outcome.provenance,
        ProfileProvenance::Measured {
            searched_level: TuningLevel::Plans
        }
    );
    assert!(runtime.preparations.iter().all(|(_, rows)| *rows == 129));
    let observation = profile.observation(129).unwrap();
    assert_eq!(observation.ranked.len(), 4);
    assert_eq!(observation.searched_level, TuningLevel::Plans);
    assert_eq!(cache.get(&(4096, 129)).unwrap().searched_level, TuningLevel::Plans);
    assert_eq!(runtime.output, 131);
    let before = timer.calls;
    let promoted = run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(129, 3),
        TuningLevel::Parameters,
        &mut timer,
    )
    .unwrap();
    assert_eq!(
        promoted.provenance,
        ProfileProvenance::Measured {
            searched_level: TuningLevel::Parameters,
        }
    );
    assert!(timer.calls > before);
}

#[cfg(feature = "fastrace")]
#[test]
fn singleton_profile_reuses_exact_search_without_an_observation() -> Result<()> {
    let mut cache = TuningCache::default();
    let mut profile = profile(&cache, 4);
    let mut runtime = Runtime {
        singleton: true,
        ..Runtime::default()
    };
    let mut timer = Timer::default();
    let before = clumsy_kernels::profiling::discovery_counters();
    let first = run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(16, 1),
        TuningLevel::Parameters,
        &mut timer,
    )?;
    let first_output = runtime.output;
    let second = run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(16, 7),
        TuningLevel::Parameters,
        &mut timer,
    )?;
    let after = clumsy_kernels::profiling::discovery_counters();
    assert_eq!(
        after.tuning_candidates - before.tuning_candidates,
        1,
        "the repeated singleton must reuse its exact search"
    );
    assert_eq!(after.tuning_measurements - before.tuning_measurements, 0);
    assert_eq!(timer.calls, 0);
    assert_eq!((first_output, runtime.output), (17, 23));
    assert_eq!(runtime.preparations, [(Choice::Ordinary, 16), (Choice::Ordinary, 16)]);
    assert_eq!(runtime.runs, [(Choice::Ordinary, 16, 1), (Choice::Ordinary, 16, 7)]);
    assert_eq!(runtime.live.get(), 0);
    assert!(profile.is_empty());
    let retained = cache.get(&(4096, 16)).unwrap();
    assert_eq!(retained.parameters, Choice::Ordinary);
    assert_eq!(retained.searched_level, TuningLevel::Parameters);
    assert_eq!(first.parameters, Choice::Ordinary);
    assert_eq!(first.provenance, ProfileProvenance::Heuristic);
    assert_eq!(second.parameters, Choice::Ordinary);
    assert_eq!(
        second.provenance,
        ProfileProvenance::ExactCache {
            searched_level: TuningLevel::Parameters,
        }
    );
    Ok(())
}

#[test]
fn unavailable_timing_singletons_and_failures_do_not_claim_observations() {
    let mut cache = TuningCache::default();
    let mut profile = profile(&cache, 4);
    let mut runtime = Runtime::default();
    let no_timer = run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(8, 1),
        TuningLevel::Parameters,
        &mut NoMeasurement,
    )
    .unwrap();
    assert_eq!(no_timer.provenance, ProfileProvenance::Heuristic);
    assert!(profile.is_empty());
    runtime.singleton = true;
    let mut timer = Timer::default();
    let single = run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(16, 1),
        TuningLevel::Parameters,
        &mut timer,
    )
    .unwrap();
    assert_eq!(single.provenance, ProfileProvenance::Heuristic);
    assert_eq!(timer.calls, 0);
    assert!(profile.is_empty());
    runtime.singleton = false;
    timer.fail = true;
    assert!(
        run(
            &mut cache,
            &mut runtime,
            &mut profile,
            &args(32, 1),
            TuningLevel::Parameters,
            &mut timer
        )
        .is_err()
    );
    assert!(profile.is_empty());
    assert!(cache.get(&(4096, 32)).is_none());
    timer.fail = false;
    run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(64, 1),
        TuningLevel::Parameters,
        &mut timer,
    )
    .unwrap();
    let frozen = run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(65, 2),
        TuningLevel::Parameters,
        &mut NoMeasurement,
    )
    .unwrap();
    assert_eq!(frozen.provenance, ProfileProvenance::Prediction { measured_at: 64 });
    assert_eq!(profile.len(), 1);
    assert!(cache.get(&(4096, 65)).is_none());
}

#[test]
fn singleton_profile_still_searches_deeper_effort() -> Result<()> {
    let mut cache = TuningCache::default();
    let mut profile = profile(&cache, 4);
    let mut runtime = Runtime {
        singleton: true,
        ..Runtime::default()
    };
    let mut timer = Timer::default();
    let single = run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(64, 1),
        TuningLevel::Plans,
        &mut timer,
    )?;
    assert_eq!(single.provenance, ProfileProvenance::Heuristic);
    assert_eq!(timer.calls, 0);
    assert!(profile.is_empty());
    assert_eq!(cache.get(&(4096, 64)).unwrap().searched_level, TuningLevel::Plans);

    runtime.singleton = false;
    let upgraded = run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(64, 7),
        TuningLevel::Parameters,
        &mut timer,
    )?;
    assert_eq!(upgraded.parameters, Choice::Detail);
    assert_eq!(
        upgraded.provenance,
        ProfileProvenance::Measured {
            searched_level: TuningLevel::Parameters,
        }
    );
    assert!(timer.calls > 0);
    assert_eq!(profile.observation(64).unwrap().ranked.len(), 4);
    assert_eq!(cache.get(&(4096, 64)).unwrap().searched_level, TuningLevel::Parameters);
    assert_eq!(runtime.runs.last(), Some(&(Choice::Detail, 64, 7)));
    assert_eq!(runtime.output, 71);
    assert_eq!(runtime.live.get(), 0);
    Ok(())
}

#[test]
fn singleton_profile_compares_a_new_different_prediction() -> Result<()> {
    let mut cache = TuningCache::default();
    let mut profile = profile(&cache, 4);
    let mut runtime = Runtime {
        singleton: true,
        ..Runtime::default()
    };
    let mut timer = Timer::default();
    let single = run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(16, 1),
        TuningLevel::Parameters,
        &mut timer,
    )?;
    assert_eq!(single.provenance, ProfileProvenance::Heuristic);
    assert_eq!(timer.calls, 0);
    assert!(profile.is_empty());

    runtime.singleton = false;
    run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(64, 2),
        TuningLevel::Parameters,
        &mut timer,
    )?;
    assert_eq!(profile.observation(64).unwrap().selected, Choice::Detail);
    runtime.singleton = true;
    runtime.preparations.clear();
    runtime.runs.clear();
    timer.measured.clear();
    let before = timer.calls;
    let compared = run(
        &mut cache,
        &mut runtime,
        &mut profile,
        &args(16, 7),
        TuningLevel::Parameters,
        &mut timer,
    )?;
    assert_eq!(compared.parameters, Choice::Detail);
    assert_eq!(
        compared.provenance,
        ProfileProvenance::Measured {
            searched_level: TuningLevel::Parameters,
        }
    );
    assert!(timer.calls > before);
    let observation = profile.observation(16).unwrap();
    assert_eq!(observation.ranked.len(), 2);
    assert!(
        observation
            .ranked
            .iter()
            .any(|rank| rank.parameters == Choice::Ordinary)
    );
    assert!(observation.ranked.iter().any(|rank| rank.parameters == Choice::Detail));
    assert!(
        timer
            .measured
            .iter()
            .all(|choice| matches!(choice, Choice::Ordinary | Choice::Detail))
    );
    assert!(runtime.preparations.iter().all(|(_, rows)| *rows == 16));
    assert_eq!(runtime.runs.last(), Some(&(Choice::Detail, 16, 7)));
    assert_eq!(runtime.output, 23);
    assert_eq!(runtime.live.get(), 0);
    Ok(())
}

#[test]
fn signatures_domains_and_bucket_ownership_reject_before_execution() {
    let mut cache = TuningCache::default();
    assert!(
        cache
            .axis_profile(4096, Axis::Rows, core::ops::RangeInclusive::new(9, 8), 4)
            .is_err()
    );
    assert!(cache.axis_profile(4096, Axis::Rows, 1..=8, 0).is_err());
    assert!(cache.axis_profile(4096, Axis::Rows, 1..=8, 17).is_err());
    let mut profile = profile(&cache, 4);
    let mut runtime = Runtime::default();
    let input = args(8, 1);
    let incompatible = [
        Args {
            fixed: 2048,
            ..args(8, 1)
        },
        Args {
            axis: Axis::Batch,
            ..args(8, 1)
        },
        args(0, 1),
        args(2049, 1),
    ];
    for input in incompatible {
        assert!(
            run(
                &mut cache,
                &mut runtime,
                &mut profile,
                &input,
                TuningLevel::Parameters,
                &mut Timer::default()
            )
            .is_err()
        );
    }
    let mut other = TuningCache::default();
    assert!(
        run(
            &mut other,
            &mut runtime,
            &mut profile,
            &input,
            TuningLevel::Parameters,
            &mut Timer::default()
        )
        .is_err()
    );
    assert!(runtime.preparations.is_empty());
    assert!(runtime.runs.is_empty());
    assert!(cache.is_empty());
    assert!(profile.is_empty());
}

#[test]
fn profiles_share_compatible_retained_buckets_and_survive_exact_cache_clear() {
    fn module(backend: &'static str, name: &'static str, code: &[u8]) -> ModuleTuning {
        ModuleTuning::for_namespace(TuningNamespace::new(
            BackendKey::new(backend),
            name,
            b"host-profile-v1",
            code,
        ))
    }
    let first = module("profile-host", "shared", b"code-1").cache::<Choice>();
    let second = module("profile-host", "shared", b"code-1").cache::<Choice>();
    let mut profile = profile(&first.borrow(), 4);
    let mut runtime = Runtime::default();
    let mut timer = Timer::default();
    run(
        &mut first.borrow_mut(),
        &mut runtime,
        &mut profile,
        &args(8, 1),
        TuningLevel::Parameters,
        &mut timer,
    )
    .unwrap();
    first.borrow_mut().clear();
    let predicted = run(
        &mut second.borrow_mut(),
        &mut runtime,
        &mut profile,
        &args(9, 2),
        TuningLevel::Heuristic,
        &mut timer,
    )
    .unwrap();
    assert_eq!(predicted.provenance, ProfileProvenance::Prediction { measured_at: 8 });
    assert_eq!(runtime.output, 11);
    for changed in [
        module("other-profile-host", "shared", b"code-1"),
        module("profile-host", "other", b"code-1"),
        module("profile-host", "shared", b"code-2"),
        ModuleTuning::for_namespace(TuningNamespace::new(
            BackendKey::new("profile-host"),
            "shared",
            b"host-profile-v2",
            b"code-1",
        )),
    ] {
        assert!(
            run(
                &mut changed.cache::<Choice>().borrow_mut(),
                &mut runtime,
                &mut profile,
                &args(10, 3),
                TuningLevel::Heuristic,
                &mut timer
            )
            .is_err()
        );
    }
}
