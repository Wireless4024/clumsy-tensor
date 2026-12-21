//! Typed operation selection with backend-owned measurement and compatibility.
//! Compatible execution owners share configuration records, never invocation
//! pointers, driver handles or scratch. Each invocation is prepared afresh.
mod disk;
#[cfg(any(feature = "cuda", feature = "hip"))]
mod native;
pub mod profile;
mod retention;
use anyhow::{
    Result,
    ensure,
};
use core::fmt::{
    Debug,
    Write as _,
};
use disk::DiskCache;
#[cfg(any(feature = "cuda", feature = "hip"))]
pub(crate) use native::ImageFingerprint;
#[cfg(any(feature = "cuda", feature = "hip"))]
pub use native::NativeMeasurement;
pub use retention::{
    CacheLimits,
    CacheStats,
    NamespaceStats,
};
use retention::{
    Cached,
    Families,
};
use serde::{
    Deserialize,
    Serialize,
    de::DeserializeOwned,
};
use std::{
    boxed::Box,
    cell::{
        OnceCell,
        RefCell,
    },
    collections::HashMap,
    hash::{
        BuildHasher,
        Hash,
        RandomState,
    },
    rc::Rc,
    string::String,
    vec::Vec,
};

use crate::{
    BackendKey,
    TuningLevel,
};

#[cfg(any(feature = "cuda", feature = "hip"))]
pub(crate) fn alignment_class(address: usize) -> u8 {
    (address & 15) as u8
}

/// Stable identity supplied by the execution backend. Compatibility describes
/// every device/policy fact needed to reuse a configuration. Executable identity
/// covers all participating code and its ABI; runtime catalogue indices and
/// allocation addresses are unsuitable. The logical module/variant name stays
/// separate even when two names use the same executable. Identity bytes are
/// opaque to the tuner and must use a deterministic, versioned encoding.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct TuningNamespace {
    backend: BackendKey,
    module: &'static str,
    compatibility: Box<[u8]>,
    executable: Box<[u8]>,
}
impl TuningNamespace {
    /// Copy backend-owned identities once at enrollment, not on each dispatch.
    pub fn new(backend: BackendKey, module: &'static str, compatibility: &[u8], executable: &[u8]) -> Self {
        Self {
            backend,
            module,
            compatibility: compatibility.into(),
            executable: executable.into(),
        }
    }
}

/// Typed access to this thread's winners in one compatibility/executable
/// namespace. Live buckets and profiles preserve shared identity. Unused
/// namespaces are retained within this thread's configurable idle budget.
#[derive(Clone)]
pub struct ModuleTuning(Rc<Families>);
impl ModuleTuning {
    /// Enroll a logical namespace without opening a device. The first enrollment
    /// observes the optional disk-cache environment setting for this namespace.
    /// Retain the returned typed family bucket across enabled invocations.
    pub fn for_namespace(namespace: TuningNamespace) -> Self {
        crate::profiling::tuning_module_looked_up();
        retention::module(namespace)
    }
    /// Erase whole family buckets, not individual keys or parameters. Release
    /// the TLS borrow before returning the typed bucket to the operation.
    pub fn cache<I: AutotunableImpl + 'static>(&self) -> Rc<RefCell<TuningCache<I>>>
    where
        I::Key: 'static,
    {
        crate::profiling::tuning_family_looked_up();
        self.0.cache::<I>()
    }
}

/// The reusable result for one exact operation signature, not an invocation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct TuningRecord<I> {
    pub searched_level: TuningLevel,
    pub parameters: I,
}

/// No candidate in this family can serve the requested invocation. A caller
/// with another execution path may retain that fallback; preparation and
/// execution failures are separate errors and must still propagate.
#[derive(Debug)]
pub struct NoApplicableCandidate;

impl core::fmt::Display for NoApplicableCandidate {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("no applicable autotuning candidate")
    }
}

impl core::error::Error for NoApplicableCandidate {}

/// One candidate configuration in an operation family. Implementations of this
/// trait own eligibility, scratch initialization and complete execution; the
/// shared tuner owns measurements and selection. Runtime borrows never enter
/// the cache. Key each exact shape, layout and dtype not fixed by the family,
/// including alignment when relevant; do not key by buffer identity or effort.
pub trait AutotunableImpl: Clone + Eq + Debug + Serialize + DeserializeOwned {
    /// Stable family name and version. Bump when host selection policy or parameter semantics change.
    const CACHE_FAMILY: &'static str;
    type Key: Hash + Eq + Debug + Serialize + DeserializeOwned;
    type Args;
    type Runtime<'a>;
    type Prepared;
    /// Additional owned key storage for retention estimates. This cold reporting
    /// hook excludes the inline key itself. The default counts no generic heap
    /// payload; families with owned strings/vectors should report their capacity.
    fn key_heap_bytes(_key: &Self::Key) -> usize {
        0
    }
    /// Additional owned recipe storage, excluding the inline value. Used only
    /// by explicit retention reports, never by selection or measurement.
    fn heap_bytes(&self) -> usize {
        0
    }
    fn key(args: &Self::Args) -> Self::Key;
    /// Prepare the first eligible ordinary heuristic without constructing keys,
    /// tuning candidate vectors, cache namespaces or measurement state. This
    /// path owns any fallback order and returns an applicable prepared choice;
    /// errors are real preparation failures or absence of an eligible choice.
    fn heuristic(runtime: &mut Self::Runtime<'_>, args: &Self::Args) -> Result<(Self, Self::Prepared)>;
    /// Distinct configurations for this level, in preference order when not timing.
    /// Leave out a configuration that does not apply; an error means the
    /// invocation itself could not be enumerated and ends the search.
    fn candidates(runtime: &Self::Runtime<'_>, args: &Self::Args, level: TuningLevel) -> Result<Vec<Self>>;
    /// None rejects an inapplicable candidate before any launch. Errors are real
    /// preparation failures, not permission to probe an invalid kernel.
    fn prepare(&self, runtime: &mut Self::Runtime<'_>, args: &Self::Args) -> Result<Option<Self::Prepared>>;
    /// Execute the whole operation, including resets/reductions. Every repeated
    /// call must compute the same logical invocation, restoring or isolating
    /// mutable state rather than accumulating benchmark side effects.
    /// # Safety
    /// The invocation satisfies the family's pointer, extent, aliasing and
    /// lifetime contract. Keep all input/output guards through enqueue, and
    /// owners through completion or an ordered free. Self and runtime are the
    /// same configuration and execution owner used to prepare this invocation.
    unsafe fn run(&self, runtime: &mut Self::Runtime<'_>, prepared: &mut Self::Prepared) -> Result<()>;
}

/// Execute the family's ordinary heuristic without entering the tuner.
/// # Safety
/// The invocation and guards satisfy [`AutotunableImpl::run`]'s contract for
/// the configuration returned by the family's heuristic preparation.
pub unsafe fn execute_heuristic<I: AutotunableImpl>(runtime: &mut I::Runtime<'_>, args: &I::Args) -> Result<I> {
    let (choice, mut prepared) = I::heuristic(runtime, args)?;
    unsafe { choice.run(runtime, &mut prepared)? };
    Ok(choice)
}

/// A backend's typed measurement capability for this operation family. The
/// scheduler never imports a backend stream, device or erased dispatch type.
pub trait Measurement<I: AutotunableImpl> {
    /// False inhibits measured search, including during capture or resource
    /// recording. Eligible existing winners and ordinary heuristics still run.
    /// The scheduler asks only when effort is greater than Heuristic.
    fn is_available(&mut self) -> Result<bool>;
    /// Return mean milliseconds per complete run, excluding preparation. Every
    /// repetition includes the family's resets, launches and reductions.
    /// # Safety
    /// Runtime, choice, prepared state and guards satisfy the family's `run`
    /// contract through all repetitions and completion. Measurement must use
    /// this runtime's execution owner, and the same complete operation as `run`.
    unsafe fn measure(
        &mut self,
        runtime: &mut I::Runtime<'_>,
        choice: &I,
        prepared: &mut I::Prepared,
        repeats: usize,
    ) -> Result<f32>;
}

/// Execution support without an available timer. Higher-effort requests may
/// reuse measured winners but new selections record only Heuristic effort.
pub struct NoMeasurement;
impl<I: AutotunableImpl> Measurement<I> for NoMeasurement {
    fn is_available(&mut self) -> Result<bool> {
        Ok(false)
    }
    unsafe fn measure(&mut self, _: &mut I::Runtime<'_>, _: &I, _: &mut I::Prepared, _: usize) -> Result<f32> {
        anyhow::bail!("measurement is unavailable")
    }
}

/// Enabled tuning effort and optional typed recipe preferences. Hints reorder
/// only configurations already admitted to the search menu, then preparation
/// checks their current eligibility. Hints are predictions, not measured records;
/// they do not override an eligible cached winner or admit extra configurations.
pub struct TuningOptions<'a, I> {
    pub level: TuningLevel,
    pub hints: &'a [I],
}
impl<I> TuningOptions<'_, I> {
    pub const fn new(level: TuningLevel) -> Self {
        Self { level, hints: &[] }
    }
}

/// Strongly typed choices for one operation family and compatible loaded module.
pub struct TuningCache<I: AutotunableImpl> {
    winners: HashMap<I::Key, Cached<I>>,
    disk_misses: HashMap<I::Key, u64>,
    limits: CacheLimits,
    next_record: u64,
    record_evictions: u64,
    lookup_evictions: u64,
    skipped_records: u64,
    disk: Option<DiskCache>,
    // Created only by an explicitly requested profile. A retained typed bucket
    // already identifies one module/backend/compatibility/executable namespace.
    profile_scope: OnceCell<Rc<()>>,
}
impl<I: AutotunableImpl> Default for TuningCache<I> {
    fn default() -> Self {
        Self {
            winners: HashMap::new(),
            disk_misses: HashMap::new(),
            limits: CacheLimits::default(),
            next_record: 0,
            record_evictions: 0,
            lookup_evictions: 0,
            skipped_records: 0,
            disk: None,
            profile_scope: OnceCell::new(),
        }
    }
}
impl<I: AutotunableImpl> TuningCache<I> {
    pub fn len(&self) -> usize {
        self.winners.len()
    }
    pub fn is_empty(&self) -> bool {
        self.winners.is_empty()
    }
    pub fn get(&self, key: &I::Key) -> Option<&TuningRecord<I>> {
        self.winners.get(key).map(|stored| &stored.record)
    }
    /// Release live winners and negative disk-lookup storage. The next miss may
    /// reload records written by another process. Profiles keep their measured
    /// observations and compatibility binding. Capacity-retirement counters stay
    /// cumulative; an explicit clear is not a capacity eviction.
    pub fn clear(&mut self) {
        self.winners = HashMap::new();
        self.disk_misses = HashMap::new();
    }

    /// Bind the winner for later dispatch. A search runs the same complete trials
    /// as [`Self::execute`], but does not enqueue the final invocation. A cache
    /// hit or heuristic therefore needs no launch at all.
    ///
    /// # Safety
    /// The contracts of [`Self::execute`] apply during preparation. Keep the
    /// execution owner and renew the invocation's grants for each subsequent run.
    pub unsafe fn prepare<M: Measurement<I>>(
        &mut self,
        runtime: &mut I::Runtime<'_>,
        args: &I::Args,
        mut options: TuningOptions<'_, I>,
        measurement: &mut M,
    ) -> Result<(I, I::Prepared)> {
        if options.level != TuningLevel::Heuristic && !measurement.is_available()? {
            options.level = TuningLevel::Heuristic;
        }
        // SAFETY: the caller grants the same complete trials as for execute.
        let (execution, prepared) = unsafe {
            self.select_with(
                runtime,
                args,
                options,
                None,
                false,
                |runtime, candidate, prepared, repeats| {
                    crate::profiling::tuning_measured();
                    measurement.measure(runtime, candidate, prepared, repeats)
                },
                |_, _, prepared| Ok(prepared),
            )?
        };
        Ok((execution.outcome.parameters, prepared))
    }

    /// Rebind a winner from an equal or higher level without timing. On upgrade
    /// compare the incumbent with the requested candidates, replacing its record
    /// only after successful execution. Level 0 and singleton lists never time.
    /// Unavailable measurement lowers effective effort to Heuristic; a deeper
    /// existing winner remains reusable without being relabelled.
    /// A search spends four untimed `run` calls across the candidates, then
    /// visits every remaining candidate once per shuffled timing round. Timing
    /// excludes preparation/allocation and includes every launch/reset by `run`.
    /// The winner is run last for this call.
    /// # Safety
    /// All candidates obey AutotunableImpl's contract for args. The cache
    /// namespace matches this runtime's compatibility and executable identity;
    /// measurement covers this runtime's complete candidate execution.
    pub unsafe fn execute<M: Measurement<I>>(
        &mut self,
        runtime: &mut I::Runtime<'_>,
        args: &I::Args,
        mut options: TuningOptions<'_, I>,
        measurement: &mut M,
    ) -> Result<I> {
        if options.level != TuningLevel::Heuristic && !measurement.is_available()? {
            options.level = TuningLevel::Heuristic;
        }
        unsafe {
            self.execute_with(runtime, args, options, |runtime, candidate, prepared, repeats| {
                crate::profiling::tuning_measured();
                measurement.measure(runtime, candidate, prepared, repeats)
            })
        }
    }

    /// Execute the ordinary exact-key path and return the actual selection's
    /// provenance. This does not create a sparse profile or force an additional
    /// search. An unavailable timer or singleton candidate menu is not reported
    /// as a measurement; an exact hit retains its original search effort.
    ///
    /// # Safety
    /// The invocation, namespace and measurement contracts of [`Self::execute`]
    /// apply unchanged.
    pub unsafe fn execute_observed<M: Measurement<I>>(
        &mut self,
        runtime: &mut I::Runtime<'_>,
        args: &I::Args,
        mut options: TuningOptions<'_, I>,
        measurement: &mut M,
    ) -> Result<profile::ProfileOutcome<I>> {
        if options.level != TuningLevel::Heuristic && !measurement.is_available()? {
            options.level = TuningLevel::Heuristic;
        }
        // SAFETY: this is the same scheduler and guarded invocation as execute;
        // the caller requests only its already-computed outcome metadata.
        let execution = unsafe {
            self.execute_observed_with(
                runtime,
                args,
                options,
                None,
                false,
                |runtime, candidate, prepared, repeats| {
                    crate::profiling::tuning_measured();
                    measurement.measure(runtime, candidate, prepared, repeats)
                },
            )?
        };
        Ok(execution.outcome)
    }

    unsafe fn execute_with(
        &mut self,
        runtime: &mut I::Runtime<'_>,
        args: &I::Args,
        options: TuningOptions<'_, I>,
        measure: impl FnMut(&mut I::Runtime<'_>, &I, &mut I::Prepared, usize) -> Result<f32>,
    ) -> Result<I> {
        Ok(
            unsafe { self.execute_observed_with(runtime, args, options, None, false, measure)? }
                .outcome
                .parameters,
        )
    }

    unsafe fn execute_observed_with(
        &mut self,
        runtime: &mut I::Runtime<'_>,
        args: &I::Args,
        options: TuningOptions<'_, I>,
        predictions: Option<&[profile::Prediction<I>]>,
        observe: bool,
        measure: impl FnMut(&mut I::Runtime<'_>, &I, &mut I::Prepared, usize) -> Result<f32>,
    ) -> Result<profile::Execution<I>> {
        let (execution, ()) = unsafe {
            self.select_with(
                runtime,
                args,
                options,
                predictions,
                observe,
                measure,
                |runtime, choice, mut prepared| choice.run(runtime, &mut prepared),
            )?
        };
        Ok(execution)
    }

    // Finish the selected invocation before publishing its record. Executing
    // callers must still see a failed launch instead of caching a broken winner.
    unsafe fn select_with<R>(
        &mut self,
        runtime: &mut I::Runtime<'_>,
        args: &I::Args,
        options: TuningOptions<'_, I>,
        predictions: Option<&[profile::Prediction<I>]>,
        observe: bool,
        mut measure: impl FnMut(&mut I::Runtime<'_>, &I, &mut I::Prepared, usize) -> Result<f32>,
        finish: impl FnOnce(&mut I::Runtime<'_>, &I, I::Prepared) -> Result<R>,
    ) -> Result<(profile::Execution<I>, R)> {
        use profile::{
            CandidateObservation,
            Execution,
            ProfileProvenance,
        };
        // Cache actual search effort: level 9 adds no trials beyond Parameters.
        let level = options.level.search_level();
        crate::profiling::tuning_key_constructed();
        let key = I::key(args);
        // A useful disk result serves this invocation even when retention is
        // disabled or a fuller-effort cache declines to admit it.
        let mut loaded_record = None;
        if !self.winners.contains_key(&key)
            && !self.disk_misses.contains_key(&key)
            && let Some(disk) = &self.disk
        {
            match disk.load::<I>(&key) {
                Some(record) => {
                    crate::profiling::tuning_key_constructed();
                    self.retain_record(I::key(args), record.clone(), false);
                    loaded_record = Some(record);
                }
                None => {
                    // A prediction is not an exact winner. Remember only negative
                    // disk results; rejected positive records stay reloadable when
                    // no ordinary exact fallback is retained.
                    if self.limits.disk_misses > 0 {
                        crate::profiling::tuning_key_constructed();
                        self.retain_disk_miss(I::key(args));
                    }
                }
            }
        }
        // A completed singleton cannot supply a timing observation. Reuse it
        // unless this profile introduces another recipe to compare.
        if let Some(record) = self.get(&key).or(loaded_record.as_ref())
            && record.searched_level >= level
            && (!observe
                || (self.winners.get(&key).is_some_and(|cached| cached.singleton)
                    && predictions.is_none_or(|predictions| {
                        predictions
                            .iter()
                            .all(|prediction| prediction.parameters == record.parameters)
                    })))
            && (record.searched_level > TuningLevel::Heuristic || predictions.is_none_or(<[_]>::is_empty))
        {
            let choice = &record.parameters;
            if let Some(prepared) = choice.prepare(runtime, args)? {
                let result = finish(runtime, choice, prepared)?;
                let provenance = if record.searched_level > TuningLevel::Heuristic {
                    ProfileProvenance::ExactCache {
                        searched_level: record.searched_level,
                    }
                } else {
                    ProfileProvenance::Heuristic
                };
                return Ok((Execution::unmeasured(choice.clone(), provenance), result));
            }
            // For example, a workspace-dependent winner may no longer fit.
            self.winners.remove(&key);
            loaded_record = None;
        }
        if level == TuningLevel::Heuristic
            && let Some(predictions) = predictions
        {
            // A sampled deeper recipe is eligible for prediction even when it
            // is absent from this shape's ordinary heuristic menu. Its actual
            // invocation is prepared again; no launch plan crosses shapes.
            for prediction in predictions {
                if let Some(prepared) = prediction.parameters.prepare(runtime, args)? {
                    let result = finish(runtime, &prediction.parameters, prepared)?;
                    let execution = Execution::unmeasured(
                        prediction.parameters.clone(),
                        ProfileProvenance::Prediction {
                            measured_at: prediction.measured_at,
                        },
                    );
                    return Ok((execution, result));
                }
            }
        }
        let mut candidates = I::candidates(runtime, args, level)?;
        crate::profiling::tuning_candidates_built();
        if level > TuningLevel::Heuristic {
            // Compare the first usable profile prediction, even when this
            // shape's requested menu omits it. Admit at most one;
            // the remaining predictions and caller hints only set preference.
            for prediction in predictions.into_iter().flatten() {
                if let Some(prepared) = prediction.parameters.prepare(runtime, args)? {
                    // Probe current eligibility without retaining scratch while
                    // another candidate prepares. Timing and final execution
                    // must still prepare again against current resources.
                    drop(prepared);
                    if !candidates.contains(&prediction.parameters) {
                        candidates.push(prediction.parameters.clone());
                    }
                    break;
                }
            }
        }
        let mut ordered = 0;
        for hint in options.hints.iter().chain(
            predictions
                .into_iter()
                .flatten()
                .map(|prediction| &prediction.parameters),
        ) {
            if let Some(index) = candidates[ordered..].iter().position(|choice| choice == hint) {
                candidates[ordered..=ordered + index].rotate_right(1);
                ordered += 1;
            }
        }
        if let Some(record) = self.get(&key).or(loaded_record.as_ref()) {
            // Keep the incumbent first in preference order so it wins a tie.
            candidates.retain(|candidate| candidate != &record.parameters);
            candidates.insert(0, record.parameters.clone());
        }
        let singleton = candidates.len() == 1;
        let mut timings = String::new();
        let mut observations = None;
        let mut measured = false;
        if level != TuningLevel::Heuristic && candidates.len() > 1 {
            const SAMPLES: usize = 3;
            struct Trial<I> {
                preference: usize,
                choice: I,
                repeats: usize,
                samples: [f32; SAMPLES],
            }
            let mut trials: Vec<_> = candidates
                .into_iter()
                .enumerate()
                .map(|(preference, choice)| Trial {
                    preference,
                    choice,
                    repeats: 1,
                    samples: [0.; SAMPLES],
                })
                .collect();
            let mut warmups_left = 4;
            // Round 0 is the pilot; rounds 1..=3 supply the median.
            let mut round = 0;
            while !trials.is_empty() && round <= SAMPLES {
                let warming = warmups_left != 0;
                let shuffle = RandomState::new();
                trials.sort_unstable_by_key(|trial| shuffle.hash_one(trial.preference));
                let mut i = 0;
                while i < trials.len() {
                    let trial = &mut trials[i];
                    // Only one candidate's scratch is live at a time, even across rounds.
                    let Some(mut prepared) = trial.choice.prepare(runtime, args)? else {
                        trials.swap_remove(i);
                        continue;
                    };
                    if warming {
                        unsafe {
                            trial.choice.run(runtime, &mut prepared)?;
                        }
                        warmups_left -= 1;
                        if warmups_left == 0 {
                            break;
                        }
                    } else {
                        let ms = measure(runtime, &trial.choice, &mut prepared, trial.repeats)?;
                        ensure!(ms.is_finite() && ms >= 0., "invalid autotuning event time");
                        if round == 0 {
                            // Amortize event overhead without an unbounded first-use cost.
                            trial.repeats = (0.25 / ms.max(0.001)).ceil().clamp(2., 32.) as usize;
                        } else {
                            trial.samples[round - 1] = ms;
                        }
                    }
                    i += 1;
                }
                if !warming {
                    round += 1;
                }
            }
            for trial in &mut trials {
                trial.samples.sort_by(f32::total_cmp);
            }
            trials.sort_unstable_by(|a, b| {
                a.samples[SAMPLES / 2]
                    .total_cmp(&b.samples[SAMPLES / 2])
                    .then(a.preference.cmp(&b.preference))
            });
            measured = !trials.is_empty();
            if predictions.is_some() {
                observations = Some(
                    trials
                        .iter()
                        .map(|trial| CandidateObservation {
                            parameters: trial.choice.clone(),
                            median_ms: trial.samples[SAMPLES / 2],
                        })
                        .collect(),
                );
            }
            if log::log_enabled!(log::Level::Debug) {
                for trial in &trials {
                    let _ = write!(
                        timings,
                        " {:?}={:.3}us",
                        trial.choice,
                        trial.samples[SAMPLES / 2] * 1000.
                    );
                }
            }
            candidates = trials.into_iter().map(|trial| trial.choice).collect();
        }
        // Rebind in preference (or measured) order in case the winner's workspace no longer fits.
        for choice in candidates {
            if let Some(prepared) = choice.prepare(runtime, args)? {
                let result = finish(runtime, &choice, prepared)?;
                if !timings.is_empty() {
                    log::debug!(
                        "{} key={key:?} level={level:?} median per run:{timings}; selected={choice:?}",
                        I::CACHE_FAMILY
                    );
                }
                // An explicit profile can collect a missing observation below
                // the exact winner's effort. Report this call's measured choice
                // without replacing or persisting over that deeper record.
                if self
                    .get(&key)
                    .or(loaded_record.as_ref())
                    .is_none_or(|record| record.searched_level <= level)
                {
                    let record = TuningRecord {
                        searched_level: level,
                        parameters: choice.clone(),
                    };
                    if level > TuningLevel::Heuristic
                        && let Some(disk) = &self.disk
                    {
                        disk.save::<I>(&key, &record);
                    }
                    self.retain_record(key, record, singleton);
                }
                let execution = Execution {
                    outcome: profile::ProfileOutcome {
                        parameters: choice,
                        provenance: if measured {
                            ProfileProvenance::Measured { searched_level: level }
                        } else {
                            ProfileProvenance::Heuristic
                        },
                    },
                    observations,
                };
                return Ok((execution, result));
            }
        }
        Err(NoApplicableCandidate.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use TuningLevel::{
        AbsoluteCinema,
        Heuristic,
        Parameters,
        Plans,
    };
    use std::vec;
    #[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
    struct Choice(u32);
    struct Args {
        shape: u32,
        address: u64,
    }
    #[derive(Default)]
    struct Runtime {
        runs: Vec<(u32, u64)>,
        candidate_count: Option<u32>,
        reject_fast: bool,
        fail: bool,
        fail_enumeration: bool,
    }
    impl AutotunableImpl for Choice {
        const CACHE_FAMILY: &'static str = "test-choice-v1";
        type Key = u32;
        type Args = Args;
        type Runtime<'a> = Runtime;
        type Prepared = u64;
        fn key(args: &Args) -> u32 {
            args.shape
        }
        fn heuristic(runtime: &mut Runtime, args: &Args) -> Result<(Self, u64)> {
            for choice in [Self(3), Self(1)] {
                if let Some(prepared) = choice.prepare(runtime, args)? {
                    return Ok((choice, prepared));
                }
            }
            anyhow::bail!("no applicable test heuristic")
        }
        fn candidates(runtime: &Runtime, _: &Args, level: TuningLevel) -> Result<Vec<Self>> {
            ensure!(!runtime.fail_enumeration, "enumeration failed");
            if let Some(n) = runtime.candidate_count {
                return Ok((0..n).map(Self).collect());
            }
            Ok(match level {
                Heuristic => vec![Self(3), Self(1)],
                Plans => vec![Self(3), Self(1)],
                Parameters | AbsoluteCinema => vec![Self(2), Self(3)],
            })
        }
        fn prepare(&self, runtime: &mut Runtime, args: &Args) -> Result<Option<u64>> {
            ensure!(!runtime.fail, "preparation failed");
            Ok((!runtime.reject_fast || self.0 != 1).then_some(args.address))
        }
        unsafe fn run(&self, runtime: &mut Runtime, address: &mut u64) -> Result<()> {
            runtime.runs.push((self.0, *address));
            Ok(())
        }
    }
    #[test]
    fn deferred_selection_only_launches_trials_and_rebinds_the_winner() -> Result<()> {
        struct Timer;
        impl Measurement<Choice> for Timer {
            fn is_available(&mut self) -> Result<bool> {
                Ok(true)
            }
            unsafe fn measure(&mut self, _: &mut Runtime, choice: &Choice, _: &mut u64, _: usize) -> Result<f32> {
                Ok(choice.0 as f32)
            }
        }
        let mut cache = TuningCache::<Choice>::default();
        let mut runtime = Runtime::default();
        let mut args = Args { shape: 8, address: 1 };
        let plans = TuningOptions::new(Plans);
        // SAFETY: this fixture records integer identifiers; no address is dereferenced.
        unsafe {
            assert_eq!(
                cache.prepare(&mut runtime, &args, plans, &mut NoMeasurement)?,
                (Choice(3), 1)
            );
            assert_eq!(cache.get(&8).unwrap().searched_level, Heuristic);
            assert!(runtime.runs.is_empty());
            assert_eq!(
                cache.prepare(&mut runtime, &args, TuningOptions::new(Plans), &mut Timer)?,
                (Choice(1), 1)
            );
            assert_eq!(runtime.runs.len(), 4); // Warmups only. The timer doesn't call run.
            args.address = 2;
            let (winner, mut bound) = cache.prepare(&mut runtime, &args, TuningOptions::new(Heuristic), &mut Timer)?;
            assert_eq!(runtime.runs.len(), 4);
            winner.run(&mut runtime, &mut bound)?;
            assert_eq!(runtime.runs[4], (1, 2));
        }
        Ok(())
    }
    #[test]
    fn record_pressure_preserves_effort_and_execution_with_fresh_arguments() {
        let mut cache = TuningCache::<Choice>::default();
        cache.set_limits(CacheLimits {
            records: 2,
            disk_misses: 1,
        });
        let mut runtime = Runtime::default();
        let run = |cache: &mut TuningCache<Choice>, runtime: &mut Runtime, shape, address, level| {
            unsafe {
                cache.execute_with(
                    runtime,
                    &Args { shape, address },
                    TuningOptions::new(level),
                    |_, choice, _, _| Ok(choice.0 as f32),
                )
            }
            .unwrap()
        };
        run(&mut cache, &mut runtime, 1, 10, Plans);
        run(&mut cache, &mut runtime, 2, 20, Parameters);
        run(&mut cache, &mut runtime, 3, 30, Heuristic);
        assert!(cache.get(&3).is_none());
        assert_eq!(cache.stats().skipped_records, 1);
        run(&mut cache, &mut runtime, 4, 40, Plans);
        assert!(cache.get(&1).is_none());
        assert!(cache.get(&2).is_some());
        run(&mut cache, &mut runtime, 2, 99, Heuristic);
        assert_eq!(runtime.runs.last(), Some(&(2, 99)));
        assert_eq!(cache.stats().records_by_effort, [0, 1, 1]);
        cache.retain_disk_miss(5);
        cache.retain_disk_miss(6);
        assert!(!cache.disk_misses.contains_key(&5));
        assert_eq!(cache.stats().lookup_evictions, 1);
        let bytes = cache.stats().estimated_bytes;
        cache.clear();
        assert_eq!((cache.len(), cache.stats().disk_misses), (0, 0));
        assert!(cache.stats().estimated_bytes < bytes);
        cache.set_limits(CacheLimits {
            records: 0,
            disk_misses: 0,
        });
        run(&mut cache, &mut runtime, 7, 70, Parameters);
        assert!(cache.is_empty());
        assert_eq!(runtime.runs.last(), Some(&(2, 70)));
    }

    #[test]
    fn negative_disk_state_reloads_on_clear_and_positive_eligibility_can_recover() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target/autotune-tests")
            .join(std::format!("negative-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let namespace = TuningNamespace::new(BackendKey::new("host-negative-test"), "choice", b"v1", b"v1");
        let disk = DiskCache::at(&root, &namespace).unwrap();
        let mut cache = TuningCache::<Choice> {
            disk: Some(disk.clone()),
            ..TuningCache::default()
        };
        let _profile = cache.axis_profile((), (), 1..=20, 1).unwrap();
        let scope = cache.profile_scope.get().unwrap().clone();
        let mut runtime = Runtime::default();
        let args = Args { shape: 9, address: 123 };
        let prediction = [profile::Prediction {
            parameters: Choice(3),
            measured_at: 8,
        }];
        let run = |cache: &mut TuningCache<Choice>, runtime: &mut Runtime| {
            unsafe {
                cache.execute_observed_with(
                    runtime,
                    &args,
                    TuningOptions::new(Heuristic),
                    Some(&prediction),
                    false,
                    |_, _, _, _| panic!("prediction must not measure"),
                )
            }
            .unwrap()
            .outcome
        };
        for _ in 0..3 {
            assert_eq!(
                run(&mut cache, &mut runtime).provenance,
                profile::ProfileProvenance::Prediction { measured_at: 8 }
            );
        }
        assert!(cache.is_empty());
        assert_eq!(cache.stats().disk_misses, 1);
        disk.save::<Choice>(
            &9,
            &TuningRecord {
                searched_level: Parameters,
                parameters: Choice(1),
            },
        );
        assert_eq!(run(&mut cache, &mut runtime).parameters, Choice(3));
        cache.clear();
        assert!(Rc::ptr_eq(cache.profile_scope.get().unwrap(), &scope));
        runtime.reject_fast = true;
        assert_eq!(run(&mut cache, &mut runtime).parameters, Choice(3));
        assert!(cache.is_empty());
        assert_eq!(cache.stats().disk_misses, 0);
        runtime.reject_fast = false;
        assert_eq!(
            run(&mut cache, &mut runtime).provenance,
            profile::ProfileProvenance::ExactCache {
                searched_level: Parameters
            }
        );
        cache.clear();
        cache.set_limits(CacheLimits {
            records: 0,
            disk_misses: 0,
        });
        assert_eq!(run(&mut cache, &mut runtime).parameters, Choice(1));
        assert!(cache.is_empty());
        runtime.fail = true;
        assert!(
            unsafe {
                cache.execute_with(
                    &mut runtime,
                    &args,
                    TuningOptions::new(Heuristic),
                    |_, _, _, _| unreachable!(),
                )
            }
            .is_err()
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn unretained_heuristics_preserve_negative_disk_state() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target/autotune-tests")
            .join(std::format!("unretained-{}", std::process::id()));
        let namespace = TuningNamespace::new(BackendKey::new("unretained-test"), "choice", b"v1", b"v1");
        let mut cache = TuningCache::<Choice> {
            disk: DiskCache::at(&root, &namespace),
            ..TuningCache::default()
        };
        cache.set_limits(CacheLimits {
            records: 0,
            disk_misses: 2,
        });
        for address in 1..=3 {
            unsafe {
                cache.execute_with(
                    &mut Runtime::default(),
                    &Args { shape: 123, address },
                    TuningOptions::new(Heuristic),
                    |_, _, _, _| unreachable!(),
                )
            }
            .unwrap();
            assert_eq!(cache.stats().disk_misses, 1);
        }
        assert!(cache.is_empty());
    }

    #[test]
    fn idle_namespaces_retire_but_live_cache_and_profile_identity_remain_shared() {
        std::thread::spawn(|| {
            ModuleTuning::set_idle_namespace_limit(1);
            let namespace = |code| TuningNamespace::new(BackendKey::new("retention-test"), "choice", b"v1", &[code]);
            let module = ModuleTuning::for_namespace(namespace(0));
            let cache = module.cache::<Choice>();
            let weak = Rc::downgrade(&cache);
            let profile = cache.borrow().axis_profile((), (), 1..=9, 1).unwrap();
            drop(module);
            for code in 1..10 {
                drop(ModuleTuning::for_namespace(namespace(code)));
            }
            ModuleTuning::set_idle_namespace_limit(1);
            let stats = ModuleTuning::namespace_stats();
            assert_eq!((stats.namespaces, stats.pinned_namespaces), (2, 1));
            assert!(stats.evictions >= 8);
            assert!(Rc::ptr_eq(
                &cache,
                &ModuleTuning::for_namespace(namespace(0)).cache::<Choice>()
            ));
            let borrowed = cache.borrow_mut();
            assert_eq!(ModuleTuning::namespace_stats().busy_families, 1);
            drop(borrowed);
            drop(cache);
            ModuleTuning::clear_unused_namespaces();
            assert!(weak.upgrade().is_some());
            assert_eq!(ModuleTuning::namespace_stats().namespaces, 1);
            drop(profile);
            ModuleTuning::clear_unused_namespaces();
            assert!(weak.upgrade().is_none());
            assert_eq!(ModuleTuning::namespace_stats().namespaces, 0);
        })
        .join()
        .unwrap();
    }
    #[test]
    fn optional_family_keeps_fallback_until_a_winner_is_available() {
        let mut cache = TuningCache::<Choice>::default();
        let mut runtime = Runtime {
            candidate_count: Some(0),
            ..Runtime::default()
        };
        let args = Args {
            shape: 128,
            address: 100,
        };
        let miss = unsafe {
            cache.execute_with(&mut runtime, &args, TuningOptions::new(Heuristic), |_, _, _, _| {
                panic!("timed an empty heuristic")
            })
        }
        .unwrap_err();
        assert!(miss.is::<NoApplicableCandidate>());
        assert!(cache.is_empty());
        assert!(runtime.runs.is_empty());

        runtime.candidate_count = Some(2);
        let winner = unsafe {
            cache.execute_with(
                &mut runtime,
                &args,
                TuningOptions::new(Parameters),
                |_, choice, _, _| Ok(choice.0 as f32 + 1.),
            )
        }
        .unwrap();
        assert_eq!(winner, Choice(0));

        // A shape with no ordinary choice can still reuse a deeper search.
        runtime.candidate_count = Some(0);
        let args = Args { address: 200, ..args };
        let rebound = unsafe {
            cache.execute_with(&mut runtime, &args, TuningOptions::new(Heuristic), |_, _, _, _| {
                panic!("timed an existing winner")
            })
        }
        .unwrap();
        assert_eq!(rebound, winner);
        assert_eq!(runtime.runs.last(), Some(&(0, 200)));

        runtime.fail = true;
        let failure = unsafe {
            cache.execute_with(&mut runtime, &args, TuningOptions::new(Heuristic), |_, _, _, _| {
                panic!("timed a failed preparation")
            })
        }
        .unwrap_err();
        assert!(!failure.is::<NoApplicableCandidate>());
        assert_eq!(std::format!("{failure}"), "preparation failed");
    }

    #[test]
    fn an_enumeration_error_is_not_an_empty_menu() {
        let mut cache = TuningCache::<Choice>::default();
        let mut runtime = Runtime {
            fail_enumeration: true,
            ..Runtime::default()
        };
        let args = Args {
            shape: 128,
            address: 100,
        };
        let failure = unsafe {
            cache.execute_with(&mut runtime, &args, TuningOptions::new(Parameters), |_, _, _, _| {
                panic!("timed a failed enumeration")
            })
        }
        .unwrap_err();
        assert!(!failure.is::<NoApplicableCandidate>());
        assert_eq!(std::format!("{failure}"), "enumeration failed");
        assert!(cache.is_empty());
        assert!(runtime.runs.is_empty());
    }

    #[test]
    fn debug_summary_only_for_measured_searches() {
        struct Logger;
        std::thread_local! { static MESSAGES: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) }; }
        impl log::Log for Logger {
            fn enabled(&self, meta: &log::Metadata<'_>) -> bool {
                meta.target() == "clumsy_kernels::autotune" && meta.level() == log::Level::Debug
            }
            fn log(&self, record: &log::Record<'_>) {
                if self.enabled(record.metadata()) {
                    MESSAGES.with_borrow_mut(|out| out.push(std::format!("{}", record.args())));
                }
            }
            fn flush(&self) {}
        }
        log::set_logger(&Logger).unwrap();
        log::set_max_level(log::LevelFilter::Debug);
        let mut cache = TuningCache::<Choice>::default();
        let mut runtime = Runtime::default();
        let args = Args {
            shape: 128,
            address: 100,
        };
        for level in [Heuristic, Plans, Plans] {
            unsafe {
                cache.execute_with(&mut runtime, &args, TuningOptions::new(level), |_, choice, _, _| {
                    Ok(choice.0 as f32)
                })
            }
            .unwrap();
        }
        MESSAGES.with_borrow(|out| {
            assert_eq!(out.len(), 1);
            for field in [
                "key=128",
                "Choice(1)=1000.000us",
                "Choice(3)=3000.000us",
                "selected=Choice(1)",
            ] {
                assert!(out[0].contains(field), "{}", out[0]);
            }
        });
    }
    #[test]
    fn four_warmups_then_every_candidate_in_each_timing_round() {
        for n in [2, 16] {
            let mut runtime = Runtime {
                candidate_count: Some(n),
                ..Runtime::default()
            };
            let mut cache = TuningCache::<Choice>::default();
            let args = Args {
                shape: 128,
                address: 100,
            };
            let mut timed = Vec::new();
            let winner = unsafe {
                cache.execute_with(
                    &mut runtime,
                    &args,
                    TuningOptions::new(Plans),
                    |rt, choice, _, repeats| {
                        assert_eq!(rt.runs.len(), 4, "only warmups precede the timed rounds");
                        timed.push((choice.0, repeats));
                        Ok(1.)
                    },
                )
            }
            .unwrap();
            assert_eq!(runtime.runs.len(), 5); // Four untimed trials and the final winner.
            let mut warmed: Vec<_> = runtime.runs[..4].iter().map(|&(id, _)| id).collect();
            warmed.sort_unstable();
            if n == 2 {
                assert_eq!(warmed, [0, 0, 1, 1]);
            } else {
                warmed.dedup();
                assert_eq!(warmed.len(), 4);
            }
            let candidates: Vec<_> = (0..n).collect();
            assert_eq!(timed.len(), 4 * n as usize);
            for (round, visits) in timed.chunks(n as usize).enumerate() {
                let mut ids: Vec<_> = visits.iter().map(|&(id, _)| id).collect();
                ids.sort_unstable();
                assert_eq!(ids, candidates);
                assert!(
                    visits
                        .iter()
                        .all(|&(_, repeats)| repeats == if round == 0 { 1 } else { 2 })
                );
            }
            assert_eq!(winner, Choice(0), "a tie follows preference order");
        }
    }
    #[test]
    fn measured_choice_rebinds_buffers_and_is_local_to_the_cache() {
        let mut cache = TuningCache::<Choice>::default();
        let mut runtime = Runtime::default();
        let args = Args {
            shape: 128,
            address: 100,
        };
        let mut timings = 0;
        let cold = unsafe {
            cache.execute_with(&mut runtime, &args, TuningOptions::new(Heuristic), |_, _, _, _| {
                panic!("timed level 0")
            })
        }
        .unwrap();
        assert_eq!(cold, Choice(3));
        assert_eq!(runtime.runs, [(3, 100)]);
        let winner = unsafe {
            cache.execute_with(&mut runtime, &args, TuningOptions::new(Plans), |_, choice, _, _| {
                timings += 1;
                Ok(choice.0 as f32)
            })
        }
        .unwrap();
        assert_eq!(winner, Choice(1));
        assert_eq!(timings, 8);
        // A wider search keeps the incumbent even when not enumerated again.
        let mut pilots = vec![];
        let winner = unsafe {
            cache.execute_with(
                &mut runtime,
                &args,
                TuningOptions::new(AbsoluteCinema),
                |_, choice, _, repeats| {
                    if repeats == 1 {
                        pilots.push(choice.0);
                    }
                    Ok(1.) // On an upgrade, the incumbent wins a tie.
                },
            )
        }
        .unwrap();
        pilots.sort_unstable();
        assert_eq!(pilots, [1, 2, 3]);
        assert_eq!(winner, Choice(1));
        assert_eq!(cache.get(&128).unwrap().searched_level, Parameters);
        for level in [Parameters, AbsoluteCinema] {
            assert_eq!(
                unsafe {
                    cache.execute_with(&mut runtime, &args, TuningOptions::new(level), |_, _, _, _| {
                        panic!("repeated parameter search")
                    })
                }
                .unwrap(),
                winner
            );
        }
        assert_eq!(cache.len(), 1);
        assert_eq!(runtime.runs.last(), Some(&(1, 100)));
        let before = runtime.runs.len();
        let winner = unsafe {
            cache.execute_with(
                &mut runtime,
                &Args {
                    shape: 128,
                    address: 200,
                },
                TuningOptions::new(Heuristic),
                |_, _, _, _| panic!("cache hit timed again"),
            )
        }
        .unwrap();
        assert_eq!(winner, Choice(1));
        assert_eq!(runtime.runs.len(), before + 1);
        assert_eq!(runtime.runs.last(), Some(&(1, 200)));
        assert!(TuningCache::<Choice>::default().is_empty());
        assert!(cache.get(&256).is_none());
        runtime.reject_fast = true;
        let winner = unsafe {
            cache.execute_with(&mut runtime, &args, TuningOptions::new(Plans), |_, choice, _, _| {
                Ok(choice.0 as f32)
            })
        }
        .unwrap();
        assert_eq!(winner, Choice(3));
        assert_eq!(
            cache.get(&128),
            Some(&TuningRecord {
                searched_level: Plans,
                parameters: Choice(3)
            })
        );
        cache.clear();
        assert!(cache.is_empty());
        runtime.fail = true;
        assert!(
            unsafe {
                cache.execute_with(&mut runtime, &args, TuningOptions::new(Plans), |_, _, _, _| {
                    panic!("timed a failed preparation")
                })
            }
            .is_err()
        );
        assert!(cache.is_empty());
    }
    #[derive(Clone, Eq, PartialEq, Debug, Serialize, Deserialize)]
    pub(super) struct Single;
    impl AutotunableImpl for Single {
        const CACHE_FAMILY: &'static str = "test-single-v1";
        type Key = ([usize; 2], [usize; 2], clumsy_compute::DType);
        type Args = Self::Key;
        type Runtime<'a> = usize;
        type Prepared = ();
        fn key(args: &Self::Args) -> Self::Key {
            *args
        }
        fn heuristic(_: &mut usize, _: &Self::Args) -> Result<(Self, ())> {
            Ok((Self, ()))
        }
        fn candidates(_: &usize, _: &Self::Args, _: TuningLevel) -> Result<Vec<Self>> {
            Ok(vec![Self])
        }
        fn prepare(&self, _: &mut usize, _: &Self::Args) -> Result<Option<()>> {
            Ok(Some(()))
        }
        unsafe fn run(&self, count: &mut usize, _: &mut ()) -> Result<()> {
            *count += 1;
            Ok(())
        }
    }
    #[test]
    fn replacing_one_module_does_not_disturb_another_or_other_threads() {
        let bucket = |compatibility: &[u8], name, bytes: &[u8]| {
            ModuleTuning::for_namespace(TuningNamespace::new(
                BackendKey::new("mock"),
                name,
                compatibility,
                bytes,
            ))
            .cache::<Single>()
        };
        let key = ([8, 8], [8, 1], clumsy_compute::DType::F32);
        for name in ["nn", "ggml"] {
            unsafe {
                bucket(b"compatible", name, b"original").borrow_mut().execute_with(
                    &mut 0,
                    &key,
                    TuningOptions::new(Plans),
                    |_, _, _, _| unreachable!(),
                )
            }
            .unwrap();
        }
        assert!(bucket(b"compatible", "ggml", b"changed").borrow().is_empty());
        assert_eq!(
            bucket(b"compatible", "nn", b"original")
                .borrow()
                .get(&key)
                .unwrap()
                .searched_level,
            Plans
        );
        assert!(bucket(b"different", "nn", b"original").borrow().is_empty());
        std::thread::spawn(move || assert!(bucket(b"compatible", "nn", b"original").borrow().is_empty()))
            .join()
            .unwrap();
    }
    #[test]
    fn another_family_and_single_candidate_need_no_measurement() {
        let mut cache = TuningCache::<Single>::default();
        let mut count = 0;
        use clumsy_compute::DType;
        for key in [
            ([8, 8], [8, 1], DType::F32),
            ([8, 8], [8, 1], DType::F32),
            ([8, 8], [1, 8], DType::F32),
            ([8, 8], [8, 1], DType::BF16),
            ([4, 8], [8, 1], DType::F32),
        ] {
            assert_eq!(
                unsafe {
                    cache.execute_with(&mut count, &key, TuningOptions::new(Plans), |_, _, _, _| {
                        panic!("single candidate timed")
                    })
                }
                .unwrap(),
                Single
            );
        }
        assert_eq!(count, 5);
        assert_eq!(cache.len(), 4);
    }
}
