//! Sparse observations for one declared operation axis and scheduling domain.
//! Profiles retain measured recipe rankings, not executable plans or invocation
//! resources. Nearby anchors suggest recipes; preparation uses the actual args.
//! Profiles are local to the retained typed bucket and are not disk imports.

use super::{
    AutotunableImpl,
    Measurement,
    TuningCache,
    TuningOptions,
};
use crate::TuningLevel;
use anyhow::{
    Result,
    ensure,
};
use core::{
    cmp::Reverse,
    mem::{
        size_of,
        size_of_val,
    },
    ops::RangeInclusive,
};
use std::{
    boxed::Box,
    collections::BTreeMap,
    rc::Rc,
    vec::Vec,
};

mod refinement;
pub use refinement::{
    ProfileRefinement,
    suggest_refinements,
};

/// Version of the readable observation representation. Recipe semantics also
/// retain the enclosing family's [`AutotunableImpl::CACHE_FAMILY`] version.
pub const PROFILE_OBSERVATION_VERSION: u32 = 1;

/// A family-derived projection of the actual invocation. `fixed` contains every
/// eligibility/key fact except the explicitly varying axis extent. The family
/// must reject shapes it cannot project faithfully, such as an unsupported
/// batched layout; callers must not infer or flatten an axis from weight names.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProfilePoint<Fixed, Axis> {
    pub fixed: Fixed,
    pub axis: Axis,
    pub extent: u64,
}

/// A measured complete-operation median, in ranked preference order within its
/// observation. These values do not interpolate recipe enums or launch grids.
#[derive(Clone, Debug, PartialEq)]
pub struct CandidateObservation<I> {
    pub parameters: I,
    pub median_ms: f32,
}

/// One actual timed search. Cache hits, singleton menus, predictions and
/// unavailable timers do not manufacture observations. `selected` is the recipe
/// successfully rebound and run last; a faster timed recipe may have become
/// ineligible when its scratch was prepared for that final execution.
#[derive(Clone, Debug, PartialEq)]
pub struct ProfileObservation<I> {
    pub version: u32,
    pub extent: u64,
    pub searched_level: TuningLevel,
    pub selected: I,
    pub ranked: Box<[CandidateObservation<I>]>,
}

pub use crate::ProfileProvenance;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProfileOutcome<I> {
    pub parameters: I,
    pub provenance: ProfileProvenance,
}

/// On-demand retained sample counts and approximate structural bytes. The byte
/// estimate includes ranking arrays and recipe heap hooks; generic fixed/axis
/// heap payloads, allocator bookkeeping and shared cache storage are excluded.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProfileStats {
    pub sample_limit: usize,
    pub samples: usize,
    pub ranked_candidates: usize,
    pub evictions: u64,
    pub estimated_bytes: usize,
}

/// A process/thread-local profile created by [`TuningCache::axis_profile`].
/// The bucket token binds all observations to the compatible backend, logical
/// module, executable and typed family. Clearing exact winners does not unbind
/// the profile. Only successful timed searches can update its observations.
/// Each extent retains its highest observed effort; equal-effort searches may
/// refresh its ranking, while shallower searches preserve the broader result.
/// At most 16 samples are retained by default. Capacity retirement preserves
/// the new successful sample, then removes lower-effort, more distant anchors.
/// It may therefore retire an older deeper sample at a different extent.
#[derive(Debug)]
pub struct AxisProfile<Fixed, Axis, I> {
    scope: Rc<()>,
    fixed: Fixed,
    axis: Axis,
    domain: RangeInclusive<u64>,
    prediction_limit: usize,
    sample_limit: usize,
    evictions: u64,
    observations: BTreeMap<u64, ProfileObservation<I>>,
}

impl<Fixed, Axis, I> AxisProfile<Fixed, Axis, I> {
    pub fn fixed(&self) -> &Fixed {
        &self.fixed
    }
    pub fn axis(&self) -> &Axis {
        &self.axis
    }
    pub fn domain(&self) -> &RangeInclusive<u64> {
        &self.domain
    }
    pub fn prediction_limit(&self) -> usize {
        self.prediction_limit
    }
    pub fn sample_limit(&self) -> usize {
        self.sample_limit
    }
    pub fn sample_evictions(&self) -> u64 {
        self.evictions
    }

    /// Apply a sample bound immediately; zero disables sample retention.
    /// Execution, exact records and the profile's binding remain unchanged.
    pub fn set_sample_limit(&mut self, limit: usize) {
        self.sample_limit = limit;
        self.trim(None);
    }

    /// Release observations while preserving signature, domain and cache identity.
    pub fn clear(&mut self) {
        self.observations = BTreeMap::new();
    }

    fn trim(&mut self, current: Option<u64>) {
        while self.observations.len() > self.sample_limit {
            let extent = self
                .observations
                .values()
                .filter(|sample| self.sample_limit == 0 || Some(sample.extent) != current)
                .min_by_key(|sample| {
                    (
                        sample.searched_level,
                        Reverse(current.map_or(sample.extent, |extent| extent.abs_diff(sample.extent))),
                    )
                })
                .unwrap()
                .extent;
            self.observations.remove(&extent);
            self.evictions = self.evictions.saturating_add(1);
        }
    }
    pub fn len(&self) -> usize {
        self.observations.len()
    }
    pub fn is_empty(&self) -> bool {
        self.observations.is_empty()
    }
    pub fn observation(&self, extent: u64) -> Option<&ProfileObservation<I>> {
        self.observations.get(&extent)
    }
    pub fn observations(&self) -> impl DoubleEndedIterator<Item = &ProfileObservation<I>> + ExactSizeIterator {
        self.observations.values()
    }

    /// Retire observations according to the retaining owner's capacity policy.
    /// Removing a sample does not change exact winners or the profile's cache
    /// identity. Predictions and ordinary cache hits never add samples back.
    pub fn retain_observations(&mut self, mut keep: impl FnMut(&ProfileObservation<I>) -> bool) {
        self.observations.retain(|_, observation| keep(observation));
    }
}

impl<Fixed, Axis, I: AutotunableImpl> AxisProfile<Fixed, Axis, I> {
    pub fn stats(&self) -> ProfileStats {
        ProfileStats {
            sample_limit: self.sample_limit,
            samples: self.observations.len(),
            ranked_candidates: self.observations.values().map(|sample| sample.ranked.len()).sum(),
            evictions: self.evictions,
            estimated_bytes: size_of::<Self>()
                + self
                    .observations
                    .values()
                    .map(|sample| {
                        size_of::<(u64, ProfileObservation<I>)>()
                            + 3 * size_of::<usize>()
                            + size_of_val(sample.ranked.as_ref())
                            + sample.selected.heap_bytes()
                            + sample
                                .ranked
                                .iter()
                                .map(|candidate| candidate.parameters.heap_bytes())
                                .sum::<usize>()
                    })
                    .sum::<usize>(),
        }
    }
}

pub(super) struct Prediction<I> {
    pub parameters: I,
    pub measured_at: u64,
}

impl<Fixed, Axis, I: Clone + Eq> AxisProfile<Fixed, Axis, I> {
    fn predictions(&self, extent: u64) -> Vec<Prediction<I>> {
        let lower = self.observations.range(..=extent).next_back();
        let upper = self.observations.range(extent..).next();
        let mut anchors = [lower, upper];
        if let [Some((&left, _)), Some((&right, _))] = anchors {
            if left == right {
                anchors[1] = None;
            } else if extent.abs_diff(right) < extent.abs_diff(left) {
                anchors.swap(0, 1);
            }
        } else if anchors[0].is_none() {
            anchors.swap(0, 1);
        }
        let mut predictions: Vec<Prediction<I>> = Vec::new();
        let ranks = anchors
            .iter()
            .flatten()
            .map(|(_, observation)| observation.ranked.len())
            .max()
            .unwrap_or(0);
        // Interleave bracketing ranks so a small bound retains both anchors'
        // winners. Equal-distance anchors prefer the smaller extent.
        for rank in 0..ranks {
            for &(measured_at, observation) in anchors.iter().flatten() {
                if let Some(candidate) = observation.ranked.get(rank)
                    && !predictions.iter().any(|hint| hint.parameters == candidate.parameters)
                {
                    predictions.push(Prediction {
                        parameters: candidate.parameters.clone(),
                        measured_at: *measured_at,
                    });
                    if predictions.len() == self.prediction_limit {
                        return predictions;
                    }
                }
            }
        }
        predictions
    }
}

pub(super) struct Execution<I> {
    pub outcome: ProfileOutcome<I>,
    pub observations: Option<Box<[CandidateObservation<I>]>>,
}
impl<I> Execution<I> {
    pub fn unmeasured(parameters: I, provenance: ProfileProvenance) -> Self {
        Self {
            outcome: ProfileOutcome { parameters, provenance },
            observations: None,
        }
    }
}

impl<I: AutotunableImpl> TuningCache<I> {
    /// Create an empty profile in this bucket's compatibility namespace. The
    /// fixed signature and axis come from a family projection of real args.
    /// The inclusive domain must be nonempty; 1..=16 predicted recipes may be
    /// attempted before the ordinary fallback. Creating a profile initializes
    /// its bucket token once; ordinary execution never consults that token.
    pub fn axis_profile<Fixed, Axis>(
        &self,
        fixed: Fixed,
        axis: Axis,
        domain: RangeInclusive<u64>,
        prediction_limit: usize,
    ) -> Result<AxisProfile<Fixed, Axis, I>> {
        ensure!(!domain.is_empty(), "profile domain must be nonempty");
        ensure!(
            (1..=16).contains(&prediction_limit),
            "profile prediction limit must be between 1 and 16"
        );
        Ok(AxisProfile {
            scope: Rc::clone(self.profile_scope.get_or_init(|| Rc::new(()))),
            fixed,
            axis,
            domain,
            prediction_limit,
            sample_limit: 16,
            evictions: 0,
            observations: BTreeMap::new(),
        })
    }

    /// Execute using sparse observations without weakening actual preparation.
    /// Exact winners above Heuristic take precedence without a search. Without
    /// an available search, at most the configured bracketing predictions are
    /// tried; an ordinary cached Heuristic does not suppress them. Predictions
    /// do not become exact winners or observations. A real search visits the
    /// full declared effort menu plus the first currently eligible prediction,
    /// if absent from that menu. This adds at most one recipe, keeps the requested
    /// effort, and releases the eligibility probe before preparing any trial.
    /// Other predictions and caller hints affect only preference.
    /// An explicit nonzero effort fills a missing or shallower observation even
    /// when an exact winner already exists, keeping that winner as incumbent.
    /// A retained singleton search can reuse its exact recipe without retrying
    /// an untimed comparison, unless a different prediction or deeper effort
    /// requires a search. This reuse does not create an observation.
    /// A shallower observation never replaces a deeper exact cache record.
    /// Once an observation covers the requested effort, normal cache reuse
    /// resumes. Successful actual timing records it only after the final run,
    /// replacing an existing observation only at equal or greater effort. A
    /// shallower search still returns its own actual selection and provenance.
    ///
    /// # Safety
    /// The contracts of [`TuningCache::execute`] apply. Additionally, `point`
    /// must be the family's faithful projection of these actual `args`; its
    /// fixed signature must contain every exact-key fact other than the named
    /// varying extent. Preparation validates args, but sample provenance relies
    /// on that projection. Retain all invocation guards through execution.
    pub unsafe fn execute_profiled<Fixed: Eq, Axis: Eq, M: Measurement<I>>(
        &mut self,
        runtime: &mut I::Runtime<'_>,
        args: &I::Args,
        profile: &mut AxisProfile<Fixed, Axis, I>,
        point: &ProfilePoint<Fixed, Axis>,
        mut options: TuningOptions<'_, I>,
        measurement: &mut M,
    ) -> Result<ProfileOutcome<I>> {
        ensure!(
            self.profile_scope
                .get()
                .is_some_and(|scope| Rc::ptr_eq(scope, &profile.scope)),
            "profile belongs to a different tuning bucket"
        );
        ensure!(profile.fixed == point.fixed, "profile fixed signature differs");
        ensure!(profile.axis == point.axis, "profile varying axis differs");
        ensure!(
            profile.domain.contains(&point.extent),
            "profile extent is outside its domain"
        );
        if options.level != TuningLevel::Heuristic && !measurement.is_available()? {
            options.level = TuningLevel::Heuristic;
        }
        let level = options.level.search_level();
        let observe = profile.sample_limit > 0
            && level > TuningLevel::Heuristic
            && profile
                .observation(point.extent)
                .is_none_or(|observation| observation.searched_level < level);
        let predictions = (profile.sample_limit > 0).then(|| profile.predictions(point.extent));
        let execution = unsafe {
            self.execute_observed_with(
                runtime,
                args,
                options,
                predictions.as_deref(),
                observe,
                |runtime, candidate, prepared, repeats| {
                    crate::profiling::tuning_measured();
                    measurement.measure(runtime, candidate, prepared, repeats)
                },
            )?
        };
        if profile.sample_limit > 0
            && let ProfileProvenance::Measured { searched_level } = execution.outcome.provenance
            && profile
                .observation(point.extent)
                .is_none_or(|stored| searched_level >= stored.searched_level)
            && let Some(ranked) = execution.observations
        {
            profile.observations.insert(
                point.extent,
                ProfileObservation {
                    version: PROFILE_OBSERVATION_VERSION,
                    extent: point.extent,
                    searched_level,
                    selected: execution.outcome.parameters.clone(),
                    ranked,
                },
            );
            profile.trim(Some(point.extent));
        }
        Ok(execution.outcome)
    }
}
