//! An explicit operation scope for native packed matmul activation rows.
use anyhow::{
    Result,
    ensure,
};
use clumsy_kernels::{
    ModuleRuntime,
    TuningLevel,
    autotune::{
        AutotunableImpl,
        TuningCache,
        TuningOptions,
        profile::{
            AxisProfile,
            ProfileObservation,
            ProfileOutcome,
            ProfileStats,
        },
    },
    ggml::PackedRecipe,
    packed_ggml::{
        PackedAxis,
        PackedFixed,
        PackedInvocation,
    },
};
use core::{
    future::Future,
    ops::RangeInclusive,
};
use std::{
    cell::RefCell,
    rc::Rc,
};

type Profile = AxisProfile<PackedFixed, PackedAxis, PackedRecipe>;

struct State {
    domain: RangeInclusive<u64>,
    profile: Option<Profile>,
    last_outcome: Option<ProfileOutcome<PackedRecipe>>,
    sample_limit: usize,
}

/// Sparse observations for nonbatched native packed matmul `X[M,K] * W[N,K]`.
/// The first enrolled invocation binds the fixed operation signature and the
/// compatible backend/module cache. Later calls may vary only activation rows
/// within the declared domain. Incompatible shapes or owners return an error;
/// `[B,1,K]` and `[B,T,K]` are not flattened into this row profile.
///
/// Use [`with_packed_profile`] around the operation. An enabled measured tuning
/// scope records actual observations; default effort may execute a validated
/// prediction without recording the unseen extent as measured. At most four
/// recipes from neighboring samples are attempted before ordinary fallback.
/// Clones share this thread-local profile. Other operations and explicit tuning
/// bypass do not access its state. Profiles are not persisted to disk.
#[derive(Clone)]
pub struct PackedRowProfile(Rc<RefCell<State>>);

impl PackedRowProfile {
    /// Declare a nonempty positive activation-row domain without opening a
    /// device or enrolling a tuning cache.
    pub fn new(domain: RangeInclusive<u64>) -> Result<Self> {
        ensure!(
            !domain.is_empty() && *domain.start() > 0,
            "packed row profile needs a positive, nonempty domain"
        );
        Ok(Self(Rc::new(RefCell::new(State {
            domain,
            profile: None,
            last_outcome: None,
            sample_limit: 16,
        }))))
    }

    /// Bound measured anchors, including before the first operation binds this
    /// profile. Zero keeps ordinary exact tuning without sparse observations.
    pub fn set_sample_limit(&self, limit: usize) {
        let mut state = self.0.borrow_mut();
        state.sample_limit = limit;
        if let Some(profile) = &mut state.profile {
            profile.set_sample_limit(limit);
        }
    }

    /// Release observations and last-selection reporting; preserve the fixed
    /// signature, declared domain and compatible bucket binding.
    pub fn clear(&self) {
        let mut state = self.0.borrow_mut();
        if let Some(profile) = &mut state.profile {
            profile.clear();
        }
        state.last_outcome = None;
    }

    /// Return structural sample statistics once an invocation has bound this
    /// profile. Generic profile bytes exclude the fixed signature's string.
    pub fn stats(&self) -> Option<ProfileStats> {
        self.0.borrow().profile.as_ref().map(Profile::stats)
    }

    /// Snapshot the actual measured samples in increasing extent order.
    /// Each extent retains its highest effort; equal-effort searches refresh it.
    /// Prediction, heuristic and exact-cache reuse do not manufacture samples.
    pub fn observations(&self) -> Vec<ProfileObservation<PackedRecipe>> {
        self.0
            .borrow()
            .profile
            .as_ref()
            .map(|profile| profile.observations().cloned().collect())
            .unwrap_or_default()
    }

    /// The last successfully submitted profiled selection and its provenance.
    /// A bypassed or failed call leaves this value unchanged.
    pub fn last_outcome(&self) -> Option<ProfileOutcome<PackedRecipe>> {
        self.0.borrow().last_outcome.clone()
    }
}

clumsy_runtime::task_local! { static PACKED_PROFILE: PackedRowProfile; }

/// Apply a packed activation-row profile only while this future is polled.
/// Tuning effort remains controlled by `do_tuning`/`without_tuning`. Create a
/// separate profile for each fixed operation signature and compatible owner.
/// This explicit operation profile takes precedence over an enclosing model's
/// sparse profile. Model coverage still records its actual selection; prediction
/// source extents are labelled `PredictionCoordinate::PackedRows`, not root
/// workload coordinates.
pub async fn with_packed_profile<F: Future>(profile: &PackedRowProfile, forward: impl FnOnce() -> F) -> F::Output {
    PACKED_PROFILE.scope(profile.clone(), async { forward().await }).await
}

/// # Safety
/// The caller retains the current packed invocation's guards and compatible
/// execution owner through every submitted recipe. Explicit bypass has already
/// returned before entering this enabled dispatch path.
pub(crate) unsafe fn execute_packed(
    runtime: &mut ModuleRuntime<'_>,
    cache: &Rc<RefCell<TuningCache<PackedRecipe>>>,
    invocation: &PackedInvocation,
    level: TuningLevel,
) -> Result<PackedRecipe> {
    let Some(scope) = PACKED_PROFILE.try_with(Clone::clone) else {
        // SAFETY: the caller retains the same current invocation guards. The
        // enclosing model scope may select a root-coordinate profile; otherwise
        // this remains the ordinary enabled packed dispatch.
        return unsafe { super::profiles::execute_packed(runtime, cache, invocation, level) };
    };
    let point = PackedRecipe::key(invocation)
        .profile_point(PackedAxis::ActivationRows)
        .ok_or_else(|| anyhow::anyhow!("packed row profile requires a nonempty, nonbatched matrix invocation"))?;
    let mut state = scope.0.borrow_mut();
    if state.profile.is_none() {
        let mut profile = cache
            .borrow()
            .axis_profile(point.fixed.clone(), point.axis, state.domain.clone(), 4)?;
        profile.set_sample_limit(state.sample_limit);
        state.profile = Some(profile);
    }
    // SAFETY: the family projects the actual guarded invocation above. The core
    // checks the fixed signature, domain and cache identity before execution.
    let outcome = unsafe {
        runtime.execute_profiled(
            cache,
            invocation,
            state.profile.as_mut().expect("profile initialized"),
            &point,
            TuningOptions::new(level),
        )?
    };
    state.last_outcome = Some(outcome.clone());
    drop(state);
    // The explicit operation profile takes precedence over model prediction,
    // while its actual selection still contributes to model coverage.
    super::profiles::packed_outcome(outcome.provenance);
    Ok(outcome.parameters)
}
