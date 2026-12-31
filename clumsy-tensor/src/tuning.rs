//! Scope tuning policy around ordinary forward execution. Winning parameters
//! stay in the thread-local module registry after an enabled scope ends.
use crate::{
    TuningLevel,
    TuningPolicy,
};
use core::future::Future;

#[cfg(any(feature = "cuda", feature = "hip"))]
pub use clumsy_kernels::autotune::profile::{
    ProfileRefinement,
    suggest_refinements,
};

mod profiles;
pub use profiles::{
    FamilyProfileReport,
    ModelProfile,
    ModelProfileReport,
    ModelProfileStats,
    ModelTuning,
    PackedRowBinding,
    PredictionCoordinate,
    ProfileContext,
    ProfileCounts,
    ProfileFamily,
    ProfileGroupReport,
    ProfileSite,
    WorkloadLimits,
    WorkloadPartition,
    WorkloadPointReport,
    WorkloadProfile,
    WorkloadReport,
    WorkloadStep,
    with_default_workload,
    with_workload_step,
};
#[cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
pub use profiles::{
    PackedProfileReport,
    PackedProfileSelection,
    PackedRowsReport,
};
pub(crate) use profiles::{
    current_profile_site,
    observe,
    unenrolled,
};
#[cfg(any(feature = "cuda", feature = "hip"))]
pub(crate) use profiles::{
    dense_outcome,
    execute,
};

#[cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
mod packed;
#[cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
pub(crate) use packed::execute_packed;
#[cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
pub use packed::{
    PackedRowProfile,
    with_packed_profile,
};

clumsy_runtime::task_local! { static POLICY: TuningPolicy; }

/// Run `forward` once with the requested effort. The scope follows the returned
/// future across polls, not other tasks that happen to run on this thread.
/// Outside a scope, enrolled operations reuse a winner or use their heuristic.
/// Tensor and native graph capture never initiate a measured search.
pub async fn do_tuning<F: Future>(level: TuningLevel, forward: impl FnOnce() -> F) -> F::Output {
    POLICY
        .scope(TuningPolicy::Enabled(level), async { forward().await })
        .await
}

/// Execute each enrolled operation's ordinary heuristic without consulting or
/// populating tuning records. No tuning key, namespace, disk cache or timer is
/// set up. Nested scopes override this policy only while their future is polled.
pub async fn without_tuning<F: Future>(forward: impl FnOnce() -> F) -> F::Output {
    POLICY.scope(TuningPolicy::Bypass, async { forward().await }).await
}

/// Requested policy for Tensor operations. Native streams independently inhibit
/// measurement during resource recording or capture; explicit bypass survives
/// either form of capture unchanged.
pub fn requested_policy() -> TuningPolicy {
    match POLICY
        .try_with(|policy| *policy)
        .unwrap_or(TuningPolicy::Enabled(TuningLevel::Heuristic))
    {
        TuningPolicy::Bypass => TuningPolicy::Bypass,
        TuningPolicy::Enabled(_) if crate::capture::is_recording_session() => {
            TuningPolicy::Enabled(TuningLevel::Heuristic)
        }
        policy => policy,
    }
}
