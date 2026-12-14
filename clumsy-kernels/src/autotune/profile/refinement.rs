//! Read-only preparation suggestions from one profile's measured samples.
use super::{
    PROFILE_OBSERVATION_VERSION,
    ProfileObservation,
};
use crate::TuningLevel;
use anyhow::{
    Result,
    ensure,
};
use std::{
    cmp::Reverse,
    vec::Vec,
};

/// An unmeasured integer midpoint between adjacent samples whose selected
/// recipes differ. Coordinates retain the input profile's axis, not model Q.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProfileRefinement {
    pub extent: u64,
    pub between: [u64; 2],
    /// Both endpoints were searched at this effort. Measure the suggestion at
    /// the same effort before comparing it with either endpoint.
    pub level: TuningLevel,
}

/// Suggest at most `limit` explicit preparation points, widest gaps first and
/// lower extents first on ties. Input order is irrelevant. Supply observations
/// from exactly one fixed signature, compatible cache and axis; never merge
/// operation-row and model-root reports. Duplicate extents and unmeasured or
/// unsupported observation representations return an error.
///
/// Only adjacent, equal-effort samples with different selected recipes suggest
/// a point. Unequal-effort endpoints need comparable preparation first. A gap
/// with no interior integer, or with the same recipe at both ends, adds nothing.
/// This does not assume one monotonic crossover or certify that an added sample
/// improves prediction: menus, resources and timing noise can change winners.
///
/// No profile/cache is mutated and no device work or timing runs here. Callers
/// must separately bound preparation cases/tokens and refinement rounds, retain
/// attempted extents across sample retirement, and qualify held-out queries.
pub fn suggest_refinements<'a, I: Eq + 'a>(
    observations: impl IntoIterator<Item = &'a ProfileObservation<I>>,
    limit: usize,
) -> Result<Vec<ProfileRefinement>> {
    let mut samples = observations.into_iter().collect::<Vec<_>>();
    samples.sort_unstable_by_key(|sample| sample.extent);
    ensure!(
        samples
            .iter()
            .all(|sample| sample.version == PROFILE_OBSERVATION_VERSION
                && sample.searched_level != TuningLevel::Heuristic
                && !sample.ranked.is_empty()),
        "refinement requires current measured observations"
    );
    ensure!(
        samples.windows(2).all(|pair| pair[0].extent != pair[1].extent),
        "refinement observations must belong to one profile with unique extents"
    );
    let mut suggestions = Vec::new();
    if limit == 0 {
        return Ok(suggestions);
    }
    for pair in samples.windows(2) {
        let [lower, upper] = [pair[0], pair[1]];
        let gap = upper.extent - lower.extent;
        let level = lower.searched_level.search_level();
        if gap > 1 && level == upper.searched_level.search_level() && lower.selected != upper.selected {
            suggestions.push(ProfileRefinement {
                extent: lower.extent + gap / 2,
                between: [lower.extent, upper.extent],
                level,
            });
        }
    }
    suggestions.sort_unstable_by_key(|point| (Reverse(point.between[1] - point.between[0]), point.extent));
    suggestions.truncate(limit);
    Ok(suggestions)
}
