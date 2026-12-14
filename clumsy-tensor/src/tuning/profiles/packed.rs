//! Proven model-root predictions take precedence over bounded actual-row
//! profiles. The native family projects and prepares the actual invocation.
use super::{
    ModelProfileStats,
    PredictionCoordinate,
    ProfileFamily,
    active_context,
    automatic_rows_enabled,
    current_workload,
    record_selection_at,
    update,
};

mod rows;
use crate::{
    Result,
    TuningLevel,
};
use clumsy_kernels::{
    ModuleRuntime,
    autotune::{
        AutotunableImpl,
        TuningCache,
        TuningOptions,
        profile::{
            AxisProfile,
            ProfileObservation,
            ProfilePoint,
        },
    },
    ggml::PackedRecipe,
    packed_ggml::{
        PackedAxis,
        PackedFixed,
        PackedInvocation,
        PackedKey,
    },
};
pub(super) use rows::RowsBank;
use std::{
    cell::RefCell,
    rc::{
        Rc,
        Weak,
    },
};

#[derive(Clone, Debug, Eq, PartialEq)]
struct Fixed {
    family: PackedFixed,
    rows_per_root: u64,
}
fn project(key: &PackedKey, rows_per_root: u64, root: u64) -> Option<Fixed> {
    let point = key.profile_point(PackedAxis::ActivationRows)?;
    (rows_per_root > 0 && rows_per_root.checked_mul(root) == Some(point.extent)).then_some(Fixed {
        family: point.fixed,
        rows_per_root,
    })
}
struct Binding {
    cache: Rc<RefCell<TuningCache<PackedRecipe>>>,
    fixed: Fixed,
    profile: AxisProfile<Fixed, (), PackedRecipe>,
    last: Option<PackedProfileSelection>,
    reported_evictions: u64,
}
/// Last successful invocation for one retained fixed signature. The recipe was
/// prepared for `extent`; its provenance alone determines whether it was timed.
#[derive(Clone, Debug)]
pub struct PackedProfileSelection {
    pub extent: u64,
    pub parameters: PackedRecipe,
    pub provenance: clumsy_kernels::ProfileProvenance,
}
/// Readable retained measurements; extents are the declared model root axis,
/// while the complete native fixed identity and row relation remain explicit.
#[derive(Clone, Debug)]
pub struct PackedProfileReport {
    pub fixed: PackedFixed,
    pub rows_per_root: u64,
    pub observations: Vec<ProfileObservation<PackedRecipe>>,
    pub last: Option<PackedProfileSelection>,
}
/// Automatic operation-row observations. Extents and prediction sources are
/// actual matrix M, independent of an enclosing model's token coordinate.
#[derive(Clone, Debug)]
pub struct PackedRowsReport {
    pub fixed: PackedFixed,
    pub observations: Vec<ProfileObservation<PackedRecipe>>,
    pub last: Option<PackedProfileSelection>,
}
#[derive(Default)]
pub(super) struct Bank {
    entries: Vec<Rc<RefCell<Binding>>>,
    hot: Vec<Weak<RefCell<Binding>>>,
    next: usize,
    evictions: u64,
    sample_evictions: u64,
}
const ROOT_BINDING_LIMIT: usize = 16;
impl Bank {
    pub(super) fn add_stats(&self, stats: &mut ModelProfileStats) {
        use core::mem::{
            size_of,
            size_of_val,
        };
        stats.packed_bindings += self.entries.len();
        stats.binding_evictions += self.evictions;
        stats.sample_evictions += self.sample_evictions;
        stats.estimated_bytes += self.entries.capacity() * size_of::<Rc<RefCell<Binding>>>()
            + self.hot.capacity() * size_of::<Weak<RefCell<Binding>>>();
        for binding in &self.entries {
            let binding = binding.borrow();
            let profile = binding.profile.stats();
            stats.packed_samples += profile.samples;
            stats.ranked_candidates += profile.ranked_candidates;
            stats.estimated_bytes += size_of::<RefCell<Binding>>() + 2 * size_of::<usize>() + profile.estimated_bytes
                - size_of_val(&binding.profile)
                + binding.fixed.family.format.capacity()
                + binding.profile.fixed().family.format.capacity();
        }
    }
    pub(super) fn reports(&self) -> Vec<PackedProfileReport> {
        self.entries
            .iter()
            .map(|entry| {
                let entry = entry.borrow();
                PackedProfileReport {
                    fixed: entry.fixed.family.clone(),
                    rows_per_root: entry.fixed.rows_per_root,
                    observations: entry.profile.observations().cloned().collect(),
                    last: entry.last.clone(),
                }
            })
            .collect()
    }
    pub(super) fn counts(&self) -> (usize, usize) {
        (
            self.entries.len(),
            self.entries.iter().map(|entry| entry.borrow().profile.len()).sum(),
        )
    }
    fn binding(
        &self,
        group: usize,
        cache: &Rc<RefCell<TuningCache<PackedRecipe>>>,
        fixed: Fixed,
        domain: &core::ops::RangeInclusive<u64>,
    ) -> Result<Rc<RefCell<Binding>>> {
        let matches = |entry: &Rc<RefCell<Binding>>| {
            let entry = entry.borrow();
            Rc::ptr_eq(cache, &entry.cache) && entry.fixed == fixed
        };
        if let Some(entry) = self.hot.get(group).and_then(Weak::upgrade)
            && matches(&entry)
        {
            return Ok(entry);
        }
        // This is cold binding or a real fixed-signature change. A retained
        // construction group normally reuses its direct handle above. Compatible
        // groups may share observations, as they already share exact winners.
        if let Some(entry) = self.entries.iter().find(|entry| matches(entry)) {
            return Ok(Rc::clone(entry));
        }
        // Stage without retiring useful state before successful execution.
        let profile = cache.borrow().axis_profile(fixed.clone(), (), domain.clone(), 4)?;
        Ok(Rc::new(RefCell::new(Binding {
            cache: Rc::clone(cache),
            fixed,
            profile,
            last: None,
            reported_evictions: 0,
        })))
    }

    fn retain(&mut self, group: usize, entry: &Rc<RefCell<Binding>>) {
        {
            let mut binding = entry.borrow_mut();
            let evictions = binding.profile.sample_evictions();
            self.sample_evictions = self
                .sample_evictions
                .saturating_add(evictions - binding.reported_evictions);
            binding.reported_evictions = evictions;
        }
        if !self.entries.iter().any(|stored| Rc::ptr_eq(stored, entry)) {
            if self.entries.len() == ROOT_BINDING_LIMIT {
                self.entries[self.next] = Rc::clone(entry);
                self.next = (self.next + 1) % ROOT_BINDING_LIMIT;
                self.evictions = self.evictions.saturating_add(1);
            } else {
                self.entries.push(Rc::clone(entry));
            }
        }
        if self.hot.len() <= group {
            self.hot.resize_with(group + 1, Weak::new);
        }
        self.hot[group] = Rc::downgrade(entry);
    }
}

/// # Safety
/// The caller retains the current packed invocation guards on this compatible
/// runtime. Explicit bypass already returned before constructing its invocation.
pub(in crate::tuning) unsafe fn execute_packed(
    runtime: &mut ModuleRuntime<'_>,
    cache: &Rc<RefCell<TuningCache<PackedRecipe>>>,
    invocation: &PackedInvocation,
    level: TuningLevel,
) -> Result<PackedRecipe> {
    let Some(context) = active_context() else {
        // SAFETY: no model state is consulted; these are the ordinary bindings.
        return unsafe { runtime.execute_tuned(cache, invocation, TuningOptions::new(level)) };
    };
    let workload = current_workload(&context);
    let projected = workload.as_ref().and_then(|workload| {
        let scale = workload.workload.rows.get(context.group).copied().flatten()?;
        project(&PackedRecipe::key(invocation), scale, workload.extent)
    });
    let (outcome, sparse_unavailable, coordinate) = match (&workload, projected) {
        (Some(workload), Some(fixed)) => {
            let binding = workload.workload.packed.borrow().binding(
                context.group,
                cache,
                fixed.clone(),
                &workload.workload.domain,
            )?;
            let point = ProfilePoint {
                fixed,
                axis: (),
                extent: workload.extent,
            };
            let outcome = {
                let mut binding = binding.borrow_mut();
                // SAFETY: the family projected every fixed invocation fact; the
                // declared row expression was checked above. Only the sample axis
                // changes from operation rows to this workload's actual root extent.
                let outcome = unsafe {
                    runtime.execute_profiled(
                        cache,
                        invocation,
                        &mut binding.profile,
                        &point,
                        TuningOptions::new(level),
                    )?
                };
                binding.last = Some(PackedProfileSelection {
                    extent: workload.extent,
                    parameters: outcome.parameters,
                    provenance: outcome.provenance,
                });
                outcome
            };
            workload.workload.packed.borrow_mut().retain(context.group, &binding);
            (outcome, false, PredictionCoordinate::WorkloadRoot)
        }
        _ if automatic_rows_enabled() => {
            if let Some(point) = PackedRecipe::key(invocation).profile_point(PackedAxis::ActivationRows) {
                let binding = context
                    .model
                    .0
                    .packed_rows
                    .borrow()
                    .binding(context.group, cache, &point)?;
                let outcome = {
                    let mut binding = binding.borrow_mut();
                    // SAFETY: the native family projects actual M and every
                    // fixed eligibility fact; preparation uses current resources.
                    let outcome = unsafe {
                        runtime.execute_profiled(
                            cache,
                            invocation,
                            &mut binding.profile,
                            &point,
                            TuningOptions::new(level),
                        )?
                    };
                    binding.last = Some(PackedProfileSelection {
                        extent: point.extent,
                        parameters: outcome.parameters,
                        provenance: outcome.provenance,
                    });
                    outcome
                };
                context.model.0.packed_rows.borrow_mut().retain(context.group, &binding);
                (outcome, false, PredictionCoordinate::PackedRows)
            } else {
                // SAFETY: a nonprojectable invocation keeps its ordinary exact
                // selection and the caller's live resource guards.
                let outcome = unsafe { runtime.execute_observed(cache, invocation, TuningOptions::new(level))? };
                (outcome, true, PredictionCoordinate::PackedRows)
            }
        }
        _ => {
            // This boundary disabled automatic sparse selection. Keep ordinary
            // exact/heuristic tuning when no valid root relation applies.
            // SAFETY: the caller retains the current invocation's resource
            // guards on this compatible runtime; only sparse prediction is skipped.
            let outcome = unsafe { runtime.execute_observed(cache, invocation, TuningOptions::new(level))? };
            (outcome, workload.is_some(), PredictionCoordinate::WorkloadRoot)
        }
    };
    record_selection_at(&context, ProfileFamily::PackedMatmul, outcome.provenance, coordinate);
    if sparse_unavailable {
        update(&context, ProfileFamily::PackedMatmul, |state| {
            state.counts.sparse_unavailable += 1
        });
    }
    Ok(outcome.parameters)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clumsy_compute::DType;

    fn key(rows: u64) -> PackedKey {
        PackedKey {
            format: "Q8_0".into(),
            reconstruction: DType::F32,
            dtype: DType::F32,
            len: rows * 64,
            m: rows,
            n: 64,
            k: 32,
            lhs_strides: [32, 1],
            rhs_strides: [1, 32],
            batch_rank: 0,
            rhs_offset: 0,
            axes: Box::new([]),
            alignment: [0; 3],
        }
    }

    #[test]
    fn projection_checks_the_declared_root_relation_and_preserves_family_facts() {
        let first = project(&key(64), 2, 32).unwrap();
        assert_eq!(first, project(&key(1024), 2, 512).unwrap());
        assert_eq!(first, project(&key(200), 2, 100).unwrap());
        assert!(project(&key(100), 2, 100).is_none());
        assert!(project(&key(200), 0, 100).is_none());
        assert!(project(&key(200), u64::MAX, 100).is_none());
        let mut batched = key(200);
        batched.batch_rank = 1;
        batched.axes = vec![2, 6400, 0].into_boxed_slice();
        batched.len *= 2;
        assert!(project(&batched, 2, 100).is_none());
        let mut changed = key(200);
        changed.lhs_strides = [64, 2];
        assert_ne!(first, project(&changed, 2, 100).unwrap());
        changed = key(200);
        changed.reconstruction = DType::F16;
        assert_ne!(first, project(&changed, 2, 100).unwrap());
    }

    #[test]
    fn bank_reuses_compatible_groups_and_isolates_fixed_signatures_and_buckets() -> Result<()> {
        let cache = Rc::new(RefCell::new(TuningCache::<PackedRecipe>::default()));
        let other_cache = Rc::new(RefCell::new(TuningCache::<PackedRecipe>::default()));
        let mut bank = Bank::default();
        let fixed = project(&key(64), 2, 32).unwrap();
        let gate = bank.binding(1, &cache, fixed.clone(), &(1..=512))?;
        bank.retain(1, &gate);
        let up = bank.binding(2, &cache, fixed.clone(), &(1..=512))?;
        assert!(Rc::ptr_eq(&gate, &up));
        assert!(Rc::ptr_eq(&gate, &bank.binding(1, &cache, fixed.clone(), &(1..=512))?));
        let mut down = fixed.clone();
        down.family.n = 32;
        down.family.k = 64;
        let down = bank.binding(3, &cache, down, &(1..=512))?;
        bank.retain(3, &down);
        assert!(!Rc::ptr_eq(&gate, &down));
        let other_owner = bank.binding(1, &other_cache, fixed.clone(), &(1..=512))?;
        bank.retain(1, &other_owner);
        assert!(!Rc::ptr_eq(&gate, &other_owner));
        let mut shifted = fixed;
        shifted.family.alignment[0] = 4;
        let shifted = bank.binding(1, &cache, shifted, &(1..=512))?;
        assert!(!Rc::ptr_eq(&gate, &shifted));
        bank.retain(1, &shifted);
        assert_eq!(bank.counts(), (4, 0));
        assert_eq!(bank.reports()[0].rows_per_root, 2);
        Ok(())
    }

    #[test]
    fn root_bindings_are_bounded_and_staged_until_success() -> Result<()> {
        let cache = Rc::new(RefCell::new(TuningCache::<PackedRecipe>::default()));
        let mut bank = Bank::default();
        let fixed = |n| {
            let mut fixed = project(&key(1), 1, 1).unwrap();
            fixed.family.n = n;
            fixed
        };
        let first = bank.binding(0, &cache, fixed(1), &(1..=512))?;
        let weak = Rc::downgrade(&first);
        bank.retain(0, &first);
        drop(first);
        for n in 2..=ROOT_BINDING_LIMIT as u64 {
            let entry = bank.binding(n as usize - 1, &cache, fixed(n), &(1..=512))?;
            bank.retain(n as usize - 1, &entry);
        }
        drop(bank.binding(0, &cache, fixed(1000), &(1..=512))?);
        assert_eq!((bank.entries.len(), bank.evictions), (ROOT_BINDING_LIMIT, 0));
        assert!(weak.upgrade().is_some());
        let next = bank.binding(ROOT_BINDING_LIMIT, &cache, fixed(1000), &(1..=512))?;
        bank.retain(ROOT_BINDING_LIMIT, &next);
        assert_eq!((bank.entries.len(), bank.evictions), (ROOT_BINDING_LIMIT, 1));
        assert!(weak.upgrade().is_none());
        assert!(bank.hot[0].upgrade().is_none());
        Ok(())
    }
}
