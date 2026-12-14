//! Bounded automatic profiles over the numerical family's actual row axis.
use super::{
    ModelProfileStats,
    PackedProfileSelection,
    PackedRowsReport,
};
use crate::Result;
use clumsy_kernels::{
    autotune::{
        TuningCache,
        profile::{
            AxisProfile,
            ProfilePoint,
        },
    },
    ggml::PackedRecipe,
    packed_ggml::{
        PackedAxis,
        PackedFixed,
    },
};
use std::{
    cell::RefCell,
    rc::{
        Rc,
        Weak,
    },
};

const BINDING_LIMIT: usize = 64;

pub(super) struct RowBinding {
    cache: Rc<RefCell<TuningCache<PackedRecipe>>>,
    pub profile: AxisProfile<PackedFixed, PackedAxis, PackedRecipe>,
    pub last: Option<PackedProfileSelection>,
    reported_evictions: u64,
}

/// Fixed signatures retire in insertion order. Per-site fast handles are weak,
/// so an evicted signature cannot remain alive through an idle construction site.
#[derive(Default)]
pub(in crate::tuning::profiles) struct RowsBank {
    entries: Vec<Rc<RefCell<RowBinding>>>,
    hot: Vec<Weak<RefCell<RowBinding>>>,
    next: usize,
    pub evictions: u64,
    pub sample_evictions: u64,
}
impl RowsBank {
    pub(in crate::tuning::profiles) fn add_stats(&self, stats: &mut ModelProfileStats) {
        use core::mem::{
            size_of,
            size_of_val,
        };
        stats.packed_bindings += self.entries.len();
        stats.binding_evictions += self.evictions;
        stats.sample_evictions += self.sample_evictions;
        stats.estimated_bytes += self.entries.capacity() * size_of::<Rc<RefCell<RowBinding>>>()
            + self.hot.capacity() * size_of::<Weak<RefCell<RowBinding>>>();
        for binding in &self.entries {
            let binding = binding.borrow();
            let profile = binding.profile.stats();
            stats.packed_samples += profile.samples;
            stats.ranked_candidates += profile.ranked_candidates;
            stats.estimated_bytes +=
                size_of::<RefCell<RowBinding>>() + 2 * size_of::<usize>() + profile.estimated_bytes
                    - size_of_val(&binding.profile)
                    + binding.profile.fixed().format.capacity();
        }
    }
    pub fn reports(&self) -> Vec<PackedRowsReport> {
        self.entries
            .iter()
            .map(|entry| {
                let entry = entry.borrow();
                PackedRowsReport {
                    fixed: entry.profile.fixed().clone(),
                    observations: entry.profile.observations().cloned().collect(),
                    last: entry.last.clone(),
                }
            })
            .collect()
    }

    pub(super) fn binding(
        &self,
        group: usize,
        cache: &Rc<RefCell<TuningCache<PackedRecipe>>>,
        point: &ProfilePoint<PackedFixed, PackedAxis>,
    ) -> Result<Rc<RefCell<RowBinding>>> {
        let matches = |entry: &Rc<RefCell<RowBinding>>| {
            let entry = entry.borrow();
            Rc::ptr_eq(cache, &entry.cache) && entry.profile.fixed() == &point.fixed
        };
        if let Some(entry) = self.hot.get(group).and_then(Weak::upgrade)
            && matches(&entry)
        {
            return Ok(entry);
        }
        if let Some(entry) = self.entries.iter().find(|entry| matches(entry)) {
            return Ok(Rc::clone(entry));
        }
        // Stage a new binding without evicting useful state before a successful
        // execution. No model/operation buffers are retained by this profile.
        let profile = cache
            .borrow()
            .axis_profile(point.fixed.clone(), point.axis, 1..=u64::MAX, 4)?;
        Ok(Rc::new(RefCell::new(RowBinding {
            cache: Rc::clone(cache),
            profile,
            last: None,
            reported_evictions: 0,
        })))
    }

    pub(super) fn retain(&mut self, group: usize, entry: &Rc<RefCell<RowBinding>>) {
        {
            let mut binding = entry.borrow_mut();
            let evictions = binding.profile.sample_evictions();
            self.sample_evictions = self
                .sample_evictions
                .saturating_add(evictions - binding.reported_evictions);
            binding.reported_evictions = evictions;
        }
        if !self.entries.iter().any(|stored| Rc::ptr_eq(stored, entry)) {
            if self.entries.len() == BINDING_LIMIT {
                self.entries[self.next] = Rc::clone(entry);
                self.next = (self.next + 1) % BINDING_LIMIT;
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

#[cfg(test)]
mod tests {
    use super::*;
    use clumsy_compute::DType;

    fn point(n: u64) -> ProfilePoint<PackedFixed, PackedAxis> {
        ProfilePoint {
            fixed: PackedFixed {
                format: "q8_0".into(),
                reconstruction: DType::F32,
                dtype: DType::F32,
                n,
                k: 128,
                lhs_strides: [128, 1],
                rhs_strides: [1, 128],
                rhs_offset: 0,
                alignment: [16; 3],
            },
            axis: PackedAxis::ActivationRows,
            extent: 1,
        }
    }

    #[test]
    fn bindings_are_bounded_staged_and_cannot_return_through_stale_hot_handles() -> Result<()> {
        let cache = Rc::new(RefCell::new(TuningCache::default()));
        let mut bank = RowsBank::default();
        let first = bank.binding(0, &cache, &point(1))?;
        let weak = Rc::downgrade(&first);
        bank.retain(0, &first);
        drop(first);
        for n in 2..=BINDING_LIMIT as u64 {
            let entry = bank.binding(n as usize - 1, &cache, &point(n))?;
            bank.retain(n as usize - 1, &entry);
        }
        assert_eq!((bank.entries.len(), bank.evictions), (BINDING_LIMIT, 0));
        // Creating and abandoning an uncommitted binding must not retire one.
        drop(bank.binding(BINDING_LIMIT, &cache, &point(1000))?);
        assert_eq!((bank.entries.len(), bank.evictions), (BINDING_LIMIT, 0));
        assert!(weak.upgrade().is_some());
        let entry = bank.binding(BINDING_LIMIT, &cache, &point(1000))?;
        bank.retain(BINDING_LIMIT, &entry);
        assert_eq!((bank.entries.len(), bank.evictions), (BINDING_LIMIT, 1));
        assert!(weak.upgrade().is_none(), "hot handles must not retain evicted profiles");
        assert!(bank.hot[0].upgrade().is_none());
        let revisited = bank.binding(0, &cache, &point(1))?;
        assert!(!bank.entries.iter().any(|entry| Rc::ptr_eq(entry, &revisited)));
        assert!(Rc::ptr_eq(&entry, &bank.binding(0, &cache, &point(1000))?));
        let foreign = Rc::new(RefCell::new(TuningCache::default()));
        assert!(!Rc::ptr_eq(&entry, &bank.binding(0, &foreign, &point(1000))?));
        let mut incompatible = point(1000);
        incompatible.fixed.rhs_offset = 1;
        assert!(!Rc::ptr_eq(&entry, &bank.binding(0, &cache, &incompatible)?));
        Ok(())
    }
}
