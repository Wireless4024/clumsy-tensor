//! Bounded metadata retention; invocation resources never enter these maps.
use super::{
    AutotunableImpl,
    DiskCache,
    ModuleTuning,
    TuningCache,
    TuningLevel,
    TuningNamespace,
    TuningRecord,
};
use core::mem::size_of;
use std::{
    any::{
        Any,
        TypeId,
    },
    cell::RefCell,
    collections::HashMap,
    rc::Rc,
};

struct Family {
    value: Rc<dyn Any>,
    pinned: fn(&Rc<dyn Any>) -> bool,
    stats: fn(&Rc<dyn Any>) -> Option<CacheStats>,
}
pub(super) struct Families {
    caches: RefCell<HashMap<TypeId, Family>>,
    disk: Option<DiskCache>,
}
impl Families {
    pub(super) fn cache<I: AutotunableImpl + 'static>(&self) -> Rc<RefCell<TuningCache<I>>>
    where
        I::Key: 'static,
    {
        self.caches
            .borrow_mut()
            .entry(TypeId::of::<I>())
            .or_insert_with(|| Family {
                value: Rc::new(RefCell::new(TuningCache::<I> {
                    disk: self.disk.clone(),
                    ..TuningCache::default()
                })),
                pinned: |value| {
                    Rc::strong_count(value) > 1
                        || value
                            .downcast_ref::<RefCell<TuningCache<I>>>()
                            .unwrap()
                            .try_borrow()
                            .map_or(true, |cache| {
                                cache
                                    .profile_scope
                                    .get()
                                    .is_some_and(|scope| Rc::strong_count(scope) > 1)
                            })
                },
                stats: |value| {
                    value
                        .downcast_ref::<RefCell<TuningCache<I>>>()
                        .unwrap()
                        .try_borrow()
                        .ok()
                        .map(|cache| cache.stats())
                },
            })
            .value
            .clone()
            .downcast()
            .expect("family TypeId must match its tuning cache")
    }
}

struct NamespaceEntry {
    module: ModuleTuning,
    serial: u64,
}
struct Registry {
    entries: HashMap<TuningNamespace, NamespaceEntry>,
    idle_limit: usize,
    serial: u64,
    evictions: u64,
}
impl Default for Registry {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            idle_limit: 32,
            serial: 0,
            evictions: 0,
        }
    }
}
std::thread_local! { static MODULES: RefCell<Registry> = RefCell::default(); }

fn pinned(module: &ModuleTuning) -> bool {
    Rc::strong_count(&module.0) > 1
        || module.0.caches.try_borrow().map_or(true, |caches| {
            caches.values().any(|family| (family.pinned)(&family.value))
        })
}
impl Registry {
    fn collect(&mut self, keep_idle: usize) {
        let idle = self.entries.values().filter(|entry| !pinned(&entry.module)).count();
        for _ in keep_idle..idle {
            let oldest = self
                .entries
                .values()
                .filter(|entry| !pinned(&entry.module))
                .map(|entry| entry.serial)
                .min()
                .unwrap();
            self.entries
                .extract_if(|_, entry| entry.serial == oldest && !pinned(&entry.module))
                .next();
            self.evictions = self.evictions.saturating_add(1);
        }
        self.entries.shrink_to_fit();
    }
}

pub(super) fn module(namespace: TuningNamespace) -> ModuleTuning {
    MODULES.with_borrow_mut(|registry| {
        let serial = registry.serial;
        registry.serial = registry.serial.saturating_add(1);
        let module = registry
            .entries
            .entry(namespace)
            .or_insert_with_key(|namespace| NamespaceEntry {
                module: ModuleTuning(Rc::new(Families {
                    caches: RefCell::default(),
                    disk: DiskCache::from_env(namespace),
                })),
                serial,
            })
            .module
            .clone();
        // Clone first: the namespace being enrolled is live during collection.
        registry.collect(registry.idle_limit);
        module
    })
}

/// Thread-local registry ownership. Live module, typed-cache and profile handles
/// pin identity, so `namespaces` may exceed the idle limit. Busy buckets are
/// counted but omitted from record/byte totals. Bytes are known structural
/// storage plus family heap hooks, not an allocator measurement.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NamespaceStats {
    pub idle_limit: usize,
    pub namespaces: usize,
    pub pinned_namespaces: usize,
    pub families: usize,
    pub busy_families: usize,
    pub records: usize,
    pub disk_misses: usize,
    pub evictions: u64,
    pub estimated_bytes: usize,
}
impl ModuleTuning {
    /// Bound unused namespaces at enrollment and explicit collection boundaries.
    /// Live typed caches and profile tokens retain shared identity even when
    /// their ModuleTuning handle has been dropped. Default: 32 idle namespaces.
    pub fn set_idle_namespace_limit(limit: usize) {
        MODULES.with_borrow_mut(|registry| {
            registry.idle_limit = limit;
            registry.collect(limit);
        });
    }

    /// Drop every currently unused namespace and release registry capacity.
    /// This never invalidates a live cache, profile or prepared invocation.
    pub fn clear_unused_namespaces() {
        MODULES.with_borrow_mut(|registry| registry.collect(0));
    }

    pub fn namespace_stats() -> NamespaceStats {
        MODULES.with_borrow(|registry| {
            let mut stats = NamespaceStats {
                idle_limit: registry.idle_limit,
                namespaces: registry.entries.len(),
                evictions: registry.evictions,
                estimated_bytes: size_of::<Registry>()
                    + registry.entries.capacity() * (size_of::<(TuningNamespace, NamespaceEntry)>() + 1),
                ..NamespaceStats::default()
            };
            for (namespace, entry) in &registry.entries {
                stats.pinned_namespaces += usize::from(pinned(&entry.module));
                stats.estimated_bytes += namespace.compatibility.len()
                    + namespace.executable.len()
                    + size_of::<Families>()
                    + 2 * size_of::<usize>()
                    + entry.module.0.disk.as_ref().map_or(0, DiskCache::heap_bytes);
                let caches = entry.module.0.caches.borrow();
                stats.families += caches.len();
                stats.estimated_bytes += caches.capacity() * (size_of::<(TypeId, Family)>() + 1);
                for family in caches.values() {
                    if let Some(cache) = (family.stats)(&family.value) {
                        stats.records += cache.records;
                        stats.disk_misses += cache.disk_misses;
                        stats.estimated_bytes += cache.estimated_bytes + 2 * size_of::<usize>();
                    } else {
                        stats.busy_families += 1;
                    }
                }
            }
            stats
        })
    }
}

/// Per-family retained metadata limits. Zero disables retention of that kind;
/// it does not disable execution, measurement or best-effort disk persistence.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CacheLimits {
    pub records: usize,
    pub disk_misses: usize,
}
impl Default for CacheLimits {
    fn default() -> Self {
        Self {
            records: 1024,
            disk_misses: 256,
        }
    }
}

/// A cold snapshot of this typed bucket, excluding external profiles and all
/// backend/invocation resources. Bytes estimate inline map storage plus family
/// heap hooks; allocator bookkeeping and unreported generic payloads are excluded.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CacheStats {
    pub limits: CacheLimits,
    pub records: usize,
    /// Heuristic, Plans and Parameters respectively.
    pub records_by_effort: [usize; 3],
    pub disk_misses: usize,
    pub record_evictions: u64,
    pub lookup_evictions: u64,
    pub skipped_records: u64,
    pub estimated_bytes: usize,
}

pub(super) struct Cached<I> {
    pub record: TuningRecord<I>,
    // This retained search had one candidate after profile augmentation.
    // Disk records carry no such proof and enter with false.
    pub singleton: bool,
    serial: u64,
}

impl<I: AutotunableImpl> TuningCache<I> {
    pub fn limits(&self) -> CacheLimits {
        self.limits
    }

    /// Apply limits immediately. Retire lower effort first, then insertion age.
    /// Hot lookups do not write recency metadata. External profiles keep their
    /// binding and current prepared invocations own their resources separately.
    pub fn set_limits(&mut self, limits: CacheLimits) {
        self.limits = limits;
        while self.winners.len() > limits.records {
            self.evict_record();
        }
        while self.disk_misses.len() > limits.disk_misses {
            self.evict_disk_miss();
        }
        self.winners.shrink_to_fit();
        self.disk_misses.shrink_to_fit();
    }

    pub fn stats(&self) -> CacheStats {
        let mut records_by_effort = [0; 3];
        for stored in self.winners.values() {
            records_by_effort[stored.record.searched_level.search_level() as usize] += 1;
        }
        CacheStats {
            limits: self.limits,
            records: self.winners.len(),
            records_by_effort,
            disk_misses: self.disk_misses.len(),
            record_evictions: self.record_evictions,
            lookup_evictions: self.lookup_evictions,
            skipped_records: self.skipped_records,
            estimated_bytes: size_of::<Self>()
                + self.disk.as_ref().map_or(0, DiskCache::heap_bytes)
                + self.winners.capacity() * (size_of::<(I::Key, Cached<I>)>() + 1)
                + self.disk_misses.capacity() * (size_of::<(I::Key, u64)>() + 1)
                + self
                    .winners
                    .iter()
                    .map(|(key, value)| I::key_heap_bytes(key) + value.record.parameters.heap_bytes())
                    .sum::<usize>()
                + self.disk_misses.keys().map(I::key_heap_bytes).sum::<usize>(),
        }
    }

    fn serial(&mut self) -> u64 {
        let serial = self.next_record;
        self.next_record = self.next_record.saturating_add(1);
        serial
    }

    fn evict_record(&mut self) {
        let Some(priority) = self
            .winners
            .values()
            .map(|stored| (stored.record.searched_level, stored.serial))
            .min()
        else {
            return;
        };
        self.winners
            .extract_if(|_, stored| (stored.record.searched_level, stored.serial) == priority)
            .next();
        self.record_evictions = self.record_evictions.saturating_add(1);
    }

    fn evict_disk_miss(&mut self) {
        let Some(oldest) = self.disk_misses.values().copied().min() else {
            return;
        };
        self.disk_misses.extract_if(|_, serial| *serial == oldest).next();
        self.lookup_evictions = self.lookup_evictions.saturating_add(1);
    }

    pub(super) fn retain_record(&mut self, key: I::Key, record: TuningRecord<I>, singleton: bool) {
        // A measured result can have been published even if memory admission
        // is refused. An unretained heuristic must keep known disk absence.
        if record.searched_level > TuningLevel::Heuristic {
            self.disk_misses.remove(&key);
        }
        if self.limits.records == 0 {
            self.skipped_records = self.skipped_records.saturating_add(1);
            return;
        }
        if !self.winners.contains_key(&key) && self.winners.len() >= self.limits.records {
            let lowest = self
                .winners
                .values()
                .map(|value| value.record.searched_level)
                .min()
                .unwrap();
            if lowest > record.searched_level {
                self.skipped_records = self.skipped_records.saturating_add(1);
                return;
            }
            self.evict_record();
        }
        let serial = self.serial();
        self.disk_misses.remove(&key);
        self.winners.insert(
            key,
            Cached {
                record,
                singleton,
                serial,
            },
        );
    }

    pub(super) fn retain_disk_miss(&mut self, key: I::Key) {
        if self.limits.disk_misses == 0 || self.disk_misses.contains_key(&key) {
            return;
        }
        if self.disk_misses.len() >= self.limits.disk_misses {
            self.evict_disk_miss();
        }
        let serial = self.serial();
        self.disk_misses.insert(key, serial);
    }
}
