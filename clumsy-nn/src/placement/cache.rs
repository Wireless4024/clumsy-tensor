//! Immutable demand cache. Admission is atomic at group granularity.
use super::{
    Group,
    Runtime,
    blocks::Block,
};
use crate::{
    Device,
    Result,
    Tensor,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_tensor::{
    StorageFormat,
    TensorPool,
};
use futures_util::FutureExt;
use serde::Serialize;

#[derive(Clone)]
pub(super) enum HostWeight {
    Bytes(std::rc::Rc<dyn AsRef<[u8]>>),
    #[cfg(any(feature = "cuda", feature = "hip"))]
    Pinned(clumsy_tensor::PinnedTensor),
}
impl HostWeight {
    fn new(bytes: Vec<u8>, format: StorageFormat, dims: &[usize], device: &Device, pin: bool) -> Result<Self> {
        #[cfg(any(feature = "cuda", feature = "hip"))]
        if pin && !matches!(device, Device::Cpu) {
            return Ok(Self::Pinned(clumsy_tensor::PinnedTensor::from_le_bytes(
                &bytes, format, dims, device,
            )?));
        }
        let _ = (format, dims, device, pin);
        // The reusable source buffer can exceed this weight's admitted extent.
        Ok(Self::Bytes(std::rc::Rc::new(bytes.into_boxed_slice())))
    }
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Bytes(bytes) => bytes.as_ref().as_ref(),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            Self::Pinned(value) => value.as_bytes(),
        }
    }
    fn idle(&self) -> bool {
        match self {
            Self::Bytes(_) => true,
            #[cfg(any(feature = "cuda", feature = "hip"))]
            Self::Pinned(value) => value.is_unique(),
        }
    }
    async fn load(
        &self,
        pool: &TensorPool,
        format: StorageFormat,
        dims: &[usize],
        device: &Device,
        capacity: usize,
        available: usize,
    ) -> Result<Tensor> {
        #[cfg(any(feature = "cuda", feature = "hip"))]
        if let Self::Pinned(value) = self
            && value.device().same_device(device)
        {
            return pool.load_pinned_capacity(value, capacity, available);
        }
        pool.load_bytes_capacity(self.bytes(), format, dims, device, capacity, available)
            .await
    }
}

/// Capacity is the only admission failure that optional read-ahead may decline.
#[derive(Debug)]
pub(crate) struct AdmissionBlocked;
impl std::fmt::Display for AdmissionBlocked {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("streamed group admission blocked by active, pending, escaped or protected weights; release leases before retrying")
    }
}
impl std::error::Error for AdmissionBlocked {}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidencyState {
    Absent,
    Reserved,
    Loading,
    Ready,
    InUse,
    Evictable,
    Failed,
}
#[derive(Clone)]
pub(super) struct Replica {
    pub tensor: Option<Tensor>,
    pub generation: u64,
    pub state: ResidencyState,
    pub last_used: u64,
    pub loads: u64,
    pub protected: bool,
    pub pending: std::rc::Weak<super::loading::Pending>,
}
impl Default for Replica {
    fn default() -> Self {
        Self {
            tensor: None,
            generation: 0,
            state: ResidencyState::Absent,
            last_used: 0,
            loads: 0,
            protected: false,
            pending: std::rc::Weak::new(),
        }
    }
}
impl Replica {
    pub(super) fn reserve(&mut self) -> Result<u64> {
        ensure!(
            self.tensor.is_none() && self.state == ResidencyState::Absent,
            "replica is already reserved"
        );
        self.generation = self.generation.checked_add(1).context("replica generation overflow")?;
        self.state = ResidencyState::Reserved;
        Ok(self.generation)
    }
    pub(super) fn check_publish(&self, ticket: u64) -> Result<()> {
        ensure!(
            self.generation == ticket && self.state == ResidencyState::Loading && self.tensor.is_none(),
            "stale replica load completion"
        );
        Ok(())
    }
}
#[derive(Clone, Debug, Serialize)]
pub struct CacheEntry {
    pub name: std::rc::Rc<str>,
    pub owner: String,
    pub state: ResidencyState,
    pub bytes: u64,
    pub generation: u64,
}
#[derive(Clone, Debug, Serialize)]
pub struct CacheStats {
    pub allocated_bytes: Vec<u64>,
    pub peak_allocated_bytes: Vec<u64>,
    pub reserved_bytes: Vec<u64>,
    pub idle_bytes: Vec<u64>,
    pub reused_allocations: usize,
    pub host_bytes: u64,
    pub peak_host_bytes: u64,
    pub staging_bytes: u64,
    pub hit_bytes: u64,
    pub miss_bytes: u64,
    pub host_hit_bytes: u64,
    pub evictions: u64,
    pub evicted_bytes: u64,
    pub reloads: u64,
    pub blocked_admissions: u64,
}
pub(super) struct Cache {
    pub pools: Vec<TensorPool>,
    pub budgets: Vec<u64>,
    pub protected_bytes: Vec<u64>,
    pub stats: CacheStats,
    pub host_limit: u64,
    pub pin_host_cache: bool,
    pub source_buffer: Vec<u8>,
    pub clock: u64,
    pub staging_limit: Option<u64>,
    pub synchronous_staging: u64,
    pub loading_bytes: Vec<u64>,
}
impl Cache {
    pub fn new(count: usize) -> Self {
        Self {
            pools: (0..count).map(|_| TensorPool::new(0)).collect(),
            budgets: vec![0; count],
            protected_bytes: vec![0; count],
            stats: CacheStats {
                allocated_bytes: vec![0; count],
                peak_allocated_bytes: vec![0; count],
                reserved_bytes: vec![0; count],
                idle_bytes: vec![0; count],
                reused_allocations: 0,
                host_bytes: 0,
                peak_host_bytes: 0,
                staging_bytes: 0,
                hit_bytes: 0,
                miss_bytes: 0,
                host_hit_bytes: 0,
                evictions: 0,
                evicted_bytes: 0,
                reloads: 0,
                blocked_admissions: 0,
            },
            host_limit: 0,
            pin_host_cache: false,
            source_buffer: Vec::new(),
            clock: 0,
            staging_limit: None,
            synchronous_staging: 0,
            loading_bytes: vec![0; count],
        }
    }
    pub fn snapshot(&self, blocks: &[Block]) -> CacheStats {
        let mut stats = self.stats.clone();
        stats.reused_allocations = 0;
        for (owner, pool) in self.pools.iter().enumerate() {
            let pool = pool.stats();
            stats.idle_bytes[owner] = pool.cached_bytes as u64;
            stats.allocated_bytes[owner] = live_bytes(blocks, owner) + stats.idle_bytes[owner];
            stats.reused_allocations += pool.hits;
            stats.allocated_bytes[owner] += self.loading_bytes[owner];
        }
        stats.staging_bytes = self.source_buffer.len() as u64;
        stats
    }
}
pub(super) fn live_bytes(blocks: &[Block], owner: usize) -> u64 {
    blocks
        .iter()
        .filter(|block| block.owner == owner && block.replica.tensor.is_some())
        .map(|block| block.bytes as u64)
        .sum()
}
fn active(groups: &[Group], block: usize, owner: usize) -> bool {
    groups
        .iter()
        .any(|g| g.owner == owner && (g.active != 0 || g.waiting != 0) && g.blocks.contains(&block))
}
pub(super) fn evictable(blocks: &[Block], groups: &[Group], block: usize, owner: usize) -> bool {
    let slot = &blocks[block].replica;
    blocks[block].owner == owner
        && !slot.protected
        && !active(groups, block, owner)
        && slot.tensor.as_ref().is_some_and(Tensor::is_storage_unique)
}
impl Runtime {
    pub(super) fn configure_cache(
        &mut self,
        owners: &[super::PlacementOwner],
        budgets: &[u64],
        host_limit: u64,
        pin_host_cache: bool,
        staging_limit: Option<u64>,
    ) -> Result<()> {
        let mut largest = 0;
        let mut upload = 0;
        for block in &self.blocks {
            largest = largest.max(block.used);
            let device = &owners[block.owner].device;
            if device.provider_owner().is_some() {
                // Dynamic imports hold the zero-extended block alongside the
                // owned upload copy. Both include the fixed-capacity tail.
                let bytes = block.bytes.checked_mul(2).context("provider upload staging overflow")?;
                upload = upload.max(bytes);
            } else if !matches!(device, Device::Cpu) {
                upload = upload.max(block.used);
            }
        }
        let stage = largest.checked_add(upload).context("staging reservation overflow")?;
        let stage = if cfg!(target_endian = "big") {
            stage
                .checked_add(largest)
                .context("native byte conversion extent overflow")?
        } else {
            stage
        };
        let synchronous_staging = stage as u64;
        let stage = if let Some(loading) = &self.loading {
            if host_limit != 0 {
                let payload = self
                    .blocks
                    .iter()
                    .try_fold(0u64, |n, b| n.checked_add(b.used as u64))
                    .context("host payload extent overflow")?;
                ensure!(
                    payload <= host_limit,
                    "retained loader source needs {payload} bytes, host limit is {host_limit}; select disk mode explicitly for bounded staging"
                );
            }
            loading.validate(&self.groups, &self.entries, host_limit != 0)?
        } else {
            stage
        };
        if let Some(limit) = staging_limit {
            ensure!(
                stage as u64 <= limit,
                "source/upload staging needs {stage} bytes, limit is {limit}"
            );
        }
        let mut protected = vec![0u64; owners.len()];
        for block in &self.blocks {
            if block.replica.protected {
                protected[block.owner] = protected[block.owner]
                    .checked_add(block.bytes as u64)
                    .context("protected block extent overflow")?;
            }
        }
        for (owner, &bytes) in protected.iter().enumerate() {
            ensure!(
                bytes <= budgets[owner],
                "protected resident/deferred weights exceed owner budget"
            );
            for group in self.groups.iter().filter(|g| g.owner == owner) {
                let extra = group
                    .blocks
                    .iter()
                    .filter(|&&block| !self.blocks[block].replica.protected)
                    .try_fold(0u64, |n, &block| {
                        n.checked_add(self.blocks[block].bytes as u64)
                            .context("group block extent overflow")
                    })?;
                ensure!(
                    extra <= budgets[owner] - bytes,
                    "group plus protected weight blocks exceeds owner budget (including padding)"
                );
            }
        }
        // Commit configuration only after all checks; no payload or pool allocation.
        self.cache.protected_bytes = protected;
        for (owner, &budget) in budgets.iter().enumerate() {
            self.cache.pools[owner].set_limit(usize::try_from(budget)?);
        }
        self.cache.budgets = budgets.to_vec();
        self.cache.host_limit = host_limit;
        self.cache.pin_host_cache = pin_host_cache;
        self.cache.staging_limit = staging_limit;
        self.cache.synchronous_staging = synchronous_staging;
        Ok(())
    }
    pub(super) fn evict_blocks(&mut self, blocks: &[usize], owner: usize, device: &Device) -> Result<()> {
        if blocks.is_empty() {
            return Ok(());
        }
        // Escaped handles may have submitted work after their original group ended.
        // Prove completion before returning any now-unique backing to TensorPool.
        super::drain_owner(device)?;
        for &block in blocks {
            ensure!(
                evictable(&self.blocks, &self.groups, block, owner),
                "weight block is no longer evictable"
            );
            let value = &mut self.blocks[block];
            drop(value.replica.tensor.take());
            value.replica.state = ResidencyState::Absent;
            self.cache.stats.evictions += 1;
            self.cache.stats.evicted_bytes += value.bytes as u64;
        }
        Ok(())
    }
    pub(super) fn trim(&mut self, owner: usize, device: &Device) -> Result<()> {
        self.ready()?;
        let blocks = (0..self.blocks.len())
            .filter(|&i| evictable(&self.blocks, &self.groups, i, owner))
            .collect::<Vec<_>>();
        if let Err(error) = self.evict_blocks(&blocks, owner, device) {
            self.failure = Some(format!("eviction completion: {error:#}"));
            return Err(error);
        }
        self.cache.pools[owner].clear();
        Ok(())
    }
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "placement.prepare_group"))]
    pub(super) async fn prepare_group(&mut self, id: usize, device: &Device) -> Result<()> {
        self.ready()?;
        let owner = self.groups[id].owner;
        let required = self.groups[id].blocks.clone();
        log::trace!(
            "group_prepare_begin group={id} owner={owner} device={device:?} blocks={}",
            required.len()
        );
        let absent = required.iter().any(|&i| self.blocks[i].replica.tensor.is_none());
        ensure!(
            !absent || self.loading.is_none(),
            "group is not ready; acquire it through its WeightLoader before synchronous execution"
        );
        if absent && let Some(limit) = self.cache.staging_limit {
            ensure!(
                self.cache.synchronous_staging <= limit,
                "synchronous source/upload staging exceeds the configured limit"
            );
        }
        let missing = self.admit_group(id, device)?;
        let missing_bytes = missing.iter().map(|&i| self.blocks[i].bytes as u64).sum::<u64>();
        if !missing.is_empty() {
            log::debug!(
                "group_loading group={id} owner={owner} blocks={} bytes={missing_bytes}",
                missing.len()
            );
            let mut tickets = Vec::new();
            for &block in &missing {
                tickets.push((block, self.blocks[block].replica.reserve()?));
            }
            self.cache.stats.reserved_bytes[owner] = missing_bytes;
            // Loading is the cold arm of every group acquisition. The erased
            // future keeps the archive and file-system futures out of the
            // layout of each forward future that can reach this group.
            let loaded = async {
                let mut loaded = Vec::new();
                let mut pending = 0u64;
                for (block, ticket) in tickets.iter().copied() {
                    self.blocks[block].replica.state = ResidencyState::Loading;
                    let available = self.cache.budgets[owner] - live_bytes(&self.blocks, owner) - pending;
                    let value = self.load_cached(block, device, available).await?;
                    pending += self.blocks[block].bytes as u64;
                    let allocated =
                        live_bytes(&self.blocks, owner) + pending + self.cache.pools[owner].stats().cached_bytes as u64;
                    ensure!(allocated <= self.cache.budgets[owner], "physical cache budget exceeded");
                    self.cache.stats.peak_allocated_bytes[owner] =
                        self.cache.stats.peak_allocated_bytes[owner].max(allocated);
                    loaded.push((block, ticket, value));
                }
                // Uploads precede consumers on this owner stream. The outer
                // execution lease proves completion before eviction/reuse.
                for (block, ticket, _) in &loaded {
                    self.blocks[*block].replica.check_publish(*ticket)?;
                }
                Ok::<_, crate::Error>(loaded)
            }
            .boxed_local()
            .await;
            self.cache.stats.reserved_bytes[owner] = 0;
            match loaded {
                Ok(loaded) => {
                    for (block, _, tensor) in loaded {
                        let slot = &mut self.blocks[block].replica;
                        if slot.loads != 0 {
                            self.cache.stats.reloads += 1;
                        }
                        slot.loads += 1;
                        slot.tensor = Some(tensor);
                        slot.state = ResidencyState::Ready;
                    }
                    self.loaded_groups += 1;
                }
                Err(error) => {
                    for (block, _) in tickets {
                        self.blocks[block].replica.state = ResidencyState::Failed;
                    }
                    self.failure = Some(format!("group load: {error:#}"));
                    return Err(error);
                }
            }
        }
        for block in required {
            self.blocks[block].replica.last_used = self.cache.clock;
        }
        log::trace!("group_prepare_done group={id} owner={owner}");
        Ok(())
    }
    /// Admission/eviction is decided before touching any source. Shared pending
    /// blocks reserve capacity once; groups waiting for them protect ready siblings.
    pub(super) fn admit_group(&mut self, id: usize, device: &Device) -> Result<Vec<usize>> {
        self.ready()?;
        let owner = self.groups[id].owner;
        let required = &self.groups[id].blocks;
        let missing = required
            .iter()
            .copied()
            .filter(|&i| {
                let slot = &self.blocks[i].replica;
                slot.tensor.is_none() && slot.state == ResidencyState::Absent
            })
            .collect::<Vec<_>>();
        let missing_bytes = missing.iter().map(|&i| self.blocks[i].bytes as u64).sum::<u64>();
        let hit_bytes = required
            .iter()
            .filter(|&&i| self.blocks[i].replica.tensor.is_some())
            .map(|&i| self.blocks[i].bytes as u64)
            .sum::<u64>();
        let future_protected = self
            .blocks
            .iter()
            .enumerate()
            .filter(|(i, block)| {
                let slot = &block.replica;
                block.owner == owner
                    && slot.protected
                    && slot.tensor.is_none()
                    && slot.state == ResidencyState::Absent
                    && !missing.contains(i)
            })
            .map(|(_, block)| block.bytes as u64)
            .sum::<u64>();
        let mut needed = live_bytes(&self.blocks, owner)
            .checked_add(self.cache.stats.reserved_bytes[owner])
            .and_then(|n| n.checked_add(missing_bytes))
            .and_then(|n| n.checked_add(future_protected))
            .context("admission byte overflow")?;
        let mut candidates = if self.units.is_empty() {
            (0..self.blocks.len())
                .filter(|i| !required.contains(i) && evictable(&self.blocks, &self.groups, *i, owner))
                .map(|i| vec![i])
                .collect::<Vec<_>>()
        } else {
            self.units
                .iter()
                .filter_map(|&id| {
                    let group = &self.groups[id];
                    if group.owner != owner {
                        return None;
                    }
                    // Incoming aliases retain their canonical backing; only the
                    // outgoing unit's remaining backing needs to be evicted.
                    let unit = group
                        .blocks
                        .iter()
                        .copied()
                        .filter(|&i| !self.blocks[i].replica.protected && !required.contains(&i))
                        .collect::<Vec<_>>();
                    if unit.iter().any(|&i| {
                        self.blocks[i].replica.state != ResidencyState::Absent
                            && !evictable(&self.blocks, &self.groups, i, owner)
                    }) {
                        return None;
                    }
                    let ready = unit
                        .into_iter()
                        .filter(|&i| self.blocks[i].replica.tensor.is_some())
                        .collect::<Vec<_>>();
                    (!ready.is_empty()).then_some(ready)
                })
                .collect::<Vec<_>>()
        };
        candidates.sort_by_key(|unit| {
            (
                unit.iter()
                    .map(|&i| self.blocks[i].replica.last_used)
                    .max()
                    .unwrap_or(0),
                unit[0],
            )
        });
        let fits_slots = |evictions: &[usize]| {
            let Some((slot_owner, limit)) = self.rolling_slots.filter(|(o, _)| *o == owner) else {
                return true;
            };
            let count = self
                .units
                .iter()
                .filter(|&&id| {
                    let group = &self.groups[id];
                    if group.owner != slot_owner {
                        return false;
                    }
                    // Shared canonical backing can make several logical units ready
                    // at once. It is charged by byte admission, not duplicate slots.
                    let independent = group.blocks.iter().any(|&block| {
                        !self.blocks[block].replica.protected
                            && !self
                                .units
                                .iter()
                                .any(|&other| other != id && self.groups[other].blocks.contains(&block))
                    });
                    if !independent {
                        return false;
                    }
                    let mut blocks = group
                        .blocks
                        .iter()
                        .copied()
                        .filter(|&i| !self.blocks[i].replica.protected)
                        .peekable();
                    blocks.peek().is_some()
                        && blocks.all(|i| {
                            let slot = &self.blocks[i].replica;
                            !evictions.contains(&i)
                                && (required.contains(&i)
                                    || slot.tensor.is_some()
                                    || matches!(slot.state, ResidencyState::Reserved | ResidencyState::Loading))
                        })
                })
                .count();
            count <= limit
        };
        let mut evictions = Vec::new();
        for unit in candidates {
            if needed <= self.cache.budgets[owner] && fits_slots(&evictions) {
                break;
            }
            for block in unit {
                if !evictions.contains(&block) {
                    needed -= self.blocks[block].bytes as u64;
                    evictions.push(block);
                }
            }
        }
        if needed > self.cache.budgets[owner] || !fits_slots(&evictions) {
            self.cache.stats.blocked_admissions += 1;
            return Err(AdmissionBlocked.into());
        }
        if let Err(error) = self.evict_blocks(&evictions, owner, device) {
            self.failure = Some(format!("eviction completion: {error:#}"));
            return Err(error);
        }
        self.cache.clock = self.cache.clock.checked_add(1).context("cache recency overflow")?;
        self.cache.stats.hit_bytes += hit_bytes;
        self.cache.stats.miss_bytes += missing_bytes;
        Ok(missing)
    }
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "placement.load_weight"))]
    async fn load_cached(&mut self, block: usize, device: &Device, available: u64) -> Result<Tensor> {
        let value = &self.blocks[block];
        let owner = value.owner;
        let count = value.used;
        let capacity = value.bytes;
        let packed = value.packed;
        let format = value.format(&self.entries);
        let shape = value.shape(&self.entries).into_owned();
        let first = value.members[0];
        let info = self.entries[first].info.clone();
        let source = self.entries[first].source.clone();
        let started = log::log_enabled!(log::Level::Trace).then(std::time::Instant::now);
        log::trace!(
            "weight_load_begin weight={} owner={owner} device={device:?} bytes={count} capacity={capacity} host_hit={}",
            info.name,
            self.blocks[block].host.is_some()
        );
        let pool = &self.cache.pools[owner];
        let value = if let Some(bytes) = &self.blocks[block].host {
            self.cache.stats.host_hit_bytes += count as u64;
            log::trace!("weight_upload_begin weight={} host_hit=true", info.name);
            bytes
                .load(pool, format, &shape, device, capacity, usize::try_from(available)?)
                .await?
        } else {
            // Retention takes this buffer. A replacement needs only the current
            // block, not the model's largest weight; unretained buffers can grow.
            if self.cache.source_buffer.len() < count {
                log::trace!("weight_staging_begin weight={} bytes={count}", info.name);
                crate::model::archive::resize_scratch(&mut self.cache.source_buffer, count)?;
                log::trace!(
                    "weight_staging_done weight={} elapsed_ms={:?}",
                    info.name,
                    started.map(|time| time.elapsed().as_millis())
                );
            }
            log::trace!("weight_read_begin weight={} bytes={count} packed={packed}", info.name);
            if packed {
                self.cache.source_buffer[..count].fill(0);
                for &entry in &self.blocks[block].members {
                    let value = &self.entries[entry];
                    let offset = value.slots[owner].expect("packed source slot").offset;
                    self.source
                        .read_value_at(&value.source, &mut self.cache.source_buffer, offset)
                        .await?;
                    value.info.storage_format().validate_bytes(
                        &self.cache.source_buffer[offset..offset + value.source.len()],
                        &value.info.shape,
                    )?;
                }
            } else {
                self.source
                    .read_value_at(&source, &mut self.cache.source_buffer, 0)
                    .await?;
                format.validate_bytes(&self.cache.source_buffer[..source.len()], &shape)?;
            }
            log::trace!(
                "weight_read_done weight={} elapsed_ms={:?}",
                info.name,
                started.map(|time| time.elapsed().as_millis())
            );
            if count != 0 && count as u64 <= self.cache.host_limit {
                while self.cache.stats.host_bytes + count as u64 > self.cache.host_limit {
                    let victim = self
                        .blocks
                        .iter()
                        .enumerate()
                        .filter(|(_, block)| block.host.is_some())
                        .min_by_key(|(_, block)| block.host_age)
                        .map(|(i, _)| i)
                        .context("host cache accounting mismatch")?;
                    // Apply backpressure only when the host budget needs these
                    // bytes. Detached uploads otherwise retain their own source.
                    log::trace!("weight_host_evict_begin weight={} victim_block={victim}", info.name);
                    while !self.blocks[victim].host.as_ref().unwrap().idle() {
                        clumsy_runtime::yield_now().await;
                    }
                    self.cache.stats.host_bytes -= self.blocks[victim].host.take().unwrap().bytes().len() as u64;
                    log::trace!("weight_host_evict_done weight={} victim_block={victim}", info.name);
                }
                log::trace!(
                    "weight_host_retain_begin weight={} pin={}",
                    info.name,
                    self.cache.pin_host_cache
                );
                let mut bytes = core::mem::take(&mut self.cache.source_buffer);
                bytes.truncate(count);
                self.blocks[block].host = Some(HostWeight::new(
                    bytes,
                    format,
                    &shape,
                    device,
                    self.cache.pin_host_cache,
                )?);
                log::trace!(
                    "weight_host_retain_done weight={} elapsed_ms={:?}",
                    info.name,
                    started.map(|time| time.elapsed().as_millis())
                );
                self.cache.stats.host_bytes += count as u64;
                self.cache.stats.peak_host_bytes = self.cache.stats.peak_host_bytes.max(self.cache.stats.host_bytes);
                log::trace!("weight_upload_begin weight={} host_hit=false", info.name);
                self.blocks[block]
                    .host
                    .as_ref()
                    .unwrap()
                    .load(pool, format, &shape, device, capacity, usize::try_from(available)?)
                    .await?
            } else {
                log::trace!("weight_upload_begin weight={} retained=false", info.name);
                pool.load_bytes_capacity(
                    &self.cache.source_buffer[..count],
                    format,
                    &shape,
                    device,
                    capacity,
                    usize::try_from(available)?,
                )
                .await?
            }
        };
        log::trace!(
            "weight_load_done weight={} elapsed_ms={:?}",
            info.name,
            started.map(|time| time.elapsed().as_millis())
        );
        self.blocks[block].host_age = self.cache.clock;
        if !packed && info.encoding.is_some() {
            value.with_dequant_dtype(info.dtype)
        } else {
            Ok(value)
        }
    }
    pub(super) fn entry_state(&self, entry: usize, owner: usize) -> ResidencyState {
        let Some(value) = self.entries[entry].slots[owner] else {
            return ResidencyState::Absent;
        };
        let slot = &self.blocks[value.block].replica;
        if slot.tensor.is_none() {
            return slot.state;
        }
        if active(&self.groups, value.block, owner) || !slot.tensor.as_ref().unwrap().is_storage_unique() {
            ResidencyState::InUse
        } else if slot.protected {
            ResidencyState::Ready
        } else {
            ResidencyState::Evictable
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stale_completion_cannot_publish_into_a_new_reservation() -> Result<()> {
        let mut slot = Replica::default();
        let old = slot.reserve()?;
        slot.state = ResidencyState::Absent;
        let current = slot.reserve()?;
        slot.state = ResidencyState::Loading;
        assert!(slot.check_publish(old).is_err());
        assert!(slot.check_publish(current).is_ok());
        assert!(slot.tensor.is_none());
        Ok(())
    }
}
