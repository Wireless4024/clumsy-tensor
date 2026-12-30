use super::*;
use crate::resource::{
    Arena,
    Bundle,
    Member,
    MemoryPolicy,
    Phase,
    Report,
};

/// A load snapshot. Live and reusable IDs belong to this placement only;
/// detached bundles always describe the complete fresh footprint.
pub struct ResidentPlan<'a> {
    placement: &'a Placement,
    concurrent: bool,
    bundle: Bundle,
    live: Vec<usize>,
}

/// One admitted load, consumed by materialization. Not a capacity reservation.
#[derive(Debug)]
pub struct AdmittedResident<'a> {
    pub(super) placement: &'a Placement,
    concurrent: bool,
}

impl<'a> ResidentPlan<'a> {
    /// Add simultaneous state, staging or workspace to this load.
    pub fn append(&mut self, resources: &Bundle) -> Result<()> {
        self.bundle.append("", resources)?;
        Ok(())
    }

    /// Additional device allocations (including CPU tensors), excluding host staging.
    pub fn additional_bytes(&self) -> Result<u64> {
        let live = self.live.iter().copied().collect::<BTreeSet<_>>();
        self.bundle
            .backings
            .iter()
            .enumerate()
            .filter(|(id, b)| !matches!(b.arena, Arena::Host { .. }) && !live.contains(id))
            .try_fold(0u64, |sum, (_, b)| {
                sum.checked_add(b.bytes).context("resident backing extent overflow")
            })
    }

    /// Include already-retained caller/peer backing only in this verdict. The
    /// observer receives the detachable model plan even on a known shortfall.
    pub fn admit<C: Into<crate::memory::Capacity>>(
        mut self,
        retained: &Bundle,
        policy: MemoryPolicy,
        capacity: impl FnMut(crate::memory::MemoryDomain) -> Result<C>,
        observe: impl FnOnce(Bundle, &Report),
    ) -> Result<AdmittedResident<'a>> {
        let components = self.bundle.components.len();
        let start = self.bundle.backings.len();
        if !retained.components.is_empty() || !retained.backings.is_empty() {
            self.bundle.append("", retained)?;
            self.live.extend(start..self.bundle.backings.len());
        }
        let report = self.bundle.evaluate(
            &[Phase::new("load_model", self.bundle.all_components())],
            &self.live,
            policy,
            capacity,
        )?;
        self.bundle.components.truncate(components);
        self.bundle.backings.truncate(start);
        observe(self.bundle, &report);
        report.require()?;
        Ok(AdmittedResident {
            placement: self.placement,
            concurrent: self.concurrent,
        })
    }

    pub(super) fn admit_weights(self) -> Result<AdmittedResident<'a>> {
        let placement = self.placement;
        self.admit(
            &Bundle::default(),
            MemoryPolicy::default(),
            |domain| placement.resource_capacity(domain),
            |_, _| {},
        )
    }
}

impl AdmittedResident<'_> {
    /// Complete resident groups, selecting the configured loader if present.
    /// Observers run outside the placement borrow, on the caller's thread.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "placement.materialize_resident"))]
    pub async fn materialize(self, mut observe: impl FnMut(&str, bool, usize, usize)) -> Result<()> {
        let placement = self.placement;
        let groups = {
            let runtime = placement
                .inner
                .runtime
                .try_borrow()
                .context("placement store is borrowed")?;
            runtime.ready()?;
            // A loader can be installed once, even after resolution. Never
            // switch from the admitted synchronous staging to its slot pool.
            ensure!(
                runtime.loading().is_some() == self.concurrent,
                "loading configuration changed after planning"
            );
            runtime
                .groups
                .iter()
                .enumerate()
                .filter(|(_, group)| group.residency == Residency::Resident)
                .map(|(id, group)| (id, group.name.clone()))
                .collect::<Vec<_>>()
        };
        let loader = self
            .concurrent
            .then(|| WeightLoader::configured(placement))
            .transpose()?;
        let total = groups.len();
        for (completed, (id, name)) in groups.into_iter().enumerate() {
            observe(&name, false, completed, total);
            let group = ExecutionGroup {
                placement: placement.clone(),
                id,
            };
            match &loader {
                Some(loader) => loader.prepare(&group).await?.finish().await?,
                None => group.acquire().await?.finish().await?,
            }
            observe(&name, true, completed + 1, total);
            clumsy_runtime::yield_now().await;
        }
        Ok(())
    }
}

impl Placement {
    /// Planned ordinary-transfer staging for the execution owner and every
    /// declared placement owner. Clones share one reserve; distinct owners on
    /// the same ordinal each retain their own cache. This does not allocate or
    /// inspect a live cache and remains separate from the weight-only bundle.
    /// Per-request fallback staging is outside this retained capacity.
    pub fn transfer_staging_bytes(&self, execution: &Device) -> Result<u64> {
        let mut owners = vec![execution];
        for owner in &self.inner.owners {
            if !owners.iter().any(|device| device.same_device(&owner.device)) {
                owners.push(&owner.device);
            }
        }
        owners.into_iter().try_fold(0u64, |total, device| {
            total
                .checked_add(device.transfer_staging_bytes())
                .context("transfer staging capacity overflow")
        })
    }

    /// Detached total resident backing from the resolved declarations. This is
    /// fresh-load geometry, even when some replicas are already ready.
    /// Shared packed blocks are kept
    /// whole and referenced by every component that uses them. The factors of
    /// a LoRA load are one backing per owner in the `adapters` component.
    ///
    /// The loading component includes configured slot capacity, synchronous
    /// source/upload staging, and the selected retained-host cache ceiling.
    /// Execution-owner transfer caches, executor I/O buffers, OS registration
    /// overhead and execution activations are outside this declaration.
    /// Deferred/streamed working sets are excluded.
    pub fn resource_bundle(&self) -> Result<Bundle> {
        let adapters = self.inner.lora.try_borrow().context("adapter state is busy")?;
        self.resources(adapters.as_ref(), None)
    }

    /// Account for existing backing and exact idle pool matches on this owner
    /// without changing the detached geometry or reading any payload.
    pub fn resident_plan(&self) -> Result<ResidentPlan<'_>> {
        let adapters = self.inner.lora.try_borrow().context("adapter state is busy")?;
        self.plan_with_adapters(adapters.as_ref())
    }

    pub(super) fn plan_with_adapters(&self, adapters: Option<&lora::Declarations>) -> Result<ResidentPlan<'_>> {
        let mut live = Vec::new();
        let bundle = self.resources(adapters, Some(&mut live))?;
        let concurrent = self.inner.runtime.borrow().loading().is_some();
        Ok(ResidentPlan {
            placement: self,
            concurrent,
            bundle,
            live,
        })
    }

    fn resources(&self, adapters: Option<&lora::Declarations>, mut live: Option<&mut Vec<usize>>) -> Result<Bundle> {
        let runtime = self.inner.runtime.try_borrow().context("placement store is borrowed")?;
        runtime.ready()?;
        let mut bundle = Bundle::default();
        let blocks: BTreeSet<_> = runtime
            .groups
            .iter()
            .filter(|group| group.residency == Residency::Resident)
            .flat_map(|group| group.blocks.iter().copied())
            .collect();
        let mut ids = BTreeMap::new();
        for block_id in blocks {
            let block = &runtime.blocks[block_id];
            let id = bundle.backing(
                format!("weight/{block_id}"),
                Arena::on(&self.inner.owners[block.owner].device)?,
                block.bytes as u64,
            );
            bundle.backings[id].members = block
                .members
                .iter()
                .map(|&entry| {
                    let entry = &runtime.entries[entry];
                    Member {
                        name: entry.info.name.as_ref().into(),
                        shape: entry.info.shape.as_slice().into(),
                        dtype: entry.info.dtype,
                        encoding: entry.info.encoding,
                        payload_bytes: entry.source.len() as u64,
                    }
                })
                .collect();
            ids.insert(block_id, id);
        }
        for (name, &slot) in &runtime.group_ids {
            let group = &runtime.groups[slot];
            if group.residency == Residency::Resident {
                bundle.component(format!("weights/{name}"), group.blocks.iter().map(|block| ids[block]))?;
            }
        }
        if let Some(live) = &mut live {
            let mut requests = vec![Vec::new(); self.inner.owners.len()];
            for (&block, &id) in &ids {
                let block = &runtime.blocks[block];
                if block.replica.state != ResidencyState::Absent {
                    live.push(id);
                } else {
                    requests[block.owner].push(id);
                }
            }
            for (owner, ids) in requests.into_iter().enumerate() {
                let pool = &runtime.cache.pools[owner];
                if ids.is_empty() || pool.stats().cached_blocks == 0 {
                    continue;
                }
                let sizes = ids
                    .iter()
                    .map(|&id| bundle.backings[id].bytes as usize)
                    .collect::<Vec<_>>();
                let plan = pool.allocation_plan(&sizes, self.inner.owners[owner].device.as_ref())?;
                live.extend(plan.reused.iter().map(|&index| ids[index]));
            }
        }
        if let Some(setup) = adapters {
            let mut backings = Vec::new();
            for (index, owner) in self.inner.owners.iter().enumerate() {
                let mut members = Vec::new();
                let mut bytes = 0;
                for (name, shape, _) in setup
                    .factors()
                    .filter(|(_, _, group)| runtime.groups[*group].owner == index)
                {
                    let payload_bytes = crate::resource::bytes(4, &shape)?;
                    bytes = crate::resource::add(&[bytes, payload_bytes])?;
                    members.push(Member {
                        name: name.into(),
                        shape: shape.into(),
                        dtype: DType::F32,
                        encoding: None,
                        payload_bytes,
                    });
                }
                if members.is_empty() {
                    continue;
                }
                let id = bundle.backing(format!("adapter/{}", owner.id), Arena::on(&owner.device)?, bytes);
                bundle.backings[id].members = members.into();
                if setup.materialized()
                    && let Some(live) = &mut live
                {
                    live.push(id);
                }
                backings.push(id);
            }
            bundle.component("adapters", backings)?;
        }
        let mut host = Vec::new();
        if let Some(loading) = runtime.loading() {
            for (owner, bytes) in
                loading.staging_per_owner(&runtime.groups, &runtime.entries, runtime.cache.host_limit != 0)?
            {
                host.push(bundle.backing(
                    format!("loading/{}", self.inner.owners[owner].id),
                    Arena::Host {
                        pinned: !matches!(self.inner.owners[owner].device, Device::Cpu),
                    },
                    bytes,
                ));
            }
            if runtime.cache.host_limit != 0 && !runtime.cache.pin_host_cache {
                let largest = runtime.blocks.iter().map(|block| block.used as u64).max().unwrap_or(0);
                // Retained pageable payload replaces source scratch, but its
                // synchronous upload still copies into pageable driver staging.
                // The shared bound also includes any native-endian conversion.
                let bytes = runtime
                    .cache
                    .synchronous_staging
                    .checked_sub(largest)
                    .context("invalid retained upload staging extent")?;
                host.push(bundle.backing("loading/retained_upload", Arena::Host { pinned: false }, bytes));
            }
        } else {
            host.push(bundle.backing(
                "loading/source_and_upload",
                Arena::Host { pinned: false },
                runtime.cache.synchronous_staging,
            ));
        }
        if runtime.cache.host_limit != 0 {
            let native = self
                .inner
                .owners
                .iter()
                .any(|owner| !matches!(owner.device, Device::Cpu));
            host.push(bundle.backing(
                "loading/retained_host_limit",
                Arena::Host {
                    pinned: runtime.cache.pin_host_cache && native,
                },
                runtime.cache.host_limit,
            ));
        }
        bundle.component("loading", host)?;
        Ok(bundle)
    }

    /// Query a supplied execution owner in this domain. Metadata
    /// plans do not open replacement devices or retain old owners to obtain it.
    pub fn resource_capacity(
        &self,
        domain: crate::memory::MemoryDomain,
    ) -> Result<Option<crate::memory::AllocationMemory>> {
        let mut selected: Option<&PlacementOwner> = None;
        for owner in &self.inner.owners {
            if owner.device.memory_domain() == domain
                && selected.is_none_or(|current| {
                    current.device.allocation_kind() != Some(crate::memory::AllocationKind::StreamOrdered)
                })
            {
                selected = Some(owner);
            }
        }
        let owner = selected.context("resource plan references an unavailable execution owner")?;
        owner.device.allocation_memory()
    }
}
