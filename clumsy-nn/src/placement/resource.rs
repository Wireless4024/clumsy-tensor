use super::*;
use crate::resource::{
    Arena,
    Bundle,
    Member,
};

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
    /// fresh-load geometry, even when some replicas are already ready. It is
    /// intentionally distinct from `resident_memory_requirements` (additional
    /// demand on the current execution owners). Shared packed blocks are kept
    /// whole and referenced by every component that uses them. The factors of
    /// a LoRA load are one backing per owner in the `adapters` component.
    ///
    /// The loading component includes configured slot capacity, synchronous
    /// source/upload staging, and the selected retained-host cache ceiling.
    /// Execution-owner transfer caches, executor I/O buffers, OS registration
    /// overhead and execution activations are outside this declaration.
    /// Deferred/streamed working sets are excluded.
    pub fn resource_bundle(&self) -> Result<Bundle> {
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
                        name: entry.info.name.to_string(),
                        shape: entry.info.shape.clone(),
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
        let adapters = self.inner.lora.try_borrow().context("adapter state is busy")?;
        if let Some(setup) = adapters.as_ref() {
            let mut backings = Vec::new();
            for (index, owner) in self.inner.owners.iter().enumerate() {
                let members: Vec<_> = setup
                    .factors()
                    .filter(|(_, _, group)| runtime.groups[*group].owner == index)
                    .map(|(name, shape, _)| Member {
                        name,
                        shape: shape.to_vec(),
                        dtype: DType::F32,
                        encoding: None,
                        payload_bytes: (shape[0] * shape[1] * 4) as u64,
                    })
                    .collect();
                if members.is_empty() {
                    continue;
                }
                let id = bundle.backing(
                    format!("adapter/{}", owner.id),
                    Arena::on(&owner.device)?,
                    members.iter().map(|member| member.payload_bytes).sum(),
                );
                bundle.backings[id].members = members;
                backings.push(id);
            }
            bundle.component("adapters", backings)?;
        }
        let mut host = Vec::new();
        if let Some(loading) = &runtime.loading {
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

    /// Query the actual allocation pool of a supplied execution owner. Metadata
    /// plans do not open replacement devices or retain old owners to obtain it.
    pub fn resource_capacity(
        &self,
        selector: clumsy_tensor::DeviceSelector,
    ) -> Result<Option<crate::memory::AllocationMemory>> {
        let mut selected: Option<&PlacementOwner> = None;
        for owner in &self.inner.owners {
            if owner.device.selector()? == selector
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
