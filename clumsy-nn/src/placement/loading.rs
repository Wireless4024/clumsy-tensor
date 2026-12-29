//! Concurrent canonical loads over the existing group admission/cache owners.
//! Archive file keys and their runtime admission are shared by every load.
use super::{
    Entry,
    ExecutionGroup,
    Group,
    GroupLease,
    Placement,
    Residency,
    ResidencyState,
    Weight,
    WeightLease,
    cache,
};
use crate::{
    Device,
    Module,
    Result,
    Tensor,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_tensor::{
    FileLoadBuffers,
    FileLoadCapacity,
    UploadStream,
};
use futures_util::{
    FutureExt,
    StreamExt,
    future::{
        LocalBoxFuture,
        Shared,
    },
    lock::Mutex,
    stream::FuturesUnordered,
};
use serde::Serialize;
use std::{
    cell::Cell,
    collections::BTreeSet,
    panic::AssertUnwindSafe,
    rc::Rc,
};

/// Fixed reusable staging per execution owner that actually loads weights.
/// The profile's staging_bytes limit, when supplied, caps the combined owners.
/// Native imports reserve two slots each for read/upload pipelining, or run
/// serially through the same slot when only one is configured. CPU needs one.
#[derive(Clone, Copy, Debug)]
pub struct LoadOptions {
    pub slot_bytes: usize,
    pub slots_per_owner: usize,
}
impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            slot_bytes: 16 << 20,
            slots_per_owner: 2,
        }
    }
}
impl LoadOptions {
    fn check(self) -> Result<usize> {
        ensure!(
            self.slot_bytes != 0 && (1..=1024).contains(&self.slots_per_owner),
            "loading requires nonempty slots and 1..1024 slots per owner"
        );
        self.slot_bytes
            .checked_mul(self.slots_per_owner)
            .filter(|&n| n <= isize::MAX as usize)
            .context("loading staging extent overflow")
    }
}
#[derive(Clone, Debug, Default, Serialize)]
pub struct LoadingStats {
    pub pending_replicas: usize,
    pub peak_pending_replicas: usize,
    pub shared_loads: u64,
    pub cancelled_loads: u64,
    pub prepared_groups: u64,
    pub staging_bytes: Vec<usize>,
    pub staging_in_use: Vec<usize>,
    pub peak_staging_in_use: Vec<usize>,
    pub copy_streams: Vec<bool>,
}
pub(super) struct Loading {
    identity: Rc<()>,
    options: LoadOptions,
    retaining: bool,
    copy_stream: bool,
    uploads: Vec<Option<Rc<UploadStream>>>,
    buffers: Vec<Option<Rc<FileLoadBuffers>>>,
    gates: Vec<Vec<Rc<Mutex<()>>>>,
    next: Vec<usize>,
    stats: LoadingStats,
}
impl Loading {
    fn new(options: LoadOptions, owners: usize) -> Self {
        Self {
            identity: Rc::new(()),
            options,
            retaining: false,
            copy_stream: false,
            uploads: (0..owners).map(|_| None).collect(),
            buffers: (0..owners).map(|_| None).collect(),
            gates: (0..owners).map(|_| Vec::new()).collect(),
            next: vec![0; owners],
            stats: LoadingStats::default(),
        }
    }
    pub(super) fn validate(&self, groups: &[Group], entries: &[Entry], retained: bool) -> Result<usize> {
        if retained {
            return Ok(0);
        }
        let mut owners = BTreeSet::new();
        for group in groups {
            for &entry in &group.members {
                let info = &entries[entry].info;
                let unit = info
                    .encoding
                    .map_or(info.dtype.size_in_bytes(), |encoding| encoding.block_bytes());
                ensure!(
                    entries[entry].source.is_empty() || self.options.slot_bytes >= unit,
                    "loading slot cannot contain one complete scalar/encoding block"
                );
                if let Some(encoding) = info.encoding {
                    ensure!(
                        self.options.slot_bytes >= encoding.header_bytes(),
                        "loading slot cannot contain a complete encoded header"
                    );
                }
            }
            if group.members.iter().any(|&entry| !entries[entry].source.is_empty()) {
                owners.insert(group.owner);
            }
        }
        self.options
            .check()?
            .checked_mul(owners.len())
            .filter(|&n| n <= isize::MAX as usize)
            .context("combined staging extent overflow")
    }
    pub(super) fn allocated_staging(&self) -> usize {
        self.buffers.iter().flatten().map(|b| b.allocated_bytes()).sum()
    }
    pub(super) fn staging_per_owner(
        &self,
        groups: &[Group],
        entries: &[Entry],
        retained: bool,
    ) -> Result<Vec<(usize, u64)>> {
        self.validate(groups, entries, retained)?;
        if retained {
            return Ok(Vec::new());
        }
        let owners: BTreeSet<_> = groups
            .iter()
            .filter(|group| group.members.iter().any(|&entry| !entries[entry].source.is_empty()))
            .map(|group| group.owner)
            .collect();
        let bytes = self.options.check()? as u64;
        Ok(owners.into_iter().map(|owner| (owner, bytes)).collect())
    }
    fn upload(&mut self, owner: usize, device: &Device) -> Result<Rc<UploadStream>> {
        if self.uploads[owner].is_none() {
            self.uploads[owner] = Some(Rc::new(UploadStream::new(device.clone(), self.copy_stream)?));
        }
        Ok(self.uploads[owner].as_ref().unwrap().clone())
    }
    fn slot(&mut self, owner: usize, device: &Device) -> Result<(Rc<FileLoadBuffers>, Rc<Mutex<()>>)> {
        if self.buffers[owner].is_none() {
            let upload = self.upload(owner, device)?;
            self.buffers[owner] = Some(Rc::new(FileLoadBuffers::on_stream(
                &upload,
                self.options.slot_bytes,
                self.options.slots_per_owner,
            )?));
            let slots_per_import = if matches!(device, Device::Cpu) { 1 } else { 2 };
            let concurrent = (self.options.slots_per_owner / slots_per_import).max(1);
            self.gates[owner] = (0..concurrent).map(|_| Rc::new(Mutex::new(()))).collect();
        }
        let index = self.next[owner];
        self.next[owner] = (index + 1) % self.gates[owner].len();
        Ok((
            self.buffers[owner].as_ref().unwrap().clone(),
            self.gates[owner][index].clone(),
        ))
    }
}

impl Placement {
    /// Concurrent loader state, including retained reusable staging, if configured.
    pub fn loading_stats(&self) -> Result<Option<LoadingStats>> {
        let runtime = self.inner.runtime.try_borrow().context("placement store is borrowed")?;
        let Some(loading) = runtime.loading.as_ref() else {
            return Ok(None);
        };
        let mut stats = loading.stats.clone();
        stats.staging_bytes = loading
            .buffers
            .iter()
            .map(|b| b.as_ref().map_or(0, |b| b.allocated_bytes()))
            .collect();
        stats.staging_in_use = loading
            .buffers
            .iter()
            .map(|b| b.as_ref().map_or(0, |b| b.checked_out()))
            .collect();
        stats.peak_staging_in_use = loading
            .buffers
            .iter()
            .map(|b| b.as_ref().map_or(0, |b| b.peak_checked_out()))
            .collect();
        stats.copy_streams = loading
            .uploads
            .iter()
            .map(|s| s.as_ref().is_some_and(|s| s.uses_copy_stream()))
            .collect();
        Ok(Some(stats))
    }
}

struct Loader {
    placement: Placement,
    identity: Rc<()>,
}
/// Clones share bounded staging and canonical pending loads. File keys and their
/// backend are retained by the archive; no second file table or executor is created.
pub struct WeightLoader {
    inner: Rc<Loader>,
}
impl Clone for WeightLoader {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}
impl WeightLoader {
    pub(super) fn configured(placement: &Placement) -> Result<Self> {
        let runtime = placement
            .inner
            .runtime
            .try_borrow()
            .context("placement store is borrowed")?;
        let identity = runtime
            .loading
            .as_ref()
            .context("streaming plan needs a configured weight loader")?
            .identity
            .clone();
        Ok(Self {
            inner: Rc::new(Loader {
                placement: placement.clone(),
                identity,
            }),
        })
    }
    /// Configure once, after declaring modules and before loading payload. May run
    /// before resolve so its bounded slots replace whole-weight staging estimates.
    /// Buffer setup is synchronous; reads use the archive's application-owned runtime.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "placement.loader.new"))]
    pub async fn new(placement: Placement, options: LoadOptions) -> Result<Self> {
        options.check()?;
        clumsy_tensor::capture::reject("loading runtime setup inside capture")?;
        let identity = {
            let mut runtime = placement
                .inner
                .runtime
                .try_borrow_mut()
                .context("placement store is borrowed")?;
            ensure!(runtime.failure.is_none(), "placement has failed");
            ensure!(
                runtime.loading.is_none(),
                "placement already selected a loading runtime"
            );
            ensure!(
                runtime.source.stats().requested_bytes == 0 && runtime.groups.iter().all(|g| g.active == 0),
                "select concurrent loading before reading weight payload"
            );
            runtime.source.validate_loading()?;
            let loading = Loading::new(options, placement.inner.owners.len());
            let stage = loading.validate(&runtime.groups, &runtime.entries, runtime.cache.host_limit != 0)?;
            if let Some(limit) = runtime.cache.staging_limit {
                ensure!(stage as u64 <= limit, "concurrent staging exceeds the profile limit");
            }
            let identity = loading.identity.clone();
            runtime.loading = Some(Box::new(loading));
            identity
        };
        Ok(Self {
            inner: Rc::new(Loader { placement, identity }),
        })
    }
    pub fn stats(&self) -> Result<LoadingStats> {
        self.inner
            .placement
            .loading_stats()?
            .context("loading runtime is absent")
    }
    /// Explicitly select a dedicated upload stream for each used native owner.
    /// Call after runtime setup and before the first payload/staging allocation.
    /// No extra weight or staging budget is added; CPU loading is unchanged.
    /// Exclusive unpublished buffers hand off back to the compute stream before
    /// publication. Existing serial/owner-stream loading remains the default.
    pub fn enable_copy_stream(&self) -> Result<()> {
        let mut runtime = self
            .inner
            .placement
            .inner
            .runtime
            .try_borrow_mut()
            .context("placement store is borrowed")?;
        ensure!(
            runtime.failure.is_none() && runtime.source.stats().requested_bytes == 0,
            "select upload streams before reading payloads"
        );
        let loading = runtime.loading.as_mut().context("loading runtime is absent")?;
        ensure!(
            Rc::ptr_eq(&loading.identity, &self.inner.identity),
            "loading runtime is not initialized for this placement"
        );
        ensure!(
            loading.uploads.iter().all(Option::is_none) && loading.stats.pending_replicas == 0,
            "select upload streams before staging or pending loads"
        );
        loading.copy_stream = true;
        Ok(())
    }
    /// Initialize the complete compact host copy before materializing any GPU
    /// groups. Native pinned sources are read directly into their final backing;
    /// disk-only profiles do nothing. No staging pool is allocated for this mode.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "placement.materialize_host"))]
    pub async fn materialize_host(&self) -> Result<()> {
        let placement = &self.inner.placement;
        {
            let mut runtime = placement.inner.runtime.borrow_mut();
            runtime.ready()?;
            if runtime.cache.host_limit == 0 {
                return Ok(());
            }
            let bytes = runtime
                .blocks
                .iter()
                .try_fold(0u64, |n, b| n.checked_add(b.used as u64))
                .context("host payload extent overflow")?;
            ensure!(
                bytes <= runtime.cache.host_limit,
                "full host source needs {bytes} bytes, limit is {}",
                runtime.cache.host_limit
            );
            let loading = runtime.loading.as_mut().context("loading runtime is absent")?;
            ensure!(!loading.retaining, "host source initialization is already in progress");
            loading.retaining = true;
        }
        struct Initializing {
            placement: Placement,
            done: bool,
        }
        impl Drop for Initializing {
            fn drop(&mut self) {
                let mut runtime = self.placement.inner.runtime.borrow_mut();
                runtime.loading.as_mut().unwrap().retaining = false;
                if !self.done {
                    runtime.failure = Some("host source initialization failed or was cancelled".into());
                }
            }
        }
        let mut initializing = Initializing {
            placement: placement.clone(),
            done: false,
        };
        let count = placement.inner.runtime.borrow().blocks.len();
        for id in 0..count {
            let (upload, format, shape, bytes, ranges, encoded, pin) = {
                let mut runtime = placement.inner.runtime.borrow_mut();
                if runtime.blocks[id].host.is_some() {
                    continue;
                }
                let block = &runtime.blocks[id];
                let owner = block.owner;
                let mut ranges = Vec::new();
                let mut encoded = Vec::new();
                for &i in &block.members {
                    let entry = &runtime.entries[i];
                    let (files, regions) = runtime.source.loading_value(
                        &entry.source,
                        entry.info.storage_format(),
                        entry.slots[owner].expect("planned source slot").offset,
                    )?;
                    ranges.extend(files);
                    encoded.extend(regions);
                }
                let format = block.format(&runtime.entries);
                let shape = block.shape(&runtime.entries).into_owned();
                let bytes = block.used;
                let device = &placement.inner.owners[owner].device;
                let pin = runtime.cache.pin_host_cache && !matches!(device, Device::Cpu);
                (
                    runtime.loading.as_mut().unwrap().upload(owner, device)?,
                    format,
                    shape,
                    bytes,
                    ranges,
                    encoded,
                    pin,
                )
            };
            let observe = |report, failed| {
                placement
                    .inner
                    .runtime
                    .borrow_mut()
                    .source
                    .record_loading_read(report, failed)
            };
            let host = match pin {
                #[cfg(any(feature = "cuda", feature = "hip"))]
                true => cache::HostWeight::Pinned(
                    clumsy_tensor::PinnedTensor::read_encoded_parts(
                        &upload, format, &shape, &ranges, &encoded, observe,
                    )
                    .await?,
                ),
                _ => {
                    let _ = (&upload, format, shape);
                    let pool = clumsy_tensor::HostBuffers::new(Device::Cpu, bytes.max(1), 1)?;
                    cache::HostWeight::Bytes(Rc::new(
                        pool.read_encoded_parts(bytes, &ranges, &encoded, observe).await?,
                    ))
                }
            };
            let mut runtime = placement.inner.runtime.borrow_mut();
            runtime.blocks[id].host = Some(host);
            runtime.cache.stats.host_bytes += bytes as u64;
            runtime.cache.stats.peak_host_bytes =
                runtime.cache.stats.peak_host_bytes.max(runtime.cache.stats.host_bytes);
        }
        initializing.done = true;
        Ok(())
    }
    /// Acquire every member before returning a protected group. Cancelling one
    /// waiter does not cancel a canonical load still awaited by another group.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "placement.acquire_group"))]
    pub async fn prepare(&self, group: &ExecutionGroup) -> Result<PreparedGroup> {
        clumsy_tensor::capture::reject("placed acquisition inside capture")?;
        let (mut request, tickets) = self.reserve(group)?;
        for ticket in tickets {
            let result = self.start(ticket);
            match result {
                Ok(pending) => request.pending.push(pending),
                Err(error) => {
                    self.fail(&error);
                    return Err(error);
                }
            }
        }
        let mut futures = request
            .pending
            .iter()
            .map(|pending| {
                let pending = pending.clone();
                async move {
                    let result = pending.future.as_ref().expect("live pending load").clone().await;
                    (result, pending)
                }
            })
            .collect::<FuturesUnordered<_>>();
        let mut completed = Vec::with_capacity(request.pending.len());
        while let Some((result, pending)) = futures.next().await {
            match result {
                Ok(value) => completed.push((value, pending)),
                Err(error) => {
                    let failure = anyhow::anyhow!(error.message.to_string());
                    if !error.retryable {
                        self.fail(&failure);
                    }
                    return Err(failure);
                }
            }
        }
        drop(futures);
        let result = request.publish(&completed);
        if let Err(error) = &result {
            self.fail(error);
        }
        result
    }
    /// Acquire a logical weight's whole group and preserve its metadata-only view.
    /// Ordinary direct weights retain their existing fast path.
    pub async fn acquire(&self, weight: &Weight) -> Result<WeightLease> {
        let super::weight::WeightValue::Logical { group, .. } = &weight.inner else {
            return weight.acquire().await;
        };
        let mut prepared = self.prepare(group).await?;
        Ok(WeightLease {
            tensor: weight.prepared()?.into_owned(),
            lease: prepared.lease.take(),
        })
    }
    /// Load resident groups explicitly. Streamed/deferred groups remain absent.
    pub async fn materialize_resident(&self) -> Result<()> {
        self.materialize_resident_observed(|_, _, _, _| {}).await
    }
    /// Observe local group boundaries after dropping the placement borrow, with
    /// the same progress contract as ordinary resident materialization.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "placement.materialize_resident"))]
    pub async fn materialize_resident_observed(&self, observe: impl FnMut(&str, bool, usize, usize)) -> Result<()> {
        self.materialize_resident_checked(observe, |requirements| requirements.preflight().map(|_| ()))
            .await
    }
    pub(super) async fn materialize_resident_checked(
        &self,
        mut observe: impl FnMut(&str, bool, usize, usize),
        check: impl FnOnce(&crate::memory::MemoryRequirements) -> Result<()>,
    ) -> Result<()> {
        check(&self.inner.placement.resident_memory_requirements()?)?;
        let groups = {
            let runtime = self.inner.placement.inner.runtime.borrow();
            runtime.ready()?;
            runtime
                .groups
                .iter()
                .enumerate()
                .filter_map(|(id, g)| (g.residency == Residency::Resident).then_some(id))
                .collect::<Vec<_>>()
        };
        let total = groups.len();
        for (completed, id) in groups.into_iter().enumerate() {
            let name = self
                .inner
                .placement
                .inner
                .runtime
                .borrow()
                .group_ids
                .iter()
                .find_map(|(name, &index)| (index == id).then(|| name.clone()))
                .expect("declared group name");
            observe(&name, false, completed, total);
            self.prepare(&ExecutionGroup {
                placement: self.inner.placement.clone(),
                id,
            })
            .await?
            .finish()
            .await?;
            observe(&name, true, completed + 1, total);
            clumsy_runtime::yield_now().await;
        }
        Ok(())
    }
    /// Prepare one declared group, then use ordinary typed or erased execution.
    /// Input transfers and CPU numerical work use the same async Tensor APIs;
    /// the final GPU wait uses a recorded stream event, not device synchronization.
    pub async fn execute<T>(
        &self,
        group: &ExecutionGroup,
        inputs: &[Tensor],
        run: impl AsyncFnOnce(&[Tensor]) -> Result<T>,
    ) -> Result<T> {
        group.check_execution(inputs, false)?;
        let prepared = self.prepare(group).await?;
        let result = group.execute(inputs, false, run).await;
        prepared.finish().await?;
        result
    }
    /// Await the declared module group and run its usual forward boundary. An
    /// ungrouped container must schedule its children explicitly, not load them all.
    pub async fn forward<M: Module>(&self, module: &M, inputs: &[Tensor]) -> Result<M::Output> {
        let group = module
            .placement_group(inputs)?
            .context("module has no single placement group; schedule its grouped children explicitly")?;
        self.execute(&group, inputs, async |prepared| module.forward(prepared).await)
            .await
    }
    /// Borrow a single input; group selection and preparation still happen when polled.
    pub fn forward_single<M: Module>(&self, module: &M, input: &Tensor) -> impl Future<Output = Result<M::Output>> {
        self.forward(module, std::slice::from_ref(input))
    }
    fn fail(&self, error: &anyhow::Error) {
        let mut runtime = self.inner.placement.inner.runtime.borrow_mut();
        if runtime.failure.is_none() {
            runtime.failure = Some(format!("concurrent group load: {error:#}"));
        }
    }
    fn reserve(&self, group: &ExecutionGroup) -> Result<(Request, Vec<Rc<Ticket>>)> {
        ensure!(
            Rc::ptr_eq(&group.placement.inner, &self.inner.placement.inner),
            "group belongs to another placement store"
        );
        let mut runtime = group
            .placement
            .inner
            .runtime
            .try_borrow_mut()
            .context("placement store is borrowed")?;
        runtime.ready()?;
        let loading = runtime.loading.as_ref().context("loading runtime is absent")?;
        ensure!(
            Rc::ptr_eq(&loading.identity, &self.inner.identity),
            "loading runtime is not initialized for this placement"
        );
        ensure!(
            !loading.retaining,
            "finish host source initialization before preparing groups"
        );
        let owner = runtime.groups[group.id].owner;
        let required = runtime.groups[group.id].blocks.clone();
        let mut pending = Vec::new();
        for &block in &required {
            let slot = &runtime.blocks[block].replica;
            if slot.tensor.is_none() && slot.state != ResidencyState::Absent {
                pending.push(
                    slot.pending
                        .upgrade()
                        .context("reserved weight has no live loading operation")?,
                );
            }
            ensure!(slot.generation != u64::MAX, "replica generation exhausted");
        }
        runtime.groups[group.id]
            .waiting
            .checked_add(1)
            .context("waiting group count overflow")?;
        let missing = runtime.admit_group(group.id, &group.placement.inner.owners[owner].device)?;
        let mut tickets = Vec::with_capacity(missing.len());
        for block in missing {
            let bytes = runtime.blocks[block].bytes as u64;
            let generation = runtime.blocks[block].replica.reserve()?;
            runtime.cache.stats.reserved_bytes[owner] += bytes;
            tickets.push(Rc::new(Ticket {
                placement: group.placement.clone(),
                block,
                owner,
                generation,
                bytes,
                allocated: Cell::new(false),
                published: Cell::new(false),
            }));
        }
        let stats = &mut runtime.loading.as_mut().unwrap().stats;
        stats.pending_replicas += tickets.len();
        stats.peak_pending_replicas = stats.peak_pending_replicas.max(stats.pending_replicas);
        stats.shared_loads += pending.len() as u64;
        runtime.groups[group.id].waiting += 1;
        drop(runtime);
        Ok((
            Request {
                group: group.clone(),
                pending,
                waiting: true,
            },
            tickets,
        ))
    }
    fn start(&self, ticket: Rc<Ticket>) -> Result<Rc<Pending>> {
        let (prepared, staging, ranges, encoded, decode, host) = {
            let mut runtime = ticket.placement.inner.runtime.borrow_mut();
            runtime.ready()?;
            let device = &ticket.placement.inner.owners[ticket.owner].device;
            let host = runtime.blocks[ticket.block].host.clone();
            ensure!(
                runtime.cache.host_limit == 0 || host.is_some(),
                "initialize retained sources with materialize_host before preparing groups"
            );
            let upload = runtime.loading.as_mut().unwrap().upload(ticket.owner, device)?;
            let staging = if ticket.bytes == 0 || host.is_some() {
                None
            } else {
                Some(runtime.loading.as_mut().unwrap().slot(ticket.owner, device)?)
            };
            let block = &runtime.blocks[ticket.block];
            let first = &runtime.entries[block.members[0]];
            let decode = (!block.packed && first.info.encoding.is_some()).then_some(first.info.dtype);
            let mut ranges = Vec::new();
            let mut encoded = Vec::new();
            for &i in &block.members {
                let entry = &runtime.entries[i];
                let (files, regions) = runtime.source.loading_value(
                    &entry.source,
                    entry.info.storage_format(),
                    entry.slots[ticket.owner].expect("planned source slot").offset,
                )?;
                ranges.extend(files);
                encoded.extend(regions);
            }
            let available = runtime.cache.budgets[ticket.owner]
                - cache::live_bytes(&runtime.blocks, ticket.owner)
                - runtime.cache.loading_bytes[ticket.owner];
            let mut prepared = runtime.cache.pools[ticket.owner].prepare_file_import_capacity(
                block.format(&runtime.entries),
                &block.shape(&runtime.entries),
                device,
                block.bytes,
                usize::try_from(available)?,
            )?;
            prepared.prepare_on(&upload)?;
            if host.is_some() {
                runtime.cache.stats.host_hit_bytes += runtime.blocks[ticket.block].used as u64;
            }
            runtime.cache.loading_bytes[ticket.owner] += ticket.bytes;
            ticket.allocated.set(true);
            let allocated = cache::live_bytes(&runtime.blocks, ticket.owner)
                + runtime.cache.loading_bytes[ticket.owner]
                + runtime.cache.pools[ticket.owner].stats().cached_bytes as u64;
            ensure!(
                allocated <= runtime.cache.budgets[ticket.owner],
                "concurrent physical cache budget exceeded"
            );
            runtime.cache.stats.peak_allocated_bytes[ticket.owner] =
                runtime.cache.stats.peak_allocated_bytes[ticket.owner].max(allocated);
            (prepared, staging, ranges, encoded, decode, host)
        };
        let placement = ticket.placement.clone();
        let future = AssertUnwindSafe(async move {
            let value = if let Some(host) = host {
                match host {
                    cache::HostWeight::Bytes(bytes) => prepared.upload_bytes(bytes.as_ref().as_ref()).await?,
                    #[cfg(any(feature = "cuda", feature = "hip"))]
                    cache::HostWeight::Pinned(bytes) => prepared.upload_pinned(&bytes).await?,
                }
            } else if let Some((buffers, gate)) = staging {
                let _slot = gate.lock().await;
                prepared
                    .read_encoded_parts(&buffers, &ranges, &encoded, |report, failed| {
                        placement
                            .inner
                            .runtime
                            .borrow_mut()
                            .source
                            .record_loading_read(report, failed);
                    })
                    .await?
            } else {
                prepared.finish_empty()?
            };
            if let Some(dtype) = decode {
                value.with_dequant_dtype(dtype)
            } else {
                Ok(value)
            }
        })
        .catch_unwind()
        .map(|result| match result {
            Ok(Ok(value)) => Ok(value),
            Ok(Err(error)) => Err(LoadError {
                retryable: error.downcast_ref::<FileLoadCapacity>().is_some(),
                message: format!("{error:#}").into(),
            }),
            Err(_) => Err(LoadError {
                retryable: false,
                message: "file runtime panicked while loading a weight".into(),
            }),
        })
        .boxed_local()
        .shared();
        let pending = Rc::new(Pending {
            future: Some(future),
            ticket,
        });
        {
            let mut runtime = pending.ticket.placement.inner.runtime.borrow_mut();
            let slot = &mut runtime.blocks[pending.ticket.block].replica;
            slot.state = ResidencyState::Loading;
            slot.pending = Rc::downgrade(&pending);
        }
        Ok(pending)
    }
}

#[derive(Clone)]
struct LoadError {
    message: Rc<str>,
    retryable: bool,
}
type SharedLoad = Shared<LocalBoxFuture<'static, core::result::Result<Tensor, LoadError>>>;
pub(super) struct Pending {
    // Drop the operation/results before releasing their physical reservation.
    future: Option<SharedLoad>,
    ticket: Rc<Ticket>,
}
impl Drop for Pending {
    fn drop(&mut self) {
        drop(self.future.take());
    }
}
struct Ticket {
    placement: Placement,
    block: usize,
    owner: usize,
    generation: u64,
    bytes: u64,
    allocated: Cell<bool>,
    published: Cell<bool>,
}
impl Drop for Ticket {
    fn drop(&mut self) {
        if self.published.get() {
            return;
        }
        // Dropping a future can drain submitted DMA. The additional owner check
        // also observes recorded cleanup errors before giving its byte quota back.
        let completed = if self.allocated.get() {
            let upload = self
                .placement
                .inner
                .runtime
                .borrow()
                .loading
                .as_ref()
                .and_then(|l| l.uploads[self.owner].clone());
            let copied = if let Some(upload) = upload.filter(|s| s.uses_copy_stream()) {
                upload.synchronize()
            } else {
                Ok(())
            };
            copied.and_then(|()| super::drain_owner(&self.placement.inner.owners[self.owner].device))
        } else {
            Ok(())
        };
        let mut runtime = self.placement.inner.runtime.borrow_mut();
        if let Err(error) = completed {
            runtime.failure = Some(format!("cancelled load completion: {error:#}"));
            runtime.blocks[self.block].replica.state = ResidencyState::Failed;
            return;
        }
        if runtime.blocks[self.block].replica.generation != self.generation {
            runtime.failure = Some("stale cancellation cannot release another load reservation".into());
            return;
        }
        runtime.cache.stats.reserved_bytes[self.owner] -= self.bytes;
        if self.allocated.get() {
            runtime.cache.loading_bytes[self.owner] -= self.bytes;
        }
        let state = if runtime.failure.is_some() {
            ResidencyState::Failed
        } else {
            ResidencyState::Absent
        };
        runtime.blocks[self.block].replica.state = state;
        let stats = &mut runtime.loading.as_mut().unwrap().stats;
        stats.pending_replicas -= 1;
        stats.cancelled_loads += 1;
    }
}
struct Request {
    group: ExecutionGroup,
    pending: Vec<Rc<Pending>>,
    waiting: bool,
}
impl Request {
    fn publish(&mut self, completed: &[(Tensor, Rc<Pending>)]) -> Result<PreparedGroup> {
        let mut runtime = self.group.placement.inner.runtime.borrow_mut();
        runtime.ready()?;
        for (value, pending) in completed {
            let ticket = &pending.ticket;
            let slot = &runtime.blocks[ticket.block].replica;
            if ticket.published.get() {
                ensure!(
                    slot.generation == ticket.generation
                        && slot.tensor.as_ref().is_some_and(|t| t.shares_storage(value)),
                    "stale shared load completion"
                );
            } else {
                slot.check_publish(ticket.generation)?;
            }
        }
        // No consumer can observe one new member before the full group's results
        // have succeeded. A shared member already published by another complete
        // group is valid and is neither uploaded nor budgeted twice.
        let mut published = false;
        for (value, pending) in completed {
            let ticket = &pending.ticket;
            if ticket.published.replace(true) {
                continue;
            }
            published = true;
            runtime.cache.stats.reserved_bytes[ticket.owner] -= ticket.bytes;
            runtime.cache.loading_bytes[ticket.owner] -= ticket.bytes;
            runtime.loading.as_mut().unwrap().stats.pending_replicas -= 1;
            let slot = &mut runtime.blocks[ticket.block].replica;
            let reload = slot.loads != 0;
            slot.loads += 1;
            slot.tensor = Some(value.clone());
            slot.state = ResidencyState::Ready;
            if reload {
                runtime.cache.stats.reloads += 1;
            }
        }
        for block in runtime.groups[self.group.id].blocks.clone() {
            ensure!(
                runtime.blocks[block].replica.tensor.is_some(),
                "group cannot publish with an absent block"
            );
            runtime.blocks[block].replica.last_used = runtime.cache.clock;
        }
        runtime.activate(self.group.id)?;
        runtime.groups[self.group.id].waiting -= 1;
        self.waiting = false;
        if published {
            runtime.loaded_groups += 1;
        }
        runtime.loading.as_mut().unwrap().stats.prepared_groups += 1;
        Ok(PreparedGroup {
            lease: Some(GroupLease {
                group: self.group.clone(),
                finished: false,
            }),
        })
    }
}
impl Drop for Request {
    fn drop(&mut self) {
        if self.waiting {
            self.group.placement.inner.runtime.borrow_mut().groups[self.group.id].waiting -= 1;
        }
    }
}

/// Complete group protection. Ordinary drop drains through the existing group
/// lifecycle; finish awaits a recorded GPU point. Forgetting retains group use.
pub struct PreparedGroup {
    pub(super) lease: Option<GroupLease>,
}
impl PreparedGroup {
    pub async fn finish(mut self) -> Result<()> {
        if let Some(lease) = self.lease.take() {
            lease.finish().await?;
        }
        Ok(())
    }
}
