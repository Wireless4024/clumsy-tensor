//! Numerical plans own every range; decoder publication owns lane identity.
use super::*;
use crate::decoder::BackingStore;
use crate::decoder::backing::{
    CopyKey,
    CopyLease,
    CopyValue,
    CopyWriter,
};
use clumsy_nn::{
    ReadRange,
    WriteRange,
};
use std::{
    ops::Range,
    rc::Rc,
};

pub(in crate::decoder) struct StateExport {
    manifest: StateManifest,
    histories: Vec<HistoryExport>,
    parameters: Vec<ParameterPlan>,
    recurrent: RecurrentExport,
    files: Option<crate::decoder::disk::FileReservation>,
    host: BackingStore,
}
struct HistoryExport {
    layout: EncodedLayout,
    start: usize,
    end: usize,
    pieces: Vec<CopyLease>,
    runs: Vec<HistoryRun>,
}
struct HistoryRun {
    plan: EncodedExport,
    pieces: Vec<(Range<usize>, CopyWriter)>,
}
struct ParameterPlan {
    lease: CopyLease,
    plan: Option<(ParameterExport, CopyWriter)>,
}
struct RecurrentExport {
    lease: CopyLease,
    plan: Option<(Vec<Option<Vec<ReadRange>>>, CopyWriter)>,
}
pub(in crate::decoder) struct StateImport {
    _retained: Vec<CopyLease>,
    _host: BackingStore,
    #[cfg(test)]
    pause: Option<std::rc::Rc<RestorePause>>,
    histories: Vec<EncodedImport>,
    recurrent: Vec<Option<Vec<ImportValue>>>,
}
struct ImportValue {
    value: Tensor,
    pieces: Vec<(StoredBytes, WriteRange)>,
}
pub(in crate::decoder) struct RestoredState {
    recurrent: Vec<Option<Vec<Tensor>>>,
}

impl LaneStorage {
    pub(in crate::decoder) fn snapshot_aliases<'a>(
        &self,
        snapshot: &'a StateCheckpoint,
        versions: &[Rc<()>],
        identity: &Rc<()>,
    ) -> Result<Vec<(CopyKey, &'a CopyLease)>> {
        let mut aliases = Vec::new();
        for (group, objects) in snapshot.history_objects.iter().enumerate() {
            let id = self.histories[group].id;
            let layout = self.pools[id.pool].encoded_layout();
            for object in objects {
                let Some(CopyValue::History(history)) = object.value() else {
                    anyhow::bail!("restored host object is unavailable")
                };
                if history.layout().block_size == layout.block_size {
                    let tokens = history.tokens();
                    let page = tokens.start / layout.block_size as usize;
                    let version = versions.get(page).context("restored page version is missing")?;
                    aliases.push((CopyKey::history(version, group, tokens.start, tokens.end), object));
                }
            }
            if let Some(parameter) = snapshot.manifest.histories[group].parameters {
                aliases.push((
                    CopyKey::parameters(&self.identity, id.pool),
                    &snapshot.objects[parameter],
                ));
            }
        }
        aliases.push((
            CopyKey::recurrent(identity, snapshot.manifest.end),
            snapshot
                .objects
                .last()
                .context("restored recurrence object is missing")?,
        ));
        Ok(aliases)
    }
    pub(crate) fn transfer_queue(&self) -> Result<TransferQueue> {
        if self.transfers.get().is_none() {
            let mut devices = self
                .pools
                .iter()
                .flat_map(HistoryPool::storages)
                .map(|value| value.device().to_owned())
                .collect::<Vec<_>>();
            devices.extend(
                self.recurrent
                    .iter()
                    .flat_map(|group| group.components.iter().map(|component| component.spec.device.clone())),
            );
            if devices.is_empty() {
                devices.push(Device::Cpu);
            }
            let queue = TransferQueue::new(
                &devices,
                TransferLimits {
                    jobs: HOST_COPY_JOBS,
                    retained_bytes: self.transfer_capacity,
                    staging_bytes: HOST_COPY_CHUNK,
                    staging_slots: HOST_COPY_SLOTS,
                },
            )?;
            self.transfers
                .set(queue)
                .map_err(|_| anyhow::anyhow!("transfer owner already initialized"))?;
        }
        Ok(self.transfers.get().unwrap().clone())
    }
    pub(crate) fn transfer_bytes(&self) -> u64 {
        self.transfers.get().map_or(0, TransferQueue::retained_bytes)
    }
    pub fn transfer_stats(&self) -> clumsy_nn::TransferStats {
        self.transfers.get().map_or_else(Default::default, TransferQueue::stats)
    }
    pub fn transfer_staging_bytes(&self) -> usize {
        self.transfers.get().map_or(0, TransferQueue::staging_bytes)
    }
    #[cfg(any(feature = "cuda", feature = "hip"))]
    pub(crate) fn has_transfers(&self) -> bool {
        self.pools
            .iter()
            .flat_map(HistoryPool::storages)
            .any(|value| value.storage().has_range_leases())
    }
    pub(crate) fn transfer_jobs(&self) -> usize {
        self.transfers.get().map_or(0, TransferQueue::jobs)
    }
    pub(crate) async fn quiesce_transfers(&self) {
        if let Some(queue) = self.transfers.get() {
            queue.idle().await;
        }
    }
    pub(in crate::decoder) fn missing_host_bytes(
        &self,
        lane: usize,
        end: usize,
        host: &BackingStore,
        versions: &[Rc<()>],
        identity: &Rc<()>,
    ) -> Result<u64> {
        let mut bytes = 0u64;
        for (group, pool) in self.pools.iter().enumerate() {
            bytes = bytes
                .checked_add(host.missing_bytes(
                    &CopyKey::parameters(&self.identity, group),
                    pool.encoded_layout().parameter_bytes()?,
                )?)
                .context("host extent overflow")?;
        }
        for (group, history) in self.histories.iter().enumerate() {
            let start = self.history_start(history.id, end);
            let layout = self.pools[history.id.pool].encoded_layout();
            let block = layout.block_size as usize;
            for page in start / block..end.div_ceil(block) {
                let selected = start.max(page * block)..end.min((page + 1) * block);
                let key = CopyKey::history(
                    versions.get(page).context("checkpoint page version is missing")?,
                    group,
                    selected.start,
                    selected.end,
                );
                bytes = bytes
                    .checked_add(host.missing_bytes(&key, layout.history_bytes(selected.start, selected.end)?)?)
                    .context("host extent overflow")?;
            }
        }
        let mut recurrent = 0u64;
        for index in 0..self.recurrent.len() {
            if let Some(values) = self.recurrent(RecurrentId(index), lane)? {
                for value in values {
                    recurrent = recurrent
                        .checked_add((value.numel() * value.dtype().size_in_bytes()) as u64)
                        .context("recurrent extent overflow")?;
                }
            }
        }
        bytes
            .checked_add(host.missing_bytes(&CopyKey::recurrent(identity, end), recurrent)?)
            .context("host extent overflow")
    }
    pub(in crate::decoder) fn history_copies(
        &self,
        end: usize,
        host: &BackingStore,
        versions: &[Rc<()>],
    ) -> Vec<CopyLease> {
        let mut copies = Vec::new();
        for (group, history) in self.histories.iter().enumerate() {
            let start = self.history_start(history.id, end);
            let block = self.pools[history.id.pool].encoded_layout().block_size as usize;
            for page in start / block..end.div_ceil(block) {
                if let Some(version) = versions.get(page)
                    && let Some(copy) = host.lookup(&CopyKey::history(
                        version,
                        group,
                        start.max(page * block),
                        end.min((page + 1) * block),
                    ))
                {
                    copies.push(copy);
                }
            }
        }
        copies
    }
    pub(in crate::decoder) async fn prepare_download(
        &self,
        lane: usize,
        blocks: &[u32],
        end: usize,
        host: &BackingStore,
        versions: &[Rc<()>],
        identity: &Rc<()>,
    ) -> Result<StateExport> {
        ensure!(lane < self.lanes, "invalid checkpoint lane");
        let queue = self.transfer_queue()?;
        let mut parameters = Vec::new();
        let mut parameter_ids = vec![None; self.pools.len()];
        for (index, (pool, id)) in self.pools.iter().zip(&mut parameter_ids).enumerate() {
            if pool.encoded_layout().parameter_bytes()? != 0 {
                *id = Some(parameters.len());
                let (lease, writer) = host.request(
                    CopyKey::parameters(&self.identity, index),
                    pool.encoded_layout().parameter_bytes()?,
                )?;
                let plan = writer
                    .map(|writer| Ok::<_, anyhow::Error>((pool.prepare_parameters()?, writer)))
                    .transpose()?;
                parameters.push(ParameterPlan { lease, plan });
            }
        }
        let mut histories = Vec::new();
        let mut inventory = Vec::new();
        for (group, history) in self.histories.iter().enumerate() {
            let id = history.id;
            let start = self.history_start(id, end);
            let pool = &self.pools[id.pool];
            let layout = pool.encoded_layout();
            let block = layout.block_size as usize;
            let mut pieces = Vec::new();
            let mut runs = Vec::new();
            let mut pending: Vec<(Range<usize>, CopyWriter)> = Vec::new();
            for page in start / block..end.div_ceil(block) {
                let selected = start.max(page * block)..end.min((page + 1) * block);
                let version = versions.get(page).context("checkpoint page version is missing")?;
                let (lease, writer) = host.request(
                    CopyKey::history(version, group, selected.start, selected.end),
                    layout.history_bytes(selected.start, selected.end)?,
                )?;
                pieces.push(lease);
                let flush = writer.is_none()
                    || pending.first().is_some_and(|(first, _)| {
                        layout
                            .history_bytes(first.start, selected.end)
                            .map_or(true, |bytes| bytes > queue.chunk_bytes() as u64)
                    });
                if flush && !pending.is_empty() {
                    let from = pending.first().unwrap().0.start;
                    let to = pending.last().unwrap().0.end;
                    runs.push(HistoryRun {
                        plan: pool.prepare_export(id.layer, blocks, from, to)?,
                        pieces: std::mem::take(&mut pending),
                    });
                }
                if let Some(writer) = writer {
                    pending.push((selected, writer));
                }
            }
            if !pending.is_empty() {
                let from = pending.first().unwrap().0.start;
                let to = pending.last().unwrap().0.end;
                runs.push(HistoryRun {
                    plan: pool.prepare_export(id.layer, blocks, from, to)?,
                    pieces: pending,
                });
            }
            histories.push(HistoryExport {
                layout,
                start,
                end,
                pieces,
                runs,
            });
            inventory.push(HistoryManifest {
                layout: self.pools[id.pool].encoded_layout(),
                tokens: start..end,
                parameters: parameter_ids[id.pool],
            });
        }
        let mut sources = Vec::new();
        let mut recurrent_inventory = Vec::new();
        let mut recurrent_bytes = 0u64;
        for index in 0..self.recurrent.len() {
            let state = self.recurrent(RecurrentId(index), lane)?;
            if let Some(values) = &state {
                for value in values {
                    recurrent_bytes = recurrent_bytes
                        .checked_add((value.numel() * value.dtype().size_in_bytes()) as u64)
                        .context("recurrent host extent overflow")?;
                }
            }
            recurrent_inventory.push(RecurrentManifest {
                boundary: end,
                initialized: state.is_some(),
                components: self.schema.recurrent[index].clone(),
            });
            sources.push(state);
        }
        let (lease, writer) = host.request(CopyKey::recurrent(identity, end), recurrent_bytes)?;
        let files = if let Some(disk) = host.disk_backend() {
            let count = parameters.iter().filter(|parameter| parameter.plan.is_some()).count()
                + histories.iter().map(|history| history.runs.len()).sum::<usize>()
                + usize::from(writer.is_some() && recurrent_bytes != 0);
            Some(disk.reserve_files(host, count)?)
        } else {
            None
        };
        // All missing objects are claimed before this first yield. Concurrent
        // transactions can join earlier producers but cannot form a wait cycle.
        let plan = if let Some(writer) = writer {
            let mut frozen = Vec::new();
            for group in sources {
                let values = if let Some(group) = group {
                    let mut values = Vec::new();
                    for value in group {
                        let value = value.copy().await?;
                        let bytes = value.numel() * value.dtype().size_in_bytes();
                        queue.record_snapshot_copy(value.device(), bytes as u64);
                        values.push(value.lease_read_bytes(core::slice::from_ref(&(0..bytes)))?);
                    }
                    Some(values)
                } else {
                    None
                };
                frozen.push(values);
            }
            Some((frozen, writer))
        } else {
            None
        };
        Ok(StateExport {
            manifest: StateManifest {
                version: 1,
                schema: self.schema.clone(),
                end,
                histories: inventory,
                recurrent: recurrent_inventory,
            },
            histories,
            parameters,
            recurrent: RecurrentExport { lease, plan },
            files,
            host: host.clone(),
        })
    }
    #[cfg(test)]
    pub(crate) async fn download(&self, lane: usize, blocks: &[u32], end: usize) -> Result<StateCheckpoint> {
        let queue = self.transfer_queue()?;
        let permit = queue.reserve(self.checkpoint_bytes(lane, end)?)?;
        let host = BackingStore::new(u64::MAX);
        let versions = blocks.iter().map(|_| Rc::new(())).collect::<Vec<_>>();
        let plan = self
            .prepare_download(lane, blocks, end, &host, &versions, &Rc::new(()))
            .await?;
        permit
            .spawn(async move { plan.execute(&queue).await })
            .await?
            .into_result()
    }
    pub(crate) async fn validate_parameters(&self, snapshot: &StateCheckpoint) -> Result<()> {
        let queue = self.transfer_queue()?;
        let mut checked = std::collections::HashSet::new();
        let mut plans = Vec::new();
        let mut bytes = 0u64;
        for (history, saved) in self.histories.iter().zip(&snapshot.manifest.histories) {
            if let Some(parameter) = saved.parameters
                && checked.insert((history.id.pool, parameter))
            {
                bytes = bytes
                    .checked_add(self.pools[history.id.pool].encoded_layout().parameter_bytes()?)
                    .context("parameter byte overflow")?;
                plans.push((
                    self.pools[history.id.pool].prepare_parameters()?,
                    snapshot.parameters[parameter].clone(),
                ));
            }
        }
        if plans.is_empty() {
            return Ok(());
        }
        let permit = queue.reserve(bytes)?;
        let retained = snapshot.leases().cloned().collect::<Vec<_>>();
        permit
            .spawn(async move {
                let _retained = retained;
                for (plan, saved) in plans {
                    plan.validate(&saved, &queue).await?;
                }
                Ok(())
            })
            .await?
            .into_result()
    }
    pub(in crate::decoder) async fn prepare_restore(
        &mut self,
        lane: usize,
        blocks: &[u32],
        snapshot: &StateCheckpoint,
    ) -> Result<StateImport> {
        ensure!(lane < self.lanes, "invalid checkpoint lane");
        self.validate_snapshot(snapshot, snapshot.manifest.end)?;
        // Shared parameter equality was checked by the admission path before
        // page reservation; no numerical writes occur during preparation.
        let queue = self.transfer_queue()?;
        let mut histories = Vec::new();
        for (history, saved) in self.histories.iter().zip(&snapshot.histories) {
            histories.push(self.pools[history.id.pool].prepare_import(
                history.id.layer,
                blocks,
                saved,
                queue.chunk_bytes(),
            )?);
        }
        let mut recurrent = Vec::new();
        for (index, values) in snapshot.recurrent.iter().enumerate() {
            let values = if let Some(values) = values {
                let mut local = Vec::new();
                for (source, component) in values.iter().zip(&self.recurrent[index].components) {
                    let bytes = source.bytes().len();
                    let target = TensorMut::full(0u8, &[bytes], &component.spec.device).await?;
                    let source = source.bytes();
                    let mut pieces = Vec::new();
                    for start in (0..bytes).step_by(queue.chunk_bytes()) {
                        let end = (start + queue.chunk_bytes()).min(bytes);
                        // SAFETY: source carries the validated original component
                        // bytes; this independent U8 backing stays private.
                        pieces.push((source.slice(start..end)?, unsafe {
                            target.lease_write_bytes(start..end)?
                        }));
                    }
                    let value = target
                        .to_tensor()
                        .reinterpret_with_shape(component.spec.dtype, &component.spec.dims)?;
                    local.push(ImportValue { value, pieces });
                }
                Some(local)
            } else {
                None
            };
            recurrent.push(values);
        }
        Ok(StateImport {
            _retained: snapshot.leases().cloned().collect(),
            _host: snapshot.host.clone(),
            histories,
            recurrent,
            #[cfg(test)]
            pause: self.restore_pause.clone(),
        })
    }
    #[cfg(test)]
    pub(crate) async fn restore(&mut self, lane: usize, blocks: &[u32], snapshot: &StateCheckpoint) -> Result<()> {
        self.validate_snapshot(snapshot, snapshot.manifest.end)?;
        self.validate_parameters(snapshot).await?;
        let queue = self.transfer_queue()?;
        let permit = queue.reserve(snapshot.transfer_bytes()?)?;
        let plan = self.prepare_restore(lane, blocks, snapshot).await?;
        let job = permit.spawn(async move { plan.execute(&queue).await });
        let ready = job.await?.into_result()?;
        self.stage_restore(lane, ready).await?.finish();
        Ok(())
    }
    pub(in crate::decoder) async fn stage_restore(
        &mut self,
        lane: usize,
        restored: RestoredState,
    ) -> Result<RestoreGuard<'_>> {
        self.rollback();
        let transaction = RestoreGuard {
            storage: self,
            lane,
            complete: false,
        };
        for (index, values) in restored.recurrent.into_iter().enumerate() {
            if let Some(values) = values {
                transaction
                    .storage
                    .stage_recurrent(RecurrentId(index), lane, &values)
                    .await?;
                if let Some(queue) = transaction.storage.transfers.get() {
                    for value in &values {
                        queue.record_snapshot_copy(
                            value.device(),
                            (value.numel() * value.dtype().size_in_bytes()) as u64,
                        );
                    }
                }
            } else {
                transaction.storage.recurrent[index].pending[lane] = Some(false);
            }
        }
        Ok(transaction)
    }
}
impl StateExport {
    pub(in crate::decoder) fn retain_pages(&mut self, owner: std::rc::Rc<dyn std::any::Any>) {
        for plan in &mut self.histories {
            for run in &mut plan.runs {
                run.plan.retain(owner.clone());
            }
        }
    }

    pub(in crate::decoder) async fn execute(mut self, queue: &TransferQueue) -> Result<StateCheckpoint> {
        let mut parameters = Vec::new();
        let mut objects = Vec::new();
        for parameter in self.parameters {
            if let Some((plan, writer)) = parameter.plan {
                let value = if let Some(disk) = self.host.disk_backend() {
                    let pending = disk
                        .create(self.files.as_mut().expect("disk export reservation").take())
                        .await?;
                    let (value, checksums) = plan
                        .execute_file(queue, pending.file.clone(), pending.record.clone())
                        .await?;
                    pending.publish(checksums).await?;
                    value
                } else {
                    plan.execute(queue).await?
                };
                writer.publish(CopyValue::Parameters(value))?;
            }
            let CopyValue::Parameters(value) = parameter.lease.read().await? else {
                anyhow::bail!("host parameter object type mismatch")
            };
            parameters.push(value);
            objects.push(parameter.lease);
        }
        let mut histories = Vec::new();
        let mut history_objects = Vec::new();
        for history in self.histories {
            for run in history.runs {
                let encoded = if let Some(disk) = self.host.disk_backend() {
                    let pending = disk
                        .create(self.files.as_mut().expect("disk export reservation").take())
                        .await?;
                    let (value, checksums) = run
                        .plan
                        .execute_file(queue, pending.file.clone(), pending.record.clone())
                        .await?;
                    pending.publish(checksums).await?;
                    value
                } else {
                    run.plan.execute(queue).await?
                };
                let values = run
                    .pieces
                    .into_iter()
                    .map(|(tokens, writer)| {
                        Ok((
                            writer,
                            CopyValue::History(encoded.slice_tokens(tokens.start, tokens.end)?),
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?;
                if self.host.is_disk() {
                    CopyWriter::publish_batch(values)?;
                } else {
                    // CPU exports already own independent page allocations.
                    // Preserve page-granular reclamation across sliding windows.
                    for (writer, value) in values {
                        writer.publish(value)?;
                    }
                }
            }
            let mut pieces = Vec::new();
            for piece in &history.pieces {
                let CopyValue::History(value) = piece.read().await? else {
                    anyhow::bail!("host history object type mismatch")
                };
                pieces.push(value);
            }
            histories.push(EncodedHistory::concatenate(
                history.layout,
                history.start,
                history.end,
                &pieces,
            )?);
            history_objects.push(history.pieces);
        }
        if let Some((groups, writer)) = self.recurrent.plan {
            let mut recurrent = Vec::new();
            if let Some(disk) = self.host.disk_backend()
                && groups.iter().flatten().flatten().any(|source| !source.is_empty())
            {
                let pending = disk
                    .create(self.files.as_mut().expect("disk export reservation").take())
                    .await?;
                let mut descriptors = Vec::new();
                let mut checksums = Vec::new();
                let mut offset = 0u64;
                for (index, group) in groups.into_iter().enumerate() {
                    let values = if let Some(group) = group {
                        let mut values = Vec::new();
                        for (source, (dims, dtype)) in group.into_iter().zip(&self.manifest.recurrent[index].components)
                        {
                            checksums.extend(queue.download_file(&source, &pending.file, offset).await?);
                            values.push((offset, source.len(), dims.clone(), *dtype));
                            offset = offset
                                .checked_add(source.len() as u64)
                                .context("recurrent file extent overflow")?;
                        }
                        Some(values)
                    } else {
                        None
                    };
                    descriptors.push(values);
                }
                let backing = clumsy_nn::FileBacking::new(
                    pending.file.clone(),
                    pending.file.metadata().await?,
                    pending.record.clone(),
                )?;
                pending.publish(checksums).await?;
                for group in descriptors {
                    recurrent.push(
                        group
                            .map(|group| {
                                group
                                    .into_iter()
                                    .map(|(offset, bytes, dims, dtype)| {
                                        StoredTensor::new(backing.region(offset, bytes)?, dtype, dims)
                                    })
                                    .collect::<Result<Vec<_>>>()
                            })
                            .transpose()?,
                    );
                }
            } else {
                for group in groups {
                    let state = if let Some(group) = group {
                        let mut values = Vec::new();
                        for value in group {
                            values.push(StoredTensor::host(queue.download_value(&value).await?)?);
                        }
                        Some(values)
                    } else {
                        None
                    };
                    recurrent.push(state);
                }
            }
            writer.publish(CopyValue::Recurrent(recurrent))?;
        }
        let CopyValue::Recurrent(recurrent) = self.recurrent.lease.read().await? else {
            anyhow::bail!("host recurrent object type mismatch")
        };
        objects.push(self.recurrent.lease);
        let mut data = StateData {
            identity: Rc::new(()),
            manifest: self.manifest,
            histories,
            parameters,
            recurrent,
            bytes: 0,
            history_objects,
            objects,
        };
        data.bytes = StoredBytes::retained_bytes(
            data.histories
                .iter()
                .flat_map(|history| history.ranges())
                .map(|range| range.bytes())
                .chain(
                    data.parameters
                        .iter()
                        .flat_map(|parameters| parameters.ranges())
                        .map(|range| range.bytes()),
                )
                .chain(data.recurrent.iter().flatten().flatten().map(StoredTensor::bytes)),
        )?;
        Ok(StateCheckpoint { data, host: self.host })
    }
}
impl StateImport {
    pub(in crate::decoder) fn retain_pages(&mut self, owner: std::rc::Rc<dyn std::any::Any>) {
        for plan in &mut self.histories {
            plan.retain(owner.clone());
        }
    }

    #[allow(clippy::await_holding_refcell_ref)] // immutable checkpoint input, copied into owned staging before DMA
    pub(in crate::decoder) async fn execute(self, queue: &TransferQueue) -> Result<RestoredState> {
        #[cfg(test)]
        let mut pause = self.pause;
        for plan in self.histories {
            plan.execute(queue).await?;
            #[cfg(test)]
            if let Some(pause) = pause.take() {
                pause.wait().await;
            }
        }
        let mut recurrent = Vec::new();
        for group in self.recurrent {
            let state = if let Some(group) = group {
                let mut values = Vec::new();
                for value in group {
                    queue
                        .upload_stored_batch(
                            value
                                .pieces
                                .into_iter()
                                .map(|(source, target)| (vec![source], target))
                                .collect(),
                        )
                        .await?;
                    values.push(value.value);
                }
                Some(values)
            } else {
                None
            };
            recurrent.push(state);
        }
        Ok(RestoredState { recurrent })
    }
}

#[cfg(test)]
#[derive(Default)]
pub(in crate::decoder) struct RestorePause {
    entered: std::cell::Cell<bool>,
    released: std::cell::Cell<bool>,
    entered_waker: std::cell::RefCell<Option<std::task::Waker>>,
    waker: std::cell::RefCell<Option<std::task::Waker>>,
}
#[cfg(test)]
impl RestorePause {
    pub(in crate::decoder) fn entered(&self) -> bool {
        self.entered.get()
    }
    pub(in crate::decoder) async fn wait_until_entered(&self) -> Result<()> {
        clumsy_runtime::time::timeout(
            std::time::Duration::from_secs(5),
            std::future::poll_fn(|cx| {
                if self.entered.get() {
                    std::task::Poll::Ready(())
                } else {
                    *self.entered_waker.borrow_mut() = Some(cx.waker().clone());
                    std::task::Poll::Pending
                }
            }),
        )
        .await
        .context("restore did not reach test pause")
    }
    pub(in crate::decoder) fn release(&self) {
        self.released.set(true);
        if let Some(waker) = self.waker.borrow_mut().take() {
            waker.wake();
        }
    }
    async fn wait(&self) {
        self.entered.set(true);
        if let Some(waker) = self.entered_waker.borrow_mut().take() {
            waker.wake();
        }
        std::future::poll_fn(|cx| {
            if self.released.get() {
                std::task::Poll::Ready(())
            } else {
                *self.waker.borrow_mut() = Some(cx.waker().clone());
                std::task::Poll::Pending
            }
        })
        .await
    }
}
