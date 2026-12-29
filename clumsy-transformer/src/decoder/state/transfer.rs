//! Numerical plans own every range; decoder publication owns lane identity.
use super::*;
use crate::decoder::BackingStore;
use crate::decoder::backing::{
    CopyKey,
    CopyLease,
    CopyValue,
    CopyWriter,
};
use clumsy_tensor::transfer::{
    DenseExport,
    DenseImport,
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
#[derive(Default)]
struct HistoryExport {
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
    plan: Option<(DenseExport, CopyWriter)>,
}
pub(in crate::decoder) struct StateImport {
    _retained: Vec<CopyLease>,
    _host: BackingStore,
    #[cfg(test)]
    pause: Option<std::rc::Rc<RestorePause>>,
    histories: Vec<EncodedImport>,
    recurrent: Vec<Option<DenseImport>>,
}
pub(in crate::decoder) struct RestoredState {
    recurrent: Vec<Option<Box<[Tensor]>>>,
}

pub(in crate::decoder) fn pages(tokens: Range<usize>, block: usize) -> impl Iterator<Item = Range<usize>> {
    (tokens.start / block..tokens.end.div_ceil(block)).map(move |page| {
        let start = page * block;
        tokens.start.max(start)..tokens.end.min(start.saturating_add(block))
    })
}

enum CheckpointPart {
    Parameters(usize),
    History(HistoryId, Range<usize>),
    Recurrent,
}

impl LaneStorage {
    pub(in crate::decoder) fn checkpoint_aliases<'a>(
        &self,
        checkpoint: &'a StateCheckpoint,
        versions: &[Rc<()>],
        identity: &Rc<()>,
    ) -> Result<Vec<(CopyKey, &'a CopyLease)>> {
        let mut aliases = Vec::new();
        for (group, objects) in checkpoint.history_objects.iter().enumerate() {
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
            if let Some(parameter) = checkpoint.manifest.histories[group].parameters {
                aliases.push((
                    CopyKey::parameters(&self.identity, id.pool),
                    &checkpoint.objects[parameter],
                ));
            }
        }
        aliases.push((
            CopyKey::recurrent(identity, checkpoint.manifest.end),
            checkpoint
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
    fn history_pages<'a>(
        &'a self,
        end: usize,
        versions: &'a [Rc<()>],
    ) -> impl Iterator<Item = (HistoryId, EncodedLayout, Range<usize>, Option<CopyKey>)> + 'a {
        self.histories.iter().map(|history| history.id).flat_map(move |id| {
            let layout = self.pools[id.pool].encoded_layout();
            let block = layout.block_size as usize;
            pages(self.history_start(id, end)..end, block).map(move |tokens| {
                let key = versions
                    .get(tokens.start / block)
                    .map(|version| CopyKey::history(version, id.index, tokens.start, tokens.end));
                (id, layout, tokens, key)
            })
        })
    }

    /// Admission and claiming must see the same objects, including one shared
    /// parameter set per pool and one recurrence object for the whole boundary.
    fn checkpoint_objects<'a>(
        &'a self,
        lane: usize,
        end: usize,
        versions: &'a [Rc<()>],
        identity: &'a Rc<()>,
    ) -> impl Iterator<Item = Result<(CheckpointPart, CopyKey, u64)>> + 'a {
        let parameters = self.pools.iter().enumerate().filter_map(|(index, pool)| {
            let bytes = pool.encoded_layout().parameter_bytes();
            if matches!(bytes, Ok(0)) {
                return None;
            }
            Some(bytes.map(|bytes| {
                (
                    CheckpointPart::Parameters(index),
                    CopyKey::parameters(&self.identity, index),
                    bytes,
                )
            }))
        });
        let histories = self.history_pages(end, versions).map(|(id, layout, tokens, key)| {
            let key = key.context("checkpoint page version is missing")?;
            let bytes = layout.history_bytes(tokens.start, tokens.end)?;
            Ok((CheckpointPart::History(id, tokens), key, bytes))
        });
        parameters.chain(histories).chain(std::iter::once_with(move || {
            Ok((
                CheckpointPart::Recurrent,
                CopyKey::recurrent(identity, end),
                self.recurrent_bytes(Some(lane))?,
            ))
        }))
    }
    pub(in crate::decoder) fn missing_host_bytes(
        &self,
        lane: usize,
        end: usize,
        host: &BackingStore,
        versions: &[Rc<()>],
        identity: &Rc<()>,
    ) -> Result<u64> {
        self.checkpoint_objects(lane, end, versions, identity)
            .try_fold(0u64, |total, object| {
                let (_, key, bytes) = object?;
                total
                    .checked_add(host.missing_bytes(&key, bytes)?)
                    .context("host extent overflow")
            })
    }
    pub(in crate::decoder) fn history_copies(
        &self,
        end: usize,
        host: &BackingStore,
        versions: &[Rc<()>],
    ) -> Vec<CopyLease> {
        self.history_pages(end, versions)
            .filter_map(|(_, _, _, key)| host.lookup(&key?))
            .collect()
    }
    pub(in crate::decoder) async fn prepare_checkpoint(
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
        let mut histories = self
            .histories
            .iter()
            .map(|_| HistoryExport::default())
            .collect::<Vec<_>>();
        let mut recurrent = None;
        let mut pending = Vec::new();
        let mut run_bytes = 0u64;
        for object in self.checkpoint_objects(lane, end, versions, identity) {
            let (part, key, bytes) = object?;
            let (lease, writer) = host.request(key, bytes)?;
            match part {
                CheckpointPart::Parameters(index) => {
                    parameter_ids[index] = Some(parameters.len());
                    let plan = writer
                        .map(|writer| Ok::<_, anyhow::Error>((self.pools[index].prepare_parameters()?, writer)))
                        .transpose()?;
                    parameters.push(ParameterPlan { lease, plan });
                }
                CheckpointPart::History(id, tokens) => {
                    let history = &mut histories[id.index];
                    history.pieces.push(lease);
                    let mut flush = |pending: &mut Vec<(Range<usize>, CopyWriter)>| -> Result<()> {
                        if let (Some((first, _)), Some((last, _))) = (pending.first(), pending.last()) {
                            history.runs.push(HistoryRun {
                                plan: self.pools[id.pool].prepare_export(id.layer, blocks, first.start, last.end)?,
                                pieces: std::mem::take(pending),
                            });
                        }
                        Ok(())
                    };
                    // Pages are disjoint encoding units, even for a partial FP8 page.
                    if writer.is_none() || run_bytes.saturating_add(bytes) > queue.chunk_bytes() as u64 {
                        flush(&mut pending)?;
                        run_bytes = 0;
                    }
                    if let Some(writer) = writer {
                        let last = tokens.end == end;
                        pending.push((tokens, writer));
                        run_bytes += bytes;
                        if last {
                            flush(&mut pending)?;
                            run_bytes = 0;
                        }
                    }
                }
                CheckpointPart::Recurrent => recurrent = Some((lease, writer, bytes)),
            }
        }
        let (lease, writer, recurrent_bytes) = recurrent.context("missing checkpoint recurrence")?;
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
            let mut sources = Vec::new();
            for index in 0..self.recurrent.len() {
                if let Some(group) = self.recurrent(RecurrentId(index), lane)? {
                    sources.extend(group);
                }
            }
            Some((DenseExport::prepare(&queue, sources).await?, writer))
        } else {
            None
        };
        Ok(StateExport {
            manifest: StateManifest {
                version: 1,
                schema: self.schema.clone(),
                end,
                histories: self
                    .histories
                    .iter()
                    .map(|history| HistoryManifest {
                        layout: self.pools[history.id.pool].encoded_layout(),
                        tokens: self.history_start(history.id, end)..end,
                        parameters: parameter_ids[history.id.pool],
                    })
                    .collect(),
                recurrent: self
                    .recurrent
                    .iter()
                    .zip(&self.schema.recurrent)
                    .map(|(group, components)| RecurrentManifest {
                        boundary: end,
                        initialized: group.valid[lane],
                        components: components.clone(),
                    })
                    .collect(),
            },
            histories,
            parameters,
            recurrent: RecurrentExport { lease, plan },
            files,
            host: host.clone(),
        })
    }
    pub(in crate::decoder) async fn validate_parameters(&self, validated: &ValidatedCheckpoint) -> Result<()> {
        let checkpoint = &validated.0;
        let queue = self.transfer_queue()?;
        let mut checked = std::collections::HashSet::new();
        let mut plans = Vec::new();
        let mut bytes = 0u64;
        for (history, saved) in self.histories.iter().zip(&checkpoint.manifest.histories) {
            if let Some(parameter) = saved.parameters
                && checked.insert((history.id.pool, parameter))
            {
                bytes = bytes
                    .checked_add(self.pools[history.id.pool].encoded_layout().parameter_bytes()?)
                    .context("parameter byte overflow")?;
                plans.push((
                    self.pools[history.id.pool].prepare_parameters()?,
                    checkpoint.parameters[parameter].clone(),
                ));
            }
        }
        if plans.is_empty() {
            return Ok(());
        }
        let permit = queue.reserve(bytes)?;
        let retained = checkpoint.leases().cloned().collect::<Vec<_>>();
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
        validated: &ValidatedCheckpoint,
    ) -> Result<StateImport> {
        ensure!(lane < self.lanes, "invalid checkpoint lane");
        let checkpoint = &validated.0;
        // Shared parameter equality was checked by the admission path before
        // page reservation; no numerical writes occur during preparation.
        let queue = self.transfer_queue()?;
        let mut histories = Vec::new();
        for (history, saved) in self.histories.iter().zip(&checkpoint.histories) {
            histories.push(self.pools[history.id.pool].prepare_import(
                history.id.layer,
                blocks,
                saved,
                queue.chunk_bytes(),
            )?);
        }
        let mut recurrent = Vec::new();
        for (index, values) in checkpoint.recurrent.iter().enumerate() {
            let values = if let Some(values) = values {
                let devices = self.recurrent[index]
                    .components
                    .iter()
                    .map(|component| &component.spec.device);
                Some(DenseImport::prepare(&queue, values.iter().zip(devices)).await?)
            } else {
                None
            };
            recurrent.push(values);
        }
        Ok(StateImport {
            _retained: checkpoint.leases().cloned().collect(),
            _host: checkpoint.host.clone(),
            histories,
            recurrent,
            #[cfg(test)]
            pause: self.restore_pause.clone(),
        })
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
        // The three concrete plans differ in their outputs, not in when a file
        // may become visible. An empty recurrence consumes no reservation.
        macro_rules! export {
            ($plan:expr, $has_payload:expr) => {{
                if let Some(disk) = self.host.disk_backend().filter(|_| $has_payload) {
                    let pending = disk
                        .create(self.files.as_mut().expect("disk export reservation").take())
                        .await?;
                    let (value, checksums) = $plan
                        .execute_file(queue, pending.file.clone(), pending.record.clone())
                        .await?;
                    pending.publish(checksums).await?;
                    value
                } else {
                    $plan.execute(queue).await?
                }
            }};
        }
        let mut parameters = Vec::new();
        let mut objects = Vec::new();
        for parameter in self.parameters {
            if let Some((plan, writer)) = parameter.plan {
                let value = export!(plan, true);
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
        for (history, saved) in self.histories.into_iter().zip(&self.manifest.histories) {
            for run in history.runs {
                let encoded = export!(run.plan, true);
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
                saved.layout,
                saved.tokens.start,
                saved.tokens.end,
                &pieces,
            )?);
            history_objects.push(history.pieces.into_boxed_slice());
        }
        if let Some((plan, writer)) = self.recurrent.plan {
            let mut values = export!(plan, plan.has_payload()).into_iter();
            let recurrent = self
                .manifest
                .recurrent
                .iter()
                .map(|group| {
                    group
                        .initialized
                        .then(|| values.by_ref().take(group.components.len()).collect())
                })
                .collect();
            writer.publish(CopyValue::Recurrent(recurrent))?;
        }
        let CopyValue::Recurrent(recurrent) = self.recurrent.lease.read().await? else {
            anyhow::bail!("host recurrent object type mismatch")
        };
        objects.push(self.recurrent.lease);
        let data = StateData::new(
            self.manifest,
            histories,
            parameters,
            recurrent,
            history_objects,
            objects,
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
                Some(group.execute(queue).await?)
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
