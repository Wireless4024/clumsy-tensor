//! Owned transfers detach movement from the short, owner-checked publication.
use super::*;
use clumsy_nn::TransferJob;

#[derive(Clone)]
struct Boundary {
    lane: u32,
    identity: Rc<()>,
    pool: BlockPool,
    end: usize,
}
/// An exact numerical checkpoint of the captured boundary. It remains valid if
/// its source advances; installing it on that source requires a matching boundary.
#[derive(Clone)]
pub struct DownloadedSnapshot {
    boundary: Boundary,
    tokens: Vec<U24>,
    pub(super) checkpoint: state::StateCheckpoint,
}
pub type SnapshotDownload = TransferJob<DownloadedSnapshot>;
pub type SnapshotRestore = TransferJob<RestoredSnapshot>;
pub struct RestoredSnapshot {
    boundary: Boundary,
    _claim: Rc<()>,
    reservation: Reservation,
    blocks: Vec<u32>,
    state: state::RestoredState,
    metadata: RestoreMetadata,
    checkpoint: state::StateCheckpoint,
}
pub(super) struct RestoreMetadata {
    pub(super) host_objects: Vec<backing::CopyLease>,
    pub(super) tokens: Vec<U24>,
    pub(super) prepared: Option<PreparedPrompt>,
    pub(super) prepared_prefix: Option<usize>,
    pub(super) anchor: Option<state::StateCheckpoint>,
}
impl DownloadedSnapshot {
    pub fn tokens(&self) -> &[U24] {
        &self.tokens
    }
    pub fn manifest(&self) -> &StateManifest {
        self.checkpoint.manifest()
    }
    pub fn payload_bytes(&self) -> u64 {
        self.checkpoint.bytes
    }
}
impl<M: TokenModel> TokenDecoder<'_, M> {
    pub(super) async fn reuse_disk_prefix(
        &mut self,
        lane: u32,
        tokens: &[U24],
        service_pages: usize,
        backing_headroom: Option<u64>,
    ) -> Result<usize> {
        let Some(checkpoint) = self.host.lookup_disk(tokens) else {
            return Ok(0);
        };
        let end = checkpoint.manifest().end();
        if end == 0
            || end > tokens.len()
            || end > self.config.max_seq_len as usize
            || self.history_blocks(end).saturating_add(service_pages) > self.pool.available()
            // A restored prefix can pin part of a larger coalesced file. Skip
            // optional reuse rather than exceeding an admission based on backing.
            || backing_headroom.is_some_and(|free| {
                BackingStore::file_overhang(checkpoint.history_objects.iter().flatten().cloned()) > free
            })
        {
            return Ok(0);
        }
        let metadata = RestoreMetadata {
            host_objects: Vec::new(),
            tokens: tokens[..end].to_vec(),
            prepared: None,
            prepared_prefix: None,
            anchor: None,
        };
        let result = async {
            let ready = self
                .begin_state_restore(lane, checkpoint.clone(), metadata)
                .await?
                .await?
                .into_result()?;
            self.publish_restore(ready).await
        }
        .await;
        match result {
            Ok(()) => {
                self.reused_tokens += end as u64;
                if let Some(disk) = self.host.disk_backend() {
                    disk.prefix_restores.set(disk.prefix_restores.get() + 1);
                }
                Ok(end)
            }
            Err(error) => {
                if let Some(disk) = self.host.disk_backend() {
                    disk.reject(&checkpoint);
                }
                log::debug!("optional disk checkpoint miss: {error:#}");
                Ok(0)
            }
        }
    }
    fn boundary(&self, lane: u32) -> Result<Boundary> {
        let state = self.lanes.get(lane as usize).context("invalid decoder lane")?;
        Ok(Boundary {
            lane,
            identity: state.identity.clone(),
            pool: self.pool.clone(),
            end: state.tokens.len(),
        })
    }
    fn validate_boundary(&self, boundary: &Boundary) -> Result<()> {
        let state = self
            .lanes
            .get(boundary.lane as usize)
            .context("invalid transfer lane")?;
        ensure!(
            self.pool.same_owner(&boundary.pool)
                && Rc::ptr_eq(&state.identity, &boundary.identity)
                && state.tokens.len() == boundary.end,
            "checkpoint transfer belongs to a stale cache or lane boundary"
        );
        Ok(())
    }
    /// Freeze one committed numerical boundary and return a local owned job.
    /// The caller may continue other lanes or disjoint appends before awaiting it.
    pub async fn begin_download(&mut self, lane: u32) -> Result<SnapshotDownload> {
        self.require_host()?;
        self.namespace_bound = true;
        let info = self.info(lane)?;
        ensure!(
            self.lanes[lane as usize].restoring.strong_count() == 0,
            "lane has an unfinished restore"
        );
        let existing = self.lanes[lane as usize]
            .checkpoint
            .clone()
            .filter(|checkpoint| checkpoint.manifest().end() == info.seq_len as usize);
        let bytes = if let Some(checkpoint) = &existing {
            checkpoint.transfer_bytes()?
        } else {
            self.cache
                .storage()
                .checkpoint_bytes(lane as usize, info.seq_len as usize)?
        };
        let queue = self.cache.storage().transfer_queue()?;
        let permit = queue.reserve(bytes)?;
        let boundary = self.boundary(lane)?;
        let tokens = self.lanes[lane as usize].tokens.clone();
        if let Some(checkpoint) = existing {
            return Ok(permit.spawn(async move {
                Ok(DownloadedSnapshot {
                    boundary,
                    tokens,
                    checkpoint,
                })
            }));
        }
        let blocks = self.block_table(lane)?.to_vec();
        let versions = self.pool.versions(&blocks);
        let pages = Rc::new(self.pool.lease(&blocks)?);
        let mut plan = self
            .cache
            .storage()
            .prepare_checkpoint(
                lane as usize,
                &blocks,
                info.seq_len as usize,
                &self.host,
                &versions,
                &self.lanes[lane as usize].identity,
            )
            .await?;
        plan.retain_pages(pages);
        let reusable =
            self.lanes[lane as usize].prepared.is_none() && self.lanes[lane as usize].prepared_prefix.is_none();
        let backing = self.host.clone();
        Ok(permit.spawn(async move {
            let result = plan.execute(&queue).await;
            backing.observe_io(&queue);
            let checkpoint = result?;
            if reusable
                && let Some(disk) = checkpoint.host.disk_backend()
                && let Err(error) = disk.remember(&tokens, &checkpoint).await
            {
                disk.publication_failures.set(disk.publication_failures.get() + 1);
                log::debug!("optional KV restart index was not published: {error:#}");
            }
            Ok(DownloadedSnapshot {
                boundary,
                tokens,
                checkpoint,
            })
        }))
    }
    /// Install only on the unchanged boundary. Source advancement does not alter
    /// the checkpoint's bytes, but it cannot become a backup for a later boundary.
    pub fn publish_download(&mut self, ready: DownloadedSnapshot) -> Result<()> {
        self.validate_boundary(&ready.boundary)?;
        let lane = ready.boundary.lane as usize;
        ensure!(
            self.host.same_owner(&ready.checkpoint.host),
            "checkpoint host owner mismatch"
        );
        let validated = self
            .cache
            .storage()
            .validate_checkpoint(ready.checkpoint, ready.boundary.end)?;
        self.lanes[lane].checkpoint = Some(validated.into_checkpoint());
        Ok(())
    }
    pub(super) async fn begin_checkpoint(&mut self, lane: u32, required: bool) -> Result<SnapshotDownload> {
        match self.begin_download(lane).await {
            Err(error)
                if required
                    && Self::backing_full(&error)
                    && (self.host.is_disk() || self.lanes.iter().any(|lane| lane.anchor.is_some())) =>
            {
                self.reclaim_anchors();
                self.begin_download(lane).await
            }
            result => result,
        }
    }
    pub(super) async fn make_checkpoint(&mut self, lane: u32, required: bool) -> Result<state::StateCheckpoint> {
        let ready = self.begin_checkpoint(lane, required).await?.await?.into_result()?;
        self.validate_boundary(&ready.boundary)?;
        Ok(ready.checkpoint)
    }
    /// Begin restoring an offloaded lane without borrowing the decoder while
    /// its private pages are filled. The lane stays unavailable until publication.
    pub async fn begin_restore(&mut self, lane: u32) -> Result<SnapshotRestore> {
        self.require_host()?;
        let state = self.lanes.get(lane as usize).context("invalid restore lane")?;
        ensure!(!state.resident, "restore requires an offloaded lane");
        let checkpoint = state.checkpoint.clone().context("offloaded lane has no checkpoint")?;
        let metadata = RestoreMetadata {
            host_objects: state.host_objects.clone(),
            tokens: state.tokens.clone(),
            prepared: state.prepared.clone(),
            prepared_prefix: state.prepared_prefix,
            anchor: state.anchor.clone(),
        };
        self.begin_state_restore(lane, checkpoint, metadata).await
    }
    pub(super) async fn begin_state_restore(
        &mut self,
        lane: u32,
        checkpoint: state::StateCheckpoint,
        metadata: RestoreMetadata,
    ) -> Result<SnapshotRestore> {
        let validated = self
            .cache
            .storage()
            .validate_checkpoint(checkpoint, metadata.tokens.len())?;
        self.begin_validated_restore(lane, validated, metadata).await
    }
    pub(super) async fn begin_validated_restore(
        &mut self,
        lane: u32,
        validated: state::ValidatedCheckpoint,
        metadata: RestoreMetadata,
    ) -> Result<SnapshotRestore> {
        let state = self.lanes.get(lane as usize).context("invalid restore lane")?;
        ensure!(state.restoring.strong_count() == 0, "lane has an unfinished restore");
        self.check_pages(
            self.history_blocks(metadata.tokens.len()),
            self.history_blocks(metadata.tokens.len()),
        )?;
        let validation = self.cache.storage().validate_parameters(&validated).await;
        let queue = self.cache.storage().transfer_queue()?;
        self.host.observe_io(&queue);
        validation?;
        let permit = queue.reserve(validated.transfer_bytes()?)?;
        let boundary = self.boundary(lane)?;
        let mut reservation = Reservation {
            pool: self.pool.clone(),
            allocated: Vec::new(),
            committed: false,
        };
        let mut blocks = Vec::new();
        for _ in 0..self.history_blocks(metadata.tokens.len()) {
            blocks.push(reservation.allocate()? as u32);
        }
        let pages = Rc::new(self.pool.lease(&blocks)?);
        let mut plan = self
            .cache
            .storage_mut()
            .prepare_restore(lane as usize, &blocks, &validated)
            .await?;
        plan.retain_pages(pages);
        let checkpoint = validated.into_checkpoint();
        let claim = Rc::new(());
        self.lanes[lane as usize].restoring = Rc::downgrade(&claim);
        Ok(permit.spawn(async move {
            let result = plan.execute(&queue).await;
            checkpoint.host.observe_io(&queue);
            let state = result?;
            Ok(RestoredSnapshot {
                boundary,
                _claim: claim,
                reservation,
                blocks,
                state,
                metadata,
                checkpoint,
            })
        }))
    }
    pub async fn publish_restore(&mut self, mut ready: RestoredSnapshot) -> Result<()> {
        self.validate_boundary(&ready.boundary)?;
        let lane = ready.boundary.lane as usize;
        let identity = Rc::new(());
        let aliases = self.cache.storage().checkpoint_aliases(
            &ready.checkpoint,
            &self.pool.versions(&ready.blocks),
            &identity,
        )?;
        let staged = self.cache.storage_mut().stage_restore(lane, ready.state).await?;
        // Joining stores is permanent. Nothing after it may fail or suspend.
        self.host.merge(&ready.checkpoint.host)?;
        for (key, lease) in aliases {
            self.host.alias(key, lease);
        }
        staged.finish();
        self.cache.storage_mut().commit();
        ready.reservation.committed = true;
        let state = &mut self.lanes[lane];
        state.identity = identity;
        state.prefix = None;
        state.publish_prefixes = ready.metadata.tokens.is_empty();
        state.tokens = ready.metadata.tokens;
        state.prepared = ready.metadata.prepared;
        state.prepared_prefix = ready.metadata.prepared_prefix;
        state.anchor = ready.metadata.anchor;
        state.host_objects = ready.metadata.host_objects;
        state.resident = true;
        state.checkpoint = Some(ready.checkpoint);
        if state.prepared.is_none() && self.cache.storage().supports_prefix() {
            publish(
                &ready.reservation.pool,
                state,
                &mut ready.blocks,
                0,
                self.config.block_size as usize,
            );
        }
        if !ready.blocks.is_empty() {
            let start = lane * self.layout.blocks_per_lane as usize;
            self.tables[start..start + ready.blocks.len()].copy_from_slice(&ready.blocks);
        }
        Ok(())
    }
}
