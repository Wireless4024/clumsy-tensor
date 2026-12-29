use super::*;
use crate::decoder::{
    DecoderConfig,
    LaneStorage,
    StateSpec,
    StateTensor,
};
use clumsy_nn::{
    BF16,
    Device,
    Tensor,
};

#[cfg(unix)]
#[path = "fd_tests.rs"]
mod fd_tests;

thread_local! {
    static VERIFICATION_WORK: Cell<(usize, u64)> = const { Cell::new((0, 0)) };
}
pub(super) fn verification_work(calls: usize, bytes: usize) {
    VERIFICATION_WORK.with(|work| {
        let (prior_calls, prior_bytes) = work.get();
        work.set((prior_calls + calls, prior_bytes + bytes as u64));
    });
}

fn measured_scan(config: &DiskCacheConfig) -> Result<(Vec<(PathBuf, CheckpointRecord)>, u64, (usize, u64))> {
    VERIFICATION_WORK.set((0, 0));
    let (records, rejected) = scan(
        &config.directory,
        &config.namespace,
        config.capacity_bytes,
        config.capacity_files,
    )?;
    Ok((records, rejected, VERIFICATION_WORK.get()))
}

pub(in crate::decoder) struct Fixture(pub(in crate::decoder) PathBuf);
impl Fixture {
    pub(in crate::decoder) fn new(label: &str) -> Self {
        Self(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../target/kv-disk-tests")
                .join(unique(label, "dir")),
        )
    }
    pub(in crate::decoder) fn config(&self, capacity: u64) -> DiskCacheConfig {
        DiskCacheConfig {
            directory: self.0.clone(),
            capacity_bytes: capacity,
            capacity_files: DiskCacheConfig::DEFAULT_CAPACITY_FILES,
            host_bytes: 0,
            namespace: "test-model-v1".into(),
        }
    }
    fn indexes(&self) -> Result<Vec<PathBuf>> {
        Ok(std::fs::read_dir(&self.0)?
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
            .collect())
    }
    fn payload_bytes(&self) -> Result<u64> {
        std::fs::read_dir(&self.0)?.try_fold(0, |sum, entry| {
            let entry = entry?;
            Ok(sum
                + if entry.path().extension().is_some_and(|ext| ext == "data") {
                    entry.metadata()?.len()
                } else {
                    0
                })
        })
    }
    fn payload_files(&self) -> Result<usize> {
        std::fs::read_dir(&self.0)?.try_fold(0, |count, entry| {
            Ok(count + usize::from(entry?.path().extension().is_some_and(|ext| ext == "data")))
        })
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn spec(device: &Device, width: usize) -> StateSpec {
    let mut spec = StateSpec::default();
    spec.history(device.clone(), 2, width, None);
    spec.history(device.clone(), 2, width, None);
    spec.recurrent(vec![StateTensor {
        dims: Box::new([2, 3]),
        dtype: DType::F32,
        device: device.clone(),
    }]);
    spec
}
async fn storage(device: &Device, end: usize, width: usize) -> Result<LaneStorage> {
    let mut storage = LaneStorage::new(
        DecoderConfig {
            lane_count: 1,
            max_seq_len: end as u32,
            block_size: 16,
            ..Default::default()
        }
        .cache_layout()?,
        spec(device, width),
    )
    .await?;
    storage.configure_transfers(0)?;
    Ok(storage)
}
async fn checkpoint(
    store: &BackingStore,
    device: &Device,
    end: usize,
    width: usize,
) -> Result<(LaneStorage, StateCheckpoint, Vec<Vec<u8>>)> {
    let mut storage = storage(device, end, width).await?;
    let blocks = (0..end.div_ceil(16) as u32).collect::<Vec<_>>();
    let values = (0..end * 2 * width)
        .map(|index| BF16::from_f32((index % 251) as f32 / 64. - 2.))
        .collect::<Vec<_>>();
    let key = Tensor::from_slice_on(&values, &[end, 2, width], device).await?;
    let value = Tensor::from_slice_on(
        &values.iter().rev().copied().collect::<Vec<_>>(),
        &[end, 2, width],
        device,
    )
    .await?;
    // The specification is deliberately built twice to obtain its opaque IDs.
    let mut ids = StateSpec::default();
    for _ in 0..2 {
        let history = ids.history(device.clone(), 2, width, None);
        storage.write_history(history, &blocks, 0, [&key, &value]).await?;
    }
    let recurrent = ids.recurrent(vec![StateTensor {
        dims: Box::new([2, 3]),
        dtype: DType::F32,
        device: device.clone(),
    }]);
    storage
        .stage_recurrent(
            recurrent,
            0,
            &[Tensor::from_slice_on(&[1f32, 2., 3., 4., 5., 6.], &[2, 3], device).await?],
        )
        .await?;
    storage.commit();
    let expected = bytes(&storage.download(0, &blocks, end).await?)?;
    let queue = storage.transfer_queue()?;
    let permit = queue.reserve(storage.checkpoint_bytes(0, end)?)?;
    let versions = blocks.iter().map(|_| Rc::new(())).collect::<Vec<_>>();
    let plan = storage
        .prepare_checkpoint(0, &blocks, end, store, &versions, &Rc::new(()))
        .await?;
    let copy = queue.clone();
    let snapshot = permit
        .spawn(async move { plan.execute(&copy).await })
        .await?
        .into_result()?;
    store.observe_io(&queue);
    Ok((storage, snapshot, expected))
}
fn bytes(snapshot: &StateCheckpoint) -> Result<Vec<Vec<u8>>> {
    snapshot
        .tensors()
        .map(|tensor| Ok(tensor.as_slice::<u8>()?.to_vec()))
        .collect()
}
async fn restore(
    device: &Device,
    snapshot: &StateCheckpoint,
    width: usize,
    expected: &[Vec<u8>],
) -> Result<LaneStorage> {
    let end = snapshot.manifest().end();
    let mut target = storage(device, end, width).await?;
    let blocks = (0..end.div_ceil(16) as u32).collect::<Vec<_>>();
    target.restore(0, &blocks, snapshot).await?;
    target.commit();
    assert_eq!(bytes(&target.download(0, &blocks, end).await?)?, expected);
    snapshot.host.observe_io(&target.transfer_queue()?);
    Ok(target)
}
async fn bounded_roundtrip(device: Device, worker: bool) -> Result<()> {
    let fixture = Fixture::new("bounded");
    let store = BackingStore::disk(fixture.config(32 * 1024 * 1024)).await?;
    let (source, snapshot, expected) = checkpoint(&store, &device, 8192, 128).await?;
    let queue = source.transfer_queue()?;
    assert!(snapshot.bytes > queue.staging_bytes() as u64);
    assert_eq!(queue.staging_bytes(), 8 * 1024 * 1024);
    assert!(
        snapshot.tensors().next().is_none(),
        "disk payload must not materialize a full host checkpoint"
    );
    assert_eq!(store.host_usage().retained_bytes, 0);
    assert_eq!(fixture.payload_bytes()?, store.usage().retained_bytes);
    let target = restore(&device, &snapshot, 128, &expected).await?;
    assert_eq!(queue.peak_staging_slots(), 2);
    assert!(target.transfer_queue()?.peak_staging_slots() <= 2);
    let status = store.disk_status().unwrap();
    store.observe_io(&queue);
    assert_eq!(store.disk_status().unwrap()["io"], status["io"]);
    // KV files use host staging, never DMA-BUF reads.
    assert_eq!(status["io"]["dma_buf"]["reads"], 0);
    if worker {
        assert_eq!(status["io"]["fixed"]["writes"], 0);
        assert!(status["io"]["worker"]["writes"].as_u64().unwrap() > 0);
        assert!(status["io"]["worker"]["reads"].as_u64().unwrap() > 0);
        assert!(status["io"]["fallback_selections"].as_u64().unwrap() > 0);
        assert!(status["io"]["last_fallback"].is_string());
    } else {
        assert!(
            status["io"]["fixed"]["writes"].as_u64().unwrap()
                + status["io"]["ordinary"]["writes"].as_u64().unwrap()
                + status["io"]["worker"]["writes"].as_u64().unwrap()
                + status["io"]["standard"]["writes"].as_u64().unwrap()
                > 0
        );
    }
    println!(
        "DISK_BOUNDED device={device:?} payload={} staging={} peak_slots={} restore_peak_slots={} status={status}",
        snapshot.bytes,
        queue.staging_bytes(),
        queue.peak_staging_slots(),
        target.transfer_queue()?.peak_staging_slots()
    );
    Ok(())
}
#[test]
fn disk_context_larger_than_staging_uses_worker_fallback() -> Result<()> {
    clumsy_runtime::Runtime::builder()
        .backend(clumsy_runtime::Backend::Poll)
        .build()?
        .block_on(bounded_roundtrip(Device::Cpu, true))
}
#[clumsy_compute_macros::test]
async fn disk_context_larger_than_staging_roundtrip() -> Result<()> {
    bounded_roundtrip(Device::Cpu, false).await
}
#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires explicitly selected native device"]
async fn disk_context_larger_than_staging_native() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(!matches!(device, Device::Cpu), "select a native device");
    bounded_roundtrip(device, false).await
}
#[cfg(any(feature = "cuda", feature = "hip"))]
#[test]
#[ignore = "requires explicitly selected native device"]
fn disk_context_larger_than_staging_native_fallback() -> Result<()> {
    clumsy_runtime::Runtime::builder()
        .backend(clumsy_runtime::Backend::Poll)
        .build()?
        .block_on(async {
            let device = Device::from_env()?;
            ensure!(!matches!(device, Device::Cpu), "select a native device");
            bounded_roundtrip(device, true).await
        })
}
#[clumsy_compute_macros::test]
async fn disk_restart_validates_complete_compatible_records_and_ownership() -> Result<()> {
    let fixture = Fixture::new("restart");
    let config = fixture.config(8192);
    let tokens = (0..16).map(U24::new).collect::<Vec<_>>();
    let expected;
    {
        let store = BackingStore::disk(config.clone()).await?;
        assert!(
            BackingStore::disk(config.clone()).await.is_err(),
            "only one live directory owner"
        );
        let (_, snapshot, reference) = checkpoint(&store, &Device::Cpu, 16, 16).await?;
        expected = reference;
        store.disk_backend().unwrap().remember(&tokens, &snapshot).await?;
        assert_eq!(fixture.indexes()?.len(), 1);
    }
    assert!(fixture.payload_bytes()? > 0);
    let partial = fixture.0.join(format!("{}.partial", unique("kv", "data")));
    std::fs::write(&partial, b"unfinished")?;
    std::fs::write(fixture.0.join("unrelated.txt"), b"keep")?;
    {
        let store = BackingStore::disk(config.clone()).await?;
        assert!(!partial.exists());
        assert!(fixture.0.join("unrelated.txt").exists());
        let mut prompt = tokens.clone();
        prompt.push(U24::new(21));
        let snapshot = store
            .lookup_disk(&prompt)
            .context("compatible complete prefix missing")?;
        assert_eq!(snapshot.manifest().end(), 16);
        assert!(
            store.lookup_disk(&tokens[..15]).is_none(),
            "a hybrid checkpoint cannot be shortened"
        );
        restore(&Device::Cpu, &snapshot, 16, &expected).await?;
        assert_eq!(store.usage().retained_bytes, fixture.payload_bytes()?);
    }
    let mut incompatible = config;
    incompatible.namespace = "changed-model".into();
    let store = BackingStore::disk(incompatible).await?;
    assert!(store.lookup_disk(&tokens).is_none());
    assert_eq!(fixture.payload_bytes()?, 0);
    assert!(fixture.indexes()?.is_empty());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn disk_restart_verifies_shared_payloads_once_per_open() -> Result<()> {
    let fixture = Fixture::new("shared-verification");
    let config = fixture.config(32 * 1024 * 1024);
    let keys = (0..5).map(|key| vec![U24::new(key + 1); 16]).collect::<Vec<_>>();
    let expected;
    let unique_bytes;
    let unique_files;
    {
        let store = BackingStore::disk(config.clone()).await?;
        let (_, shared, reference) = checkpoint(&store, &Device::Cpu, 16, 16).await?;
        expected = reference;
        for key in &keys[..4] {
            store.disk_backend().unwrap().remember(key, &shared).await?;
        }
        let (_, independent, _) = checkpoint(&store, &Device::Cpu, 16, 16).await?;
        store.disk_backend().unwrap().remember(&keys[4], &independent).await?;
        unique_bytes = fixture.payload_bytes()?;
        unique_files = fixture.payload_files()?;
        assert_eq!(unique_files, 6);
        assert_eq!(fixture.indexes()?.len(), keys.len());
    }
    for open in 0..2 {
        let (records, rejected, work) = measured_scan(&config)?;
        println!(
            "restart verification open={open}: indexes={}, calls={}, read_bytes={}, unique_files={unique_files}, unique_bytes={unique_bytes}",
            records.len(),
            work.0,
            work.1,
        );
        assert_eq!(records.len(), keys.len());
        assert_eq!(rejected, 0);
        assert_eq!(work, (unique_files, unique_bytes));
        let store = BackingStore::disk(config.clone()).await?;
        for key in &keys {
            let snapshot = store.lookup_disk(key).context("verified boundary missing")?;
            restore(&Device::Cpu, &snapshot, 16, &expected).await?;
        }
        assert_eq!(store.usage().retained_bytes, unique_bytes);
    }

    let index = fixture
        .indexes()?
        .into_iter()
        .map(|path| Ok(serde_json::from_slice::<CheckpointRecord>(&std::fs::read(path)?)?))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .find(|record| record.tokens[0] == u32::from(keys[0][0]))
        .unwrap();
    let path = fixture.0.join(&index.files[0].name);
    let mut payload = std::fs::read(&path)?;
    payload[0] ^= 1;
    std::fs::write(path, payload)?;
    let (records, rejected, work) = measured_scan(&config)?;
    println!(
        "restart after corruption: accepted={}, rejected={rejected}, calls={}",
        records.len(),
        work.0
    );
    assert_eq!(records.len(), 1);
    assert_eq!(rejected, 4);
    assert_eq!(
        work.0, 7,
        "each corrupt candidate retries; the independent files are still verified"
    );
    let store = BackingStore::disk(config).await?;
    for key in &keys[..4] {
        assert!(store.lookup_disk(key).is_none());
    }
    let snapshot = store
        .lookup_disk(&keys[4])
        .context("independent boundary lost to shared corruption")?;
    restore(&Device::Cpu, &snapshot, 16, &expected).await?;
    assert_eq!(store.usage().retained_bytes, unique_bytes / 2);
    assert_eq!(fixture.payload_bytes()?, unique_bytes / 2);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn disk_restart_verification_rejects_conflicting_shared_metadata() -> Result<()> {
    for (case, conflict_first) in [
        ("length", false),
        ("digest", false),
        ("offset", false),
        ("extent-length", false),
        ("missing-checksum", false),
        ("repartitioned", false),
        ("length", true),
        ("digest", true),
    ] {
        let fixture = Fixture::new(case);
        let config = fixture.config(8192);
        let keys = [vec![U24::new(1); 16], vec![U24::new(2); 16]];
        let expected;
        let retained;
        {
            let store = BackingStore::disk(config.clone()).await?;
            let (_, snapshot, reference) = checkpoint(&store, &Device::Cpu, 16, 16).await?;
            expected = reference;
            retained = snapshot.bytes;
            for key in &keys {
                store.disk_backend().unwrap().remember(key, &snapshot).await?;
            }
        }
        let mut indexes = fixture.indexes()?;
        indexes.sort();
        // The scanner considers the lexically newest index first.
        let index = &indexes[usize::from(conflict_first)];
        let mut descriptor: CheckpointRecord = serde_json::from_slice(&std::fs::read(index)?)?;
        let invalid = descriptor.tokens.iter().copied().map(U24::new).collect::<Vec<_>>();
        let valid = keys.iter().find(|key| **key != invalid).unwrap();
        let file = &mut descriptor.files[0];
        match case {
            "length" => file.bytes += 1,
            "digest" => file.checksums[0].sha256[0] ^= 1,
            "offset" => file.checksums[0].offset += 1,
            "extent-length" => file.checksums[0].bytes -= 1,
            "missing-checksum" => {
                file.checksums.pop();
            }
            "repartitioned" => {
                let bytes = std::fs::read(fixture.0.join(&file.name))?;
                let part = &file.checksums[0];
                let start = usize::try_from(part.offset)?;
                let split = start + part.bytes / 2;
                let end = start + part.bytes;
                assert!(start < split && split < end);
                let replacement = [start..split, split..end].map(|range| FileChecksum {
                    offset: range.start as u64,
                    bytes: range.len(),
                    sha256: Sha256::digest(&bytes[range]).into(),
                });
                file.checksums.splice(..1, replacement);
                // Both descriptions independently verify, but the shared
                // immutable file must retain one agreed integrity descriptor.
                verify_file(&fixture.0.join(&file.name), file)?;
            }
            _ => unreachable!(),
        }
        std::fs::write(index, serde_json::to_vec(&descriptor)?)?;
        let (records, rejected, work) = measured_scan(&config)?;
        println!(
            "restart conflict {case}, first={conflict_first}: accepted={}, rejected={rejected}, calls={}",
            records.len(),
            work.0
        );
        assert_eq!(records.len(), 1, "{case}");
        assert_eq!(rejected, 1, "{case}");
        assert_eq!(work.0, 3 + usize::from(conflict_first), "{case}");
        assert_eq!(fixture.payload_bytes()?, retained, "{case}");
        assert!(!index.exists(), "{case}");
        let store = BackingStore::disk(config).await?;
        assert!(store.lookup_disk(&invalid).is_none(), "{case}");
        let snapshot = store.lookup_disk(valid).context("valid shared boundary missing")?;
        restore(&Device::Cpu, &snapshot, 16, &expected).await?;
        assert_eq!(store.usage().retained_bytes, retained, "{case}");
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn disk_restart_verification_discards_partial_candidates() -> Result<()> {
    let fixture = Fixture::new("partial-verification");
    let mut config = fixture.config(8192);
    config.capacity_files = 3;
    let keys = [vec![U24::new(1); 16], vec![U24::new(2); 16]];
    let expected;
    let retained;
    {
        let store = BackingStore::disk(config.clone()).await?;
        let (_, snapshot, reference) = checkpoint(&store, &Device::Cpu, 16, 16).await?;
        expected = reference;
        retained = snapshot.bytes;
        for key in &keys {
            store.disk_backend().unwrap().remember(key, &snapshot).await?;
        }
    }
    let mut indexes = fixture.indexes()?;
    indexes.sort();
    let rejected_index = indexes.last().unwrap();
    let mut descriptor: CheckpointRecord = serde_json::from_slice(&std::fs::read(rejected_index)?)?;
    let invalid = descriptor.tokens.iter().copied().map(U24::new).collect::<Vec<_>>();
    let valid = keys.iter().find(|key| **key != invalid).unwrap();
    let orphan = unique("kv", "data");
    std::fs::copy(fixture.0.join(&descriptor.files[0].name), fixture.0.join(&orphan))?;
    descriptor.files[0].name = orphan.clone();
    // Verify a unique file and a shared file before the last file fails.
    // Neither success may consume the later valid candidate's admission.
    descriptor.files[2].checksums[0].sha256[0] ^= 1;
    let attempted_bytes =
        descriptor.files[0].bytes + descriptor.files[1].bytes + descriptor.files[2].checksums[0].bytes as u64;
    std::fs::write(rejected_index, serde_json::to_vec(&descriptor)?)?;
    let (records, rejected, work) = measured_scan(&config)?;
    println!(
        "restart partial candidate: accepted={}, rejected={rejected}, calls={}, read_bytes={}",
        records.len(),
        work.0,
        work.1
    );
    assert_eq!(records.len(), 1);
    assert_eq!(rejected, 1);
    assert_eq!(work, (6, attempted_bytes + retained));
    assert!(!rejected_index.exists());
    assert!(!fixture.0.join(orphan).exists());
    assert_eq!(fixture.payload_files()?, 3);
    assert_eq!(fixture.payload_bytes()?, retained);
    let store = BackingStore::disk(config).await?;
    assert!(store.lookup_disk(&invalid).is_none());
    let snapshot = store
        .lookup_disk(valid)
        .context("later valid boundary lost after partial verification")?;
    restore(&Device::Cpu, &snapshot, 16, &expected).await?;
    assert_eq!(store.usage().retained_bytes, retained);
    assert_eq!(store.disk_status().unwrap()["files"]["used"], 3);
    Ok(())
}

async fn restart_history_storage(
    end: usize,
    histories: usize,
) -> Result<(LaneStorage, Vec<crate::decoder::HistoryId>)> {
    let mut spec = StateSpec::default();
    let ids = (0..histories).map(|_| spec.history(Device::Cpu, 1, 16, None)).collect();
    let mut storage = LaneStorage::new(
        DecoderConfig {
            lane_count: 1,
            max_seq_len: end as u32,
            block_size: 16,
            ..Default::default()
        }
        .cache_layout()?,
        spec,
    )
    .await?;
    storage.configure_transfers(0)?;
    Ok((storage, ids))
}

fn fragment_history_pages(snapshot: &mut StateCheckpoint) -> Result<()> {
    let original = snapshot.histories.clone();
    let objects = snapshot.history_objects.clone();
    let end = snapshot.manifest().end();
    for group in 0..original.len() {
        let pieces = (0..end.div_ceil(16))
            .map(|page| original[(group + page % 2) % original.len()].slice_tokens(page * 16, end.min((page + 1) * 16)))
            .collect::<Result<Vec<_>>>()?;
        snapshot.histories[group] = EncodedHistory::concatenate(original[group].layout(), 0, end, &pieces)?;
        snapshot.history_objects[group] = (0..pieces.len())
            .map(|page| objects[(group + page % 2) % original.len()][page].clone())
            .collect();
    }
    snapshot.bytes = StoredBytes::retained_bytes(snapshot.stored_bytes())?;
    Ok(())
}

async fn restart_many_histories(end: usize, fragmented: bool, admitted: bool) -> Result<()> {
    let fixture = Fixture::new("many-histories");
    let config = fixture.config(32 * 1024 * 1024);
    let tokens = (0..end as u32).map(U24::new).collect::<Vec<_>>();
    let blocks = (0..end.div_ceil(16) as u32).collect::<Vec<_>>();
    let expected;
    {
        let store = BackingStore::disk(config.clone()).await?;
        let (mut storage, ids) = restart_history_storage(end, 32).await?;
        for (group, id) in ids.into_iter().enumerate() {
            let values = (0..end * 16)
                .map(|index| BF16::from_f32(((index + group * 17) % 251) as f32 / 64. - 2.))
                .collect::<Vec<_>>();
            let key = Tensor::from_vec(values.clone(), &[end, 1, 16])?;
            let value = Tensor::from_vec(values.into_iter().rev().collect(), &[end, 1, 16])?;
            storage.write_history(id, &blocks, 0, [&key, &value]).await?;
        }
        storage.commit();
        let mut reference = storage.download(0, &blocks, end).await?;
        let queue = storage.transfer_queue()?;
        let permit = queue.reserve(storage.checkpoint_bytes(0, end)?)?;
        let versions = blocks.iter().map(|_| Rc::new(())).collect::<Vec<_>>();
        let plan = storage
            .prepare_checkpoint(0, &blocks, end, &store, &versions, &Rc::new(()))
            .await?;
        let mut snapshot = permit
            .spawn(async move { plan.execute(&queue).await })
            .await?
            .into_result()?;
        if fragmented {
            fragment_history_pages(&mut reference)?;
            fragment_history_pages(&mut snapshot)?;
        }
        expected = bytes(&reference)?;
        let (descriptor, _) = CheckpointRecord::capture(&config.namespace, &tokens, &snapshot)?;
        let json = serde_json::to_vec(&descriptor)?;
        let ranges = descriptor
            .histories
            .iter()
            .map(|history| history.ranges.len())
            .sum::<usize>();
        eprintln!(
            "RESTART_METADATA tokens={end} fragmented={fragmented} histories=32 files={} ranges={ranges} bytes={} limit={MAX_INDEX_BYTES}",
            descriptor.files.len(),
            json.len()
        );
        let publication = store.disk_backend().unwrap().remember(&tokens, &snapshot).await;
        if admitted {
            publication?;
            assert!(json.len() as u64 <= MAX_INDEX_BYTES);
            assert_eq!(fixture.indexes()?.len(), 1);
        } else {
            assert!(json.len() as u64 > MAX_INDEX_BYTES);
            assert!(publication.unwrap_err().to_string().contains("metadata limit"));
            assert!(fixture.indexes()?.is_empty());
            let (mut target, _) = restart_history_storage(end, 32).await?;
            target.restore(0, &blocks, &snapshot).await?;
            target.commit();
            assert_eq!(bytes(&target.download(0, &blocks, end).await?)?, expected);
        }
    }
    let store = BackingStore::disk(config).await?;
    if !admitted {
        assert!(store.lookup_disk(&tokens).is_none());
        assert_eq!(store.usage().retained_bytes, 0);
        assert_eq!(fixture.payload_bytes()?, 0);
        return Ok(());
    }
    let snapshot = store
        .lookup_disk(&tokens)
        .context("many-history restart boundary missing")?;
    assert_eq!(snapshot.history_objects.len(), 32);
    assert!(
        snapshot
            .history_objects
            .iter()
            .all(|pages| pages.len() == end.div_ceil(16))
    );
    let (mut target, _) = restart_history_storage(end, 32).await?;
    target.restore(0, &blocks, &snapshot).await?;
    target.commit();
    assert_eq!(bytes(&target.download(0, &blocks, end).await?)?, expected);
    assert_eq!(store.usage().retained_bytes, fixture.payload_bytes()?);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn disk_restart_many_histories_1k() -> Result<()> {
    restart_many_histories(1024, false, true).await
}

#[clumsy_compute_macros::test]
async fn disk_restart_many_histories_2k() -> Result<()> {
    restart_many_histories(2048, false, true).await
}

#[clumsy_compute_macros::test]
async fn disk_restart_many_histories_4k() -> Result<()> {
    restart_many_histories(4096, false, true).await
}

#[clumsy_compute_macros::test]
async fn disk_restart_many_histories_fragmented_2k() -> Result<()> {
    restart_many_histories(2048, true, true).await
}

#[clumsy_compute_macros::test]
async fn disk_restart_many_histories_fragmented_4k_keeps_metadata_cap() -> Result<()> {
    restart_many_histories(4096, true, false).await
}

#[clumsy_compute_macros::test]
async fn disk_restart_file_ids_are_local_and_conflicts_preserve_shared_payload() -> Result<()> {
    let fixture = Fixture::new("local-file-ids");
    let config = fixture.config(8192);
    let keys = [
        (0..16).map(U24::new).collect::<Vec<_>>(),
        (16..32).map(U24::new).collect::<Vec<_>>(),
    ];
    let expected;
    let retained;
    {
        let store = BackingStore::disk(config.clone()).await?;
        let (_, snapshot, reference) = checkpoint(&store, &Device::Cpu, 16, 16).await?;
        expected = reference;
        retained = snapshot.bytes;
        for tokens in &keys {
            store.disk_backend().unwrap().remember(tokens, &snapshot).await?;
        }
        assert_eq!(fixture.indexes()?.len(), 2);
        assert_eq!(fixture.payload_bytes()?, retained);
    }
    let index = fixture.indexes()?.pop().unwrap();
    let mut descriptor: CheckpointRecord = serde_json::from_slice(&std::fs::read(&index)?)?;
    let count = descriptor.files.len();
    assert_eq!(count, 3);
    // Include the differently sized recurrent file so identical history values
    // cannot hide an incorrect interpretation of the reordered local table.
    descriptor.files.reverse();
    for source in descriptor
        .histories
        .iter_mut()
        .flat_map(|history| &mut history.ranges)
        .chain(
            descriptor
                .parameters
                .iter_mut()
                .flat_map(|parameters| &mut parameters.ranges),
        )
        .map(|range| &mut range.source)
        .chain(
            descriptor
                .recurrent
                .iter_mut()
                .flatten()
                .flatten()
                .map(|value| &mut value.source),
        )
    {
        source.file = count - 1 - source.file;
    }
    std::fs::write(&index, serde_json::to_vec(&descriptor)?)?;
    {
        let store = BackingStore::disk(config.clone()).await?;
        for tokens in &keys {
            let snapshot = store.lookup_disk(tokens).context("shared boundary missing")?;
            restore(&Device::Cpu, &snapshot, 16, &expected).await?;
        }
        assert_eq!(store.usage().retained_bytes, retained);
        assert_eq!(fixture.payload_bytes()?, retained);
    }
    descriptor.files[0].checksums[0].sha256[0] ^= 1;
    std::fs::write(&index, serde_json::to_vec(&descriptor)?)?;
    let invalid = descriptor.tokens.iter().copied().map(U24::new).collect::<Vec<_>>();
    let valid = keys.iter().find(|tokens| **tokens != invalid).unwrap();
    let store = BackingStore::disk(config).await?;
    assert!(store.lookup_disk(&invalid).is_none());
    let snapshot = store.lookup_disk(valid).context("valid shared boundary was lost")?;
    restore(&Device::Cpu, &snapshot, 16, &expected).await?;
    assert_eq!(fixture.indexes()?.len(), 1);
    assert_eq!(store.usage().retained_bytes, retained);
    assert_eq!(fixture.payload_bytes()?, retained);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn disk_restart_preserves_physical_gaps_in_one_file() -> Result<()> {
    let fixture = Fixture::new("physical-gaps");
    let config = fixture.config(16384);
    let tokens = (0..48).map(U24::new).collect::<Vec<_>>();
    let expected;
    {
        let store = BackingStore::disk(config.clone()).await?;
        let (_, mut snapshot, mut reference) = checkpoint(&store, &Device::Cpu, 48, 16).await?;
        let history = &snapshot.histories[0];
        assert_eq!(history.ranges().len(), 6);
        let ranges = [0, 2, 1, 3, 5, 4]
            .into_iter()
            .enumerate()
            .map(|(logical, physical)| {
                let range = &history.ranges()[logical];
                EncodedRange::new(range.part(), range.offset(), history.ranges()[physical].bytes().clone())
            })
            .collect::<Result<_>>()?;
        snapshot.histories[0] = EncodedHistory::from_ranges(history.layout(), history.tokens(), ranges)?;
        snapshot.history_objects[0] = (0..3)
            .map(|page| {
                store.adopt(CopyValue::History(
                    snapshot.histories[0].slice_tokens(page * 16, (page + 1) * 16)?,
                ))
            })
            .collect::<Result<_>>()?;
        reference.swap(1, 2);
        reference.swap(4, 5);
        expected = reference;
        let (descriptor, _) = CheckpointRecord::capture(&config.namespace, &tokens, &snapshot)?;
        assert_eq!(descriptor.histories[0].ranges.len(), 6);
        assert_eq!(descriptor.histories[1].ranges.len(), 2);
        store.disk_backend().unwrap().remember(&tokens, &snapshot).await?;
    }
    let store = BackingStore::disk(config).await?;
    let snapshot = store.lookup_disk(&tokens).context("physical-gap boundary missing")?;
    restore(&Device::Cpu, &snapshot, 16, &expected).await?;
    assert_eq!(store.usage().retained_bytes, fixture.payload_bytes()?);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn disk_restart_rejects_invalid_compact_descriptors() -> Result<()> {
    for case in [
        "unknown-file",
        "duplicate-file",
        "unused-file",
        "physical-bounds",
        "physical-overflow",
        "logical-gap",
        "logical-overlap",
        "old-version",
        "future-version",
        "missing-file",
        "checksum-conflict",
        "length-conflict",
    ] {
        let fixture = Fixture::new(case);
        let config = fixture.config(8192);
        let tokens = (0..16).map(U24::new).collect::<Vec<_>>();
        {
            let store = BackingStore::disk(config.clone()).await?;
            let (_, snapshot, _) = checkpoint(&store, &Device::Cpu, 16, 16).await?;
            store.disk_backend().unwrap().remember(&tokens, &snapshot).await?;
        }
        let index = fixture.indexes()?.pop().unwrap();
        let mut descriptor: CheckpointRecord = serde_json::from_slice(&std::fs::read(&index)?)?;
        match case {
            "unknown-file" => descriptor.histories[0].ranges[0].source.file = descriptor.files.len(),
            "duplicate-file" => descriptor.files.push(descriptor.files[0].clone()),
            "unused-file" => {
                let mut unused = descriptor.files[0].clone();
                unused.name = unique("kv", "data");
                std::fs::copy(fixture.0.join(&descriptor.files[0].name), fixture.0.join(&unused.name))?;
                descriptor.files.push(unused);
            }
            "physical-bounds" => {
                let source = &mut descriptor.histories[0].ranges[0].source;
                source.offset = descriptor.files[source.file].bytes;
            }
            "physical-overflow" => descriptor.histories[0].ranges[0].source.offset = u64::MAX,
            "logical-gap" => descriptor.histories[0].ranges[0].offset += 1,
            "logical-overlap" => descriptor.histories[0].ranges[1].part = 0,
            "old-version" => descriptor.version = 1,
            "future-version" => descriptor.version = RESTART_VERSION + 1,
            "missing-file" => std::fs::remove_file(fixture.0.join(&descriptor.files[0].name))?,
            "checksum-conflict" => descriptor.files[0].checksums[0].sha256[0] ^= 1,
            "length-conflict" => descriptor.files[0].bytes += 1,
            _ => unreachable!(),
        }
        std::fs::write(&index, serde_json::to_vec(&descriptor)?)?;
        let store = BackingStore::disk(config).await?;
        assert!(store.lookup_disk(&tokens).is_none(), "{case}");
        assert_eq!(store.usage().retained_bytes, 0, "{case}");
        assert_eq!(fixture.payload_bytes()?, 0, "{case}");
        assert!(fixture.indexes()?.is_empty(), "{case}");
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn disk_restart_incomplete_state_cannot_initialize_destination() -> Result<()> {
    for short_history in [false, true] {
        let fixture = Fixture::new("incomplete-state");
        let config = fixture.config(8192);
        let tokens = (0..16).map(U24::new).collect::<Vec<_>>();
        {
            let store = BackingStore::disk(config.clone()).await?;
            let (_, snapshot, _) = checkpoint(&store, &Device::Cpu, 16, 16).await?;
            store.disk_backend().unwrap().remember(&tokens, &snapshot).await?;
        }
        let index = fixture.indexes()?.pop().unwrap();
        let mut descriptor: serde_json::Value = serde_json::from_slice(&std::fs::read(&index)?)?;
        if short_history {
            // A valid 15-token view keeps its complete physical file but cannot
            // satisfy the unchanged 16-token manifest and restart key.
            descriptor["histories"][0]["tokens"]["end"] = serde_json::json!(15);
            for range in descriptor["histories"][0]["ranges"].as_array_mut().unwrap() {
                let bytes = range["source"]["bytes"].as_u64().unwrap() - 64;
                range["source"]["bytes"] = serde_json::json!(bytes);
            }
        } else {
            descriptor["manifest"]["histories"].as_array_mut().unwrap().pop();
        }
        std::fs::write(index, serde_json::to_vec(&descriptor)?)?;
        let store = BackingStore::disk(config).await?;
        let snapshot = store
            .lookup_disk(&tokens)
            .context("descriptor did not reach schema validation")?;
        let mut target = storage(&Device::Cpu, 16, 16).await?;
        assert!(target.restore(0, &[0], &snapshot).await.is_err());
        assert_eq!(target.initialized_groups(0), 0);
        let mut ids = StateSpec::default();
        for _ in 0..2 {
            let history = ids.history(Device::Cpu, 2, 16, None);
            for value in target.history(history, &[0], 0, 16).await? {
                assert!(value.as_slice::<BF16>()?.iter().all(|value| value.to_f32() == 0.));
            }
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn disk_restart_rejects_corrupt_payload_and_undeclared_reference() -> Result<()> {
    for corruption in [false, true] {
        let fixture = Fixture::new("invalid");
        let config = fixture.config(8192);
        let tokens = (0..16).map(U24::new).collect::<Vec<_>>();
        {
            let store = BackingStore::disk(config.clone()).await?;
            let (_, snapshot, _) = checkpoint(&store, &Device::Cpu, 16, 16).await?;
            store.disk_backend().unwrap().remember(&tokens, &snapshot).await?;
        }
        let index = fixture.indexes()?.pop().unwrap();
        let mut descriptor: CheckpointRecord = serde_json::from_slice(&std::fs::read(&index)?)?;
        if corruption {
            use std::io::Write;
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .open(fixture.0.join(&descriptor.files[0].name))?;
            file.write_all(&[255])?;
        } else {
            descriptor.files.pop();
            std::fs::write(&index, serde_json::to_vec(&descriptor)?)?;
        }
        let store = BackingStore::disk(config).await?;
        assert!(store.lookup_disk(&tokens).is_none());
        assert_eq!(store.usage().retained_bytes, 0);
        assert_eq!(fixture.payload_bytes()?, 0);
        assert!(fixture.indexes()?.is_empty());
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn disk_full_budget_protects_required_source_and_reclaims_after_last_owner() -> Result<()> {
    let fixture = Fixture::new("capacity");
    let store = BackingStore::disk(fixture.config(5000)).await?;
    let (_, snapshot, expected) = checkpoint(&store, &Device::Cpu, 16, 16).await?;
    assert!(checkpoint(&store, &Device::Cpu, 16, 16).await.is_err());
    store.clear_unused();
    assert_eq!(fixture.payload_bytes()?, snapshot.bytes);
    restore(&Device::Cpu, &snapshot, 16, &expected).await?;
    drop(snapshot);
    store.clear_unused();
    assert_eq!(fixture.payload_bytes()?, 0);
    assert_eq!(store.usage().retained_bytes, 0);
    checkpoint(&store, &Device::Cpu, 16, 16).await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn disk_file_budget_rejects_preflight_and_protects_pinned_snapshot() -> Result<()> {
    let fixture = Fixture::new("file-capacity");
    let mut config = fixture.config(32 * 1024 * 1024);
    config.capacity_files = 3;
    let store = BackingStore::disk(config).await?;
    let (_, snapshot, expected) = checkpoint(&store, &Device::Cpu, 16, 16).await?;
    let error = checkpoint(&store, &Device::Cpu, 16, 16)
        .await
        .err()
        .expect("pinned files fill the budget");
    assert!(matches!(
        error.downcast_ref::<crate::decoder::CapacityError>(),
        Some(crate::decoder::CapacityError::BackingFiles {
            required_files: 6,
            capacity_files: 3
        })
    ));
    store.clear_unused();
    assert_eq!(store.usage().reserved_bytes, 0);
    assert_eq!(store.disk_status().unwrap()["files"]["used"], 3);
    assert_eq!(fixture.payload_files()?, 3);
    restore(&Device::Cpu, &snapshot, 16, &expected).await?;
    drop(snapshot);
    store.clear_unused();
    assert_eq!(store.disk_status().unwrap()["files"]["used"], 0);
    assert_eq!(fixture.payload_bytes()?, 0);
    checkpoint(&store, &Device::Cpu, 16, 16).await?;
    assert_eq!(store.disk_status().unwrap()["files"]["peak"], 3);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn disk_file_reservations_cover_pending_and_concurrent_creates() -> Result<()> {
    let fixture = Fixture::new("file-reservations");
    let mut config = fixture.config(8192);
    config.capacity_files = 2;
    let store = BackingStore::disk(config).await?;
    let disk = store.disk_backend().unwrap();
    let mut files = disk.reserve_files(&store, 2)?;
    assert_eq!(store.disk_status().unwrap()["files"]["used"], 2);
    assert!(disk.reserve_files(&store, 1).is_err());
    let first = files.take();
    let owner = store.clone();
    let first = clumsy_runtime::spawn(async move { owner.disk_backend().unwrap().create(first).await });
    let second = disk.create(files.take()).await?;
    let first = first.await??;
    assert_eq!(
        store.usage().retained_bytes,
        0,
        "empty files still consume descriptor slots"
    );
    assert_eq!(store.disk_status().unwrap()["files"]["used"], 2);
    assert!(disk.reserve_files(&store, 1).is_err());
    drop(first);
    assert_eq!(store.disk_status().unwrap()["files"]["used"], 1);
    let replacement = disk.create(disk.reserve_files(&store, 1)?).await?;
    drop((second, replacement, files));
    assert_eq!(store.disk_status().unwrap()["files"]["used"], 0);
    assert_eq!(store.disk_status().unwrap()["files"]["peak"], 2);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn disk_restart_file_budget_shares_files_skips_oversize_and_evicts_optional() -> Result<()> {
    let fixture = Fixture::new("restart-file-capacity");
    let mut config = fixture.config(32 * 1024 * 1024);
    let first = (0..16).map(U24::new).collect::<Vec<_>>();
    let shared = (16..32).map(U24::new).collect::<Vec<_>>();
    let oversized = vec![U24::new(999); 8192];
    let expected = {
        let store = BackingStore::disk(config.clone()).await?;
        let (_, snapshot, expected) = checkpoint(&store, &Device::Cpu, 16, 16).await?;
        let disk = store.disk_backend().unwrap();
        disk.remember(&first, &snapshot).await?;
        disk.remember(&shared, &snapshot).await?;
        let (_, large, _) = checkpoint(&store, &Device::Cpu, 8192, 128).await?;
        disk.remember(&oversized, &large).await?;
        assert_eq!(fixture.payload_files()?, 8);
        expected
    };
    config.capacity_files = 3;
    let store = BackingStore::disk(config).await?;
    assert!(store.lookup_disk(&oversized).is_none());
    for key in [&first, &shared] {
        let snapshot = store.lookup_disk(key).expect("shared three-file boundary fits");
        restore(&Device::Cpu, &snapshot, 16, &expected).await?;
    }
    assert_eq!(fixture.indexes()?.len(), 2);
    assert_eq!(fixture.payload_files()?, 3);
    assert_eq!(store.disk_status().unwrap()["files"]["used"], 3);
    assert_eq!(store.usage().retained_bytes, fixture.payload_bytes()?);
    checkpoint(&store, &Device::Cpu, 16, 16).await?;
    assert!(store.lookup_disk(&first).is_none() && store.lookup_disk(&shared).is_none());
    assert!(fixture.indexes()?.is_empty());
    assert_eq!(fixture.payload_files()?, 3);
    assert_eq!(store.disk_status().unwrap()["files"]["peak"], 3);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn disk_later_group_read_failure_keeps_required_source_retryable() -> Result<()> {
    let fixture = Fixture::new("read-failure");
    let store = BackingStore::disk(fixture.config(8192)).await?;
    let (_, snapshot, expected) = checkpoint(&store, &Device::Cpu, 16, 16).await?;
    let mut bad = snapshot.clone();
    let path = fixture.0.join("broken-read.data");
    let original = snapshot.histories[1].ranges()[0].bytes().file_backing().unwrap();
    let record = original.owner().downcast_ref::<Record>().unwrap();
    std::fs::copy(record.path.borrow().as_path(), &path)?;
    let file = File::open(&path).await?;
    let broken = FileBacking::new(file.clone(), file.metadata().await?, Rc::new(()))?;
    let ranges = bad.histories[1]
        .ranges()
        .iter()
        .map(|range| {
            let StoredBytes::File { offset, bytes, .. } = range.bytes() else {
                unreachable!()
            };
            EncodedRange::new(range.part(), range.offset(), broken.region(*offset, *bytes)?)
        })
        .collect::<Result<Vec<_>>>()?;
    bad.histories[1] = EncodedHistory::from_ranges(bad.histories[1].layout(), bad.histories[1].tokens(), ranges)?;
    std::fs::OpenOptions::new().write(true).open(&path)?.set_len(1)?;
    let mut target = storage(&Device::Cpu, 16, 16).await?;
    assert!(target.restore(0, &[0], &bad).await.is_err());
    assert_eq!(target.initialized_groups(0), 0);
    assert!(
        target.transfer_queue()?.file_io_stats().iter().any(|io| io.fixed.reads
            + io.worker.reads
            + io.ordinary.reads
            + io.standard.reads
            > 0),
        "first history group must finish before the injected later read failure"
    );
    target.restore(0, &[0], &snapshot).await?;
    target.commit();
    assert_eq!(bytes(&target.download(0, &[0], 16).await?)?, expected);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn disk_cancelled_restore_retains_files_until_submitted_work_retires() -> Result<()> {
    let fixture = Fixture::new("cancel-restore");
    let store = BackingStore::disk(fixture.config(8192)).await?;
    let (_, snapshot, _) = checkpoint(&store, &Device::Cpu, 16, 16).await?;
    let payload = snapshot.bytes;
    let mut target = storage(&Device::Cpu, 16, 16).await?;
    let pause = Rc::new(crate::decoder::state::RestorePause::default());
    target.restore_pause = Some(pause.clone());
    let queue = target.transfer_queue()?;
    let permit = queue.reserve(payload)?;
    let validated = target.validate_checkpoint(snapshot, 16)?;
    target.validate_parameters(&validated).await?;
    let plan = target.prepare_restore(0, &[0], &validated).await?;
    let copy = queue.clone();
    let job = permit.spawn(async move { plan.execute(&copy).await });
    pause.wait_until_entered().await?;
    assert!(pause.entered());
    drop(job);
    drop(validated);
    store.clear_unused();
    assert_eq!(store.usage().retained_bytes, payload);
    assert_eq!(store.disk_status().unwrap()["files"]["used"], 3);
    #[cfg(target_os = "linux")]
    assert_eq!(fd_tests::payload_descriptors(&fixture)?, 3);
    assert_eq!(queue.jobs(), 1);
    assert_eq!(target.initialized_groups(0), 0);
    pause.release();
    queue.idle().await;
    store.clear_unused();
    assert_eq!(queue.jobs(), 0);
    assert_eq!(fixture.payload_bytes()?, 0);
    assert_eq!(store.usage().retained_bytes, 0);
    assert_eq!(store.disk_status().unwrap()["files"]["used"], 0);
    #[cfg(target_os = "linux")]
    assert_eq!(fd_tests::payload_descriptors(&fixture)?, 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn disk_failed_publication_never_creates_a_restart_record() -> Result<()> {
    let fixture = Fixture::new("publish-failure");
    let store = BackingStore::disk(fixture.config(8192)).await?;
    let disk = store.disk_backend().unwrap();
    let pending = disk.create(disk.reserve_files(&store, 1)?).await?;
    let path = pending.record.path.borrow().clone();
    let destination = fixture.0.join(&pending.record.name);
    let source = Tensor::from_vec(vec![7u8; 4096], &[4096])?;
    let range = source.lease_read_bytes(std::slice::from_ref(&(0..4096)))?;
    let queue = clumsy_nn::TransferQueue::new(
        &[Device::Cpu],
        clumsy_nn::TransferLimits {
            jobs: 1,
            retained_bytes: 8192,
            staging_bytes: 1024,
            staging_slots: 2,
        },
    )?;
    let checksums = queue.download_file(&range, &pending.file, 0).await?;
    std::fs::create_dir(&destination)?;
    assert!(pending.publish(checksums).await.is_err());
    assert!(!path.exists());
    assert!(fixture.indexes()?.is_empty());
    assert_eq!(source.as_slice::<u8>()?, &[7u8; 4096]);
    assert_eq!(store.usage().retained_bytes, 0);
    Ok(())
}

#[cfg(target_os = "linux")]
#[clumsy_compute_macros::test]
async fn disk_enospc_retires_slots_and_preserves_the_source() -> Result<()> {
    let source = Tensor::from_vec(vec![9u8; 4096], &[4096])?;
    let range = source.lease_read_bytes(std::slice::from_ref(&(0..4096)))?;
    let queue = clumsy_nn::TransferQueue::new(
        &[Device::Cpu],
        clumsy_nn::TransferLimits {
            jobs: 1,
            retained_bytes: 8192,
            staging_bytes: 1024,
            staging_slots: 2,
        },
    )?;
    let full = OpenOptions::new()
        .read(true)
        .write(true)
        .open(Path::new("/dev/full"))
        .await?;
    let error = queue.download_file(&range, &full, 0).await.unwrap_err();
    assert!(
        error
            .chain()
            .filter_map(|error| error.downcast_ref::<std::io::Error>())
            .any(|error| error.raw_os_error() == Some(28)),
        "{error:#}"
    );
    assert_eq!(source.as_slice::<u8>()?, &[9u8; 4096]);
    let fixture = Fixture::new("retry-write");
    let store = BackingStore::disk(fixture.config(8192)).await?;
    let disk = store.disk_backend().unwrap();
    let pending = disk.create(disk.reserve_files(&store, 1)?).await?;
    let checksums = queue.download_file(&range, &pending.file, 0).await?;
    pending.publish(checksums).await?;
    assert_eq!(queue.peak_staging_slots(), 2);
    Ok(())
}
