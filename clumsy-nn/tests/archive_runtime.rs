//! Archive and placement use the owned local runtime.
use clumsy_nn::*;
use std::{
    fs,
    path::PathBuf,
};

struct Fixture {
    path: PathBuf,
    bytes: Vec<u8>,
}
impl Fixture {
    fn new(label: &str) -> Result<Self> {
        let path = std::env::temp_dir().join(format!("clumsy-archive-runtime-{}-{label}", std::process::id()));
        fs::create_dir_all(&path)?;
        let weight = [1f32, 2., 3., 4.].map(f32::to_le_bytes).as_flattened().to_vec();
        let bias = [5f32, 6.].map(f32::to_le_bytes).as_flattened().to_vec();
        let bytes = safetensors::serialize(
            [
                (
                    "weight",
                    safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![2, 2], &weight)?,
                ),
                (
                    "bias",
                    safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![2], &bias)?,
                ),
            ],
            None,
        )?;
        fs::write(path.join("model.safetensors"), &bytes)?;
        Ok(Self { path, bytes })
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[clumsy_compute_macros::test]
async fn block_reopens_after_relocation_without_the_input() -> Result<()> {
    let page = BlockRegion::page_size()?;
    let n = page as usize;
    let fixture = Fixture::new("relocate")?;
    let input = fixture.path.join("model.safetensors");
    let destination = fixture.path.join("blocks");
    let mut disk = vec![0; 6 * n];
    disk[..n].fill(0x5a);
    disk[5 * n..].fill(0xa5);
    fs::write(&destination, &disk)?;
    let region = BlockRegion::new(&destination, page, 4 * page);
    let mut source = SourceArchive::open(&input).await?;
    source.attach_metadata("config", serde_json::json!({"width":2}))?;
    let metadata = source.write_block(region).await?;
    assert_eq!(metadata.page_size, page);
    assert_eq!(source.stats().payload_bytes, 24);
    assert_eq!(&*metadata.block_lengths, &[4 * page]);
    assert!(source.write_block(region).await.is_err());
    drop(source);
    fs::remove_file(input)?;

    let written = fs::read(&destination)?;
    assert_eq!(&written[..n], &disk[..n]);
    assert_eq!(&written[5 * n..], &disk[5 * n..]);
    for tensor in metadata.tensors().values() {
        assert!(tensor.offset.is_multiple_of(page));
        let start = (page + tensor.offset) as usize;
        assert!(written[start + tensor.length..start + n].iter().all(|&v| v == 0));
    }
    let moved = fixture.path.join("moved");
    let mut bytes = vec![0; 2 * n];
    bytes.extend_from_slice(&written[n..5 * n]);
    fs::write(&moved, &bytes)?;
    fs::remove_file(destination)?;
    let region = BlockRegion::new(&moved, 2 * page, 4 * page);
    let archive = SourceArchive::open_block(region).await?;
    assert_eq!(archive.block_metadata(), Some(&metadata));
    assert_eq!(archive.stats().payload_bytes, 0);
    assert_eq!(archive.stats().requested_bytes, 0);
    assert_eq!(archive.deserialize_metadata::<serde_json::Value>("config")?["width"], 2);
    let range = archive.range("weight")?;
    assert_eq!(range.offset(), 2 * page + metadata.tensors()["weight"].offset);
    assert_eq!(range.len(), 16);
    let mut reader = archive.fork().into_owned();
    let mut raw = [0; 16];
    reader.read_range(&range, &mut raw).await?;
    assert_eq!(&raw, [1f32, 2., 3., 4.].map(f32::to_le_bytes).as_flattened());
    assert_eq!(
        reader.load_tensor("bias", &Device::Cpu).await?.as_slice::<f32>()?,
        [5., 6.]
    );
    assert_eq!(reader.stats().payload_bytes, 24);
    assert_eq!(reader.block_metadata(), Some(&metadata));
    Ok(())
}

#[clumsy_compute_macros::test]
async fn block_reshards_indexed_inputs_and_requires_one_complete_generation() -> Result<()> {
    let page = BlockRegion::page_size()?;
    let fixture = Fixture::new("reshard")?;
    let index = fixture.path.join("model.safetensors.index.json");
    fs::write(
        &index,
        br#"{"metadata":{"total_size":8},"weight_map":{"x":"a.safetensors","y":"b.safetensors"}}"#,
    )?;
    for (file, name, value) in [("a.safetensors", "x", 7f32), ("b.safetensors", "y", -1.)] {
        let bytes = value.to_le_bytes();
        let view = safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![1], &bytes)?;
        let metadata = [("local".to_owned(), name.to_owned())].into_iter().collect();
        fs::write(
            fixture.path.join(file),
            safetensors::serialize([(name, view)], Some(metadata))?,
        )?;
    }
    let single = fixture.path.join("single");
    fs::File::create_new(&single)?.set_len(4 * page)?;
    let region = BlockRegion::new(&single, 0, 4 * page);
    let original = SourceArchive::open(&index).await?.write_block(region).await?;
    for file in [
        index,
        fixture.path.join("a.safetensors"),
        fixture.path.join("b.safetensors"),
    ] {
        fs::remove_file(file)?;
    }
    let mut archive = SourceArchive::open_block(region).await?;
    assert_eq!(archive.block_metadata(), Some(&original));
    assert_eq!(archive.index_metadata()["total_size"], 8);
    assert_eq!(original.shard_metadata()[0]["local"], "x");
    assert_eq!(original.shard_metadata()[1]["local"], "y");
    assert_eq!(archive.shards().len(), 1);

    let output = fixture.path.join("pairs");
    fs::File::create_new(&output)?.set_len(10 * page)?;
    let pair = |base| {
        [
            BlockRegion::new(&output, base, 3 * page),
            BlockRegion::new(&output, base + 3 * page, 2 * page),
        ]
    };
    let [first, second] = pair(0);
    let written = archive.write_blocks(&[first, second]).await?;
    assert_eq!(written.shard_metadata(), original.shard_metadata());
    drop(archive);
    // Same inventory and layout, different payload.
    let mut bytes = fs::read(&single)?;
    bytes[original.tensors()["x"].offset as usize] ^= 1;
    fs::write(&single, bytes)?;
    let other = pair(5 * page);
    let changed = SourceArchive::open_block(region).await?.write_blocks(&other).await?;
    assert_ne!(written.archive_id, changed.archive_id);
    fs::remove_file(single)?;

    assert!(SourceArchive::open_block(first).await.is_err());
    assert!(SourceArchive::open_blocks(&[second, second]).await.is_err());
    assert!(SourceArchive::open_blocks(&[first, other[1]]).await.is_err());
    // Unused capacity may overlap another block, but its occupied pages may not.
    let roomy = BlockRegion::new(&output, 0, 5 * page);
    let mut joined = SourceArchive::open_blocks(&[second, roomy]).await?;
    assert_eq!(joined.block_metadata(), Some(&written));
    assert_eq!(joined.stats().payload_bytes, 0);
    assert_ne!(joined.range("x")?.shard(), joined.range("y")?.shard());
    for (name, value) in [("x", 7f32), ("y", -1.)] {
        assert_eq!(
            joined.load_tensor(name, &Device::Cpu).await?.as_slice::<f32>()?,
            [value]
        );
    }
    // Both headers and the index are intact, but the primary header has
    // replaced the secondary payload, even when opened via a hard link.
    let moved = fixture.path.join("overlap");
    let link = fixture.path.join("link");
    let bytes = fs::read(&output)?;
    let n = page as usize;
    fs::write(&moved, [&bytes[3 * n..4 * n], &bytes[..3 * n]].concat())?;
    fs::hard_link(&moved, &link)?;
    let primary = BlockRegion::new(&moved, page, 3 * page);
    let secondary = BlockRegion::new(&link, 0, 2 * page);
    assert!(SourceArchive::open_blocks(&[secondary, primary]).await.is_err());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn block_streams_state_and_restores_aliases() -> Result<()> {
    let page = BlockRegion::page_size()?;
    let fixture = Fixture::new("state")?;
    let path = fixture.path.join("state");
    let size = (1 << 20) + 4 * page;
    fs::File::create_new(&path)?.set_len(size)?;
    let region = BlockRegion::new(&path, 0, size);
    let store = VarStore::new();
    let mut data = vec![0x5a_u8; (1 << 20) + 3];
    data[1 << 20..].copy_from_slice(&[1, 2, 3]);
    store.insert_constant("a", Tensor::from_slice(&data, &[data.len()])?)?;
    store.insert_constant("empty", Tensor::from_slice(&[] as &[f32], &[0])?)?;
    store.alias("tied", "a")?;
    store.put_metadata("opaque", "007")?;
    store.attach_typed_metadata("step", MetadataValue::U64(7))?;
    let bytes = store.to_safetensors().await?;
    let mut source = SourceArchive::from_bytes(&bytes)?;
    source.attach_metadata("config", serde_json::json!({"width":7, "scales":[0.1,0.5]}))?;
    let model_config = TransformerCheckpointRecord::MODEL_CONFIG;
    source.attach_metadata(model_config, serde_json::json!({"width": 7}))?;
    source.attach_typed_metadata("empty", MetadataValue::Array(MetadataArray::U32(Box::new([]))))?;
    source.attach_typed_metadata(
        "scores",
        MetadataValue::Array(MetadataArray::F32(Box::new([
            -0.0,
            f32::from_bits(0x7fc00042),
            f32::INFINITY,
        ]))),
    )?;
    assert!(source.attach_metadata("opaque", serde_json::Value::Null).is_err());
    let written = source.write_block(region).await?;
    assert_eq!(source.stats().payload_bytes, data.len() as u64);
    assert_eq!(source.stats().requests, 2);
    let archive = SourceArchive::open_block(region).await?;
    assert_eq!(archive.block_metadata(), Some(&written));
    assert!(archive.range("empty")?.is_empty());
    assert_eq!(archive.inspect_state()?.aliases, store.aliases());
    assert_eq!(archive.stats().payload_bytes, 0);
    let restored = VarStore::from_archive(archive, Device::Cpu, LoadMode::Inference).await?;
    assert_eq!(restored.get("tied")?.as_slice::<u8>()?, data);
    assert_eq!(&*restored.archive_metadata(), written.metadata());
    let bytes = restored.to_safetensors().await?;
    let reopened = SourceArchive::from_bytes(&bytes)?;
    assert_eq!(reopened.metadata(), written.metadata());
    assert_eq!(&*reopened.state_metadata()?["opaque"], "007");
    assert_eq!(reopened.deserialize_metadata::<u64>("step")?, 7);
    assert!(reopened.deserialize_metadata::<u8>("step").is_err());
    #[derive(serde::Deserialize)]
    struct Config {
        width: usize,
        scales: [f32; 2],
    }
    let config = reopened.deserialize_metadata::<Config>("config")?;
    assert_eq!(config.width, 7);
    assert_eq!(config.scales, [0.1f32, 0.5]);
    let selected = serde_json::json!({"width": 7, "architecture": "tiny"});
    restored.put_metadata(
        TransformerCheckpointRecord::KEY,
        serde_json::to_string(&TransformerCheckpointRecord::new(selected.clone(), None, None))?,
    )?;
    let bytes = restored.to_safetensors().await?;
    let native = SourceArchive::from_bytes(&bytes)?;
    assert_eq!(
        native.deserialize_metadata::<serde_json::Value>(model_config)?,
        selected
    );
    assert_eq!(
        native.metadata().document("config"),
        written.metadata().document("config")
    );
    restored.put_metadata("config", "{}")?;
    assert!(restored.to_safetensors().await.is_err());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn attached_documents_distinguish_the_same_file_for_caching() -> Result<()> {
    let fixture = Fixture::new("metadata-identity")?;
    let mut source = SourceArchive::open(fixture.path.join("model.safetensors")).await?;
    let mut other = source.fork();
    source.attach_metadata("draft", serde_json::json!({"width": 1}))?;
    other.attach_metadata("draft", serde_json::json!({"width": 2}))?;
    assert_ne!(
        source.file_generation_identity().await?,
        other.file_generation_identity().await?
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn native_envelope_cannot_override_a_second_host_config() -> Result<()> {
    let store = VarStore::new();
    let record = TransformerCheckpointRecord::new(serde_json::json!({"width": 1}), None, None);
    store.put_metadata(TransformerCheckpointRecord::KEY, serde_json::to_string(&record)?)?;
    store.put_metadata(TransformerCheckpointRecord::MODEL_CONFIG, "{}")?;
    assert!(store.to_safetensors().await.is_err());

    let state = serde_json::json!({"format_version": 1, "state": [], "aliases": {}, "metadata": *store.metadata()});
    let bytes = safetensors::serialize(
        std::iter::empty::<(&str, safetensors::tensor::TensorView<'_>)>(),
        Some([(STATE_METADATA_KEY.into(), state.to_string())].into()),
    )?;
    let source = SourceArchive::from_bytes(&bytes)?;
    let error = TransformerCheckpointRecord::read_native(&source).err().unwrap();
    assert!(matches!(
        error.downcast_ref::<MetadataError>(),
        Some(MetadataError::Conflict { .. })
    ));
    Ok(())
}

#[test]
fn metadata_infers_lossless_storage_and_lets_serde_convert_on_request() -> Result<()> {
    use MetadataArray as A;
    use MetadataValue as V;
    use serde_json::json;
    let value = V::from(json!({
        "ids": [1, 2, 300], "signed": [-1, 255], "halves": [0.5, -0.0],
        "mixed": [7, -129, 65536, u64::MAX, null, true, "x"], "ratio": 0.1
    }));
    let V::Object(map) = &value else {
        panic!("expected an object")
    };
    assert_eq!(map["ids"], V::Array(A::U16(Box::new([1, 2, 300]))));
    assert_eq!(map["signed"], V::Array(A::I16(Box::new([-1, 255]))));
    assert_eq!(map["halves"], V::Array(A::F32(Box::new([0.5, -0.0]))));
    assert!(matches!(&map["mixed"], V::List(v) if matches!(&**v,
        [V::U8(7), V::I16(-129), V::U32(65536), V::U64(u64::MAX), V::Null, V::Bool(true), V::String(_)])));
    let ratio = &map["ratio"];
    assert_eq!(ratio, &V::F64(0.1));
    let rounded = ratio.from_value::<f32>()?;
    assert_eq!(rounded, 0.1_f32);
    assert_ne!(f64::from(rounded), ratio.from_value::<f64>()?);
    assert!(V::U16(256).from_value::<u8>().is_err());
    assert!(V::I8(-1).from_value::<u32>().is_err());
    let decoded: V = serde_json::from_slice(&serde_json::to_vec(&value)?)?;
    assert_eq!(decoded, value);
    assert_eq!(decoded.from_value::<serde_json::Value>()?["ids"], json!([1, 2, 300]));
    #[derive(serde::Deserialize)]
    enum Schedule {
        Fixed(f32),
    }
    let Schedule::Fixed(step) = V::from(json!({"Fixed": 0.1})).from_value()?;
    assert_eq!(step, rounded);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn block_rejects_bad_regions_and_unpublished_or_invalid_extents() -> Result<()> {
    use sha2::{
        Digest,
        Sha256,
    };
    let page = BlockRegion::page_size()?;
    let fixture = Fixture::new("invalid")?;
    let path = fixture.path.join("region");
    fs::File::create_new(&path)?.set_len(8 * page)?;
    let region = BlockRegion::new(&path, 0, 4 * page);
    let mut source = SourceArchive::from_bytes(&fixture.bytes)?;
    for (base, size) in [
        (1, 4 * page),
        (0, 3 * page),
        (5 * page, 4 * page),
        (u64::MAX - page + 1, 4 * page),
    ] {
        assert!(source.write_block(BlockRegion::new(&path, base, size)).await.is_err());
    }
    let alias = fixture.path.join("alias");
    fs::hard_link(&path, &alias)?;
    assert!(
        source
            .write_blocks(&[region, BlockRegion::new(&alias, 2 * page, 4 * page)])
            .await
            .is_err()
    );
    assert_eq!(source.stats().requested_bytes, 0);
    source.write_block(region).await?;
    let mut reader = SourceArchive::open_block(region).await?;
    let header_len = reader.stats().header_bytes as usize;
    let signed = header_len - 32;
    assert!(
        reader
            .write_block(BlockRegion::new(&alias, 4 * page, 4 * page))
            .await
            .is_err()
    );
    drop(reader);
    assert!(
        SourceArchive::open_block(BlockRegion::new(&path, 0, 3 * page))
            .await
            .is_err()
    );
    let mut bytes = fs::read(&path)?;
    let header = bytes[..header_len].to_vec();
    bytes[signed..header_len].fill(0);
    fs::write(&path, &bytes)?;
    assert!(SourceArchive::open_block(region).await.is_err());
    bytes[..header_len].copy_from_slice(&header);
    let start = u64::from_le_bytes(header[24..32].try_into()?) as usize;
    let end = start + u64::from_le_bytes(header[32..40].try_into()?) as usize;
    // Redirect a tensor into the header. Even a valid checksum must not
    // authorize the new offset.
    let index = std::str::from_utf8(&bytes[start..end])?.replacen(&format!("\"offset\":{page}"), "\"offset\":0", 1);
    assert!(index.len() < end - start);
    bytes[32..40].copy_from_slice(&(index.len() as u64).to_le_bytes());
    bytes[start..start + index.len()].copy_from_slice(index.as_bytes());
    fs::write(&path, &bytes)?;
    assert!(SourceArchive::open_block(region).await.is_err());
    let checksum = Sha256::new()
        .chain_update(&bytes[..signed])
        .chain_update(index.as_bytes())
        .finalize();
    bytes[signed..header_len].copy_from_slice(&checksum);
    fs::write(&path, bytes)?;
    let error = SourceArchive::open_block(region).await.err().unwrap();
    assert!(error.to_string().contains("offset"), "{error}");
    Ok(())
}

#[test]
fn safetensors_weight_names_are_exact() -> Result<()> {
    clumsy_runtime::run(async {
        let key = "model.layers.1.mlp.up_proj.weight";
        let bytes = 13f32.to_le_bytes();
        let data = safetensors::serialize(
            [(
                key,
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![1], &bytes)?,
            )],
            None,
        )?;
        let source = SourceArchive::from_bytes(&data)?.into_owned();
        assert_eq!(source.weight_name(key)?.as_ref(), key);
        let vb = VarBuilder::from_archive(source, DType::F32, Device::Cpu);
        assert_eq!(
            vb.pp("model.layers.1.mlp")
                .get(&[1], "up_proj.weight", Default::default())
                .await?
                .as_slice::<f32>()?,
            [13.]
        );
        for other in [
            "blk.1.ffn_up.weight",
            "model.language_model.layers.1.mlp.up_proj.weight",
        ] {
            assert!(!vb.contains(other)?);
            assert!(vb.get(&[1], other, Default::default()).await.is_err());
        }
        Ok(())
    })
}

#[test]
fn archive_loading_preserves_ranges_policy_and_retained_generation() -> Result<()> {
    let fixture = Fixture::new("roundtrip")?;
    clumsy_runtime::run(async {
        let options = IoOptions {
            provider: IoProvider::Portable,
            policy: IoPolicy::Staged,
        };
        let mut source = SourceArchive::open(&fixture.path).await?.with_io_options(options)?;
        assert!(source.is_file_backed());
        assert_eq!(source.stats().payload_bytes, 0);
        let reports = source.prepare_io().await?;
        assert_eq!(reports[0].provider, IoProvider::Portable);
        assert_eq!(reports[0].requested, options);
        let range = source.range("weight")?;
        let mut bytes = [0; 16];
        source.read_range(&range, &mut bytes).await?;
        assert_eq!(bytes, [1f32, 2., 3., 4.].map(f32::to_le_bytes).as_flattened());
        let mut part = [0; 4];
        source.read_range(&range.subrange(4..8)?, &mut part).await?;
        assert_eq!(part, 2f32.to_le_bytes());
        source.read_range(&range.subrange(0..0)?, &mut []).await?;
        assert_eq!(source.stats().payload_bytes, 20);
        assert_eq!(source.stats().requests, 3);
        let mut fork = source.fork();
        assert!(fork.is_file_backed());
        assert_eq!(fork.io_options(), options);
        assert_eq!(fork.stats().payload_bytes, 0);
        assert_eq!(fork.stats().requests, 0);
        fork.prepare_io().await?;
        fork.read_range(&range, &mut bytes).await?;
        assert_eq!(fork.stats().payload_bytes, 16);
        assert_eq!(
            source.stats().payload_bytes,
            20,
            "fork reads have independent accounting"
        );
        assert!(source.with_io_options(IoOptions::default()).is_err());

        let vb = VarBuilder::from_archive(SourceArchive::open(&fixture.path).await?, DType::F32, Device::Cpu);
        let layer = linear(2, 2, vb).await?;
        let input = Tensor::from_slice(&[10f32, 20.], &[1, 2])?;
        assert_eq!(layer.forward_single(&input).await?.as_slice::<f32>()?, [55., 116.]);
        let placement = Placement::new(
            SourceArchive::open(&fixture.path).await?,
            vec![PlacementOwner::new("cpu", Device::Cpu, 24)],
        )?;
        let layer = linear(2, 2, placement.builder(DType::F32)?).await?;
        placement.resolve(Some(&PlacementProfile {
            default_residency: Residency::Streamed,
            ..Default::default()
        }))?;
        assert_eq!(layer.forward_single(&input).await?.as_slice::<f32>()?, [55., 116.]);
        assert_eq!(placement.stats()?.source.payload_bytes, 24);
        placement
            .export(
                fixture.path.join("exported"),
                ExportRequest::Shards {
                    options: ExportOptions {
                        shard_bytes: 24,
                        buffer_bytes: 7,
                    },
                    metadata: &Default::default(),
                },
            )
            .await?;
        let exported = SourceArchive::open(fixture.path.join("exported")).await?;
        assert_eq!(exported.tensors().len(), 2);

        let mut retained = SourceArchive::open(&fixture.path).await?;
        let range = retained.range("weight")?;
        fs::rename(fixture.path.join("model.safetensors"), fixture.path.join("original"))?;
        fs::write(fixture.path.join("model.safetensors"), b"not the opened generation")?;
        retained.read_range(&range, &mut bytes).await?;
        retained.check_generation().await?;
        assert_eq!(bytes, [1f32, 2., 3., 4.].map(f32::to_le_bytes).as_flattened());
        fs::OpenOptions::new()
            .write(true)
            .open(fixture.path.join("original"))?
            .set_len(1)?;
        bytes.fill(7);
        let before = retained.stats().payload_bytes;
        assert!(retained.read_range(&range, &mut bytes).await.is_err());
        assert_eq!(bytes, [7; 16]);
        assert_eq!(retained.stats().payload_bytes, before);
        assert_eq!(retained.stats().errors, 1);
        let mut borrowed = SourceArchive::from_bytes(&fixture.bytes)?;
        assert!(!borrowed.is_file_backed());
        let owned = borrowed.fork().into_owned();
        assert!(!owned.is_file_backed());
        assert!(!owned.fork().is_file_backed());
        borrowed.prepare_io().await?;
        let mut borrowed = borrowed.with_io_options(options)?;
        let range = borrowed.range("weight")?;
        borrowed.read_range(&range, &mut bytes).await?;
        assert_eq!(bytes[0..4], 1f32.to_le_bytes());
        Ok(())
    })
}

#[test]
#[ignore = "requires io_uring host"]
fn archive_read_yields_and_can_be_cancelled_with_native_io() -> Result<()> {
    use std::{
        cell::Cell,
        future::{
            Future,
            poll_fn,
        },
        rc::Rc,
        task::Poll,
    };
    let fixture = Fixture::new("cancel")?;
    let mut runtime = clumsy_runtime::Runtime::builder()
        .backend(clumsy_runtime::Backend::IoUring)
        .build()?;
    runtime.block_on(async {
        let file = clumsy_runtime::fs::File::open(&fixture.path.join("model.safetensors")).await?;
        assert!(file.read_concurrency() > 0);
        drop(file);
        let mut source = SourceArchive::open(&fixture.path).await?;
        let range = source.range("weight")?;
        let mut bytes = [7; 16];
        {
            let mut read = Box::pin(source.read_range(&range, &mut bytes));
            poll_fn(|cx| {
                assert!(read.as_mut().poll(cx).is_pending());
                Poll::Ready(())
            })
            .await;
            let progress = Rc::new(Cell::new(false));
            let other = progress.clone();
            async move {
                clumsy_runtime::yield_now().await;
                other.set(true);
            }
            .await;
            assert!(progress.get());
            drop(read);
        }
        assert_eq!(bytes, [7; 16]);
        bytes.fill(9);
        drop(source);
        let mut source = SourceArchive::open(&fixture.path).await?;
        let range = source.range("weight")?;
        source.read_range(&range, &mut bytes).await?;
        assert_eq!(bytes, [1f32, 2., 3., 4.].map(f32::to_le_bytes).as_flattened());
        Ok(())
    })
}
