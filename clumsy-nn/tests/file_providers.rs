//! Identical logical sources and placement across explicit I/O policies.
use clumsy_nn::*;
use clumsy_tensor::bytes::to_le_bytes;
use safetensors::tensor::TensorView;
use std::{
    collections::BTreeMap,
    fs,
    path::PathBuf,
};
struct Fixture(PathBuf);
impl Fixture {
    fn new(label: &str) -> Result<Self> {
        let root = std::env::var_os("CLUMSY_IO_FIXTURE_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let dir = root.join(format!("clumsy-provider-{}-{label}", std::process::id()));
        fs::create_dir(&dir)?;
        Ok(Self(dir))
    }
    fn shards(&self) -> Result<()> {
        let mut weight_map = BTreeMap::new();
        for (part, suffix) in [("weights", "weight"), ("biases", "bias")] {
            let mut values = Vec::new();
            for (i, name) in ["a", "b", "c"].into_iter().enumerate() {
                let data = if suffix == "weight" {
                    vec![1f32, 2., 3., 4.]
                } else {
                    vec![5f32, 6.]
                };
                let data = data
                    .into_iter()
                    .map(|v| v + i as f32 * 10.)
                    .flat_map(f32::to_le_bytes)
                    .collect::<Vec<_>>();
                let name = format!("{name}.{suffix}");
                weight_map.insert(name.clone(), format!("{part}.safetensors"));
                values.push((name, if suffix == "weight" { vec![2, 2] } else { vec![2] }, data));
            }
            if suffix == "weight" {
                values.push(("unused".into(), vec![1 << 18], vec![0; 1 << 20]));
                weight_map.insert("unused".into(), format!("{part}.safetensors"));
            }
            let views = values
                .iter()
                .map(|(name, shape, bytes)| {
                    Ok((
                        name.as_str(),
                        TensorView::new(safetensors::Dtype::F32, shape.clone(), bytes)?,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            fs::write(
                self.0.join(format!("{part}.safetensors")),
                safetensors::serialize(views, None)?,
            )?;
        }
        fs::write(
            self.0.join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({"weight_map":weight_map}))?,
        )?;
        Ok(())
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn options(provider: IoProvider) -> IoOptions {
    IoOptions {
        provider,
        policy: IoPolicy::Staged,
    }
}
async fn compare_provider(provider: IoProvider, device: Device, label: &str) -> Result<()> {
    let fixture = Fixture::new(label)?;
    fixture.shards()?;
    let source = SourceArchive::open(&fixture.0)
        .await?
        .with_io_options(options(provider))?;
    assert_eq!(source.stats().payload_bytes, 0);
    assert_eq!(source.stats().requests, 0);
    let before = fs::read(fixture.0.join("weights.safetensors"))?;
    let placement = Placement::new(source, vec![PlacementOwner::new("compute", device.clone(), 24)])?;
    let vb = placement.builder(DType::F32)?;
    let mut layers = Vec::new();
    for n in ["a", "b", "c"] {
        layers.push(linear(2, 2, vb.pp(n)).await?);
    }
    let reference_vb = VarBuilder::from_archive(SourceArchive::open(&fixture.0).await?, DType::F32, Device::Cpu);
    let mut reference = Vec::new();
    for n in ["a", "b", "c"] {
        reference.push(linear(2, 2, reference_vb.pp(n)).await?);
    }
    placement.resolve(Some(&PlacementProfile {
        default_residency: Residency::Streamed,
        ..Default::default()
    }))?;
    let input = Tensor::from_slice(&[10f32, 20.], &[1, 2])?;
    for index in [0, 1, 2, 0] {
        let actual = layers[index].forward_single(&input).await?;
        assert!(actual.device().same_device(&device.as_ref()));
        assert_eq!(
            to_le_bytes(&actual.to_device(&Device::Cpu).await?).await?,
            to_le_bytes(&reference[index].forward_single(&input).await?).await?
        );
        assert!(placement.stats()?.cache.peak_allocated_bytes[0] <= 24);
    }
    let stats = placement.stats()?;
    assert_eq!(stats.source.payload_bytes, 96);
    assert_eq!(stats.source.last_direct, Some(false));
    assert!(stats.cache.reused_allocations >= 2);
    placement.trim_evictable().await?;
    placement
        .export(
            fixture.0.join("exported"),
            ExportRequest::Shards {
                options: ExportOptions {
                    shard_bytes: 24,
                    buffer_bytes: 7,
                },
                metadata: &Default::default(),
            },
        )
        .await?;
    assert_eq!(placement.stats()?.cache.allocated_bytes, [0]);
    let restored = VarStore::load(fixture.0.join("exported"), Device::Cpu, LoadMode::Inference).await?;
    assert_eq!(restored.get("a.weight")?.as_slice::<f32>()?, [1., 2., 3., 4.]);
    assert!(!restored.contains("unused")?);
    assert_eq!(fs::read(fixture.0.join("weights.safetensors"))?, before);
    println!(
        "FILE_PROVIDER_PASS {label}: identical shards/map, exact outputs, 24-byte cache, 96 demand bytes, absent-state export, unused payload untouched"
    );
    Ok(())
}
#[clumsy_compute_macros::test]
async fn portable_provider_and_strict_selection() -> Result<()> {
    compare_provider(IoProvider::Auto, Device::Cpu, "automatic").await?;
    let fixture = Fixture::new("policy")?;
    fixture.shards()?;
    for provider in [IoProvider::Auto, IoProvider::Portable] {
        assert!(
            SourceArchive::open(&fixture.0)
                .await?
                .with_io_options(IoOptions {
                    provider,
                    policy: IoPolicy::DirectRequired
                })
                .is_err()
        );
    }
    let mut prepared = SourceArchive::open(&fixture.0).await?;
    prepared.prepare_io().await?;
    assert!(
        prepared.with_io_options(options(IoProvider::Portable)).is_err(),
        "prepared sources must not accept a later policy change"
    );
    let mut source = SourceArchive::open(&fixture.0).await?;
    let range = source.range("a.bias")?;
    source.read_range(&range, &mut [0; 8]).await?;
    assert!(source.with_io_options(options(IoProvider::Portable)).is_err());
    Ok(())
}
#[clumsy_compute_macros::test]
async fn changed_provider_source_never_publishes_a_partial_group() -> Result<()> {
    let fixture = Fixture::new("changed")?;
    fixture.shards()?;
    let p = Placement::new(
        SourceArchive::open(&fixture.0).await?,
        vec![PlacementOwner::new("cpu", Device::Cpu, 24)],
    )?;
    let layer = linear(2, 2, p.builder(DType::F32)?.pp("a")).await?;
    p.resolve(Some(&PlacementProfile {
        default_residency: Residency::Streamed,
        ..Default::default()
    }))?;
    fs::OpenOptions::new()
        .write(true)
        .open(fixture.0.join("weights.safetensors"))?
        .set_len(8)?;
    assert!(layer.weight().acquire().await.is_err());
    let stats = p.stats()?;
    assert_eq!(stats.resident_weight_bytes["cpu"], 0);
    assert!(stats.failure.is_some());
    assert!(stats.source.errors > 0);
    assert!(layer.weight().acquire().await.is_err());
    Ok(())
}
