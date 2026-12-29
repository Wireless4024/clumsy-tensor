//! Mixed representations use the same physical block through both loading paths.
use clumsy_compute::encoding::Q8_0;
use clumsy_nn::*;
use clumsy_tensor::bytes::to_le_bytes;
use core::num::NonZeroU32;
use std::{
    fs,
    path::PathBuf,
};

struct Fixture {
    path: PathBuf,
    store: VarStore,
}
impl Fixture {
    async fn new(label: &str) -> Result<Self> {
        let path = std::env::temp_dir().join(format!("clumsy-packed-{}-{label}.safetensors", std::process::id()));
        let store = VarStore::new();
        store.insert_parameter("all.dense", TensorMut::from_slice(&[1f32, 2., 3.], &[3])?)?;
        store.insert_parameter(
            "all.bf16",
            TensorMut::from_le_bytes(&[0x80, 0x3f, 0x00, 0x40, 0x40, 0x40], DType::BF16, &[3], &Device::Cpu).await?,
        )?;
        store.insert_parameter(
            "all.expansion",
            TensorMut::from_le_bytes(
                [1f32, 2., 3., 4., 5., 6.].map(f32::to_le_bytes).as_flattened(),
                DType::FloatExpansion32 {
                    limbs: NonZeroU32::new(3).unwrap(),
                },
                &[2],
                &Device::Cpu,
            )
            .await?,
        )?;
        store.insert_parameter(
            "all.decimal",
            TensorMut::from_le_bytes(
                [123u32, 0, 2].map(u32::to_le_bytes).as_flattened(),
                DType::BigDecimal {
                    limbs: NonZeroU32::new(2).unwrap(),
                },
                &[1],
                &Device::Cpu,
            )
            .await?,
        )?;
        store.insert_quantized_parameter(
            "all.q8",
            clumsy_tensor::quantized::from_blocks(
                &[Q8_0 {
                    scale: clumsy_tensor::F16::from_f32(1.125),
                    codes: [127; 32],
                }; 2],
                &Device::Cpu,
            )
            .await?
            .reshape(&[2, 32])?
            .with_dequant_dtype(DType::BF16)?,
        )?;
        store.alias("alias.q8", "all.q8")?;
        let fp8 = clumsy_tensor::quantized::with_fp8_scale(
            &Tensor::from_slice(&[clumsy_tensor::F8E4M3FN::ONE; 15], &[3, 5])?,
            0.7,
        )
        .await?;
        store.insert_quantized_parameter("all.fp8", fp8)?;
        store.save(&path).await?;
        Ok(Self { path, store })
    }
    async fn placement(&self, device: Device) -> Result<(Placement, Vec<Weight>, Weight)> {
        let p = Placement::with_state(
            SourceArchive::open(&self.path).await?,
            self.store.info(),
            self.store.aliases(),
            vec![PlacementOwner::new("compute", device, 4096)],
        )?;
        let info = self.store.info();
        let weights = p
            .builder(DType::F32)?
            .pp("all")
            .with_group("mixed", async |vb| {
                let mut weights = Vec::new();
                for value in &info {
                    weights.push(
                        vb.with_dtype(value.dtype)
                            .get_weight(
                                &value.shape,
                                value.name.strip_prefix("all.").unwrap(),
                                Default::default(),
                            )
                            .await?,
                    );
                }
                Ok(weights)
            })
            .await?;
        let alias = p
            .builder(DType::BF16)?
            .pp("alias")
            .with_group("alias", async |vb| {
                vb.get_weight(&[2, 32], "q8", Default::default()).await
            })
            .await?;
        Ok((p, weights, alias))
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

async fn check_values(f: &Fixture, weights: &[Weight], values: &[WeightLease], alias: &WeightLease) -> Result<()> {
    for ((weight, value), info) in weights.iter().zip(values).zip(f.store.info()) {
        assert!(value.layout().is_contiguous());
        assert!(value.shares_storage(&values[0]));
        assert!(value.storage().is_read_only());
        assert_eq!(weight.dtype(), value.dtype());
        assert_eq!(value.storage().alignment() % 16, 0);
        let expected = f.store.get(&info.name)?;
        assert_eq!(value.storage().num_bytes(), expected.storage().num_bytes());
        if value.quantization().is_some() {
            assert_eq!(value.quantized_type(), expected.quantized_type());
            assert_eq!(
                clumsy_tensor::quantized::encoded_bytes(value).await?,
                clumsy_tensor::quantized::encoded_bytes(&expected).await?
            );
            if cfg!(feature = "ggml") || value.quantization() != Some(clumsy_tensor::QuantizedFormat::Q8_0) {
                assert_eq!(
                    to_le_bytes(
                        &clumsy_tensor::quantized::dequantize::<f32>(value)
                            .await?
                            .to_device(&Device::Cpu)
                            .await?
                    )
                    .await?,
                    to_le_bytes(&clumsy_tensor::quantized::dequantize::<f32>(&expected).await?).await?
                );
            }
        } else {
            assert_eq!(to_le_bytes(value).await?, to_le_bytes(&expected).await?);
        }
    }
    let q8 = values
        .iter()
        .find(|value| value.quantization() == Some(clumsy_tensor::QuantizedFormat::Q8_0))
        .unwrap();
    assert!(q8.shares_storage(alias));
    assert_eq!(
        clumsy_tensor::quantized::encoded_bytes(q8).await?,
        clumsy_tensor::quantized::encoded_bytes(alias).await?
    );
    Ok(())
}
fn policy() -> PlacementProfile {
    PlacementProfile {
        weight_blocks: Some(clumsy_nn::WeightBlocks::Fixed(4096u64.try_into().unwrap())),
        default_residency: Residency::Streamed,
        ..Default::default()
    }
}
fn run(future: impl std::future::Future<Output = Result<()>>) -> Result<()> {
    clumsy_runtime::run(future)
}
fn run_native(future: impl std::future::Future<Output = Result<()>>) -> Result<()> {
    let mut runtime = clumsy_runtime::Runtime::builder()
        .backend(clumsy_runtime::Backend::IoUring)
        .build()?;
    runtime.block_on(future)
}
async fn mixed(device: Device, label: &str) -> Result<()> {
    let f = Fixture::new(label).await?;
    let (p, weights, alias) = f.placement(device.clone()).await?;
    let mut profile = policy();
    profile.host_cache_bytes = 4096;
    #[cfg(any(feature = "cuda", feature = "hip"))]
    {
        profile.pin_host_cache = !matches!(device, Device::Cpu);
    }
    let report = p.resolve(Some(&profile))?;
    assert_eq!(report.blocks.len(), 1);
    assert_eq!(report.blocks[0].members.len(), weights.len());
    assert!(report.blocks[0].members.iter().all(|(_, offset)| offset % 16 == 0));
    assert_eq!(p.stats()?.source.payload_bytes, 0);
    let mut values = Vec::new();
    for weight in &weights {
        values.push(weight.acquire().await?);
    }
    let tied = alias.acquire().await?;
    check_values(&f, &weights, &values, &tied).await?;
    for value in values {
        value.finish().await?;
    }
    tied.finish().await?;
    assert_eq!(p.stats()?.cache.allocated_bytes, [4096]);
    let payload = report.blocks[0].payload_bytes;
    assert!(payload < 4096);
    assert_eq!(p.stats()?.cache.host_bytes, payload);
    assert_eq!(p.stats()?.cache.staging_bytes, 0);
    p.trim_evictable().await?;
    assert_eq!(p.stats()?.cache.allocated_bytes, [0]);
    let reads = p.stats()?.source.payload_bytes;
    for weight in &weights {
        weight.acquire().await?.finish().await?;
    }
    assert_eq!(p.stats()?.source.payload_bytes, reads);
    assert_eq!(p.stats()?.cache.host_bytes, payload);
    Ok(())
}
#[test]
fn cpu_packs_dense_expansion_decimal_and_multiple_encodings() -> Result<()> {
    run(mixed(Device::Cpu, "cpu"))
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA data/quantized images"]
fn cuda_packs_dense_and_encoded_regions() -> Result<()> {
    run(mixed(Device::cuda(0)?, "cuda"))
}

async fn concurrent(device: Device, label: &str, retained: bool, slots: usize) -> Result<()> {
    let f = Fixture::new(label).await?;
    let (p, weights, alias) = f.placement(device.clone()).await?;
    let loader = WeightLoader::new(
        p.clone(),
        LoadOptions {
            slot_bytes: 2048,
            slots_per_owner: slots,
        },
    )
    .await?;
    let mut profile = policy();
    if retained {
        profile.host_cache_bytes = 4096;
        profile.pin_host_cache = true;
        profile.staging_bytes = Some(0);
    }
    loader.enable_copy_stream()?;
    let report = p.resolve(Some(&profile))?;
    loader.materialize_host().await?;
    let mut loads = Box::pin(futures_util::future::try_join_all(
        weights.iter().map(|weight| loader.acquire(weight)),
    ));
    if !retained {
        // Native requests are queued before the driver turn, so every waiter
        // observes the same pending replica even for cached tiny files.
        assert!(futures_util::poll!(loads.as_mut()).is_pending());
    }
    let values = loads.await?;
    let tied = loader.acquire(&alias).await?;
    check_values(&f, &weights, &values, &tied).await?;
    if !retained {
        assert!(loader.stats()?.shared_loads >= weights.len() as u64 - 1);
    }
    assert_eq!(loader.stats()?.peak_pending_replicas, 1);
    for value in values {
        value.finish().await?;
    }
    tied.finish().await?;
    assert_eq!(
        p.stats()?.source.payload_bytes,
        f.store
            .info()
            .iter()
            .map(|v| f.store.get(&v.name).unwrap().storage().num_bytes() as u64)
            .sum::<u64>()
    );
    assert_eq!(p.stats()?.cache.peak_allocated_bytes, [4096]);
    assert_eq!(
        p.stats()?.cache.host_bytes,
        if retained { report.blocks[0].payload_bytes } else { 0 }
    );
    assert_eq!(
        p.stats()?.cache.staging_bytes,
        if retained { 0 } else { (2048 * slots) as u64 }
    );
    assert_eq!(loader.stats()?.staging_bytes, [if retained { 0 } else { 2048 * slots }]);
    if !retained {
        let peak = loader.stats()?.peak_staging_in_use[0];
        assert!(
            (1..=slots).contains(&peak),
            "split reads share the configured staging budget"
        );
    }
    if retained {
        let bytes = p.stats()?.source.payload_bytes;
        p.trim_evictable().await?;
        for weight in &weights {
            loader.acquire(weight).await?.finish().await?;
        }
        assert_eq!(p.stats()?.source.payload_bytes, bytes);
    }
    Ok(())
}
#[test]
#[ignore = "requires io_uring host"]
fn cpu_async_packing_validates_each_representation_and_coalesces() -> Result<()> {
    run_native(async {
        concurrent(Device::Cpu, "async-cpu", false, 1).await?;
        concurrent(Device::Cpu, "retained-cpu", true, 2).await
    })
}
#[test]
fn invalid_encoded_member_prevents_whole_block_publication() -> Result<()> {
    run(async {
        let f = Fixture::new("invalid").await?;
        let archive = SourceArchive::open(&f.path).await?;
        let start = archive.range("all.q8")?.offset() as usize;
        drop(archive);
        let mut bytes = fs::read(&f.path)?;
        bytes[start + 34..start + 36].copy_from_slice(&0x7c00u16.to_le_bytes()); // +∞ scale in record two
        fs::write(&f.path, bytes)?;
        for concurrent in [false, true] {
            let (p, weights, _) = f.placement(Device::Cpu).await?;
            let loader = if concurrent {
                Some(
                    WeightLoader::new(
                        p.clone(),
                        LoadOptions {
                            slot_bytes: 2048,
                            slots_per_owner: 1,
                        },
                    )
                    .await?,
                )
            } else {
                None
            };
            p.resolve(Some(&policy()))?;
            let result = if let Some(loader) = &loader {
                loader.acquire(&weights[0]).await
            } else {
                weights[0].acquire().await
            };
            assert!(result.is_err());
            assert_eq!(p.stats()?.resident_weight_bytes["compute"], 0);
            assert_eq!(p.stats()?.cache.reserved_bytes, [0]);
            assert!(p.stats()?.failure.is_some());
        }
        Ok(())
    })
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires io_uring host and CUDA data/quantized images"]
fn cuda_async_packing_on_copy_stream() -> Result<()> {
    run_native(async {
        for slots in [1, 2] {
            concurrent(Device::cuda(0)?, "async-cuda", false, slots).await?;
        }
        concurrent(Device::cuda(0)?, "retained-cuda", true, 2).await
    })
}
