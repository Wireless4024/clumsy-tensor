use clumsy_nn::*;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use std::{
    cell::Cell,
    collections::BTreeMap,
    fs,
    future::Future,
    path::PathBuf,
    task::{
        Context,
        Waker,
    },
};
#[cfg(any(feature = "cuda", feature = "hip"))]
use std::{
    future::poll_fn,
    rc::Rc,
    task::Poll,
};

struct Fixture {
    root: PathBuf,
}
impl Fixture {
    fn new(label: &str) -> Result<Self> {
        let root = std::env::temp_dir().join(format!("clumsy-model-loading-{}-{label}", std::process::id()));
        fs::create_dir_all(&root)?;
        let mut shards = [BTreeMap::new(), BTreeMap::new()];
        let mut index = BTreeMap::new();
        for (name, count) in [("expert", 12), ("other", 1)] {
            for i in 0..count {
                let k = (i + 1) as f32;
                for (suffix, shape, data, shard) in [
                    (
                        "weight",
                        vec![2, 2],
                        [k, 0., 0., k].map(f32::to_le_bytes).as_flattened().to_vec(),
                        i % 2,
                    ),
                    (
                        "bias",
                        vec![2],
                        [k, k].map(f32::to_le_bytes).as_flattened().to_vec(),
                        (i + 1) % 2,
                    ),
                ] {
                    let key = format!("{name}.layer{i}.{suffix}");
                    index.insert(key.clone(), format!("part{shard}.safetensors"));
                    shards[shard].insert(key, (safetensors::Dtype::F32, shape, data));
                }
            }
        }
        shards[0].insert(
            "unused".into(),
            (safetensors::Dtype::U8, vec![1 << 20], vec![7; 1 << 20]),
        );
        index.insert("unused".into(), "part0.safetensors".into());
        for (i, values) in shards.iter().enumerate() {
            let views = values
                .iter()
                .map(|(n, (dtype, shape, bytes))| {
                    Ok((
                        n.as_str(),
                        safetensors::tensor::TensorView::new(*dtype, shape.clone(), bytes)?,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            fs::write(
                root.join(format!("part{i}.safetensors")),
                safetensors::serialize(views, None)?,
            )?;
        }
        fs::write(
            root.join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({"weight_map":index}))?,
        )?;
        Ok(Self { root })
    }
    async fn placement(&self, device: Device, budget: u64) -> Result<Placement> {
        Placement::new(
            SourceArchive::open(&self.root).await?,
            vec![PlacementOwner::new("compute", device, budget)],
        )
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}
struct Expert {
    layers: Vec<Linear>,
    group: Option<ExecutionGroup>,
}
impl Expert {
    async fn new(vb: VarBuilder, count: usize) -> Result<Self> {
        vb.with_group("expert", async |vb| {
            let mut layers = Vec::new();
            for i in 0..count {
                layers.push(linear(2, 2, vb.pp(format!("layer{i}"))).await?);
            }
            Ok(Self {
                layers,
                group: vb.execution_group()?,
            })
        })
        .await
    }
}
impl ModuleImpl for Expert {
    type Parameters = [Tensor; 1];
    type Output = Tensor;
    fn parameter_names() -> &'static [&'static str] {
        &["input"]
    }
    fn execution_group(&self) -> Option<&ExecutionGroup> {
        self.group.as_ref()
    }
    fn validate_placement_inputs(&self, [input]: &Self::Parameters) -> Result<()> {
        anyhow::ensure!(
            input.dtype() == DType::F32 && input.layout().rank() == 2 && input.layout().dim(1) == 2,
            "expert expects F32 rows of width two"
        );
        Ok(())
    }
    async fn forward_impl_t(&self, [input]: &Self::Parameters, train: bool) -> Result<Tensor> {
        let mut layers = self.layers.iter();
        let mut out = layers.next().unwrap().forward_single_t(input, train).await?;
        for layer in layers {
            out = out.add(&layer.forward_single_t(input, train).await?).await?;
        }
        Ok(out)
    }
}
fn input() -> Result<Tensor> {
    Tensor::from_slice(&[2f32, 3.], &[1, 2])
}
fn profile(stage: u64) -> PlacementProfile {
    PlacementProfile {
        default_residency: Residency::Streamed,
        staging_bytes: Some(stage),
        ..Default::default()
    }
}
fn run(future: impl Future<Output = Result<()>>) -> Result<()> {
    clumsy_runtime::run(future)
}
fn run_native(future: impl Future<Output = Result<()>>) -> Result<()> {
    let mut runtime = clumsy_runtime::Runtime::builder()
        .backend(clumsy_runtime::Backend::IoUring)
        .build()?;
    runtime.block_on(future)
}
async fn wait_for_io(mut ready: impl FnMut() -> Result<bool>) -> Result<()> {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !ready()? {
        anyhow::ensure!(std::time::Instant::now() < deadline, "I/O owners did not retire");
        clumsy_runtime::yield_now().await;
    }
    Ok(())
}

async fn resident_backward(device: Device, label: &str) -> Result<()> {
    let f = Fixture::new(label)?;
    let p = f.placement(device, 48).await?;
    let expert = Expert::new(p.builder(DType::F32)?.pp("expert"), 2).await?;
    let loader = (WeightLoader::new(
        p.clone(),
        LoadOptions {
            slot_bytes: 16,
            slots_per_owner: 2,
        },
    ))
    .await?;
    p.resolve(None)?;
    assert!(p.materialize_training().await.is_err());
    assert_eq!(p.stats()?.source.payload_bytes, 0);
    let x = input()?.with_grad()?;
    let y = (loader.forward_single(&expert, &x)).await?;
    assert_eq!(
        backward(&y, None, BackwardMode::Detached)
            .await?
            .get(&x)?
            .unwrap()
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [3., 3.]
    );
    assert_eq!(p.stats()?.active_leases, 0);
    assert_eq!(p.stats()?.source.payload_bytes, 48);
    let p = f.placement(Device::Cpu, 48).await?;
    let expert = Expert::new(p.builder(DType::F32)?.pp("expert"), 2).await?;
    let loader = (WeightLoader::new(
        p.clone(),
        LoadOptions {
            slot_bytes: 16,
            slots_per_owner: 2,
        },
    ))
    .await?;
    p.resolve(Some(&profile(32)))?;
    assert!((loader.forward_single(&expert, &x)).await.is_err());
    assert_eq!(p.stats()?.source.payload_bytes, 0);
    assert_eq!(loader.stats()?.pending_replicas, 0);
    Ok(())
}
#[test]
fn cpu_resident_loader_backward() -> Result<()> {
    run(async { resident_backward(Device::Cpu, "resident-backward-cpu").await })
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA numerical images"]
fn cuda_resident_loader_backward() -> Result<()> {
    run(async { resident_backward(Device::cuda(0)?, "resident-backward-cuda").await })
}
#[cfg(feature = "hip")]
#[test]
#[ignore = "requires HIP numerical images"]
fn hip_resident_loader_backward() -> Result<()> {
    let device = clumsy_tensor::DeviceSelector::Hip(0).open_with_env_images()?;
    run(resident_backward(device, "resident-backward-hip"))
}

async fn loader(p: &Placement, bytes: usize, slots: usize) -> Result<WeightLoader> {
    WeightLoader::new(
        p.clone(),
        LoadOptions {
            slot_bytes: bytes,
            slots_per_owner: slots,
        },
    )
    .await
}
fn poll_pending<T>(future: std::pin::Pin<&mut impl Future<Output = T>>) {
    assert!(future.poll(&mut Context::from_waker(Waker::noop())).is_pending());
}

struct Fp8ImportCase {
    ranges: Vec<clumsy_tensor::FileRange>,
    encoded: Vec<clumsy_tensor::Fp8FileRegion>,
    native: Vec<u8>,
    physical_bytes: u64,
}
async fn fp8_import_case_typed(
    fixture: &Fixture,
    label: &str,
    layout: clumsy_compute::encoding::Fp8BlockLayout,
    destination: usize,
    scales: &[f32],
    scale_dtype: DType,
) -> Result<Fp8ImportCase> {
    use clumsy_tensor::{
        FileRange,
        Fp8FileRegion,
        StorageFormat,
    };
    assert_eq!(scales.len(), layout.scale_count()?);
    let payload_bytes = layout.values()?;
    let mut physical = vec![0x38u8; payload_bytes];
    if scale_dtype == DType::F8E8M0FNU {
        for &scale in scales {
            physical.push(if scale.is_nan() {
                255
            } else {
                clumsy_compute::F8E8M0FNU::from_f32_round_up(scale)?.to_bits()
            });
        }
    } else {
        assert_eq!(scale_dtype, DType::F32);
        physical.extend(scales.iter().flat_map(|value| value.to_le_bytes()));
    }
    let path = fixture.root.join(format!("{label}.fp8-parts"));
    fs::write(&path, &physical)?;
    let file = clumsy_runtime::fs::OpenOptions::new()
        .read(true)
        .read_concurrency(1)
        .open(&path)
        .await?;
    let expected = file.metadata().await?;
    let ranges = vec![
        FileRange {
            file: file.clone(),
            expected,
            options: IoOptions::default(),
            offset: 0,
            destination: destination + 32..destination + 32 + payload_bytes,
            format: StorageFormat::Dense(DType::F8E4M3FN),
        },
        FileRange {
            file,
            expected,
            options: IoOptions::default(),
            offset: payload_bytes as u64,
            destination: destination + layout.scale_offset()?
                ..destination + layout.scale_offset()? + scales.len() * scale_dtype.size_in_bytes(),
            format: StorageFormat::Dense(scale_dtype),
        },
    ];
    let mut native = vec![0u8; layout.byte_len()?];
    native[..32].copy_from_slice(&layout.header()?);
    native[32..32 + payload_bytes].copy_from_slice(&physical[..payload_bytes]);
    native[layout.scale_offset()?..]
        .copy_from_slice(&scales.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<_>>());
    Ok(Fp8ImportCase {
        ranges,
        encoded: vec![Fp8FileRegion::Block {
            offset: destination,
            layout,
        }],
        native,
        physical_bytes: physical.len() as u64,
    })
}

async fn fp8_compound_tiny_slots(device: Device, label: &str) -> Result<()> {
    use clumsy_compute::encoding::{
        Fp8BlockLayout,
        Fp8Grid,
    };
    use clumsy_tensor::{
        FileLoadBuffers,
        QuantizedFormat,
        StorageFormat,
        TensorPool,
    };
    let fixture = Fixture::new(label)?;
    for (name, layout, offset, packed, scale_dtype) in [
        (
            "native",
            Fp8BlockLayout::new(128, 128, Fp8Grid::Cell128)?,
            0usize,
            false,
            DType::F32,
        ),
        (
            "packed",
            Fp8BlockLayout::new(3, 129, Fp8Grid::Cell128)?,
            16usize,
            true,
            DType::F32,
        ),
        (
            "ue8m0-native",
            Fp8BlockLayout::new(255, 1, Fp8Grid::Row128)?,
            0usize,
            false,
            DType::F8E8M0FNU,
        ),
        (
            "ue8m0-packed",
            Fp8BlockLayout::new(255, 1, Fp8Grid::Row128)?,
            16usize,
            true,
            DType::F8E8M0FNU,
        ),
    ] {
        let scales = if scale_dtype == DType::F8E8M0FNU {
            (0..255).map(|code| 2f64.powi(code - 127) as f32).collect::<Vec<_>>()
        } else {
            vec![0.5; layout.scale_count()?]
        };
        let mut case = fp8_import_case_typed(&fixture, name, layout, offset, &scales, scale_dtype).await?;
        let bytes = offset + case.native.len() + if packed { 7 } else { 0 };
        let mut expected_raw = vec![0u8; bytes];
        expected_raw[offset..offset + case.native.len()].copy_from_slice(&case.native);
        if packed && scale_dtype == DType::F8E8M0FNU {
            // An ordinary dense E8M0 range next to the compound value must keep
            // its one-byte representation; only paired scales may expand.
            let mut dense = case.ranges[1].clone();
            dense.destination = offset + case.native.len()..offset + case.native.len() + 3;
            case.ranges.push(dense);
            case.physical_bytes += 3;
            expected_raw[offset + case.native.len()..offset + case.native.len() + 3].copy_from_slice(&[0, 1, 2]);
        }
        let encoding = QuantizedFormat::BlockScaledF8E4M3FN(layout);
        let (format, shape) = if packed {
            (StorageFormat::Dense(DType::U8), vec![bytes])
        } else {
            (
                StorageFormat::Encoded(encoding),
                vec![layout.rows as usize, layout.columns as usize],
            )
        };
        let pool = TensorPool::new(bytes);
        let host = clumsy_tensor::HostBuffers::new(Device::Cpu, bytes, 1)?
            .read_encoded_parts(bytes, &case.ranges, &case.encoded, |_, failed| assert!(!failed))
            .await?;
        assert_eq!(host.as_ref(), expected_raw);
        #[cfg(any(feature = "cuda", feature = "hip"))]
        if !matches!(device, Device::Cpu) {
            let upload = clumsy_tensor::UploadStream::new(device.clone(), false)?;
            let pinned = clumsy_tensor::PinnedTensor::read_encoded_parts(
                &upload,
                format,
                &shape,
                &case.ranges,
                &case.encoded,
                |_, failed| assert!(!failed),
            )
            .await?;
            assert_eq!(pinned.as_bytes(), expected_raw);
        }
        let buffers = FileLoadBuffers::new(device.clone(), 32, 1)?;
        let observed = Cell::new(0u64);
        let value = pool
            .prepare_file_import(format, &shape, &device, bytes)?
            .read_encoded_parts(&buffers, &case.ranges, &case.encoded, |report, failed| {
                assert!(!failed);
                observed.set(observed.get() + report.completed_bytes);
            })
            .await?;
        assert_eq!(
            observed.get(),
            case.physical_bytes,
            "headers/padding must not be read from file"
        );
        assert_eq!(buffers.allocated_bytes(), 32);
        assert_eq!(buffers.peak_checked_out(), 1);
        assert_eq!(buffers.checked_out(), 0);
        if packed {
            let raw = to_le_bytes(&value).await?;
            assert!(raw[..offset].iter().all(|&b| b == 0));
            assert_eq!(&raw[offset..offset + case.native.len()], case.native.as_slice());
            assert_eq!(raw, expected_raw);
            let encoded = unsafe {
                value.storage_region(
                    offset..offset + case.native.len(),
                    StorageFormat::Encoded(encoding),
                    &[layout.rows as usize, layout.columns as usize],
                )?
            };
            assert_eq!(clumsy_tensor::quantized::encoded_bytes(&encoded).await?, case.native);
            drop(encoded);
        } else {
            assert_eq!(clumsy_tensor::quantized::encoded_bytes(&value).await?, case.native);
        }
        drop(value);
        assert_eq!(pool.stats().cached_bytes, bytes);
    }
    tensor_fp8_compound_slots(&fixture, &device).await?;
    println!(
        "FP8_COMPOUND_IMPORT_PASS {device:?}: F32/UE8M0, all255 finite scale codes, 32-byte single slot, native/packed offsets, final host backing"
    );
    Ok(())
}

async fn tensor_fp8_import_case(fixture: &Fixture, label: &str, offset: usize, scale: f32) -> Result<Fp8ImportCase> {
    use clumsy_tensor::{
        FileRange,
        Fp8FileRegion,
        StorageFormat,
    };
    let codes = (0..390).map(|i| i as u8).collect::<Vec<_>>();
    let mut physical = codes.clone();
    physical.extend(scale.to_le_bytes());
    let path = fixture.root.join(format!("{label}.fp8-parts"));
    fs::write(&path, &physical)?;
    let file = clumsy_runtime::fs::OpenOptions::new()
        .read(true)
        .read_concurrency(1)
        .open(&path)
        .await?;
    let expected = file.metadata().await?;
    let ranges = vec![
        FileRange {
            file: file.clone(),
            expected,
            options: IoOptions::default(),
            offset: codes.len() as u64,
            destination: offset..offset + 4,
            format: StorageFormat::Dense(DType::F32),
        },
        FileRange {
            file,
            expected,
            options: IoOptions::default(),
            offset: 0,
            destination: offset + 16..offset + 16 + codes.len(),
            format: StorageFormat::Dense(DType::F8E4M3FN),
        },
    ];
    let mut native = vec![0; 16];
    native[..4].copy_from_slice(&scale.to_le_bytes());
    native.extend(codes);
    Ok(Fp8ImportCase {
        ranges,
        encoded: vec![Fp8FileRegion::Tensor { offset, values: 390 }],
        native,
        physical_bytes: physical.len() as u64,
    })
}

async fn tensor_fp8_compound_slots(fixture: &Fixture, device: &Device) -> Result<()> {
    use clumsy_tensor::{
        FileLoadBuffers,
        QuantizedFormat,
        StorageFormat,
        TensorPool,
    };
    for (index, offset, scale) in [(0, 0, 0.5f32), (1, 16, 0.5f32), (2, 0, f32::from_bits(1))] {
        let case = tensor_fp8_import_case(fixture, &format!("tensor-{index}"), offset, scale).await?;
        let packed = offset != 0;
        let bytes = offset + case.native.len() + if packed { 7 } else { 0 };
        let mut expected_raw = vec![0; bytes];
        expected_raw[offset..offset + case.native.len()].copy_from_slice(&case.native);
        let (format, shape) = if packed {
            (StorageFormat::Dense(DType::U8), vec![bytes])
        } else {
            (StorageFormat::Encoded(QuantizedFormat::ScaledF8E4M3FN), vec![3, 130])
        };
        let host = clumsy_tensor::HostBuffers::new(Device::Cpu, bytes, 1)?
            .read_encoded_parts(bytes, &case.ranges, &case.encoded, |_, failed| assert!(!failed))
            .await?;
        assert_eq!(host.as_ref(), expected_raw, "scalar final host backing");
        #[cfg(any(feature = "cuda", feature = "hip"))]
        if !matches!(device, Device::Cpu) {
            let upload = clumsy_tensor::UploadStream::new(device.clone(), false)?;
            let pinned = clumsy_tensor::PinnedTensor::read_encoded_parts(
                &upload,
                format,
                &shape,
                &case.ranges,
                &case.encoded,
                |_, failed| assert!(!failed),
            )
            .await?;
            assert_eq!(pinned.as_bytes(), expected_raw, "scalar final pinned backing");
        }
        let pool = TensorPool::new(bytes);
        let buffers = FileLoadBuffers::new(device.clone(), 32, 1)?;
        let observed = Cell::new(0u64);
        let value = pool
            .prepare_file_import(format, &shape, device, bytes)?
            .read_encoded_parts(&buffers, &case.ranges, &case.encoded, |report, failed| {
                assert!(!failed);
                observed.set(observed.get() + report.completed_bytes);
            })
            .await?;
        assert_eq!(observed.get(), case.physical_bytes);
        assert_eq!(buffers.checked_out(), 0);
        assert_eq!(buffers.peak_checked_out(), 1);
        let raw = if packed {
            to_le_bytes(&value).await?
        } else {
            clumsy_tensor::quantized::encoded_bytes(&value).await?
        };
        assert_eq!(raw, expected_raw, "scalar file scale survives the final header phase");
        drop(value);
        assert_eq!(pool.stats().cached_bytes, bytes);
    }
    println!(
        "FP8_TENSOR_COMPOUND_PASS {device:?}: all payload codes, scalar/subnormal scales, native/packed offsets, 32-byte single slot"
    );
    Ok(())
}

#[test]
fn tensor_fp8_compound_rejects_invalid_scale_and_incomplete_ranges() -> Result<()> {
    run(async {
        use clumsy_tensor::{
            FileLoadBuffers,
            QuantizedFormat,
            StorageFormat,
            TensorPool,
        };
        let fixture = Fixture::new("scalar-invalid")?;
        let format = StorageFormat::Encoded(QuantizedFormat::ScaledF8E4M3FN);
        for (index, scale) in [0., -0., -1., f32::INFINITY, f32::NAN].into_iter().enumerate() {
            let case = tensor_fp8_import_case(&fixture, &format!("bad-{index}"), 0, scale).await?;
            let pool = TensorPool::new(case.native.len());
            let buffers = FileLoadBuffers::new(Device::Cpu, 32, 1)?;
            assert!(
                pool.prepare_file_import(format, &[3, 130], &Device::Cpu, case.native.len())?
                    .read_encoded_parts(&buffers, &case.ranges, &case.encoded, |_, _| {})
                    .await
                    .is_err()
            );
            assert_eq!(buffers.checked_out(), 0);
            let good = tensor_fp8_import_case(&fixture, &format!("retry-{index}"), 0, 0.5).await?;
            let value = pool
                .prepare_file_import(format, &[3, 130], &Device::Cpu, good.native.len())?
                .read_encoded_parts(&buffers, &good.ranges, &good.encoded, |_, failed| assert!(!failed))
                .await?;
            assert_eq!(clumsy_tensor::quantized::encoded_bytes(&value).await?, good.native);
        }
        let mut case = tensor_fp8_import_case(&fixture, "missing-scale", 0, 0.5).await?;
        case.ranges.remove(0);
        assert!(
            clumsy_tensor::HostBuffers::new(Device::Cpu, case.native.len(), 1)?
                .read_encoded_parts(case.native.len(), &case.ranges, &case.encoded, |_, _| {})
                .await
                .is_err()
        );
        Ok(())
    })
}
#[test]
fn cpu_fp8_compound_tiny_slots() -> Result<()> {
    run(fp8_compound_tiny_slots(Device::Cpu, "fp8-compound-cpu"))
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA byte owner and current DATA images"]
fn cuda_fp8_compound_tiny_slots() -> Result<()> {
    let path = std::env::var_os("CLUMSY_TEST_KERNEL_IMAGES").expect("current images");
    let images = clumsy_kernels::Image::from_directory(std::path::Path::new(&path))?;
    run(fp8_compound_tiny_slots(
        Device::cuda_with_images(0, images)?,
        "fp8-compound-cuda",
    ))
}
#[cfg(feature = "hip")]
#[test]
#[ignore = "requires HIP byte owner and current DATA images"]
fn hip_fp8_compound_tiny_slots() -> Result<()> {
    let path = std::env::var_os("CLUMSY_TEST_KERNEL_IMAGES").expect("current images");
    let images = clumsy_kernels::Image::from_directory(std::path::Path::new(&path))?;
    run(fp8_compound_tiny_slots(
        Device::hip_with_images(0, images)?,
        "fp8-compound-hip",
    ))
}

#[test]
fn fp8_compound_late_invalid_scale_and_retry() -> Result<()> {
    run(async {
        use clumsy_compute::encoding::{
            Fp8BlockLayout,
            Fp8Grid,
        };
        use clumsy_tensor::{
            FileLoadBuffers,
            QuantizedFormat,
            StorageFormat,
            TensorPool,
        };
        let fixture = Fixture::new("fp8-compound-late-scale")?;
        let layout = Fp8BlockLayout::new(9, 3, Fp8Grid::Row128)?;
        let mut bad = vec![0.5; 9];
        bad[8] = f32::NAN;
        for scale_dtype in [DType::F32, DType::F8E8M0FNU] {
            let invalid = fp8_import_case_typed(&fixture, "invalid", layout, 0, &bad, scale_dtype).await?;
            let valid = fp8_import_case_typed(&fixture, "valid", layout, 0, &[0.5; 9], scale_dtype).await?;
            let bytes = layout.byte_len()?;
            let format = StorageFormat::Encoded(QuantizedFormat::BlockScaledF8E4M3FN(layout));
            let shape = [9, 3];
            let pool = TensorPool::new(bytes);
            let buffers = FileLoadBuffers::new(Device::Cpu, 32, 1)?;
            let observed = std::cell::RefCell::new(Vec::new());
            let result = pool
                .prepare_file_import(format, &shape, &Device::Cpu, bytes)?
                .read_encoded_parts(&buffers, &invalid.ranges, &invalid.encoded, |report, failed| {
                    assert!(!failed);
                    observed.borrow_mut().push(report.completed_bytes);
                })
                .await;
            assert!(result.is_err(), "late NaN scale must reject publication");
            drop(result);
            let expected = if scale_dtype == DType::F32 {
                [27, 32, 4]
            } else {
                [27, 8, 1]
            };
            assert_eq!(*observed.borrow(), expected);
            assert_eq!(buffers.checked_out(), 0);
            assert_eq!(buffers.peak_checked_out(), 1);
            assert_eq!(pool.stats().cached_bytes, 0, "incomplete backing must not be recycled");
            let value = pool
                .prepare_file_import(format, &shape, &Device::Cpu, bytes)?
                .read_encoded_parts(&buffers, &valid.ranges, &valid.encoded, |_, failed| assert!(!failed))
                .await?;
            assert_eq!(clumsy_tensor::quantized::encoded_bytes(&value).await?, valid.native);
            assert_eq!(buffers.checked_out(), 0);
            drop(value);
            assert_eq!(pool.stats().cached_bytes, bytes);
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires io_uring host"]
fn cancelling_queued_fp8_compound_import_releases_slot_and_allows_retry() -> Result<()> {
    run_native(async {
        use clumsy_compute::encoding::{
            Fp8BlockLayout,
            Fp8Grid,
        };
        use clumsy_tensor::{
            FileLoadBuffers,
            QuantizedFormat,
            StorageFormat,
            TensorPool,
        };
        let fixture = Fixture::new("fp8-compound-cancel")?;
        for (layout, scale_dtype) in [
            (Fp8BlockLayout::new(128, 128, Fp8Grid::Cell128)?, DType::F32),
            (Fp8BlockLayout::new(1, 1, Fp8Grid::Row128)?, DType::F8E8M0FNU),
        ] {
            let case = fp8_import_case_typed(&fixture, "valid", layout, 0, &[0.5], scale_dtype).await?;
            let shape = [layout.rows as usize, layout.columns as usize];
            let bytes = layout.byte_len()?;
            let format = StorageFormat::Encoded(QuantizedFormat::BlockScaledF8E4M3FN(layout));
            let pool = TensorPool::new(bytes);
            let buffers = FileLoadBuffers::new(Device::Cpu, 32, 1)?;
            let observed = Cell::new(0u64);
            let prepared = pool.prepare_file_import(format, &shape, &Device::Cpu, bytes)?;
            let mut request =
                Box::pin(
                    prepared.read_encoded_parts(&buffers, &case.ranges, &case.encoded, |report, failed| {
                        assert!(!failed);
                        observed.set(observed.get() + report.completed_bytes);
                    }),
                );
            poll_pending(request.as_mut());
            assert_eq!(observed.get(), 0);
            assert_eq!(buffers.checked_out(), 1);
            drop(request);
            wait_for_io(|| Ok(buffers.checked_out() == 0)).await?;
            assert_eq!(buffers.checked_out(), 0);
            assert_eq!(pool.stats().cached_bytes, 0);
            let value = pool
                .prepare_file_import(format, &shape, &Device::Cpu, bytes)?
                .read_encoded_parts(&buffers, &case.ranges, &case.encoded, |_, failed| assert!(!failed))
                .await?;
            assert_eq!(clumsy_tensor::quantized::encoded_bytes(&value).await?, case.native);
            assert_eq!(buffers.checked_out(), 0);
            assert_eq!(buffers.peak_checked_out(), 1);
            drop(value);
            assert_eq!(pool.stats().cached_bytes, bytes);
        }
        Ok(())
    })
}

async fn decoder_layers(p: &Placement, count: usize) -> Result<(Vec<Linear>, Vec<ExecutionGroup>)> {
    let vb = p.builder(DType::F32)?;
    let mut layers = Vec::new();
    let mut groups = Vec::new();
    for i in 0..count {
        let layer = vb
            .pp(format!("expert.layer{i}"))
            .with_group("decoder_layer", async |v| linear(2, 2, v).await)
            .await?;
        groups.push(layer.placement_group(&[input()?])?.unwrap());
        layers.push(layer);
    }
    Ok((layers, groups))
}
fn rolling_profile() -> PlacementProfile {
    PlacementProfile {
        rules: vec![PlacementRule {
            select: PlacementSelector::Kind("decoder_layer".into()),
            compute: "compute".into(),
            residency: Residency::Streamed,
        }],
        ..Default::default()
    }
}
#[test]
fn streamed_profile_rejects_unbound_declaration_without_panicking() -> Result<()> {
    run(async {
        let f = Fixture::new("unbound-streaming-group")?;
        let p = f.placement(Device::Cpu, 200).await?;
        let (_, groups) = decoder_layers(&p, 1).await?;
        p.builder(DType::F32)?
            .pp("empty")
            .with_group("empty", async |_| Ok(()))
            .await?;
        let error = p
            .stream_groups(&mut PlacementProfile::default(), &groups)
            .unwrap_err()
            .to_string();
        assert!(error.contains("group empty has no logical execution handle"), "{error}");
        assert_eq!(p.stats()?.source.payload_bytes, 0);
        Ok(())
    })
}
#[test]
fn asymmetric_clusters_reuse_maximum_capacity_without_reading_padding() -> Result<()> {
    run(async {
        let f = Fixture::new("asymmetric-slots")?;
        let p = f.placement(Device::Cpu, 136).await?;
        let vb = p.builder(DType::F32)?;
        let mut layers = Vec::new();
        let mut groups = Vec::new();
        for index in 0..12 {
            let layer = vb
                .pp(format!("expert.layer{index}"))
                .with_group("decoder_layer", async |v| linear_b(2, 2, index % 4 != 3, v).await)
                .await?;
            groups.push(layer.placement_group(&[input()?])?.unwrap());
            layers.push(layer);
        }
        let _base = linear(2, 2, vb.pp("other.layer0")).await?;
        WeightLoader::new(
            p.clone(),
            LoadOptions {
                slot_bytes: 16,
                slots_per_owner: 2,
            },
        )
        .await?;
        let plan = p.resolve_rolling(&rolling_profile(), &groups, 2, &[2, 1])?;
        assert_eq!(
            plan.report.clusters.iter().map(|c| c.payload_bytes).collect::<Vec<_>>(),
            [56, 48, 56, 48, 56, 48]
        );
        assert!(plan.report.clusters.iter().all(|c| c.capacity_bytes == 56));
        assert_eq!(plan.report.host_payload_bytes, 336);
        p.materialize_resident().await?;
        for _ in 0..2 {
            let before = p.stats()?.source.payload_bytes;
            let mut start = 0;
            plan.run(input()?, false, async |index, mut input| {
                let end = start + plan.clusters[index].groups().len();
                for layer in &layers[start..end] {
                    input = layer.forward_single(&input).await?;
                }
                start = end;
                Ok(input)
            })
            .await?;
            // 9 biased layers and 3 unbiased layers; neither inter-member alignment
            // gaps nor unused slot tails may manufacture checkpoint reads.
            assert_eq!(p.stats()?.source.payload_bytes - before, 9 * 24 + 3 * 16);
        }
        let stats = p.stats()?;
        assert_eq!(stats.cache.peak_allocated_bytes, [136]);
        assert!(stats.cache.reused_allocations >= 10);
        assert_eq!(stats.active_leases, 0);
        Ok(())
    })
}
#[test]
fn rolling_capacity_preserves_aliases_of_unlisted_streamed_groups() -> Result<()> {
    run(async {
        let f = Fixture::new("unlisted-alias-capacity")?;
        let p = f.placement(Device::Cpu, 64).await?;
        let vb = p.builder(DType::F32)?;
        let a = vb
            .pp("a")
            .with_group("unit", async |v| {
                v.root()
                    .pp("other.layer0")
                    .get_weight(&[2, 2], "weight", Default::default())
                    .await?;
                Ok(v.execution_group()?.unwrap())
            })
            .await?;
        let b = vb
            .pp("b")
            .with_group("unit", async |v| {
                for index in 0..2 {
                    v.root()
                        .pp(format!("expert.layer{index}"))
                        .get_weight(&[2, 2], "weight", Default::default())
                        .await?;
                }
                Ok(v.execution_group()?.unwrap())
            })
            .await?;
        vb.pp("c")
            .with_group("unit", async |v| {
                v.root()
                    .pp("other.layer0")
                    .get_weight(&[2, 2], "weight", Default::default())
                    .await?;
                for index in 2..5 {
                    v.root()
                        .pp(format!("expert.layer{index}"))
                        .get_weight(&[2, 2], "weight", Default::default())
                        .await?;
                }
                Ok(())
            })
            .await?;
        let profile = PlacementProfile {
            default_residency: Residency::Streamed,
            ..Default::default()
        };
        let plan = p.resolve_rolling(&profile, &[a, b], 2, &[1])?;
        assert_eq!(
            plan.report
                .clusters
                .iter()
                .map(|cluster| cluster.capacity_bytes)
                .collect::<Vec<_>>(),
            [16, 32]
        );
        let shared = plan
            .report
            .placement
            .blocks
            .iter()
            .find(|block| block.members.contains_key("other.layer0.weight"))
            .unwrap();
        assert_eq!(shared.bytes, 16);
        assert_eq!(p.stats()?.source.payload_bytes, 0);
        Ok(())
    })
}
#[test]
fn budgeted_groups_fill_three_layers_and_descend_only_at_declared_boundaries() -> Result<()> {
    run(async {
        let f = Fixture::new("budgeted-plan")?;
        for (budget, length) in [(200, 3), (88, 1), (64, 0)] {
            let p = f.placement(Device::Cpu, budget).await?;
            let (layers, groups) = decoder_layers(&p, 12).await?;
            let _base = linear(2, 2, p.builder(DType::F32)?.pp("other.layer0")).await?;
            WeightLoader::new(
                p.clone(),
                LoadOptions {
                    slot_bytes: 16,
                    slots_per_owner: 2,
                },
            )
            .await?;
            let units = groups
                .chunks(4)
                .map(|layers| {
                    StreamingUnit::Sequence(
                        layers
                            .chunks(2)
                            .map(|pair| {
                                StreamingUnit::Sequence(pair.iter().cloned().map(StreamingUnit::Group).collect())
                            })
                            .collect(),
                    )
                })
                .collect::<Vec<_>>();
            let result = p.resolve_budgeted(&rolling_profile(), &units, 2);
            assert_eq!(p.stats()?.source.payload_bytes, 0);
            if length == 0 {
                let error = result.unwrap_err().to_string();
                assert!(error.contains("indivisible streaming group expert.layer0"), "{error}");
                continue;
            }
            let plan = result?;
            // In the 200-byte case two-child declarations stay atomic, so each slot
            // contains two leaves. A flat list below verifies odd layer counts.
            assert!(
                plan.report
                    .clusters
                    .iter()
                    .all(|cluster| cluster.capacity_bytes <= plan.report.slot_allowance.unwrap())
            );
            if length == 1 {
                assert!(plan.clusters.iter().all(|cluster| cluster.groups().len() == 1));
            }
            p.materialize_resident().await?;
            for _ in 0..2 {
                let mut start = 0;
                plan.run(input()?, true, async |index, mut input| {
                    let end = start + plan.clusters[index].groups().len();
                    for layer in &layers[start..end] {
                        input = layer.forward_single(&input).await?;
                    }
                    start = end;
                    Ok(input)
                })
                .await?;
            }
            let stats = p.stats()?;
            assert_eq!(stats.active_leases, 0);
            assert!(stats.cache.peak_allocated_bytes[0] <= budget);
            assert!(stats.cache.evictions > 0);
            assert!(stats.cache.reused_allocations > 0);
        }
        let p = f.placement(Device::Cpu, 200).await?;
        let (_, groups) = decoder_layers(&p, 12).await?;
        let _base = linear(2, 2, p.builder(DType::F32)?.pp("other.layer0")).await?;
        let units = groups.into_iter().map(StreamingUnit::Group).collect::<Vec<_>>();
        let plan = p.resolve_budgeted(&rolling_profile(), &units, 2)?;
        assert_eq!(plan.clusters.len(), 4);
        assert!(plan.clusters.iter().all(|cluster| cluster.groups().len() == 3));
        assert_eq!(plan.report.resident_bytes["compute"], 24);
        assert_eq!(plan.report.slot_allowance, Some(88));
        assert!(plan.report.clusters.iter().all(|cluster| cluster.capacity_bytes == 88));
        assert_eq!(p.stats()?.source.payload_bytes, 0);
        Ok(())
    })
}
#[test]
fn rolling_preflight_subtracts_resident_base_and_falls_back_to_whole_layers() -> Result<()> {
    run(async {
        let f = Fixture::new("rolling-plan")?;
        for (budget, length) in [(600, 4), (320, 2), (160, 1), (64, 0)] {
            let p = f.placement(Device::Cpu, budget).await?;
            let (_layers, groups) = decoder_layers(&p, 12).await?;
            let _base = linear(2, 2, p.builder(DType::F32)?.pp("other.layer0")).await?;
            let result = p.resolve_rolling(&rolling_profile(), &groups, 4, &[4, 2, 1]);
            assert_eq!(p.stats()?.source.payload_bytes, 0);
            if length == 0 {
                assert!(result.unwrap_err().to_string().contains("layers cannot be split"));
                continue;
            }
            let plan = result?;
            assert_eq!(plan.clusters.len(), 12 / length);
            assert!(plan.clusters.iter().all(|c| c.groups().len() == length));
            assert_eq!(plan.report.slots, 4);
            assert!(plan.report.resident_bytes["compute"] >= 24);
            assert!(
                plan.report
                    .clusters
                    .iter()
                    .all(|c| c.capacity_bytes <= plan.report.slot_allowance.unwrap())
            );
            assert!(plan.report.placement.blocks.iter().all(|b| b.bytes == b.payload_bytes));
        }
        Ok(())
    })
}
#[test]
fn rolling_shared_backing_does_not_consume_duplicate_slots() -> Result<()> {
    run(async {
        let f = Fixture::new("rolling-shared")?;
        for protected in [false, true] {
            let p = f.placement(Device::Cpu, 32).await?;
            let vb = p.builder(DType::F32)?;
            let mut groups = Vec::new();
            let mut weights = Vec::new();
            if protected {
                vb.pp("base")
                    .with_group("base", async |v| {
                        v.root()
                            .pp("other.layer0")
                            .get_weight(&[2, 2], "weight", Default::default())
                            .await
                    })
                    .await?;
            }
            for index in 0..4 {
                let (group, weight) = vb
                    .pp(format!("logical{index}"))
                    .with_group("decoder_layer", async |v| {
                        Ok((
                            v.execution_group()?.unwrap(),
                            v.root()
                                .pp("other.layer0")
                                .get_weight(&[2, 2], "weight", Default::default())
                                .await?,
                        ))
                    })
                    .await?;
                groups.push(group);
                weights.push(weight);
            }
            loader(&p, 16, 2).await?;
            let plan = p.resolve_rolling(&rolling_profile(), &groups, 2, &[1])?;
            assert_eq!(plan.report.resident_bytes["compute"], if protected { 16 } else { 0 });
            assert!(
                plan.report
                    .clusters
                    .iter()
                    .all(|c| c.capacity_bytes == if protected { 0 } else { 16 })
            );
            p.materialize_resident().await?;
            (plan.run(input()?, true, async |index, input| {
                groups[index]
                    .execute(&[input], false, async |inputs| {
                        let weight = weights[index].acquire().await?;
                        assert_eq!(weight.as_slice::<f32>()?, [1., 0., 0., 1.]);
                        weight.finish().await?;
                        Ok(inputs[0].clone())
                    })
                    .await
            }))
            .await?;
            assert_eq!(p.stats()?.source.payload_bytes, 16);
            assert_eq!(p.stats()?.cache.peak_allocated_bytes, [16]);
            assert_eq!(p.stats()?.active_leases, 0);
        }
        Ok(())
    })
}
#[test]
fn shared_unit_admission_regression() -> Result<()> {
    run(async {
        let f = Fixture::new("shared-private-units")?;
        let p = f.placement(Device::Cpu, 32).await?;
        let vb = p.builder(DType::F32)?;
        let mut groups = Vec::new();
        let mut weights = Vec::new();
        for index in 0..2 {
            let (group, shared, private) = vb
                .pp(format!("unit{index}"))
                .with_group("expert", async |v| {
                    Ok((
                        v.execution_group()?.unwrap(),
                        v.root()
                            .pp("other.layer0")
                            .get_weight(&[2, 2], "weight", Default::default())
                            .await?,
                        v.root()
                            .pp(format!("expert.layer{index}"))
                            .get_weight(&[2, 2], "weight", Default::default())
                            .await?,
                    ))
                })
                .await?;
            groups.push(vec![group]);
            weights.push((shared, private));
        }
        let loader = (WeightLoader::new(
            p.clone(),
            LoadOptions {
                slot_bytes: 16,
                slots_per_owner: 2,
            },
        ))
        .await?;
        let plan = p.resolve_clusters(&profile(32), &groups)?;
        for index in [0, 1, 0] {
            let prepared = (loader.prepare_cluster(&plan.clusters[index])).await?;
            assert!(
                (loader.prepare_cluster(&plan.clusters[1 - index])).await.is_err(),
                "a live unit must retain its private backing"
            );
            let shared = weights[index].0.acquire().await?;
            let private = weights[index].1.acquire().await?;
            assert_eq!(shared.as_slice::<f32>()?, [1., 0., 0., 1.]);
            let k = (index + 1) as f32;
            assert_eq!(private.as_slice::<f32>()?, [k, 0., 0., k]);
            shared.finish().await?;
            private.finish().await?;
            prepared.finish().await?;
            assert_eq!(
                p.cache_entries()?
                    .iter()
                    .find(|entry| entry.name.as_ref() == "other.layer0.weight")
                    .unwrap()
                    .generation,
                1
            );
        }
        assert_eq!(p.stats()?.source.payload_bytes, 64);
        assert_eq!(p.stats()?.cache.peak_allocated_bytes, [32]);
        assert_eq!(p.stats()?.active_leases, 0);
        Ok(())
    })
}
#[test]
fn whole_expert_lru_hits_and_one_slot_demand_make_progress() -> Result<()> {
    run(async {
        let f = Fixture::new("whole-experts")?;
        let p = f.placement(Device::Cpu, 64).await?;
        let (layers, groups) = decoder_layers(&p, 3).await?;
        let loader = (WeightLoader::new(
            p.clone(),
            LoadOptions {
                slot_bytes: 16,
                slots_per_owner: 2,
            },
        ))
        .await?;
        let plan = p.resolve_clusters(&profile(32), &groups.into_iter().map(|g| vec![g]).collect::<Vec<_>>())?;
        assert_eq!(plan.report.placement.blocks.len(), 3);
        for i in [0, 1, 0, 2] {
            let prepared = (loader.prepare_cluster(&plan.clusters[i])).await?;
            assert_eq!(
                layers[i].forward_single(&input()?).await?.as_slice::<f32>()?,
                &[3. * (i + 1) as f32, 4. * (i + 1) as f32]
            );
            prepared.finish().await?;
        }
        assert_eq!(p.stats()?.source.payload_bytes, 3 * 24);
        let entries = p.cache_entries()?;
        assert!(
            entries
                .iter()
                .filter(|e| e.name.starts_with("expert.layer1."))
                .all(|e| e.state == ResidencyState::Absent)
        );
        assert!(
            entries
                .iter()
                .filter(|e| e.name.starts_with("expert.layer0."))
                .all(|e| e.state != ResidencyState::Absent)
        );
        let p = f.placement(Device::Cpu, 32).await?;
        let (layers, groups) = decoder_layers(&p, 3).await?;
        (WeightLoader::new(
            p.clone(),
            LoadOptions {
                slot_bytes: 16,
                slots_per_owner: 2,
            },
        ))
        .await?;
        let plan = p.resolve_clusters(&profile(32), &groups.into_iter().map(|g| vec![g]).collect::<Vec<_>>())?;
        let output = plan
            .run(input()?, false, async |i, x| layers[i].forward_single(&x).await)
            .await?;
        assert_eq!(output.as_slice::<f32>()?, [27., 33.]);
        assert_eq!(p.stats()?.active_leases, 0);
        assert!(p.stats()?.cache.peak_allocated_bytes[0] <= 32);
        assert!(p.stats()?.cache.blocked_admissions > 0);
        Ok(())
    })
}
#[test]
fn selective_pairs_exchange_while_the_eight_resident_layers_stay_loaded() -> Result<()> {
    run(async {
        let f = Fixture::new("selective")?;
        let p = f.placement(Device::Cpu, 320).await?;
        let (layers, groups) = decoder_layers(&p, 12).await?;
        let mut profile = PlacementProfile::default();
        for i in [0, 1, 5, 6] {
            profile.rules.push(PlacementRule {
                select: PlacementSelector::Group(format!("expert.layer{i}")),
                compute: "compute".into(),
                residency: Residency::Streamed,
            });
        }
        WeightLoader::new(
            p.clone(),
            LoadOptions {
                slot_bytes: 32,
                slots_per_owner: 2,
            },
        )
        .await?;
        let ranges = [0..2, 2..5, 5..7, 7..12];
        let plan = p.resolve_clusters(
            &profile,
            &ranges.iter().map(|r| groups[r.clone()].to_vec()).collect::<Vec<_>>(),
        )?;
        let resident = plan.report.resident_bytes["compute"];
        assert!(resident + plan.report.clusters[0].capacity_bytes <= 320);
        assert!(resident + plan.report.clusters[0].capacity_bytes + plan.report.clusters[2].capacity_bytes > 320);
        p.materialize_resident().await?;
        assert_eq!(p.stats()?.source.payload_bytes, 8 * 24);
        let mut previous = 0;
        for pass in 0..3 {
            let mut executed = Vec::new();
            (plan.run(input()?, true, async |cluster, mut x| {
                for i in ranges[cluster].clone() {
                    executed.push(i);
                    x = layers[i].forward_single(&x).await?;
                }
                Ok(x)
            }))
            .await?;
            assert_eq!(executed, (0..12).collect::<Vec<_>>());
            let stats = p.stats()?;
            assert_eq!(stats.active_leases, 0);
            assert!(stats.cache.peak_allocated_bytes[0] <= 320);
            if pass != 0 {
                assert_eq!(stats.source.payload_bytes - previous, 4 * 24);
            }
            previous = stats.source.payload_bytes;
            for i in [2, 3, 4, 7, 8, 9, 10, 11] {
                assert!(
                    p.cache_entries()?
                        .iter()
                        .filter(|e| e.name.starts_with(&format!("expert.layer{i}.")))
                        .all(|e| e.generation == 1 && e.state == ResidencyState::Ready)
                );
            }
        }
        Ok(())
    })
}
#[test]
#[ignore = "requires io_uring host"]
fn rolling_lookahead_does_not_wait_for_next_io_before_current_execution() -> Result<()> {
    run_native(async {
        let f = Fixture::new("rolling-lookahead")?;
        let p = f.placement(Device::Cpu, 256).await?;
        let (_layers, groups) = decoder_layers(&p, 4).await?;
        let loader = loader(&p, 16, 2).await?;
        let plan = p.resolve_rolling(&profile(32), &groups, 2, &[2, 1])?;
        loader.prepare_cluster(&plan.clusters[0]).await?.finish().await?;
        let executed = Cell::new(0);
        // Observe scheduling at the execution boundary. Real CPU tensor work
        // can yield at cooperative checkpoints before a layer finishes.
        let mut run = Box::pin(plan.run(input()?, false, async |cluster, x| {
            assert_eq!(cluster, executed.get());
            executed.set(executed.get() + 1);
            Ok(x)
        }));
        poll_pending(run.as_mut());
        assert_eq!(executed.get(), 1);
        assert_eq!(loader.stats()?.pending_replicas, 1);
        assert_eq!(p.stats()?.active_leases, 0);
        (run).await?;
        assert_eq!(executed.get(), 2);
        assert_eq!(p.stats()?.active_leases, 0);
        Ok(())
    })
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn clumsy_model_loading_phase(phase: u32) {
    std::hint::black_box(phase);
}

async fn model_contract(device: Device, label: &str, copy_stream: bool) -> Result<()> {
    let expected_copy = copy_stream && !matches!(&device, Device::Cpu);
    let f = Fixture::new(label)?;
    let p = f.placement(device, 240).await?;
    let vb = p.builder(DType::F32)?;
    let expert = Expert::new(vb.pp("expert"), 10).await?;
    let other = Expert::new(vb.pp("other"), 1).await?;
    let loader = loader(&p, 16, 4).await?;
    if copy_stream {
        loader.enable_copy_stream()?;
    }
    p.resolve(Some(&profile(64)))?;
    assert_eq!(loader.stats()?.staging_bytes, [0]);
    assert!(
        (loader.forward_single(&expert, &Tensor::from_slice(&[1f32; 3], &[1, 3])?))
            .await
            .is_err()
    );
    assert_eq!(p.stats()?.source.payload_bytes, 0);
    let weight = expert.layers[0].weight();
    let mut first = Box::pin(loader.acquire(weight));
    let mut second = Box::pin(loader.acquire(weight));
    clumsy_model_loading_phase(1);
    poll_pending(first.as_mut());
    poll_pending(second.as_mut());
    assert_eq!(loader.stats()?.shared_loads, 20);
    assert_eq!(loader.stats()?.pending_replicas, 20);
    assert_eq!(p.stats()?.cache.reserved_bytes, [240]);
    assert_eq!(p.stats()?.resident_weight_bytes["compute"], 0);
    assert_eq!(p.stats()?.active_leases, 0);
    assert!(
        p.cache_entries()?
            .iter()
            .filter(|e| e.name.starts_with("expert."))
            .all(|e| e.state == ResidencyState::Loading)
    );
    assert!(
        expert.forward_single(&input()?).await.is_err(),
        "direct execution must not bypass an in-progress loader group"
    );
    drop(first);
    assert_eq!(loader.stats()?.cancelled_loads, 0);
    assert_eq!(clumsy_runtime::spawn(async { 23 }).await?, 23);
    let lease = (second).await?;
    clumsy_model_loading_phase(2);
    assert_eq!(p.stats()?.source.payload_bytes, 240);
    assert_eq!(p.stats()?.cache.reserved_bytes, [0]);
    assert_eq!(loader.stats()?.pending_replicas, 0);
    assert_eq!(
        expert
            .forward_single(&input()?)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [165., 220.]
    );
    assert!((loader.forward_single(&other, &input()?)).await.is_err());
    assert!(p.stats()?.failure.is_none());
    (lease.finish()).await?;
    assert_eq!(
        (loader.forward_single(&other, &input()?))
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [3., 4.]
    );
    let erased = DynModule::new(expert);
    assert_eq!(
        (loader.forward_single(&erased, &input()?)).await?[0]
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [165., 220.]
    );
    let stats = p.stats()?;
    assert!(stats.cache.allocated_bytes[0] <= 240 && stats.cache.peak_allocated_bytes[0] <= 240);
    assert!(stats.cache.reused_allocations > 0);
    assert_eq!(stats.active_leases, 0);
    assert_eq!(loader.stats()?.staging_in_use, [0]);
    assert!((1..=4).contains(&loader.stats()?.peak_staging_in_use[0]));
    assert_eq!(loader.stats()?.staging_bytes, [64]);
    assert_eq!(loader.stats()?.copy_streams, [expected_copy]);
    assert!(loader.enable_copy_stream().is_err());
    p.trim_evictable().await?;
    assert_eq!(p.stats()?.cache.allocated_bytes, [0]);
    println!(
        "MODEL_LOADING_PASS {label}: twenty weights, four reused slots, one canonical read per member, complete-group publication and typed/erased parity"
    );
    Ok(())
}
#[test]
#[ignore = "requires io_uring host"]
fn cpu_twenty_member_group_shares_pending_loads() -> Result<()> {
    run_native(async { model_contract(Device::Cpu, "cpu", false).await })
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires io_uring host and CUDA and the existing NN/data/arity images"]
fn cuda_twenty_member_group_shares_pending_loads() -> Result<()> {
    run_native(async { model_contract(Device::cuda(0)?, "cuda", false).await })
}
#[cfg(feature = "hip")]
#[test]
#[ignore = "requires io_uring host and HIP and the existing NN/data/arity images"]
fn hip_twenty_member_group_shares_pending_loads() -> Result<()> {
    let device = clumsy_tensor::DeviceSelector::Hip(0).open_with_env_images()?;
    run_native(model_contract(device, "hip", false))
}

#[cfg(any(feature = "cuda", feature = "hip"))]
async fn pipelined_staging_contention(device: Device, label: &str) -> Result<()> {
    let f = Fixture::new(label)?;
    let p = f.placement(device, 32).await?;
    let vb = p.builder(DType::F32)?;
    let mut weights = Vec::new();
    for index in 0..2 {
        weights.push(
            vb.pp(format!("expert.layer{index}"))
                .with_group("expert", async |v| {
                    v.get_weight(&[2, 2], "weight", Default::default()).await
                })
                .await?,
        );
    }
    let loader = loader(&p, 8, 2).await?;
    p.resolve(Some(&profile(16)))?;
    let mut first = Box::pin(loader.acquire(&weights[0]));
    poll_pending(first.as_mut());
    assert_eq!(loader.stats()?.staging_in_use, [1]);
    let mut second = Box::pin(loader.acquire(&weights[1]));
    poll_pending(second.as_mut());
    assert_eq!(loader.stats()?.staging_in_use, [1]);
    assert_eq!(loader.stats()?.staging_bytes, [16]);
    let (a, b) = (futures_util::future::try_join(first, second)).await?;
    assert_eq!(a.to_device(&Device::Cpu).await?.as_slice::<f32>()?, [1., 0., 0., 1.]);
    assert_eq!(b.to_device(&Device::Cpu).await?.as_slice::<f32>()?, [2., 0., 0., 2.]);
    a.finish().await?;
    b.finish().await?;
    assert!((1..=2).contains(&loader.stats()?.peak_staging_in_use[0]));
    assert_eq!(loader.stats()?.staging_in_use, [0]);
    assert_eq!(loader.stats()?.pending_replicas, 0);
    assert_eq!(p.stats()?.source.payload_bytes, 32);
    assert!(p.stats()?.failure.is_none());
    Ok(())
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires io_uring host and CUDA"]
fn cuda_pipelined_staging_contention_regression() -> Result<()> {
    run_native(async { pipelined_staging_contention(Device::cuda(0)?, "cuda-staging-contention").await })
}
#[cfg(feature = "hip")]
#[test]
#[ignore = "requires io_uring host and HIP"]
fn hip_pipelined_staging_contention_regression() -> Result<()> {
    run_native(async { pipelined_staging_contention(Device::hip(0)?, "hip-staging-contention").await })
}

#[test]
#[ignore = "requires io_uring host"]
fn cancellation_releases_reservations_but_forgetting_keeps_them() -> Result<()> {
    run_native(async {
        for (label, block_bytes, budget, pending, slots) in
            [("cancel", None, 240, 20, 4), ("packed-cancel", Some(320), 320, 1, 1)]
        {
            let f = Fixture::new(label)?;
            let p = f.placement(Device::Cpu, budget).await?;
            let expert = Expert::new(p.builder(DType::F32)?.pp("expert"), 10).await?;
            let loader = loader(&p, 16, 4).await?;
            p.resolve(Some(&PlacementProfile {
                weight_blocks: block_bytes.map(|bytes: u64| clumsy_nn::WeightBlocks::Fixed(bytes.try_into().unwrap())),
                ..profile(64)
            }))?;
            let weight = expert.layers[0].weight();
            let mut request = Box::pin(loader.acquire(weight));
            poll_pending(request.as_mut());
            drop(request);
            wait_for_io(|| Ok(loader.stats()?.staging_in_use == [0])).await?;
            assert_eq!(p.stats()?.cache.reserved_bytes, [0]);
            assert_eq!(loader.stats()?.pending_replicas, 0);
            assert_eq!(loader.stats()?.staging_in_use, [0]);
            assert!(p.stats()?.failure.is_none());
            assert!(p.cache_entries()?.iter().all(|e| e.state == ResidencyState::Absent));
            let mut forgotten = Box::pin(loader.acquire(weight));
            poll_pending(forgotten.as_mut());
            std::mem::forget(forgotten);
            assert_eq!(p.stats()?.cache.reserved_bytes, [budget]);
            assert_eq!(loader.stats()?.pending_replicas, pending);
            assert!((1..=slots).contains(&loader.stats()?.staging_in_use[0]));
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires io_uring host"]
fn cancelling_exclusive_load_leaves_the_entire_group_retryable() -> Result<()> {
    run_native(async {
        let f = Fixture::new("cancel-exclusive")?;
        let p = f.placement(Device::Cpu, 240).await?;
        let expert = Expert::new(p.builder(DType::F32)?.pp("expert"), 10).await?;
        p.resolve(None)?;
        let weight = expert.layers[0].weight();
        let mut request = Box::pin(weight.acquire());
        poll_pending(request.as_mut());
        drop(request);
        assert_eq!(p.stats()?.cache.reserved_bytes, [0]);
        assert!(p.cache_entries()?.iter().all(|e| e.state == ResidencyState::Absent));
        weight.acquire().await?.finish().await?;
        assert_eq!(p.stats()?.cache.allocated_bytes, [240]);
        Ok(())
    })
}

#[test]
#[ignore = "requires io_uring host"]
fn direct_load_returns_interleaved_leases_on_success_or_cancellation() -> Result<()> {
    run_native(async {
        let f = Fixture::new("interleaved-release")?;
        let p = f.placement(Device::Cpu, 48).await?;
        let vb = p.builder(DType::F32)?;
        let first = linear(2, 2, vb.pp("other.layer0")).await?;
        let second = linear(2, 2, vb.pp("expert.layer0")).await?;
        p.resolve(Some(&profile(64)))?;
        for cancel in [true, false] {
            let held = first.weight().acquire().await?;
            let nested = first.weight().acquire().await?;
            let mut request = Box::pin(second.weight().acquire());
            poll_pending(request.as_mut());
            drop(held);
            nested.finish().await?;
            if cancel {
                drop(request);
            } else {
                request.await?.finish().await?;
            }
            assert_eq!(p.stats()?.active_leases, 0);
            p.trim_evictable().await?;
            assert_eq!(p.stats()?.cache.allocated_bytes, [0]);
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires io_uring host"]
fn truncated_sources_fail_all_waiters_without_publication() -> Result<()> {
    run_native(async {
        let f = Fixture::new("truncated-waiters")?;
        let p = f.placement(Device::Cpu, 240).await?;
        let expert = Expert::new(p.builder(DType::F32)?.pp("expert"), 10).await?;
        let loader = loader(&p, 16, 4).await?;
        p.resolve(Some(&profile(64)))?;
        let mut a = Box::pin(loader.acquire(expert.layers[0].weight()));
        let mut b = Box::pin(loader.acquire(expert.layers[0].weight()));
        poll_pending(a.as_mut());
        poll_pending(b.as_mut());
        fs::OpenOptions::new()
            .write(true)
            .open(f.root.join("part0.safetensors"))?
            .set_len(8)?;
        assert!((a).await.is_err());
        assert!((b).await.is_err());
        assert_eq!(p.stats()?.resident_weight_bytes["compute"], 0);
        assert_eq!(p.stats()?.active_leases, 0);
        assert!(p.stats()?.failure.is_some());
        assert!((loader.forward_single(&expert, &input()?)).await.is_err());
        Ok(())
    })
}

#[test]
#[ignore = "requires io_uring host"]
fn different_groups_share_one_canonical_weight_and_private_members() -> Result<()> {
    run_native(async {
        let f = Fixture::new("shared-groups")?;
        let p = f.placement(Device::Cpu, 32).await?;
        let vb = p.builder(DType::F32)?;
        let a = linear(2, 2, vb.pp("expert.layer0")).await?;
        let b = linear(
            2,
            2,
            vb.pp("other.layer0")
                .with_bindings(&BTreeMap::from([("weight".into(), "expert.layer0.weight".into())]))?,
        )
        .await?;
        let loader = loader(&p, 16, 3).await?;
        p.resolve(Some(&profile(48)))?;
        let mut x = Box::pin(loader.acquire(a.weight()));
        let mut y = Box::pin(loader.acquire(b.weight()));
        poll_pending(x.as_mut());
        poll_pending(y.as_mut());
        assert_eq!(loader.stats()?.shared_loads, 1);
        assert_eq!(p.stats()?.cache.reserved_bytes, [32]);
        let x = (x).await?;
        let y = (y).await?;
        assert!(x.shares_storage(&y));
        assert_eq!(p.stats()?.source.payload_bytes, 32);
        (x.finish()).await?;
        assert!(y.as_slice::<f32>().is_ok());
        (y.finish()).await?;
        Ok(())
    })
}

#[test]
fn unsupported_setup_and_whole_group_budgets_fail_before_payload() -> Result<()> {
    run(async {
        let f = Fixture::new("preflight")?;
        let mut partial = profile(64);
        partial.host_cache_bytes = 1;
        for loader_first in [false, true] {
            let p = f.placement(Device::Cpu, 32).await?;
            let _ = linear(2, 2, p.builder(DType::F32)?.pp("other.layer0")).await?;
            if loader_first {
                loader(&p, 16, 2).await?;
                assert!(p.resolve(Some(&partial)).is_err());
            } else {
                // One byte is a valid LRU ceiling, not a complete retained source.
                p.resolve(Some(&partial))?;
                assert!(loader(&p, 16, 2).await.is_err());
                assert!(p.loading_stats()?.is_none());
            }
            assert_eq!(p.stats()?.source.payload_bytes, 0);
        }
        let p = f.placement(Device::Cpu, 240).await?;
        let _ = Expert::new(p.builder(DType::F32)?.pp("expert"), 10).await?;
        assert!(
            (WeightLoader::new(
                p.clone(),
                LoadOptions {
                    slot_bytes: 0,
                    slots_per_owner: 4
                }
            ))
            .await
            .is_err()
        );
        let loader = (WeightLoader::new(
            p.clone(),
            LoadOptions {
                slot_bytes: 16,
                slots_per_owner: 4,
            },
        ))
        .await?;
        assert!(
            (WeightLoader::new(
                p.clone(),
                LoadOptions {
                    slot_bytes: 16,
                    slots_per_owner: 4
                }
            ))
            .await
            .is_err()
        );
        assert!(p.resolve(Some(&profile(63))).is_err());
        assert_eq!(p.stats()?.source.payload_bytes, 0);
        p.resolve(Some(&profile(64)))?;
        assert_eq!(loader.stats()?.staging_bytes, [0]);
        let small = f.placement(Device::Cpu, 239).await?;
        let _ = Expert::new(small.builder(DType::F32)?.pp("expert"), 10).await?;
        assert!(small.resolve(Some(&profile(64))).is_err());
        assert_eq!(small.stats()?.source.payload_bytes, 0);
        let source = SourceArchive::open(&f.root).await?.with_io_options(IoOptions {
            provider: IoProvider::Portable,
            policy: IoPolicy::Staged,
        })?;
        let other = Placement::new(source, vec![PlacementOwner::new("compute", Device::Cpu, 32)])?;
        let layer = linear(2, 2, other.builder(DType::F32)?.pp("other.layer0")).await?;
        let mut host = profile(64);
        host.host_cache_bytes = 64;
        other.resolve(Some(&host))?;
        let retained = (WeightLoader::new(
            other.clone(),
            LoadOptions {
                slot_bytes: 16,
                slots_per_owner: 4,
            },
        ))
        .await?;
        (retained.materialize_host()).await?;
        assert_eq!(
            (retained.forward_single(&layer, &input()?)).await?.as_slice::<f32>()?,
            [3., 4.]
        );
        assert_eq!(other.stats()?.cache.host_bytes, 24);
        let reads = other.stats()?.source;
        assert_eq!(reads.last_requested_policy, Some("staged"));
        assert_eq!(reads.last_reason, None);
        assert_eq!(retained.stats()?.staging_bytes, [0]);
        Ok(())
    })
}

#[test]
#[ignore = "requires io_uring host"]
fn cancelling_queued_reads_releases_destinations_and_allows_retry() -> Result<()> {
    run_native(async {
        let f = Fixture::new("queued-cancel")?;
        let p = f.placement(Device::Cpu, 240).await?;
        let expert = Expert::new(p.builder(DType::F32)?.pp("expert"), 10).await?;
        let loader = (WeightLoader::new(
            p.clone(),
            LoadOptions {
                slot_bytes: 16,
                slots_per_owner: 4,
            },
        ))
        .await?;
        p.resolve(Some(&profile(64)))?;
        let mut request = Box::pin(loader.acquire(expert.layers[0].weight()));
        poll_pending(request.as_mut());
        assert_eq!(clumsy_runtime::spawn(async { 31 }).await?, 31);
        drop(request);
        wait_for_io(|| Ok(loader.stats()?.staging_in_use == [0])).await?;
        assert_eq!(p.stats()?.cache.reserved_bytes, [0]);
        assert_eq!(loader.stats()?.staging_in_use, [0]);
        assert!(p.stats()?.failure.is_none());
        assert_eq!(
            (loader.forward_single(&expert, &input()?)).await?.as_slice::<f32>()?,
            [165., 220.]
        );
        Ok(())
    })
}

#[test]
fn shared_file_keys_survive_path_replacement_and_detect_source_truncation() -> Result<()> {
    run(async {
        let f = Fixture::new("descriptor")?;
        let p = f.placement(Device::Cpu, 240).await?;
        let expert = Expert::new(p.builder(DType::F32)?.pp("expert"), 10).await?;
        for i in 0..2 {
            fs::rename(
                f.root.join(format!("part{i}.safetensors")),
                f.root.join(format!("retained{i}.safetensors")),
            )?;
            fs::write(f.root.join(format!("part{i}.safetensors")), b"not the opened archive")?;
        }
        let loader = (WeightLoader::new(
            p.clone(),
            LoadOptions {
                slot_bytes: 16,
                slots_per_owner: 4,
            },
        ))
        .await?;
        p.resolve(Some(&profile(64)))?;
        assert_eq!(
            (loader.forward_single(&expert, &input()?)).await?.as_slice::<f32>()?,
            [165., 220.]
        );
        p.trim_evictable().await?;
        fs::OpenOptions::new()
            .write(true)
            .open(f.root.join("retained0.safetensors"))?
            .set_len(8)?;
        assert!((loader.forward_single(&expert, &input()?)).await.is_err());
        assert_eq!(p.stats()?.resident_weight_bytes["compute"], 0);
        Ok(())
    })
}

async fn encoded_contract(device: Device, label: &str, copy_stream: bool) -> Result<()> {
    let f = Fixture::new(label)?;
    let path = f.root.join("encoded.safetensors");
    let store = VarStore::new();
    let blocks = [1, 1, 127, 127, -1, -1].map(|code| clumsy_compute::encoding::Q8_0 {
        scale: clumsy_tensor::F16::from_f32(1.125),
        codes: [code; 32],
    });
    let parent = clumsy_tensor::quantized::from_blocks(&blocks, &Device::Cpu)
        .await?
        .reshape(&[3, 2, 32])?
        .with_dequant_dtype(DType::BF16)?;
    let bytes = clumsy_tensor::quantized::encoded_bytes(&parent).await?;
    store.insert_quantized_parameter("experts", parent)?;
    store.save(&path).await?;
    let p = Placement::with_state(
        SourceArchive::open(&path).await?,
        store.info(),
        store.aliases(),
        vec![PlacementOwner::new("compute", device, 68)],
    )?;
    p.declare_leading_region("expert.weight", &store.info()[0], 1..2, &[2, 32])?;
    let layer = linear_b(32, 2, false, p.builder(DType::BF16)?.pp("expert")).await?;
    let loader = (WeightLoader::new(
        p.clone(),
        LoadOptions {
            slot_bytes: 34,
            slots_per_owner: 1,
        },
    ))
    .await?;
    if copy_stream {
        loader.enable_copy_stream()?;
    }
    p.resolve(Some(&profile(34)))?;
    #[cfg(feature = "ggml")]
    {
        let output = loader
            .forward_single(&layer, &Tensor::from_slice(&[1f32; 32], &[1, 32])?)
            .await?;
        assert_eq!(output.to_device(&Device::Cpu).await?.as_slice::<f32>()?, [4576., 4576.]);
    }
    let weight = (loader.acquire(layer.weight())).await?;
    assert_eq!(weight.dtype(), DType::BF16);
    assert_eq!(weight.storage().num_bytes(), 68);
    assert_eq!(clumsy_tensor::quantized::encoded_bytes(&weight).await?, bytes[68..136]);
    assert!(weight.quantization().is_some());
    (weight.finish()).await?;
    assert_eq!(p.stats()?.source.payload_bytes, 68);
    assert_eq!(p.stats()?.source.requests, 2);
    assert_eq!(loader.stats()?.staging_bytes, [34]);
    assert!(p.stats()?.cache.peak_allocated_bytes[0] <= 68);
    println!("ASYNC_Q8_PASS {label}: two complete 34-byte chunks, one selected 68-byte expert, BF16 decode policy");
    Ok(())
}
#[test]
fn cpu_q8_expert_uses_only_selected_block_aligned_chunks() -> Result<()> {
    run(async { encoded_contract(Device::Cpu, "q8-cpu", false).await })
}
#[cfg(all(feature = "cuda", feature = "hip"))]
#[test]
#[ignore = "requires current CUDA/HIP Q8 and data images"]
fn native_q8_expert_preserves_decode_policy() -> Result<()> {
    run(async {
        encoded_contract(Device::cuda(0)?, "q8-cuda", false).await?;
        encoded_contract(Device::hip(0)?, "q8-hip", false).await
    })
}

#[test]
#[ignore = "requires io_uring host"]
fn copy_stream_selection_keeps_cpu_loading_ordinary() -> Result<()> {
    run_native(async { model_contract(Device::Cpu, "copy-cpu", true).await })
}
#[cfg(all(feature = "cuda", feature = "hip"))]
#[test]
#[ignore = "requires io_uring host and CUDA/HIP; explicit copy streams, ordinary allocation policy"]
fn dedicated_uploads_preserve_group_reuse_and_q8() -> Result<()> {
    run_native(async {
        model_contract(Device::cuda(0)?, "copy-cuda", true).await?;
        model_contract(Device::hip(0)?, "copy-hip", true).await?;
        encoded_contract(Device::cuda(0)?, "copy-q8-cuda", true).await?;
        encoded_contract(Device::hip(0)?, "copy-q8-hip", true).await
    })
}

#[test]
fn invalid_second_q8_chunk_never_publishes_a_tensor() -> Result<()> {
    run(async { invalid_q8(Device::Cpu, "q8-invalid", false).await })
}
async fn invalid_q8(device: Device, label: &str, copy_stream: bool) -> Result<()> {
    let f = Fixture::new(label)?;
    let path = f.root.join("bad-encoded.safetensors");
    let store = VarStore::new();
    let block = clumsy_compute::encoding::Q8_0 {
        scale: clumsy_tensor::F16::from_f32(0.5),
        codes: [3; 32],
    };
    store.insert_quantized_parameter(
        "expert.weight",
        clumsy_tensor::quantized::from_blocks(&[block; 2], &Device::Cpu)
            .await?
            .reshape(&[2, 32])?,
    )?;
    store.save(&path).await?;
    let archive = SourceArchive::open(&path).await?;
    let start = archive.range("expert.weight")?.offset() as usize;
    drop(archive);
    let mut bytes = fs::read(&path)?;
    bytes[start + 34..start + 36].copy_from_slice(&0x7c00u16.to_le_bytes()); // +∞ scale in record two
    fs::write(&path, bytes)?;
    let p = Placement::with_state(
        SourceArchive::open(&path).await?,
        store.info(),
        store.aliases(),
        vec![PlacementOwner::new("compute", device, 68)],
    )?;
    let layer = linear_b(32, 2, false, p.builder(DType::F32)?.pp("expert")).await?;
    let loader = (WeightLoader::new(
        p.clone(),
        LoadOptions {
            slot_bytes: 34,
            slots_per_owner: 1,
        },
    ))
    .await?;
    if copy_stream {
        loader.enable_copy_stream()?;
    }
    p.resolve(Some(&profile(34)))?;
    assert!((loader.acquire(layer.weight())).await.is_err());
    assert_eq!(p.stats()?.source.payload_bytes, 68);
    assert_eq!(p.stats()?.resident_weight_bytes["compute"], 0);
    assert!(p.stats()?.failure.is_some());
    assert_eq!(p.stats()?.cache.reserved_bytes, [0]);
    assert_eq!(loader.stats()?.staging_in_use, [0]);
    Ok(())
}

#[cfg(all(feature = "cuda", feature = "hip"))]
#[test]
#[ignore = "rejects bad file representation after one completed upload; no native fault"]
fn invalid_representation_after_copy_stream_upload_does_not_recycle_partial_weight() -> Result<()> {
    run(async {
        invalid_q8(Device::cuda(0)?, "copy-invalid-cuda", true).await?;
        invalid_q8(Device::hip(0)?, "copy-invalid-hip", true).await
    })
}

async fn empty_contract(device: Device, label: &str, copy_stream: bool) -> Result<()> {
    let f = Fixture::new(label)?;
    let path = f.root.join("empty.safetensors");
    let store = VarStore::new();
    store.insert_parameter("empty.weight", TensorMut::from_slice(&[] as &[f32], &[0, 2])?)?;
    store.save(&path).await?;
    let p = Placement::new(
        SourceArchive::open(path).await?,
        vec![PlacementOwner::new("compute", device, 0)],
    )?;
    let layer = linear_b(2, 0, false, p.builder(DType::F32)?.pp("empty")).await?;
    let loader = (WeightLoader::new(
        p.clone(),
        LoadOptions {
            slot_bytes: 1,
            slots_per_owner: 1,
        },
    ))
    .await?;
    if copy_stream {
        loader.enable_copy_stream()?;
    }
    p.resolve(Some(&profile(0)))?;
    let output = (loader.forward_single(&layer, &input()?)).await?;
    assert_eq!(output.numel(), 0);
    assert_eq!(p.stats()?.source.payload_bytes, 0);
    assert_eq!(loader.stats()?.staging_bytes, [0]);
    assert_eq!(loader.stats()?.copy_streams, [false]);
    Ok(())
}
#[test]
fn cpu_zero_sized_weight_needs_no_io_or_staging() -> Result<()> {
    run(async {
        empty_contract(Device::Cpu, "empty-cpu", false).await?;
        empty_contract(Device::Cpu, "copy-empty-cpu", true).await
    })
}
#[cfg(all(feature = "cuda", feature = "hip"))]
#[test]
#[ignore = "requires CUDA/HIP but no kernel images"]
fn native_zero_sized_weights_work_without_kernel_images() -> Result<()> {
    run(async {
        empty_contract(Device::cuda(0)?, "empty-cuda", false).await?;
        empty_contract(Device::hip(0)?, "empty-hip", false).await?;
        empty_contract(Device::cuda_with_images(0, Vec::new())?, "copy-empty-cuda", true).await?;
        empty_contract(Device::hip_with_images(0, Vec::new())?, "copy-empty-hip", true).await
    })
}

#[cfg(all(feature = "cuda", feature = "hip"))]
#[test]
#[ignore = "requires io_uring host and CUDA/HIP, preserving independent execution-owner allocations"]
fn canonical_sources_do_not_share_replicas_between_execution_owners() -> Result<()> {
    run_native(async {
        for (label, second) in [("two-cuda", Device::cuda(0)?), ("cuda-hip", Device::hip(0)?)] {
            let f = Fixture::new(label)?;
            let p = Placement::new(
                SourceArchive::open(&f.root).await?,
                vec![
                    PlacementOwner::new("first", Device::cuda(0)?, 24),
                    PlacementOwner::new("second", second, 24),
                ],
            )?;
            let vb = p.builder(DType::F32)?;
            let a = linear(2, 2, vb.pp("expert.layer0")).await?;
            let bindings = BTreeMap::from([
                ("weight".into(), "expert.layer0.weight".into()),
                ("bias".into(), "expert.layer0.bias".into()),
            ]);
            let b = linear(2, 2, vb.pp("other.layer0").with_bindings(&bindings)?).await?;
            let loader = loader(&p, 16, 2).await?;
            let mut map = profile(64);
            map.rules.push(PlacementRule {
                select: PlacementSelector::Group("other.layer0".into()),
                compute: "second".into(),
                residency: Residency::Streamed,
            });
            p.resolve(Some(&map))?;
            let mut first = Box::pin(loader.acquire(a.weight()));
            let mut second = Box::pin(loader.acquire(b.weight()));
            poll_pending(first.as_mut());
            poll_pending(second.as_mut());
            assert_eq!(p.stats()?.cache.reserved_bytes, [24, 24]);
            assert_eq!(loader.stats()?.shared_loads, 0);
            let first = (first).await?;
            let second = (second).await?;
            assert!(!first.shares_storage(&second));
            assert!(!first.device().same_device(&second.device()));
            assert_eq!(
                to_le_bytes(&first.to_device(&Device::Cpu).await?).await?,
                to_le_bytes(&second.to_device(&Device::Cpu).await?).await?
            );
            (first.finish()).await?;
            (second.finish()).await?;
            assert_eq!(p.stats()?.source.payload_bytes, 48);
            assert_eq!(loader.stats()?.staging_bytes, [32, 32]);
            assert_eq!(p.stats()?.cache.peak_allocated_bytes, [24, 24]);
        }
        Ok(())
    })
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "bounded 48-MiB source; requires CLUMSY_COMPLETION_CUDA_IMAGE for overlap tracing"]
fn cuda_rolling_large_sources_overlap_fixture() -> Result<()> {
    run(async {
        let device = clumsy_tensor::CudaDevice::new(0)?;
        let stream = device.stream().clone();
        let module = unsafe {
            clumsy_gpu_driver::Module::load(
                stream.context(),
                fs::read(std::env::var("CLUMSY_COMPLETION_CUDA_IMAGE")?)?,
            )?
        };
        let mut work = unsafe { stream.alloc::<u32>(1)? };
        let f = Fixture::new("rolling-overlap")?;
        let path = f.root.join("large.safetensors");
        let bytes = 16 << 20;
        {
            let values = vec![13u8; bytes];
            let views = (0..3)
                .map(|i| {
                    Ok((
                        format!("layer{i}.weight"),
                        safetensors::tensor::TensorView::new(safetensors::Dtype::U8, vec![bytes], &values)?,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            fs::write(&path, safetensors::serialize(views, None)?)?;
        }
        for retained in [true, false] {
            let p = Placement::new(
                SourceArchive::open(&path).await?,
                vec![PlacementOwner::new(
                    "compute",
                    Device::Cuda(device.clone()),
                    (2 * bytes) as u64,
                )],
            )?;
            let vb = p.builder(DType::U8)?;
            let mut groups = Vec::new();
            let mut weights = Vec::new();
            for i in 0..3 {
                let (group, weight) = vb
                    .pp(format!("layer{i}"))
                    .with_group("decoder_layer", async |v| {
                        Ok((
                            v.execution_group()?.unwrap(),
                            v.get_weight(&[bytes], "weight", Default::default()).await?,
                        ))
                    })
                    .await?;
                groups.push(group);
                weights.push(weight);
            }
            let loader = (WeightLoader::new(
                p.clone(),
                LoadOptions {
                    slot_bytes: 1 << 20,
                    slots_per_owner: 2,
                },
            ))
            .await?;
            loader.enable_copy_stream()?;
            let mut profile = rolling_profile();
            profile.host_cache_bytes = if retained { (3 * bytes) as u64 } else { 0 };
            profile.pin_host_cache = retained;
            let plan = p.resolve_rolling(&profile, &groups, 2, &[1])?;
            (loader.materialize_host()).await?;
            (plan.run(input()?, false, async |index, input| {
                let weight = weights[index].acquire().await?;
                cuda_busy(&stream, &module, &mut work)?;
                weight.finish().await?;
                Ok(input)
            }))
            .await?;
            let weight = (weights[2].acquire()).await?;
            assert!(to_le_bytes(&weight).await?.iter().all(|&v| v == 13));
            (weight.finish()).await?;
            assert_eq!(p.stats()?.active_leases, 0);
            assert!(p.stats()?.cache.peak_allocated_bytes[0] <= (2 * bytes) as u64);
            assert_eq!(p.stats()?.source.payload_bytes, (3 * bytes) as u64);
            assert_eq!(p.stats()?.cache.host_bytes, profile.host_cache_bytes);
            assert_eq!(loader.stats()?.staging_bytes, [if retained { 0 } else { 2 << 20 }]);
        }
        Ok(())
    })
}
#[cfg(any(feature = "cuda", feature = "hip"))]
async fn prefetch_with_completion_policy(device: Device, label: &str) -> Result<()> {
    let fixture = Fixture::new(label)?;
    let placement = fixture.placement(device, 24).await?;
    let layer = linear(2, 2, placement.builder(DType::F32)?.pp("other.layer0")).await?;
    let loader = loader(&placement, 16, 2).await?;
    loader.enable_copy_stream()?;
    placement.resolve(Some(&profile(32)))?;
    for _ in 0..2 {
        let prepared = loader.prepare(layer.execution_group().unwrap()).await?;
        let weight = loader.acquire(layer.weight()).await?;
        assert_eq!(
            to_le_bytes(&weight).await?,
            [1f32, 0., 0., 1.].map(f32::to_le_bytes).as_flattened()
        );
        weight.finish().await?;
        prepared.finish().await?;
        let stats = loader.stats()?;
        assert_eq!(stats.staging_bytes, [32]);
        assert_eq!(stats.staging_in_use, [0]);
        assert_eq!(stats.pending_replicas, 0);
        assert_eq!(stats.copy_streams, [true]);
        assert_eq!(placement.stats()?.active_leases, 0);
        assert!(placement.stats()?.cache.peak_allocated_bytes[0] <= 24);
        placement.trim_evictable().await?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA device; file loading and DMA only, no kernel images"]
fn cuda_prefetch_keeps_one_api_for_both_completion_modes() -> Result<()> {
    run(async {
        let devices = [
            Device::cuda_with_options(0, DeviceOptions::default())?,
            Device::cuda_with_options(
                0,
                DeviceOptions {
                    completion: CompletionMode::Blocking,
                },
            )?,
        ];
        for (device, label) in devices
            .iter()
            .zip(["prefetch-cuda-cooperative", "prefetch-cuda-blocking"])
        {
            prefetch_with_completion_policy(device.clone(), label).await?;
            assert_eq!(devices[0].completion_mode(), Some(CompletionMode::Cooperative));
            assert_eq!(devices[1].completion_mode(), Some(CompletionMode::Blocking));
        }
        Ok(())
    })
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires HIP device; file loading and DMA only, no kernel images"]
fn hip_prefetch_keeps_one_api_for_both_completion_modes() -> Result<()> {
    run(async {
        let devices = [
            Device::hip_with_options(0, DeviceOptions::default())?,
            Device::hip_with_options(
                0,
                DeviceOptions {
                    completion: CompletionMode::Blocking,
                },
            )?,
        ];
        for (device, label) in devices
            .iter()
            .zip(["prefetch-hip-cooperative", "prefetch-hip-blocking"])
        {
            prefetch_with_completion_policy(device.clone(), label).await?;
            assert_eq!(devices[0].completion_mode(), Some(CompletionMode::Cooperative));
            assert_eq!(devices[1].completion_mode(), Some(CompletionMode::Blocking));
        }
        Ok(())
    })
}

#[cfg(any(feature = "cuda", feature = "hip"))]
type BusyLaunch<B> = fn(
    &Rc<clumsy_gpu_driver::Stream<B>>,
    &clumsy_gpu_driver::Module<B>,
    &mut clumsy_gpu_driver::Buffer<B, u32>,
) -> Result<()>;
#[cfg(any(feature = "cuda", feature = "hip"))]
async fn cancel_submitted_upload<B: clumsy_gpu_driver::GpuBackend>(
    device: Device,
    stream: Rc<clumsy_gpu_driver::Stream<B>>,
    image: &str,
    launch: BusyLaunch<B>,
    label: &str,
) -> Result<()> {
    let module = unsafe { clumsy_gpu_driver::Module::<B>::load(stream.context(), fs::read(image)?)? };
    let mut work = unsafe { stream.alloc::<u32>(1)? };
    let f = Fixture::new(label)?;
    let p = f.placement(device, 24).await?;
    let layer = linear(2, 2, p.builder(DType::F32)?.pp("other.layer0")).await?;
    let loader = loader(&p, 16, 2).await?;
    p.resolve(Some(&profile(32)))?;
    let mut request = Box::pin(loader.acquire(layer.weight()));
    poll_pending(request.as_mut());
    // Allocation/registration are finished before placing delayed work ahead of
    // uploads. The tested allocator is not asked to provide asynchronous allocation.
    launch(&stream, &module, &mut work)?;
    let before_copy = stream.record_event()?;
    (async {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while p.stats().unwrap().source.payload_bytes == 0 {
            poll_fn(|cx| {
                assert!(request.as_mut().poll(cx).is_pending());
                Poll::Ready(())
            })
            .await;
            assert!(std::time::Instant::now() < deadline);
            clumsy_runtime::yield_now().await;
        }
    })
    .await;
    assert!(
        !before_copy.query()?,
        "fixture must cancel while submitted GPU work is still pending"
    );
    drop(request);
    assert!(before_copy.query()?);
    assert_eq!(p.stats()?.cache.reserved_bytes, [0]);
    assert_eq!(p.stats()?.resident_weight_bytes["compute"], 0);
    assert!(p.stats()?.failure.is_none());
    (async {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while loader.stats().unwrap().staging_in_use != [0] {
            assert!(std::time::Instant::now() < deadline);
            clumsy_runtime::yield_now().await;
        }
    })
    .await;
    assert_eq!(
        (loader.forward_single(&layer, &input()?))
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [3., 4.]
    );
    assert!(p.stats()?.cache.peak_allocated_bytes[0] <= 24);
    println!(
        "MODEL_DMA_CANCEL_PASS {label}: cancelled pending upload drained before reservation reuse, exact retry result"
    );
    Ok(())
}
#[cfg(feature = "cuda")]
fn cuda_busy(
    stream: &Rc<clumsy_gpu_driver::Stream<clumsy_gpu_driver::Cuda>>,
    module: &clumsy_gpu_driver::Module<clumsy_gpu_driver::Cuda>,
    out: &mut clumsy_gpu_driver::Buffer<clumsy_gpu_driver::Cuda, u32>,
) -> Result<()> {
    let function = module.function(c"completion_work")?;
    let (mut pointer, _guard) = out.device_ptr_mut(stream)?;
    let mut iterations = 40_000_000u32;
    let mut seed = 7u32;
    let mut args = [
        (&mut pointer as *mut u64).cast(),
        (&mut iterations as *mut u32).cast(),
        (&mut seed as *mut u32).cast(),
    ];
    unsafe {
        clumsy_gpu_driver::cuda::check(stream.context().api().cuLaunchKernel(
            function,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            stream.raw(),
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        ))?;
    }
    Ok(())
}
#[cfg(feature = "hip")]
fn hip_busy(
    stream: &Rc<clumsy_gpu_driver::Stream<clumsy_gpu_driver::Hip>>,
    module: &clumsy_gpu_driver::Module<clumsy_gpu_driver::Hip>,
    out: &mut clumsy_gpu_driver::Buffer<clumsy_gpu_driver::Hip, u32>,
) -> Result<()> {
    let function = module.function(c"completion_work")?;
    let (mut pointer, _guard) = out.device_ptr_mut(stream)?;
    let mut iterations = 40_000_000u32;
    let mut seed = 7u32;
    let mut args = [
        (&mut pointer as *mut u64).cast(),
        (&mut iterations as *mut u32).cast(),
        (&mut seed as *mut u32).cast(),
    ];
    unsafe {
        clumsy_gpu_driver::hip::check(stream.context().api().hipModuleLaunchKernel(
            function,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            stream.raw(),
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        ))?;
    }
    Ok(())
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires io_uring host and explicit existing CUDA completion fixture and model images"]
fn cancellation_after_upload_submission_keeps_device_reservations_safe_cuda() -> Result<()> {
    run_native(async {
        // This fixture cancels pending GPU work, so choose cooperative waits
        // explicitly even when the process default is blocking.
        let cuda = clumsy_tensor::CudaDevice::with_options(0, DeviceOptions::default())?;
        cancel_submitted_upload(
            Device::Cuda(cuda.clone()),
            cuda.stream().clone(),
            &std::env::var("CLUMSY_COMPLETION_CUDA_IMAGE")?,
            cuda_busy,
            "dma-cuda",
        )
        .await
    })
}
#[cfg(feature = "hip")]
#[test]
#[ignore = "requires io_uring host and explicit existing HIP completion fixture and model images"]
fn cancellation_after_upload_submission_keeps_device_reservations_safe_hip() -> Result<()> {
    run_native(async {
        let hip = clumsy_tensor::HipDevice::with_options(0, DeviceOptions::default())?;
        cancel_submitted_upload(
            Device::Hip(hip.clone()),
            hip.stream().clone(),
            &std::env::var("CLUMSY_COMPLETION_HIP_IMAGE")?,
            hip_busy,
            "dma-hip",
        )
        .await
    })
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[test]
#[ignore = "records a driver error only; no native device fault is triggered"]
fn failed_group_completion_retains_failure_and_prevents_eviction() -> Result<()> {
    run(async {
        for (device, label) in [
            #[cfg(feature = "cuda")]
            (Device::cuda(0)?, "completion-cuda"),
            #[cfg(feature = "hip")]
            (Device::hip(0)?, "completion-hip"),
        ] {
            let f = Fixture::new(label)?;
            let record_failure = || {
                let error = clumsy_gpu_driver::Error::Invalid("recorded group completion failure");
                match &device {
                    #[cfg(feature = "cuda")]
                    Device::Cuda(d) => {
                        d.context().record_err::<()>(Err(error));
                    }
                    #[cfg(feature = "hip")]
                    Device::Hip(d) => {
                        d.context().record_err::<()>(Err(error));
                    }
                    _ => unreachable!(),
                }
            };
            for groups in [1, 2] {
                let p = f.placement(device.clone(), 48).await?;
                let layer = linear(2, 2, p.builder(DType::F32)?.pp("other.layer0")).await?;
                let group = ModuleImpl::execution_group(&layer).unwrap();
                let second = linear(2, 2, p.builder(DType::F32)?.pp("expert.layer0")).await?;
                let loader = WeightLoader::new(
                    p.clone(),
                    LoadOptions {
                        slot_bytes: 16,
                        slots_per_owner: 2,
                    },
                )
                .await?;
                p.resolve(Some(&profile(32)))?;
                let result = if groups == 1 {
                    loader
                        .execute(group, &[], async |_| {
                            record_failure();
                            Ok(())
                        })
                        .await
                } else {
                    for layer in [&layer, &second] {
                        loader
                            .prepare(ModuleImpl::execution_group(layer).unwrap())
                            .await?
                            .finish()
                            .await?;
                    }
                    p.execute(&device, async {
                        assert_eq!(p.stats()?.active_leases, groups);
                        record_failure();
                        Ok(())
                    })
                    .await
                };
                assert!(result.is_err());
                assert!(p.stats()?.failure.is_some());
                assert_eq!(p.stats()?.active_leases, groups);
                assert!(p.trim_evictable().await.is_err());
                assert!(loader.acquire(layer.weight()).await.is_err());
            }
            // Drop a failed lease while another direct load holds the store.
            let p = f.placement(device.clone(), 48).await?;
            let vb = p.builder(DType::F32)?;
            let first = linear(2, 2, vb.pp("other.layer0")).await?;
            let second = linear(2, 2, vb.pp("expert.layer0")).await?;
            p.resolve(Some(&profile(64)))?;
            let held = first.weight().acquire().await?;
            let mut request = Box::pin(second.weight().acquire());
            poll_pending(request.as_mut());
            record_failure();
            drop(held);
            assert!(request.await.is_err());
            assert_eq!(p.stats()?.active_leases, 1);
            assert_eq!(p.stats()?.loaded_groups, 1);
            assert!(
                p.stats()?
                    .failure
                    .unwrap()
                    .contains("recorded group completion failure")
            );
        }
        Ok(())
    })
}
