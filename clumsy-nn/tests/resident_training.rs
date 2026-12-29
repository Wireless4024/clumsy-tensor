//! Canonical resident state through real module calls, not cloned reference masters.
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::shape;
#[path = "common/rounded_weight.rs"]
mod rounded_weight;
use clumsy_nn::*;
use std::{
    collections::BTreeMap,
    fs,
    path::PathBuf,
};

struct Fixture {
    root: PathBuf,
    bytes: Vec<u8>,
    state: Vec<StateInfo>,
}
impl Fixture {
    async fn new(label: &str, dtype: DType) -> Result<Self> {
        let root = std::env::temp_dir().join(format!("clumsy-resident-training-{}-{label}", std::process::id()));
        fs::create_dir(&root)?;
        let store = VarStore::new();
        for (name, shape, values) in [
            ("a.weight", vec![3, 2], vec![0.25f64, -0.5, 0.75, 0.5, -0.25, 1.]),
            ("a.bias", vec![3], vec![0.125, -0.25, 0.5]),
            ("b.weight", vec![2, 3], vec![0.5, -0.75, 0.25, 0.125, 0.5, -0.25]),
            ("b.bias", vec![2], vec![0.125, -0.125]),
        ] {
            let value = Tensor::from_slice(&values, &shape)?.to_dtype(dtype).await?;
            store.insert_parameter(name, TensorMut::copy(&value).await?)?;
        }
        store.alias("tied", "a.weight")?;
        let bytes = store.to_safetensors().await?;
        fs::write(root.join("weights.safetensors"), &bytes)?;
        Ok(Self {
            root,
            bytes,
            state: store.info(),
        })
    }
    async fn placement(&self, a: &Device, b: &Device, residency: Residency) -> Result<(Placement, Linear, Linear)> {
        let size = self
            .state
            .iter()
            .map(|s| s.shape.iter().product::<usize>() * s.dtype.size_in_bytes())
            .sum::<usize>() as u64;
        let mut owners = vec![PlacementOwner::new("first", a.clone(), size)];
        if !a.same_device(b) {
            owners.push(PlacementOwner::new("second", b.clone(), size));
        }
        let p = Placement::with_state(
            SourceArchive::open(self.root.join("weights.safetensors")).await?,
            self.state.clone(),
            BTreeMap::from([("tied".into(), "a.weight".into())]),
            owners,
        )?;
        let vb = p.builder(self.state[0].dtype)?;
        let first = linear(2, 3, vb.pp("a")).await?;
        let second = linear(3, 2, vb.pp("b")).await?;
        let mut profile = PlacementProfile {
            default_residency: residency,
            ..Default::default()
        };
        if !a.same_device(b) {
            profile.rules.push(PlacementRule {
                select: PlacementSelector::Group("b".into()),
                compute: "second".into(),
                residency,
            });
        }
        p.resolve(Some(&profile))?;
        Ok((p, first, second))
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}
async fn host(value: &Tensor) -> Result<Vec<f64>> {
    Ok(value
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F64)
        .await?
        .contiguous()
        .await?
        .as_slice::<f64>()?
        .to_vec())
}
async fn close(a: &Tensor, b: &Tensor) -> Result<()> {
    assert_eq!(a.dtype(), b.dtype());
    assert!(a.layout().dims().eq(b.layout().dims()));
    for (a, b) in host(a).await?.into_iter().zip(host(b).await?) {
        assert!((a - b).abs() <= 2e-5 * (1. + b.abs()), "{a} differs from {b}");
    }
    Ok(())
}
async fn forward(a: &Linear, b: &Linear, x: &Tensor) -> Result<Tensor> {
    let y = b
        .forward_single_t(
            &a.forward_single_t(&shape::gather_rows(x, &[2, 0, 2]).await?, true)
                .await?
                .sqr()
                .await?,
            true,
        )
        .await?;
    shape::cat(&[&y.narrow(1, 1, 1)?, &y.narrow(1, 0, 1)?], 1).await
}
async fn exercise(a_owner: &Device, b_owner: &Device, input_owner: &Device, label: &str) -> Result<()> {
    clumsy_tensor::transfer::set_auto_transfer(false);
    for dtype in [DType::F32, DType::F64] {
        let f = Fixture::new(&format!("{label}-{dtype:?}"), dtype).await?;
        let (placement, a, b) = f.placement(a_owner, b_owner, Residency::Resident).await?;
        let transformed = a.weight().reshape(&[3, 2])?.reshape(&[2, 3])?.permute(&[1, 0])?;
        assert_eq!(placement.stats()?.source.payload_bytes, 0);
        let state = placement.materialize_training().await?;
        let again = placement.materialize_training().await?;
        assert_eq!(state.get("a.weight")?.id(), again.get("a.weight")?.id());
        assert_eq!(state.get("tied")?.id(), state.get("a.weight")?.id());
        assert_eq!(state.parameters().len(), 4);
        assert_eq!(state.residency_groups()?, placement.groups()?);
        let bytes = placement.report()?.weight_bytes.values().sum::<u64>();
        assert_eq!(placement.stats()?.source.payload_bytes, bytes);
        let w = a.weight().acquire().await?;
        assert_eq!(w.id(), state.get("a.weight")?.id());
        w.finish().await?;
        let view = transformed.acquire().await?;
        let weights = Tensor::from_slice_on(&[1f64, 2., 3., 4., 5., 6.], &[3, 2], a_owner)
            .await?
            .to_dtype(dtype)
            .await?;
        let loss = view.mul(&weights).await?.sum(.., false).await?;
        view.finish().await?;
        assert_eq!(
            host(
                backward(&loss, None, BackwardMode::Detached)
                    .await?
                    .get(&state.get("a.weight")?)?
                    .unwrap()
            )
            .await?,
            [1., 3., 5., 2., 4., 6.]
        );
        drop(loss);

        let reference = VarStore::from_safetensors(&f.bytes, Device::Cpu, LoadMode::Training).await?;
        let vb = VarBuilder::from_store(reference.clone(), dtype, Device::Cpu);
        let ar = linear(2, 3, vb.pp("a")).await?;
        let br = linear(3, 2, vb.pp("b")).await?;
        let raw = Tensor::from_slice(&[0.25f64, -0.5, 0.75, 0.125, 0.5, -0.25], &[3, 2])?
            .to_dtype(dtype)
            .await?;
        let x = raw.to_device(input_owner).await?.with_grad()?;
        let xr = raw.with_grad()?;
        let y = forward(&a, &b, &x).await?;
        let yr = forward(&ar, &br, &xr).await?;
        close(&y, &yr).await?;
        let erased = DynModule::new(a.clone());
        close(
            &erased.forward_single_t(&x, true).await?[0],
            &ar.forward_single_t(&xr, true).await?,
        )
        .await?;
        drop(erased);
        let seed = Tensor::from_slice(&[1f64, -2., 3., 0.5, -0.25, 2.], &[3, 2])?
            .to_dtype(dtype)
            .await?;
        let gradients = backward(&y, Some(&seed.to_device(b_owner).await?), BackwardMode::Detached).await?;
        let expected = backward(&yr, Some(&seed), BackwardMode::Detached).await?;
        close(gradients.get(&x)?.unwrap(), expected.get(&xr)?.unwrap()).await?;
        assert!(gradients.get(&x)?.unwrap().device().same_device(&input_owner.as_ref()));
        for info in state.info() {
            let value = state.get(&info.name)?;
            let r = reference.get(&info.name)?;
            let gradient = gradients.get(&value)?.expect("original parameter gradient");
            assert!(gradient.device().same_device(&value.device()));
            close(gradient, expected.get(&r)?.unwrap()).await?;
        }
        drop(y);
        drop(yr);
        drop(gradients);
        drop(expected);
        let before = host(&state.get("a.weight")?).await?;
        let updated = Tensor::from_slice_on(&[0.125f64; 6], &[3, 2], a_owner)
            .await?
            .to_dtype(dtype)
            .await?;
        state.set("tied", &updated).await?;
        reference
            .set("tied", &updated.detach().to_device(&Device::Cpu).await?)
            .await?;
        assert_ne!(host(&state.get("a.weight")?).await?, before);
        close(&forward(&a, &b, &x).await?, &forward(&ar, &br, &xr).await?).await?;
        let checkpoint = state.to_safetensors().await?;
        let restored = VarStore::from_safetensors(&checkpoint, Device::Cpu, LoadMode::Training).await?;
        assert_eq!(host(&restored.get("a.weight")?).await?, host(&updated).await?);
        assert_eq!(restored.aliases(), state.aliases());
        let output = f.root.join("stale-export");
        assert!(
            placement
                .export(
                    &output,
                    ExportRequest::Shards {
                        options: ExportOptions::default(),
                        metadata: &Default::default()
                    }
                )
                .await
                .is_err()
        );
        assert!(!output.exists());
        placement.trim_evictable().await?;
        assert_eq!(placement.stats()?.resident_weight_bytes.values().sum::<u64>(), bytes);
        assert_eq!(placement.stats()?.source.payload_bytes, bytes);
        assert_eq!(placement.stats()?.active_leases, 0);
        assert_eq!(placement.stats()?.cache.evictions, 0);
        let input = x.detach().with_grad()?;
        let parameter = state.get("b.weight")?;
        let loss = forward(&a, &b, &input).await?.sum(.., false).await?;
        drop(a);
        drop(b);
        drop(transformed);
        drop(state);
        drop(again);
        drop(placement);
        assert!(
            backward(&loss, None, BackwardMode::Detached)
                .await?
                .get(&parameter)?
                .is_some()
        );
        drop(loss);
        assert!(parameter.is_storage_unique());
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_resident_training() -> Result<()> {
    exercise(&Device::Cpu, &Device::Cpu, &Device::Cpu, "cpu").await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA numerical images"]
async fn cuda_resident_training() -> Result<()> {
    let d = Device::cuda(0)?;
    exercise(&d, &d, &Device::Cpu, "cuda").await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP numerical images"]
async fn hip_resident_training() -> Result<()> {
    let d = clumsy_tensor::DeviceSelector::Hip(0).open_with_env_images()?;
    exercise(&d, &d, &Device::Cpu, "hip").await
}
#[cfg(all(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires CPU/CUDA/HIP numerical images"]
async fn mixed_owner_resident_training() -> Result<()> {
    let cuda = Device::cuda(0)?;
    let hip = Device::hip(0)?;
    exercise(&cuda, &hip, &Device::Cpu, "cuda-hip").await?;
    exercise(&hip, &Device::Cpu, &cuda, "hip-cpu").await
}

#[cfg(all(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires distinct CUDA/HIP owners; no payload work expected"]
async fn tied_mutable_state_cannot_publish_two_authorities() -> Result<()> {
    let f = Fixture::new("conflicting-tie", DType::F32).await?;
    let p = Placement::with_state(
        SourceArchive::open(f.root.join("weights.safetensors")).await?,
        f.state.clone(),
        BTreeMap::new(),
        vec![
            PlacementOwner::new("cuda", Device::cuda(0)?, 36),
            PlacementOwner::new("hip", Device::hip(0)?, 36),
        ],
    )?;
    let vb = p.builder(DType::F32)?;
    let bindings = BTreeMap::from([("weight".into(), "a.weight".into()), ("bias".into(), "a.bias".into())]);
    let _a = linear(2, 3, vb.pp("first").with_bindings(&bindings)?).await?;
    let _b = linear(2, 3, vb.pp("second").with_bindings(&bindings)?).await?;
    p.resolve(Some(&PlacementProfile {
        rules: vec![PlacementRule {
            select: PlacementSelector::Group("second".into()),
            compute: "hip".into(),
            residency: Residency::Resident,
        }],
        ..Default::default()
    }))?;
    assert!(p.materialize_training().await.is_err());
    assert_eq!(p.stats()?.source.payload_bytes, 0);
    assert_eq!(p.stats()?.resident_weight_bytes.values().sum::<u64>(), 0);
    assert!(p.stats()?.failure.is_none());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn invalid_residency_and_truncated_source_do_not_publish_training_state() -> Result<()> {
    let f = Fixture::new("rejections", DType::F32).await?;
    let (streamed, a, _) = f.placement(&Device::Cpu, &Device::Cpu, Residency::Streamed).await?;
    assert!(streamed.materialize_training().await.is_err());
    assert_eq!(streamed.stats()?.source.payload_bytes, 0);
    let x = Tensor::from_slice(&[1f32; 2], &[1, 2])?.with_grad()?;
    assert!(a.forward_single(&x).await.is_err());
    assert_eq!(streamed.stats()?.source.payload_bytes, 0);
    let (used, a, _) = f.placement(&Device::Cpu, &Device::Cpu, Residency::Resident).await?;
    drop(a.weight().acquire().await?);
    assert!(used.materialize_training().await.is_err());
    let (deferred, a, b) = f.placement(&Device::Cpu, &Device::Cpu, Residency::Deferred).await?;
    let store = deferred.materialize_training().await?;
    assert!(
        backward(
            &forward(&a, &b, &Tensor::from_slice(&[1f32; 6], &[3, 2])?).await?,
            None,
            BackwardMode::Detached
        )
        .await?
        .get(&store.get("a.weight")?)?
        .is_some()
    );
    let (broken, _, _) = f.placement(&Device::Cpu, &Device::Cpu, Residency::Resident).await?;
    fs::OpenOptions::new()
        .write(true)
        .open(f.root.join("weights.safetensors"))?
        .set_len(8)?;
    assert!(broken.materialize_training().await.is_err());
    assert_eq!(broken.stats()?.resident_weight_bytes["first"], 0);
    assert!(broken.stats()?.failure.is_some());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn invalid_later_payload_does_not_publish_earlier_training_parameters() -> Result<()> {
    let f = Fixture::new("partial-payload", DType::F32).await?;
    let original = VarStore::new();
    original.insert_parameter("first", TensorMut::from_slice(&[2f32], &[1])?)?;
    original.insert_quantized_parameter(
        "last",
        clumsy_tensor::quantized::from_blocks(&[clumsy_compute::encoding::Q8_0::default()], &Device::Cpu).await?,
    )?;
    let path = f.root.join("bad-encoded.safetensors");
    let mut bytes = original.to_safetensors().await?;
    fs::write(&path, &bytes)?;
    let offset = SourceArchive::open(&path).await?.range("last")?.offset() as usize;
    bytes[offset..offset + 2].copy_from_slice(&0x7c00u16.to_le_bytes()); // +∞ scale
    fs::write(&path, &bytes)?;
    let p = Placement::with_state(
        SourceArchive::open(&path).await?,
        original.info(),
        original.aliases(),
        vec![PlacementOwner::new("cpu", Device::Cpu, 38)],
    )?;
    let (first, last) = p
        .builder(DType::F32)?
        .with_group("pair", async |vb| {
            Ok((
                vb.get_weight(&[1], "first", Default::default()).await?,
                vb.get_weight(&[32], "last", Default::default()).await?,
            ))
        })
        .await?;
    p.resolve(None)?;
    assert!(p.materialize_training().await.is_err());
    let stats = p.stats()?;
    assert_eq!(
        stats.source.payload_bytes, 38,
        "both payloads were read before encoded validation failed"
    );
    assert!(
        stats.cache.peak_allocated_bytes[0] >= 4,
        "the first parameter was materialized"
    );
    assert_eq!(stats.resident_weight_bytes["cpu"], 0);
    assert!(stats.failure.is_some());
    assert!(first.acquire().await.is_err());
    assert!(last.acquire().await.is_err());
    assert!(p.materialize_training().await.is_err());
    Ok(())
}

async fn frozen_fp8(owner: Device, label: &str) -> Result<()> {
    let f = Fixture::new(label, DType::F32).await?;
    let store = VarStore::new();
    store.insert_quantized_parameter("q.weight", rounded_weight::rounded_weight().await?)?;
    let bytes = store.to_safetensors().await?;
    let path = f.root.join("q.safetensors");
    fs::write(&path, &bytes)?;
    for trainable_state in [false, true] {
        let p = Placement::with_state(
            SourceArchive::open(&path).await?,
            store.info(),
            store.aliases(),
            vec![PlacementOwner::new("compute", owner.clone(), 104)],
        )?;
        let layer = linear_b(32, 2, false, p.builder(DType::BF16)?.pp("q")).await?;
        p.resolve(None)?;
        if trainable_state {
            assert_eq!(p.materialize_training().await?.parameters().len(), 0);
        }
        let x = Tensor::from_slice(&[1f32; 32], &[1, 32])?.with_grad()?;
        let y = layer.forward_single(&x).await?;
        assert_eq!(host(&y).await?, [4576., 4576.]);
        assert_eq!(
            host(backward(&y, None, BackwardMode::Detached).await?.get(&x)?.unwrap()).await?,
            vec![286.; 32]
        );
        assert_eq!(
            clumsy_tensor::quantized::encoded_bytes(&*layer.weight().acquire().await?).await?,
            clumsy_tensor::quantized::encoded_bytes(&store.get("q.weight")?).await?
        );
        assert_eq!(p.stats()?.active_leases, 0);
        assert_eq!(p.stats()?.source.payload_bytes, 104);
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_frozen_resident_fp8() -> Result<()> {
    frozen_fp8(Device::Cpu, "fp8-cpu").await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA FP8 images"]
async fn cuda_frozen_resident_fp8() -> Result<()> {
    frozen_fp8(Device::cuda(0)?, "fp8-cuda").await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP FP8 images"]
async fn hip_frozen_resident_fp8() -> Result<()> {
    frozen_fp8(clumsy_tensor::DeviceSelector::Hip(0).open_with_env_images()?, "fp8-hip").await
}
