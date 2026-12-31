//! Factor ownership and residual arithmetic through the resident placement APIs.
use clumsy_nn::*;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;

const SCOPE: &str = "encoder.readout";
const FACTOR_BYTES: u64 = (32 + 2) * 4;

/// A placement over `base` stored as the readout weight, with `target` selected for LoRA.
async fn configured(base: &Tensor, target: &str, budget: u64) -> Result<Placement> {
    let name = format!("{SCOPE}.weight");
    let checkpoint = VarStore::new();
    if base.quantization().is_some() {
        checkpoint.insert_quantized_parameter(&name, base.clone())?;
    } else {
        checkpoint.insert_parameter(&name, TensorMut::copy(base).await?)?;
    }
    let bytes = checkpoint.to_safetensors().await?;
    let placement = Placement::from_archive(
        SourceArchive::from_bytes(&bytes)?.into_owned(),
        vec![PlacementOwner::new("cpu", Device::Cpu, budget)],
    )?;
    placement.configure_lora(&LoraConfig {
        targets: Box::new([target.into()]),
        rank: 1,
        alpha: 1.,
    })?;
    Ok(placement)
}

async fn readout_layer(placement: &Placement, base: &Tensor) -> Result<Linear> {
    let [out_features, in_features] = base.layout().dims().collect::<Vec<_>>()[..] else {
        anyhow::bail!("the base weight is a matrix");
    };
    // A packed weight decodes to F32; a dense one is declared in its stored type.
    let dtype = if base.quantization().is_some() {
        DType::F32
    } else {
        base.dtype()
    };
    linear_b(
        in_features,
        out_features,
        false,
        placement.builder(dtype)?.pp("encoder").pp("readout"),
    )
    .await
}

async fn declare(base: &Tensor, target: &str, budget: u64) -> Result<(Placement, Linear)> {
    let placement = configured(base, target, budget).await?;
    let layer = readout_layer(&placement, base).await?;
    Ok((placement, layer))
}

async fn storage(t: &Tensor) -> Result<Vec<u8>> {
    if t.quantization().is_some() {
        clumsy_tensor::quantized::encoded_bytes(t).await
    } else {
        to_le_bytes(t).await
    }
}

async fn exercise(base: &Tensor) -> Result<()> {
    let before = storage(base).await?;
    let budget = before.len() as u64 + FACTOR_BYTES;
    let (placement, layer) = declare(base, SCOPE, budget).await?;
    assert_eq!(placement.resolve(None)?.weight_bytes["cpu"], budget);
    let state = placement.materialize_training().await?;
    assert_eq!(state.parameters().len(), 2);
    let b = state.get(&format!("{SCOPE}.lora.b.weight"))?;
    assert_eq!(layer.adapter().unwrap().b().id(), b.id());
    assert_eq!(
        placement
            .materialize_training()
            .await?
            .get(&format!("{SCOPE}.lora.b.weight"))?
            .id(),
        b.id()
    );
    let input = Tensor::from_slice(&[1f32; 32], &[1, 32])?;
    let initial = layer.forward_single_t(&input, true).await?;
    let gradients = backward(&initial.sum(.., false).await?, None, BackwardMode::Detached).await?;
    let mut opt = AdamW::new(
        state.parameters(),
        AdamWConfig {
            learning_rate: 0.1,
            ..Default::default()
        },
        VarBuilder::from_store(VarStore::new(), DType::F32, Device::Cpu),
    )
    .await?;
    assert_eq!(opt.step(&gradients).await?, 2);
    assert_ne!(
        to_le_bytes(&layer.forward_single_t(&input, true).await?).await?,
        to_le_bytes(&initial).await?
    );
    let live = layer.weight().acquire().await?;
    assert!(!live.requires_grad());
    assert_eq!(live.quantization(), base.quantization());
    assert_eq!(storage(&live).await?, before);
    live.finish().await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn ordinary_linear_shares_factors_and_preserves_base_storage() -> Result<()> {
    let dense = Tensor::from_slice(&[0.5f32; 64], &[2, 32])?;
    exercise(&dense).await?;
    #[cfg(feature = "ggml")]
    exercise(&clumsy_tensor::quantized::quantize::<clumsy_compute::encoding::Q8_0>(&dense).await?).await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn root_linear_round_trips_unprefixed_factors() -> Result<()> {
    let root = async || -> Result<(Placement, Linear)> {
        let placement = configured(&readout()?, "", 2 * 32 * 4 + FACTOR_BYTES).await?;
        let builder = placement
            .builder(DType::F32)?
            .with_bindings(&std::collections::BTreeMap::from([(
                "weight".into(),
                "encoder.readout.weight".into(),
            )]))?;
        let layer = linear_b(32, 2, false, builder).await?;
        placement.resolve(None)?;
        Ok((placement, layer))
    };
    let (placement, layer) = root().await?;
    let config = placement.lora_config().unwrap();
    let store = placement.materialize_training().await?;
    let saved = LoraFactors::from_parameters(&config, &store.parameters()).await?;
    let (loaded, restored) = root().await?;
    loaded.set_lora_factors(saved)?;
    loaded.materialize_frozen_lora().await?;
    let original = layer.adapter().unwrap();
    let frozen = restored.adapter().unwrap();
    for (name, source, copy) in [
        ("lora.a.weight", original.a(), frozen.a()),
        ("lora.b.weight", original.b(), frozen.b()),
    ] {
        assert_eq!(store.get(name)?.id(), source.id());
        assert_eq!(storage(source).await?, storage(copy).await?);
    }
    let bundle = loaded.resource_bundle()?;
    let backing = bundle
        .backings
        .iter()
        .find(|b| b.name.as_ref() == "adapter/cpu")
        .unwrap();
    assert_eq!(
        backing.members.iter().map(|m| m.name.as_ref()).collect::<Vec<_>>(),
        ["lora.a.weight", "lora.b.weight"]
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn resolve_rejects_unknown_scope_and_base_only_budget_before_loading() -> Result<()> {
    let dense = Tensor::from_slice(&[0.5f32; 64], &[2, 32])?;
    for (target, budget, diagnostic) in [("readout", 1024, "readout"), (SCOPE, 256, "budget")] {
        let (placement, _) = declare(&dense, target, budget).await?;
        assert!(placement.resolve(None).unwrap_err().to_string().contains(diagnostic));
        assert_eq!(placement.stats()?.source.payload_bytes, 0);
    }
    Ok(())
}

fn readout() -> Result<Tensor> {
    Tensor::from_slice(&(0..64).map(|i| i as f32 / 64.).collect::<Vec<_>>(), &[2, 32])
}

async fn saved(a: &[usize], b: &[usize]) -> Result<LoraFactors> {
    let mut factors = LoraFactors::new();
    factors
        .insert(
            SCOPE,
            &Tensor::from_slice(&vec![0.5f32; a.iter().product()], a)?,
            &Tensor::from_slice(&[2f32, -1.][..b.iter().product()], b)?,
        )
        .await?;
    Ok(factors)
}

/// Saved factors on a frozen load: their bytes are demanded until they exist, they are
/// listed as the adapter backing, and the projection adds their residual untracked.
#[clumsy_compute_macros::test]
async fn saved_factors_install_frozen_beside_resident_weights() -> Result<()> {
    const WEIGHT_BYTES: u64 = 2 * 32 * 4;
    let (placement, layer) = declare(&readout()?, SCOPE, WEIGHT_BYTES + FACTOR_BYTES).await?;
    placement.set_lora_factors(saved(&[1, 32], &[2, 1]).await?)?;
    let again = placement.set_lora_factors(saved(&[1, 32], &[2, 1]).await?).unwrap_err();
    assert!(again.to_string().contains("already supplied"), "{again:#}");
    placement.resolve(None)?;
    let demand = || placement.resident_plan()?.additional_bytes();
    assert_eq!(demand()?, WEIGHT_BYTES + FACTOR_BYTES);
    placement.prepare_execution(&Device::Cpu).await?.finish().await?;
    assert_eq!(demand()?, FACTOR_BYTES);
    let denied = placement.resident_plan()?.admit(
        &Default::default(),
        Default::default(),
        |_| Ok(clumsy_nn::memory::Capacity::Budget(WEIGHT_BYTES)),
        |_, report| assert_eq!(report.phases[0].devices[0].additional_bytes, FACTOR_BYTES),
    );
    assert!(denied.is_err());
    placement.materialize_frozen_lora().await?;
    assert_eq!(demand()?, 0);
    let a = layer.adapter().unwrap().a().id();
    placement.materialize_frozen_lora().await?;
    assert_eq!(layer.adapter().unwrap().a().id(), a);
    let training = placement.materialize_training().await.unwrap_err();
    assert!(
        training.to_string().contains("already materialized frozen"),
        "{training:#}"
    );

    let bundle = placement.resource_bundle()?;
    let adapters = bundle
        .components
        .iter()
        .find(|component| component.name.as_ref() == "adapters")
        .expect("adapters component");
    let [backing] = adapters.backings[..] else {
        panic!("one owner holds the factors");
    };
    let backing = &bundle.backings[backing];
    assert_eq!((backing.name.as_ref(), backing.bytes), ("adapter/cpu", FACTOR_BYTES));
    assert_eq!(
        backing
            .members
            .iter()
            .map(|member| (member.name.as_ref(), member.shape.as_ref(), member.payload_bytes))
            .collect::<Vec<_>>(),
        [
            ("encoder.readout.lora.a.weight", &[1, 32][..], 128),
            ("encoder.readout.lora.b.weight", &[2, 1][..], 8),
        ]
    );

    // Rows of the base sum to 7.75 and 23.75; A maps ones to 16 and B to [32, -16].
    let output = layer
        .forward_single(&Tensor::from_slice(&[1f32; 32], &[1, 32])?)
        .await?;
    assert!(!output.requires_grad());
    assert_eq!(output.as_slice::<f32>()?.to_vec(), [39.75, 7.75]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn saved_factors_are_refused_before_weights_are_read() -> Result<()> {
    let budget = 2 * 32 * 4 + FACTOR_BYTES;
    // A declared projection refuses factors of another geometry when they are supplied.
    let (placement, _) = declare(&readout()?, SCOPE, budget).await?;
    let shape = placement.set_lora_factors(saved(&[1, 16], &[2, 1]).await?).unwrap_err();
    assert!(
        shape
            .to_string()
            .contains("a saved LoRA factor of encoder.readout has shape [1, 16]; the projection needs [1, 32]"),
        "{shape:#}"
    );
    assert_eq!(placement.stats()?.source.payload_bytes, 0);

    // Frozen factors need saved values, and fresh trainable ones cannot become frozen.
    placement.resolve(None)?;
    let fresh = placement.materialize_frozen_lora().await.unwrap_err();
    assert!(
        fresh.to_string().contains("frozen LoRA factors need saved values"),
        "{fresh:#}"
    );
    placement.materialize_training().await?;
    let frozen = placement.materialize_frozen_lora().await.unwrap_err();
    assert!(
        frozen.to_string().contains("already materialized for training"),
        "{frozen:#}"
    );
    let late = placement.set_lora_factors(saved(&[1, 32], &[2, 1]).await?).unwrap_err();
    assert!(late.to_string().contains("already supplied"), "{late:#}");

    // Factors supplied before their projection is declared are checked when they are installed.
    let placement = configured(&readout()?, SCOPE, budget).await?;
    placement.set_lora_factors(saved(&[1, 16], &[2, 1]).await?)?;
    let _layer = readout_layer(&placement, &readout()?).await?;
    placement.resolve(None)?;
    placement.materialize_resident().await?;
    let installed = placement.materialize_frozen_lora().await.unwrap_err();
    assert!(
        installed
            .to_string()
            .contains("a saved LoRA factor of encoder.readout has shape [1, 16]; the projection needs [1, 32]"),
        "{installed:#}"
    );
    Ok(())
}

/// A zero `[3,2,1]` or `[3,2,1,1]` kernel stored under an alias, with A = [2,-1], B = [1,-2,0.5] and scale 2.
async fn pointwise(device: &Device, kernel: &[usize]) -> Result<(Placement, PointwiseLora)> {
    let checkpoint = VarStore::new();
    checkpoint.insert_parameter("shared.kernel", TensorMut::from_slice(&[0f32; 6], kernel)?)?;
    checkpoint.alias("proj.weight", "shared.kernel")?;
    let bytes = checkpoint.to_safetensors().await?;
    let placement = Placement::from_archive(
        SourceArchive::from_bytes(&bytes)?.into_owned(),
        vec![PlacementOwner::new("owner", device.clone(), 1024)],
    )?;
    placement.configure_lora(&LoraConfig {
        targets: Box::new(["proj".into()]),
        rank: 1,
        alpha: 2.,
    })?;
    let adapter = placement
        .builder(DType::F32)?
        .pp("proj")
        .with_group("pointwise", async |v| {
            let weight = v.get_weight(kernel, "weight", Default::default()).await?;
            PointwiseLora::declare(v.prefix(), &weight)
        })
        .await?
        .expect("selected constructor scope");
    placement.resolve(None)?;
    let store = placement.materialize_training().await?;
    for (name, values, dims) in [
        ("proj.lora.a.weight", &[2f32, -1.][..], [1, 2]),
        ("proj.lora.b.weight", &[1f32, -2., 0.5][..], [3, 1]),
    ] {
        store
            .get_mutable(name)?
            .set(&Tensor::from_slice_on(values, &dims, device).await?)
            .await?;
    }
    Ok((placement, adapter))
}

#[clumsy_compute_macros::test]
async fn pointwise_residual_mixes_channels_without_mixing_spatial_positions() -> Result<()> {
    let device = Device::from_env()?;
    // The same six positions as a 2×3 image and as six frames.
    for (kernel, positions) in [(&[3, 2, 1, 1][..], &[2, 3][..]), (&[3, 2, 1][..], &[6][..])] {
        let (_placement, adapter) = pointwise(&device, kernel).await?;
        let input = Tensor::from_slice_on(
            &[1f32, 2., 3., 4., 5., 6., 10., 20., 30., 40., 50., 60.],
            &[&[1, 2], positions].concat(),
            &device,
        )
        .await?;
        let base = Tensor::from_slice_on(&[1f32; 18], &[&[1, 3], positions].concat(), &device).await?;
        let output = adapter.apply(&input, base).await?.to_device(&Device::Cpu).await?;
        // Position i (1..=6) has channels [i, 10i]; A projects them to -8i.
        assert_eq!(
            output.as_slice::<f32>()?,
            &[
                -15., -31., -47., -63., -79., -95., 33., 65., 97., 129., 161., 193., -7., -15., -23., -31., -39., -47.
            ],
            "kernel {kernel:?}"
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn merged_export_folds_factors_into_the_stored_kernel() -> Result<()> {
    for kernel in [&[3, 2, 1, 1][..], &[3, 2, 1][..]] {
        let (placement, _adapter) = pointwise(&Device::from_env()?, kernel).await?;
        let directory = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
            "pointwise-merged-{}d-{}",
            kernel.len(),
            std::process::id()
        ));
        let report = placement
            .export(
                &directory,
                ExportRequest::Merge {
                    options: ExportOptions::default(),
                    metadata: &Default::default(),
                },
            )
            .await?;
        assert_eq!((report.tensors, report.merged.len()), (1, 1));
        assert_eq!(
            report.buffer_bytes, 0,
            "a merged tensor is not copied through the buffer"
        );
        // An F32 base stores the sum as computed: an update of norm sqrt(105), none of it rounded.
        let measured = &report.merged[0];
        assert_eq!((measured.name.as_ref(), measured.rounding_norm), ("shared.kernel", 0.));
        assert_eq!(measured.update_norm, norm(&[4., -2., -8., 4., 2., -1.]));
        assert_eq!(measured.rounding_ratio(), Some(0.));
        let merged = VarStore::load(&report.index, Device::Cpu, LoadMode::Inference).await?;
        assert_eq!(merged.info().len(), 1, "factors are not exported");
        // scale * (B @ A) on the zero base, in the kernel's stored shape and under its canonical name.
        let stored = merged.get("shared.kernel")?;
        assert_eq!(stored.layout().dims().collect::<Vec<_>>(), kernel);
        assert_eq!(stored.as_slice::<f32>()?, &[4., -2., -8., 4., 2., -1.]);
        assert_eq!(
            merged.get("proj.weight")?.as_slice::<f32>()?,
            &[4., -2., -8., 4., 2., -1.]
        );
        std::fs::remove_dir_all(directory)?;
    }
    Ok(())
}

/// `[2, 256]` values in [-0.5, 0.5]: two rows of one Q4_K or IQ4_XS block.
fn weights() -> Result<Tensor> {
    Tensor::from_slice(
        &(0..512).map(|i| (i * 37 % 101) as f32 / 100. - 0.5).collect::<Vec<_>>(),
        &[2, 256],
    )
}

/// Frobenius norm, accumulated in F64 as the export report does.
fn norm(values: &[f32]) -> f64 {
    distance(values, &vec![0.; values.len()])
}

fn distance(x: &[f32], y: &[f32]) -> f64 {
    x.iter()
        .zip(y)
        .map(|(x, y)| f64::from(*x) - f64::from(*y))
        .map(|d| d * d)
        .sum::<f64>()
        .sqrt()
}

/// Load a `[2, 256]` base with rank-one factors whose update `B @ A`, returned, has
/// elements of the base's order scaled by `gain`.
async fn adapted(base: &Tensor, gain: f32) -> Result<(Placement, Tensor)> {
    let (placement, _layer) = declare(base, SCOPE, 1 << 20).await?;
    placement.resolve(None)?;
    let store = placement.materialize_training().await?;
    let a = Tensor::from_slice(
        &(0..256)
            .map(|i| ((i * 13 % 17) as f32 / 16. - 0.5) * gain)
            .collect::<Vec<_>>(),
        &[1, 256],
    )?;
    let b = Tensor::from_slice(&[0.5f32, -0.25], &[2, 1])?;
    store.get_mutable(&format!("{SCOPE}.lora.a.weight"))?.set(&a).await?;
    store.get_mutable(&format!("{SCOPE}.lora.b.weight"))?.set(&b).await?;
    Ok((placement, b.matmul(&a, None).await?))
}

#[clumsy_compute_macros::test]
async fn merged_export_adds_the_update_to_a_dense_base() -> Result<()> {
    let name = format!("{SCOPE}.weight");
    for dtype in [DType::F32, DType::BF16] {
        let base = weights()?.to_dtype(dtype).await?;
        let (placement, update) = adapted(&base, 1.).await?;
        let directory = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("dense-merged-{dtype:?}-{}", std::process::id()));
        // The base of a LoRA load stays immutable, so the plain exporter copies it without the adapter.
        let plain = placement
            .export(
                directory.join("base"),
                ExportRequest::Shards {
                    options: ExportOptions::default(),
                    metadata: &Default::default(),
                },
            )
            .await?;
        assert_eq!((plain.tensors, plain.merged.len()), (1, 0), "{dtype:?}");
        let stored = VarStore::load(&plain.index, Device::Cpu, LoadMode::Inference).await?;
        assert_eq!(
            to_le_bytes(&stored.get(&name)?).await?,
            to_le_bytes(&base).await?,
            "{dtype:?}"
        );
        let report = placement
            .export(
                directory.join("merged"),
                ExportRequest::Merge {
                    options: ExportOptions::default(),
                    metadata: &Default::default(),
                },
            )
            .await?;
        assert_eq!((report.tensors, report.merged.len()), (1, 1), "{dtype:?}");
        let merged = VarStore::load(&report.index, Device::Cpu, LoadMode::Inference).await?;
        let weight = merged.get(&name)?;
        assert_eq!(weight.dtype(), dtype);
        // The F32 sum, rounded once to the stored type.
        let sum = base.to_dtype(DType::F32).await?.add_same_shape(&update).await?;
        let exact = sum.to_dtype(dtype).await?;
        assert_ne!(to_le_bytes(&exact).await?, to_le_bytes(&base).await?, "{dtype:?}");
        assert_eq!(to_le_bytes(&weight).await?, to_le_bytes(&exact).await?, "{dtype:?}");
        std::fs::remove_dir_all(directory)?;
        // The report measures that rounding against the update: none for F32, some for BF16.
        let measured = &report.merged[0];
        let rounding = distance(
            &exact.to_dtype(DType::F32).await?.as_slice::<f32>()?,
            &sum.as_slice::<f32>()?,
        );
        assert_eq!(measured.name.as_ref(), name);
        assert_eq!(
            (measured.update_norm, measured.rounding_norm),
            (norm(&update.as_slice::<f32>()?), rounding),
            "{dtype:?}"
        );
        assert_eq!(rounding == 0., dtype == DType::F32);
        println!("{dtype:?}: rounding / update = {:?}", measured.rounding_ratio());
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn merged_export_checks_finiteness_after_dense_rounding_and_before_packing() -> Result<()> {
    let base = weights()?;
    let directory = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("overflow-{}", std::process::id()));
    // MAX * 1 stays finite in F32 but rounds to infinity in BF16. MAX * 2
    // overflows in F32 and must not reach the block encoder.
    for (base, b) in [
        (base.to_dtype(DType::BF16).await?, 1f32),
        #[cfg(feature = "ggml")]
        (
            clumsy_tensor::quantized::quantize::<clumsy_compute::encoding::Q8_0>(&base).await?,
            2.,
        ),
    ] {
        let (placement, _layer) = declare(&base, SCOPE, 1 << 20).await?;
        placement.resolve(None)?;
        let store = placement.materialize_training().await?;
        let [a_name, b_name] = LoraConfig::factor_names(SCOPE);
        store.get_mutable(&a_name)?.fill(f32::MAX).await?;
        store.get_mutable(&b_name)?.fill(b).await?;
        let error = placement
            .export(
                &directory,
                ExportRequest::Merge {
                    options: ExportOptions::default(),
                    metadata: &Default::default(),
                },
            )
            .await
            .expect_err("a non-finite weight cannot be exported");
        let error = format!("{error:#}");
        assert!(
            error.contains(&format!("non-finite merged weight {SCOPE}.weight")),
            "{error}"
        );
        std::fs::remove_dir(directory.as_path())?;
    }
    Ok(())
}

/// Two adapted weights get two report rows, each paired with its own weight and update.
#[clumsy_compute_macros::test]
async fn merged_export_reports_each_weight_with_its_own_update() -> Result<()> {
    let layers = [("first", 2, [0.5f32, -1.]), ("second", 2, [3., 0.25])];
    let checkpoint = VarStore::new();
    for (scope, out_features, _) in layers {
        checkpoint.insert_parameter(
            &format!("{scope}.weight"),
            TensorMut::from_slice(&[1f32; 8], &[out_features, 4])?,
        )?;
    }
    let bytes = checkpoint.to_safetensors().await?;
    let placement = Placement::from_archive(
        SourceArchive::from_bytes(&bytes)?.into_owned(),
        vec![PlacementOwner::new("cpu", Device::Cpu, 1 << 20)],
    )?;
    placement.configure_lora(&LoraConfig {
        targets: layers.iter().map(|(scope, ..)| Box::<str>::from(*scope)).collect(),
        rank: 1,
        alpha: 1.,
    })?;
    for (scope, out_features, _) in layers {
        linear_b(4, out_features, false, placement.builder(DType::F32)?.pp(scope)).await?;
    }
    placement.resolve(None)?;
    let store = placement.materialize_training().await?;
    let a = Tensor::from_slice(&[1f32, 2., -1., 0.5], &[1, 4])?;
    let mut updates = Vec::new();
    for (scope, out_features, b) in layers {
        let b = Tensor::from_slice(&b, &[out_features, 1])?;
        store.get_mutable(&format!("{scope}.lora.a.weight"))?.set(&a).await?;
        store.get_mutable(&format!("{scope}.lora.b.weight"))?.set(&b).await?;
        updates.push(b.matmul(&a, None).await?);
    }
    let directory =
        std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("two-merged-{}", std::process::id()));
    let report = placement
        .export(
            &directory,
            ExportRequest::Merge {
                options: ExportOptions::default(),
                metadata: &Default::default(),
            },
        )
        .await?;
    let merged = VarStore::load(&report.index, Device::Cpu, LoadMode::Inference).await?;
    assert_eq!(report.merged.len(), 2);
    for (((scope, ..), update), measured) in layers.iter().zip(&updates).zip(&report.merged) {
        let name = format!("{scope}.weight");
        assert_eq!(measured.name.as_ref(), name);
        assert_eq!(
            (measured.update_norm, measured.rounding_norm),
            (norm(&update.as_slice::<f32>()?), 0.),
            "{name}"
        );
        let exact = Tensor::from_slice(&[1f32; 8], &[2, 4])?.add_same_shape(update).await?;
        assert_eq!(
            to_le_bytes(&merged.get(&name)?).await?,
            to_le_bytes(&exact).await?,
            "{name}"
        );
    }
    assert_ne!(report.merged[0].update_norm, report.merged[1].update_norm);
    std::fs::remove_dir_all(directory)?;
    Ok(())
}

#[cfg(feature = "ggml")]
async fn repacked<B: clumsy_compute::encoding::QuantizedBlock>() -> Result<()> {
    let base = clumsy_tensor::quantized::quantize::<B>(&weights()?).await?;
    let (placement, update) = adapted(&base, 1.).await?;
    let name = B::FORMAT.name();
    let directory =
        std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("repacked-{name}-{}", std::process::id()));
    let report = placement
        .export(
            &directory,
            ExportRequest::Merge {
                options: ExportOptions::default(),
                metadata: &Default::default(),
            },
        )
        .await?;
    assert_eq!((report.tensors, report.merged.len()), (1, 1), "{name}");
    let merged = VarStore::load(&report.index, Device::Cpu, LoadMode::Inference).await?;
    let weight = merged.get(&format!("{SCOPE}.weight"))?;
    assert_eq!(weight.quantization(), Some(B::FORMAT));
    assert_eq!(weight.layout().dims().collect::<Vec<_>>(), [2, 256]);
    // The stored blocks are the codec's own encoding of decode(base) + B @ A.
    let exact = clumsy_tensor::quantized::dequantize::<f32>(&base)
        .await?
        .add_same_shape(&update)
        .await?;
    assert_eq!(
        clumsy_tensor::quantized::encoded_bytes(&weight).await?,
        clumsy_tensor::quantized::encoded_bytes(&clumsy_tensor::quantized::quantize::<B>(&exact).await?).await?,
        "{name}"
    );
    std::fs::remove_dir_all(directory)?;
    // Packing rounds the sum again. The report measures that against the update,
    // and an update of the weight's own order has to survive it.
    let decoded = clumsy_tensor::quantized::dequantize::<f32>(&weight).await?;
    let error = distance(&decoded.as_slice::<f32>()?, &exact.as_slice::<f32>()?);
    let update = norm(&update.as_slice::<f32>()?);
    let measured = &report.merged[0];
    assert_eq!(
        (measured.update_norm, measured.rounding_norm),
        (update, error),
        "{name}"
    );
    println!("{name}: update norm {update:.6}, repacking error {error:.6}");
    assert!(
        measured.rounding_ratio().is_some_and(|ratio| ratio < 0.5),
        "{name}: repacking error {error} against an update of {update}"
    );
    Ok(())
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
async fn merged_export_repacks_an_encoded_base() -> Result<()> {
    use clumsy_compute::encoding::{
        IQ4_XS,
        Q4_K,
        Q5_K,
        Q6_K,
        Q8_0,
    };
    repacked::<Q8_0>().await?;
    repacked::<Q4_K>().await?;
    repacked::<Q5_K>().await?;
    repacked::<Q6_K>().await?;
    repacked::<IQ4_XS>().await
}

/// An update far below a four-bit step is rounded away. The export still succeeds, and its
/// report says the stored weight is no closer to the adapted one than the base was.
#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
async fn merged_export_reports_an_update_that_packing_rounds_away() -> Result<()> {
    let base = clumsy_tensor::quantized::quantize::<clumsy_compute::encoding::Q4_K>(&weights()?).await?;
    let (placement, update) = adapted(&base, 1e-3).await?;
    let directory =
        std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("rounded-away-{}", std::process::id()));
    let report = placement
        .export(
            &directory,
            ExportRequest::Merge {
                options: ExportOptions::default(),
                metadata: &Default::default(),
            },
        )
        .await?;
    std::fs::remove_dir_all(directory)?;
    let measured = &report.merged[0];
    assert_eq!(measured.update_norm, norm(&update.as_slice::<f32>()?));
    let ratio = measured.rounding_ratio().expect("a nonzero update");
    println!("ggml.q4_k.v1, small update: rounding / update = {ratio:.3}");
    assert!(ratio > 0.9, "{ratio}");
    Ok(())
}

/// Merging into `base` must fail before anything is published, naming the target, the format and `reason`.
async fn refused(base: &Tensor, reason: &str) -> Result<()> {
    let format = base.quantization().expect("a packed base").name();
    let (placement, _update) = adapted(base, 1.).await?;
    let directory =
        std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("refused-{format}-{}", std::process::id()));
    let error = placement
        .export(
            &directory,
            ExportRequest::Merge {
                options: ExportOptions::default(),
                metadata: &Default::default(),
            },
        )
        .await
        .expect_err("a base that cannot be packed again");
    let error = format!("{error:#}");
    assert!(
        error.contains(&format!(
            "cannot merge LoRA target {SCOPE} into {SCOPE}.weight: {format} {reason}"
        )),
        "{error}"
    );
    assert!(!directory.exists(), "a refused merge must not publish anything");
    Ok(())
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
async fn merged_export_refuses_a_format_without_an_encoder() -> Result<()> {
    // Q2_K decodes but has no source encoder. Zeroed blocks are valid and decode to zero.
    let format = clumsy_compute::encoding::QuantizedFormat::Q2_K;
    let base = clumsy_tensor::quantized::from_encoded_format(format, &vec![0; 2 * format.block_bytes()], &Device::Cpu)
        .await?
        .reshape(&[2, 256])?;
    refused(&base, "can be decoded but has no encoder").await
}

#[clumsy_compute_macros::test]
async fn merged_export_refuses_a_format_with_a_fitted_header() -> Result<()> {
    // Tensor-scaled FP8 has an encoder, but its header scale comes from a strategy the checkpoint does not name.
    let base = clumsy_tensor::quantized::quantize_with::<clumsy_compute::encoding::ScaledF8E4M3FN>(
        &weights()?,
        Fp8Scale::AbsMax,
    )
    .await?;
    refused(&base, "is encoded against a shared header").await
}
