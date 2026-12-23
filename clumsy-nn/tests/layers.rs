use clumsy_nn::*;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;

#[cfg(feature = "wgpu")]
#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_embedding_uses_the_selected_owner() -> Result<()> {
    let device = Device::from_env()?;
    clumsy_tensor::transfer::set_auto_transfer(false);
    assert!(matches!(&device, Device::Dynamic(d) if d.erased().backend().name() == "wgpu"));
    let run = async |owner: &Device, dtype| -> Result<_> {
        let store = VarStore::for_training()?;
        let values = [1f32, 2., 3., 4., 5., 6.];
        let table = if dtype == DType::BF16 {
            TensorMut::from_slice_on(&values.map(BF16::from_f32), &[3, 2], owner).await?
        } else {
            TensorMut::from_slice_on(&values, &[3, 2], owner).await?
        };
        store.insert_parameter("weight", table)?;
        let tokens = embedding(3, 2, VarBuilder::from_store(store, dtype, owner.clone())).await?;
        let ids = Tensor::from_slice_on(&[2u32, u32::MAX, 1, 2], &[2, 2], owner)
            .await?
            .permute(&[1, 0])?;
        let output = tokens.forward_single(&ids).await?;
        assert!(output.device().same_device(&owner.as_ref()));
        assert!(output.layout().dims().eq([2, 2, 2]));
        assert_eq!(output.dtype(), dtype);
        let gradients = backward(&output, None, BackwardMode::Detached).await?;
        let weight = gradients.get(tokens.weight().as_tensor()?)?.unwrap();
        assert!(weight.device().same_device(&owner.as_ref()));
        assert_eq!(weight.dtype(), DType::F32);
        Ok((output.detach(), weight.clone()))
    };
    for dtype in [DType::F32, DType::BF16] {
        let (expected, gradient) = run(&Device::Cpu, dtype).await?;
        let (actual, weight) = run(&device, dtype).await?;
        assert_eq!(to_le_bytes(&actual).await?, to_le_bytes(&expected).await?);
        assert_eq!(to_le_bytes(&weight).await?, to_le_bytes(&gradient).await?);
        assert_eq!(
            expected.to_dtype(DType::F32).await?.as_slice::<f32>()?,
            [5., 6., 3., 4., 0., 0., 5., 6.]
        );
        assert_eq!(gradient.as_slice::<f32>()?, [0., 0., 1., 1., 2., 2.]);
    }
    Ok(())
}

#[test]
fn norm_configuration_preserves_epsilon() -> Result<()> {
    for eps in [
        0.03,
        -0.,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::from_bits(0x7ff8000000001234),
    ] {
        let config = NormConfig { hidden_size: 2, eps };
        let restored: NormConfig = serde_json::from_value(ModuleSpec::typed::<RmsNorm>(config)?.config)?;
        assert_eq!(restored.eps.to_bits(), eps.to_bits());
        let operation = clumsy_tensor::operation::normalization::LayerNorm { eps };
        let restored: clumsy_tensor::operation::normalization::LayerNorm =
            serde_json::from_value(serde_json::to_value(operation)?)?;
        assert_eq!(restored.eps.to_bits(), eps.to_bits());
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn modules_own_named_parameters_and_tied_embedding_lookup() -> Result<()> {
    let store = VarStore::new();
    store.insert_parameter(
        "tokens.weight",
        TensorMut::from_slice(&[1f32, 2., 3., 4., 5., 6.], &[3, 2])?,
    )?;
    let variables = VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu);
    let (tokens, head) = variables
        .pp("tokens")
        .with_group("tied_embedding", async |variables| {
            Ok((
                embedding(3, 2, variables.clone()).await?,
                linear_b(2, 3, false, variables).await?,
            ))
        })
        .await?;
    assert!(tokens.weight().as_tensor()?.shares_storage(head.weight().as_tensor()?));
    let ids = Tensor::from_slice(&[2u32, 0, 1, 2], &[2, 2])?.permute(&[1, 0])?;
    let output = tokens.forward_single(&ids).await?;
    assert!(output.layout().dims().eq([2, 2, 2]));
    assert_eq!(output.as_slice::<f32>()?, [5., 6., 3., 4., 1., 2., 5., 6.]);
    assert_eq!(
        tokens
            .forward_single(&Tensor::from_slice(&[1u32], &[])?)
            .await?
            .as_slice::<f32>()?,
        [3., 4.]
    );
    assert!(
        tokens
            .forward_single(&Tensor::from_slice::<u32>(&[], &[0])?)
            .await?
            .layout()
            .dims()
            .eq([0, 2])
    );
    assert!(
        tokens
            .forward_single(&Tensor::from_slice(&[3u32], &[1])?)
            .await
            .is_err()
    );
    assert!(
        tokens
            .forward_single(&Tensor::from_slice(&[1f32], &[1])?)
            .await
            .is_err()
    );
    let packed = Tensor::from_slice(&[2, 0, 1, 2].map(U24::new), &[2, 2])?.permute(&[1, 0])?;
    assert_eq!(
        tokens.forward_single(&packed).await?.as_slice::<f32>()?,
        output.as_slice::<f32>()?
    );
    assert_eq!(
        tokens
            .forward_single(&Tensor::from_slice(&[U24::new(U24::MAX)], &[1])?)
            .await?
            .as_slice::<f32>()?,
        [0.; 2]
    );
    assert!(
        tokens
            .forward_single(&Tensor::from_slice(&[U24::new(3)], &[1])?)
            .await
            .is_err()
    );
    assert_eq!(
        head.forward_single(&Tensor::from_slice(&[1f32, -1.], &[2])?)
            .await?
            .as_slice::<f32>()?,
        [-1.; 3]
    );

    let rms = rms_norm(2, 0., variables.pp("rms")).await?;
    let layer = layer_norm(2, 0., variables.pp("layer")).await?;
    assert_eq!(rms.weight().as_tensor()?.as_slice::<f32>()?, [1.; 2]);
    assert_eq!(layer.weight().as_tensor()?.as_slice::<f32>()?, [1.; 2]);
    assert_eq!(layer.bias().as_tensor()?.as_slice::<f32>()?, [0.; 2]);
    let input = Tensor::from_slice(&[3f32, 4.], &[1, 2])?;
    assert_eq!(layer.forward_single(&input).await?.as_slice::<f32>()?, [-1., 1.]);
    for (&actual, expected) in rms
        .forward_single(&input)
        .await?
        .as_slice::<f32>()?
        .iter()
        .zip([0.84852815f32, 1.1313709])
    {
        assert!((actual - expected).abs() < 1e-6);
    }
    assert!(
        rms.forward_single(&Tensor::from_slice(&[1f32; 3], &[3])?)
            .await
            .is_err()
    );
    store.get_mutable("layer.bias")?.fill(2f32).await?;
    assert_eq!(layer.forward_single(&input).await?.as_slice::<f32>()?, [1., 3.]);
    assert_eq!(store.parameters().len(), 4);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn module_recipes_roundtrip_parameters_and_configuration() -> Result<()> {
    let registry = ModuleRegistry::with_builtins()?;
    let values = Tensor::from_slice(&[1f32, 2., 3., 4.], &[2, 2])?;
    let cases = [
        (
            ModuleSpec::typed::<Embedding>(EmbeddingConfig {
                num_embeddings: 3,
                embedding_dim: 2,
            })?,
            Tensor::from_slice(&[2u32, 0], &[2])?,
        ),
        (
            ModuleSpec::typed::<RmsNorm>(NormConfig {
                hidden_size: 2,
                eps: 0.03,
            })?,
            values.clone(),
        ),
        (
            ModuleSpec::typed::<LayerNorm>(NormConfig {
                hidden_size: 2,
                eps: 0.03,
            })?,
            values,
        ),
    ];
    for (root, input) in cases {
        let spec = ModelSpec::new(root.scoped("layer"), DType::F32);
        let model = Model::build(spec, VarStore::new(), Device::Cpu, &registry, Rng::new(17)).await?;
        let expected = model.forward(std::slice::from_ref(&input)).await?.remove(0);
        let archive = model.to_safetensors().await?;
        let restored = Model::from_safetensors(&archive, Device::Cpu, LoadMode::Inference, &registry).await?;
        let actual = restored.forward(std::slice::from_ref(&input)).await?.remove(0);
        assert_eq!(to_le_bytes(&actual).await?, to_le_bytes(&expected).await?);
        assert!(actual.layout().dims().eq(expected.layout().dims()));
        assert!(restored.store().get("layer.weight").is_ok());
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn norm_modules_capture_and_replay_through_generic_operation_adapters() -> Result<()> {
    let registry = ModuleRegistry::with_builtins()?;
    let input = Tensor::from_slice(&[1f32, 2., 3., 4.], &[2, 2])?;
    for layer in [false, true] {
        let store = VarStore::new();
        let variables = VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu).pp("norm");
        let captured = if layer {
            layer_norm(2, 0.03, variables)
                .await?
                .capture(std::slice::from_ref(&input))
                .await?
        } else {
            rms_norm(2, 0.03, variables)
                .await?
                .capture(std::slice::from_ref(&input))
                .await?
        };
        let graph: GraphConfig = serde_json::from_value(captured.spec.root.config.clone())?;
        assert_eq!(graph.nodes.len(), 1);
        assert_eq!(
            graph.nodes[0].module.kind,
            if layer {
                "clumsy.function.layer_norm"
            } else {
                "clumsy.function.rms_norm"
            }
        );
        let model = Model::build(captured.spec, store, Device::Cpu, &registry, Rng::new(0)).await?;
        let restored = Model::from_safetensors(
            &model.to_safetensors().await?,
            Device::Cpu,
            LoadMode::Inference,
            &registry,
        )
        .await?;
        assert_eq!(
            to_le_bytes(&restored.forward(std::slice::from_ref(&input)).await?[0]).await?,
            to_le_bytes(&captured.output).await?
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn module_gradients_preserve_shared_parameters_and_duplicate_lookups() -> Result<()> {
    let store = VarStore::for_training()?;
    store.insert_parameter(
        "tokens.weight",
        TensorMut::from_slice(&[1f32, 2., 3., 4., 5., 6.], &[3, 2])?,
    )?;
    let variables = VarBuilder::from_store(store, DType::F32, Device::Cpu);
    let (tokens, head) = variables
        .pp("tokens")
        .with_group("tied_embedding", async |variables| {
            Ok((
                embedding(3, 2, variables.clone()).await?,
                linear_b(2, 3, false, variables).await?,
            ))
        })
        .await?;
    let selected = tokens.forward_single(&Tensor::from_slice(&[1u32, 1], &[2])?).await?;
    let projected = head.forward_single(&Tensor::from_slice(&[1f32; 2], &[2])?).await?;
    let gradients = backward(
        &selected
            .sum(.., false)
            .await?
            .add(&projected.sum(.., false).await?)
            .await?,
        None,
        BackwardMode::Detached,
    )
    .await?;
    assert_eq!(
        gradients
            .get(tokens.weight().as_tensor()?)?
            .unwrap()
            .as_slice::<f32>()?,
        [1., 1., 3., 3., 1., 1.]
    );
    assert_eq!(gradients.len()?, 1);
    let norm = rms_norm(2, 0.03, variables.pp("norm")).await?;
    let gradients = backward(&norm.forward_single(&selected).await?, None, BackwardMode::Recorded).await?;
    assert!(gradients.get(tokens.weight().as_tensor()?)?.is_some());
    assert!(gradients.get(norm.weight().as_tensor()?)?.is_some());
    Ok(())
}
