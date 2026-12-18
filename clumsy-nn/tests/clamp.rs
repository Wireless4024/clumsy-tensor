use clumsy_compute::ops::{
    Clamp,
    ClampConfig,
    OperationConfig,
};
use clumsy_nn::*;
use clumsy_tensor::bytes::to_le_bytes;

#[clumsy_compute_macros::test]
async fn captured_clamp_is_one_unary_node_and_replays_from_a_checkpoint() -> Result<()> {
    let input = Tensor::from_slice(&[-2f32, -0.0, 0.5, 2.0], &[4])?;
    let captured = capture::with_capture(async {
        capture::input("observation", &input)?;
        input.apply(Clamp::new(-1f32, 1f32)?).await
    })
    .await?;
    let graph: GraphConfig = serde_json::from_value(captured.spec.root.config.clone())?;
    assert_eq!(graph.nodes.len(), 1);
    assert_eq!(graph.nodes[0].module.kind, "clumsy.math.clamp");
    assert_eq!(graph.nodes[0].inputs.len(), 1);
    assert!(graph.state.is_empty());
    let config: ClampConfig = serde_json::from_value(graph.nodes[0].module.config.clone())?;
    assert_eq!(config, Clamp::new(-1f32, 1f32)?.config());
    let registry = ModuleRegistry::with_builtins()?;
    let model = Model::build(captured.spec, VarStore::new(), Device::Cpu, &registry, Rng::new(0)).await?;
    let loaded = Model::from_safetensors(
        &model.to_safetensors().await?,
        Device::Cpu,
        LoadMode::Inference,
        &registry,
    )
    .await?;
    let output = loaded.forward_single(&input).await?.remove(0);
    assert_eq!(to_le_bytes(&output).await?, to_le_bytes(&captured.output).await?);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn builtin_factory_reconstructs_all_bound_dtypes_and_rejects_invalid_configuration() -> Result<()> {
    let registry = ModuleRegistry::with_builtins()?;
    macro_rules! check {
        ($ty:ty, $min:expr, $max:expr, $input:expr) => {{
            let min: $ty = $min;
            let max: $ty = $max;
            let input: $ty = $input;
            let input = Tensor::from_slice(&[input], &[1])?;
            let spec = builtin::clamp(min, max)?;
            assert_eq!(spec, builtin::unary(Clamp::new(min, max)?)?);
            let model = Model::build(
                ModelSpec::new(spec, input.dtype()),
                VarStore::new(),
                Device::Cpu,
                &registry,
                Rng::new(0),
            )
            .await?;
            assert_eq!(
                to_le_bytes(&model.forward_single(&input).await?[0]).await?,
                to_le_bytes(&input.apply(Clamp::new(min, max)?).await?).await?
            );
        }};
    }
    check!(f32, -1.0, 1.0, 2.0);
    check!(f64, -1.0, 1.0, 2.0);
    check!(
        clumsy_compute::F16,
        clumsy_compute::F16::from_f32(-1.0),
        clumsy_compute::F16::from_f32(1.0),
        clumsy_compute::F16::from_f32(2.0)
    );
    check!(BF16, BF16::from_f32(-1.0), BF16::from_f32(1.0), BF16::from_f32(2.0));
    for config in [
        ClampConfig {
            min: Literal::f32(2.0),
            max: Literal::f32(1.0),
        },
        ClampConfig {
            min: Literal::f32(f32::NAN),
            max: Literal::f32(1.0),
        },
        ClampConfig {
            min: Literal::f64(-1.0),
            max: Literal::f32(1.0),
        },
    ] {
        let mut spec = builtin::clamp(-1f32, 1f32)?;
        spec.config = serde_json::to_value(config)?;
        assert!(
            Model::build(
                ModelSpec::new(spec, DType::F32),
                VarStore::new(),
                Device::Cpu,
                &registry,
                Rng::new(0)
            )
            .await
            .is_err()
        );
    }
    Ok(())
}
