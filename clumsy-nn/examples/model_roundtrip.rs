//! Run with an optional output path to inspect the real JSON and safetensors pair.
use clumsy_nn::{
    builtin,
    *,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let registry = ModuleRegistry::with_builtins()?;
    let store = VarStore::for_training()?;
    let vb = VarBuilder::from_store(store.clone(), DType::F32, Device::from_env()?);
    vb.get_with_hints(&[], "gain", Init::Const(3f32.into())).await?;
    let config = GraphConfig {
        output_names: vec![],
        state: vec![],
        evaluation_only: false,
        inputs: vec![InputSpec::new("x")],
        nodes: vec![
            GraphNode {
                name: "scale".into(),
                module: builtin::Mul::default().spec()?,
                inputs: vec![ValueRef::input(0), ValueRef::state("gain")],
            },
            GraphNode {
                name: "shift".into(),
                module: builtin::uadd(0.5f32)?,
                inputs: vec![ValueRef::node("scale")],
            },
            GraphNode {
                name: "power".into(),
                module: builtin::upowi(2)?,
                inputs: vec![ValueRef::node("shift")],
            },
            GraphNode {
                name: "residual".into(),
                module: builtin::Add::default().spec()?,
                inputs: vec![ValueRef::node("power"), ValueRef::input(0)],
            },
        ],
        outputs: vec![ValueRef::node("residual")],
    };
    let spec = ModelSpec::new(ModuleSpec::typed::<Graph>(config)?, DType::F32);
    let model = Model::from_json(&spec.to_json()?, store, Device::Cpu, &registry, clumsy_nn::Rng::new(0)).await?;
    let input = Tensor::from_slice(&[2f32], &[])?;
    let input = input.with_grad()?;
    let output = model.forward_single(&input).await?.remove(0);
    assert_eq!(output.as_slice::<f32>()?, [44.25]);
    {
        let gradients = backward(&output, None, BackwardMode::Detached).await?;
        assert_eq!(gradients.get(&input)?.unwrap().as_slice::<f32>()?, [40.]);
        assert_eq!(
            gradients.get(&model.store().get("gain")?)?.unwrap().as_slice::<f32>()?,
            [26.]
        );
    }
    let bytes = model.to_safetensors().await?;
    let loaded = Model::from_safetensors(&bytes, Device::Cpu, LoadMode::Inference, &registry).await?;
    assert_eq!(loaded.forward(&[input.detach()]).await?[0].as_slice::<f32>()?, [44.25]);
    if let Some(path) = std::env::args_os().nth(1) {
        let path = std::path::PathBuf::from(path);
        model.save(&path).await?;
        std::fs::write(path.with_extension("json"), model.spec().to_json()?)?;
    }
    println!(
        "MODEL_ROUNDTRIP_PASS output=44.25 bytes={} backward_checked=true",
        bytes.len()
    );
    Ok(())
}
