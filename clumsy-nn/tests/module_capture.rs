use clumsy_compute::ops::{
    UAdd,
    UPowi,
};
use clumsy_nn::{
    capture,
    *,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use std::cell::Cell;
#[path = "support/panic.rs"]
mod panic;

struct Scale {
    gain: Tensor,
    store: VarStore,
    calls: Cell<usize>,
}
#[module(state = self.store)]
impl ModuleImpl for Scale {
    async fn forward_impl(&self, [xs]: &[Tensor; 1]) -> Result<Tensor> {
        self.calls.set(self.calls.get() + 1);
        xs.mul(&self.gain).await
    }
}
struct Transformer {
    scale: Scale,
}
#[module(outputs("prediction"))]
impl ModuleImpl for Transformer {
    async fn forward_impl(&self, [features]: &[Tensor; 1]) -> Result<Tensor> {
        self.scale
            .forward_single(features)
            .await?
            .apply(UAdd(0.5f32))
            .await?
            .apply(UPowi(2))
            .await?
            .add(features)
            .await
    }
}
async fn model(training: bool) -> Result<Transformer> {
    let store = if training {
        VarStore::for_training()?
    } else {
        VarStore::new()
    };
    let gain = store.insert_parameter("gain", TensorMut::full(3f32, &[], &Device::Cpu).await?)?;
    store.alias("tied", "gain")?;
    Ok(Transformer {
        scale: Scale {
            gain,
            store,
            calls: Cell::new(0),
        },
    })
}
#[clumsy_compute_macros::test]
async fn nested_forward_needs_no_manual_boundaries_scopes_or_output_buffers() -> Result<()> {
    let module = model(false).await?;
    let inputs = [Tensor::from_slice(&[2f32], &[])?];
    let captured = capture::with_capture(async { module.forward_single(&inputs[0]).await }).await?;
    assert_eq!(captured.output.as_slice::<f32>()?, [44.25]);
    assert_eq!(module.scale.calls.get(), 1, "export executes the ordinary forward once");
    let graph: GraphConfig = serde_json::from_value(captured.spec.root.config.clone())?;
    assert_eq!(graph.inputs.len(), 1);
    assert_eq!(graph.inputs[0].name, "features");
    assert_eq!(graph.output_names, ["prediction"]);
    assert_eq!(graph.state.len(), 1);
    assert_eq!(graph.state[0].name, "gain");
    assert_eq!(graph.nodes.len(), 4);
    assert!(
        graph.nodes[0].name.starts_with("Transformer/Scale/"),
        "{}",
        graph.nodes[0].name
    );
    assert!(graph.nodes[1].name.starts_with("Transformer/"));
    let json = captured.spec.to_json()?;
    module.scale.store.get_mutable("gain")?.fill(4f32).await?;
    let loaded = Model::from_json(
        &json,
        module.scale.store.clone(),
        Device::Cpu,
        &ModuleRegistry::with_builtins()?,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    assert_eq!(loaded.forward(&inputs).await?[0].as_slice::<f32>()?, [74.25]);
    let bytes = loaded.to_safetensors().await?;
    let loaded = Model::from_safetensors(
        &bytes,
        Device::Cpu,
        LoadMode::Inference,
        &ModuleRegistry::with_builtins()?,
    )
    .await?;
    assert!(loaded.store().get("gain")?.shares_storage(&loaded.store().get("tied")?));
    assert_eq!(loaded.forward(&inputs).await?[0].as_slice::<f32>()?, [74.25]);
    assert_eq!(captured.output.as_slice::<f32>()?, [44.25]);
    // The one-method convenience uses exactly the same typed entry point.
    let next = module.capture(&inputs).await?;
    assert_eq!(next.output.as_slice::<f32>()?, [74.25]);
    assert_eq!(module.scale.calls.get(), 2);
    Ok(())
}

struct Outputs;
#[module(outputs("same", "shifted"))]
impl ModuleImpl for Outputs {
    async fn forward_impl(&self, [xs]: &[Tensor; 1]) -> Result<[Tensor; 2]> {
        Ok([xs.clone(), xs.apply(UAdd(1u32)).await?])
    }
}
#[clumsy_compute_macros::test]
async fn automatic_array_outputs_preserve_order_names_and_input_aliases() -> Result<()> {
    let inputs = [Tensor::from_slice(&[7u32], &[])?];
    let captured = Outputs.capture(&inputs).await?;
    assert!(captured.output[0].shares_storage(&inputs[0]));
    let loaded = Model::build(
        captured.spec,
        VarStore::new(),
        Device::Cpu,
        &ModuleRegistry::with_builtins()?,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    assert_eq!(
        loaded.signature().outputs.iter().collect::<Vec<_>>(),
        ["same", "shifted"]
    );
    let values = loaded.forward(&inputs).await?;
    assert_eq!(values[0].as_slice::<u32>()?, [7]);
    assert_eq!(values[1].as_slice::<u32>()?, [8]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn explicit_existing_boundaries_remain_compatible_with_typed_modules() -> Result<()> {
    let module = model(false).await?;
    let inputs = [Tensor::from_slice(&[2f32], &[])?];
    let captured = capture::with_capture(async {
        capture::input("external", &inputs[0])?;
        let output = module.forward(&inputs).await?;
        capture::output("external_output", &output)?;
        Ok(output)
    })
    .await?;
    let graph: GraphConfig = serde_json::from_value(captured.spec.root.config)?;
    assert_eq!(graph.inputs[0].name, "external");
    assert_eq!(graph.output_names, ["external_output"]);
    Ok(())
}

struct Panic;
#[module]
impl ModuleImpl for Panic {
    async fn forward_impl(&self, [_xs]: &[Tensor; 1]) -> Result<Tensor> {
        panic!("intentional module unwind")
    }
}
#[clumsy_compute_macros::test]
async fn automatic_stack_restores_after_wrong_inputs_and_unwinding() -> Result<()> {
    let module = model(false).await?;
    let inputs = [Tensor::from_slice(&[2f32], &[])?];
    assert!(module.capture(&[]).await.is_err());
    assert!(!capture::is_active());
    assert!(panic::catch(async { Panic.capture(&inputs).await }).await.is_err());
    assert!(!capture::is_active());
    assert!(
        capture::with_capture(async {
            let _ = panic::catch(async { Panic.forward(&inputs).await }).await;
            module.forward(&inputs).await
        })
        .await
        .is_err(),
        "a caught module panic cannot produce a successful partial export"
    );
    assert!(
        capture::with_capture(async {
            let _ = module.forward(&[]).await;
            module.forward(&inputs).await
        })
        .await
        .is_err()
    );
    let captured = module.capture(&inputs).await?;
    let graph: GraphConfig = serde_json::from_value(captured.spec.root.config)?;
    assert_eq!(graph.inputs[0].name, "features");
    assert_eq!(graph.output_names, ["prediction"]);
    assert!(!graph.nodes[0].name.contains("Panic"));
    assert!(
        capture::with_capture(async { module.forward_single_t(&inputs[0], true).await })
            .await
            .is_err()
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn automatic_capture_reuses_existing_training_leaves_and_derivatives() -> Result<()> {
    let module = model(true).await?;
    let input = Tensor::from_slice(&[2f32], &[])?.with_grad()?;
    let inputs = [input.clone()];
    let captured = module.capture(&inputs).await?;
    let eager = backward(&captured.output, None, BackwardMode::Detached).await?;
    let loaded = Model::build(
        captured.spec,
        module.scale.store.clone(),
        Device::Cpu,
        &ModuleRegistry::with_builtins()?,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    let output = loaded.forward(&inputs).await?.remove(0);
    let replay = backward(&output, None, BackwardMode::Detached).await?;
    for (tensor, expected) in [(&input, 40f32), (&module.scale.gain, 26f32)] {
        assert_eq!(eager.get(tensor).unwrap().unwrap().as_slice::<f32>()?, [expected]);
        assert_eq!(replay.get(tensor).unwrap().unwrap().as_slice::<f32>()?, [expected]);
    }
    Ok(())
}
