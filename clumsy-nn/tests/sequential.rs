use clumsy_compute::ops::{
    UAdd,
    UMul,
};
use clumsy_nn::*;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use std::{
    cell::Cell,
    rc::Rc,
};

#[clumsy_compute_macros::test]
async fn empty_chain_preserves_the_input_and_checks_arity() -> Result<()> {
    let model = seq();
    assert!(model.is_empty());
    assert_eq!(model.len(), 0);
    let input = Tensor::from_slice(&[2f32], &[])?;
    let output = model.forward_single(&input).await?;
    assert!(output.shares_storage(&input));
    assert!(model.forward(&[]).await.is_err());
    assert!(model.forward(&[input.clone(), input]).await.is_err());
    Ok(())
}

struct Mode {
    calls: Rc<Cell<usize>>,
}

#[module]
impl ModuleImpl for Mode {
    async fn forward_impl_t(&self, [input]: &[Tensor; 1], train: bool) -> Result<Tensor> {
        self.calls.set(self.calls.get() + 1);
        input.apply(UMul(if train { 3f32 } else { 2f32 })).await
    }
}

#[clumsy_compute_macros::test]
async fn chain_preserves_order_and_mode_for_local_and_nested_modules() -> Result<()> {
    let calls = Rc::new(Cell::new(0));
    let inner = seq()
        .add(Mode { calls: calls.clone() })
        .add(builtin::Unary::new(UAdd(1f32)));
    let model = seq().add(inner).add(Mode { calls: calls.clone() });
    assert_eq!(model.len(), 2);
    assert!(!model.is_empty());
    let input = Tensor::from_slice(&[2f32], &[])?;
    for (train, expected) in [(false, 10.), (true, 21.), (false, 10.)] {
        assert_eq!(
            model.forward_single_t(&input, train).await?.as_slice::<f32>()?,
            [expected]
        );
    }
    assert_eq!(calls.get(), 6);
    Ok(())
}

async fn network(vb: VarBuilder) -> Result<Sequential> {
    Ok(seq()
        .add(linear(1, 2, vb.pp("hidden")).await?)
        .add(builtin::Relu::default())
        .add(linear(2, 1, vb.pp("output")).await?))
}

#[clumsy_compute_macros::test]
async fn named_layers_keep_gradients_live_restore_and_capture() -> Result<()> {
    let store = VarStore::for_training()?;
    for (name, values, shape) in [
        ("hidden.weight", &[2f32, 3.][..], &[2, 1][..]),
        ("hidden.bias", &[1f32, -1.], &[2]),
        ("output.weight", &[4f32, -2.], &[1, 2]),
        ("output.bias", &[0.5f32], &[1]),
    ] {
        store.insert_parameter(name, TensorMut::from_slice(values, shape)?)?;
    }
    let model = network(VarBuilder::from_existing(store.clone(), DType::F32, Device::Cpu)).await?;
    let input = Tensor::from_slice(&[2f32], &[1, 1])?.with_grad()?;
    let prediction = model.forward_single_t(&input, true).await?;
    assert_eq!(prediction.as_slice::<f32>()?, [10.5]);
    let gradients = backward(&prediction.sum(.., false).await?, None, BackwardMode::Detached).await?;
    assert_eq!(gradients.get(&input)?.unwrap().as_slice::<f32>()?, [2.]);
    let parameters = store.parameters();
    assert_eq!(
        parameters.iter().map(|parameter| parameter.name()).collect::<Vec<_>>(),
        ["hidden.bias", "hidden.weight", "output.bias", "output.weight"]
    );
    for (name, expected) in [
        ("hidden.weight", &[8f32, -4.][..]),
        ("hidden.bias", &[4f32, -2.]),
        ("output.weight", &[5f32, 5.]),
        ("output.bias", &[1f32]),
    ] {
        assert_eq!(gradients.get(&store.get(name)?)?.unwrap().as_slice::<f32>()?, expected);
    }

    let bytes = store.to_safetensors().await?;
    store.get_mutable("output.bias")?.fill(2.5f32).await?;
    assert_eq!(model.forward_single(&input).await?.as_slice::<f32>()?, [12.5]);
    store.restore_safetensors(&bytes).await?;
    assert_eq!(model.forward_single(&input).await?.as_slice::<f32>()?, [10.5]);
    let restored = VarStore::from_safetensors(&bytes, Device::Cpu, LoadMode::Inference).await?;
    let loaded = network(VarBuilder::from_existing(restored, DType::F32, Device::Cpu)).await?;
    assert_eq!(loaded.forward_single(&input).await?.as_slice::<f32>()?, [10.5]);

    let captured = model.capture(std::slice::from_ref(&input)).await?;
    let graph: GraphConfig = serde_json::from_value(captured.spec.root.config.clone())?;
    assert_eq!(graph.inputs.len(), 1);
    assert_eq!(graph.outputs.len(), 1);
    assert_eq!(graph.state.len(), 4);
    let replay = Model::build(
        captured.spec,
        store,
        Device::Cpu,
        &ModuleRegistry::with_builtins()?,
        Rng::new(0),
    )
    .await?;
    assert_eq!(replay.forward_single(&input).await?[0].as_slice::<f32>()?, [10.5]);
    Ok(())
}
