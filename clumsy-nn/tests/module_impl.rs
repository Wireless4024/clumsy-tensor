use clumsy_compute::ops::{
    UAdd,
    UMul,
    UPowi,
};
use clumsy_nn::*;
use std::cell::Cell;

struct Transformer {
    seen: Cell<[usize; 2]>,
}
#[module]
impl ModuleImpl for Transformer {
    async fn forward_impl(&self, [xs, arg]: &[Tensor; 2]) -> Result<Tensor> {
        self.seen
            .set([std::ptr::from_ref(xs).addr(), std::ptr::from_ref(arg).addr()]);
        xs.add(arg).await
    }
}
#[clumsy_compute_macros::test]
async fn destructured_parameters_derive_names_and_borrow_the_original_elements() -> Result<()> {
    let module = Transformer {
        seen: Cell::new([0; 2]),
    };
    let inputs = [Tensor::from_slice(&[2f32], &[])?, Tensor::from_slice(&[3f32], &[])?];
    let output: Tensor = module.forward(&inputs).await?;
    assert_eq!(output.as_slice::<f32>()?, [5.]);
    assert_eq!(
        module.seen.get(),
        [
            std::ptr::from_ref(&inputs[0]).addr(),
            std::ptr::from_ref(&inputs[1]).addr()
        ]
    );
    assert_eq!(Transformer::parameter_names(), ["xs", "arg"]);
    assert_eq!(Transformer::parameter_count(), 2);
    assert_eq!(module.signature(), Signature::named(&["xs", "arg"], &["output"]));
    let error = module.forward_single(&inputs[0]).await.unwrap_err().to_string();
    assert!(
        error.contains("xs") && error.contains("arg") && error.contains("got 1"),
        "{error}"
    );
    let dynamic = DynModule::new(module);
    let mut result = Vec::with_capacity(1);
    dynamic.forward_into(&inputs, &mut result, false).await?;
    assert_eq!(result[0].as_slice::<f32>()?, [5.]);
    let error = dynamic.forward_single(&inputs[0]).await.unwrap_err().to_string();
    assert!(error.contains("xs") && error.contains("arg"), "{error}");
    assert!(result[0].as_slice::<f32>()?.iter().all(|x| *x == 5.));
    Ok(())
}

struct Pair;
#[module(outputs("same", "squared"))]
impl ModuleImpl for Pair {
    async fn forward_impl(&self, [xs]: &[Tensor; 1]) -> Result<[Tensor; 2]> {
        Ok([xs.clone(), xs.apply(UPowi(2)).await?])
    }
}
impl SerializableModule for Pair {
    type Config = builtin::Empty;
    const KEY: &'static str = "test.typed.pair";
    fn config(&self) -> &Self::Config {
        &builtin::Empty {}
    }
    async fn load(_: Self::Config, _: &ModuleRegistry, _: VarBuilder) -> Result<Self> {
        Ok(Self)
    }
}
#[clumsy_compute_macros::test]
async fn array_results_stay_typed_and_move_into_dynamic_outputs() -> Result<()> {
    let inputs = [Tensor::from_slice(&[3f32], &[])?];
    let [same, squared]: [Tensor; 2] = Pair.forward_single(&inputs[0]).await?;
    assert!(same.shares_storage(&inputs[0]));
    assert_eq!(squared.as_slice::<f32>()?, [9.]);
    let mut outputs = Vec::with_capacity(2);
    Pair.forward_into(&inputs, &mut outputs, false).await?;
    assert!(outputs[0].shares_storage(&inputs[0]));
    assert_eq!(outputs[1].as_slice::<f32>()?, [9.]);
    let mut registry = ModuleRegistry::with_builtins()?;
    registry.register::<Pair>()?;
    let model = Model::build(
        ModelSpec::new(ModuleSpec::typed::<Pair>(builtin::Empty {})?, DType::F32),
        VarStore::new(),
        Device::Cpu,
        &registry,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    let loaded = Model::from_safetensors(
        &model.to_safetensors().await?,
        Device::Cpu,
        LoadMode::Inference,
        &registry,
    )
    .await?;
    assert_eq!(
        loaded.signature().outputs.iter().collect::<Vec<_>>(),
        ["same", "squared"]
    );
    assert_eq!(loaded.forward_single(&inputs[0]).await?[1].as_slice::<f32>()?, [9.]);
    Ok(())
}

struct Mode;
#[module]
impl ModuleImpl for Mode {
    async fn forward_impl(&self, [xs]: &[Tensor; 1], train: bool) -> Result<Tensor> {
        xs.apply(UMul(if train { 3f32 } else { 2f32 })).await
    }
}
struct Offset<const N: u32>;
#[module]
impl<const N: u32> ModuleImpl for Offset<N> {
    async fn forward_impl(&self, [xs]: &[Tensor; 1]) -> Result<Tensor> {
        xs.apply(UAdd(N)).await
    }
}
#[clumsy_compute_macros::test]
async fn optional_training_argument_and_generic_impl_share_the_same_body() -> Result<()> {
    let inputs = [Tensor::from_slice(&[2f32], &[])?];
    assert_eq!(Mode.forward_single(&inputs[0]).await?.as_slice::<f32>()?, [4.]);
    assert_eq!(Mode.forward_single_t(&inputs[0], true).await?.as_slice::<f32>()?, [6.]);
    let dynamic = DynModule::new(Mode);
    assert_eq!(
        dynamic.forward_single_t(&inputs[0], true).await?[0].as_slice::<f32>()?,
        [6.]
    );
    assert_eq!(
        Offset::<3>
            .forward(&[Tensor::from_slice(&[2u32], &[])?])
            .await?
            .as_slice::<u32>()?,
        [5]
    );
    Ok(())
}

struct NoInputs;
#[module]
impl ModuleImpl for NoInputs {
    async fn forward_impl(&self, []: &[Tensor; 0]) -> Result<[Tensor; 0]> {
        Ok([])
    }
}
#[clumsy_compute_macros::test]
async fn empty_fixed_ports_are_valid_without_allocating_a_result_vector() -> Result<()> {
    let outputs: [Tensor; 0] = NoInputs.forward(&[]).await?;
    assert!(outputs.is_empty());
    assert_eq!(NoInputs::parameter_count(), 0);
    assert!(DynModule::new(NoInputs).forward(&[], false).await?.is_empty());
    Ok(())
}

struct LazyState {
    store: VarStore,
    visits: Cell<usize>,
}
impl LazyState {
    fn state(&self) -> &VarStore {
        self.visits.set(self.visits.get() + 1);
        &self.store
    }
}
#[module(state = self.state())]
impl ModuleImpl for LazyState {
    async fn forward_impl(&self, [xs]: &[Tensor; 1]) -> Result<Tensor> {
        Ok(xs.clone())
    }
}
#[clumsy_compute_macros::test]
async fn state_expression_is_not_evaluated_during_normal_forward() -> Result<()> {
    let module = LazyState {
        store: VarStore::new(),
        visits: Cell::new(0),
    };
    let inputs = [Tensor::from_slice(&[7u32], &[])?];
    for _ in 0..100 {
        assert!(module.forward_single(&inputs[0]).await?.shares_storage(&inputs[0]));
    }
    assert_eq!(module.visits.get(), 0);
    {
        let captured = module.capture(&inputs).await?;
        assert_eq!(module.visits.get(), 1);
        assert_eq!(captured.output.as_slice::<u32>()?, [7]);
    }
    Ok(())
}
