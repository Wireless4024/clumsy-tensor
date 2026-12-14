use clumsy_compute::ops::{
    Add,
    Fma,
    Operation,
    UPowf,
};
use clumsy_nn::*;

#[clumsy_compute_macros::test]
async fn compute_names_define_arity_and_generic_module_ports() -> Result<()> {
    assert_eq!(Add::INPUTS, ["lhs", "rhs"]);
    assert_eq!(Add::INPUTS.len(), 2);
    assert_eq!(UPowf::<f32>::INPUTS, ["base"]);
    assert_eq!(Fma::INPUTS, ["input", "multiplier", "addend"]);
    let registry = ModuleRegistry::with_builtins()?;
    let module = registry
        .load(
            &builtin::unary(UPowf(0.5f32))?,
            VarBuilder::from_store(VarStore::new(), DType::F32, Device::Cpu),
        )
        .await?;
    assert_eq!(module.signature().inputs.iter().collect::<Vec<_>>(), ["base"]);
    assert_eq!(module.signature().outputs.iter().collect::<Vec<_>>(), ["output"]);
    Ok(())
}

struct Pair;
impl Module for Pair {
    type Output = Vec<Tensor>;
    fn signature(&self) -> Signature {
        Signature::named(&["input"], &["same", "squared"])
    }
    async fn forward_into(&self, x: &[Tensor], out: &mut Vec<Tensor>, _: bool) -> Result<()> {
        out.push(x[0].clone());
        out.push(x[0].apply(clumsy_compute::ops::UPowi(2)).await?);
        Ok(())
    }
}
impl SerializableModule for Pair {
    type Config = builtin::Empty;
    const KEY: &'static str = "test.named.pair";
    fn config(&self) -> &Self::Config {
        &builtin::Empty {}
    }
    async fn load(_: Self::Config, _: &ModuleRegistry, _: VarBuilder) -> Result<Self> {
        Ok(Self)
    }
}
#[clumsy_compute_macros::test]
async fn dynamic_graph_names_and_named_connections_roundtrip() -> Result<()> {
    let mut registry = ModuleRegistry::with_builtins()?;
    registry.register::<Pair>()?;
    let config = GraphConfig {
        inputs: vec![InputSpec::new("features")],
        nodes: vec![GraphNode {
            name: "pair".into(),
            module: ModuleSpec::typed::<Pair>(builtin::Empty {})?,
            inputs: vec![ValueRef::input(0)],
        }],
        outputs: vec![ValueRef::port("pair", "squared"), ValueRef::port("pair", "same")],
        output_names: vec!["power".into(), "identity".into()],
        ..GraphConfig::default()
    };
    let model = Model::build(
        ModelSpec::new(ModuleSpec::typed::<Graph>(config.clone())?, DType::F32),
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
    let y = loaded.forward(&[Tensor::from_slice(&[3f32], &[])?]).await?;
    assert_eq!(y[0].as_slice::<f32>()?, [9.]);
    assert_eq!(y[1].as_slice::<f32>()?, [3.]);
    assert_eq!(loaded.signature().inputs.iter().collect::<Vec<_>>(), ["features"]);
    assert_eq!(
        loaded.signature().outputs.iter().collect::<Vec<_>>(),
        ["power", "identity"]
    );
    let cloned = loaded.signature().clone();
    assert_eq!(cloned, model.signature().clone());
    assert_eq!(cloned.outputs[0].as_ptr(), loaded.signature().outputs[0].as_ptr());
    let mut bad = config.clone();
    bad.outputs[0] = ValueRef::port("pair", "absent");
    assert!(
        Model::build(
            ModelSpec::new(ModuleSpec::typed::<Graph>(bad)?, DType::F32),
            VarStore::new(),
            Device::Cpu,
            &registry,
            clumsy_nn::Rng::new(0)
        )
        .await
        .is_err()
    );
    let mut bad = config;
    bad.output_names = vec!["duplicate".into(), "duplicate".into()];
    assert!(
        Model::build(
            ModelSpec::new(ModuleSpec::typed::<Graph>(bad)?, DType::F32),
            VarStore::new(),
            Device::Cpu,
            &registry,
            clumsy_nn::Rng::new(0)
        )
        .await
        .is_err()
    );
    Ok(())
}
#[test]
fn signatures_validate_each_side_independently() {
    assert!(Signature::named(&["input"], &["input"]).validate().is_ok());
    assert!(Signature::named(&["input", "input"], &["output"]).validate().is_err());
    assert!(Signature::named(&[""], &["output"]).validate().is_err());
    assert_eq!(Signature::named(&["a"], &["b"]), Signature::owned(["a"], ["b"]));
}

#[clumsy_compute_macros::test]
async fn scope_macro_does_not_evaluate_names_in_ordinary_forward() -> Result<()> {
    let named = std::cell::Cell::new(0);
    let invoked = std::cell::Cell::new(0);
    let result = clumsy_nn::capture_scope!(
        {
            named.set(named.get() + 1);
            "scope"
        },
        async {
            invoked.set(invoked.get() + 1);
            Ok::<_, clumsy_nn::Error>(7)
        }
    );
    assert_eq!(invoked.get(), 0);
    assert_eq!(named.get(), 0);
    let result = result.await?;
    assert_eq!(result, 7);
    assert_eq!(invoked.get(), 1);
    assert_eq!(named.get(), 0);
    Ok(())
}
