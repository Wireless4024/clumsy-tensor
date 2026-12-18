//! NN binds operations; identities and parameter formats belong to compute.
use clumsy_compute::ops::{
    self,
    Operation,
    OperationConfig,
    UnaryOp,
};
use clumsy_nn::*;
use clumsy_tensor::bytes::to_le_bytes;

#[clumsy_compute_macros::test]
async fn concrete_compute_configs_use_the_same_builtin_graph_format() -> Result<()> {
    let registry = ModuleRegistry::with_builtins()?;
    for (spec, expected) in [
        (builtin::unary(ops::UPowf(0.5f64))?, 2.),
        (builtin::unary(ops::UMul(3f64))?, 12.),
        (builtin::unary(ops::UPowi(3))?, 64.),
    ] {
        let model = Model::build(
            ModelSpec::new(spec, DType::F64),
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
            loaded.forward(&[Tensor::from_slice(&[4f64], &[])?]).await?[0].as_slice::<f64>()?,
            [expected]
        );
    }
    assert_eq!(builtin::unary(ops::UAdd(0.5f32))?, builtin::uadd(0.5f32)?);
    assert_eq!(builtin::unary(ops::UPowf(0.5f64))?, builtin::upowf(0.5f64)?);
    assert_eq!(builtin::binary(ops::Add)?, builtin::Add::default().spec()?);
    assert!(builtin::binary(ops::Fma::default()).is_err());
    Ok(())
}
#[clumsy_compute_macros::test]
async fn reloaded_power_keeps_f32_exponents_for_narrow_inputs() -> Result<()> {
    let registry = ModuleRegistry::with_builtins()?;
    let exponent = f32::from_bits(0x3f000123);
    let spec = builtin::upowf(exponent)?;
    assert_eq!(
        serde_json::from_value::<builtin::ScalarConfig>(spec.config.clone())?.value,
        Literal::from(exponent)
    );
    macro_rules! check {
        ($ty:ty) => {{
            let x = Tensor::from_slice(&[<$ty>::from_f32(4.)], &[1])?;
            let model = Model::build(
                ModelSpec::new(spec.clone(), x.dtype()),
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
            assert_eq!(loaded.spec(), model.spec());
            assert_eq!(
                to_le_bytes(&loaded.forward(std::slice::from_ref(&x)).await?[0]).await?,
                to_le_bytes(&x.powf(exponent).await?).await?
            );
        }};
    }
    check!(clumsy_compute::F16);
    check!(clumsy_compute::BF16);
    check!(clumsy_compute::F8E4M3FN);
    check!(clumsy_compute::F8E5M2);
    let wrong = builtin::upowf(0.5f64)?;
    let model = Model::build(
        ModelSpec::new(wrong, DType::F32),
        VarStore::new(),
        Device::Cpu,
        &registry,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    assert!(model.forward(&[Tensor::from_slice(&[4f32], &[1])?]).await.is_err());
    Ok(())
}
#[clumsy_compute_macros::test]
async fn another_compute_op_requires_only_generic_adapter_registration() -> Result<()> {
    let mut registry = ModuleRegistry::new();
    registry.register::<builtin::Binary<ops::BitXor>>()?;
    let model = Model::build(
        ModelSpec::new(builtin::binary(ops::BitXor)?, DType::U32),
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
    let out = loaded
        .forward(&[Tensor::from_slice(&[6u32], &[])?, Tensor::from_slice(&[3u32], &[])?])
        .await?;
    assert_eq!(out[0].as_slice::<u32>()?, [5]);
    Ok(())
}
#[derive(Clone, Copy)]
struct Custom(f32);
impl UnaryOp<f32> for Custom {
    type Output = f32;
    fn scalar(&self, x: f32) -> f32 {
        x + self.0
    }
}
impl Operation for Custom {
    const KEY: &'static str = "test.custom.compute";
    const INPUTS: &'static [&'static str] = &["input"];
}
impl OperationConfig for Custom {
    type Config = ops::ScalarConfig;
    type Error = clumsy_compute::LiteralError;
    fn config(&self) -> Self::Config {
        ops::ScalarConfig { value: self.0.into() }
    }
    fn from_config(config: Self::Config) -> std::result::Result<Self, Self::Error> {
        Ok(Self(config.value.get::<f32>()?.abs()))
    }
}
#[clumsy_compute_macros::test]
async fn custom_compute_operation_needs_no_handwritten_nn_module() -> Result<()> {
    let mut registry = ModuleRegistry::new();
    registry.register::<builtin::Unary<Custom>>()?;
    let config = ops::ScalarConfig { value: (-3f32).into() };
    let module = builtin::Unary::<Custom>::load(
        config,
        &registry,
        VarBuilder::from_store(VarStore::new(), DType::F32, Device::Cpu),
    )
    .await?;
    assert_eq!(
        module.config(),
        &config,
        "operation normalization must not replace the input configuration"
    );
    assert_eq!(module.spec()?, ModuleSpec::typed::<builtin::Unary<Custom>>(config)?);
    let model = Model::build(
        ModelSpec::new(module.spec()?, DType::F32),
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
        loaded.forward(&[Tensor::from_slice(&[2f32], &[])?]).await?[0].as_slice::<f32>()?,
        [5.]
    );
    Ok(())
}
