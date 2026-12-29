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
async fn captured_fma_replays_tensor_and_reference_dtypes_with_the_recorded_policy() -> Result<()> {
    use clumsy_tensor::operation::{
        invoke,
        pointwise::Ternary,
    };
    let op = ops::Fma(ops::Policy::Full);
    let x = Tensor::from_slice(&[1.25f32, -2.], &[2])?;
    let multiplier = Tensor::from_slice(&[3f32], &[])?;
    let addend = Tensor::from_slice(&[0.5f32, 4.], &[2])?;
    let captured = capture::with_capture(async {
        capture::input("x", &x)?;
        capture::input("m", &multiplier)?;
        capture::input("a", &addend)?;
        let inputs = [x.clone(), multiplier.clone(), addend.clone()];
        let narrow = async |dtype| -> Result<[Tensor; 3]> {
            Ok([
                x.to_dtype(dtype).await?,
                multiplier.to_dtype(dtype).await?,
                addend.to_dtype(dtype).await?,
            ])
        };
        Ok([
            invoke(op, &inputs).await?,
            invoke(Ternary::<clumsy_compute::F16, _>::new(op), &narrow(DType::F16).await?).await?,
            invoke(Ternary::<clumsy_compute::BF16, _>::new(op), &narrow(DType::BF16).await?).await?,
            invoke(op, &narrow(DType::F8E4M3FN).await?).await?,
        ])
    })
    .await?;
    let graph: GraphConfig = serde_json::from_value(captured.spec.root.config.clone())?;
    let fma = builtin::TensorOp::<_, 3>::new(op).spec()?;
    assert_eq!(graph.nodes.iter().filter(|n| n.module == fma).count(), 4);
    check_replay(captured.spec, &[x, multiplier, addend], &captured.output).await
}

#[clumsy_compute_macros::test]
async fn pointwise_recipes_load_without_per_operation_registration() -> Result<()> {
    use ops::backward::recipe::{
        DerivativeExp,
        DerivativeSign,
    };
    let inputs = [
        Tensor::from_slice(&[0.25f32, 0.75], &[2])?,
        Tensor::from_slice(&[2f32], &[])?,
        Tensor::from_slice(&[6u32, 3], &[2])?,
        Tensor::from_slice(&[1u32], &[])?,
        Tensor::from_slice(&[2f32], &[])?.to_dtype(DType::DECIMAL128).await?,
    ];
    let captured = capture::with_capture(async {
        for (name, input) in ["x", "y", "bits", "shift", "decimal"].into_iter().zip(&inputs) {
            capture::input(name, input)?;
        }
        let [x, y, bits, shift, decimal] = &inputs;
        Ok(vec![
            bits.bitand(shift).await?,
            bits.bitor(shift).await?,
            bits.bitxor(shift).await?,
            bits.shl(shift).await?,
            bits.shr(shift).await?,
            bits.apply(ops::Not).await?,
            bits.apply(ops::Affine { mul: 3u32, add: 1 }).await?,
            x.maximum(y).await?,
            x.minimum(y).await?,
            x.eq(y).await?,
            x.ne(y).await?,
            x.lt(y).await?,
            x.le(y).await?,
            x.gt(y).await?,
            x.ge(y).await?,
            x.map_binary(y, &ops::Powf).await?,
            x.apply(ops::Erf).await?,
            x.apply(ops::NormCdf).await?,
            x.apply(ops::Asin).await?,
            x.apply(ops::Log1p).await?,
            x.apply(ops::Log10).await?,
            x.apply(ops::Affine { mul: -2f32, add: 0.25 })
                .await?
                .apply(ops::Elu(0.75f32))
                .await?,
            x.apply(DerivativeExp::Accurate).await?,
            x.apply(DerivativeSign).await?,
            y.apply(ops::Gamma).await?,
            y.apply(ops::LogGammaCoefficient(1)).await?,
            y.apply(ops::Polygamma(1)).await?,
            decimal.apply(ops::Exp2).await?,
            decimal.apply(ops::Expm1).await?,
            decimal.apply(ops::Cbrt).await?,
            decimal.apply(ops::Log2).await?,
            decimal.apply(ops::TanhSlope).await?,
            decimal
                .apply(ops::ZetaCoefficient {
                    order: 0,
                    deflated: false,
                })
                .await?,
        ])
    })
    .await?;
    check_replay(captured.spec, &inputs, &captured.output).await
}

async fn check_replay(spec: ModelSpec, inputs: &[Tensor], expected: &[Tensor]) -> Result<()> {
    let registry = ModuleRegistry::with_builtins()?;
    let model = Model::from_json(&spec.to_json()?, VarStore::new(), Device::Cpu, &registry, Rng::new(0)).await?;
    let outputs = model.forward(inputs).await?;
    assert_eq!(outputs.len(), expected.len());
    for (output, reference) in outputs.iter().zip(expected) {
        assert_eq!(output.dtype(), reference.dtype());
        assert_eq!(output.shape(), reference.shape());
        assert_eq!(to_le_bytes(output).await?, to_le_bytes(reference).await?);
    }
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
