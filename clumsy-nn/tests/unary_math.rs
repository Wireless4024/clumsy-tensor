use clumsy_compute::ops;
use clumsy_nn::*;
use clumsy_tensor::bytes::to_le_bytes;

struct Network;
#[module]
impl ModuleImpl for Network {
    async fn forward_impl_t(&self, [input]: &[Tensor; 1], _: bool) -> Result<Tensor> {
        input
            .apply(ops::Identity)
            .await?
            .apply(ops::Neg)
            .await?
            .apply(ops::Abs)
            .await?
            .apply(ops::Exp)
            .await?
            .apply(ops::Log)
            .await?
            .sqrt()
            .await?
            .apply(ops::Rsqrt::default())
            .await?
            .apply(ops::Recip::default())
            .await?
            .apply(ops::Sigmoid::new(ops::SigmoidVariant::Accurate))
            .await?
            .apply(ops::Silu::new(ops::SiluVariant::Accurate))
            .await?
            .apply(ops::Tanh::new(ops::TanhVariant::Accurate))
            .await?
            .apply(ops::Gelu::new(ops::GeluVariant::Quick))
            .await?
            .apply(ops::Sin)
            .await?
            .apply(ops::Cos)
            .await?
            .apply(ops::Relu)
            .await?
            .apply(ops::Ceil)
            .await?
            .apply(ops::Floor)
            .await?
            .apply(ops::Round::default())
            .await?
            .apply(ops::Sign)
            .await
    }
}
#[clumsy_compute_macros::test]
async fn unary_identities_round_trip_through_the_builtin_registry() -> Result<()> {
    let input = Tensor::from_slice(&[0.25f32, 1., 2., 4.], &[4])?;
    let captured = capture::with_capture(async { Network.forward_single(&input).await }).await?;
    let json = captured.spec.to_json()?;
    let restored = Model::from_json(
        &json,
        VarStore::new(),
        Device::Cpu,
        &ModuleRegistry::with_builtins()?,
        Rng::new(0),
    )
    .await?;
    assert_eq!(
        to_le_bytes(&restored.forward_single(&input).await?[0]).await?,
        to_le_bytes(&captured.output).await?
    );
    for name in [
        "identity", "neg", "abs", "exp", "log", "sqrt", "rsqrt", "recip", "sigmoid", "silu", "tanh", "gelu", "sin",
        "cos", "relu", "ceil", "floor", "round", "sign",
    ] {
        assert!(
            json.contains(&format!("clumsy.math.{name}")),
            "missing captured identity {name}"
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn configured_rounding_reciprocal_and_roots_round_trip_through_capture() -> Result<()> {
    struct Configured(ops::RoundMode, ops::Policy);
    #[module]
    impl ModuleImpl for Configured {
        async fn forward_impl_t(&self, [input]: &[Tensor; 1], _: bool) -> Result<Tensor> {
            input
                .round_with(self.0)
                .await?
                .recip_with(self.1)
                .await?
                .apply(ops::Sqrt(self.1))
                .await?
                .apply(ops::Rsqrt(self.1))
                .await
        }
    }
    let input = Tensor::from_slice(&[1.5f32, 2.5, 3.5, 4.25], &[4])?;
    for mode in [
        ops::RoundMode::NearestEven,
        ops::RoundMode::NearestAway,
        ops::RoundMode::TowardZero,
        ops::RoundMode::Up,
        ops::RoundMode::Down,
    ] {
        for policy in [ops::Policy::Full, ops::Policy::Approx] {
            let model = Configured(mode, policy);
            let captured = capture::with_capture(async { model.forward_single(&input).await }).await?;
            let json = captured.spec.to_json()?;
            let restored = Model::from_json(
                &json,
                VarStore::new(),
                Device::Cpu,
                &ModuleRegistry::with_builtins()?,
                Rng::new(0),
            )
            .await?;
            assert_eq!(
                to_le_bytes(&restored.forward_single(&input).await?[0]).await?,
                to_le_bytes(&captured.output).await?
            );
            assert!(json.contains("mode") && json.contains("policy"));
        }
    }
    Ok(())
}
