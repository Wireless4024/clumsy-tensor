use clumsy_compute::ops::{
    Gelu,
    GeluVariant,
};
use clumsy_nn::*;
use clumsy_tensor::bytes::to_le_bytes;

struct Layer(Option<Gelu>);
#[module]
impl ModuleImpl for Layer {
    async fn forward_impl_t(&self, [input]: &[Tensor; 1], _: bool) -> Result<Tensor> {
        match self.0 {
            Some(op) => input.apply(op).await,
            None => input.gelu().await,
        }
    }
}

#[clumsy_compute_macros::test]
async fn gelu_conveniences_capture_one_operation_and_replay_its_configuration() -> Result<()> {
    let input = Tensor::from_slice(&[-3f32, -1., -0., 0., 1., 3.], &[6])?;
    for variant in [GeluVariant::Full, GeluVariant::Tanh, GeluVariant::Quick] {
        let op = Gelu::new(variant);
        let captured = capture::with_capture(async { Layer(Some(op)).forward_single(&input).await }).await?;
        let json = captured.spec.to_json()?;
        assert_eq!(json.matches("clumsy.math.gelu").count(), 1);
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
        assert!(json.contains(match variant {
            GeluVariant::Full => "full",
            GeluVariant::Tanh => "tanh",
            GeluVariant::Quick => "quick",
        }));
        assert!(!json.contains("bounded_abs"));
    }
    let captured = capture::with_capture(async { Layer(None).forward_single(&input).await }).await?;
    let json = captured.spec.to_json()?;
    assert_eq!(json.matches("clumsy.math.gelu").count(), 1);
    assert!(json.contains("tanh") && !json.contains("general"));
    Ok(())
}
