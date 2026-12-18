use clumsy_nn::*;
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::{
    Sigmoid,
    SigmoidVariant,
    Silu,
    SiluVariant,
    Tanh,
    TanhVariant,
};

struct Layer {
    sigmoid: Option<Sigmoid>,
    silu: Option<Silu>,
    tanh: Option<Tanh>,
}
#[module]
impl ModuleImpl for Layer {
    async fn forward_impl_t(&self, [input]: &[Tensor; 1], _: bool) -> Result<Tensor> {
        let x = match self.sigmoid {
            Some(op) => input.apply(op).await,
            None => input.sigmoid().await,
        }?;
        let x = match self.silu {
            Some(op) => x.apply(op).await,
            None => x.silu().await,
        }?;
        match self.tanh {
            Some(op) => x.apply(op).await,
            None => x.tanh().await,
        }
    }
}

async fn check(device: &Device) -> Result<()> {
    let input = Tensor::from_slice(&[-3f32, -1., -0., 0., 1., 3.], &[2, 3])?
        .to_device(device)
        .await?;
    let registry = ModuleRegistry::with_builtins()?;
    let sigmoid = [
        None,
        Some(Sigmoid::default()),
        Some(Sigmoid::new(SigmoidVariant::Accurate)),
    ];
    let silu = [None, Some(Silu::default()), Some(Silu::new(SiluVariant::Accurate))];
    for sigmoid in sigmoid {
        for silu in silu {
            for tanh in [None, Some(Tanh::default()), Some(Tanh::new(TanhVariant::Accurate))] {
                let layer = Layer { sigmoid, silu, tanh };
                let captured = capture::with_capture(async { layer.forward_single(&input).await }).await?;
                let graph: GraphConfig = serde_json::from_value(captured.spec.root.config.clone())?;
                assert_eq!(graph.nodes.len(), 3, "conveniences must not add wrapper nodes");
                let expected = [
                    (
                        "clumsy.math.sigmoid",
                        3,
                        serde_json::to_value(sigmoid.unwrap_or_default())?,
                    ),
                    ("clumsy.math.silu", 3, serde_json::to_value(silu.unwrap_or_default())?),
                    ("clumsy.math.tanh", 2, serde_json::to_value(tanh.unwrap_or_default())?),
                ];
                for (node, (kind, version, config)) in graph.nodes.iter().zip(expected) {
                    assert_eq!(node.module.kind, kind);
                    assert_eq!(node.module.version, version);
                    assert_eq!(node.module.config, config);
                }
                let json = captured.spec.to_json()?;
                let restored = Model::from_json(&json, VarStore::new(), device.clone(), &registry, Rng::new(0)).await?;
                assert_eq!(
                    to_le_bytes(&restored.forward_single(&input).await?[0]).await?,
                    to_le_bytes(&captured.output).await?
                );
            }
        }
    }
    device.synchronize().await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_activation_conveniences_capture_and_replay_configuration() -> Result<()> {
    check(&Device::Cpu).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA; execute explicitly"]
async fn cuda_activation_conveniences_capture_and_replay_configuration() -> Result<()> {
    check(&Device::cuda(0)?).await
}
