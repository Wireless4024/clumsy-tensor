//! Export a normal Rust forward with an anonymous constant and later named parameters.
use clumsy_compute::ops::UPowi;
use clumsy_nn::{
    capture,
    *,
};

struct Config {
    initial_gain: f32,
}
struct Network {
    gain: Tensor,
    offset: Tensor,
}
impl Network {
    // The same constructor accepts fresh state or a strict checkpoint builder.
    // A named gain hit bypasses its initialization allocation and fill.
    async fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            gain: vb
                .get_with_hints(&[], "gain", Init::Const(cfg.initial_gain.into()))
                .await?,
            offset: Tensor::from_slice_on(&[0.5f32], &[], vb.device()).await?,
        })
    }
}
#[module(outputs("prediction"))]
impl ModuleImpl for Network {
    async fn forward_impl_t(&self, [features]: &[Tensor; 1], _train: bool) -> Result<Tensor> {
        features
            .mul(&self.gain)
            .await?
            .add(&self.offset)
            .await?
            .apply(UPowi(2))
            .await?
            .add(features)
            .await
    }
}
#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let device = Device::from_env()?;
    let store = VarStore::new();
    let cfg = Config { initial_gain: 3. };
    let vb = VarBuilder::from_store(store.clone(), DType::F32, device.clone());
    let model = Network::new(&cfg, vb).await?;
    let inputs = [Tensor::from_slice_on(&[2f32], &[], &device).await?];
    // The same typed call is used for normal forward and export. The macro's
    // wrapper supplies ports/scopes; builder-created values supply canonical state names.
    let captured = capture::with_capture(async { model.forward(&inputs).await }).await?;
    assert_eq!(
        captured.output.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        [44.25]
    );
    assert_eq!(captured.unnamed_state().len(), 1);
    assert_eq!(captured.unnamed_state()[0].name, "unnamed.0");
    let json = captured.spec.to_json()?;
    store.get_mutable("gain")?.fill(4f32).await?;
    if let Some(path) = std::env::args_os().nth(1) {
        let path = std::path::PathBuf::from(path);
        if let Some(parent) = path.parent().filter(|parent| !parent.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path.with_extension("json"), &json)?;
        // The recipe references unnamed.0; this helper includes its captured
        // constant snapshot and the store's current gain without another forward.
        captured.save_with_state(&store, &path).await?;
    }
    let registry = ModuleRegistry::with_builtins()?;
    let replay = captured
        .into_model(store, device.clone(), &registry, Rng::new(0))
        .await?;
    let loaded = Model::from_safetensors(
        &replay.to_safetensors().await?,
        device.clone(),
        LoadMode::Inference,
        &registry,
    )
    .await?;
    assert_eq!(
        loaded.forward(&inputs).await?[0]
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [74.25]
    );
    // A concrete model is reconstructed with the identical constructor. Strict
    // lookup rejects missing checkpoint weights rather than replacing them.
    let vb = VarBuilder::from_existing(loaded.store().clone(), DType::F32, device.clone());
    let concrete = Network::new(&cfg, vb).await?;
    assert!(concrete.gain.shares_storage(&loaded.store().get("gain")?));
    assert_eq!(
        concrete
            .forward(&inputs)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [74.25]
    );
    device.synchronize().await?;
    println!("CAPTURE_FORWARD_PASS observed=44.25 later_weights=74.25 unnamed_constants=1 named_ports=true");
    Ok(())
}
