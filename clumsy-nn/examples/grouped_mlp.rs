//! A downstream-style parent group without changing the built-in module catalogue.
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::*;
use clumsy_tensor::bytes::to_le_bytes;

struct Mlp {
    up: Linear,
    down: Linear,
    width: usize,
}
impl Mlp {
    async fn new(width: usize, variables: VarBuilder) -> Result<Self> {
        variables
            .with_group("mlp", async |vb| {
                Ok(Self {
                    up: linear(width, width, vb.pp("up")).await?,
                    down: linear(width, width, vb.pp("down")).await?,
                    width,
                })
            })
            .await
    }
}
impl ModuleImpl for Mlp {
    type Parameters = [Tensor; 1];
    type Output = Tensor;
    fn parameter_names() -> &'static [&'static str] {
        &["input"]
    }
    async fn forward_impl_t(&self, [input]: &Self::Parameters, _: bool) -> Result<Tensor> {
        self.down
            .forward_single(&self.up.forward_single(input).await?.tanh().await?)
            .await
    }
}
impl SerializableModule for Mlp {
    type Config = usize;
    const KEY: &'static str = "example.grouped-mlp";
    fn config(&self) -> &Self::Config {
        &self.width
    }
    async fn load(width: usize, _: &ModuleRegistry, variables: VarBuilder) -> Result<Self> {
        Self::new(width, variables).await
    }
}
#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let output = args
        .next()
        .context("usage: grouped_mlp <new-checkpoint.safetensors> [new-group-report.json]")?;
    let group_output = args.next();
    ensure!(args.next().is_none(), "unexpected argument");
    ensure!(
        !std::path::Path::new(&output).exists(),
        "example will not overwrite an existing checkpoint"
    );
    let mut registry = ModuleRegistry::with_builtins()?;
    registry.register::<Mlp>()?;
    let spec = ModelSpec::new(ModuleSpec::typed::<Mlp>(32)?.scoped("network.mlp"), DType::F32);
    let model = Model::build(spec, VarStore::new(), Device::Cpu, &registry, Rng::new(42)).await?;
    let input = Tensor::from_slice(&[0.25f32; 32], &[1, 32])?;
    let expected = to_le_bytes(&model.forward_single(&input).await?[0]).await?;
    model.save(&output).await?;
    let report = Model::inspect(&output)
        .await?
        .with_groups(model.store().residency_groups()?)?;
    let groups = report.groups.as_ref().context("missing constructor group")?;
    ensure!(
        groups.len() == 1 && groups[0].members.len() == 4,
        "parent must absorb both Linears"
    );
    ensure!(report.reads.payload_bytes == 0, "inspection read tensor payload");
    if let Some(path) = group_output {
        report.write_json(path).await?;
    }
    let loaded = Model::load(&output, Device::Cpu, LoadMode::Inference, &registry).await?;
    ensure!(
        to_le_bytes(&loaded.forward_single(&input).await?[0]).await? == expected,
        "resident reload changed output"
    );
    println!(
        "GROUPED_MLP_PASS group={} members={} physical_bytes={} header_bytes={}",
        groups[0].id,
        groups[0].members.len(),
        report.physical_bytes,
        report.reads.header_bytes
    );
    Ok(())
}
