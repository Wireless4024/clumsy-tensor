//! Caller-owned devices and an explicitly selected external profile over plain weights.
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::*;

struct Mlp {
    a: Linear,
    b: Linear,
    group: Option<ExecutionGroup>,
}
impl Mlp {
    async fn new(width: usize, vb: VarBuilder) -> Result<Self> {
        vb.with_group("mlp", async |vb| {
            Ok(Self {
                a: linear(width, width, vb.pp("a")).await?,
                b: linear(width, width, vb.pp("b")).await?,
                group: vb.execution_group()?,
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
    fn execution_group(&self) -> Option<&ExecutionGroup> {
        self.group.as_ref()
    }
    async fn forward_impl_t(&self, [input]: &Self::Parameters, train: bool) -> Result<Tensor> {
        self.b
            .forward_single_t(&self.a.forward_single_t(input, train).await?, train)
            .await
    }
}
#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .context("usage: placed_mlp <weights> <width> <prefix> <inspect|run> [selected-profile.json]")?;
    let width = args.next().context("missing width")?.parse::<usize>()?;
    let prefix = args.next().context("missing prefix")?;
    let mode = args.next().context("missing inspect/run mode")?;
    ensure!(mode == "inspect" || mode == "run", "expected inspect or run");
    let profile = match args.next() {
        Some(path) => Some(PlacementProfile::load(path).await?),
        None => None,
    };
    ensure!(args.next().is_none(), "unexpected argument");
    let primary = Device::from_env()?;
    // Demonstration caps, not free-memory discovery. Applications supply actual
    // owner budgets and reserve separate space for activations/workspace/staging.
    let mut owners = vec![PlacementOwner::new("primary", primary.clone(), 64 << 20)];
    if !primary.same_device(&Device::Cpu) {
        owners.push(PlacementOwner::new("host", Device::Cpu, 64 << 20));
    }
    let placement = Placement::new(SourceArchive::open(path).await?, owners)?;
    let network = Mlp::new(width, placement.builder(DType::F32)?.pp(prefix)).await?;
    let report = placement.resolve(profile.as_ref())?;
    ensure!(
        placement.stats()?.source.payload_bytes == 0,
        "construction/resolution read weights"
    );
    println!("{}", report.to_json()?);
    if mode == "inspect" {
        return Ok(());
    }
    placement.materialize_resident().await?;
    let input = Tensor::from_slice(&vec![0.25f32; width], &[1, width])?;
    let output = network.forward_single(&input).await?;
    println!(
        "output={}\nstats={}",
        output.to_device(&Device::Cpu).await?,
        serde_json::to_string(&placement.stats()?)?
    );
    Ok(())
}
