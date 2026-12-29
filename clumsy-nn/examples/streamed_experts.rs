//! Deterministic expert traversal; this is not a production MoE router.
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::*;

struct Expert {
    a: Linear,
    b: Linear,
    group: Option<ExecutionGroup>,
}
impl Expert {
    async fn new(width: usize, vb: VarBuilder) -> Result<Self> {
        vb.with_group("expert", async |vb| {
            Ok(Self {
                a: linear(width, width, vb.pp("a")).await?,
                b: linear(width, width, vb.pp("b")).await?,
                group: vb.execution_group()?,
            })
        })
        .await
    }
}
impl ModuleImpl for Expert {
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
        .context("usage: streamed_experts <weights> <width> <expert-count> <cache-bytes> [export-directory]")?;
    let width = args.next().context("missing width")?.parse::<usize>()?;
    let count = args.next().context("missing expert count")?.parse::<usize>()?;
    let budget = args.next().context("missing cache byte budget")?.parse::<u64>()?;
    let export = args.next();
    ensure!(
        args.next().is_none() && count != 0,
        "unexpected arguments or empty expert list"
    );
    let owner = Device::from_env()?;
    let placement = Placement::new(
        SourceArchive::open(path).await?,
        vec![PlacementOwner::new("compute", owner, budget)],
    )?;
    let vb = placement.builder(DType::F32)?;
    let mut experts = Vec::with_capacity(count);
    for i in 0..count {
        experts.push(Expert::new(width, vb.pp(format!("experts.{i}"))).await?);
    }
    placement.resolve(Some(&PlacementProfile {
        default_residency: Residency::Streamed,
        ..Default::default()
    }))?;
    let input = Tensor::from_slice(&vec![0.25f32; width], &[1, width])?;
    for round in 0..3 {
        for (i, expert) in experts.iter().enumerate() {
            let output = expert.forward_single(&input).await?.to_device(&Device::Cpu).await?;
            println!(
                "round {round}, expert {i}, output sum {}",
                output.as_slice::<f32>()?.iter().sum::<f32>()
            );
        }
    }
    println!("{}", serde_json::to_string_pretty(&placement.stats()?)?);
    placement.trim_evictable().await?;
    if let Some(directory) = export {
        let report = placement
            .export(
                directory,
                ExportRequest::Shards {
                    options: ExportOptions::default(),
                    metadata: &Default::default(),
                },
            )
            .await?;
        println!("Exported {} tensors into {} shards", report.tensors, report.shards);
    }
    Ok(())
}
