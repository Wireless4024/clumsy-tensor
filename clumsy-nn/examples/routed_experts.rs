//! A caller-supplied host router result driving custom grouped expert MLPs.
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
    async fn forward_impl_t(&self, [x]: &Self::Parameters, train: bool) -> Result<Tensor> {
        self.b
            .forward_single_t(&self.a.forward_single_t(x, train).await?.sqr().await?, train)
            .await
    }
}
#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .context("usage: routed_experts <weights> <width> <expert-count> <cache-bytes>")?;
    let width = args.next().context("missing width")?.parse::<usize>()?;
    let count = args.next().context("missing expert count")?.parse::<usize>()?;
    let budget = args.next().context("missing cache bytes")?.parse::<u64>()?;
    ensure!(
        args.next().is_none() && count >= 2,
        "expected at least two experts and no extra arguments"
    );
    let device = Device::from_env()?;
    let p = Placement::new(
        SourceArchive::open(path).await?,
        vec![PlacementOwner::new("compute", device.clone(), budget)],
    )?;
    let vb = p.builder(DType::F32)?;
    let mut modules = Vec::with_capacity(count);
    for i in 0..count {
        modules.push(Expert::new(width, vb.pp(format!("experts.{i}"))).await?);
    }
    p.resolve(Some(&PlacementProfile {
        default_residency: Residency::Streamed,
        ..Default::default()
    }))?;
    // Synthetic CPU routing is already decided. A real router supplies these
    // compact IDs/coefficients; scheduling never reads input values to invent IDs.
    let tokens = 8;
    let mut choices = Vec::new();
    for token in 0..tokens {
        choices.push(ExpertChoice {
            expert: token % count,
            weight: 0.75,
        });
        choices.push(ExpertChoice {
            expert: (token + 1) % count,
            weight: 0.25,
        });
    }
    let routing = ExpertRouting::new(count, (0..=tokens).map(|i| 2 * i).collect(), choices)?;
    let input = Tensor::from_slice_on(&vec![0.25f32; tokens * width], &[tokens, width], &device).await?;
    let result = routing
        .execute(&input, width, 16, async |id, batch: &Tensor| {
            modules[id].forward_single(batch).await
        })
        .await?;
    println!(
        "Routed {} tokens using {} expert calls and {} evaluated token/expert rows",
        tokens, result.stats.expert_calls, result.stats.evaluated_rows
    );
    println!(
        "Output owner: {device:?}; output values: {}",
        result.output.to_device(&Device::Cpu).await?
    );
    let stats = p.stats()?;
    println!(
        "Source bytes read: {}; peak weight bytes: {}; route rows retained: {}",
        stats.source.payload_bytes, stats.cache.peak_allocated_bytes[0], result.stats.peak_buffered_rows
    );
    p.trim_evictable().await?;
    Ok(())
}
