use super::*;
use clumsy_nn::mesh::{
    At,
    PipelineEvent,
    PipelinePlan,
    PipelineSchedule,
};
use clumsy_tensor::mesh::World;

/// Logical partitions in layer order. Partition zero also owns the embedding;
/// the last owns the final norm, head and loss.
pub struct PipelineCuts<'a> {
    pub schedule: PipelineSchedule,
    /// Zero-based layer at which each partition after the first starts.
    pub boundaries: &'a [usize],
    /// Total sequences per optimizer window, split evenly between replicas.
    pub samples: usize,
    /// Sequences per replica per forward. The last microbatch can be shorter.
    pub microbatch: usize,
    /// Tokens per sequence, including masked positions.
    pub length: usize,
}

/// This rank's part of the same decoder used by [`Training`].
pub struct Pipeline {
    schedule: PipelinePlan,
    programs: Box<[Program]>,
    parameters: Box<[PlacedParameter]>,
}

impl Pipeline {
    /// Declare and agree on the partitions before loading any payload. Use a
    /// process per coordinate. 1F1B supports [`Slices`] and replica cuts of
    /// selected matrices. DualPipeV needs one replica and one slice. Both
    /// require an untied head and dense weights.
    pub async fn declare(
        config: Config,
        source: &SourceArchive<'_>,
        world: &World,
        device: &Device,
        cuts: PipelineCuts<'_>,
        slices: &Slices,
        weights: &Weights,
    ) -> Result<Self> {
        let mesh = world.mesh();
        let stages = mesh.extent(Stage) as usize;
        let replicas = mesh.extent(Replica) as usize;
        ensure!(!weights.q8_frozen_rows, "pipeline training requires dense weights");
        ensure!(
            !config.decoder.tie_word_embeddings,
            "pipeline partitions do not support a tied embedding and head"
        );
        let PipelineCuts {
            schedule,
            boundaries,
            samples,
            microbatch,
            length,
        } = cuts;
        let layers = config.decoder.num_hidden_layers;
        ensure!(
            samples.is_multiple_of(replicas),
            "pipeline samples must split evenly between replicas"
        );
        let local_samples = samples / replicas;
        let width = local_samples.min(microbatch);
        ensure!(width > 0, "empty pipeline window or microbatch");
        schedule.check(mesh, local_samples.div_ceil(width))?;
        ensure!(
            schedule != PipelineSchedule::DualPipeV || weights.matrices.is_none(),
            "DualPipeV does not split matrices across replicas"
        );
        let partitions = schedule.partitions(stages);
        ensure!(
            boundaries.len() == partitions - 1
                && boundaries[0] > 0
                && boundaries[partitions - 2] < layers
                && boundaries.windows(2).all(|b| b[0] < b[1]),
            "need a nonempty layer range per partition"
        );
        let [coord] = *world.coords() else {
            anyhow::bail!("pipeline needs one process per coordinate")
        };
        let prefix = decoder_scope(source)?;
        let (model, mut bind) = inventory(config, source, mesh, length, weights).await?;
        let c = model.config();
        let mut rows = Vec::with_capacity(partitions);
        let mut programs = Vec::new();
        let mut local = Vec::new();
        let mut start = 0;
        let mut tracked = false;
        for (partition, end) in boundaries.iter().copied().chain([layers]).enumerate() {
            let rank = schedule.rank(partition, stages) as u32;
            bind.origin = MeshLayout::at(mesh, MeshCoord::new(0, rank, 0))?;
            let program = Program::bind(&mut bind, prefix, c, slices, start..end)?;
            let parameters = std::mem::take(&mut bind.placed);
            let row = async |n| {
                let n = n * replicas;
                let layout = PipelinePlan::layout(mesh, rank, n)?;
                let data = ValueLabel {
                    dims: [n, length].into(),
                    format: StorageFormat::Dense(DType::U24),
                    layout: layout.clone(),
                };
                let first = if start == 0 {
                    Declared::new(data.clone(), false)
                } else {
                    Declared::new(
                        ValueLabel {
                            dims: [n, length, c.embedding.hidden_size].into(),
                            format: StorageFormat::Dense(DType::BF16),
                            layout,
                        },
                        tracked,
                    )
                };
                let labels = (end == layers).then(|| Declared::new(data, false));
                let inputs = std::iter::once(first)
                    .chain(labels)
                    .chain(parameters.iter().map(PlacedParameter::declared))
                    .collect::<Box<[_]>>();
                dry_run(mesh, inputs, |inputs| program.partition(inputs)).await
            };
            let full = row(width).await?;
            let tail = if local_samples.is_multiple_of(width) {
                None
            } else {
                Some(row(local_samples % width).await?)
            };
            tracked = full.cotangent(full.outputs()[0]).is_some();
            rows.push((full, tail));
            if rank == coord.index(Stage) {
                programs.push(program);
                local.extend(parameters);
            }
            start = end;
        }
        ensure!(
            bind.inventory.is_empty(),
            "unbound decoder parameters: {:?}",
            bind.inventory.keys()
        );
        let schedule = PipelinePlan::agree(world, device, schedule, samples, rows).await?;
        Ok(Self {
            schedule,
            programs: programs.into(),
            parameters: local.into(),
        })
    }

    /// Bind the optimizer and call `Trainer::step` with this local row.
    pub fn plan(&self) -> &SemanticPlan {
        self.schedule.plan()
    }

    /// Use axis 0 for `Trainer::new` or `Trainer::resume`.
    pub fn samples(&self) -> &ValueLabel {
        self.schedule.samples()
    }

    /// Read only the parameter ranges held by this coordinate.
    pub async fn load(&self, source: &mut SourceArchive<'_>) -> Result<VarStore> {
        load(&self.parameters, self.schedule.coord(), source, self.schedule.device()).await
    }

    /// Run the window inside `Trainer::step`. Supply `[tokens, labels]` as
    /// U24 tensors for this replica's [`At::samples`] on every slice at the
    /// respective endpoints and `None` elsewhere.
    /// In DualPipeV both live on rank 0. See [`PipelinePlan::run`].
    pub fn run<'a>(
        &'a self,
        at: &'a At<'_, f32>,
        data: [Option<&'a Tensor>; 2],
        gpu_gradient_budget: u64,
        observe: impl FnMut(PipelineEvent) + 'a,
    ) -> impl Future<Output = Result<()>> + 'a {
        self.schedule.run(
            at,
            data,
            gpu_gradient_budget,
            |leg: usize, inputs| self.programs[leg].partition(inputs),
            observe,
        )
    }
}

impl Program {
    fn partition(
        &self,
        inputs: Box<[MeshValue]>,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<[RegionOutput; 1]>> + '_>> {
        Box::pin(async move {
            let (input, ports) = inputs.split_first().unwrap();
            let output = if let Some(readout) = &self.readout {
                let (labels, weights) = ports.split_first().unwrap();
                let hidden = self.hidden(input, weights).await?;
                readout.apply(hidden, labels, weights).await?.1
            } else {
                self.hidden(input, ports).await?
            };
            Ok([output.into()])
        })
    }
}
