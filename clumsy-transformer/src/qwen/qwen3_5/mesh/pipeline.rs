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
    /// Total sequences per optimizer window.
    pub samples: usize,
    /// Sequences per forward. The last microbatch can be shorter.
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
    /// single gang with one process per rank. Neither schedule shares a tied
    /// table across the two partition rows.
    pub async fn declare(
        config: Config,
        source: &SourceArchive<'_>,
        world: &World,
        device: &Device,
        cuts: PipelineCuts<'_>,
        selection: &FullRank,
    ) -> Result<Self> {
        let mesh = world.mesh();
        let stages = mesh.extent(Stage) as usize;
        ensure!(
            stages > 1 && mesh.extent(Replica) == 1 && mesh.extent(Slice) == 1,
            "expected one replica, multiple stages and one slice per stage"
        );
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
        let width = samples.min(microbatch);
        ensure!(width > 0, "empty pipeline window or microbatch");
        schedule.check(stages, samples.div_ceil(width))?;
        let partitions = schedule.partitions(stages);
        ensure!(
            boundaries.len() == partitions - 1
                && boundaries[0] > 0
                && boundaries[partitions - 2] < layers
                && boundaries.windows(2).all(|b| b[0] < b[1]),
            "need a nonempty layer range per partition"
        );
        let [coord] = *world.coords() else {
            anyhow::bail!("pipeline needs one process per stage")
        };
        let prefix = decoder_scope(source)?;
        let (model, inventory) = inventory(config, source, length, selection).await?;
        let c = model.config();
        let slices = Slices {
            vocabulary: PieceMap::whole(c.embedding.vocab_size),
            attention: PieceMap::whole(c.attention.num_key_value_heads),
            delta: PieceMap::whole(c.delta.linear_num_key_heads),
            mlp: PieceMap::whole(c.mlp.intermediate_size.get()),
        };
        let mut bind = Bind {
            inventory,
            origin: MeshLayout::at(mesh, MeshCoord::ORIGIN)?,
            matrices: None,
            placed: Vec::new(),
        };
        let mut rows = Vec::with_capacity(partitions);
        let mut programs = Vec::new();
        let mut local = Vec::new();
        let mut start = 0;
        let mut tracked = false;
        for (partition, end) in boundaries.iter().copied().chain([layers]).enumerate() {
            let rank = schedule.rank(partition, stages);
            let here = MeshCoord::new(0, rank as u32, 0);
            bind.origin = MeshLayout::at(mesh, here)?;
            let program = Program::bind(&mut bind, prefix, c, &slices, start..end)?;
            let parameters = std::mem::take(&mut bind.placed);
            let layout = bind
                .origin
                .clone()
                .across(Replica, Spread::Replica)?
                .across(Slice, Spread::Replica)?;
            let row = async |n| {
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
                            layout: layout.clone(),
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
            let tail = if samples.is_multiple_of(width) {
                None
            } else {
                Some(row(samples % width).await?)
            };
            tracked = full.cotangent(full.outputs()[0]).is_some();
            rows.push((full, tail));
            if here == coord {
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

    /// Only this rank's partitions are read.
    pub async fn load(&self, source: &mut SourceArchive<'_>) -> Result<VarStore> {
        load(&self.parameters, self.schedule.coord(), source, self.schedule.device()).await
    }

    /// Run the window inside `Trainer::step`. Supply `[tokens, labels]` as
    /// full-window U24 tensors on their owning ranks and `None` elsewhere.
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
