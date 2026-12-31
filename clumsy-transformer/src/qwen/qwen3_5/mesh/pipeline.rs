use super::*;
use clumsy_nn::mesh::{
    At,
    OneFOneB,
    PipelineEvent,
};
use clumsy_tensor::mesh::World;

/// One logical partition per stage, in layer order. The first stage also
/// owns the embedding. The last owns the final norm, head and loss.
pub struct PipelineCuts<'a> {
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
    schedule: OneFOneB,
    program: Program,
    parameters: Box<[PlacedParameter]>,
}

impl Pipeline {
    /// Declare and agree on the partitions before loading any payload. Use a
    /// single gang with one process per stage. A tied table cannot be split
    /// between the first and last stages of this schedule.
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
            "1F1B cannot split a tied embedding and head"
        );
        let PipelineCuts {
            boundaries,
            samples,
            microbatch,
            length,
        } = cuts;
        let layers = config.decoder.num_hidden_layers;
        ensure!(
            boundaries.len() == stages - 1
                && boundaries[0] > 0
                && boundaries[stages - 2] < layers
                && boundaries.windows(2).all(|b| b[0] < b[1]),
            "need a nonempty layer range per stage"
        );
        let width = samples.min(microbatch);
        ensure!(width > 0, "empty pipeline window or microbatch");
        let [coord] = *world.coords() else {
            anyhow::bail!("1F1B needs one process per stage")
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
        let mut rows = Vec::with_capacity(stages);
        let mut local = None;
        let mut start = 0;
        let mut tracked = false;
        for (rank, end) in boundaries.iter().copied().chain([layers]).enumerate() {
            let here = MeshCoord::new(0, rank as u32, 0);
            bind.origin = MeshLayout::at(mesh, here)?;
            let program = Program::bind(&mut bind, prefix, c, &slices, start..end)?;
            let parameters = std::mem::take(&mut bind.placed).into_boxed_slice();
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
                local = Some((program, parameters));
            }
            start = end;
        }
        ensure!(
            bind.inventory.is_empty(),
            "unbound decoder parameters: {:?}",
            bind.inventory.keys()
        );
        let schedule = OneFOneB::agree(world, device, samples, rows).await?;
        let (program, parameters) = local.unwrap();
        Ok(Self {
            schedule,
            program,
            parameters,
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

    /// Only this partition's storage is read.
    pub async fn load(&self, source: &mut SourceArchive<'_>) -> Result<VarStore> {
        load(&self.parameters, self.schedule.coord(), source, self.schedule.device()).await
    }

    /// Run the window inside `Trainer::step`. `data` is the full window's
    /// U24 tokens on the first stage, unshifted U24 labels on the last, and
    /// absent in between. See [`OneFOneB::run`] for the gradient budget.
    pub fn run<'a>(
        &'a self,
        at: &'a At<'_, f32>,
        data: Option<&'a Tensor>,
        gpu_gradient_budget: u64,
        observe: impl FnMut(PipelineEvent) + 'a,
    ) -> impl Future<Output = Result<()>> + 'a {
        self.schedule.run(
            at,
            data,
            gpu_gradient_budget,
            |inputs| self.program.partition(inputs),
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
