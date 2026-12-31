//! Full-sequence text training on a mesh, from dense HF safetensors.
//! [`Training::declare`] checks the ordinary model declaration and records the
//! region before payload I/O. Agree on [`Training::plan`] in the `World`, load
//! each seat, then use [`Training::samples`] (axis 0) with the NN trainer.
//! Tokens and unshifted labels are U24 matrices, one sequence per sample.
//! For multiple stages use [`Pipeline`] instead of `Training`. It agrees
//! on the rows, splits the window into microbatches and drives backward.
use super::*;
use clumsy_nn::{
    FullRank,
    VarStore,
    mesh::{
        Parameter,
        PlacedParameter,
    },
};
use clumsy_tensor::{
    StorageFormat,
    mesh::{
        Declared,
        GradientPlacement,
        MeshAxis::{
            Replica,
            Slice,
            Stage,
        },
        MeshCoord,
        MeshLayout,
        MeshShape,
        MeshValue,
        PieceMap,
        RegionOutput,
        SemanticPlan,
        Spread,
        UnitAxis,
        ValueLabel,
        dry_run,
        local,
    },
    optim::Bnb8Moments,
};
use std::{
    collections::BTreeMap,
    rc::Rc,
    sync::Arc,
};
mod operations;
#[cfg(not(target_arch = "wasm32"))]
mod pipeline;
#[cfg(not(target_arch = "wasm32"))]
pub use pipeline::{
    Pipeline,
    PipelineCuts,
};
#[cfg(test)]
mod tests;
use operations::{
    Heads,
    Kernel,
    Lookup,
    Loss,
    Normalize,
    Op,
    axis,
};

/// Maps from complete logical units to slices. The same cuts apply in each
/// layer and replica; no requirement that two cards get equal shares.
pub struct Slices {
    /// Rows of the embedding and output head (including a tied table).
    pub vocabulary: PieceMap,
    /// KV heads, each including its query and gate heads.
    pub attention: PieceMap,
    /// Key heads, each including its value heads.
    pub delta: PieceMap,
    /// Intermediate neurons, shared by gate, up and down projections.
    pub mlp: PieceMap,
}

/// Ownership of selected projection matrices and embedding/head tables.
/// Cut the hidden width between replicas, independently of both the samples
/// and the heads, vocabulary or neurons split between slices. Use
/// `AdamW::for_mesh` with dense moments and no master copy for stages 1 and 2.
pub enum MatrixPlacement {
    /// Shard the update and moments; keep complete reduced gradients.
    Zero1(Arc<PieceMap>),
    /// Also reduce each gradient contribution directly to its owner.
    Zero2(Arc<PieceMap>),
    /// Store only the owned weights. Gather at each use and replay.
    Zero3(Arc<PieceMap>),
}

/// Selected weights are always dense.
#[derive(Default)]
pub struct Weights {
    pub selection: FullRank,
    /// Without a replica cut the trainable weights and state live on replica 0.
    /// An explicit cut needs at least one selected matrix and a nonempty
    /// piece of the hidden dimension on every replica. Vectors and the
    /// convolution kernel still use replica 0 for their updates.
    pub matrices: Option<MatrixPlacement>,
    /// Opt into lossy Q8_0 for frozen row-partitioned block projections.
    /// Requires `ggml` and whole 32-element blocks per row. Tables, column
    /// projections, convolutions, norms and biases stay in source precision.
    pub q8_frozen_rows: bool,
}

impl Weights {
    /// Select complete zero-based decoder layers in a text or multimodal HF
    /// archive. `Training::declare` checks each path against the inventory.
    pub fn for_layers(source: &SourceArchive<'_>, layers: &[usize]) -> Result<Self> {
        let prefix = decoder_scope(source)?;
        Ok(Self {
            selection: FullRank {
                subtrees: layers.iter().map(|i| format!("{prefix}.layers.{i}").into()).collect(),
                ..Default::default()
            },
            ..Default::default()
        })
    }
}

/// An agreed region's logical weights and their placements. No tensors live
/// here: the same program runs with every seat's current parameters.
pub struct Training {
    plan: Rc<SemanticPlan>,
    parameters: Box<[PlacedParameter]>,
    program: Program,
}

async fn inventory(
    config: Config,
    source: &SourceArchive<'_>,
    length: usize,
    selection: &FullRank,
) -> Result<(Model, BTreeMap<Rc<str>, Parameter>)> {
    ensure!(
        length > 0 && length <= config.decoder.max_position_embeddings && u32::try_from(length).is_ok(),
        "empty input or context limit exceeded"
    );
    ensure!(
        WeightLayout::from_archive(source)? == WeightLayout::Hf && crate::vision::stored_state(source)?.is_none(),
        "sliced training requires dense HF weights"
    );
    // Construction validates names, shapes, dtypes and ties. Resolving the
    // declaration does not acquire a single resident weight.
    let model = Model::declare(
        config,
        source.fork(),
        Device::Cpu,
        u64::MAX,
        ARCHITECTURE.capabilities.default_kv_format,
        false,
        &ModelLoadOptions {
            mode: LoadMode::Training,
            ..Default::default()
        },
    )
    .await?;
    model.placement.resolve(None)?;
    model.placement.select_full_rank(selection)?;
    let inventory = model.placement.mesh_parameters()?;
    // The fork has its own counters: checking the caller's reader alone
    // would miss an accidental resident load during declaration.
    debug_assert_eq!(model.placement.stats()?.source.requested_bytes, 0);
    Ok((
        model,
        inventory.into_vec().into_iter().map(|p| (p.name.clone(), p)).collect(),
    ))
}

async fn load(
    parameters: &[PlacedParameter],
    coord: MeshCoord,
    source: &mut SourceArchive<'_>,
    device: &Device,
) -> Result<VarStore> {
    let store = VarStore::for_training()?;
    for parameter in parameters {
        parameter.load_dense(coord, &store, source, device).await?;
    }
    Ok(store)
}

impl Training {
    /// `samples` assigns sequences to replicas. `length` includes masked rows.
    /// Outside explicit matrix cuts, weights of at most one BNB8 block have
    /// one update owner at the origin. Larger ones follow the slice cut on
    /// replica 0. BNB8 requires block-aligned storage cuts.
    pub async fn declare(
        config: Config,
        source: &SourceArchive<'_>,
        mesh: MeshShape,
        samples: PieceMap,
        length: usize,
        cuts: &Slices,
        weights: &Weights,
    ) -> Result<Self> {
        ensure!(mesh.extent(Stage) == 1, "use a pipeline for multiple stages");
        let prefix = decoder_scope(source)?;
        let (model, inventory) = inventory(config, source, length, &weights.selection).await?;
        ensure!(
            weights.matrices.is_none() || inventory.values().any(|p| p.policy.enabled && p.dims.len() == 2),
            "a replica cut needs a selected matrix"
        );
        let c = model.config();
        let origin = MeshLayout::at(mesh, MeshCoord::ORIGIN)?;
        let mut bind = Bind {
            inventory,
            origin: origin.clone(),
            matrices: weights.matrices.as_ref(),
            placed: Vec::new(),
        };
        let program = Program::bind(&mut bind, prefix, c, cuts, 0..c.decoder.num_hidden_layers)?;
        ensure!(
            bind.inventory.is_empty(),
            "unbound decoder parameters: {:?}",
            bind.inventory.keys()
        );
        let mut parameters = bind.placed.into_boxed_slice();
        if weights.q8_frozen_rows {
            let embedding = program.embedding.as_ref().unwrap().weights[0];
            let head = program.readout.as_ref().unwrap().head;
            for (i, parameter) in parameters.iter_mut().enumerate() {
                let p = parameter.parameter();
                if i != embedding
                    && i != head
                    && !p.policy.enabled
                    && p.dims.len() == 2
                    && matches!(
                        parameter.declared().label.layout.spread(Slice),
                        Some(Spread::Shard { tensor_axis: 0, .. })
                    )
                {
                    parameter.encode_frozen_rows()?;
                }
            }
        }
        let samples = ValueLabel {
            dims: [samples.extent(), length].into(),
            format: StorageFormat::Dense(DType::U24),
            layout: origin
                .across(Replica, axis(0, 1).shard(&samples)?)?
                .across(Slice, Spread::Replica)?,
        };
        let inputs = [Declared::new(samples.clone(), false), Declared::new(samples, false)]
            .into_iter()
            .chain(parameters.iter().map(PlacedParameter::declared))
            .collect::<Box<[_]>>();
        let plan = dry_run(mesh, inputs, async |inputs: Box<[MeshValue]>| {
            program.forward(&inputs).await
        })
        .await?;
        Ok(Self {
            plan: Rc::new(plan),
            program,
            parameters,
        })
    }

    pub fn plan(&self) -> &Rc<SemanticPlan> {
        &self.plan
    }
    pub fn samples(&self) -> &ValueLabel {
        &self.plan.values()[0].label
    }
    pub fn parameters(&self) -> &[PlacedParameter] {
        &self.parameters
    }

    /// Read just the storage ranges owned by `coord` from the declared archive.
    pub async fn load(&self, coord: MeshCoord, source: &mut SourceArchive<'_>, device: &Device) -> Result<VarStore> {
        load(&self.parameters, coord, source, device).await
    }

    /// Region for [`clumsy_tensor::mesh::follow`]. Bind tokens and labels at
    /// 0 and 1 via [`clumsy_nn::mesh::At::inputs`]. Returns all-row logits and
    /// the mean causal loss of each sample. Seed the latter with ones: the
    /// trainer, not the model, divides the sum by the window's sample count.
    pub async fn forward(&self, inputs: Box<[MeshValue]>) -> Result<[RegionOutput; 2]> {
        ensure!(inputs.len() == self.plan.inputs(), "wrong decoder input count");
        self.program.forward(&inputs).await
    }
}

struct Bind<'a> {
    matrices: Option<&'a MatrixPlacement>,
    inventory: BTreeMap<Rc<str>, Parameter>,
    origin: MeshLayout,
    placed: Vec<PlacedParameter>,
}

impl Bind<'_> {
    fn parameter(&mut self, name: &str, shard: Option<Spread>) -> Result<usize> {
        let p = self
            .inventory
            .remove(name)
            .with_context(|| format!("undeclared parameter {name}"))?;
        let compute = self
            .origin
            .clone()
            .across(Slice, shard.clone().unwrap_or(Spread::Replica))?
            .across(Replica, Spread::Replica)?;
        let (storage, gradient) = if !p.policy.enabled {
            // Frozen copies read the source independently.
            (compute.clone(), GradientPlacement::Frozen)
        } else if let Some(placement) = self.matrices.filter(|_| p.dims.len() == 2) {
            let Some(Spread::Shard { tensor_axis, .. }) = shard else {
                anyhow::bail!("{name} has no matrix slice axis");
            };
            // The hidden dimension is the input of gate/up/QKV and the
            // output of down/O. The other dimension already belongs to TP.
            let update = |pieces: &Arc<PieceMap>| {
                compute.clone().across(
                    Replica,
                    Spread::Shard {
                        tensor_axis: 1 - tensor_axis,
                        pieces: pieces.clone(),
                    },
                )
            };
            match placement {
                MatrixPlacement::Zero1(cut) => {
                    (compute.clone(), GradientPlacement::Replicated { update: update(cut)? })
                }
                MatrixPlacement::Zero2(cut) => (compute.clone(), GradientPlacement::Sharded { update: update(cut)? }),
                MatrixPlacement::Zero3(cut) => {
                    let shard = update(cut)?;
                    (shard.clone(), GradientPlacement::Via(shard))
                }
            }
        } else {
            // A single global block has no legal cut between updaters. The
            // mesh distributes the weight and returns the complete gradient.
            let owner = match shard {
                Some(cut) if p.dims.iter().product::<usize>() > Bnb8Moments::BLOCK => {
                    self.origin.clone().across(Slice, cut)?
                }
                _ => self.origin.clone(),
            };
            (owner.clone(), GradientPlacement::Via(owner))
        };
        let index = self.placed.len();
        self.placed.push(p.place(storage, gradient, compute)?);
        Ok(index)
    }

    fn op<K: Kernel>(&mut self, scope: &str, kernel: K, cut: Option<&PieceMap>) -> Result<Bound<K>> {
        let family = kernel.partition();
        ensure!(
            family.as_ref().map(|f| f.count) == cut.map(PieceMap::extent),
            "wrong unit count at {scope}"
        );
        let mut weights = Vec::new();
        for (port, name) in K::INPUTS.iter().enumerate().skip(1) {
            let shard = match (&family, cut) {
                (Some(f), Some(cut)) => f.inputs[port].as_ref().map(|axis| axis.shard(cut)).transpose()?,
                _ => None,
            };
            weights.push(self.parameter(&format!("{scope}.{name}"), shard)?);
        }
        Ok(Bound {
            operation: Op(kernel),
            weights: weights.into(),
        })
    }
}

struct Bound<K> {
    operation: Op<K>,
    weights: Box<[usize]>,
}

impl<K: Kernel> Bound<K> {
    async fn apply(&self, x: &MeshValue, weights: &[MeshValue]) -> Result<MeshValue> {
        let inputs: Box<[_]> = std::iter::once(x)
            .chain(self.weights.iter().map(|&i| &weights[i]))
            .collect();
        local(&self.operation, &inputs).await
    }
}

struct Program {
    embedding: Option<Bound<Lookup>>,
    layers: Box<[LayerPorts]>,
    readout: Option<Readout>,
}

struct Readout {
    norm: Bound<Normalize>,
    head: usize,
}

type LayerPorts = Layer<Bound<Normalize>, MixerPorts, Bound<MlpConfig>>;

enum MixerPorts {
    Attention(Bound<Heads<false>>),
    Biased(Bound<Heads<true>>, usize),
    Delta(Bound<DeltaConfig>),
}

impl Program {
    fn bind(
        bind: &mut Bind<'_>,
        prefix: &str,
        c: &Config,
        cuts: &Slices,
        range: std::ops::Range<usize>,
    ) -> Result<Self> {
        let first = range.start == 0;
        let last = range.end == c.decoder.num_hidden_layers;
        let embedding = first
            .then(|| {
                bind.op(
                    &format!("{prefix}.embed_tokens"),
                    Lookup(c.embedding.clone()),
                    Some(&cuts.vocabulary),
                )
            })
            .transpose()?;
        let head = if !last {
            None
        } else if c.decoder.tie_word_embeddings {
            Some(
                embedding
                    .as_ref()
                    .context("a tied embedding and head must share a partition")?
                    .weights[0],
            )
        } else {
            Some(bind.parameter("lm_head.weight", Some(axis(0, 1).shard(&cuts.vocabulary)?))?)
        };
        let mut layers = Vec::new();
        for index in range {
            let kind = &c.decoder.layer_types[index];
            let scope = format!("{prefix}.layers.{index}");
            let mixer = if *kind == LayerKind::FullAttention {
                let a = &c.attention;
                ensure!(
                    a.num_key_value_heads > 0 && a.num_attention_heads.is_multiple_of(a.num_key_value_heads),
                    "invalid attention head ratio"
                );
                let scope = format!("{scope}.self_attn");
                if a.attention_bias {
                    MixerPorts::Biased(
                        bind.op(&scope, Heads(a.clone(), c.rope.clone()), Some(&cuts.attention))?,
                        bind.parameter(&format!("{scope}.o_proj.bias"), None)?,
                    )
                } else {
                    MixerPorts::Attention(bind.op(&scope, Heads(a.clone(), c.rope.clone()), Some(&cuts.attention))?)
                }
            } else {
                MixerPorts::Delta(bind.op(&format!("{scope}.linear_attn"), c.delta.clone(), Some(&cuts.delta))?)
            };
            layers.push(LayerPorts {
                input_norm: bind.op(&format!("{scope}.input_layernorm"), Normalize(c.norm), None)?,
                mixer,
                post_norm: bind.op(&format!("{scope}.post_attention_layernorm"), Normalize(c.norm), None)?,
                mlp: bind.op(&format!("{scope}.mlp"), c.mlp.clone(), Some(&cuts.mlp))?,
            });
        }
        let readout = match head {
            Some(head) => Some(Readout {
                head,
                norm: bind.op(&format!("{prefix}.norm"), Normalize(c.norm), None)?,
            }),
            None => None,
        };
        Ok(Self {
            embedding,
            layers: layers.into(),
            readout,
        })
    }

    // Erase once per region: nesting the entire decoder inside mesh training
    // and replay futures exceeds rustc's layout query depth.
    fn forward<'a>(
        &'a self,
        inputs: &'a [MeshValue],
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<[RegionOutput; 2]>> + 'a>> {
        Box::pin(async move {
            let [tokens, labels, weights @ ..] = inputs else {
                anyhow::bail!("missing tokens and labels")
            };
            let hidden = self.hidden(tokens, weights).await?;
            let (logits, loss) = self.readout.as_ref().unwrap().apply(hidden, labels, weights).await?;
            Ok([logits.into(), loss.into()])
        })
    }

    async fn hidden(&self, input: &MeshValue, weights: &[MeshValue]) -> Result<MeshValue> {
        let hidden = match &self.embedding {
            Some(table) => table.apply(input, weights).await?,
            None => input.clone(),
        };
        layer_stack(hidden, 0..self.layers.len(), async |index, hidden| {
            let (output, ()) = self.layers[index]
                .block(
                    &hidden,
                    &mut (),
                    async |norm, x| norm.apply(x, weights).await,
                    async |mixer, x, _| {
                        let mixed = match mixer {
                            MixerPorts::Delta(op) => op.apply(&x, weights).await?,
                            MixerPorts::Attention(op) => op.apply(&x, weights).await?,
                            MixerPorts::Biased(op, bias) => op.apply(&x, weights).await?.add(&weights[*bias]).await?,
                        };
                        Ok((mixed, ()))
                    },
                    async |mlp, x, _| mlp.apply(&x, weights).await,
                    MeshValue::add,
                )
                .await?;
            Ok(output)
        })
        .await
    }
}

impl Readout {
    async fn apply(
        &self,
        hidden: MeshValue,
        labels: &MeshValue,
        weights: &[MeshValue],
    ) -> Result<(MeshValue, MeshValue)> {
        let hidden = self.norm.apply(&hidden, weights).await?;
        let logits = hidden.linear(&weights[self.head]).await?.all_gather(Slice).await?;
        let loss = local(&Op(Loss), &[&logits, labels]).await?;
        Ok((logits, loss))
    }
}
