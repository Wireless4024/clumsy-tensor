//! Fine-tuning of a DSpark draft model against a frozen target. The target
//! runs a token sequence once and hands over the outputs of its tapped layers,
//! its token embeddings and the token it chooses after every position; the
//! draft model learns to score those choices in its query blocks.
use super::{
    Config,
    Drafter,
    History,
    d2t_width,
    target_ids,
};
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_nn::{
    Bf16PagedKv,
    DType,
    Device,
    KvSequence,
    Parameters,
    Placement,
    PlacementOwner,
    SourceArchive,
    Tensor,
    VarStore,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::loss::{
    Reduction,
    cross_entropy,
};
use clumsy_tensor::operation::reduction::{
    Extremum,
    extreme_index,
};
use clumsy_tensor::operation::shape;
use std::path::{
    Path,
    PathBuf,
};

/// Positions one page of a training history holds.
const PAGE: u32 = 16;

/// What the frozen target computed for one token sequence.
pub struct Sequence {
    pub tokens: Vec<u32>,
    /// The token the target chooses after each position.
    pub choices: Vec<u32>,
    /// Outputs of the tapped decoder layers in [`Config::taps`] order, each
    /// `[tokens, hidden]` BF16.
    pub taps: Vec<Tensor>,
    /// The target's embedding of every token, `[tokens, hidden]` BF16.
    pub embeddings: Tensor,
}
/// Rows a loss covered and how many of them scored their label highest.
#[derive(Clone, Copy, Debug, Default)]
pub struct Agreement {
    pub rows: usize,
    pub agreed: usize,
    /// Blocks scored, and over all of them the rows from each block's first
    /// that agreed without a break: what a round would have kept where the
    /// sequence itself follows the target's choices.
    pub blocks: usize,
    pub leading: usize,
}
/// A draft model whose weights train. Its draft-to-target table stays fixed.
pub struct Trainer {
    placement: Placement,
    drafter: Drafter,
    store: VarStore,
    /// The draft ID of every target ID; `u32::MAX` where the draft vocabulary
    /// has none, which a loss ignores.
    draft_ids: Box<[u32]>,
    device: Device,
    source: PathBuf,
}
fn inverse_ids(host_ids: &[u32], target_vocab: usize) -> Result<Box<[u32]>> {
    let mut draft_ids = vec![u32::MAX; target_vocab];
    for (draft, &target) in host_ids.iter().enumerate() {
        let slot = &mut draft_ids[target as usize];
        ensure!(
            *slot == u32::MAX,
            "d2t maps draft IDs {slot} and {draft} to target ID {target}"
        );
        *slot = draft as u32;
    }
    Ok(draft_ids.into_boxed_slice())
}

impl Trainer {
    /// Load the draft model directory `source` with every weight trainable.
    pub async fn load(source: impl AsRef<Path>, device: Device) -> Result<Self> {
        let source = source.as_ref().to_path_buf();
        let config: Config = serde_json::from_slice(&std::fs::read(source.join("config.json"))?)
            .context("parse the draft model's config.json")?;
        config.validate()?;
        let target_vocab = config.transformer_layer_config.policy.vocab_size;
        let mut archive = SourceArchive::open(&source).await?;
        let draft_vocab = config.draft_vocab_size.unwrap_or(target_vocab);
        let offsets = match d2t_width(target_vocab, draft_vocab, archive.tensors().contains_key("d2t"))? {
            Some(width) => {
                let offsets = archive.load_tensor("d2t", &Device::Cpu).await?;
                ensure!(
                    offsets.shape() == [width],
                    "d2t does not hold one offset per draft token"
                );
                Some(offsets)
            }
            None => None,
        };
        let host_ids = target_ids(offsets.as_ref(), target_vocab)?;
        let draft_ids = inverse_ids(&host_ids, target_vocab)?;
        let placement = Placement::new(archive, vec![PlacementOwner::new("dspark", device.clone(), u64::MAX)])?;
        let drafter = Drafter::build(placement.builder(DType::BF16)?, &config, Some(host_ids)).await?;
        placement.resolve(None)?;
        let store = placement.materialize_training().await?;
        Ok(Self {
            placement,
            drafter,
            store,
            draft_ids,
            device,
            source,
        })
    }
    pub fn config(&self) -> &Config {
        self.drafter.config()
    }
    pub fn parameters(&self) -> Parameters {
        self.store.parameters()
    }
    /// Mean cross-entropy between the draft model's scores and the target's
    /// choices over one query block at every anchor: the block at anchor `p`
    /// reads the context of the positions before `p` and scores the tokens
    /// after `p`, `p + 1` and so on. `mask` is the target's embedding of the
    /// mask token, `[1, hidden]`. `None` when no row has a label in the draft
    /// vocabulary.
    pub async fn loss(
        &self,
        sequence: &Sequence,
        mask: &Tensor,
        anchors: &[usize],
    ) -> Result<Option<(Tensor, Agreement)>> {
        let block = self.config().block_size;
        let length = sequence.tokens.len();
        ensure!(!anchors.is_empty(), "DSpark loss requires at least one anchor");
        ensure!(
            sequence.choices.len() == length
                && anchors
                    .iter()
                    .all(|&anchor| anchor > 0 && anchor.checked_add(block).is_some_and(|end| end <= length)),
            "every anchor needs context before it and a whole block of chosen tokens after it"
        );
        let layers = self.drafter.layers();
        let execution = self.placement.prepare_execution(&self.device).await?;
        let markov = self.drafter.markov(&self.device).await?;
        let result = async {
            let features = shape::cat(&sequence.taps.iter().collect::<Vec<_>>(), 1).await?;
            let context = self.drafter.context(&features).await?;
            let masks = vec![mask; block - 1];
            let (mut scores, mut labels) = (Vec::new(), Vec::new());
            for &anchor in anchors {
                // A block leaves its own rows in the history it reads, so each
                // anchor gets a history of its own.
                let pages = ((anchor + block) as u32).div_ceil(PAGE);
                let table = (0..pages).collect::<Vec<_>>();
                let mut kv = Bf16PagedKv::new(
                    layers.num_hidden_layers,
                    pages,
                    PAGE,
                    layers.num_key_value_heads,
                    layers.head_dim,
                    &self.device,
                )
                .await?;
                let batch = kv
                    .prepare(&[KvSequence {
                        position: 0,
                        count: anchor,
                        blocks: &table,
                    }])
                    .await?;
                let mut history = History {
                    kv: &mut kv,
                    batch: &batch,
                    first: 0,
                    window: None,
                };
                self.drafter
                    .extend(&context.narrow(0, 0, anchor)?, 0, &mut history)
                    .await?;
                let batch = kv
                    .prepare(&[KvSequence {
                        position: anchor as u32,
                        count: block,
                        blocks: &table,
                    }])
                    .await?;
                let mut history = History {
                    kv: &mut kv,
                    batch: &batch,
                    first: 0,
                    window: self.drafter.window().filter(|&window| (anchor + block) as u32 > window),
                };
                let first = sequence.embeddings.narrow(0, anchor, 1)?;
                let mut rows = vec![&first];
                rows.extend(masks.iter().copied());
                let queries = shape::cat(&rows, 0).await?;
                let previous =
                    Tensor::from_slice_on(&sequence.tokens[anchor..anchor + block], &[block], &self.device).await?;
                let rotary = self.drafter.rotary(anchor, block, &self.device).await?;
                scores.push(
                    self.drafter
                        .scores(&queries, &previous, &rotary, &markov, &mut history)
                        .await?,
                );
                labels.extend(
                    sequence.choices[anchor..anchor + block]
                        .iter()
                        .map(|&choice| self.draft_ids.get(choice as usize).copied().unwrap_or(u32::MAX)),
                );
            }
            if labels.iter().all(|&label| label == u32::MAX) {
                return Ok(None);
            }
            let scores = shape::cat(&scores.iter().collect::<Vec<_>>(), 0).await?;
            let top = extreme_index(&scores, 1, Extremum::Max, true)?
                .to_device(&Device::Cpu)
                .await?;
            let top = top.as_slice::<u32>()?;
            let agreement = Agreement {
                rows: labels.iter().filter(|&&label| label != u32::MAX).count(),
                agreed: top.iter().zip(&labels).filter(|(top, label)| top == label).count(),
                blocks: anchors.len(),
                leading: top
                    .chunks(block)
                    .zip(labels.chunks(block))
                    .map(|(top, labels)| top.iter().zip(labels).take_while(|(top, label)| top == label).count())
                    .sum(),
            };
            let labels = Tensor::from_slice_on(&labels, &[labels.len()], &self.device).await?;
            Ok(Some((
                cross_entropy(&scores, &labels, -1, Reduction::Mean).await?,
                agreement,
            )))
        }
        .await;
        markov.finish().await?;
        execution.finish().await?;
        result
    }
    /// Write the draft model to `directory`: the tensors a drafter loads under
    /// their checkpoint names, the trained ones with their current values, and
    /// the source's `config.json`.
    pub async fn save(&self, directory: impl AsRef<Path>) -> Result<()> {
        let directory = directory.as_ref();
        std::fs::create_dir_all(directory)?;
        // Writing over the source would destroy what the untrained tensors are
        // read from, and an index beside the new file would hide it.
        ensure!(
            std::fs::canonicalize(directory)? != std::fs::canonicalize(&self.source)?
                && !directory.join("model.safetensors.index.json").exists(),
            "save a trained draft model to a directory other than its source that holds no sharded checkpoint"
        );
        let mut archive = SourceArchive::open(&self.source).await?;
        let names = archive
            .tensors()
            .keys()
            .filter(|name| Drafter::reads(name))
            .cloned()
            .collect::<Vec<_>>();
        let mut tensors = Vec::with_capacity(names.len());
        for name in names {
            // Only the draft-to-target table is not a trained weight.
            let tensor = if name.as_ref() == "d2t" {
                archive.load_tensor(&name, &Device::Cpu).await?
            } else {
                self.store.get(&name)?
            };
            let tensor = tensor.detach().to_device(&Device::Cpu).await?.contiguous().await?;
            let dtype = match tensor.dtype() {
                DType::BF16 => safetensors::Dtype::BF16,
                DType::F32 => safetensors::Dtype::F32,
                DType::I64 => safetensors::Dtype::I64,
                other => anyhow::bail!("{name}: no safetensors encoding for {other:?}"),
            };
            let shape = tensor.layout().dims().collect::<Vec<_>>();
            tensors.push((name, dtype, shape, to_le_bytes(&tensor).await?));
        }
        let views = tensors
            .iter()
            .map(|(name, dtype, shape, bytes)| {
                Ok((
                    name.as_ref(),
                    safetensors::tensor::TensorView::new(*dtype, shape.clone(), bytes)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        safetensors::serialize_to_file(views, None, &directory.join("model.safetensors"))?;
        std::fs::copy(self.source.join("config.json"), directory.join("config.json"))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::inverse_ids;

    #[test]
    fn inverse_map_requires_a_unique_training_label() {
        assert_eq!(&*inverse_ids(&[2, 0], 3).unwrap(), &[1, u32::MAX, 0]);
        assert!(inverse_ids(&[2, 0, 2], 3).is_err());
    }
}
