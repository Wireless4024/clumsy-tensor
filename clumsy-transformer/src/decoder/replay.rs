//! Native replay starts **after** embedding. Models provide the ordinary layer
//! forward over fixed-address hidden rows, RoPE values and KV addressing. Only
//! one executable lives in a decoder cache, which also owns its physical pools.
use super::RecurrentId;
use clumsy_nn::Tensor;

/// Checkpoint-qualified replay ignores the graph setting on CPU. SmolLM3
/// validates it at load even on CPU and supplies its own typed weights.
pub(crate) fn eligible(
    device: &clumsy_nn::Device,
    placement: &clumsy_nn::Placement,
    weights_ok: bool,
) -> clumsy_nn::Result<bool> {
    Ok(weights_ok
        && !matches!(device, clumsy_nn::Device::Cpu)
        && crate::model::graph_capture_enabled()?
        && resident_native(device, Some(placement))?)
}

/// Placed weights must all stay on the execution device. A direct model may
/// instead own its tensors outright. Only native backends can record a graph.
pub(crate) fn resident_native(
    device: &clumsy_nn::Device,
    placement: Option<&clumsy_nn::Placement>,
) -> clumsy_nn::Result<bool> {
    let native = match device {
        #[cfg(feature = "cuda")]
        clumsy_nn::Device::Cuda(_) => true,
        #[cfg(feature = "hip")]
        clumsy_nn::Device::Hip(_) => true,
        _ => false,
    };
    Ok(native
        && match placement {
            Some(placement) => placement.is_resident_on(device)?,
            None => true,
        })
}

#[cfg(any(feature = "cuda", feature = "hip"))]
pub(crate) fn text_feedback(step: &super::DecoderStep<'_>) -> bool {
    matches!(step.lanes, [lane] if lane.position > 0 && lane.tokens.len() == 1 && lane.prepared.is_none())
}

/// Each decoder owns its history layout. A native recording, including any
/// companion draft recording, belongs to one execution of that cache.
macro_rules! decoder_cache {
    ($cache:ty $(, |$this:ident| $reset:block)?) => {
        #[cfg(any(feature = "cuda", feature = "hip"))]
        impl $crate::decoder::replay::ReplayCache for $cache {
            fn replay(&mut self) -> &mut $crate::decoder::replay::DecodeReplay { &mut self.replay }
        }
        impl $crate::decoder::CacheState for $cache {
            fn storage(&self) -> &LaneStorage { &self.state }
            fn storage_mut(&mut self) -> &mut LaneStorage { &mut self.state }
            #[cfg(any(feature = "cuda", feature = "hip"))]
            fn replay_stats(&self) -> $crate::decoder::ReplayStats { self.replay.stats }
            #[cfg(any(feature = "cuda", feature = "hip"))]
            fn reset_execution(&mut self) {
                self.replay.invalidate();
                $(let $this = self; $reset)?
            }
        }
    };
}
pub(crate) use decoder_cache;

/// Either bind independent past values, or select the committed half of
/// each decoder-owned pair via a small, refreshable device vector.
pub(crate) struct RecurrentInputs {
    pub copies: Vec<Vec<clumsy_nn::TensorMut>>,
    pub slots: Option<clumsy_nn::TensorMut>,
}

/// Dense BF16 checkpoints may retain F32 parameters (e.g. recurrent norms).
/// For other payloads require a model-qualified encoding from the HF importer;
/// physical FP8 alone doesn't specify the linear operation or its scales.
/// `host_only` names tensors the load decodes on the host, which no recording reads.
pub(crate) fn hf_weights(
    source: &clumsy_nn::SourceArchive<'_>,
    supports: impl Fn(clumsy_compute::encoding::QuantizedFormat) -> bool,
    host_only: impl Fn(&str) -> bool,
) -> bool {
    !source.is_gguf()
        && !source.has_schema(clumsy_nn::STATE_METADATA_KEY)
        && source.tensors().iter().all(|(name, t)| {
            host_only(name)
                || matches!(t.tensor_dtype(), Ok(clumsy_nn::DType::BF16 | clumsy_nn::DType::F32))
                || source.hf_fp8_encoding(name).is_some_and(&supports)
        })
}

#[cfg(all(test, any(feature = "hip", feature = "cuda")))]
mod tests;

/// Each recurrent group's history and the state after every speculative row.
/// A recording owns these tensors until the next launch on the same cache.
#[derive(Clone)]
pub(crate) struct RowStates {
    pub id: RecurrentId,
    pub history: Tensor,
    pub recurrent: Box<[Tensor]>,
}

pub(crate) struct DecodeOutput {
    pub logits: Tensor,
    /// Single-lane results for copied inputs. A paired-slot recording instead
    /// writes inactive rows directly. Neither path publishes decoder state.
    pub next: Vec<(RecurrentId, Vec<Tensor>)>,
    /// Draft features of an ordinary step or requested outputs of a speculative block.
    pub hidden: Box<[Tensor]>,
    pub rows: Box<[RowStates]>,
}
impl DecodeOutput {
    /// Results of a forward that reports no speculative block.
    pub fn new(logits: Tensor, next: Vec<(RecurrentId, Vec<Tensor>)>) -> Self {
        DecodeOutput {
            logits,
            next,
            hidden: Box::default(),
            rows: Box::default(),
        }
    }
}

#[cfg(any(feature = "cuda", feature = "hip"))]
pub(crate) use native::*;
#[cfg(any(feature = "cuda", feature = "hip"))]
mod native {
    use super::*;
    use crate::decoder::{
        CacheState,
        DecoderStep,
        PackedRows,
        ReplayStats,
    };
    use anyhow::{
        Context,
        ensure,
    };
    use clumsy_nn::{
        KvSequence,
        NativeGraph,
        NativeGraphCapture,
        PagedBatch,
        Placement,
        Result,
        TensorMut,
    };

    pub(crate) struct Bindings {
        pub hidden: TensorMut,
        /// Model-owned input order is fixed across the lifetime of the cache.
        pub parameters: Vec<TensorMut>,
        pub batches: Vec<PagedBatch>,
        pub past: RecurrentInputs,
    }
    /// What a recording computes. A launch reuses it only when all of this matches.
    #[derive(PartialEq)]
    struct Signature {
        lanes: usize,
        capacity: u32,
        tokens: usize,
        /// Layer outputs a speculative block returns; `None` for a decode step.
        outputs: Option<Vec<usize>>,
    }
    struct Entry {
        graph: NativeGraph,
        signature: Signature,
        inputs: Bindings,
        output: DecodeOutput,
    }
    #[derive(Default)]
    pub(crate) struct DecodeReplay {
        entry: Option<Entry>,
        paired_slots: bool,
        pub stats: ReplayStats,
    }
    impl DecodeReplay {
        /// Opt in only when every recurrent group implements the paired-slot
        /// contract for one-token feedback. Speculation always uses copies.
        pub fn new(paired_slots: bool) -> Self {
            Self {
                paired_slots,
                ..Self::default()
            }
        }
        pub fn invalidate(&mut self) {
            self.entry = None;
        }
    }
    pub(crate) trait ReplayCache: CacheState {
        fn replay(&mut self) -> &mut DecodeReplay;
    }

    /// [`run_block`] for a decode step of one token per lane, returning its logits.
    pub(crate) async fn run<C: ReplayCache>(
        cache: &mut C,
        step: &DecoderStep<'_>,
        layout: &PackedRows<'_>,
        hidden: &Tensor,
        parameters: &[&Tensor],
        placement: Option<&Placement>,
        forward: impl AsyncFnMut(&mut C, &Bindings) -> Result<DecodeOutput>,
    ) -> Result<Tensor> {
        ensure!(
            step.lanes.iter().all(|lane| lane.tokens.len() == 1),
            "expected one token per decode lane"
        );
        Ok(
            run_block(cache, step, layout, hidden, parameters, placement, None, forward)
                .await?
                .logits,
        )
    }

    /// The caller has admitted a resident inference forward with the same token
    /// count on every lane. `outputs` names the layer outputs a speculative block
    /// returns and is `None` for a decode step. The body may write provisional KV
    /// tails but must not alter committed recurrence. All dynamic values are
    /// rebound outside native capture. One recording is kept per cache, so a
    /// different lane count, token count, capacity or `outputs` records again.
    /// Logits and hidden outputs are independent of the next launch. Recurrent
    /// rows share the recording and must be consumed before launching again.
    pub(crate) async fn run_block<C: ReplayCache>(
        cache: &mut C,
        step: &DecoderStep<'_>,
        layout: &PackedRows<'_>,
        hidden: &Tensor,
        parameters: &[&Tensor],
        placement: Option<&Placement>,
        outputs: Option<&[usize]>,
        mut forward: impl AsyncFnMut(&mut C, &Bindings) -> Result<DecodeOutput>,
    ) -> Result<DecodeOutput> {
        // `forward` is a model's whole decode step. The transfer arm runs it
        // once per step, recording runs it three times and a steady replay
        // never does. Each call boxes its future, which keeps the model's
        // layers out of the layout of the future that awaits this block.
        let sequences = layout.sequences();
        ensure!(
            outputs.is_none() || sequences.len() == 1,
            "speculative replay expects one lane"
        );
        let rows = sequences.first().map_or(0, |s| s.count);
        ensure!(
            step.block_size > 0 && rows > 0 && sequences.iter().all(|s| s.count == rows),
            "expected the same nonzero token count on every decode lane"
        );
        let capacity = cache.storage().replay_capacity(layout.max_len, step.max_seq_len)?;
        let signature = Signature {
            lanes: sequences.len(),
            capacity,
            tokens: rows,
            outputs: outputs.map(<[usize]>::to_vec),
        };
        let groups = cache.storage().recurrent_groups();
        ensure!(
            groups == 0 || sequences.len() == 1,
            "recurrent replay requires one lane"
        );
        let lane = step.lanes[0].lane as usize;
        let transfers = cache.storage().has_transfers();
        let slots = (!transfers && groups != 0 && outputs.is_none() && cache.replay().paired_slots)
            .then(|| cache.storage().recurrent_indices(lane))
            .transpose()?;
        let mut current = Vec::new();
        if slots.is_none() {
            for group in 0..groups {
                current.push(
                    cache
                        .storage()
                        .recurrent(RecurrentId(group), lane)?
                        .context("missing committed decode state")?,
                );
            }
        }
        // A transfer requires exact page footprints, not the graph's whole
        // allocations. Keep the old graph: dropping it can synchronize its stream.
        if !transfers
            && cache
                .replay()
                .entry
                .as_ref()
                .is_some_and(|entry| entry.signature != signature)
        {
            cache.replay().invalidate();
        }
        let (mut output, recording) = if !transfers && let Some(entry) = &mut cache.replay().entry {
            let inputs = &mut entry.inputs;
            inputs.hidden.set(hidden).await?;
            ensure!(
                inputs.parameters.len() == parameters.len(),
                "decode binding count changed"
            );
            for (dst, src) in inputs.parameters.iter_mut().zip(parameters) {
                dst.set(src).await?;
            }
            for batch in &mut inputs.batches {
                batch.update(&sequences).await?;
            }
            if let Some(indices) = &mut inputs.past.slots {
                indices
                    .set_slice(slots.as_deref().context("missing slot indices")?)
                    .await?;
            }
            for (bundle, current) in inputs.past.copies.iter_mut().zip(current) {
                for (dst, src) in bundle.iter_mut().zip(current) {
                    dst.set(&src).await?;
                }
            }
            // SAFETY: this cache exclusively owns the bindings and the caller
            // has supplied the same layout on its resident execution stream.
            unsafe {
                entry.graph.launch()?;
            }
            // A checked launch may reject a provisional value without invalidating
            // the executable. A retry refreshes *all* bindings before relaunch.
            let entry = cache.replay().entry.take().unwrap();
            (entry.output, Some((entry.graph, entry.inputs, false)))
        } else {
            let inputs = bindings(
                cache,
                &sequences,
                capacity,
                hidden,
                parameters,
                current,
                slots.as_deref(),
            )
            .await?;
            let device = hidden.device().to_owned();
            let execution = match placement {
                Some(p) => Some(p.prepare_execution(&device).await?),
                None => None,
            };
            let (output, graph) = if transfers {
                (Box::pin(forward(cache, &inputs)).await?, None)
            } else {
                drop(Box::pin(forward(cache, &inputs)).await?);
                let mut frame = NativeGraphCapture::record(&device)?;
                drop(Box::pin(forward(cache, &inputs)).await?);
                // SAFETY: provisional results were dropped; only this synchronous
                // stream scope reuses the recorded allocations.
                unsafe {
                    frame.begin_capture()?;
                }
                let output = Box::pin(forward(cache, &inputs)).await;
                let graph = frame.finish();
                let output = output?;
                let mut graph = graph?;
                // Capturing enqueues no arithmetic. Execute before publishing, just
                // as on subsequent launches, including device-status validation.
                unsafe {
                    graph.launch()?;
                }
                (output, Some(graph))
            };
            if let Some(execution) = execution {
                execution.finish().await?;
            }
            (output, graph.map(|graph| (graph, inputs, true)))
        };
        if slots.is_some() {
            ensure!(output.next.is_empty(), "paired replay returned copied state");
            cache.storage_mut().stage_slots(lane);
        } else {
            for (id, values) in &output.next {
                cache.storage_mut().stage_recurrent(*id, lane, values).await?;
            }
        }
        let Some((graph, inputs, captured)) = recording else {
            output.next.clear();
            return Ok(output);
        };
        let logits = output.logits.copy().await?;
        let mut taps = Vec::with_capacity(output.hidden.len());
        for tap in &output.hidden {
            taps.push(tap.copy().await?);
        }
        let rows = output.rows.clone();
        let replay = cache.replay();
        replay.entry = Some(Entry {
            graph,
            signature,
            inputs,
            output,
        });
        if captured {
            replay.stats.captures += 1;
        } else {
            replay.stats.replays += 1;
        }
        Ok(DecodeOutput {
            next: Vec::new(),
            logits,
            hidden: taps.into(),
            rows,
        })
    }
    async fn bindings<C: CacheState>(
        cache: &C,
        sequences: &[KvSequence<'_>],
        capacity: u32,
        hidden: &Tensor,
        parameters: &[&Tensor],
        current: Vec<Vec<Tensor>>,
        slots: Option<&[u32]>,
    ) -> Result<Bindings> {
        let slots = if let Some(slots) = slots {
            Some(TensorMut::from_slice_on(slots, &[slots.len()], &hidden.device().to_owned()).await?)
        } else {
            None
        };
        let mut copies = Vec::with_capacity(current.len());
        for src in current {
            let mut bundle = Vec::with_capacity(src.len());
            for component in src {
                bundle.push(TensorMut::copy(&component).await?);
            }
            copies.push(bundle);
        }
        let mut bound = Vec::with_capacity(parameters.len());
        for src in parameters {
            bound.push(TensorMut::copy(src).await?);
        }
        Ok(Bindings {
            hidden: TensorMut::copy(hidden).await?,
            parameters: bound,
            batches: cache.storage().prepare_histories(sequences, capacity).await?,
            past: RecurrentInputs { copies, slots },
        })
    }
}
