//! Request-owned causal state over the ordinary F32 codec graph.
// Adapted from Qwen3-TTS commit 022e286b98fbec7e1e916cb940cdf532cd9f488e,
// modeling_qwen3_tts_tokenizer_v2.py. See THIRD_PARTY_NOTICES.md.
// Copyright 2026 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: request-owned causal history, compact F32 chunks, interruption state
// and checked memory planning over the same decoder operations.

use super::{
    Codes,
    Decoder,
    DecoderConfig,
    config::extent,
    layers::{
        ConvState,
        VocoderState,
    },
    transformer::TransformerState,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_compute::ops::Clamp;
use clumsy_nn::{
    Result,
    Tensor,
};

#[derive(Debug)]
struct State {
    pre_conv: ConvState,
    transformer: TransformerState,
    upsample: Vec<ConvState>,
    input: ConvState,
    blocks: Vec<VocoderState>,
    output: ConvState,
}
impl State {
    fn new(c: &DecoderConfig) -> Self {
        Self {
            pre_conv: ConvState::default(),
            transformer: TransformerState::new(c.transformer.num_hidden_layers),
            upsample: c.upsampling_ratios.iter().map(|_| ConvState::default()).collect(),
            input: ConvState::default(),
            blocks: c.upsample_rates.iter().map(|_| VocoderState::default()).collect(),
            output: ConvState::default(),
        }
    }
}

/// Independent causal decoder state borrowing its resident model.
///
/// Every accepted frame emits all 1,920 samples at the model's native 24 kHz;
/// no future frame or end-of-stream tail is required. The state retains bounded
/// convolution inputs and native F32 sliding K/V, never previous waveform chunks.
/// Once execution starts, a failed or dropped decode future poisons state until
/// an explicit `reset`.
/// Applications must drain accepted I/O and synchronize the device after dropping
/// an active future before releasing their execution admission.
#[derive(Debug)]
pub struct DecodeStream<'model> {
    decoder: &'model Decoder,
    state: State,
    batch: usize,
    capacity: usize,
    position: usize,
    poisoned: bool,
}
impl Decoder {
    /// Create an empty stream without allocating device state. Capacity is a
    /// cumulative frame bound, not a chunk size, and cannot exceed model context.
    pub fn stream(&self, batch: usize, capacity: usize) -> Result<DecodeStream<'_>> {
        ensure!(self.training.is_none(), "codec training requires stateless decode");
        let c = &self.config.decoder_config;
        ensure!(batch > 0, "codec stream requires a nonempty batch");
        ensure!(
            capacity > 0 && capacity <= c.transformer.max_position_embeddings,
            "codec stream capacity exceeds model context"
        );
        c.stream_state_bytes(batch)?;
        extent(&[batch, capacity, 1920])?;
        Ok(DecodeStream {
            decoder: self,
            state: State::new(c),
            batch,
            capacity,
            position: 0,
            poisoned: false,
        })
    }
}
impl DecodeStream<'_> {
    /// Number of frames successfully published by this stream.
    pub fn position(&self) -> usize {
        self.position
    }
    /// Discard all history and restart at absolute position zero. A caller that
    /// cancelled an in-flight decode must first complete the documented drain.
    pub fn reset(&mut self) {
        self.state = State::new(&self.decoder.config.decoder_config);
        self.position = 0;
        self.poisoned = false;
    }
    /// Decode only the supplied new frames into compact F32 `[batch,1,N*1920]`.
    pub async fn decode(&mut self, codes: &Codes) -> Result<Tensor> {
        self.decode_checked(codes, || Ok(())).await
    }
    /// Check cancellation between complete graph stages. Input validation does
    /// not mutate state. Once execution begins, any error or dropped future
    /// requires reset before another chunk can be accepted.
    pub async fn decode_checked(&mut self, codes: &Codes, mut check: impl FnMut() -> Result<()>) -> Result<Tensor> {
        ensure!(!self.poisoned, "codec stream requires reset after interrupted decoding");
        self.decoder.validate_codes(codes)?;
        ensure!(codes.batch == self.batch, "codec stream batch changed");
        let end = self
            .position
            .checked_add(codes.frames)
            .context("codec stream position overflow")?;
        ensure!(end <= self.capacity, "codec stream append exceeds frame capacity");
        check()?;
        self.poisoned = true;
        let decoder = self.decoder;
        let execution = decoder.placement.prepare_execution(&decoder.device).await?;
        let result = self.decode_inner(codes, &mut check).await;
        execution.finish().await?;
        let output = result?;
        self.position = end;
        self.poisoned = false;
        Ok(output)
    }
    async fn decode_inner(&mut self, codes: &Codes, check: &mut impl FnMut() -> Result<()>) -> Result<Tensor> {
        let decoder = self.decoder;
        let mut observe = |_: &str, _: &Tensor| {};
        let x = decoder.quantizer.forward(codes, &decoder.device, &mut observe).await?;
        check()?;
        let x = decoder.pre_conv.forward_stream(&x, &mut self.state.pre_conv).await?;
        check()?;
        let mut x = decoder
            .transformer
            .forward_stream(
                &x.transpose(1, 2)?.contiguous().await?,
                self.position,
                &mut self.state.transformer,
                &mut observe,
            )
            .await?
            .transpose(1, 2)?
            .contiguous()
            .await?;
        check()?;
        for (i, (conv, next)) in decoder.upsample.iter().enumerate() {
            // These two projections have kernel == stride and need no history.
            x = conv.forward(&x).await?;
            x = next
                .forward_stream(
                    &x,
                    &mut self.state.upsample[i],
                    &format!("upsample.{i}.1"),
                    &mut observe,
                )
                .await?;
            check()?;
        }
        x = decoder.input.forward_stream(&x, &mut self.state.input).await?;
        check()?;
        for (i, block) in decoder.blocks.iter().enumerate() {
            x = block
                .forward_stream(
                    &x,
                    &mut self.state.blocks[i],
                    &format!("decoder.{}", i + 1),
                    &mut observe,
                )
                .await?;
            check()?;
        }
        x = decoder.activation.forward(&x).await?;
        x = decoder.output.forward_stream(&x, &mut self.state.output).await?;
        let output = x.apply(Clamp::new(-1f32, 1f32)?).await?;
        check()?;
        Ok(output)
    }
}

impl DecoderConfig {
    /// Maximum compact F32 state backing, excluding weights and current-chunk
    /// work. This bound is independent of total generated frames.
    pub fn stream_state_bytes(&self, batch: usize) -> Result<u64> {
        self.check_stream_geometry(batch)?;
        let t = &self.transformer;
        let mut sizes = vec![
            bytes(&[
                batch,
                t.num_hidden_layers,
                2,
                t.num_key_value_heads,
                t.sliding_window - 1,
                t.head_dim,
            ])?,
            bytes(&[batch, self.codebook_dim, 2])?,
            bytes(&[batch, self.upsampling_ratios.len(), self.latent_dim, 6])?,
            bytes(&[batch, self.latent_dim, 6])?,
            bytes(&[batch, self.decoder_dim >> self.upsample_rates.len(), 6])?,
        ];
        for i in 0..self.upsample_rates.len() {
            let input = self.decoder_dim >> i;
            sizes.push(bytes(&[batch, input])?);
            sizes.push(bytes(&[batch, input / 2, 6 + 18 + 54])?);
        }
        add(&sizes)
    }
    /// Additional peak tensor backing for one chunk, excluding steady state and
    /// resident weights. Includes cache replacement, current K/V concatenation,
    /// attention scores and compact convolution input/output copies. Charge this
    /// to the model device arena (host for CPU), not as retained host payload.
    pub fn stream_work_bytes(&self, batch: usize, frames: usize) -> Result<u64> {
        let keys = self.stream_keys(batch, frames)?;
        let t = &self.transformer;
        let mut time = frames.checked_mul(4).context("codec stream extent overflow")?;
        let mut convolution = bytes(&[
            batch,
            time.checked_add(64).context("codec stream extent overflow")?,
            self.latent_dim,
            16,
        ])?;
        for (i, rate) in self.upsample_rates.iter().enumerate() {
            time = time.checked_mul(*rate).context("codec stream extent overflow")?;
            convolution = convolution.max(bytes(&[
                batch,
                time.checked_add(64).context("codec stream extent overflow")?,
                self.decoder_dim >> (i + 1),
                16,
            ])?);
        }
        add(&[
            self.stream_state_bytes(batch)?,
            convolution,
            bytes(&[self.codebook_size, self.codebook_dim])?,
            bytes(&[batch, frames, self.codebook_dim, 6])?,
            bytes(&[batch, frames, t.hidden_size, 10])?,
            bytes(&[batch, frames, t.intermediate_size, 3])?,
            bytes(&[batch, keys, t.num_attention_heads, t.head_dim, 6])?,
            bytes(&[batch, frames, keys, t.num_attention_heads, 3])?,
            bytes(&[batch, frames, 1920])?,
        ])
    }
    /// Conservative transient host payload for gathered IDs, rotary inputs and
    /// masks, including a source-copy allowance. Caller-owned codes and readback
    /// audio are separate. Tensor work on a CPU device is charged separately.
    pub fn stream_host_bytes(&self, batch: usize, frames: usize) -> Result<u64> {
        let keys = self.stream_keys(batch, frames)?;
        add(&[
            bytes(&[2, batch, frames])?,
            bytes(&[2, self.transformer.head_dim / 2])?,
            bytes(&[2, frames, self.transformer.head_dim / 2])?,
            bytes(&[2, frames, keys])?,
        ])
    }
    /// Largest single host-to-device payload; a caller adds its shared staging
    /// pool allowance and any concurrent audio readback separately.
    pub fn stream_upload_bytes(&self, batch: usize, frames: usize) -> Result<u64> {
        let keys = self.stream_keys(batch, frames)?;
        Ok(bytes(&[batch, frames])?
            .max(bytes(&[frames, self.transformer.head_dim / 2])?)
            .max(bytes(&[frames, keys])?)
            .max(4))
    }
    fn stream_keys(&self, batch: usize, frames: usize) -> Result<usize> {
        self.check_stream_geometry(batch)?;
        ensure!(
            frames > 0 && frames <= self.transformer.max_position_embeddings,
            "invalid codec stream work geometry"
        );
        frames
            .checked_add(self.transformer.sliding_window - 1)
            .context("codec stream key extent overflow")
    }
    fn check_stream_geometry(&self, batch: usize) -> Result<()> {
        let t = &self.transformer;
        ensure!(
            batch > 0
                && t.sliding_window > 0
                && t.head_dim > 0
                && t.head_dim.is_multiple_of(2)
                && t.num_hidden_layers > 0
                && t.num_key_value_heads > 0
                && t.num_attention_heads > 0
                && t.num_attention_heads.is_multiple_of(t.num_key_value_heads)
                && self.codebook_size > 0
                && self.codebook_dim > 0
                && self.latent_dim > 0
                && t.hidden_size > 0
                && t.intermediate_size > 0
                && t.max_position_embeddings > 0
                && self.decoder_dim >= 16
                && self.decoder_dim.is_multiple_of(16)
                && self.upsampling_ratios == [2, 2]
                && self.upsample_rates == [8, 5, 4, 3],
            "invalid codec stream geometry"
        );
        Ok(())
    }
}
fn bytes(shape: &[usize]) -> Result<u64> {
    u64::try_from(extent(shape)?)?
        .checked_mul(4)
        .filter(|&bytes| bytes <= isize::MAX as u64)
        .context("codec stream byte extent overflow")
}
fn add(values: &[u64]) -> Result<u64> {
    values
        .iter()
        .try_fold(0u64, |sum, value| sum.checked_add(*value))
        .filter(|&bytes| bytes <= isize::MAX as u64)
        .context("codec stream backing extent overflow")
}

#[cfg(test)]
mod tests {
    use super::*;
    use clumsy_nn::Device;
    use std::path::PathBuf;

    #[clumsy_compute_macros::test]
    #[ignore = "requires generated Qwen3-TTS codec fixture and selected device"]
    async fn stream_state_is_compact_and_bounded() -> Result<()> {
        let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/generated/qwen3_tts_codec");
        let model = Decoder::load_with_options(fixture, Device::from_env()?, Default::default()).await?;
        let c = &model.config().decoder_config;
        let mut stream = model.stream(2, 32)?;
        let bound = c.stream_state_bytes(2)?;
        for frames in [1, 7, 2, 9] {
            let values = (0..2 * 16 * frames)
                .map(|i| ((i * 7 + stream.position()) % c.codebook_size) as u32)
                .collect();
            let pcm = stream.decode(&Codes::new(2, 16, frames, values)?).await?;
            assert_eq!(pcm.storage().num_bytes(), 2 * frames * 1920 * size_of::<f32>());
            let state = &stream.state;
            let actual = state.pre_conv.compact_bytes()
                + state.transformer.compact_bytes()
                + state.upsample.iter().map(ConvState::compact_bytes).sum::<usize>()
                + state.input.compact_bytes()
                + state.blocks.iter().map(VocoderState::compact_bytes).sum::<usize>()
                + state.output.compact_bytes();
            assert!(actual as u64 <= bound);
            if stream.position() >= c.transformer.sliding_window.max(3) {
                assert_eq!(
                    actual as u64, bound,
                    "retained state stops growing after its history fills"
                );
            }
            assert_eq!(model.placement().stats()?.active_leases, 0);
        }
        stream.reset();
        assert_eq!(stream.position(), 0);
        assert_eq!(stream.state.transformer.compact_bytes(), 0);
        assert_eq!(stream.state.pre_conv.compact_bytes(), 0);
        Ok(())
    }
}
