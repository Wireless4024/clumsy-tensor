//! DSpark drafting for a Qwen3.5 model. The draft model reads the outputs of
//! some of the model's decoder layers at every position the model has kept,
//! and proposes a block of tokens after the newest chosen one in one pass. Its
//! attention history lives in the request cache beside the model's own.
// Adapted from vLLM 0.34.0, qwen3_dspark.py and qwen3_dflash.py; see
// THIRD_PARTY_NOTICES.md at the package root.
// Copyright contributors to the vLLM project.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: pass only kept context rows to the attached drafter.
use super::{
    Cache,
    Model,
};
use crate::{
    decoder::DecoderStep,
    dspark::inference::Attached,
};
use clumsy_nn::{
    Result,
    Tensor,
    U24,
};

impl Model {
    pub(super) async fn dspark_proposals(
        &self,
        head: &Attached,
        cache: &mut Cache,
        step: &DecoderStep<'_>,
        count: usize,
    ) -> Result<Tensor> {
        let id = cache.draft.history()?;
        head.propose(
            &mut cache.state,
            id,
            step,
            count,
            async |token, id| self.embedding.lookup_ids(&[U24::new(token)], id, None).await,
            #[cfg(any(feature = "cuda", feature = "hip"))]
            self.native_replay.then_some(crate::dspark::inference::Replay {
                recording: &mut cache.draft.recording,
                stats: &mut cache.replay.stats,
                placement: &self.placement,
            }),
        )
        .await
    }
}
