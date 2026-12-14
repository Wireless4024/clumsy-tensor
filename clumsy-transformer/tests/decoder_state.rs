//! Exercise the generic fixed-state contract without an attention layer or model-specific layout.
use clumsy_nn::{
    BF16,
    DType,
    Device,
    Result,
    Tensor,
    TensorMut,
    U24,
};
use clumsy_transformer::{
    Logits,
    decoder::{
        CacheLayout,
        CacheState,
        DecoderConfig,
        DecoderStep,
        LaneInput,
        LaneStorage,
        RecurrentId,
        StateSpec,
        StateTensor,
        TokenDecoder,
        TokenModel,
    },
};

struct FixedState;
struct Cache {
    storage: LaneStorage,
    id: RecurrentId,
}
impl CacheState for Cache {
    fn storage(&self) -> &LaneStorage {
        &self.storage
    }
    fn storage_mut(&mut self) -> &mut LaneStorage {
        &mut self.storage
    }
}
impl TokenModel for FixedState {
    type Cache = Cache;
    type Observation = ();
    fn vocab_size(&self) -> usize {
        8
    }
    fn max_seq_len(&self) -> usize {
        4096
    }
    fn eos_token(&self) -> Option<U24> {
        None
    }
    async fn allocate_cache(&self, layout: CacheLayout) -> Result<Cache> {
        let mut spec = StateSpec::default();
        let id = spec.recurrent(vec![
            StateTensor {
                dims: vec![2, 3],
                dtype: DType::F32,
                device: Device::Cpu,
            },
            StateTensor {
                dims: vec![1, 2, 2],
                dtype: DType::BF16,
                device: Device::Cpu,
            },
        ]);
        Ok(Cache {
            storage: LaneStorage::new(layout, spec).await?,
            id,
        })
    }
    async fn forward_batch(
        &self,
        cache: &mut Cache,
        step: &DecoderStep<'_>,
        logits: Logits,
        _observe: Option<impl FnMut((), &Tensor)>,
    ) -> Result<Tensor> {
        let mut output = Vec::new();
        for lane in step.lanes {
            assert!(lane.blocks.is_empty());
            let current = cache.storage.recurrent(cache.id, lane.lane as usize)?;
            let old = if let Some(values) = current {
                assert_eq!(
                    values[0].as_slice::<f32>()?[0],
                    values[1].as_slice::<BF16>()?[0].to_f32()
                );
                values[0].as_slice::<f32>()?[0]
            } else {
                0.
            };
            let value = old + lane.tokens.len() as f32;
            let values = [
                TensorMut::full(value, &[2, 3], &Device::Cpu).await?.into_tensor(),
                TensorMut::full(BF16::from_f32(value), &[1, 2, 2], &Device::Cpu)
                    .await?
                    .into_tensor(),
            ];
            cache
                .storage
                .stage_recurrent(cache.id, lane.lane as usize, &values)
                .await?;
            if lane.tokens[0].get() == 7 {
                anyhow::bail!("failure after staging");
            }
            if lane.tokens[0].get() == 6 {
                std::future::pending::<()>().await;
            }
            let count = if logits == Logits::Last { 1 } else { lane.tokens.len() };
            output.extend(std::iter::repeat_n(value, count * 8));
        }
        let rows = output.len() / 8;
        Tensor::from_vec(output, &[rows, 8])
    }
}
#[clumsy_compute_macros::test]
async fn fixed_state_is_capacity_bounded_and_commits_whole_steps() -> Result<()> {
    let config = DecoderConfig {
        lane_count: 2,
        max_seq_len: 4096,
        max_cache_bytes: 128,
        cache_mode: clumsy_transformer::decoder::CacheMode::Host,
        ..Default::default()
    };
    let mut decoder = TokenDecoder::new(&FixedState, config).await?;
    assert_eq!(decoder.usage().allocated_bytes, 128);
    assert_eq!(decoder.usage().capacity_blocks, 0);
    assert_eq!(decoder.layout().token_capacity, 0);
    let one = [U24::new(1)];
    let pair = [U24::new(1), U24::new(2)];
    let failure = [U24::new(7)];
    decoder
        .append(&[
            LaneInput { lane: 0, tokens: &pair },
            LaneInput { lane: 1, tokens: &one },
        ])
        .await?;
    let before = [decoder.info(0)?, decoder.info(1)?];
    assert!(
        decoder
            .append(&[
                LaneInput { lane: 0, tokens: &one },
                LaneInput {
                    lane: 1,
                    tokens: &failure
                }
            ])
            .await
            .is_err()
    );
    assert_eq!([decoder.info(0)?, decoder.info(1)?], before);
    let value = decoder
        .append(&[LaneInput { lane: 0, tokens: &one }, LaneInput { lane: 1, tokens: &one }])
        .await?;
    assert_eq!(value.as_slice::<f32>()?[0], 3.);
    assert_eq!(value.as_slice::<f32>()?[8], 2.);
    let before = decoder.info(0)?;
    let suspend = [U24::new(6)];
    {
        let inputs = [LaneInput {
            lane: 0,
            tokens: &suspend,
        }];
        let mut pending = std::pin::pin!(decoder.append(&inputs));
        let mut context = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(std::future::Future::poll(pending.as_mut(), &mut context).is_pending());
    }
    assert_eq!(decoder.info(0)?, before);
    decoder.offload(0).await?;
    decoder.reset(1)?;
    decoder.fork(0, 1).await?;
    assert_eq!(decoder.info(1)?.seq_len, 3);
    let value = decoder.append(&[LaneInput { lane: 1, tokens: &one }]).await?;
    assert_eq!(value.as_slice::<f32>()?[0], 4.);
    decoder.restore(0).await?;
    let value = decoder.append(&[LaneInput { lane: 0, tokens: &one }]).await?;
    assert_eq!(value.as_slice::<f32>()?[0], 4.);
    decoder.reset(1)?;
    assert_eq!(decoder.info(1)?.initialized_recurrent_groups, 0);
    assert_eq!(decoder.reuse_prefix(1, &pair)?, 0);
    assert_eq!(decoder.usage().allocated_bytes, 128);
    Ok(())
}
