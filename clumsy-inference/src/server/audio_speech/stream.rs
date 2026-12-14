//! Bounded PCM16 audio and OpenAI speech SSE. Output credits follow the last byte owner,
//! including Hyper frames and slices, rather than only the channel dequeue.
use super::super::*;
use super::SpeechResult;
use base64::Engine;
use clumsy_transformer::qwen::qwen3_tts::{
    SynthesisChunk,
    SynthesisSummary,
};
use std::{
    future::Future,
    io::Write,
    pin::Pin,
    sync::Arc,
    task::{
        Context,
        Poll,
    },
};
use tokio::sync::{
    OwnedSemaphorePermit,
    Semaphore,
};

const OUTPUT_SLOTS: usize = 2;
const OUTPUT_STALL_TIMEOUT: Duration = Duration::from_secs(30);
const EVENT_ENVELOPE: usize = 1024;
const META_BYTES: usize = 8192;

fn pcm_bytes(chunk_frames: usize) -> usize {
    chunk_frames * 1920 * 2
}
fn event_bytes(chunk_frames: usize) -> usize {
    pcm_bytes(chunk_frames).div_ceil(3) * 4 + EVENT_ENVELOPE
}

/// Two credited serialized chunks, one incoming F32 vector, its PCM16 copy,
/// and bounded terminal metadata plus JSON scratch. The producer acquires
/// a credit before serializing, so its in-progress event is one of the two slots.
pub(super) fn reservation_bytes(chunk_frames: usize) -> u64 {
    (OUTPUT_SLOTS * event_bytes(chunk_frames) + 3 * pcm_bytes(chunk_frames) + 4 * META_BYTES) as u64
}

struct OwnedBytes {
    // Backing is released before its quota and flow-control owners. No model,
    // device, local Rc or FIFO admission crosses into the Send byte backing.
    bytes: Vec<u8>,
    _reservation: Arc<output::Lease>,
    _credit: Option<OwnedSemaphorePermit>,
}
impl AsRef<[u8]> for OwnedBytes {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}
fn owned(bytes: Vec<u8>, reservation: &Arc<output::Lease>, credit: Option<OwnedSemaphorePermit>) -> Bytes {
    Bytes::from_owner(OwnedBytes {
        bytes,
        _reservation: reservation.clone(),
        _credit: credit,
    })
}

pub(super) struct Producer {
    sse: bool,
    chunk_frames: usize,
    sample_offset: usize,
    seed: Option<u64>,
    send: mpsc::Sender<Bytes>,
    credits: Arc<Semaphore>,
    reservation: Arc<output::Lease>,
    stall_timeout: Duration,
}
impl Producer {
    pub(super) fn chunk_frames(&self) -> usize {
        self.chunk_frames
    }

    pub(super) fn check_summary(&self, summary: &SynthesisSummary) -> Result<(), ApiError> {
        if summary.sample_rate != 24_000
            || summary.frames == 0
            || summary.frames.checked_mul(1920) != Some(self.sample_offset)
            || summary.samples != self.sample_offset
            || self.seed != Some(summary.seed)
        {
            return Err(ApiError::internal(
                "speech terminal metadata does not match its published chunks",
            ));
        }
        Ok(())
    }

    pub(super) async fn send(&mut self, chunk: SynthesisChunk) -> Result<(), ApiError> {
        let samples = chunk.frames.checked_mul(1920);
        if chunk.frames == 0
            || chunk.frames > self.chunk_frames
            || samples != Some(chunk.samples.len())
            || chunk.samples.capacity() > self.chunk_frames * 1920
            || chunk.sample_rate != 24_000
            || chunk.sample_offset != self.sample_offset
            || self.seed.is_some_and(|seed| seed != chunk.seed)
            || !chunk
                .samples
                .iter()
                .all(|sample| sample.is_finite() && sample.abs() <= 1.)
        {
            return Err(ApiError::internal("invalid native speech stream chunk"));
        }
        let next_offset = self
            .sample_offset
            .checked_add(chunk.samples.len())
            .filter(|&samples| samples <= 300 * 1920)
            .ok_or_else(|| ApiError::internal("speech stream sample extent overflow"))?;
        let seed = chunk.seed;
        clumsy_runtime::time::timeout(self.stall_timeout, async {
            let credit = self
                .credits
                .clone()
                .acquire_owned()
                .await
                .map_err(|_| ApiError::cancelled())?;
            let mut raw = Vec::with_capacity(chunk.samples.len() * 2);
            for &sample in &chunk.samples {
                raw.extend_from_slice(&pcm16(sample).to_le_bytes());
            }
            if !self.sse {
                drop(chunk);
                return self
                    .send
                    .send(owned(raw, &self.reservation, Some(credit)))
                    .await
                    .map_err(|_| ApiError::cancelled());
            }
            // Serialize the base64 payload directly into its final allocation;
            // a JSON Value/String copy of the audio would defeat this bound.
            let maximum = event_bytes(self.chunk_frames);
            let mut bytes = Vec::with_capacity(maximum);
            bytes.extend_from_slice(b"event: speech.audio.delta\ndata: {\"type\":\"speech.audio.delta\",\"audio\":\"");
            let start = bytes.len();
            let encoded = raw.len().div_ceil(3) * 4;
            if start + encoded + 4 > maximum || raw.capacity() > pcm_bytes(self.chunk_frames) {
                return Err(ApiError::internal("speech event exceeds its reserved extent"));
            }
            bytes.resize(start + encoded, 0);
            base64::engine::general_purpose::STANDARD
                .encode_slice(&raw, &mut bytes[start..])
                .map_err(ApiError::internal)?;
            bytes.extend_from_slice(b"\"}\n\n");
            if bytes.capacity() > maximum {
                return Err(ApiError::internal("speech event allocation exceeds its reservation"));
            }
            drop(raw);
            drop(chunk);
            self.send
                .send(owned(bytes, &self.reservation, Some(credit)))
                .await
                .map_err(|_| ApiError::cancelled())
        })
        .await
        .map_err(|_| ApiError::slow())??;
        self.seed = Some(seed);
        self.sample_offset = next_offset;
        Ok(())
    }
}

pub(in crate::server) struct StreamBody {
    sse: bool,
    chunks: mpsc::Receiver<Bytes>,
    result: oneshot::Receiver<Result<SpeechResult, ApiError>>,
    cancel: Rc<engine::Cancellation>,
    peer: Option<futures_util::future::LocalBoxFuture<'static, std::io::Result<usize>>>,
    reservation: Arc<output::Lease>,
    ended: bool,
}

fn metadata(kind: &str, value: Value, reservation: &Arc<output::Lease>) -> Bytes {
    let mut bytes = Vec::with_capacity(META_BYTES);
    write!(bytes, "event: {kind}\ndata: ").expect("writing a Vec cannot fail");
    serde_json::to_writer(&mut bytes, &value).expect("JSON metadata serializes");
    bytes.extend_from_slice(b"\n\n");
    // Terminal metadata contains only a fixed event name and bounded token counts.
    assert!(
        bytes.capacity() <= META_BYTES,
        "speech metadata exceeded its reservation"
    );
    owned(bytes, reservation, None)
}

pub(super) fn channel(
    sse: bool,
    chunk_frames: usize,
    reservation: output::Lease,
    cancel: Rc<engine::Cancellation>,
    peer: Option<LocalSocket>,
    result: oneshot::Receiver<Result<SpeechResult, ApiError>>,
) -> (Producer, StreamBody) {
    let reservation = Arc::new(reservation);
    let (send, chunks) = mpsc::channel(OUTPUT_SLOTS);
    (
        Producer {
            sse,
            chunk_frames,
            sample_offset: 0,
            seed: None,
            send,
            credits: Arc::new(Semaphore::new(OUTPUT_SLOTS)),
            reservation: reservation.clone(),
            stall_timeout: OUTPUT_STALL_TIMEOUT,
        },
        StreamBody {
            sse,
            chunks,
            result,
            cancel,
            peer: peer.map(|peer| peer.peer_read()),
            reservation,
            ended: false,
        },
    )
}
impl StreamBody {
    pub(in crate::server) fn ended(&self) -> bool {
        self.ended
    }

    pub(in crate::server) fn poll(&mut self, cx: &mut Context<'_>) -> Poll<Option<Result<Bytes, ApiError>>> {
        if let Some(peer) = &mut self.peer
            && let Poll::Ready(read) = peer.as_mut().poll(cx)
        {
            self.cancel.cancel(transport::peer_error(read));
            self.peer.take();
        }
        if self.ended {
            return Poll::Ready(None);
        }
        if let Poll::Ready(Some(chunk)) = self.chunks.poll_recv(cx) {
            return Poll::Ready(Some(Ok(chunk)));
        }
        match Pin::new(&mut self.result).poll(cx) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(result) => {
                self.ended = true;
                self.peer.take();
                // The worker sends this only after closing the chunk sender,
                // draining accepted I/O, synchronizing and releasing admission.
                let result = result.unwrap_or_else(|_| Err(ApiError::internal("speech worker stopped")));
                match result {
                    Err(error) => Poll::Ready(Some(Err(error))),
                    Ok(_) if !self.sse => Poll::Ready(None),
                    Ok(result) => {
                        let usage = json!({"input_tokens":result.input_tokens,
                            "output_tokens":result.output_tokens,
                            "total_tokens":result.input_tokens + result.output_tokens});
                        Poll::Ready(Some(Ok(metadata(
                            "speech.audio.done",
                            json!({"type":"speech.audio.done","usage":usage}),
                            &self.reservation,
                        ))))
                    }
                }
            }
        }
    }
}
impl Drop for StreamBody {
    fn drop(&mut self) {
        if !self.ended {
            self.cancel.cancel(ApiError::cancelled());
        }
    }
}

/// Explicit PCM encoding rounds to nearest integer and saturates the positive
/// endpoint; synthesis and the F32 WAV path retain their native sample values.
fn pcm16(sample: f32) -> i16 {
    (sample * 32768.).round().clamp(-32768., 32767.) as i16
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::poll_fn;

    fn chunk(frame: usize) -> SynthesisChunk {
        let mut samples = vec![0.; 1920];
        samples[..5].copy_from_slice(&[-1., -0.5, 0., 0.5, 1.]);
        SynthesisChunk {
            samples,
            sample_rate: 24_000,
            sample_offset: frame * 1920,
            frames: 1,
            seed: 721,
        }
    }
    fn done(frames: usize) -> SpeechResult {
        SpeechResult {
            bytes: None,
            frames,
            samples: frames * 1920,
            finish: "length",
            seed: 721,
            input_tokens: 12,
            output_tokens: frames * 16,
        }
    }
    fn value(bytes: &Bytes) -> Value {
        serde_json::from_str(
            std::str::from_utf8(bytes)
                .unwrap()
                .lines()
                .find_map(|line| line.strip_prefix("data: "))
                .unwrap(),
        )
        .unwrap()
    }
    #[clumsy_compute_macros::test]
    async fn pcm_sse_order_and_final_byte_ownership() -> Result<()> {
        let budget = output::Budget::new(1);
        let reserved = reservation_bytes(1);
        let cancel = Rc::new(engine::Cancellation::default());
        let (finished, result) = oneshot::channel();
        let (mut producer, mut body) = channel(true, 1, budget.reserve(reserved)?, cancel.clone(), None, result);
        producer.send(chunk(0)).await?;
        producer.send(chunk(1)).await?;
        let first = poll_fn(|cx| body.poll(cx)).await.unwrap()?;
        let event = value(&first);
        assert_eq!(event["type"], "speech.audio.delta");
        assert_eq!(event.as_object().unwrap().len(), 2);
        let pcm = base64::engine::general_purpose::STANDARD.decode(event["audio"].as_str().unwrap())?;
        assert_eq!(pcm.len(), 3840);
        assert_eq!(
            pcm.as_chunks::<2>().0[..5]
                .iter()
                .map(|v| i16::from_le_bytes(*v))
                .collect::<Vec<_>>(),
            [-32768, -16384, 0, 16384, 32767]
        );
        let held = first.slice(..1);
        drop(first);
        let mut pending = Box::pin(producer.send(chunk(2)));
        assert!(poll_fn(|cx| Poll::Ready(pending.as_mut().poll(cx))).await.is_pending());
        drop(held);
        pending.await?;
        drop(producer);
        assert!(finished.send(Ok(done(3))).is_ok());
        for _ in 0..2 {
            drop(poll_fn(|cx| body.poll(cx)).await.unwrap()?);
        }
        let terminal = poll_fn(|cx| body.poll(cx)).await.unwrap()?;
        assert_eq!(
            value(&terminal),
            json!({"type":"speech.audio.done","usage":{
            "input_tokens":12,"output_tokens":48,"total_tokens":60}})
        );
        assert!(poll_fn(|cx| body.poll(cx)).await.is_none());
        drop(body);
        assert_eq!(budget.managed_bytes(), reserved);
        drop(terminal);
        assert_eq!(budget.managed_bytes(), 0);
        assert!(!cancel.is_cancelled());
        Ok(())
    }
    #[clumsy_compute_macros::test]
    async fn failed_raw_and_sse_bodies_are_errors_after_accepted_audio() -> Result<()> {
        for sse in [false, true] {
            let budget = output::Budget::new(1);
            let cancel = Rc::new(engine::Cancellation::default());
            let (finished, result) = oneshot::channel();
            let (mut producer, mut body) = channel(sse, 1, budget.reserve(reservation_bytes(1))?, cancel, None, result);
            producer.stall_timeout = Duration::ZERO;
            producer.send(chunk(0)).await?;
            producer.send(chunk(1)).await?;
            let error = producer.send(chunk(2)).await.unwrap_err();
            assert_eq!(error.code, "slow_consumer");
            drop(producer);
            assert!(finished.send(Err(error)).is_ok());
            for _ in 0..2 {
                drop(poll_fn(|cx| body.poll(cx)).await.unwrap()?);
            }
            assert_eq!(
                poll_fn(|cx| body.poll(cx)).await.unwrap().unwrap_err().code,
                "slow_consumer"
            );
            assert!(body.ended());
            assert!(poll_fn(|cx| body.poll(cx)).await.is_none());
            drop(body);
            assert_eq!(budget.managed_bytes(), 0);
        }
        Ok(())
    }
    #[clumsy_compute_macros::test]
    async fn raw_pcm_success_and_disconnect() -> Result<()> {
        for success in [false, true] {
            let budget = output::Budget::new(1);
            let cancel = Rc::new(engine::Cancellation::default());
            let (finished, result) = oneshot::channel();
            let (mut producer, mut body) = channel(
                false,
                1,
                budget.reserve(reservation_bytes(1))?,
                cancel.clone(),
                None,
                result,
            );
            let mut invalid = chunk(0);
            invalid.samples[0] = f32::NAN;
            assert!(producer.send(invalid).await.is_err());
            producer.send(chunk(0)).await?;
            let pcm = poll_fn(|cx| body.poll(cx)).await.unwrap()?;
            assert_eq!(pcm.len(), 3840);
            drop(pcm);
            if success {
                drop(producer);
                assert!(finished.send(Ok(done(1))).is_ok());
                assert!(poll_fn(|cx| body.poll(cx)).await.is_none());
                assert!(body.ended());
                drop(body);
                assert!(!cancel.is_cancelled());
            } else {
                drop(body);
                assert!(cancel.is_cancelled());
                assert!(producer.send(chunk(1)).await.is_err());
                drop(producer);
                drop(finished);
            }
            assert_eq!(budget.managed_bytes(), 0);
        }
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn maximum_chunk_stays_within_reserved_wire_extent() -> Result<()> {
        for sse in [false, true] {
            let budget = output::Budget::new(1);
            let (finished, result) = oneshot::channel();
            let cancel = Rc::new(engine::Cancellation::default());
            let (mut producer, mut body) =
                channel(sse, 16, budget.reserve(reservation_bytes(16))?, cancel, None, result);
            let mut samples = chunk(0);
            samples.frames = 16;
            samples.samples = vec![1.; 16 * 1920];
            producer.send(samples).await?;
            let bytes = poll_fn(|cx| body.poll(cx)).await.unwrap()?;
            assert!(bytes.len() <= event_bytes(16));
            if sse {
                assert_eq!(
                    base64::engine::general_purpose::STANDARD
                        .decode(value(&bytes)["audio"].as_str().unwrap())?
                        .len(),
                    pcm_bytes(16)
                );
            } else {
                assert_eq!(bytes.len(), pcm_bytes(16));
            }
            drop(bytes);
            drop(producer);
            assert!(finished.send(Ok(done(16))).is_ok());
            while let Some(bytes) = poll_fn(|cx| body.poll(cx)).await {
                drop(bytes?);
            }
            drop(body);
            assert_eq!(budget.managed_bytes(), 0);
        }
        Ok(())
    }
}
