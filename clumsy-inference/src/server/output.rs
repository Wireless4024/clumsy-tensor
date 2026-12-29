//! Bounded response backing that outlives numerical admission and HTTP bodies.
use super::*;
use std::sync::{
    Arc,
    atomic::{
        AtomicU64,
        Ordering,
    },
};

pub(super) const MAX_IMAGE_BASE64_BYTES: usize = image_generation::TOOL_PNG_LIMIT.div_ceil(3) * 4;
// One image per response. Twelve bounded base64 extents cover the parent result,
// event/SSE Values, transient JSON copies, geometric serialization growth and
// both emitted image-bearing frames. In-progress items omit the image result.
// The envelope allowance is separate from the existing bounded text history.
pub(super) const IMAGE_RESPONSE_BYTES: u64 = 12 * MAX_IMAGE_BASE64_BYTES as u64 + 1024 * 1024;

/// Each reservation owns just its counter. The limit is supplied at admission:
/// an embedding configuration can change while older responses are still live.
pub(super) trait ByteBudget: Clone {
    fn managed_bytes(&self) -> u64;
    fn try_update(&self, update: impl Fn(u64) -> Option<u64>) -> bool;
    fn release(&self, bytes: u64);

    fn reserve_bytes(&self, bytes: u64, limit: u64) -> Option<Lease<Self>> {
        self.try_update(|used| used.checked_add(bytes).filter(|&next| next <= limit))
            .then(|| Lease {
                budget: self.clone(),
                bytes,
            })
    }
}

impl ByteBudget for Arc<AtomicU64> {
    fn managed_bytes(&self) -> u64 {
        self.load(Ordering::Acquire)
    }
    fn try_update(&self, update: impl Fn(u64) -> Option<u64>) -> bool {
        self.as_ref()
            .try_update(Ordering::AcqRel, Ordering::Acquire, update)
            .is_ok()
    }
    fn release(&self, bytes: u64) {
        self.fetch_sub(bytes, Ordering::AcqRel);
    }
}

#[derive(Clone)]
pub(super) struct Budget {
    capacity: usize,
    speech: Arc<AtomicU64>,
    images: Arc<AtomicU64>,
    embeddings: Arc<AtomicU64>,
}
impl Budget {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            speech: Arc::default(),
            images: Arc::default(),
            embeddings: Arc::default(),
        }
    }
    pub fn managed_bytes(&self) -> u64 {
        self.speech
            .managed_bytes()
            .saturating_add(self.images.managed_bytes())
            .saturating_add(self.embeddings.managed_bytes())
    }
    #[cfg(any(feature = "audio-io", test))]
    pub fn reserve(&self, bytes: u64) -> Result<Lease, ApiError> {
        let limit = u64::try_from(self.capacity)
            .ok()
            .and_then(|slots| slots.checked_mul(crate::synthesize::MAX_WAV_BYTES as u64))
            .ok_or_else(|| ApiError::internal("speech output capacity overflow"))?;
        if bytes == 0 || bytes > crate::synthesize::MAX_WAV_BYTES as u64 {
            return Err(ApiError::invalid(
                "max_frames",
                "speech output exceeds the bounded WAV limit",
            ));
        }
        self.speech.reserve_bytes(bytes, limit).ok_or_else(|| {
            ApiError::new(
                StatusCode::TOO_MANY_REQUESTS,
                "speech_output_busy",
                "wait for previous speech responses to finish before requesting more audio",
            )
        })
    }
    pub fn reserve_embedding(&self, bytes: u64, maximum: u64) -> Result<Lease, ApiError> {
        let limit = (self.capacity as u64)
            .checked_mul(maximum)
            .ok_or_else(|| ApiError::internal("embedding response capacity overflow"))?;
        if bytes == 0 || bytes > maximum || bytes > isize::MAX as u64 {
            return Err(ApiError::invalid(
                "input",
                "embedding response exceeds its configured budget",
            ));
        }
        self.embeddings.reserve_bytes(bytes, limit).ok_or_else(|| {
            ApiError::new(
                StatusCode::TOO_MANY_REQUESTS,
                "embedding_output_busy",
                "wait for previous embedding responses to finish",
            )
        })
    }
    fn reserve_image(&self) -> Result<Lease, ApiError> {
        let limit = u64::try_from(self.capacity)
            .ok()
            .and_then(|slots| slots.checked_mul(IMAGE_RESPONSE_BYTES))
            .ok_or_else(|| ApiError::internal("image response capacity overflow"))?;
        self.images.reserve_bytes(IMAGE_RESPONSE_BYTES, limit).ok_or_else(|| {
            ApiError::new(
                StatusCode::TOO_MANY_REQUESTS,
                "image_output_busy",
                "wait for previous image responses to finish before requesting another image",
            )
        })
    }
    pub fn status(&self) -> Value {
        json!({"managed_bytes":self.managed_bytes(),"response_slots":self.capacity,
            "max_bytes_per_response":crate::synthesize::MAX_WAV_BYTES,
            "image_managed_bytes":self.images.managed_bytes(),
            "embedding_managed_bytes":self.embeddings.managed_bytes(),
            "max_image_bytes_per_response":IMAGE_RESPONSE_BYTES})
    }
}

/// Shared by the operation, output and completed response. Reservations added
/// after streaming starts remain visible to every logical response owner.
#[derive(Clone, Default)]
pub(super) struct Retention {
    leases: Rc<RefCell<Vec<Arc<Lease>>>>,
}
impl Retention {
    pub fn reserve_image(&self, budget: &Budget) -> Result<(), ApiError> {
        self.leases.borrow_mut().push(Arc::new(budget.reserve_image()?));
        Ok(())
    }
    /// Serialized backing can outlive its body, logical response and FIFO turn.
    /// Snapshot only Send owners into Bytes; the local ledger never crosses it.
    pub fn bytes(&self, bytes: Vec<u8>) -> Bytes {
        let leases = self.leases.borrow().clone();
        if leases.is_empty() {
            Bytes::from(bytes)
        } else {
            owned(bytes, leases)
        }
    }
}

pub(super) struct Lease<B: ByteBudget = Arc<AtomicU64>> {
    budget: B,
    bytes: u64,
}
impl<B: ByteBudget> Drop for Lease<B> {
    fn drop(&mut self) {
        self.budget.release(self.bytes);
    }
}
impl Lease {
    pub fn into_bytes(self, bytes: Vec<u8>) -> Result<Bytes, ApiError> {
        if bytes.capacity() as u64 > self.bytes {
            return Err(ApiError::internal("response allocation exceeds its reservation"));
        }
        Ok(owned(bytes, self))
    }
}
pub(super) fn owned(bytes: Vec<u8>, lease: impl Send + 'static) -> Bytes {
    Bytes::from_owner(Owned { bytes, _lease: lease })
}
struct Owned<L> {
    // Field drop order frees backing before releasing its charge. No local Rc,
    // numerical owner or FIFO lease crosses into the Send byte owner.
    bytes: Vec<u8>,
    _lease: L,
}
impl<L> AsRef<[u8]> for Owned<L> {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyper::body::Body;
    use std::{
        pin::Pin,
        task::Poll,
    };
    #[test]
    fn embedding_backing_retains_its_independent_charge() -> Result<()> {
        let budget = Budget::new(1);
        let lease = budget.reserve_embedding(1024, 1024)?;
        assert!(budget.reserve_embedding(1, 1024).is_err());
        let speech = budget.reserve(16)?;
        let bytes = lease.into_bytes(vec![7; 32])?;
        let slice = bytes.slice(1..8);
        let mut body = ResponseBody::full(bytes);
        let mut context = std::task::Context::from_waker(std::task::Waker::noop());
        let frame = match Pin::new(&mut body).poll_frame(&mut context) {
            Poll::Ready(Some(Ok(frame))) => frame.into_data().unwrap(),
            _ => panic!("expected embedding response frame"),
        };
        drop(body);
        drop(frame);
        assert_eq!(budget.managed_bytes(), 1040);
        drop(slice);
        assert_eq!(budget.managed_bytes(), 16);
        drop(speech);
        assert_eq!(budget.managed_bytes(), 0);
        assert!(budget.reserve_embedding(8, 1024)?.into_bytes(vec![0; 9]).is_err());
        assert_eq!(budget.managed_bytes(), 0);
        Ok(())
    }
    #[test]
    fn response_backing_survives_body_frames_and_slices() -> Result<()> {
        let budget = Budget::new(1);
        let maximum = crate::synthesize::MAX_WAV_BYTES as u64;
        let lease = budget.reserve(maximum)?;
        assert!(budget.reserve(1).is_err());
        assert_eq!(budget.managed_bytes(), maximum);
        let bytes = lease.into_bytes(vec![3; 32])?;
        let slice = bytes.slice(1..8);
        let mut body = ResponseBody::full(bytes);
        let mut context = std::task::Context::from_waker(std::task::Waker::noop());
        let frame = match Pin::new(&mut body).poll_frame(&mut context) {
            Poll::Ready(Some(Ok(frame))) => frame,
            _ => panic!("expected a full body frame"),
        };
        drop(body);
        assert_eq!(budget.managed_bytes(), maximum);
        let mut frame = frame.into_data().unwrap();
        let clone = frame.clone();
        hyper::body::Buf::advance(&mut frame, 31);
        drop(frame);
        drop(slice);
        assert_eq!(budget.managed_bytes(), maximum);
        drop(clone);
        assert_eq!(budget.managed_bytes(), 0);
        let (send, receive) = oneshot::channel();
        drop(receive);
        let bytes = budget.reserve(maximum)?.into_bytes(vec![1; 64])?;
        drop(send.send(bytes));
        assert_eq!(budget.managed_bytes(), 0);
        assert!(budget.reserve(8)?.into_bytes(vec![0; 9]).is_err());
        assert_eq!(budget.managed_bytes(), 0);
        assert!(budget.reserve(maximum).is_ok());
        Ok(())
    }

    #[test]
    fn image_response_retention_survives_logical_owners_and_body_frames() -> Result<()> {
        let budget = Budget::new(1);
        let operation = Retention::default();
        let output = operation.clone();
        operation.reserve_image(&budget)?;
        let completed = output.clone();
        assert_eq!(budget.managed_bytes(), IMAGE_RESPONSE_BYTES);
        assert_eq!(
            Retention::default().reserve_image(&budget).unwrap_err().code,
            "image_output_busy"
        );
        let image_frame = output.bytes(vec![3; 32]);
        let image_slice = image_frame.slice(1..8);
        let mut body = ResponseBody::full(completed.bytes(vec![4; 48]));
        let mut context = std::task::Context::from_waker(std::task::Waker::noop());
        let frame = match Pin::new(&mut body).poll_frame(&mut context) {
            Poll::Ready(Some(Ok(frame))) => frame.into_data().unwrap(),
            _ => panic!("expected a full response frame"),
        };
        let retained_frame = frame.clone();
        drop(operation);
        drop(output);
        drop(completed);
        drop(body);
        drop(frame);
        assert_eq!(budget.managed_bytes(), IMAGE_RESPONSE_BYTES);
        drop(image_frame);
        drop(retained_frame);
        assert_eq!(budget.managed_bytes(), IMAGE_RESPONSE_BYTES);
        drop(image_slice);
        assert_eq!(budget.managed_bytes(), 0);

        let retention = Retention::default();
        retention.reserve_image(&budget)?;
        let (send, receive) = oneshot::channel();
        drop(receive);
        drop(send.send(retention.bytes(vec![5; 32])));
        drop(retention);
        assert_eq!(budget.managed_bytes(), 0);
        Ok(())
    }

    #[test]
    fn image_and_speech_response_quotas_are_independent() -> Result<()> {
        let budget = Budget::new(1);
        let speech_bytes = crate::synthesize::MAX_WAV_BYTES as u64;
        let speech = budget.reserve(speech_bytes)?;
        let image = Retention::default();
        image.reserve_image(&budget)?;
        assert_eq!(budget.managed_bytes(), speech_bytes + IMAGE_RESPONSE_BYTES);
        assert_eq!(budget.reserve(1).err().unwrap().code, "speech_output_busy");
        assert_eq!(
            Retention::default().reserve_image(&budget).unwrap_err().code,
            "image_output_busy"
        );
        drop(speech);
        assert_eq!(budget.managed_bytes(), IMAGE_RESPONSE_BYTES);
        drop(image);
        assert_eq!(budget.managed_bytes(), 0);
        Ok(())
    }

    fn image_item() -> response::Item {
        response::Item::Image(Rc::new(
            json!({"id":"img_retained","type":"image_generation_call","status":"completed","result":"cG5n"}),
        ))
    }

    #[clumsy_compute_macros::test]
    async fn image_response_transport_retains_frames_and_omits_pending_payload() -> Result<()> {
        use http_body_util::BodyExt;
        for stream in [false, true] {
            let (service, _queue) = crate::server::tests::service(64, 1, "{{ messages[0].content }}")?;
            let budget = service.output_budget.clone();
            let (operation, output, done) = service.operation(None, 16, Sampling::default(), None, service.admit()?);
            operation.retention.reserve_image(&budget)?;
            operation.emit(engine::Event::Item(image_item()))?;
            assert!(
                done.send(Ok(engine::Completed {
                    response: response::Body::Generation(response::Generation {
                        meta: operation.meta.clone(),
                        items: Box::new([image_item()]),
                        usage: Default::default(),
                        incomplete: None,
                        plans: Box::new([])
                    }),
                    metrics: engine::Metrics::default(),
                    retention: operation.retention.clone(),
                }))
                .is_ok()
            );
            drop(operation);
            assert_eq!(service.accepted.get(), 0);
            let listener = clumsy_runtime::net::TcpListener::bind("127.0.0.1:0").await?;
            let _client = clumsy_runtime::net::TcpStream::connect(listener.local_addr()?).await?;
            let (peer, _) = listener.accept().await?;
            let response =
                transport::respond(output, stream, LocalSocket::new(peer), transport::View::Responses).await?;
            let mut body = response.into_body();
            let mut frames = Vec::new();
            while let Some(frame) = body.frame().await {
                frames.push(frame?.into_data().expect("data frame"));
            }
            let wire = String::from_utf8(frames.iter().flat_map(|bytes| bytes.iter().copied()).collect())?;
            if stream {
                let events = wire
                    .lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .map(serde_json::from_str::<Value>)
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let added = events
                    .iter()
                    .find(|event| event["type"] == "response.output_item.added")
                    .expect("image added event");
                assert_eq!(added["item"]["type"], "image_generation_call");
                assert_eq!(added["item"]["status"], "in_progress");
                assert!(added["item"]["result"].is_null());
                let image = events
                    .iter()
                    .find(|event| event["type"] == "response.output_item.done")
                    .expect("image done event");
                assert_eq!(image["item"]["result"], "cG5n");
                let complete = events
                    .iter()
                    .find(|event| event["type"] == "response.completed")
                    .expect("completed response event");
                assert_eq!(complete["response"]["output"][0]["result"], "cG5n");
            } else {
                let value: Value = serde_json::from_str(&wire)?;
                assert_eq!(value["output"][0]["result"], "cG5n");
            }
            drop(wire);
            let retained = frames.last().expect("serialized response frame").slice(..1);
            drop(frames);
            drop(body);
            assert_eq!(budget.managed_bytes(), IMAGE_RESPONSE_BYTES);
            drop(retained);
            assert_eq!(budget.managed_bytes(), 0);
        }
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn cancelled_image_stream_keeps_emitted_backing_charged_after_cleanup() -> Result<()> {
        use http_body_util::BodyExt;
        let (service, _queue) = crate::server::tests::service(64, 1, "{{ messages[0].content }}")?;
        let budget = service.output_budget.clone();
        let (operation, output, done) = service.operation(None, 16, Sampling::default(), None, service.admit()?);
        operation.retention.reserve_image(&budget)?;
        operation.emit(engine::Event::Item(image_item()))?;
        let cleanup = operation.permit.clone();
        let cancel = operation.cancel.clone();
        let listener = clumsy_runtime::net::TcpListener::bind("127.0.0.1:0").await?;
        let _client = clumsy_runtime::net::TcpStream::connect(listener.local_addr()?).await?;
        let (peer, _) = listener.accept().await?;
        let mut body = transport::respond(output, true, LocalSocket::new(peer), transport::View::Responses)
            .await?
            .into_body();
        let image = loop {
            let bytes = body
                .frame()
                .await
                .expect("pending image event")?
                .into_data()
                .expect("data frame");
            if std::str::from_utf8(&bytes)?.starts_with("event: response.output_item.done\n") {
                break bytes;
            }
        };
        assert!(!cancel.is_cancelled());
        drop(body);
        assert!(cancel.is_cancelled());
        drop(operation);
        drop(done);
        assert_eq!(service.accepted.get(), 1, "cleanup still owns the parent admission");
        drop(cleanup);
        assert_eq!(service.accepted.get(), 0);
        assert_eq!(budget.managed_bytes(), IMAGE_RESPONSE_BYTES);
        drop(image);
        assert_eq!(budget.managed_bytes(), 0);
        Ok(())
    }
}
