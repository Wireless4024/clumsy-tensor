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

pub(super) struct Budget {
    capacity: usize,
    bytes: AtomicU64,
    image_bytes: AtomicU64,
    embedding_bytes: AtomicU64,
}
impl Budget {
    pub fn new(capacity: usize) -> Arc<Self> {
        Arc::new(Self {
            capacity,
            bytes: AtomicU64::new(0),
            image_bytes: AtomicU64::new(0),
            embedding_bytes: AtomicU64::new(0),
        })
    }
    pub fn managed_bytes(&self) -> u64 {
        self.bytes
            .load(Ordering::Acquire)
            .saturating_add(self.image_bytes.load(Ordering::Acquire))
            .saturating_add(self.embedding_bytes.load(Ordering::Acquire))
    }
    #[cfg(any(feature = "audio-io", test))]
    pub fn reserve(self: &Arc<Self>, bytes: u64) -> Result<Lease, ApiError> {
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
        self.bytes
            .try_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                used.checked_add(bytes).filter(|&next| next <= limit)
            })
            .map_err(|_| {
                ApiError::new(
                    StatusCode::TOO_MANY_REQUESTS,
                    "speech_output_busy",
                    "wait for previous speech responses to finish before requesting more audio",
                )
            })?;
        Ok(Lease {
            budget: self.clone(),
            bytes,
            kind: Kind::Speech,
        })
    }
    pub fn reserve_embedding(self: &Arc<Self>, bytes: u64, maximum: u64) -> Result<Lease, ApiError> {
        let limit = (self.capacity as u64)
            .checked_mul(maximum)
            .ok_or_else(|| ApiError::internal("embedding response capacity overflow"))?;
        if bytes == 0 || bytes > maximum || bytes > isize::MAX as u64 {
            return Err(ApiError::invalid(
                "input",
                "embedding response exceeds its configured budget",
            ));
        }
        self.embedding_bytes
            .try_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                used.checked_add(bytes).filter(|&next| next <= limit)
            })
            .map_err(|_| {
                ApiError::new(
                    StatusCode::TOO_MANY_REQUESTS,
                    "embedding_output_busy",
                    "wait for previous embedding responses to finish",
                )
            })?;
        Ok(Lease {
            budget: self.clone(),
            bytes,
            kind: Kind::Embedding,
        })
    }
    fn reserve_image(self: &Arc<Self>) -> Result<ImageLease, ApiError> {
        let limit = u64::try_from(self.capacity)
            .ok()
            .and_then(|slots| slots.checked_mul(IMAGE_RESPONSE_BYTES))
            .ok_or_else(|| ApiError::internal("image response capacity overflow"))?;
        self.image_bytes
            .try_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                used.checked_add(IMAGE_RESPONSE_BYTES).filter(|&next| next <= limit)
            })
            .map_err(|_| {
                ApiError::new(
                    StatusCode::TOO_MANY_REQUESTS,
                    "image_output_busy",
                    "wait for previous image responses to finish before requesting another image",
                )
            })?;
        Ok(ImageLease {
            budget: self.clone(),
            bytes: IMAGE_RESPONSE_BYTES,
        })
    }
    pub fn status(&self) -> Value {
        json!({"managed_bytes":self.managed_bytes(),"response_slots":self.capacity,
            "max_bytes_per_response":crate::synthesize::MAX_WAV_BYTES,
            "image_managed_bytes":self.image_bytes.load(Ordering::Acquire),
            "embedding_managed_bytes":self.embedding_bytes.load(Ordering::Acquire),
            "max_image_bytes_per_response":IMAGE_RESPONSE_BYTES})
    }
}

/// Shared by the operation, output and completed response. Reservations added
/// after streaming starts remain visible to every logical response owner.
#[derive(Clone, Default)]
pub(super) struct Retention {
    leases: Rc<RefCell<Vec<Arc<ImageLease>>>>,
}
impl Retention {
    pub fn reserve_image(&self, budget: &Arc<Budget>) -> Result<(), ApiError> {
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
            Bytes::from_owner(RetainedBytes { bytes, _leases: leases })
        }
    }
}
struct ImageLease {
    budget: Arc<Budget>,
    bytes: u64,
}
impl Drop for ImageLease {
    fn drop(&mut self) {
        self.budget.image_bytes.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}
struct RetainedBytes {
    // Release backing before its charge, including the last Hyper frame/slice.
    bytes: Vec<u8>,
    _leases: Vec<Arc<ImageLease>>,
}
impl AsRef<[u8]> for RetainedBytes {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

enum Kind {
    #[cfg(any(feature = "audio-io", test))]
    Speech,
    Embedding,
}
pub(super) struct Lease {
    budget: Arc<Budget>,
    bytes: u64,
    kind: Kind,
}
impl Drop for Lease {
    fn drop(&mut self) {
        let counter = match self.kind {
            #[cfg(any(feature = "audio-io", test))]
            Kind::Speech => &self.budget.bytes,
            Kind::Embedding => &self.budget.embedding_bytes,
        };
        counter.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}
impl Lease {
    pub fn into_bytes(self, bytes: Vec<u8>) -> Result<Bytes, ApiError> {
        if bytes.capacity() as u64 > self.bytes {
            return Err(ApiError::internal("response allocation exceeds its reservation"));
        }
        Ok(Bytes::from_owner(Owned { bytes, _lease: self }))
    }
}
struct Owned {
    // Field drop order frees backing before releasing its charge. No local Rc,
    // numerical owner or FIFO lease crosses into the Send byte owner.
    bytes: Vec<u8>,
    _lease: Lease,
}
impl AsRef<[u8]> for Owned {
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

    fn image_item() -> Value {
        json!({"id":"img_retained","type":"image_generation_call","status":"completed","result":"cG5n"})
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
                    response: json!({"id":operation.meta.id,"status":"completed","output":[image_item()]}),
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
            let response = transport::respond(output, stream, LocalSocket::new(peer), false, None).await?;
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
        let mut body = transport::respond(output, true, LocalSocket::new(peer), false, None)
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
