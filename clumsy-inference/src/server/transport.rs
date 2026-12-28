use super::*;
use clumsy_runtime::net::TcpStream;
use hyper::body::{
    Body,
    Frame,
    SizeHint,
};
use std::{
    future::Future,
    io::{
        self,
        IoSlice,
    },
    net::Shutdown,
    pin::Pin,
    task::{
        Context as TaskContext,
        Poll,
    },
};
/// Conservative backing for admitted HTTP transports, including queued bodies.
pub(super) fn retained_ingress_bytes(capacity: usize) -> Result<u64, ApiError> {
    let bytes = embeddings::INGRESS_BYTES.max(BODY_LIMIT);
    #[cfg(feature = "audio-io")]
    let bytes = bytes.max(crate::audio_input::MAX_AUDIO_BYTES + 65_536);
    #[cfg(feature = "image-io")]
    let bytes = bytes
        .max(media::IMAGE_BODY_LIMIT)
        .max(image_generation::EDIT_INGRESS_BYTES);
    (capacity as u64)
        .checked_mul(bytes as u64)
        .ok_or_else(|| ApiError::invalid("configuration", "retained transport extent overflow"))
}

#[cfg(all(test, feature = "image-io"))]
mod ingress_tests {
    use super::*;
    use clumsy_nn::resource::{
        Arena,
        Bundle,
        MemoryPolicy,
        Phase,
    };

    #[test]
    fn queued_edit_ingress_rejects_small_host_budget() -> Result<()> {
        let capacity = 16;
        // Fifteen waiting edits, each with four 30 MiB fields, fit the
        // per-image and whole-body limits before decoding at their FIFO turn.
        let queued_payload = 15 * 4 * 30 * 1024 * 1024u64;
        let retained = retained_ingress_bytes(capacity)?;
        let mut bundle = Bundle::default();
        let backing = bundle.backing("embedding/retained_host", Arena::Host { pinned: false }, retained);
        let request = bundle.component("embedding/request", [backing])?;
        let report = bundle.evaluate(
            &[Phase::new("embedding", [request])],
            &[backing],
            MemoryPolicy {
                host_bytes: Some(1024 * 1024 * 1024),
                ..Default::default()
            },
            |_| Ok(None),
        )?;
        println!(
            "INGRESS retained={retained} queued_payload={queued_payload} accepted={}",
            report.accepted
        );
        assert!(
            !report.accepted,
            "host admission must reject a budget below the queued edit backing"
        );
        assert!(retained >= queued_payload);
        let accepted = bundle.evaluate(
            &[Phase::new("embedding", [request])],
            &[backing],
            MemoryPolicy {
                host_bytes: Some(retained),
                ..Default::default()
            },
            |_| Ok(None),
        )?;
        assert!(accepted.accepted);
        Ok(())
    }
}

/// Hyper's borrowed-buffer interface over local readiness-based TCP.
/// Each syscall finishes before returning; no borrowed buffer reaches io_uring.
pub(super) struct HyperStream(TcpStream);
impl HyperStream {
    pub fn new(stream: TcpStream) -> Self {
        Self(stream)
    }
}
impl hyper::rt::Read for HyperStream {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        mut buffer: hyper::rt::ReadBufCursor<'_>,
    ) -> Poll<io::Result<()>> {
        if buffer.remaining() == 0 {
            return Poll::Ready(Ok(()));
        }
        // The socket only writes to the unfilled cursor and retains no borrow.
        // On success its returned prefix is initialized before advancing Hyper.
        let result = unsafe { self.0.poll_read_uninit(cx, buffer.as_mut()) };
        match result {
            Poll::Ready(Ok(count)) => {
                unsafe { buffer.advance(count) };
                Poll::Ready(Ok(()))
            }
            Poll::Ready(Err(error)) => Poll::Ready(Err(error)),
            Poll::Pending => Poll::Pending,
        }
    }
}
impl hyper::rt::Write for HyperStream {
    fn poll_write(self: Pin<&mut Self>, cx: &mut TaskContext<'_>, buffer: &[u8]) -> Poll<io::Result<usize>> {
        self.0.poll_write(cx, buffer)
    }
    fn poll_flush(self: Pin<&mut Self>, _cx: &mut TaskContext<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }
    fn poll_shutdown(self: Pin<&mut Self>, _cx: &mut TaskContext<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(self.0.shutdown(Shutdown::Write))
    }
    fn is_write_vectored(&self) -> bool {
        true
    }
    fn poll_write_vectored(
        self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        buffers: &[IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        self.0.poll_write_vectored(cx, buffers)
    }
}

pub(super) struct HyperTimer;
struct HyperSleep(clumsy_runtime::time::Sleep);
impl Future for HyperSleep {
    type Output = ();
    fn poll(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<()> {
        Pin::new(&mut self.get_mut().0).poll(cx)
    }
}
impl hyper::rt::Sleep for HyperSleep {}
impl hyper::rt::Timer for HyperTimer {
    fn sleep(&self, duration: Duration) -> Pin<Box<dyn hyper::rt::Sleep>> {
        Box::pin(HyperSleep(clumsy_runtime::time::sleep(duration)))
    }
    fn sleep_until(&self, deadline: Instant) -> Pin<Box<dyn hyper::rt::Sleep>> {
        Box::pin(HyperSleep(clumsy_runtime::time::sleep_until(deadline)))
    }
}

#[derive(Clone)]
pub(super) struct LocalSocket(TcpStream);
impl LocalSocket {
    pub fn new(stream: TcpStream) -> Self {
        Self(stream)
    }
    pub fn peer_read(&self) -> futures_util::future::LocalBoxFuture<'static, std::io::Result<usize>> {
        let stream = self.0.clone();
        Box::pin(async move {
            let mut byte = [0u8; 1];
            std::future::poll_fn(|cx| stream.poll_peek(cx, &mut byte)).await
        })
    }
}
pub(super) fn peer_error(read: std::io::Result<usize>) -> ApiError {
    if matches!(read,Ok(count) if count>0) {
        ApiError::new(
            StatusCode::BAD_REQUEST,
            "pipelining_unsupported",
            "HTTP request pipelining during generation is not supported",
        )
    } else {
        ApiError::cancelled()
    }
}

/// Concrete local body: boxing helpers would impose unnecessary Send bounds.
pub(super) struct ResponseBody {
    full: Option<Bytes>,
    stream: Option<Sse>,
    models: Option<models::Events>,
    #[cfg(feature = "audio-io")]
    speech: Option<audio_speech::StreamBody>,
}
impl ResponseBody {
    pub fn full(bytes: Bytes) -> Self {
        Self {
            full: Some(bytes),
            stream: None,
            models: None,
            #[cfg(feature = "audio-io")]
            speech: None,
        }
    }
    pub fn models(events: models::Events) -> Self {
        Self {
            full: None,
            stream: None,
            models: Some(events),
            #[cfg(feature = "audio-io")]
            speech: None,
        }
    }
    #[cfg(feature = "audio-io")]
    pub fn speech(speech: audio_speech::StreamBody) -> Self {
        Self {
            full: None,
            stream: None,
            models: None,
            speech: Some(speech),
        }
    }
}
impl Body for ResponseBody {
    type Data = Bytes;
    type Error = ApiError;
    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
    ) -> Poll<Option<std::result::Result<Frame<Bytes>, ApiError>>> {
        let body = self.get_mut();
        if let Some(bytes) = body.full.take() {
            return Poll::Ready(Some(Ok(Frame::data(bytes))));
        }
        if let Some(models) = &mut body.models {
            return models.poll(cx).map(|bytes| bytes.map(|bytes| Ok(Frame::data(bytes))));
        }
        #[cfg(feature = "audio-io")]
        if let Some(speech) = &mut body.speech {
            return speech.poll(cx).map(|bytes| bytes.map(|bytes| bytes.map(Frame::data)));
        }
        match &mut body.stream {
            Some(stream) => stream.poll(cx).map(|bytes| bytes.map(|bytes| Ok(Frame::data(bytes)))),
            None => Poll::Ready(None),
        }
    }
    fn is_end_stream(&self) -> bool {
        if let Some(models) = &self.models {
            return models.ended;
        }
        #[cfg(feature = "audio-io")]
        if let Some(speech) = &self.speech {
            return speech.ended();
        }
        self.full.is_none()
            && self
                .stream
                .as_ref()
                .is_none_or(|stream| stream.ended && stream.pending.is_empty())
    }
    fn size_hint(&self) -> SizeHint {
        let mut hint = SizeHint::default();
        if self.models.is_some() {
            return hint;
        }
        #[cfg(feature = "audio-io")]
        if self.speech.is_some() {
            return hint;
        }
        if self.stream.is_none() {
            hint.set_exact(self.full.as_ref().map_or(0, |bytes| bytes.len()) as u64);
        }
        hint
    }
}
pub(super) type PeerWatch = Option<futures_util::future::LocalBoxFuture<'static, io::Result<usize>>>;

// Retain the pending peek across polls. Hyper's half-close setting leaves
// response-time EOF/pipeline detection to this monitor.
pub(super) fn poll_peer(peer: &mut PeerWatch, cx: &mut TaskContext<'_>) -> Option<ApiError> {
    let Poll::Ready(read) = peer.as_mut()?.as_mut().poll(cx) else {
        return None;
    };
    peer.take();
    Some(peer_error(read))
}

pub(super) fn stream_headers(content_type: &'static str, cache: &'static str) -> hyper::http::response::Builder {
    Response::builder()
        .header("content-type", content_type)
        .header("cache-control", cache)
        .header("x-accel-buffering", "no")
        .header("connection", "close")
}

pub(super) fn sse_frame(mut bytes: Vec<u8>, kind: Option<&str>, value: &Value) -> Vec<u8> {
    if let Some(kind) = kind {
        bytes.extend_from_slice(b"event: ");
        bytes.extend_from_slice(kind.as_bytes());
        bytes.push(b'\n');
    }
    bytes.extend_from_slice(b"data: ");
    serde_json::to_writer(&mut bytes, value).expect("JSON events serialize");
    bytes.extend_from_slice(b"\n\n");
    bytes
}

struct Sse {
    chat_usage: Option<bool>,
    chat_calls: std::collections::BTreeMap<u64, usize>,
    items: Vec<Value>,
    text_open: bool,
    reasoning_open: bool,
    reasoning_text: String,
    reasoning: Option<reasoning::Stream>,
    output: Output,
    peer: PeerWatch,
    pending: VecDeque<Bytes>,
    sequence: u64,
    local: bool,
    ended: bool,
}
impl Sse {
    fn chat_events(&mut self, events: impl IntoIterator<Item = Value>, terminal: bool) {
        for event in events {
            self.pending
                .push_back(self.output.retention.bytes(sse_frame(Vec::new(), None, &event)));
        }
        if terminal {
            self.pending.push_back(Bytes::from_static(b"data: [DONE]\n\n"));
        }
    }
    fn event(&mut self, kind: &str, mut value: Value) {
        if let Some(include_usage) = self.chat_usage {
            let (events, terminal) =
                chat_completions::events(&self.output.meta, kind, &value, include_usage, &mut self.chat_calls);
            self.chat_events(events, terminal);
            return;
        }
        value["type"] = kind.into();
        value["sequence_number"] = self.sequence.into();
        self.sequence += 1;
        self.pending
            .push_back(self.output.retention.bytes(sse_frame(Vec::new(), Some(kind), &value)));
    }
    fn new(output: Output, peer: LocalSocket, local: bool, chat_usage: Option<bool>) -> Self {
        let reasoning = output
            .meta
            .reasoning
            .as_ref()
            .map(|state| reasoning::Stream::new(state.tool_boundary));
        let mut stream = Self {
            chat_usage,
            chat_calls: Default::default(),
            items: Vec::new(),
            text_open: false,
            reasoning_open: false,
            reasoning_text: String::new(),
            reasoning,
            output,
            peer: Some(peer.peer_read()),
            pending: VecDeque::new(),
            sequence: 0,
            local,
            ended: false,
        };
        let response = stream.output.meta.initial();
        stream.event("response.created", json!({"response":response}));
        stream.event("response.in_progress", json!({"response":stream.output.meta.initial()}));
        stream
    }
    fn start_message(&mut self, id: &str) {
        self.text_open = true;
        self.event(
            "response.output_item.added",
            json!({"output_index":self.items.len(),"item":{"id":id,
            "type":"message","role":"assistant","status":"in_progress","content":[]}}),
        );
        self.event(
            "response.content_part.added",
            json!({"item_id":id,"output_index":self.items.len(),"content_index":0,
            "part":{"type":"output_text","text":"","annotations":[],"logprobs":[]}}),
        );
    }
    fn start_reasoning(&mut self, id: &str) {
        self.reasoning_open = true;
        self.event(
            "response.output_item.added",
            json!({"output_index":self.items.len(),"item":reasoning::item(id,"","in_progress")}),
        );
    }
    fn reasoning_delta(&mut self, delta: &str) {
        if delta.is_empty() {
            return;
        }
        let id = self.output.meta.reasoning_id();
        if !self.reasoning_open {
            self.start_reasoning(&id);
        }
        self.reasoning_text.push_str(delta);
        self.event(
            "response.reasoning_text.delta",
            json!({"item_id":id,"output_index":self.items.len(),"content_index":0,"delta":delta}),
        );
    }
    fn message_delta(&mut self, delta: &str) {
        if !self.text_open {
            self.start_message(&self.output.meta.item_id.clone());
        }
        self.event(
            "response.output_text.delta",
            json!({"item_id":self.output.meta.item_id,
            "output_index":self.items.len(),"content_index":0,"delta":delta,"logprobs":[]}),
        );
    }
    fn delta(&mut self, delta: &str) {
        if let Some(reasoning) = &mut self.reasoning {
            let (thought, answer) = reasoning.push(delta);
            self.reasoning_delta(&thought);
            if let Some(answer) = answer {
                if self.items.is_empty() {
                    self.complete_item(reasoning::item(
                        &self.output.meta.reasoning_id(),
                        &self.reasoning_text,
                        "completed",
                    ));
                }
                if !answer.is_empty() {
                    self.message_delta(&answer);
                }
            }
        } else {
            self.message_delta(delta);
        }
    }
    fn complete_item(&mut self, item: Value) {
        let index = self.items.len();
        if item["type"] == "reasoning" {
            let id = item["id"].as_str().unwrap_or_default();
            let text = item["content"][0]["text"].as_str().unwrap_or_default();
            if !self.reasoning_open {
                self.start_reasoning(id);
                if !text.is_empty() {
                    self.event(
                        "response.reasoning_text.delta",
                        json!({"item_id":id,"output_index":index,"content_index":0,"delta":text}),
                    );
                }
            }
            self.event(
                "response.reasoning_text.done",
                json!({"item_id":id,"output_index":index,"content_index":0,"text":text}),
            );
            self.reasoning_open = false;
            self.reasoning_text.clear();
        } else if item["type"] == "message" {
            let id = item["id"].as_str().unwrap_or_default();
            let part = item["content"][0].clone();
            if !self.text_open {
                self.start_message(id);
                if part["text"].as_str().is_some_and(|text| !text.is_empty()) {
                    self.event(
                        "response.output_text.delta",
                        json!({"item_id":id,"output_index":index,"content_index":0,"delta":part["text"],"logprobs":[]}),
                    );
                }
            }
            self.event(
                "response.output_text.done",
                json!({"item_id":id,"output_index":index,"content_index":0,"text":part["text"],"logprobs":[]}),
            );
            self.event(
                "response.content_part.done",
                json!({"item_id":id,"output_index":index,"content_index":0,"part":part}),
            );
            self.text_open = false;
        } else {
            let mut initial = item.clone();
            initial["status"] = "in_progress".into();
            if item["type"] == "function_call" {
                initial["arguments"] = "".into();
            } else if item["type"] == "image_generation_call" {
                initial["result"] = Value::Null;
            }
            self.event(
                "response.output_item.added",
                json!({"output_index":index,"item":initial}),
            );
            if item["type"] == "function_call" {
                self.event(
                    "response.function_call_arguments.delta",
                    json!({"item_id":item["id"],"output_index":index,"delta":item["arguments"]}),
                );
                self.event(
                    "response.function_call_arguments.done",
                    json!({"item_id":item["id"],"output_index":index,"arguments":item["arguments"]}),
                );
            }
        }
        self.event("response.output_item.done", json!({"output_index":index,"item":item}));
        self.items.push(item);
    }
    fn failed(&mut self, error: ApiError) {
        self.output.cancel.cancel(error.clone());
        self.ended = true;
        self.peer.take();
        if self.chat_usage.is_some() {
            self.chat_events([error.value()], true);
            return;
        }
        self.event(
            "error",
            json!({"code":error.code,"message":error.message,"param":error.param}),
        );
        let mut response = self.output.meta.initial();
        response["status"] = "failed".into();
        response["error"] = json!({"code":error.code,"message":error.message});
        response["output"] = self.items.clone().into();
        response["usage"] = self.output.accounting.borrow().usage();
        if self.output.meta.reasoning.is_some() {
            response["reasoning"]["segments"] = json!(self.output.accounting.borrow().reasoning_plans);
        }
        self.event("response.failed", json!({"response":response}));
    }
    fn poll(&mut self, cx: &mut TaskContext<'_>) -> Poll<Option<Bytes>> {
        if let Some(error) = poll_peer(&mut self.peer, cx) {
            self.failed(error);
        }
        loop {
            if let Some(bytes) = self.pending.pop_front() {
                return Poll::Ready(Some(bytes));
            }
            if self.ended {
                return Poll::Ready(None);
            }
            match self.output.poll_next(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(None) => {
                    self.failed(ApiError::unavailable());
                }
                Poll::Ready(Some(Err(error))) => self.failed(error),
                Poll::Ready(Some(Ok(Event::Reasoning(plan)))) => {
                    self.reasoning = plan
                        .filter(|plan| plan.enabled)
                        .map(|plan| reasoning::Stream::new(plan.tool_boundary));
                }
                Poll::Ready(Some(Ok(Event::Phase(phase)))) => {
                    if self.local {
                        self.event(
                            "clumsy.phase",
                            json!({"phase":phase,"session_id":self.output.meta.session_id}),
                        );
                    }
                }
                Poll::Ready(Some(Ok(Event::Delta(delta)))) => self.delta(&delta),
                Poll::Ready(Some(Ok(Event::Item(item)))) => self.complete_item(item),
                Poll::Ready(Some(Ok(Event::Finished(result)))) => {
                    self.ended = true;
                    self.peer.take();
                    if let Some(reasoning) = &mut self.reasoning {
                        let tail = reasoning.finish();
                        self.reasoning_delta(&tail);
                    }
                    if let Some(items) = result.response["output"].as_array() {
                        for item in items.iter().skip(self.items.len()) {
                            self.complete_item(item.clone());
                        }
                    }
                    if self.local {
                        self.event(
                            "clumsy.metrics",
                            json!({"metrics":result.metrics,"session_id":self.output.meta.session_id}),
                        );
                    }
                    self.event(
                        if result.response["status"] == "completed" {
                            "response.completed"
                        } else {
                            "response.incomplete"
                        },
                        json!({"response":result.response}),
                    );
                }
            }
        }
    }
}
pub(super) async fn respond(
    mut output: Output,
    stream: bool,
    peer: LocalSocket,
    local: bool,
    chat_usage: Option<bool>,
) -> std::result::Result<Response<ResponseBody>, ApiError> {
    if stream {
        return Ok(stream_headers("text/event-stream", "no-cache")
            .body(ResponseBody {
                full: None,
                stream: Some(Sse::new(output, peer, local, chat_usage)),
                models: None,
                #[cfg(feature = "audio-io")]
                speech: None,
            })
            .expect("fixed SSE headers"));
    }
    let result = futures_util::select_biased! {
        result=output.finish().fuse()=>result?,
        read=peer.peer_read().fuse()=>return Err(peer_error(read)),
    };
    let mut response = if chat_usage.is_some() {
        chat_completions::completion(result.response)?
    } else {
        result.response
    };
    if local {
        response["clumsy"] = json!({"metrics":result.metrics,"session_id":output.meta.session_id});
    }
    Ok(Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "application/json")
        .header("cache-control", "no-store")
        .body(ResponseBody::full(
            result.retention.bytes(response.to_string().into_bytes()),
        ))
        .expect("fixed response headers"))
}
pub(super) fn static_response(content_type: &'static str, text: &'static str) -> Response<ResponseBody> {
    Response::builder().header("content-type",content_type).header("cache-control","no-cache")
        .header("content-security-policy","default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; media-src 'self' blob:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        .header("x-content-type-options","nosniff").body(ResponseBody::full(Bytes::from_static(text.as_bytes()))).expect("fixed static headers")
}
