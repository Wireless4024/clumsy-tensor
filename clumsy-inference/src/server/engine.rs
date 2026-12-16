use super::*;
use clumsy_transformer::decoder::{
    GenerationContextId,
    ResumeContext,
};
use std::{
    future::poll_fn,
    pin::Pin,
    task::{
        Context as TaskContext,
        Poll,
    },
};

/// Tokens a response may leave unread before its request is cancelled as
/// slow: thirty-two, and the proposals of one drafted round, whose tokens all
/// arrive in one generation step.
const TOKEN_BACKLOG: usize = 32 + clumsy_transformer::DraftOptions::MAX_TOKENS;
/// Events a response may leave unsent before its request is cancelled as
/// slow, with the same allowance for one drafted round.
const EVENT_BACKLOG: usize = 64 + clumsy_transformer::DraftOptions::MAX_TOKENS;

#[derive(Default)]
pub(super) struct Cancellation {
    reason: RefCell<Option<ApiError>>,
    changed: Notify,
}
impl Cancellation {
    pub fn cancel(&self, error: ApiError) {
        if self.reason.borrow().is_none() {
            *self.reason.borrow_mut() = Some(error);
            self.changed.notify_waiters();
        }
    }
    pub fn is_cancelled(&self) -> bool {
        self.reason.borrow().is_some()
    }
    pub async fn wait(&self) -> ApiError {
        loop {
            let changed = self.changed.notified();
            if let Some(error) = self.reason.borrow().clone() {
                return error;
            }
            changed.await;
        }
    }
}
#[derive(Clone, Debug, Default, Serialize)]
pub(super) struct Metrics {
    pub request_id: String,
    pub session_id: Option<String>,
    pub phase: String,
    pub input_tokens: usize,
    pub cached_tokens: u32,
    pub vision_passes: u32,
    pub output_tokens: usize,
    pub replayed_input_tokens: usize,
    pub model_segments: usize,
    pub tool_calls: u32,
    pub model_reloads: usize,
    pub releases: Vec<residency::Release>,
    pub memory_admissions: Vec<clumsy_nn::resource::Report>,
    pub queue_ms: Option<f64>,
    pub ttft_ms: Option<f64>,
    pub decode_tokens_per_second: Option<f64>,
    pub total_ms: f64,
    pub compaction: Option<Value>,
    pub error: Option<String>,
}
#[derive(Default)]
pub(super) struct ResponseOptions {
    pub tools: tools::Policy,
    pub reasoning: Option<reasoning::State>,
}

#[derive(Clone)]
pub(super) struct ResponseMeta {
    pub reasoning: Option<reasoning::State>,
    pub tools: tools::Policy,
    pub id: String,
    pub item_id: String,
    pub created_at: i64,
    pub model: String,
    pub instructions: Option<String>,
    pub max_output_tokens: u32,
    pub sampling: Sampling,
    pub session_id: Option<String>,
}
impl ResponseMeta {
    pub fn reasoning_id(&self) -> String {
        self.id.replacen("resp_", "rs_", 1)
    }
    pub fn initial(&self) -> Value {
        let mut value = self.response(
            0,
            &Generated {
                tokens: Vec::new(),
                cached_tokens: 0,
                finish: FinishReason::Eos,
                admitted: None,
                first: None,
                last: None,
                queued: Instant::now(),
            },
            String::new(),
            0,
            None,
        );
        value["status"] = "in_progress".into();
        value["incomplete_details"] = Value::Null;
        value["output"] = json!([]);
        value["usage"] = Value::Null;
        value
    }
    pub fn response(
        &self,
        input_tokens: usize,
        generated: &Generated,
        text: String,
        reasoning_tokens: usize,
        plan: Option<&reasoning::Plan>,
    ) -> Value {
        let active = self
            .reasoning
            .as_ref()
            .filter(|_| plan.is_some_and(|plan| plan.enabled));
        let reasoning_open = active.is_some_and(|state| reasoning::split_mode(&text, state.tool_boundary).1.is_none());
        let complete = generated.finish == FinishReason::Eos && !reasoning_open;
        let output_tokens = generated.tokens.len();
        let mut usage = openai::usage(input_tokens, output_tokens, generated.cached_tokens);
        let status = if complete { "completed" } else { "incomplete" };
        let message = |text: &str| {
            json!({"id":self.item_id,"type":"message","role":"assistant","status":status,
            "content":[{"type":"output_text","text":text,"annotations":[],"logprobs":[]}]})
        };
        let output = if let Some(reasoning) = active {
            usage["output_tokens_details"]["reasoning_tokens"] = reasoning_tokens.into();
            let (thought, answer) = reasoning::split_mode(&text, reasoning.tool_boundary);
            let mut items = vec![reasoning::item(
                &self.reasoning_id(),
                thought,
                if answer.is_some() { "completed" } else { "incomplete" },
            )];
            if let Some(answer) = answer {
                items.push(message(answer));
            }
            items
        } else {
            vec![message(&text)]
        };
        let reasoning = self.reasoning.as_ref().map(|state| {
            let mut value = state.value();
            value["segments"] = json!(plan.into_iter().collect::<Vec<_>>());
            value
        });
        json!({"id":self.id,"object":"response","created_at":self.created_at,"model":self.model,
            "status":if complete {"completed"} else {"incomplete"},"error":null,
            "incomplete_details":if complete {Value::Null} else {json!({"reason":if generated.finish == FinishReason::Eos && reasoning_open {"reasoning_end_missing"} else {"max_output_tokens"}})},
            "instructions":self.instructions,"max_output_tokens":self.max_output_tokens,
            "output":output,
            "usage":usage,"reasoning":reasoning,
            "store":false,"temperature":self.sampling.temperature(),"top_p":self.sampling.top_p(),"seed":self.sampling.seed(),
            "tools":self.tools.tools,"tool_choice":if self.tools.tools.is_empty(){json!("none")}else{json!(self.tools.choice)},
            "max_tool_calls":self.tools.max_calls,"parallel_tool_calls":self.tools.parallel,
            "tool_residency":self.tools.residency,
            "metadata":{},"text":{"format":{"type":"text"}},"truncation":"disabled","previous_response_id":null})
    }
}
pub(super) struct Prepared {
    pub reasoning: Option<reasoning::State>,
    pub sampling: Sampling,
    pub input: GenerationInput,
    pub instructions: Option<String>,
    pub requested_limit: u32,
}
pub(super) struct GenerationInput {
    pub prompt: Vec<U24>,
    pub stable_prefix_tokens: Option<usize>,
    pub image: Option<media::ImageRequest>,
    pub limit: u32,
    pub reasoning: Option<reasoning::Plan>,
}
pub(super) struct Completed {
    pub response: Value,
    pub metrics: Metrics,
    pub retention: output::Retention,
}
// Finished is produced once from the result channel, not queued with every delta.
#[allow(clippy::large_enum_variant)]
pub(super) enum Event {
    Reasoning(Option<reasoning::Plan>),
    Delta(String),
    Item(Value),
    Phase(String),
    Finished(Completed),
}
pub(super) struct Output {
    pub accounting: Rc<RefCell<tools::Accounting>>,
    pub meta: Rc<ResponseMeta>,
    pub cancel: Rc<Cancellation>,
    events: mpsc::Receiver<Event>,
    result: oneshot::Receiver<std::result::Result<Completed, ApiError>>,
    finished: bool,
    pub retention: output::Retention,
}
impl Output {
    pub fn poll_next(&mut self, cx: &mut TaskContext<'_>) -> Poll<Option<std::result::Result<Event, ApiError>>> {
        if self.finished {
            return Poll::Ready(None);
        }
        if let Poll::Ready(Some(event)) = self.events.poll_recv(cx) {
            return Poll::Ready(Some(Ok(event)));
        }
        match Pin::new(&mut self.result).poll(cx) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(result) => {
                self.finished = true;
                Poll::Ready(Some(
                    result
                        .unwrap_or_else(|_| Err(ApiError::unavailable()))
                        .map(Event::Finished),
                ))
            }
        }
    }
    // Cancelling a pending borrowed wait leaves queued events in this receiver.
    pub async fn next(&mut self) -> Option<std::result::Result<Event, ApiError>> {
        poll_fn(|cx| self.poll_next(cx)).await
    }
    pub async fn finish(&mut self) -> std::result::Result<Completed, ApiError> {
        while let Some(event) = self.next().await {
            if let Event::Finished(result) = event? {
                return Ok(result);
            }
        }
        Err(ApiError::unavailable())
    }
}
impl Drop for Output {
    fn drop(&mut self) {
        if !self.finished {
            self.cancel.cancel(ApiError::cancelled());
        }
    }
}

pub(super) struct Operation {
    pub accounting: Rc<RefCell<tools::Accounting>>,
    pub meta: Rc<ResponseMeta>,
    pub cancel: Rc<Cancellation>,
    pub permit: Rc<Admission>,
    pub events: mpsc::Sender<Event>,
    pub started: Instant,
    histories: Rc<RefCell<HashMap<String, Vec<Vec<U24>>>>>,
    pub image: Rc<RefCell<Option<media::ImageState>>>,
    pub vision_passes: Rc<Cell<u32>>,
    queue: Option<mpsc::Sender<Command>>,
    pub retention: output::Retention,
}
impl Operation {
    pub fn emit(&self, event: Event) -> std::result::Result<(), ApiError> {
        self.events.try_send(event).map_err(|error| match error {
            mpsc::error::TrySendError::Full(_) => ApiError::slow(),
            mpsc::error::TrySendError::Closed(_) => ApiError::cancelled(),
        })
    }
}
impl Drop for Operation {
    fn drop(&mut self) {
        self.histories.borrow_mut().remove(&self.meta.id);
        if let Some(image) = self.image.borrow_mut().take()
            && let Some(queue) = self.queue.clone()
        {
            // A terminal token precedes session publication. Cleanup owns the
            // admission until the worker releases any uncommitted context,
            // including cancellation after the result channel has completed.
            let permit = self.permit.clone();
            clumsy_runtime::spawn(async move {
                let _ = queue
                    .send(Command::ReleaseContexts {
                        contexts: vec![image.context],
                        reply: None,
                        _permit: permit,
                    })
                    .await;
            })
            .detach();
        }
    }
}
#[derive(Debug)]
pub(super) struct Generated {
    pub tokens: Vec<U24>,
    pub cached_tokens: u32,
    pub finish: FinishReason,
    pub admitted: Option<Instant>,
    pub first: Option<Instant>,
    pub last: Option<Instant>,
    pub queued: Instant,
}
pub(super) struct GenerationResult {
    pub reasoning: Option<reasoning::Plan>,
    pub reasoning_tokens: usize,
    pub generated: Generated,
    pub text: String,
    pub history: Vec<U24>,
}
// Each generation segment queues one owning job. Admission bounds this queue;
// keeping the job inline avoids another allocation for each segment.
#[allow(clippy::large_enum_variant)]
pub(super) enum Command {
    SaveContext {
        preserve: bool,
        reply: oneshot::Sender<Result<Option<clumsy_transformer::decoder::GenerationCheckpoint>, ApiError>>,
    },
    Generate(Job),
    ReleaseContexts {
        contexts: Vec<clumsy_transformer::decoder::GenerationContextId>,
        reply: Option<oneshot::Sender<()>>,
        _permit: Rc<Admission>,
    },
    Evict {
        paths: Vec<Vec<U24>>,
        exclude: Option<String>,
        exclude_request: Option<String>,
        keep: Vec<Vec<U24>>,
        reply: oneshot::Sender<usize>,
        _permit: Rc<Admission>,
    },
}
pub(super) struct Job {
    accounting: Rc<RefCell<tools::Accounting>>,
    meta: Rc<ResponseMeta>,
    reasoning: Option<reasoning::Plan>,
    prompt: Vec<U24>,
    stable_prefix_tokens: Option<usize>,
    image: Option<Box<media::ImageRequest>>,
    image_result: Rc<RefCell<Option<media::ImageState>>>,
    vision_passes: Rc<Cell<u32>>,
    limit: u32,
    span: RequestSpan,
    tokens: mpsc::Sender<U24>,
    reply: oneshot::Sender<std::result::Result<Generated, ApiError>>,
    cancel: Rc<Cancellation>,
    _permit: Rc<Admission>,
    queued: Instant,
    started: Instant,
    compacting: bool,
}
struct Active {
    job: Job,
    reasoning: Option<reasoning::Decoder>,
    history: Vec<U24>,
    tokens: Vec<U24>,
    cached_tokens: u32,
    admitted: Option<Instant>,
    first: Option<Instant>,
    last: Option<Instant>,
}
impl Active {
    fn observe_progress(&self) {
        if let Some(reasoning) = &self.reasoning {
            self.job
                .accounting
                .borrow_mut()
                .observe_reasoning(reasoning.counter.tokens());
        }
        self.job.accounting.borrow_mut().observe(
            self.job.queued,
            self.admitted,
            self.first,
            self.last,
            self.cached_tokens,
            self.tokens.len(),
        );
    }
}

impl Service {
    pub fn tokenize(&self, rendered: &str) -> std::result::Result<Vec<U24>, ApiError> {
        let ready = self.ready()?;
        let tokens = ready.tokenizer.encode(rendered).map_err(ApiError::internal)?;
        if tokens.is_empty() || tokens.iter().any(|token| token.get() as usize >= ready.vocab_size) {
            return Err(ApiError::invalid(
                "input",
                "rendered input is empty or contains a token outside the model vocabulary",
            ));
        }
        Ok(tokens)
    }
    pub fn operation(
        &self,
        instructions: Option<String>,
        limit: u32,
        sampling: Sampling,
        session_id: Option<String>,
        permit: Rc<Admission>,
    ) -> (
        Operation,
        Output,
        oneshot::Sender<std::result::Result<Completed, ApiError>>,
    ) {
        self.operation_with_options(
            instructions,
            limit,
            sampling,
            session_id,
            permit,
            ResponseOptions::default(),
        )
    }
    pub fn operation_with_options(
        &self,
        instructions: Option<String>,
        limit: u32,
        sampling: Sampling,
        session_id: Option<String>,
        permit: Rc<Admission>,
        options: ResponseOptions,
    ) -> (
        Operation,
        Output,
        oneshot::Sender<std::result::Result<Completed, ApiError>>,
    ) {
        let id = self.id("resp");
        let meta = Rc::new(ResponseMeta {
            reasoning: options.reasoning,
            tools: options.tools,
            item_id: id.replacen("resp_", "msg_", 1),
            id,
            model: self.model.clone(),
            created_at: time::OffsetDateTime::now_utc().unix_timestamp(),
            instructions,
            max_output_tokens: limit,
            sampling,
            session_id,
        });
        let cancel = Rc::new(Cancellation::default());
        let (events, receiver) = mpsc::channel(EVENT_BACKLOG);
        let (done, result) = oneshot::channel();
        self.record(Metrics {
            request_id: meta.id.clone(),
            session_id: meta.session_id.clone(),
            phase: "queued".into(),
            ..Default::default()
        });
        let mut accounting = tools::Accounting::default();
        accounting.fifo_wait_ms = permit.fifo_wait_ms();
        let accounting = Rc::new(RefCell::new(accounting));
        let retention = output::Retention::default();
        let operation = Operation {
            accounting: accounting.clone(),
            meta: meta.clone(),
            cancel: cancel.clone(),
            started: permit.started,
            permit,
            events,
            histories: self.pending_histories.clone(),
            image: Rc::new(RefCell::new(None)),
            vision_passes: Rc::new(Cell::new(0)),
            queue: self.ready.borrow().as_ref().map(|ready| ready.queue.clone()),
            retention: retention.clone(),
        };
        (
            operation,
            Output {
                accounting,
                meta,
                cancel,
                events: receiver,
                result,
                finished: false,
                retention,
            },
            done,
        )
    }
    pub fn start_prepared(
        self: &Rc<Self>,
        prepared: Prepared,
        permit: Rc<Admission>,
    ) -> std::result::Result<Output, ApiError> {
        self.ready()?;
        let (operation, output, done) = self.operation_with_options(
            prepared.instructions,
            prepared.requested_limit,
            prepared.sampling,
            None,
            permit,
            ResponseOptions {
                reasoning: prepared.reasoning,
                ..Default::default()
            },
        );
        let service = self.clone();
        clumsy_runtime::spawn(observability::trace("inference.operation", async move {
            let result = futures_util::select_biased! {
                error=operation.cancel.wait().fuse()=>Err(error),
                result=async {
                    let input_tokens=prepared.input.prompt.len();
                    let result=service.generate_input(&operation,prepared.input,false).await?;
                    Ok(service.completed(&operation,input_tokens,result,None))
                }.fuse()=>result,
            };
            service.finish_operation(&operation, &result);
            let _ = done.send(result);
        }))
        .detach();
        Ok(output)
    }
    pub fn finish_operation(&self, operation: &Operation, result: &std::result::Result<Completed, ApiError>) {
        match result {
            Ok(result) => {
                self.record(result.metrics.clone());
                log::info!(
                    "request_completed response_id={} input_tokens={} output_tokens={} cached_tokens={} elapsed_ms={}",
                    operation.meta.id,
                    result.metrics.input_tokens,
                    result.metrics.output_tokens,
                    result.metrics.cached_tokens,
                    result.metrics.total_ms
                );
            }
            Err(error) => {
                self.record(Metrics {
                    request_id: operation.meta.id.clone(),
                    session_id: operation.meta.session_id.clone(),
                    phase: if error.code == "request_cancelled" {
                        "cancelled"
                    } else {
                        "failed"
                    }
                    .into(),
                    total_ms: operation.started.elapsed().as_secs_f64() * 1000.0,
                    vision_passes: operation.vision_passes.get(),
                    error: Some(error.message.clone()),
                    ..operation.accounting.borrow().metrics(operation)
                });
                log::debug!("request_failed response_id={} code={}", operation.meta.id, error.code);
            }
        }
    }
    pub fn completed(
        &self,
        operation: &Operation,
        input_tokens: usize,
        result: GenerationResult,
        compaction: Option<Value>,
    ) -> Completed {
        let generated = &result.generated;
        let metrics = self.generation_metrics(operation, input_tokens, generated, compaction);
        Completed {
            response: operation.meta.response(
                input_tokens,
                generated,
                result.text,
                result.reasoning_tokens,
                result.reasoning.as_ref(),
            ),
            metrics,
            retention: operation.retention.clone(),
        }
    }
    pub fn generation_metrics(
        &self,
        operation: &Operation,
        input_tokens: usize,
        generated: &Generated,
        compaction: Option<Value>,
    ) -> Metrics {
        Metrics {
            request_id: operation.meta.id.clone(),
            session_id: operation.meta.session_id.clone(),
            phase: "completed".into(),
            input_tokens,
            cached_tokens: generated.cached_tokens,
            vision_passes: operation.vision_passes.get(),
            output_tokens: generated.tokens.len(),
            replayed_input_tokens: 0,
            model_segments: 1,
            tool_calls: 0,
            model_reloads: 0,
            releases: Vec::new(),
            memory_admissions: Vec::new(),
            queue_ms: generated.admitted.map(|time| {
                operation.permit.fifo_wait_ms() + time.duration_since(generated.queued).as_secs_f64() * 1000.0
            }),
            ttft_ms: generated
                .first
                .map(|time| time.duration_since(operation.started).as_secs_f64() * 1000.0),
            decode_tokens_per_second: generated.first.zip(generated.last).and_then(|(first, last)| {
                let seconds = last.duration_since(first).as_secs_f64();
                (generated.tokens.len() > 1 && seconds > 0.0).then(|| (generated.tokens.len() - 1) as f64 / seconds)
            }),
            total_ms: operation.started.elapsed().as_secs_f64() * 1000.0,
            compaction,
            error: None,
        }
    }
    pub async fn generate_text(
        &self,
        operation: &Operation,
        prompt: Vec<U24>,
        limit: u32,
        compacting: bool,
    ) -> std::result::Result<GenerationResult, ApiError> {
        self.generate_input(
            operation,
            GenerationInput {
                prompt,
                stable_prefix_tokens: None,
                image: None,
                limit,
                reasoning: None,
            },
            compacting,
        )
        .await
    }
    pub async fn generate_input(
        &self,
        operation: &Operation,
        input: GenerationInput,
        compacting: bool,
    ) -> std::result::Result<GenerationResult, ApiError> {
        self.generate_input_mode(operation, input, compacting, !compacting)
            .await
    }
    pub async fn generate_input_mode(
        &self,
        operation: &Operation,
        input: GenerationInput,
        compacting: bool,
        stream_text: bool,
    ) -> std::result::Result<GenerationResult, ApiError> {
        self.enter(&operation.permit, &operation.cancel).await?;
        self.admit_retained_text(operation, input.image.is_some()).await?;
        let ready = self.ready()?;
        let GenerationInput {
            prompt,
            stable_prefix_tokens,
            image,
            limit,
            reasoning: plan,
        } = input;
        let plan = plan.filter(|_| !compacting);
        if stream_text {
            operation.emit(Event::Reasoning(plan.clone()))?;
        }
        {
            let mut accounting = operation.accounting.borrow_mut();
            // Internal segments retain the same admission; its wait counts once.
            accounting.fifo_wait_ms = operation.permit.fifo_wait_ms();
            accounting.begin(prompt.len());
            if let Some(plan) = &plan {
                accounting.reasoning_plans.push(plan.clone());
            }
        }
        let mut history = prompt.clone();
        let mut decoder = ready.tokenizer.stream_decoder();
        let mut reasoning = plan
            .as_ref()
            .filter(|plan| plan.enabled)
            .map(|state| reasoning::Counter::new(state.tool_boundary));
        let mut text = String::new();
        let (tokens, mut receive) = mpsc::channel(TOKEN_BACKLOG);
        let (reply, result) = oneshot::channel();
        let job = Job {
            accounting: operation.accounting.clone(),
            meta: operation.meta.clone(),
            reasoning: plan.clone(),
            prompt,
            stable_prefix_tokens,
            image: image.map(Box::new),
            image_result: operation.image.clone(),
            vision_passes: operation.vision_passes.clone(),
            limit,
            tokens,
            reply,
            cancel: operation.cancel.clone(),
            _permit: operation.permit.clone(),
            queued: Instant::now(),
            started: operation.started,
            span: RequestSpan::new(&operation.meta.id),
            compacting,
        };
        ready
            .queue
            .send(Command::Generate(job))
            .await
            .map_err(|_| ApiError::unavailable())?;
        // The job owns the only token sender. Drain it before the separate
        // terminal result so completion never overtakes an incremental delta.
        while let Some(token) = receive.recv().await {
            let delta = decoder
                .push(token)
                .map_err(|_| ApiError::internal("incremental text decoding failed"))?;
            if let Some(reasoning) = &mut reasoning {
                reasoning.observe(delta.as_deref());
                operation.accounting.borrow_mut().observe_reasoning(reasoning.tokens());
            }
            if let Some(delta) = delta {
                if stream_text {
                    operation.emit(Event::Delta(delta.clone()))?;
                }
                text.push_str(&delta);
            }
        }
        let generated = result.await.map_err(|_| ApiError::unavailable())??;
        operation.accounting.borrow_mut().finish(&generated);
        let complete = ready.tokenizer.decode(&generated.tokens).map_err(ApiError::internal)?;
        let suffix = complete
            .strip_prefix(&text)
            .ok_or_else(|| ApiError::internal("incremental text differs from final tokenizer decoding"))?;
        if stream_text && !suffix.is_empty() {
            operation.emit(Event::Delta(suffix.into()))?;
        }
        // The final sampled token was not fed back into attention.
        history.extend_from_slice(&generated.tokens[..generated.tokens.len().saturating_sub(1)]);
        Ok(GenerationResult {
            reasoning: plan,
            reasoning_tokens: reasoning.map_or(0, |counter| counter.tokens()),
            generated,
            text: complete,
            history,
        })
    }
    pub async fn evict_histories(
        &self,
        paths: Vec<Vec<U24>>,
        exclude: Option<&str>,
        exclude_request: Option<&str>,
        keep: Vec<Vec<U24>>,
        permit: Rc<Admission>,
    ) -> std::result::Result<usize, ApiError> {
        if paths.is_empty() {
            return Ok(0);
        }
        let queue = self.ready()?.queue;
        let (reply, result) = oneshot::channel();
        queue
            .send(Command::Evict {
                paths,
                exclude: exclude.map(str::to_owned),
                exclude_request: exclude_request.map(str::to_owned),
                keep,
                reply,
                _permit: permit,
            })
            .await
            .map_err(|_| ApiError::unavailable())?;
        result.await.map_err(|_| ApiError::unavailable())
    }
    pub async fn release_contexts(
        &self,
        contexts: Vec<clumsy_transformer::decoder::GenerationContextId>,
        permit: Rc<Admission>,
    ) -> std::result::Result<(), ApiError> {
        if contexts.is_empty() {
            return Ok(());
        }
        let queue = self.ready()?.queue;
        let (reply, result) = oneshot::channel();
        queue
            .send(Command::ReleaseContexts {
                contexts,
                reply: Some(reply),
                _permit: permit,
            })
            .await
            .map_err(|_| ApiError::unavailable())?;
        result.await.map_err(|_| ApiError::unavailable())
    }
}

pub(super) fn snapshot(service: &Service, generator: &AutoGenerator) {
    let cache = generator.cache_usage();
    let mut status = service.status.borrow_mut();
    status.cache = json!({"allocated_bytes":cache.allocated_bytes,"host_bytes":cache.host_bytes,
        "host_reserved_bytes":cache.host_reserved_bytes,"transfer_bytes":cache.transfer_bytes,"staging_bytes":cache.staging_bytes,"host_store":generator.backing_store().host_usage(),"disk_store":generator.backing_store().disk_status(),
        "capacity_blocks":cache.capacity_blocks,"live_blocks":cache.live_blocks,"cached_blocks":cache.cached_blocks,
        "live_references":cache.live_references,"reused_tokens":cache.reused_tokens,
        "mode":service.cache_mode,"generation":generator.generation_usage()});
    if let Ok(stats) = generator.placement().stats() {
        status.weight_memory = json!(stats);
    }
}
// The complete next-turn input is already owned by both submit callers. A
// waiting resume can join the bounded FIFO without discarding its source until
// that submission succeeds. Other errors must keep their original meaning.
fn resume_or_queue(error: anyhow::Error) -> Result<clumsy_transformer::decoder::ResumeContext, anyhow::Error> {
    if matches!(
        error.downcast_ref::<clumsy_transformer::decoder::CapacityError>(),
        Some(clumsy_transformer::decoder::CapacityError::Waiting { .. })
    ) {
        Ok(clumsy_transformer::decoder::ResumeContext::Incompatible)
    } else {
        Err(error)
    }
}
fn resume_retained(
    generator: &mut AutoGenerator,
    previous: Option<GenerationContextId>,
    prompt: &[U24],
    stable_prefix_tokens: Option<usize>,
    limit: u32,
    sampling: Sampling,
) -> Result<Option<(RequestId, GenerationContextId)>> {
    let Some(context) = previous else {
        return Ok(None);
    };
    let resumed = match stable_prefix_tokens {
        Some(prefix) => generator.resume_context_with_checkpoint(context, prompt.to_vec(), prefix, limit, sampling),
        None => generator.resume_context(context, prompt.to_vec(), limit, sampling),
    }
    .or_else(resume_or_queue)?;
    Ok(match resumed {
        ResumeContext::Submitted(id) => Some((id, context)),
        ResumeContext::Missing | ResumeContext::Incompatible => None,
    })
}
async fn submit_image(
    generator: &mut AutoGenerator,
    job: &mut Job,
    image: media::ImageRequest,
    sampling: Sampling,
) -> Result<RequestId, ApiError> {
    let owner = generator
        .image_input()
        .ok_or_else(|| ApiError::invalid("input", "image input is not loaded"))?;
    let encoded = if let Some(previous) = &image.previous {
        previous.encoded.clone()
    } else {
        let before = Instant::now();
        let images = [image.media.image.clone()];
        let encoded = futures_util::select_biased! {
            error = job.cancel.wait().fuse() => return Err(error),
            result = owner.encode(&image.plan, &images).fuse() => result.map_err(ApiError::internal)?,
        };
        job.vision_passes.set(1);
        log::debug!(
            "vision_encoded response_id={} patch_rows={} visual_rows={} elapsed_ms={}",
            job.meta.id,
            image.plan.patch_rows(),
            image.plan.visual_rows(),
            before.elapsed().as_secs_f64() * 1000.
        );
        encoded
    };
    if job.cancel.is_cancelled() || job.reply.is_closed() {
        return Err(ApiError::cancelled());
    }
    let prepared = owner.prepare(image.plan, &encoded).map_err(ApiError::internal)?;
    if !image.retain {
        return generator
            .submit_prepared_with_sampling(prepared, job.limit, sampling)
            .map_err(ApiError::generation);
    }
    let previous_context = image.previous.as_ref().map(|previous| previous.context);
    let resumed = resume_retained(
        generator,
        previous_context,
        prepared.tokens(),
        job.stable_prefix_tokens,
        job.limit,
        sampling,
    )
    .map_err(ApiError::generation)?;
    let (id, context) = match resumed {
        Some(value) => value,
        None => {
            let submitted = match job.stable_prefix_tokens {
                Some(prefix) => {
                    generator.submit_retained_prepared_with_checkpoint(prepared, prefix, job.limit, sampling)
                }
                None => generator.submit_retained_prepared(prepared, job.limit, sampling),
            }
            .map_err(ApiError::generation)?;
            if let Some(previous) = previous_context {
                generator.release_context(previous);
            }
            submitted
        }
    };
    *job.image_result.borrow_mut() = Some(media::ImageState { encoded, context });
    Ok(id)
}

async fn admit(
    command: Command,
    generator: &mut AutoGenerator,
    active: &mut HashMap<RequestId, Active>,
    service: &Service,
) {
    match command {
        Command::SaveContext { preserve, reply } => {
            let result = async {
                if !generator.is_idle() {
                    return Err(ApiError::new(
                        StatusCode::CONFLICT,
                        "model_busy",
                        "worker release requires an idle generation boundary",
                    ));
                }
                generator.quiesce().await.map_err(ApiError::generation)?;
                if !preserve {
                    return Ok(None);
                }
                let Some(context) = service.text_context.get() else {
                    return Ok(None);
                };
                let Some(_) = generator
                    .export_context_host_bytes(context)
                    .map_err(ApiError::generation)?
                else {
                    return Ok(None);
                };
                service.check_checkpoint_resources(&Default::default())?;
                generator.export_context(context).await.map_err(ApiError::generation)
            }
            .await;
            let _ = reply.send(result);
        }
        Command::ReleaseContexts {
            contexts,
            reply,
            _permit,
        } => {
            for context in contexts {
                generator.release_context(context);
            }
            generator.backing_store().clear_unused();
            if let Some(reply) = reply {
                let _ = reply.send(());
            }
        }
        Command::Evict {
            paths,
            exclude,
            exclude_request,
            mut keep,
            reply,
            _permit,
        } => {
            // Read protection at execution time, after previously completed turns
            // have had a chance to commit. Live lanes are protected by page refs.
            keep.extend(
                service
                    .sessions
                    .borrow()
                    .retained_histories(service.instance_id, exclude.as_deref()),
            );
            keep.extend(
                service
                    .pending_histories
                    .borrow()
                    .iter()
                    .filter(|(id, _)| Some(id.as_str()) != exclude_request.as_deref())
                    .flat_map(|(_, paths)| paths.iter().cloned()),
            );
            let count = paths
                .iter()
                .map(|path| {
                    let shared = keep
                        .iter()
                        .map(|other| path.iter().zip(other).take_while(|(a, b)| a == b).count())
                        .max()
                        .unwrap_or(0);
                    generator.evict_prefix(path, shared)
                })
                .sum();
            let _ = reply.send(count);
        }
        Command::Generate(job) => {
            if job.cancel.is_cancelled() || job.reply.is_closed() {
                return;
            }
            let mut job = job;
            let mut reasoning = match job
                .reasoning
                .as_ref()
                .map(|plan| reasoning::Decoder::new(plan, &service.ready()?.tokenizer))
                .transpose()
            {
                Ok(reasoning) => reasoning.flatten(),
                Err(error) => {
                    let _ = job.reply.send(Err(error));
                    return;
                }
            };
            let history = if job.meta.session_id.is_some() && job.image.is_none() {
                job.prompt.clone()
            } else {
                Vec::new()
            };
            let sampling = if job.compacting {
                Sampling::default()
            } else {
                job.meta.sampling
            };
            let text = job.image.is_none();
            let submitted = if let Some(image) = job.image.take() {
                if let Some(context) = service.text_context.take() {
                    generator.release_context(context);
                }
                service.text_session.borrow_mut().take();
                submit_image(generator, &mut job, *image, sampling).await
            } else {
                job.span
                    .in_scope(|| {
                        let previous = service.text_context.get();
                        if let Some((id, _)) = resume_retained(
                            generator,
                            previous,
                            &job.prompt,
                            job.stable_prefix_tokens,
                            job.limit,
                            sampling,
                        )? {
                            return Ok(id);
                        }
                        let prompt = std::mem::take(&mut job.prompt);
                        let (id, context) = match job.stable_prefix_tokens {
                            Some(prefix) => {
                                generator.submit_retained_with_checkpoint(prompt, prefix, job.limit, sampling)
                            }
                            None => generator.submit_retained(prompt, job.limit, sampling),
                        }?;
                        if let Some(previous) = previous {
                            generator.release_context(previous);
                        }
                        service.text_context.set(Some(context));
                        Ok::<_, anyhow::Error>(id)
                    })
                    .map_err(ApiError::generation)
            };
            match submitted {
                Ok(id) => {
                    if text {
                        *service.text_session.borrow_mut() = job.meta.session_id.clone();
                    }
                    // The reasoning controller may force tokens after any token it observes.
                    let held = if reasoning.is_some() {
                        generator.single_steps(id)
                    } else {
                        Ok(())
                    };
                    if let Err(error) =
                        held.and_then(
                            |()| match reasoning.as_mut().and_then(|state| state.force(job.limit as usize)) {
                                Some(tokens) => generator.force_tokens(id, tokens),
                                None => Ok(()),
                            },
                        )
                    {
                        generator.cancel(id);
                        let _ = job.reply.send(Err(ApiError::internal(error)));
                        return;
                    }
                    active.insert(
                        id,
                        Active {
                            job,
                            reasoning,
                            history,
                            tokens: Vec::new(),
                            cached_tokens: 0,
                            admitted: None,
                            first: None,
                            last: None,
                        },
                    );
                }
                Err(error) => {
                    let _ = job.reply.send(Err(error));
                }
            }
        }
    }
}
pub(super) async fn generate(
    generator: AutoGenerator,
    receiver: mpsc::Receiver<Command>,
    service: Rc<Service>,
) -> Result<()> {
    service
        .tuning
        .serving(generate_inner(generator, receiver, service.clone()))
        .await
}

async fn generate_inner(
    mut generator: AutoGenerator,
    receiver: mpsc::Receiver<Command>,
    service: Rc<Service>,
) -> Result<()> {
    service.attach_host_cache(&generator)?;
    let result = generate_loop(&mut generator, receiver, &service).await;
    let cleanup = generator.quiesce().await;
    result.and(cleanup)
}
async fn generate_loop(
    generator: &mut AutoGenerator,
    mut receiver: mpsc::Receiver<Command>,
    service: &Rc<Service>,
) -> Result<()> {
    let mut active = HashMap::<RequestId, Active>::new();
    let mut last_snapshot = Instant::now();
    loop {
        if generator.is_idle() {
            #[allow(
                clippy::large_enum_variant,
                reason = "moves the inline queue command directly to admission"
            )]
            enum Wake {
                Command(Option<Command>),
                Maintenance(Result<()>),
            }
            let wake = if generator.has_maintenance() {
                futures_util::select_biased! {
                    command=receiver.recv().fuse()=>Wake::Command(command),
                    result=generator.maintenance().fuse()=>Wake::Maintenance(result),
                }
            } else {
                Wake::Command(receiver.recv().await)
            };
            match wake {
                Wake::Command(Some(command)) => admit(command, generator, &mut active, service).await,
                Wake::Command(None) => return Ok(()),
                Wake::Maintenance(result) => {
                    result?;
                    snapshot(service, generator);
                    continue;
                }
            }
        }
        while let Ok(command) = receiver.try_recv() {
            admit(command, generator, &mut active, service).await;
        }
        let cancelled = active
            .iter()
            .filter_map(|(&id, request)| {
                (request.job.cancel.is_cancelled() || request.job.reply.is_closed()).then_some(id)
            })
            .collect::<Vec<_>>();
        for id in cancelled {
            let request = active.remove(&id).unwrap();
            generator.cancel(id);
            request.job.span.in_scope(|| {
                log::debug!(
                    "request_cancelled response_id={} generation_id={} stage=generation",
                    request.job.meta.id,
                    id.0
                )
            });
        }
        if !generator.is_idle() {
            let before = Instant::now();
            #[allow(
                clippy::large_enum_variant,
                reason = "moves the inline queue command directly to admission"
            )]
            enum Turn {
                Command(Option<Command>),
                Cancelled,
                Step(Result<clumsy_transformer::decoder::GenerationStep>),
            }
            let turn = {
                let cancelled = async {
                    let waiting = active
                        .values()
                        .map(|request| request.job.cancel.wait().boxed_local())
                        .collect::<Vec<_>>();
                    if waiting.is_empty() {
                        std::future::pending::<()>().await;
                    } else {
                        let _ = futures_util::future::select_all(waiting).await;
                    }
                }
                .fuse();
                futures_util::pin_mut!(cancelled);
                futures_util::select_biased! {
                    command=receiver.recv().fuse()=>Turn::Command(command),
                    ()=cancelled=>Turn::Cancelled,
                    step=observability::trace("inference.batch",generator.step()).fuse()=>Turn::Step(step),
                }
            };
            let step = match turn {
                Turn::Command(Some(command)) => {
                    admit(command, generator, &mut active, service).await;
                    continue;
                }
                Turn::Command(None) => return Ok(()),
                Turn::Cancelled => continue,
                Turn::Step(step) => step.context("generation tick failed")?,
            };
            for admission in step.admitted {
                if let Some(request) = active.get_mut(&admission.request) {
                    request.admitted = Some(before);
                    request.cached_tokens = admission.cached_tokens;
                    request.observe_progress();
                    log::debug!(
                        "request_admitted response_id={} generation_id={} lane={}",
                        request.job.meta.id,
                        admission.request.0,
                        admission.lane
                    );
                    service.record(Metrics {
                        request_id: request.job.meta.id.clone(),
                        session_id: request.job.meta.session_id.clone(),
                        phase: if request.job.compacting {
                            "compacting"
                        } else {
                            "prefill"
                        }
                        .into(),
                        vision_passes: request.job.vision_passes.get(),
                        ..request.job.accounting.borrow().status(
                            &request.job.meta,
                            request.job.started,
                            request.job.vision_passes.get(),
                        )
                    });
                }
            }
            for (id, error) in step.failed {
                if let Some(request) = active.remove(&id) {
                    let _ = request.job.reply.send(Err(ApiError::generation(error)));
                }
            }
            for event in step.tokens {
                let Some(request) = active.get_mut(&event.request) else {
                    continue;
                };
                let now = Instant::now();
                request.first.get_or_insert(now);
                request.last = Some(now);
                request.tokens.push(event.token);
                let control = (|| -> Result<(), ApiError> {
                    if let Some(reasoning) = &mut request.reasoning {
                        reasoning.observe(event.token)?;
                        if event.finish.is_none()
                            && let Some(tokens) =
                                reasoning.force((request.job.limit as usize).saturating_sub(request.tokens.len()))
                        {
                            generator
                                .force_tokens(event.request, tokens)
                                .map_err(ApiError::internal)?;
                        }
                    }
                    Ok(())
                })();
                if let Err(error) = control {
                    let request = active.remove(&event.request).unwrap();
                    generator.cancel(event.request);
                    let _ = request.job.reply.send(Err(error));
                    continue;
                }
                request.observe_progress();
                if request.job.tokens.try_send(event.token).is_err() {
                    let request = active.remove(&event.request).unwrap();
                    generator.cancel(event.request);
                    let _ = request.job.reply.send(Err(ApiError::slow()));
                    continue;
                }
                if let Some(finish) = event.finish {
                    let mut request = active.remove(&event.request).unwrap();
                    if request.job.meta.session_id.is_some() && request.job.image_result.borrow().is_none() {
                        request
                            .history
                            .extend_from_slice(&request.tokens[..request.tokens.len().saturating_sub(1)]);
                        // The session task has not committed yet. Protect its
                        // path even if its retained lane is released before then.
                        service
                            .pending_histories
                            .borrow_mut()
                            .entry(request.job.meta.id.clone())
                            .or_default()
                            .push(request.history);
                    }
                    request.job.span.in_scope(|| {
                        log::debug!(
                            "generation_completed response_id={} generation_id={} output_tokens={} finish={finish:?}",
                            request.job.meta.id,
                            event.request.0,
                            request.tokens.len()
                        )
                    });
                    let _ = request.job.reply.send(Ok(Generated {
                        tokens: request.tokens,
                        cached_tokens: request.cached_tokens,
                        finish,
                        admitted: request.admitted,
                        first: request.first,
                        last: request.last,
                        queued: request.job.queued,
                    }));
                } else {
                    let mut cumulative = request.job.accounting.borrow().status(
                        &request.job.meta,
                        request.job.started,
                        request.job.vision_passes.get(),
                    );
                    cumulative.phase = if request.job.compacting {
                        "compacting"
                    } else {
                        "decoding"
                    }
                    .into();
                    let mut status = service.status.borrow_mut();
                    if let Some(metrics) = status.recent.iter_mut().find(|m| m.request_id == request.job.meta.id) {
                        *metrics = cumulative;
                    }
                }
            }
        }
        {
            let mut status = service.status.borrow_mut();
            let usage = generator.generation_usage();
            status.active_lanes = usage.runnable_requests;
            status.queued_requests = usage.queued_requests;
        }
        if last_snapshot.elapsed() >= Duration::from_millis(250) || generator.is_idle() {
            snapshot(service, generator);
            last_snapshot = Instant::now();
        }
        clumsy_runtime::yield_now().await;
    }
}
#[cfg(test)]
mod tests;
