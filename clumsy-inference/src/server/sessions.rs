use super::engine::{
    Cancellation,
    Completed,
    Operation,
};
use super::*;
use std::collections::BTreeMap;
const MAX_SESSIONS: usize = 32;
const MAX_TURNS: usize = 64;
const HANDOVER: &str = include_str!("handover.txt");
const HANDOVER_MINIMUM: &str = "Session summary: unknown\nKnown evidence: unknown\nNext step: unknown";
#[derive(Clone, Serialize)]
pub(super) struct CompactionSupport {
    pub supported: bool,
    pub max_output_tokens: u32,
    pub minimum_context_tokens: usize,
    pub model_context_tokens: usize,
    pub reason_code: Option<&'static str>,
    pub reason: Option<String>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub(super) struct SessionSettings {
    pub instructions: Rc<str>,
    pub max_output_tokens: u32,
    pub auto_compact: bool,
}
impl Default for SessionSettings {
    fn default() -> Self {
        Self {
            instructions: Rc::default(),
            max_output_tokens: DEFAULT_MAX_OUTPUT_TOKENS,
            auto_compact: true,
        }
    }
}
enum SessionPrompt {
    Compact,
    Tools(Box<tools::Prepared>),
    Plain { rendered: Option<String>, regenerate: bool },
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Turn {
    pub regenerate_revision: Option<u64>,
    pub reasoning: Option<reasoning::Request>,
    pub reasoning_effort: Option<reasoning::Effort>,
    pub thinking_budget: Option<u32>,
    pub answer_reserve_tokens: Option<u32>,
    #[serde(default)]
    pub tools: Vec<tools::Selection>,
    pub max_tool_calls: Option<u32>,
    #[serde(default)]
    pub tool_residency: residency::Policy,
    #[serde(default)]
    pub input: media::Content,
    pub max_output_tokens: Option<u32>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub seed: Option<u64>,
    #[serde(default)]
    pub stream: bool,
}
#[derive(Clone)]
struct Busy {
    id: String,
    cancel: Rc<Cancellation>,
}
#[derive(Clone)]
pub(super) struct Session {
    id: String,
    settings: SessionSettings,
    date: ChatDate,
    messages: Vec<tools::HistoryItem>,
    summary: Option<Rc<str>>,
    summary_truncated: bool,
    // OpenAI input distinguishes absent instructions from an explicit empty system message.
    explicit_instructions: bool,
    revision: u64,
    compactions: u64,
    busy: Option<Busy>,
    kv_histories: BTreeMap<u64, Vec<Vec<U24>>>,
    media: Option<Rc<media::Media>>,
    image_states: BTreeMap<u64, media::ImageState>,
}
impl Session {
    pub fn value(&self) -> Value {
        let replay = self.replay_input();
        json!({"id":self.id,"settings":self.settings,"date":self.date,"messages":self.messages,
        "regeneration":{"supported":replay.is_ok(),"reason":replay.err()},
        "summary":self.summary,"summary_truncated":self.summary_truncated,"revision":self.revision,"compactions":self.compactions,
        "busy":self.busy.as_ref().map(|busy|&busy.id),"image_input":self.media.is_some(),"tool_history":self.has_tools()})
    }
    // Re-render the original user input, not a client copy. A reply can include
    // a separate reasoning item; both belong to the turn being replaced.
    fn replay_input(&self) -> Result<(usize, &media::Content), &'static str> {
        if self.media.is_some() {
            return Err("Regeneration cannot replay an image conversation.");
        }
        if self.has_tools() {
            return Err("Regeneration cannot replay tool calls or their results.");
        }
        let missing = "There is no saved answer to regenerate.";
        if self
            .messages
            .last()
            .and_then(tools::HistoryItem::message)
            .is_none_or(|m| m.role != Role::Assistant)
        {
            return Err(missing);
        }
        let index = self
            .messages
            .iter()
            .rposition(tools::HistoryItem::is_user)
            .ok_or(missing)?;
        Ok((index, &self.messages[index].message().unwrap().content))
    }
    fn messages(&self, input: impl Into<media::Content>) -> Vec<tools::HistoryItem> {
        let mut messages = Vec::new();
        if self.explicit_instructions || !self.settings.instructions.is_empty() {
            messages.push(
                Message {
                    role: Role::System,
                    content: media::Content::Text(self.settings.instructions.clone()),
                }
                .into(),
            );
        }
        if let Some(summary) = &self.summary {
            messages.push(
                Message {
                    role: Role::Assistant,
                    content: format!("Conversation handover from the previous context (a lossy summary):\n{summary}")
                        .into(),
                }
                .into(),
            );
        }
        messages.extend(self.messages.iter().cloned());
        messages.push(
            Message {
                role: Role::User,
                content: input.into(),
            }
            .into(),
        );
        messages
    }
    fn bytes(&self) -> usize {
        self.settings.instructions.len()
            + self.summary.as_deref().map_or(0, str::len)
            + self.messages.iter().map(tools::HistoryItem::bytes).sum::<usize>()
    }
    fn has_tools(&self) -> bool {
        self.messages
            .iter()
            .any(|item| matches!(item, tools::HistoryItem::Tool(_)))
    }
    fn turns(&self) -> usize {
        self.messages.iter().filter(|item| item.is_user()).count()
    }
}
#[derive(Default)]
pub(super) struct SessionStore {
    entries: BTreeMap<String, Session>,
}
pub(super) struct RemovedSession {
    pub histories: BTreeMap<u64, Vec<Vec<U24>>>,
    pub contexts: BTreeMap<u64, clumsy_transformer::decoder::GenerationContextId>,
}
impl SessionStore {
    #[cfg(test)]
    pub(super) fn attach_image_state(&mut self, id: &str, instance_id: u64, state: media::ImageState) {
        self.entries
            .get_mut(id)
            .expect("test session exists")
            .image_states
            .insert(instance_id, state);
    }
    pub fn remove(&mut self, id: &str) -> Result<RemovedSession, ApiError> {
        if self.get(id)?.busy.is_some() {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "session_busy",
                "stop this session's request before deleting it",
            ));
        }
        let session = self.entries.remove(id).unwrap();
        Ok(RemovedSession {
            histories: session.kv_histories,
            contexts: session
                .image_states
                .into_iter()
                .map(|(id, state)| (id, state.context))
                .collect(),
        })
    }
    pub fn retire_instance(&mut self, instance_id: u64) {
        for session in self.entries.values_mut() {
            session.kv_histories.remove(&instance_id);
            session.image_states.remove(&instance_id);
        }
    }
    pub fn get(&self, id: &str) -> std::result::Result<&Session, ApiError> {
        self.entries
            .get(id)
            .ok_or_else(|| ApiError::new(StatusCode::NOT_FOUND, "session_not_found", "session not found"))
    }
    pub fn list(&self) -> Vec<Value> {
        self.entries.values().map(|session|json!({"id":session.id,
        "title":session.messages.iter().find_map(tools::HistoryItem::message).map(|m|if m.content.text().trim().is_empty() {"Image conversation".into()} else {m.content.text().chars().take(60).collect::<String>()}).unwrap_or_else(||"New conversation".into()),
        "busy":session.busy.as_ref().map(|busy|&busy.id),"revision":session.revision,"compactions":session.compactions})).collect()
    }
    pub fn retained_histories(&self, instance_id: u64, exclude: Option<&str>) -> Vec<Vec<U24>> {
        self.entries
            .values()
            .filter(|session| Some(session.id.as_str()) != exclude)
            .flat_map(|session| session.kv_histories.get(&instance_id).into_iter().flatten().cloned())
            .collect()
    }
}
struct SessionLease {
    store: Rc<RefCell<SessionStore>>,
    id: String,
    request: String,
}
impl Drop for SessionLease {
    fn drop(&mut self) {
        if let Some(session) = self.store.borrow_mut().entries.get_mut(&self.id)
            && session.busy.as_ref().is_some_and(|busy| busy.id == self.request)
        {
            session.busy = None;
        }
    }
}
impl Service {
    pub(super) fn configure_compaction(&self) -> Result<()> {
        let empty = Session {
            id: String::new(),
            settings: SessionSettings::default(),
            date: self.today(),
            messages: vec![
                Message {
                    role: Role::User,
                    content: "Continue.".into(),
                }
                .into(),
                Message {
                    role: Role::Assistant,
                    content: String::new().into(),
                }
                .into(),
            ],
            summary: None,
            summary_truncated: false,
            explicit_instructions: false,
            revision: 0,
            compactions: 0,
            busy: None,
            kv_histories: BTreeMap::new(),
            media: None,
            image_states: BTreeMap::new(),
        };
        let overhead = self
            .session_tokens(&empty, &self.handover_instruction(self.handover_limit()), None)
            .map_err(|error| anyhow::anyhow!(error.message))?
            .len();
        let minimum_context_tokens = overhead + self.handover_limit() as usize + 16;
        let minimum_output_tokens = self
            .tokenize(HANDOVER_MINIMUM)
            .map_err(|error| anyhow::anyhow!(error.message))?
            .len()
            + 1;
        let allowance_supported = self.handover_limit() as usize >= minimum_output_tokens;
        let supported = allowance_supported && self.max_seq_len.get() >= minimum_context_tokens;
        let model_context_tokens = self
            .ready()
            .map_err(|error| anyhow::anyhow!(error.message))?
            .model_max_seq_len;
        let reason_code = (!supported).then_some(if !allowance_supported {
            "allowance_too_small"
        } else if model_context_tokens < minimum_context_tokens {
            "model_context_too_small"
        } else {
            "configured_context_too_small"
        });
        let reason=(!supported).then(||if !allowance_supported {
            format!("the configured {}-token handover allowance is smaller than the {minimum_output_tokens}-token minimum summary",self.handover_limit())
        } else {format!("compaction needs at least {minimum_context_tokens} context tokens for its {}-token handover allowance; configured context is {}, model limit is {model_context_tokens}",self.handover_limit(),self.max_seq_len.get())});
        *self.compaction.borrow_mut() = Some(CompactionSupport {
            supported,
            max_output_tokens: self.handover_limit(),
            minimum_context_tokens,
            model_context_tokens,
            reason_code,
            reason: reason.clone(),
        });
        log::info!(
            "compaction_configured supported={supported} max_output_tokens={} minimum_context_tokens={minimum_context_tokens} context={} reason={}",
            self.handover_limit(),
            self.max_seq_len.get(),
            reason.as_deref().unwrap_or("available")
        );
        Ok(())
    }
    fn require_compaction(&self) -> std::result::Result<(), ApiError> {
        let support = self.compaction.borrow();
        let support = support.as_ref().ok_or_else(ApiError::unavailable)?;
        if !support.supported {
            return Err(ApiError::new(
                StatusCode::BAD_REQUEST,
                "compaction_unsupported",
                support.reason.as_deref().unwrap_or("compaction is unsupported"),
            ));
        }
        Ok(())
    }
    fn auto_compact(&self, session: &Session) -> bool {
        session.media.is_none()
            && !session.has_tools()
            && session.settings.auto_compact
            && self
                .compaction
                .borrow()
                .as_ref()
                .is_some_and(|support| support.supported)
    }
}
impl Shared {
    pub fn create_session(&self, settings: SessionSettings) -> std::result::Result<String, ApiError> {
        controls::output_limit(settings.max_output_tokens)?;
        if settings.instructions.len() > BODY_LIMIT {
            return Err(ApiError::invalid("instructions", "session instructions are too large"));
        }
        let mut store = self.sessions.borrow_mut();
        if store.entries.len() >= MAX_SESSIONS {
            return Err(ApiError::new(
                StatusCode::TOO_MANY_REQUESTS,
                "session_limit",
                "delete an unused session before creating another",
            ));
        }
        let id = self.id("session");
        store.entries.insert(
            id.clone(),
            Session {
                id: id.clone(),
                settings,
                date: self.today(),
                messages: Vec::new(),
                summary: None,
                summary_truncated: false,
                explicit_instructions: false,
                revision: 0,
                compactions: 0,
                busy: None,
                kv_histories: BTreeMap::new(),
                media: None,
                image_states: BTreeMap::new(),
            },
        );
        Ok(id)
    }
    pub fn cancel_session(&self, id: &str) -> std::result::Result<(), ApiError> {
        let store = self.sessions.borrow();
        let session = store.get(id)?;
        if let Some(busy) = &session.busy {
            busy.cancel.cancel(ApiError::cancelled());
        }
        Ok(())
    }
}
impl Service {
    /// Register cancellation while a session waits for FIFO admission/reload.
    /// The lease is released immediately before the synchronous start_session call.
    pub async fn enter_session(
        &self,
        id: &str,
        turn: &Turn,
        permit: &Rc<Admission>,
        cancel: &Rc<engine::Cancellation>,
    ) -> Result<(), ApiError> {
        let request = self.id("waiting");
        let plain_text = {
            let mut store = self.sessions.borrow_mut();
            let session = store
                .entries
                .get_mut(id)
                .ok_or_else(|| ApiError::new(StatusCode::NOT_FOUND, "session_not_found", "session not found"))?;
            if session.busy.is_some() {
                return Err(ApiError::new(
                    StatusCode::CONFLICT,
                    "session_busy",
                    "one turn or compaction may run in a session at a time",
                ));
            }
            session.busy = Some(Busy {
                id: request.clone(),
                cancel: cancel.clone(),
            });
            turn.tools.is_empty() && turn.input.images().is_empty() && session.media.is_none() && !session.has_tools()
        };
        let _lease = SessionLease {
            store: self.sessions.clone(),
            id: id.into(),
            request,
        };
        self.enter_request(permit, cancel, plain_text).await
    }
    pub fn set_auto_compact(&self, id: &str, enabled: bool) -> std::result::Result<(), ApiError> {
        if enabled {
            self.require_compaction()?;
        }
        let mut store = self.sessions.borrow_mut();
        let session = store
            .entries
            .get_mut(id)
            .ok_or_else(|| ApiError::new(StatusCode::NOT_FOUND, "session_not_found", "session not found"))?;
        if session.busy.is_some() {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "session_busy",
                "session has an active operation",
            ));
        }
        session.settings.auto_compact = enabled;
        session.revision += 1;
        Ok(())
    }
    fn session_tokens(
        &self,
        session: &Session,
        input: impl Into<media::Content>,
        reasoning: Option<&reasoning::State>,
    ) -> std::result::Result<Vec<U24>, ApiError> {
        let ready = self.ready()?;
        let messages = session.messages(input);
        let text = reasoning::render(
            &ready.tokenizer,
            &tools::plain_messages(&messages)?,
            session.date,
            reasoning,
        )?;
        self.tokenize(&text)
    }
    fn handover_limit(&self) -> u32 {
        self.compaction_max_tokens
    }
    fn handover_instruction(&self, limit: u32) -> String {
        format!(
            "{HANDOVER} Use at most {} words total, including the labels.",
            (limit / 2).clamp(9, 1024)
        )
    }
    fn handover_reserve(
        &self,
        session: &Session,
        input: &media::Content,
        before: usize,
    ) -> std::result::Result<usize, ApiError> {
        // Measure the actual template's assistant closing/user opening boundaries.
        // Recheck the complete generated text before committing the turn as well.
        let mut next = session.clone();
        next.messages.push(
            Message {
                role: Role::User,
                content: input.into(),
            }
            .into(),
        );
        next.messages.push(
            Message {
                role: Role::Assistant,
                content: String::new().into(),
            }
            .into(),
        );
        Ok(self
            .session_tokens(&next, &self.handover_instruction(self.handover_limit()), None)?
            .len()
            .saturating_sub(before)
            + self.handover_limit() as usize)
    }
    pub fn start_session(
        self: &Rc<Self>,
        id: &str,
        mut turn: Turn,
        compact: bool,
        permit: Rc<Admission>,
    ) -> std::result::Result<Output, ApiError> {
        let ready = self.ready()?;
        if compact {
            self.require_compaction()?;
        }
        let mut snapshot = {
            let store = self.sessions.borrow();
            let session = store.get(id)?;
            if session.busy.is_some() {
                return Err(ApiError::new(
                    StatusCode::CONFLICT,
                    "session_busy",
                    "one turn or compaction may run in a session at a time",
                ));
            }
            session.clone()
        };
        if let Some(revision) = turn.regenerate_revision {
            if compact
                || !matches!(&turn.input, media::Content::Text(text) if text.is_empty())
                || !turn.tools.is_empty()
            {
                return Err(ApiError::invalid(
                    "regenerate_revision",
                    "regeneration takes no new input, tools or compaction",
                ));
            }
            if snapshot.revision != revision {
                return Err(ApiError::new(
                    StatusCode::CONFLICT,
                    "session_changed",
                    "The saved conversation changed. Check the latest reply.",
                ));
            }
            let (index, input) = snapshot
                .replay_input()
                .map_err(|reason| ApiError::new(StatusCode::CONFLICT, "regeneration_unavailable", reason))?;
            turn.input = input.clone();
            snapshot.messages.truncate(index);
        }
        turn.input.validate()?;
        let controls = controls::Controls {
            max_output_tokens: turn.max_output_tokens,
            temperature: turn.temperature,
            top_p: turn.top_p,
            seed: turn.seed,
            reasoning: turn.reasoning,
            reasoning_effort: turn.reasoning_effort,
            thinking_budget: turn.thinking_budget,
            answer_reserve_tokens: turn.answer_reserve_tokens,
            tools: turn.tools,
            max_tool_calls: turn.max_tool_calls,
            tool_residency: turn.tool_residency,
            ..Default::default()
        };
        let controls::Resolved {
            limit,
            policy,
            reasoning,
            sampling,
            tool_prompt,
        } = controls.resolve(
            controls::Target::Session {
                default_limit: snapshot.settings.max_output_tokens,
                compact,
            },
            snapshot.has_tools(),
        )?;
        let prepared = if tool_prompt {
            if compact {
                return Err(ApiError::invalid(
                    "input",
                    "tool conversation compaction is not supported",
                ));
            }
            if snapshot.media.is_some() || !turn.input.images().is_empty() {
                return Err(ApiError::invalid(
                    "input",
                    "tools with image conversations are not supported",
                ));
            }
            if snapshot.turns() >= MAX_TURNS {
                return Err(ApiError::invalid(
                    "input",
                    "tool conversation history limit reached; start a new conversation",
                ));
            }
            Some(self.prepare_tools(
                snapshot.messages(&turn.input),
                &policy,
                snapshot.date,
                reasoning.as_ref(),
                limit,
            )?)
        } else {
            None
        };
        let images = turn.input.images();
        if compact && (snapshot.media.is_some() || !images.is_empty()) {
            return Err(ApiError::invalid(
                "input",
                "image conversation compaction is not supported",
            ));
        }
        if !compact && turn.input.text().trim().is_empty() && images.is_empty() {
            return Err(ApiError::invalid("input", "a nonempty user turn is required"));
        }
        if let Some(url) = images.first() {
            if snapshot.media.is_some() || !snapshot.messages.is_empty() || snapshot.summary.is_some() {
                return Err(ApiError::invalid(
                    "input",
                    "an image is supported only in the first turn of a new conversation",
                ));
            }
            snapshot.media = Some(self.decode_image(url)?);
        }
        if snapshot.media.is_some() {
            self.require_images()?;
            if snapshot.turns() >= MAX_TURNS {
                return Err(ApiError::invalid(
                    "input",
                    "image conversation history limit reached; start a new conversation",
                ));
            }
        }
        let prompt = if let Some(prepared) = prepared {
            SessionPrompt::Tools(Box::new(prepared))
        } else if compact {
            SessionPrompt::Compact
        } else {
            // Reject unsupported reasoning before committing the stream. Keep
            // the validated text for either tokenization or image expansion.
            let rendered = reasoning
                .as_ref()
                .map(|state| {
                    reasoning::render(
                        &ready.tokenizer,
                        &tools::plain_messages(&snapshot.messages(&turn.input))?,
                        snapshot.date,
                        Some(state),
                    )
                })
                .transpose()?;
            SessionPrompt::Plain {
                rendered,
                regenerate: turn.regenerate_revision.is_some(),
            }
        };
        self.claim_residency(policy.residency, &permit)?;
        let (operation, output, done) = self.operation_with_options(
            (!snapshot.settings.instructions.is_empty()).then(|| snapshot.settings.instructions.clone()),
            limit,
            sampling.resolve(&ready)?,
            Some(id.into()),
            permit,
            engine::ResponseOptions {
                tools: policy,
                reasoning,
            },
        );
        self.sessions.borrow_mut().entries.get_mut(id).unwrap().busy = Some(Busy {
            id: operation.meta.id.clone(),
            cancel: operation.cancel.clone(),
        });
        let lease = SessionLease {
            store: self.sessions.clone(),
            id: id.into(),
            request: operation.meta.id.clone(),
        };
        let service = self.clone();
        clumsy_runtime::spawn(observability::trace("inference.operation", async move {
            let result = futures_util::select_biased! {
                error=operation.cancel.wait().fuse()=>Err(error),
                result=service.session_operation(&operation,snapshot,turn.input,prompt).fuse()=>result,
            };
            service.finish_operation(&operation, &result);
            drop(lease);
            let _ = done.send(result);
        }))
        .detach();
        Ok(output)
    }
    /// Stateless compaction uses an unregistered context and the same generation owner.
    pub fn start_compaction(
        self: &Rc<Self>,
        instructions: Option<Rc<str>>,
        mut messages: Vec<Message>,
        permit: Rc<Admission>,
    ) -> std::result::Result<Output, ApiError> {
        self.ready()?;
        self.require_compaction()?;
        let pending = if messages.last().is_some_and(|message| message.role == Role::User) {
            messages.pop().map(|message| message.content)
        } else {
            None
        };
        let snapshot = Session {
            id: String::new(),
            explicit_instructions: instructions.is_some(),
            settings: SessionSettings {
                instructions: instructions.clone().unwrap_or_default(),
                auto_compact: false,
                ..Default::default()
            },
            date: self.today(),
            messages: messages.into_iter().map(Into::into).collect(),
            summary: None,
            summary_truncated: false,
            revision: 0,
            compactions: 0,
            busy: None,
            kv_histories: BTreeMap::new(),
            media: None,
            image_states: BTreeMap::new(),
        };
        let (operation, output, done) =
            self.operation(instructions, self.handover_limit(), Sampling::default(), None, permit);
        let service = self.clone();
        clumsy_runtime::spawn(observability::trace("inference.compaction", async move {
            let result = futures_util::select_biased! {
                error=operation.cancel.wait().fuse()=>Err(error),
                result=async {
                    let (candidate,mut report,obsolete)=service.handover(&operation,&snapshot,pending.as_ref().unwrap_or(&"Continue.".into())).await?;
                    report["evicted_cached_blocks"]=service.evict_histories(obsolete,None,Some(&operation.meta.id),Vec::new(),operation.permit.clone()).await?.into();
                    if operation.cancel.is_cancelled() {return Err(ApiError::cancelled());}
                    let metrics=operation.accounting.borrow_mut().completed(Some(report));
                    let summary=format!("Conversation handover from the previous context (a lossy summary):\n{}",candidate.summary.as_deref().unwrap());
                    let response=openai::compaction_response(&operation.meta,&metrics,summary,candidate.summary_truncated,pending.map(|content|content.text().into_owned()));
                    Ok(Completed {response:response::Body::Compaction(response),metrics,retention:operation.retention.clone()})
                }.fuse()=>result,
            };
            service.finish_operation(&operation, &result);
            let _ = done.send(result);
        })).detach();
        Ok(output)
    }
    async fn handover(
        &self,
        operation: &Operation,
        session: &Session,
        pending: &media::Content,
    ) -> std::result::Result<(Session, Value, Vec<Vec<U24>>), ApiError> {
        if session.messages.is_empty() {
            return Err(ApiError::new(
                StatusCode::BAD_REQUEST,
                "nothing_to_compact",
                "there are no completed turns to hand over",
            ));
        }
        self.require_compaction()?;
        let context = self.max_seq_len.get();
        let before = self.session_tokens(session, pending, None)?.len();
        let mut scaffold = session.clone();
        scaffold.messages.clear();
        scaffold.summary = Some(Rc::default());
        let empty_tokens = self.session_tokens(&scaffold, pending, None)?.len();
        let reserve = 16
            + if self.auto_compact(session) {
                self.handover_reserve(&scaffold, pending, empty_tokens)?
            } else {
                0
            };
        let minimum = self.tokenize(HANDOVER_MINIMUM)?.len() + 1;
        let mut limit = (self.handover_limit() as usize)
            .min(before.saturating_sub(empty_tokens + 1))
            .min(context.saturating_sub(empty_tokens + reserve));
        if limit < minimum {
            return Err(ApiError::new(
                StatusCode::BAD_REQUEST,
                "compaction_not_useful",
                format!(
                    "not enough compressible history for a useful handover: {before} context tokens, {empty_tokens} fixed tokens, {reserve} reserved tokens; the previous session is unchanged"
                ),
            ));
        }
        // Append to the original conversation with the same instructions/date.
        // Changing the leading system prompt would defeat exact prefix reuse.
        let prompt = loop {
            let prompt = self.session_tokens(session, &self.handover_instruction(limit as u32), None)?;
            if prompt.len() + limit <= context {
                break prompt;
            }
            limit = limit.saturating_sub(prompt.len() + limit - context);
            if limit < minimum {
                return Err(ApiError::new(
                    StatusCode::BAD_REQUEST,
                    "compaction_context_full",
                    "the terminal handover and a useful summary no longer fit; enable automatic compaction earlier or increase context",
                ));
            }
        };
        log::debug!(
            "handover_planned response_id={} before_tokens={before} fixed_tokens={empty_tokens} reserve_tokens={reserve} summary_token_budget={limit} context={context}",
            operation.meta.id
        );
        self.request_phase(operation, RequestPhase::Compacting)?;
        let result = self.generate_text(operation, prompt, limit as u32, true).await?;
        let temporary = result.history.clone();
        let mut candidate = session.clone();
        candidate.summary = Some(
            result
                .text
                .answer()
                .expect("compaction never enables thinking")
                .trim()
                .into(),
        );
        candidate.messages.clear();
        candidate.kv_histories.remove(&self.instance_id);
        candidate.compactions += 1;
        candidate.summary_truncated = result.generated.finish != FinishReason::Eos;
        let after = self.session_tokens(&candidate, pending, None)?.len();
        let reserve = 16
            + if self.auto_compact(&candidate) {
                self.handover_reserve(&candidate, pending, after)?
            } else {
                0
            };
        // This check is transactional: no committed conversation was modified.
        let reason = if candidate.summary.as_ref().is_none_or(|summary| summary.is_empty()) {
            Some("empty_summary")
        } else if after >= before {
            Some("summary_not_smaller")
        } else if after + reserve > context {
            Some("insufficient_headroom")
        } else {
            None
        };
        if let Some(reason) = reason {
            log::warn!(
                "handover_rejected response_id={} reason={reason} before_tokens={before} after_tokens={after} reserve_tokens={reserve} context={context} summary_tokens={}",
                operation.meta.id,
                result.generated.tokens.len()
            );
            self.evict_histories(
                vec![temporary],
                None,
                Some(&operation.meta.id),
                Vec::new(),
                operation.permit.clone(),
            )
            .await?;
            return Err(ApiError::new(
                StatusCode::BAD_REQUEST,
                "compaction_insufficient",
                format!(
                    "handover rejected ({reason}): {before} -> {after} context tokens, {reserve} reserved, {context} capacity; the previous session is unchanged"
                ),
            ));
        }
        let mut obsolete = session.kv_histories.get(&self.instance_id).cloned().unwrap_or_default();
        obsolete.push(temporary);
        let report = json!({"before_tokens":before,"after_tokens":after,"summary_tokens":result.generated.tokens.len(),
            "cached_input_tokens":result.generated.cached_tokens,"summary_truncated":candidate.summary_truncated,"summary_token_budget":limit,
            "terminal_handover":true,"lossy":true,"evicted_cached_blocks":0});
        Ok((candidate, report, obsolete))
    }
    fn commit_session(&self, operation: &Operation, mut candidate: Session) -> std::result::Result<(), ApiError> {
        if operation.cancel.is_cancelled() {
            return Err(ApiError::cancelled());
        }
        if self.phase.get() != ModelState::Ready {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "model_changed",
                "the operation's model instance has retired",
            ));
        }
        let mut store = self.sessions.borrow_mut();
        let old = store.get(&candidate.id)?;
        if old.revision != candidate.revision || old.busy.as_ref().is_none_or(|busy| busy.id != operation.meta.id) {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "session_changed",
                "session changed while generation was pending",
            ));
        }
        if candidate.bytes() > BODY_LIMIT || candidate.turns() > MAX_TURNS {
            return Err(ApiError::new(
                StatusCode::BAD_REQUEST,
                "session_limit",
                "session history limit reached; compact or start a new session",
            ));
        }
        candidate.revision += 1;
        candidate.busy = old.busy.clone();
        // Only this instance publishes its histories. A snapshot must not
        // restore another instance's histories after that instance retires.
        let histories = candidate.kv_histories.remove(&self.instance_id);
        candidate.kv_histories.clone_from(&old.kv_histories);
        candidate.kv_histories.remove(&self.instance_id);
        if let Some(histories) = histories {
            candidate.kv_histories.insert(self.instance_id, histories);
        }
        let image = candidate.image_states.remove(&self.instance_id);
        candidate.image_states.clone_from(&old.image_states);
        candidate.image_states.remove(&self.instance_id);
        if let Some(image) = image {
            candidate.image_states.insert(self.instance_id, image);
        }
        store.entries.insert(candidate.id.clone(), candidate);
        Ok(())
    }
    async fn session_operation(
        &self,
        operation: &Operation,
        mut session: Session,
        content: media::Content,
        prompt: SessionPrompt,
    ) -> std::result::Result<Completed, ApiError> {
        let context = self.max_seq_len.get();
        let (rendered, regenerate) = match prompt {
            SessionPrompt::Tools(prepared) => {
                let run = self.tool_loop(operation, *prepared).await?;
                session.messages.push(
                    Message {
                        role: Role::User,
                        content,
                    }
                    .into(),
                );
                session.messages.extend(run.appended);
                if !operation.accounting.borrow().releases.is_empty() {
                    session.kv_histories.remove(&self.instance_id);
                }
                session
                    .kv_histories
                    .entry(self.instance_id)
                    .or_default()
                    .extend(run.histories);
                self.commit_session(operation, session)?;
                return Ok(run.completed);
            }
            SessionPrompt::Compact => {
                let (candidate, mut report, obsolete) = self.handover(operation, &session, &"Continue.".into()).await?;
                let summary = candidate.summary.clone().unwrap();
                report["evicted_cached_blocks"] = self
                    .evict_histories(
                        obsolete,
                        Some(&session.id),
                        Some(&operation.meta.id),
                        Vec::new(),
                        operation.permit.clone(),
                    )
                    .await?
                    .into();
                // No await after publication: cancellation cannot report a discarded
                // turn after it has already changed the committed conversation.
                self.commit_session(operation, candidate)?;
                let metrics = operation.accounting.borrow_mut().completed(Some(report.clone()));
                return Ok(Completed {
                    response: response::Body::Compaction(
                        json!({"object":"clumsy.compaction","id":operation.meta.id,"session_id":operation.meta.session_id,
                "summary":summary,"compaction":report}),
                    ),
                    metrics,
                    retention: operation.retention.clone(),
                });
            }
            SessionPrompt::Plain { rendered, regenerate } => (rendered, regenerate),
        };
        if session.media.is_some() {
            return self
                .image_session_operation(operation, session, content, rendered)
                .await;
        }
        let requested = operation.meta.max_output_tokens;
        let prompt_for = |session: &Session, state: Option<&reasoning::State>, rendered: Option<String>| {
            let tokens = match rendered {
                Some(text) => self.tokenize(&text)?,
                None => self.session_tokens(session, &content, state)?,
            };
            let context_reserve = if self.auto_compact(session) {
                self.handover_reserve(session, &content, tokens.len())?
            } else {
                0
            };
            Ok::<_, ApiError>(reasoning::Prompt {
                tokens,
                image: None,
                context_reserve,
            })
        };
        let mut prompt = prompt_for(&session, operation.meta.reasoning.as_ref(), rendered)?;
        let mut report = None;
        let mut obsolete = Vec::new();
        let mut skipped_handover = None;
        // A replacement may change the answer, never summarize away earlier turns.
        if !regenerate
            && self.auto_compact(&session)
            && !session.messages.is_empty()
            && (prompt.tokens.len() + requested as usize + prompt.context_reserve > context
                || session.turns() >= MAX_TURNS)
        {
            match self.handover(operation, &session, &content).await {
                Ok(result) => {
                    operation.accounting.borrow_mut().begin_answer();
                    session = result.0;
                    report = Some(result.1);
                    obsolete = result.2;
                    prompt = prompt_for(&session, operation.meta.reasoning.as_ref(), None)?;
                }
                Err(error) if error.code == "compaction_not_useful" && session.turns() < MAX_TURNS => {
                    // A smaller nonthinking prompt may fit even when this
                    // requested mode did not. Let final preparation decide.
                    skipped_handover = Some(error);
                }
                Err(error) => return Err(error),
            }
        }
        let mut initial = Some(prompt);
        let mut input = reasoning::prepare(self, operation.meta.reasoning.as_ref(), requested, 0, |state| {
            initial.take().map_or_else(|| prompt_for(&session, state, None), Ok)
        })
        .map_err(|error| {
            if error.code == "context_length_exceeded" {
                skipped_handover.unwrap_or(error)
            } else {
                error
            }
        })?;
        // Only the final history and thinking mode count. Some templates
        // rewrite the tail, and tokenization can merge across a string prefix.
        if self.cache_mode != clumsy_transformer::decoder::CacheMode::Resident {
            let state = operation
                .meta
                .reasoning
                .as_ref()
                .filter(|_| input.reasoning.as_ref().is_some_and(|plan| plan.enabled));
            let messages = session.messages(&content);
            let ready = self.ready()?;
            input.stable_prefix_tokens = ready
                .tokenizer
                .render_structured_prefix(
                    &tools::plain_messages(&messages)?,
                    reasoning::options(state),
                    session.date,
                )
                .ok()
                .and_then(|text| ready.tokenizer.encode(&text).ok())
                .filter(|tokens| !tokens.is_empty() && input.prompt.starts_with(tokens))
                .map(|tokens| tokens.len());
        }
        let input_tokens = input.prompt.len();
        self.request_phase(operation, RequestPhase::Generating)?;
        let result = self.generate_input(operation, input, false).await?;
        if regenerate {
            if result.text.answer().is_none_or(|text| text.trim().is_empty()) {
                return Err(ApiError::new(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "empty_reply",
                    "No new answer was generated. The saved reply is unchanged.",
                ));
            }
            // Keep one cached path per turn, even after repeated regeneration.
            // A replacement model has no paths from the previous instance.
            if let Some(previous) = session.kv_histories.get_mut(&self.instance_id).and_then(Vec::pop) {
                obsolete.push(previous);
            }
        }
        session.messages.push(
            Message {
                role: Role::User,
                content,
            }
            .into(),
        );
        let response = response::Generation::plain(&operation.meta, input_tokens, &result);
        session
            .messages
            .extend(response.items.iter().filter_map(response::Item::history));
        session
            .kv_histories
            .entry(self.instance_id)
            .or_default()
            .push(result.history.clone());
        if self.auto_compact(&session)
            && self
                .session_tokens(&session, &self.handover_instruction(self.handover_limit()), None)?
                .len()
                + self.handover_limit() as usize
                > context
        {
            return Err(ApiError::new(
                StatusCode::BAD_REQUEST,
                "compaction_context_full",
                "the rendered answer leaves no handover room; the previous session is unchanged",
            ));
        }
        if !obsolete.is_empty() {
            let removed = self
                .evict_histories(
                    obsolete,
                    Some(&session.id),
                    Some(&operation.meta.id),
                    session.kv_histories.get(&self.instance_id).cloned().unwrap_or_default(),
                    operation.permit.clone(),
                )
                .await?;
            if let Some(report) = &mut report {
                report["evicted_cached_blocks"] = removed.into();
            }
        }
        self.commit_session(operation, session)?;
        Ok(self.completed(operation, response, report))
    }
    async fn image_session_operation(
        &self,
        operation: &Operation,
        mut session: Session,
        content: media::Content,
        mut initial: Option<String>,
    ) -> Result<Completed, ApiError> {
        let ready = self.ready()?;
        let messages = session.messages(&content);
        let borrowed = tools::plain_messages(&messages)?;
        let requested = operation.meta.max_output_tokens;
        let input = reasoning::prepare(self, operation.meta.reasoning.as_ref(), requested, 0, |state| {
            let rendered = match initial.take() {
                Some(rendered) => rendered,
                None => reasoning::render(&ready.tokenizer, &borrowed, session.date, state)?,
            };
            let stable = ready
                .tokenizer
                .render_structured_prefix(&borrowed, reasoning::options(state), session.date)
                .ok();
            let (tokens, image) = self.image_prompt(
                &rendered,
                stable.as_deref(),
                session.media.clone().unwrap(),
                session.image_states.get(&self.instance_id).cloned(),
                true,
            )?;
            Ok(reasoning::Prompt {
                tokens,
                image: Some(image),
                context_reserve: 0,
            })
        })?;
        let input_tokens = input.prompt.len();
        self.request_phase(operation, RequestPhase::Generating)?;
        let result = self.generate_input(operation, input, false).await?;
        let image = operation
            .image
            .borrow()
            .clone()
            .ok_or_else(|| ApiError::internal("missing completed image context"))?;
        session.messages.push(
            Message {
                role: Role::User,
                content,
            }
            .into(),
        );
        let response = response::Generation::plain(&operation.meta, input_tokens, &result);
        session
            .messages
            .extend(response.items.iter().filter_map(response::Item::history));
        session.image_states.insert(self.instance_id, image);
        self.commit_session(operation, session)?;
        // The committed session now owns the numerical context. No await may
        // separate publication from disarming provisional-result cleanup.
        operation.image.borrow_mut().take();
        Ok(self.completed(operation, response, None))
    }
}

#[cfg(test)]
mod lifecycle_tests {
    use super::*;
    use crate::server::tests::service;
    const TEMPLATE: &str = "{% for message in messages %}{{ message.content }} {% endfor %}";

    #[test]
    fn snapshot_and_replay_share_transcript_text_but_not_turn_edits() -> Result<()> {
        let (service, _) = service(64, 1, TEMPLATE)?;
        let id = service.create_session(SessionSettings::default())?;
        let mut sessions = service.sessions.borrow_mut();
        let session = sessions.entries.get_mut(&id).unwrap();
        let text: Rc<str> = "previous turn".into();
        session.messages.push(
            Message {
                role: Role::User,
                content: media::Content::Text(text.clone()),
            }
            .into(),
        );
        let mut snapshot = session.clone();
        let replay = snapshot.messages("next turn");
        snapshot.messages.clear();
        assert_eq!(session.messages.len(), 1);
        assert_eq!(session.bytes(), text.len());
        let media::Content::Text(previous) = &replay[0].message().unwrap().content else {
            panic!("plain text changed representation");
        };
        assert!(Rc::ptr_eq(previous, &text));
        Ok(())
    }

    #[test]
    fn retirement_preserves_text_and_cannot_be_undone_by_another_instances_commit() -> Result<()> {
        let (first, _receiver) = service(64, 2, TEMPLATE)?;
        let second = Service::new(
            first.shared.clone(),
            &configuration::LoadOptions {
                default_id: "other-model".into(),
                ..Default::default()
            },
            None,
            Value::Null,
        );
        second.set_phase(ModelState::Ready);
        let id = first.create_session(SessionSettings::default()).unwrap();
        let path = vec![U24::new(1), U24::new(2)];
        first
            .sessions
            .borrow_mut()
            .entries
            .get_mut(&id)
            .unwrap()
            .kv_histories
            .insert(first.instance_id, vec![path.clone()]);
        let (operation, _output, _done) =
            second.operation(None, 16, Sampling::default(), Some(id.clone()), second.admit().unwrap());
        first.sessions.borrow_mut().entries.get_mut(&id).unwrap().busy = Some(Busy {
            id: operation.meta.id.clone(),
            cancel: operation.cancel.clone(),
        });
        let mut candidate = first.sessions.borrow().get(&id).unwrap().clone();
        let before = candidate.value();
        candidate.kv_histories.insert(second.instance_id, vec![path.clone()]);
        first.set_phase(ModelState::Retired);
        first.sessions.borrow_mut().retire_instance(first.instance_id);
        assert_eq!(first.sessions.borrow().get(&id).unwrap().value(), before);
        second.commit_session(&operation, candidate.clone()).unwrap();
        assert!(
            first
                .sessions
                .borrow()
                .retained_histories(first.instance_id, None)
                .is_empty()
        );
        assert_eq!(
            first.sessions.borrow().retained_histories(second.instance_id, None),
            vec![path]
        );
        assert_eq!(
            first.commit_session(&operation, candidate).unwrap_err().code,
            "model_changed"
        );
        assert_eq!(
            first.sessions.borrow().get(&id).unwrap().value()["messages"],
            before["messages"]
        );
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn deleted_session_retains_eviction_admission_after_disconnect() -> Result<()> {
        let (service, mut receiver) = service(64, 2, TEMPLATE)?;
        let id = service.create_session(SessionSettings::default()).unwrap();
        service
            .sessions
            .borrow_mut()
            .entries
            .get_mut(&id)
            .unwrap()
            .kv_histories
            .insert(service.instance_id, vec![vec![U24::new(1)]]);
        let (controller, _changes) = Controller::with_instance(service.clone());
        let mut deletion = Box::pin(controller.delete_session(&id));
        assert!(futures_util::poll!(&mut deletion).is_pending());
        let command = clumsy_runtime::time::timeout(Duration::from_secs(1), receiver.recv())
            .await?
            .context("deletion cleanup did not reach the worker")?;
        assert!(matches!(command, Command::Evict { .. }));
        drop(deletion);
        assert!(service.sessions.borrow().get(&id).is_err());
        assert_eq!(controller.can_change().unwrap_err().code, "model_busy");
        drop(command);
        assert!(controller.can_change().is_ok());
        assert_eq!(service.accepted.get(), 0);
        Ok(())
    }
}
