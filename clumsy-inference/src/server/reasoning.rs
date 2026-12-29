//! Template-controlled reasoning, bounded generation and canonical history.
use super::*;
use clumsy_transformer::chat::{
    ChatOptions,
    StructuredMessageRef,
};

const END: &str = "</think>";
const TOOL: &str = "<tool_call>";
const MARKER_GRACE: usize = TOOL.len();

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub(super) enum Effort {
    #[serde(alias = "disable", alias = "disabled", alias = "off")]
    None,
    Minimal,
    Low,
    Medium,
    High,
    #[serde(alias = "extra")]
    Xhigh,
}
impl Effort {
    fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Xhigh => "xhigh",
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Request {
    pub effort: Option<Effort>,
    pub budget_tokens: Option<u32>,
}

fn selected(
    flat: Option<Effort>,
    nested: Option<&Request>,
    thinking_budget: Option<u32>,
) -> Result<Option<State>, ApiError> {
    let effort = nested.and_then(|request| request.effort);
    if let (Some(a), Some(b)) = (flat, effort)
        && a != b
    {
        return Err(ApiError::invalid(
            "reasoning",
            "reasoning.effort and reasoning_effort disagree",
        ));
    }
    let nested_budget = nested.and_then(|request| request.budget_tokens);
    if let (Some(a), Some(b)) = (thinking_budget, nested_budget)
        && a != b
    {
        return Err(ApiError::invalid(
            "thinking_budget",
            "thinking_budget and reasoning.budget_tokens disagree",
        ));
    }
    let budget_tokens = thinking_budget.or(nested_budget);
    let effort = flat.or(effort);
    if budget_tokens == Some(0) || (budget_tokens.is_some() && effort == Some(Effort::None)) {
        return Err(ApiError::invalid(
            "thinking_budget",
            "thinking_budget must be positive and requires thinking",
        ));
    }
    Ok(
        (effort != Some(Effort::None) && (effort.is_some() || budget_tokens.is_some())).then_some(State {
            effort,
            budget_tokens,
            answer_reserve_tokens: 0,
            tool_boundary: false,
        }),
    )
}

pub(super) fn enabled(
    flat: Option<Effort>,
    nested: Option<&Request>,
    thinking_budget: Option<u32>,
) -> Result<bool, ApiError> {
    Ok(selected(flat, nested, thinking_budget)?.is_some())
}

#[derive(Clone, Debug)]
pub(super) struct State {
    pub effort: Option<Effort>,
    pub budget_tokens: Option<u32>,
    pub answer_reserve_tokens: u32,
    pub tool_boundary: bool,
}
impl State {
    pub fn resolve(
        flat: Option<Effort>,
        nested: Option<&Request>,
        thinking_budget: Option<u32>,
        answer_reserve_tokens: Option<u32>,
        output: u32,
    ) -> Result<Option<Self>, ApiError> {
        let Some(mut state) = selected(flat, nested, thinking_budget)? else {
            return Ok(None);
        };
        if state.budget_tokens.is_some_and(|budget| budget > output) {
            return Err(ApiError::invalid(
                "thinking_budget",
                "thinking_budget must not exceed max_output_tokens",
            ));
        }
        state.answer_reserve_tokens = answer_reserve_tokens.unwrap_or_else(|| (output / 4).clamp(32, 256));
        Ok(Some(state))
    }
    pub fn value(&self) -> Value {
        json!({"effort":self.effort,"budget_tokens":self.budget_tokens,"answer_reserve_tokens":self.answer_reserve_tokens})
    }
}

/// The mode admitted for one model segment, after prompt expansion and any
/// handover. Request controls remain unchanged across segments.
#[derive(Clone, Debug, Serialize)]
pub(super) struct Plan {
    pub enabled: bool,
    pub available_output_tokens: u32,
    pub effective_budget_tokens: Option<u32>,
    pub disabled_reason: Option<&'static str>,
    #[serde(skip)]
    pub tool_boundary: bool,
}
impl Plan {
    pub fn new(state: &State, tokenizer: &ChatTokenizer, spent: usize, available: u32) -> Result<Self, ApiError> {
        let explicit = state
            .budget_tokens
            .map(|budget| (budget as usize).saturating_sub(spent));
        let capacity = if state.answer_reserve_tokens > 0 {
            let closing = tokenizer.encode(END).map_err(ApiError::internal)?.len();
            // Marker resolution may continue after the threshold. Account for
            // that bounded grace as well as the forced suffix before reserving
            // output space; neither may spend the answer's allowance.
            let reserved = (state.answer_reserve_tokens as usize)
                .saturating_add(closing)
                .saturating_add(MARKER_GRACE);
            Some((available as usize).saturating_sub(reserved))
        } else if explicit.is_some() {
            let closing = tokenizer.encode(END).map_err(ApiError::internal)?.len();
            Some((available as usize).saturating_sub(closing + MARKER_GRACE))
        } else {
            None
        };
        let budget = match (explicit, capacity) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let disabled_reason = if explicit == Some(0) {
            Some("thinking_budget_exhausted")
        } else if capacity == Some(0) {
            Some(if state.answer_reserve_tokens > 0 {
                "answer_reserve"
            } else {
                "output_limit"
            })
        } else {
            None
        };
        Ok(Self {
            enabled: disabled_reason.is_none(),
            available_output_tokens: available,
            effective_budget_tokens: budget.map(|value| value as u32),
            disabled_reason,
            tool_boundary: state.tool_boundary,
        })
    }
}

pub(super) struct Prompt {
    pub tokens: Vec<U24>,
    pub image: Option<media::ImageRequest>,
    pub context_reserve: usize,
}
impl Prompt {
    pub fn text(tokens: Vec<U24>) -> Self {
        Self {
            tokens,
            image: None,
            context_reserve: 0,
        }
    }
}

/// Render once in the requested mode, then switch off monotonically if its
/// thinking allowance cannot fit. Measuring precedes final context rejection so
/// a shorter nonthinking prompt can still be admitted.
pub(super) fn prepare(
    service: &Service,
    state: Option<&State>,
    remaining: u32,
    spent: usize,
    mut render: impl FnMut(Option<&State>) -> Result<Prompt, ApiError>,
) -> Result<engine::GenerationInput, ApiError> {
    let tokenizer = service.ready()?.tokenizer;
    let plan = |available| {
        state
            .map(|state| Plan::new(state, &tokenizer, spent, available))
            .transpose()
    };
    let available = |prompt: &Prompt| {
        let headroom = service
            .max_seq_len
            .get()
            .saturating_sub(prompt.tokens.len())
            .saturating_sub(prompt.context_reserve);
        remaining.min(headroom.min(u32::MAX as usize) as u32)
    };
    let (prompt, mut effective) = match render(state) {
        Ok(prompt) => {
            let effective = plan(available(&prompt))?;
            if effective.as_ref().is_some_and(|plan| !plan.enabled) {
                (render(None)?, effective)
            } else {
                (prompt, effective)
            }
        }
        Err(error) if error.code == "context_length_exceeded" => {
            let effective = plan(0)?;
            if effective.as_ref().is_some_and(|plan| !plan.enabled) {
                (render(None)?, effective)
            } else {
                return Err(error);
            }
        }
        Err(error) => return Err(error),
    };
    let limit = available(&prompt);
    if limit == 0 {
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            "context_length_exceeded",
            "rendered input must leave room for output and any handover",
        ));
    }
    if let Some(plan) = &mut effective {
        plan.available_output_tokens = limit;
    }
    Ok(engine::GenerationInput {
        prompt: prompt.tokens,
        stable_prefix_tokens: prompt.image.as_ref().and_then(|image| image.stable_prefix_tokens),
        image: prompt.image,
        limit,
        reasoning: effective,
    })
}

pub(super) fn options(state: Option<&State>) -> ChatOptions<'static> {
    ChatOptions {
        enable_thinking: state.is_some(),
        reasoning_effort: state.and_then(|state| state.effort.map(Effort::as_str)),
    }
}

pub(super) fn render_error(error: anyhow::Error, state: Option<&State>) -> ApiError {
    if state.is_some_and(|state| state.effort.is_some()) {
        ApiError::invalid(
            "reasoning",
            format!("the loaded chat template rejected the reasoning controls: {error}"),
        )
    } else {
        ApiError::internal(error)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Boundary {
    End,
    Tool,
}
impl Boundary {
    fn answer(self, text: &str, index: usize) -> &str {
        match self {
            Self::End => &text[index + END.len()..],
            Self::Tool => &text[index..],
        }
    }
}
fn boundary(text: &str, tools: bool) -> Option<(usize, Boundary)> {
    let end = text.find(END).map(|index| (index, Boundary::End));
    let tool = tools
        .then(|| text.find(TOOL))
        .flatten()
        .map(|index| (index, Boundary::Tool));
    match (end, tool) {
        (Some(a), Some(b)) => Some(if a.0 < b.0 { a } else { b }),
        (a, b) => a.or(b),
    }
}
pub(super) enum Text {
    Plain(Box<str>),
    Thinking(Box<str>),
    Answered { thought: Box<str>, answer: Box<str> },
}
impl Text {
    pub fn thought(&self) -> Option<&str> {
        match self {
            Self::Plain(_) => None,
            Self::Thinking(thought) | Self::Answered { thought, .. } => Some(thought),
        }
    }
    pub fn answer(&self) -> Option<&str> {
        match self {
            Self::Thinking(_) => None,
            Self::Plain(answer) | Self::Answered { answer, .. } => Some(answer),
        }
    }
}
pub(super) fn item(id: &str, text: &str, status: &str) -> Value {
    json!({"id":id,"type":"reasoning","status":status,"summary":[],
        "content":[{"type":"reasoning_text","text":text}]})
}

#[derive(Clone, Debug)]
pub(super) struct History {
    pub id: Option<Rc<str>>,
    pub text: Rc<str>,
    pub status: &'static str,
}
impl Serialize for History {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut value = item(self.id.as_deref().unwrap_or_default(), &self.text, self.status);
        if self.id.is_none() {
            value.as_object_mut().unwrap().remove("id");
        }
        value.serialize(serializer)
    }
}
impl History {
    pub fn bytes(&self) -> usize {
        self.id.as_deref().map_or(0, str::len) + self.text.len() + self.status.len()
    }
    pub fn value(&self) -> Value {
        serde_json::to_value(self).expect("reasoning strings serialize")
    }
}

// The token completing a decoded boundary belongs to reasoning usage. This
// includes alternate tokenizations and forced protocol tokens.
#[derive(Clone, Default)]
struct Counter {
    tokens: usize,
    pending: String,
    emitted: usize,
    end: Option<Boundary>,
    tools: bool,
}
impl Counter {
    pub fn new(tools: bool) -> Self {
        Self {
            tools,
            ..Self::default()
        }
    }
    fn observe(&mut self, delta: Option<&str>) {
        if self.end.is_none() {
            self.tokens += 1;
            if let Some(delta) = delta {
                self.push(delta);
            }
        }
    }
    // Withhold a possible structural-marker prefix until its meaning is known.
    fn push(&mut self, delta: &str) {
        self.pending.push_str(delta);
        if let Some((index, end)) = boundary(&self.pending, self.tools) {
            self.emitted += index;
            self.end = Some(end);
            self.pending.clear();
            return;
        }
        let keep = [Some(END), self.tools.then_some(TOOL)]
            .into_iter()
            .flatten()
            .flat_map(|marker| (1..marker.len()).map(move |n| &marker[..n]))
            .filter(|prefix| self.pending.ends_with(prefix))
            .map(str::len)
            .max()
            .unwrap_or(0);
        let emitted = self.pending.len() - keep;
        self.pending.drain(..emitted);
        self.emitted += emitted;
    }
}

/// Keep the exact incremental prefix for verification. The same boundary that
/// routes live deltas partitions the final text, even for buffered tool calls.
pub(super) struct Producer<'a> {
    output: Option<&'a engine::Operation>,
    raw: String,
    counter: Option<Counter>,
}
impl<'a> Producer<'a> {
    pub fn new(plan: Option<&Plan>, output: Option<&'a engine::Operation>) -> Self {
        Self {
            output,
            raw: String::new(),
            counter: plan
                .filter(|plan| plan.enabled)
                .map(|plan| Counter::new(plan.tool_boundary)),
        }
    }
    pub fn tokens(&self) -> usize {
        self.counter.as_ref().map_or(0, |counter| counter.tokens)
    }
    pub fn observe(&mut self, delta: Option<&str>) -> Result<(), ApiError> {
        self.advance(delta, false)
    }
    fn advance(&mut self, delta: Option<&str>, final_decode: bool) -> Result<(), ApiError> {
        if let Some(delta) = delta {
            self.raw.push_str(delta);
        }
        if let Some(counter) = self.counter.as_mut().filter(|counter| counter.end.is_none()) {
            let start = counter.emitted;
            if final_decode {
                counter.push(delta.unwrap_or_default());
                if counter.end.is_none() {
                    counter.emitted = self.raw.len();
                }
            } else {
                counter.observe(delta);
            }
            if let Some(output) = self.output
                && (start != counter.emitted || counter.end.is_some())
            {
                output.emit(engine::Event::Thought {
                    delta: self.raw[start..counter.emitted].into(),
                    answer: counter.end.map(|end| end.answer(&self.raw, counter.emitted).into()),
                })?;
            }
        } else if let (Some(output), Some(delta)) = (self.output, delta) {
            output.emit(engine::Event::Answer(delta.into()))?;
        }
        Ok(())
    }
    pub fn finish(mut self, complete: String) -> Result<Text, ApiError> {
        let suffix = complete
            .strip_prefix(&self.raw)
            .ok_or_else(|| ApiError::internal("incremental text differs from final tokenizer decoding"))?;
        self.advance((!suffix.is_empty()).then_some(suffix), true)?;
        let Some(counter) = self.counter else {
            return Ok(Text::Plain(complete.into()));
        };
        let Some(end) = counter.end else {
            return Ok(Text::Thinking(complete.into()));
        };
        let mut answer = end.answer(&complete, counter.emitted);
        // An implicit tool boundary can have an explicit closing wrapper after
        // the complete call. Never remove markers from argument strings.
        if end == Boundary::Tool
            && let Some(body) = answer.trim_end().strip_suffix(END)
            && body.trim_end().ends_with("</tool_call>")
        {
            answer = body.trim_end();
        }
        Ok(Text::Answered {
            thought: complete[..counter.emitted].into(),
            answer: answer.into(),
        })
    }
}

/// Worker-local control observes each emitted token before the next batcher
/// tick. It never restarts a request, resamples a forced position or changes KV
/// ownership. A possible tool delimiter must resolve before budget closure.
#[derive(Clone)]
pub(super) struct Decoder {
    decode: clumsy_transformer::chat::ChatStreamDecoder,
    counter: Counter,
    budget: usize,
    closing: Vec<U24>,
    forced: bool,
    grace: Option<(usize, usize)>,
}
impl Decoder {
    pub fn new(plan: &Plan, tokenizer: &ChatTokenizer) -> Result<Option<Self>, ApiError> {
        let Some(budget) = plan.effective_budget_tokens.filter(|_| plan.enabled) else {
            return Ok(None);
        };
        let closing = tokenizer.encode(END).map_err(ApiError::internal)?;
        Ok(Some(Self {
            decode: tokenizer.stream_decoder(),
            counter: Counter::new(plan.tool_boundary),
            budget: budget as usize,
            closing,
            forced: false,
            grace: None,
        }))
    }
    pub fn observe(&mut self, token: U24) -> Result<(), ApiError> {
        let delta = self.decode.push(token).map_err(ApiError::internal)?;
        self.counter.observe(delta.as_deref());
        Ok(())
    }
    pub fn tokens(&self) -> usize {
        self.counter.tokens
    }
    pub fn force(&mut self, remaining: usize) -> Option<&[U24]> {
        if self.forced
            || self.counter.end.is_some()
            || self.counter.tokens < self.budget
            || self.closing.len() > remaining
        {
            return None;
        }
        if !self.counter.pending.is_empty() {
            let (tokens, emitted) = *self.grace.get_or_insert((self.counter.tokens, self.counter.emitted));
            // Resolve only the candidate present when the budget expired. A
            // replacement prefix cannot renew the allowance; skipped tokens
            // cannot extend it beyond the longest ASCII marker either.
            if self.counter.emitted == emitted && self.counter.tokens - tokens < MARKER_GRACE {
                return None;
            }
        }
        self.forced = true;
        Some(&self.closing)
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum ItemKind {
    Reasoning,
}
#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum PartKind {
    ReasoningText,
}
#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Status {
    Completed,
    Incomplete,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Part<'a> {
    #[serde(rename = "type")]
    _kind: PartKind,
    text: &'a str,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct InputItem<'a> {
    #[serde(rename = "type")]
    _kind: ItemKind,
    id: Option<&'a str>,
    status: Option<Status>,
    #[serde(default)]
    summary: Vec<serde::de::IgnoredAny>,
    #[serde(borrow)]
    content: Vec<Part<'a>>,
}
impl InputItem<'_> {
    pub fn validate(&self) -> Result<(), ApiError> {
        if !self.summary.is_empty() || self.content.is_empty() {
            return Err(ApiError::invalid(
                "input",
                "reasoning history supports nonempty reasoning_text content and an empty summary",
            ));
        }
        Ok(())
    }
    pub fn owned(&self) -> Result<History, ApiError> {
        self.validate()?;
        Ok(History {
            id: self.id.map(Rc::from),
            text: self.content.iter().map(|part| part.text).collect::<String>().into(),
            status: if matches!(self.status, Some(Status::Incomplete)) {
                "incomplete"
            } else {
                "completed"
            },
        })
    }
}

pub(super) fn validate_render(tokenizer: &ChatTokenizer, rendered: &str, disabled: &str) -> Result<(), ApiError> {
    let closing_tokens = tokenizer.encode(END).map_err(ApiError::internal)?;
    if rendered == disabled
        || !rendered.trim_end().ends_with("<think>")
        || closing_tokens.is_empty()
        || tokenizer.decode(&closing_tokens).map_err(ApiError::internal)? != END
    {
        return Err(ApiError::invalid(
            "reasoning",
            "the loaded chat template/tokenizer does not expose the supported <think> mode",
        ));
    }
    Ok(())
}
pub(super) fn render(
    tokenizer: &ChatTokenizer,
    messages: &[StructuredMessageRef<'_>],
    date: ChatDate,
    state: Option<State>,
) -> Result<(String, Option<State>), ApiError> {
    let options = options(state.as_ref());
    let rendered = tokenizer
        .render_structured(messages, options, date)
        .map_err(|error| render_error(error, state.as_ref()))?;
    if state.is_some() {
        let disabled = tokenizer
            .render_structured(
                messages,
                ChatOptions {
                    enable_thinking: false,
                    ..options
                },
                date,
            )
            .map_err(|error| render_error(error, state.as_ref()))?;
        validate_render(tokenizer, &rendered, &disabled)?;
    }
    Ok((rendered, state))
}

pub(super) fn history(meta: &engine::ResponseMeta, result: &engine::GenerationResult) -> Vec<tools::HistoryItem> {
    let mut history = Vec::new();
    let answer = result.text.answer();
    if let Some(thought) = result.text.thought() {
        history.push(tools::HistoryItem::Reasoning(History {
            id: Some(meta.reasoning_id().into()),
            text: thought.into(),
            status: if answer.is_some() { "completed" } else { "incomplete" },
        }));
    }
    if let Some(text) = answer {
        history.push(
            Message {
                role: Role::Assistant,
                content: text.into(),
            }
            .into(),
        );
    }
    history
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effort_and_output_limits_do_not_manufacture_thinking_budgets() -> Result<()> {
        for effort in [
            Effort::Minimal,
            Effort::Low,
            Effort::Medium,
            Effort::High,
            Effort::Xhigh,
        ] {
            for output in [16, 128, 4096] {
                let state = State::resolve(Some(effort), None, None, None, output)?.unwrap();
                assert_eq!(state.budget_tokens, None);
                assert_eq!(state.effort, Some(effort));
                let state = State::resolve(Some(effort), None, Some(8), None, output)?.unwrap();
                assert_eq!(state.budget_tokens, Some(8));
                assert_eq!(state.effort, Some(effort));
            }
        }
        let state = State::resolve(None, None, Some(37), None, 128)?.unwrap();
        assert_eq!(
            state.value(),
            json!({"effort":null,"budget_tokens":37,"answer_reserve_tokens":32})
        );
        assert!(options(Some(&state)).enable_thinking);
        assert_eq!(options(Some(&state)).reasoning_effort, None);
        let request = Request {
            effort: Some(Effort::High),
            budget_tokens: Some(37),
        };
        let state = State::resolve(None, Some(&request), Some(37), None, 128)?.unwrap();
        assert_eq!(
            state.value(),
            json!({"effort":"high","budget_tokens":37,"answer_reserve_tokens":32})
        );
        assert!(State::resolve(Some(Effort::Low), Some(&request), None, None, 128).is_err());
        assert!(State::resolve(None, Some(&request), None, None, 16).is_err());
        assert!(State::resolve(None, Some(&request), Some(38), None, 128).is_err());
        for (effort, budget) in [(None, 0), (Some(Effort::None), 32)] {
            assert!(
                State::resolve(
                    None,
                    Some(&Request {
                        effort,
                        budget_tokens: Some(budget)
                    }),
                    None,
                    None,
                    128
                )
                .is_err()
            );
        }
        assert!(State::resolve(None, None, None, None, 128)?.is_none());
        assert!(State::resolve(Some(Effort::None), None, Some(32), None, 128).is_err());
        assert!(State::resolve(None, None, Some(0), None, 128).is_err());
        Ok(())
    }

    #[test]
    fn session_turn_accepts_explicit_reasoning_controls() {
        for control in [
            json!({"reasoning_effort":"low"}),
            json!({"reasoning":{"effort":"high","budget_tokens":32}}),
            json!({"reasoning_effort":"extra","thinking_budget":32}),
            json!({"thinking_budget":32}),
            json!({"reasoning_effort":"disable"}),
        ] {
            let mut body = json!({"input":"Write a short answer."});
            body.as_object_mut()
                .unwrap()
                .extend(control.as_object().unwrap().clone());
            let result = serde_json::from_value::<sessions::Turn>(body);
            assert!(result.is_ok(), "{}", result.err().unwrap());
        }
    }

    #[test]
    fn request_controls_are_explicit_and_do_not_relax_unknown_fields() {
        for control in [
            json!({}),
            json!({"reasoning_effort":"none"}),
            json!({"reasoning":{"effort":"none"}}),
            json!({"reasoning_effort":"disable"}),
            json!({"reasoning_effort":"disabled"}),
            json!({"reasoning_effort":"off"}),
            json!({"thinking_budget":null}),
        ] {
            let mut body = json!({"model":"tiny","input":"t1"});
            body.as_object_mut()
                .unwrap()
                .extend(control.as_object().unwrap().clone());
            let mut bytes = serde_json::to_vec(&body).unwrap();
            let request = openai::parse_request(&mut bytes, &mut simd_json::Buffers::default()).unwrap();
            assert!(!request.thinking().unwrap());
        }
        for effort in ["minimal", "low", "medium", "high", "xhigh", "extra"] {
            for control in [
                json!({"reasoning_effort":effort}),
                json!({"reasoning":{"effort":effort}}),
                json!({"reasoning_effort":effort,"reasoning":{"effort":effort}}),
            ] {
                let mut body = json!({"model":"tiny","input":"t1"});
                body.as_object_mut()
                    .unwrap()
                    .extend(control.as_object().unwrap().clone());
                let mut bytes = serde_json::to_vec(&body).unwrap();
                let request = openai::parse_request(&mut bytes, &mut simd_json::Buffers::default()).unwrap();
                assert!(request.thinking().unwrap());
            }
        }
        for control in [
            json!({"reasoning_effort":"unlimited"}),
            json!({"reasoning":{"effort":true}}),
            json!({"reasoning":{"effort":"medium","summary":"auto"}}),
            json!({"unknown_setting":true}),
            json!({"thinking_budget":-1}),
            json!({"thinking_budget":true}),
            json!({"thinking_budget":1.5}),
        ] {
            let mut body = json!({"model":"tiny","input":"t1"});
            body.as_object_mut()
                .unwrap()
                .extend(control.as_object().unwrap().clone());
            let mut bytes = serde_json::to_vec(&body).unwrap();
            assert!(openai::parse_request(&mut bytes, &mut simd_json::Buffers::default()).is_err());
        }
        let mut bytes =
            br#"{"model":"tiny","input":"t1","reasoning_effort":"high","reasoning":{"effort":"none"}}"#.to_vec();
        let request = openai::parse_request(&mut bytes, &mut simd_json::Buffers::default()).unwrap();
        assert!(request.thinking().is_err());
    }

    #[test]
    fn accounting_follows_the_first_decoded_marker_and_keeps_partial_tokens() {
        for chunks in [
            vec![Some("work"), Some("</think>"), Some("answer"), None],
            vec![
                Some("work"),
                Some("</"),
                Some("think"),
                Some(">"),
                Some("answer"),
                Some("</think>"),
            ],
        ] {
            let expected = if chunks.len() == 4 { 2 } else { 4 };
            let mut counter = Counter::default();
            for chunk in chunks {
                counter.observe(chunk);
            }
            assert_eq!(counter.tokens, expected);
        }
        let mut partial = Counter::default();
        for chunk in [Some("work"), None, Some("</thi")] {
            partial.observe(chunk);
        }
        assert_eq!(partial.tokens, 3);
    }

    #[test]
    #[ignore = "requires the selected Qwen tokenizer sidecars"]
    fn external_qwen_marker_accounting_accepts_canonical_and_alternate_encodings() -> Result<()> {
        let tokenizer = ChatTokenizer::load(&PathBuf::from(std::env::var("CLUMSY_REASONING_TOKENIZER")?))?;
        let canonical = tokenizer.encode(END)?;
        let alternate = ["</", "think", ">"]
            .iter()
            .map(|part| tokenizer.encode(part))
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();
        assert_ne!(canonical, alternate);
        assert_eq!(tokenizer.decode(&alternate)?, END);
        for marker in [canonical.clone(), alternate] {
            let mut tokens = tokenizer.encode("work")?;
            tokens.extend(marker);
            let expected = tokens.len();
            tokens.extend(tokenizer.encode("answer")?);
            tokens.extend(canonical.clone());
            tokens.extend(tokenizer.encode("after")?);
            let mut decode = tokenizer.stream_decoder();
            let mut counter = Counter::default();
            for token in &tokens {
                let delta = decode.push(*token)?;
                counter.observe(delta.as_deref());
            }
            assert_eq!(counter.tokens, expected);
            println!("REASONING_MARKER tokens={} reasoning_tokens={expected}", tokens.len());
        }
        Ok(())
    }

    #[test]
    fn cloned_reasoning_cursor_preserves_partial_marker() {
        let mut counter = Counter::default();
        counter.observe(Some("work</thi"));
        let mut restored = counter.clone();
        for delta in [None, Some("nk>answer"), Some("after")] {
            counter.observe(delta);
            restored.observe(delta);
            assert_eq!((counter.tokens, counter.end), (restored.tokens, restored.end));
            assert_eq!(counter.pending, restored.pending);
            assert_eq!(counter.emitted, restored.emitted);
        }
    }

    #[test]
    fn stream_separates_reasoning_across_every_marker_boundary() -> Result<()> {
        let plan = Plan {
            enabled: true,
            available_output_tokens: 64,
            effective_budget_tokens: None,
            disabled_reason: None,
            tool_boundary: true,
        };
        for (text, thought, answer) in [
            ("héllo</think>\nanswer</think>", "héllo", Some("\nanswer</think>")),
            ("héllo</thi", "héllo</thi", None),
            ("", "", None),
            ("</think>", "", Some("")),
            ("x<tool_call>y</think>", "x", Some("<tool_call>y</think>")),
        ] {
            for boundary in 0..=text.len() {
                if !text.is_char_boundary(boundary) {
                    continue;
                }
                let mut producer = Producer::new(Some(&plan), None);
                producer.observe(Some(&text[..boundary]))?;
                // The full decoder can supply a suffix without another token.
                let result = producer.finish(text.into())?;
                assert_eq!(result.thought(), Some(thought), "{boundary}: {text}");
                assert_eq!(result.answer(), answer, "{boundary}: {text}");
            }
        }
        Ok(())
    }

    #[test]
    fn replay_rejects_unimplemented_reasoning_shapes() {
        for item in [
            json!({"type":"reasoning","content":[{"type":"reasoning_text","text":"body"}],"summary":[{"type":"summary_text","text":"summary"}]}),
            json!({"type":"reasoning","content":[],"summary":[]}),
            json!({"type":"reasoning","content":[{"type":"output_text","text":"body"}],"summary":[]}),
            json!({"type":"reasoning","content":[{"type":"reasoning_text","text":"body"}],"encrypted_content":"opaque"}),
        ] {
            let mut bytes = serde_json::to_vec(&json!({
                "model":"tiny","input":[item,{"role":"user","content":"t5"}],
            }))
            .unwrap();
            let mut buffers = simd_json::Buffers::default();
            let result = openai::parse_request(&mut bytes, &mut buffers)
                .and_then(|request| openai::messages(&request.input, None, true).map(|_| ()));
            assert!(result.is_err());
        }
    }

    #[test]
    fn unsupported_templates_reject_thinking_without_changing_default_rendering() -> Result<()> {
        let (service, _) = super::super::tests::service(64, 1, "{{ messages[0].content }}")?;
        let ready = service.ready().unwrap();
        let messages = [StructuredMessageRef {
            role: Role::User,
            content: clumsy_transformer::chat::ContentRef::Text("t1"),
        }];
        let (plain, mode) = render(&ready.tokenizer, &messages, service.today(), None).unwrap();
        assert_eq!(plain, "t1");
        assert!(mode.is_none());
        assert!(
            render(
                &ready.tokenizer,
                &messages,
                service.today(),
                State::resolve(Some(Effort::Medium), None, None, None, 64)?
            )
            .is_err()
        );
        Ok(())
    }
}
