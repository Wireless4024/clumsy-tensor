//! Host-side preparation for batch-one causal language-model training.
//!
//! Dataset readers retain ownership of file I/O. This module owns tokenization,
//! document boundaries and unshifted loss labels; model/device owners stay on the
//! trainer's thread. Text windows never join documents and overlap by one token,
//! so every adjacent-token target in a document appears exactly once.
use crate::{
    U24,
    chat::{
        ChatDate,
        ChatTokenizer,
        training_context,
    },
};
use anyhow::{
    Context,
    Result,
    anyhow,
    ensure,
};
use clumsy_data_loader::{
    Dataset,
    record::{
        ChatExample,
        Role,
        TrainingRecord,
    },
};
use std::ops::Range;
use tokenizers::{
    Encoding,
    Tokenizer,
};
mod paired;
pub use paired::{
    TrainingExample,
    TrainingSample,
};

/// Labels are aligned with input IDs, before [`crate::causal_lm_loss`] shifts them.
/// `U24::MAX` excludes a label from loss without removing its attention context.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PreparedSequence {
    pub input_ids: Vec<U24>,
    pub labels: Vec<U24>,
}
impl PreparedSequence {
    pub fn new(input_ids: Vec<U24>, labels: Vec<U24>, config: &PreparationConfig) -> Result<Self> {
        let sequence = Self { input_ids, labels };
        sequence.validate(config)?;
        Ok(sequence)
    }
    /// Validate again after modifying either public vector.
    pub fn validate(&self, config: &PreparationConfig) -> Result<()> {
        config.validate()?;
        ensure!(
            self.input_ids.len() == self.labels.len(),
            "labels must align with input_ids before shifting"
        );
        ensure!(
            self.input_ids.len() >= 2,
            "a training sequence needs at least two tokens"
        );
        ensure!(
            self.input_ids.len() <= config.max_length,
            "training sequence exceeds max_length"
        );
        ensure!(
            self.input_ids.iter().all(|id| (id.get() as usize) < config.vocab_size),
            "input token outside model vocabulary"
        );
        ensure!(
            self.labels
                .iter()
                .all(|id| id.get() == U24::MAX || (id.get() as usize) < config.vocab_size),
            "label outside model vocabulary"
        );
        ensure!(
            self.supervised_tokens() > 0,
            "sequence has no supervised next-token targets"
        );
        Ok(())
    }
    /// The first label has no preceding logit and therefore is not a target.
    pub fn supervised_tokens(&self) -> usize {
        self.labels.iter().skip(1).filter(|id| id.get() != U24::MAX).count()
    }
}

/// Applied by the single-sequence text, completion and chat methods.
/// Text windowing is a separate explicit operation and never truncates a document.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Truncation {
    #[default]
    Error,
    /// Discard tokens at the end, potentially including the end-of-turn token.
    Right,
    /// Discard tokens at the beginning, preserving the end of the response.
    Left,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PreparationConfig {
    pub max_length: usize,
    pub vocab_size: usize,
    /// Appended to plain text/completions if it is not already their final token.
    /// Chat end-of-turn tokens belong to the template and are never appended here.
    pub eos_token_id: Option<u32>,
    pub truncation: Truncation,
}
impl PreparationConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.max_length >= 2, "max_length must be at least two");
        ensure!(
            self.vocab_size > 0 && self.vocab_size <= U24::MAX as usize,
            "invalid model vocabulary size"
        );
        if let Some(eos) = self.eos_token_id {
            ensure!((eos as usize) < self.vocab_size, "EOS token outside model vocabulary");
        }
        Ok(())
    }
}

#[derive(Clone)]
struct ChatPreparation {
    tokenizer: ChatTokenizer,
    enable_thinking: bool,
    today: ChatDate,
}

/// Reusable host-only preparation. It can move into a dataset's Rayon mapper.
/// Tokenizer padding/truncation are disabled; this module applies its own explicit
/// sequence policy. Rendered chat is encoded once without extra special tokens.
#[derive(Clone)]
pub struct CausalLmPreparer {
    tokenizer: Tokenizer,
    config: PreparationConfig,
    chat: Option<ChatPreparation>,
}
impl CausalLmPreparer {
    pub fn new(mut tokenizer: Tokenizer, config: PreparationConfig) -> Result<Self> {
        config.validate()?;
        tokenizer.with_truncation(None).map_err(|error| anyhow!("{error}"))?;
        tokenizer.with_padding(None);
        Ok(Self {
            tokenizer,
            config,
            chat: None,
        })
    }
    /// Use the checkpoint tokenizer for both ordinary text and chat. The date is
    /// explicit so templates with date-dependent text remain reproducible.
    pub fn from_chat(
        tokenizer: ChatTokenizer,
        config: PreparationConfig,
        enable_thinking: bool,
        today: ChatDate,
    ) -> Result<Self> {
        let mut preparer = Self::new(tokenizer.raw_tokenizer().clone(), config)?;
        preparer.chat = Some(ChatPreparation {
            tokenizer,
            enable_thinking,
            today,
        });
        Ok(preparer)
    }
    pub fn config(&self) -> &PreparationConfig {
        &self.config
    }
    /// One document, optionally followed by EOS. No automatic BOS or other
    /// tokenizer post-processing tokens are inserted.
    pub fn text(&self, text: &str) -> Result<PreparedSequence> {
        let mut ids = self.encode_ids(text)?;
        self.append_eos(&mut ids);
        self.finish(ids.clone(), ids)
    }
    /// Lazily materialize fixed-size windows from one tokenized document.
    /// Each document is tokenized separately; whitespace is preserved and no
    /// separator is inferred. EOS is the only configured addition. Documents
    /// with fewer than two tokens produce no windows. The tokenizer still owns
    /// the complete current document; this is not a per-row byte-memory limit.
    pub fn text_windows(&self, text: &str) -> Result<SequenceWindows> {
        let mut ids = self.encode_ids(text)?;
        self.append_eos(&mut ids);
        Ok(SequenceWindows::new(ids.clone(), ids, self.config))
    }
    /// Tokenize the complete prompt+completion once and mask the prompt using
    /// original-text byte offsets. Tokens crossing the boundary are rejected,
    /// rather than guessed from a separately tokenized prompt's length.
    pub fn prompt_completion(&self, prompt: &str, completion: &str) -> Result<PreparedSequence> {
        let text = format!("{prompt}{completion}");
        let encoding = self.encode(&text)?;
        let mut ids = self.ids(&encoding)?;
        let completion_span = prompt.len()..text.len();
        let mut labels = labels_for_spans(&text, &encoding, &ids, std::slice::from_ref(&completion_span))?;
        if let Some(eos) = self.config.eos_token_id {
            let eos = U24::new(eos);
            if ids.last() != Some(&eos) {
                ids.push(eos);
                labels.push(eos);
            }
        }
        self.finish(ids, labels)
    }
    /// Supervise assistant responses with weight one (the default), including
    /// their rendered end-of-turn suffixes. Weight-zero responses remain context.
    ///
    /// This method supports prefix-preserving templates: each assistant's
    /// generation prompt and completed turn must be exact prefixes of the full
    /// rendering, and the generation prompt must retain the prior rendered history.
    /// Templates that rewrite history or tokenizers that merge across
    /// a supervision boundary fail explicitly. Multimodal content is unsupported;
    /// tool arguments use the dataset's explicit OpenAI-to-HF conversion.
    pub fn chat(&self, example: &ChatExample) -> Result<PreparedSequence> {
        let chat = self
            .chat
            .as_ref()
            .context("chat preparation requires CausalLmPreparer::from_chat")?;
        let context = training_context(example)?;
        let messages = context
            .get("messages")
            .and_then(serde_json::Value::as_array)
            .context("converted chat context has no messages")?;
        ensure!(
            messages.len() == example.messages.len(),
            "converted chat changed the message count"
        );
        let render = |context: &serde_json::Value, generation| {
            chat.tokenizer
                .render_training_context(context, generation, chat.enable_thinking, chat.today)
        };
        let full = render(&context, false)?;
        let mut spans = Vec::new();
        for (index, message) in example.messages.iter().enumerate() {
            if message.role != Role::Assistant || message.weight == Some(0) {
                continue;
            }
            let mut prefix_context = context.clone();
            prefix_context["messages"] = serde_json::Value::Array(messages[..index].to_vec());
            let history = render(&prefix_context, false)
                .with_context(|| format!("rendering history before assistant message {index}"))?;
            let prompt = render(&prefix_context, true)
                .with_context(|| format!("rendering generation prompt before assistant message {index}"))?;
            prefix_context["messages"] = serde_json::Value::Array(messages[..=index].to_vec());
            let completed = render(&prefix_context, false)
                .with_context(|| format!("rendering completed assistant message {index}"))?;
            ensure!(
                prompt.starts_with(&history)
                    && full.starts_with(&prompt)
                    && full.starts_with(&completed)
                    && completed.starts_with(&prompt),
                "chat template is not prefix-preserving at assistant message {index}"
            );
            spans.push(prompt.len()..completed.len());
        }
        let encoding = self.encode(&full)?;
        let ids = self.ids(&encoding)?;
        let labels = labels_for_spans(&full, &encoding, &ids, &spans)?;
        self.finish(ids, labels)
    }
    /// Plain text uses lossless per-document windows; prompt/completion and chat
    /// records use one sequence with the configured explicit truncation policy.
    pub fn prepare(&self, record: TrainingRecord) -> Result<SequenceWindows> {
        record.validate()?;
        match record {
            TrainingRecord::Text { text, .. } => self.text_windows(&text),
            TrainingRecord::PromptCompletion { prompt, completion, .. } => {
                let sequence = self.prompt_completion(&prompt, &completion)?;
                Ok(SequenceWindows::new(sequence.input_ids, sequence.labels, self.config))
            }
            TrainingRecord::Conversation(example) => {
                let sequence = self.chat(&example)?;
                Ok(SequenceWindows::new(sequence.input_ids, sequence.labels, self.config))
            }
        }
    }
    /// Move tokenization/rendering onto Rayon with two documents in flight.
    /// Prepared documents retain input order; the current document supplies up
    /// to `capacity` prefetched sequences. Reader buffers, the prepared-document
    /// queue and the current document are separate from that sequence bound.
    /// The tokenizer/template configuration is cloned once per pipeline, so this
    /// preparer can be reused for validation and later epochs. Dropping the
    /// returned dataset cancels its local producer according to the data-loader's
    /// ownership contract.
    pub fn dataset(&self, dataset: Dataset<TrainingRecord>, capacity: usize) -> Result<Dataset<PreparedSequence>> {
        self.dataset_parallel(dataset, capacity, 2)
    }
    /// Choose the maximum queued, running and completed unconsumed document
    /// preparations independently of sequence prefetch and Rayon's thread count.
    pub fn dataset_parallel(
        &self,
        dataset: Dataset<TrainingRecord>,
        capacity: usize,
        parallelism: usize,
    ) -> Result<Dataset<PreparedSequence>> {
        ensure!(capacity > 0, "dataset prefetch capacity must be nonzero");
        let preparer = self.clone();
        dataset
            .map_rayon(parallelism, move |record| preparer.prepare(record))?
            .prefetch(1)?
            .flat_map(Ok)
            .prefetch(capacity)
    }
    fn encode(&self, text: &str) -> Result<Encoding> {
        self.tokenizer.encode(text, false).map_err(|error| anyhow!("{error}"))
    }
    fn ids(&self, encoding: &Encoding) -> Result<Vec<U24>> {
        encoding
            .get_ids()
            .iter()
            .map(|&id| {
                ensure!(
                    (id as usize) < self.config.vocab_size,
                    "token ID {id} outside model vocabulary"
                );
                U24::checked(id).with_context(|| format!("token ID {id} exceeds U24 capacity"))
            })
            .collect()
    }
    fn encode_ids(&self, text: &str) -> Result<Vec<U24>> {
        self.ids(&self.encode(text)?)
    }
    fn append_eos(&self, ids: &mut Vec<U24>) {
        if let Some(eos) = self.config.eos_token_id {
            let eos = U24::new(eos);
            if ids.last() != Some(&eos) {
                ids.push(eos);
            }
        }
    }
    fn finish(&self, mut ids: Vec<U24>, mut labels: Vec<U24>) -> Result<PreparedSequence> {
        if ids.len() > self.config.max_length {
            match self.config.truncation {
                Truncation::Error => anyhow::bail!(
                    "{} tokens exceed max_length {}; choose explicit truncation or text_windows",
                    ids.len(),
                    self.config.max_length
                ),
                Truncation::Right => {
                    ids.truncate(self.config.max_length);
                    labels.truncate(self.config.max_length);
                }
                Truncation::Left => {
                    let removed = ids.len() - self.config.max_length;
                    ids.drain(..removed);
                    labels.drain(..removed);
                }
            }
        }
        PreparedSequence::new(ids, labels, &self.config)
    }
}

/// A single tokenized document with bounded, lazily allocated output windows.
/// Adjacent windows share their last/first token, never a supervised target.
#[derive(Debug)]
pub struct SequenceWindows {
    input_ids: Vec<U24>,
    labels: Vec<U24>,
    offset: usize,
    config: PreparationConfig,
}
impl SequenceWindows {
    fn new(input_ids: Vec<U24>, labels: Vec<U24>, config: PreparationConfig) -> Self {
        Self {
            input_ids,
            labels,
            offset: 0,
            config,
        }
    }
}
impl Iterator for SequenceWindows {
    type Item = Result<PreparedSequence>;
    fn next(&mut self) -> Option<Self::Item> {
        while self.offset.saturating_add(1) < self.input_ids.len() {
            let start = self.offset;
            let end = start.saturating_add(self.config.max_length).min(self.input_ids.len());
            self.offset = end - 1;
            let labels = &self.labels[start..end];
            if labels.iter().skip(1).all(|id| id.get() == U24::MAX) {
                continue;
            }
            return Some(PreparedSequence::new(
                self.input_ids[start..end].to_vec(),
                labels.to_vec(),
                &self.config,
            ));
        }
        None
    }
}
impl std::iter::FusedIterator for SequenceWindows {}

fn labels_for_spans(text: &str, encoding: &Encoding, ids: &[U24], spans: &[Range<usize>]) -> Result<Vec<U24>> {
    ensure!(
        encoding.get_offsets().len() == ids.len(),
        "tokenizer offsets do not align with IDs"
    );
    for span in spans {
        ensure!(
            span.start <= span.end && span.end <= text.len(),
            "supervision span outside rendered text"
        );
        ensure!(
            text.is_char_boundary(span.start) && text.is_char_boundary(span.end),
            "supervision span splits UTF-8"
        );
    }
    encoding
        .get_offsets()
        .iter()
        .zip(ids)
        .map(|(&(start, end), &id)| {
            ensure!(
                start <= end && end <= text.len(),
                "tokenizer offset outside rendered text"
            );
            ensure!(
                start < end,
                "zero-width tokenizer offset cannot establish a supervision boundary"
            );
            let contains = spans
                .iter()
                .any(|span| span.start < span.end && span.start <= start && end <= span.end);
            let intersects = spans
                .iter()
                .any(|span| span.start < span.end && start < span.end && span.start < end);
            ensure!(
                !intersects || contains,
                "tokenizer token crosses a supervision boundary at bytes {start}..{end}"
            );
            Ok(if contains { id } else { U24::new(U24::MAX) })
        })
        .collect()
}
