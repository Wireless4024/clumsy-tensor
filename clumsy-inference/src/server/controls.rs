//! Flat, strict wire schemas project here rather than using serde flatten,
//! which does not support deny_unknown_fields.
use super::*;

#[derive(Default)]
pub(super) struct Controls {
    pub max_output_tokens: Option<u32>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub seed: Option<u64>,
    pub reasoning: Option<reasoning::Request>,
    pub reasoning_effort: Option<reasoning::Effort>,
    pub thinking_budget: Option<u32>,
    pub answer_reserve_tokens: Option<u32>,
    pub tools: Vec<tools::Selection>,
    pub max_tool_calls: Option<u32>,
    pub tool_residency: residency::Policy,
    pub tool_choice: Option<tools::client::Choice>,
    pub parallel_tool_calls: Option<bool>,
}

pub(super) enum Target {
    Stateless,
    Session { default_limit: u32, compact: bool },
}

pub(super) struct Resolved {
    pub limit: u32,
    pub policy: tools::Policy,
    pub tool_prompt: bool,
    pub reasoning: Option<reasoning::State>,
    pub sampling: SamplingOptions,
}

// Model defaults are available only after residency admission. Resolve the
// other controls first so invalid stateless requests don't load a model.
pub(super) struct SamplingOptions {
    temperature: Option<f64>,
    top_p: Option<f64>,
    seed: Option<u64>,
}
impl SamplingOptions {
    pub fn resolve(self, ready: &Ready) -> Result<Sampling, ApiError> {
        Sampling::new(
            self.temperature.unwrap_or(ready.sampling.temperature()),
            self.top_p.unwrap_or(ready.sampling.top_p()),
            self.seed,
        )
        .map_err(|e| ApiError::invalid(e.parameter, e.to_string()))
    }
}

pub(super) fn output_limit(limit: u32) -> Result<u32, ApiError> {
    if limit < 16 {
        return Err(ApiError::invalid(
            "max_output_tokens",
            "max_output_tokens must be at least 16",
        ));
    }
    Ok(limit)
}

impl Controls {
    pub fn merge(&mut self, options: extensions::TextOptions) -> Result<(), ApiError> {
        extensions::merge("seed", &mut self.seed, options.seed)?;
        extensions::merge("thinking_budget", &mut self.thinking_budget, options.thinking_budget)?;
        extensions::merge(
            "answer_reserve_tokens",
            &mut self.answer_reserve_tokens,
            options.answer_reserve_tokens,
        )
    }

    pub fn resolve(self, target: Target, tool_history: bool) -> Result<Resolved, ApiError> {
        let limit = output_limit(self.max_output_tokens.unwrap_or(match target {
            Target::Stateless => DEFAULT_MAX_OUTPUT_TOKENS,
            Target::Session { default_limit, .. } => default_limit,
        }))?;
        let mut reasoning = reasoning::State::resolve(
            self.reasoning_effort,
            self.reasoning.as_ref(),
            self.thinking_budget,
            self.answer_reserve_tokens,
            limit,
        )?;
        if let Target::Session { compact, .. } = target {
            if compact && reasoning.is_some() {
                return Err(ApiError::invalid(
                    "reasoning",
                    "compaction uses its own nonthinking summarization policy",
                ));
            }
            if self
                .tools
                .iter()
                .any(|tool| matches!(tool, tools::Selection::Function(_)))
            {
                return Err(ApiError::invalid(
                    "tools",
                    "client functions require stateless Responses or Chat Completions with returned function results",
                ));
            }
        }
        let policy = tools::Policy::new(
            self.tools,
            self.max_tool_calls,
            self.tool_residency,
            self.tool_choice,
            self.parallel_tool_calls,
        )?;
        let tool_prompt = policy.enabled() || tool_history;
        if let Some(state) = &mut reasoning {
            state.tool_boundary = tool_prompt;
        }
        Ok(Resolved {
            limit,
            policy,
            tool_prompt,
            reasoning,
            sampling: SamplingOptions {
                temperature: self.temperature,
                top_p: self.top_p,
                seed: self.seed,
            },
        })
    }
}
