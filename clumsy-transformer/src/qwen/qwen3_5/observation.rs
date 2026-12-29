/// Cached tensors reported by [`ForwardPoint::State`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatePoint {
    Conv,
    Recurrent,
    Keys,
    Values,
}

/// A Qwen3.5 decoder observation. Indices are zero-based decoder layers.
/// Format the point to obtain its reference trace name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForwardPoint {
    Embedding,
    Positions,
    InputNorm(usize),
    AttentionOutput(usize),
    DeltaQkv(usize),
    DeltaZ(usize),
    DeltaB(usize),
    DeltaA(usize),
    Query(usize),
    Key(usize),
    Value(usize),
    Decay(usize),
    Beta(usize),
    DeltaCore(usize),
    DeltaNorm(usize),
    DeltaOutput(usize),
    PostAttentionNorm(usize),
    MlpOutput(usize),
    State(usize, StatePoint),
    LayerOutput(usize),
    FinalNorm,
    Logits,
}

impl std::fmt::Display for ForwardPoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Embedding => f.write_str("embedding"),
            Self::Positions => f.write_str("positions"),
            Self::InputNorm(i) => write!(f, "model.layers.{i}.input_layernorm.output"),
            Self::AttentionOutput(i) => write!(f, "model.layers.{i}.self_attn.o_proj.output"),
            Self::DeltaQkv(i) => write!(f, "model.layers.{i}.linear_attn.in_proj_qkv.output"),
            Self::DeltaZ(i) => write!(f, "model.layers.{i}.linear_attn.in_proj_z.output"),
            Self::DeltaB(i) => write!(f, "model.layers.{i}.linear_attn.in_proj_b.output"),
            Self::DeltaA(i) => write!(f, "model.layers.{i}.linear_attn.in_proj_a.output"),
            Self::Query(i) => write!(f, "delta.{i}.query"),
            Self::Key(i) => write!(f, "delta.{i}.key"),
            Self::Value(i) => write!(f, "delta.{i}.value"),
            Self::Decay(i) => write!(f, "delta.{i}.g"),
            Self::Beta(i) => write!(f, "delta.{i}.beta"),
            Self::DeltaCore(i) => write!(f, "delta.{i}.output"),
            Self::DeltaNorm(i) => write!(f, "model.layers.{i}.linear_attn.norm.output"),
            Self::DeltaOutput(i) => write!(f, "model.layers.{i}.linear_attn.out_proj.output"),
            Self::PostAttentionNorm(i) => write!(f, "model.layers.{i}.post_attention_layernorm.output"),
            Self::MlpOutput(i) => write!(f, "model.layers.{i}.mlp.down_proj.output"),
            Self::State(i, StatePoint::Conv) => write!(f, "state.{i}.conv_states.0"),
            Self::State(i, StatePoint::Recurrent) => write!(f, "state.{i}.recurrent_states.0"),
            Self::State(i, StatePoint::Keys) => write!(f, "state.{i}.keys"),
            Self::State(i, StatePoint::Values) => write!(f, "state.{i}.values"),
            Self::LayerOutput(i) => write!(f, "model.layers.{i}.output"),
            Self::FinalNorm => f.write_str("model.norm.output"),
            Self::Logits => f.write_str("lm_head.output"),
        }
    }
}
