//! Initial text-prefill row contracts owned by the concrete SmolLM3 model.
use super::{
    Mlp,
    Model,
};
use crate::{
    Logits,
    decoder::{
        TokenWorkload,
        workload::{
            WorkloadRole,
            WorkloadRoute,
        },
    },
};
use clumsy_nn::{
    ModuleImpl,
    Result,
    tuning::{
        PackedRowBinding,
        ProfileContext,
        WorkloadPartition,
        WorkloadProfile,
    },
};

pub(super) fn eligible(workload: &TokenWorkload<'_>) -> Option<u64> {
    let mut lanes = workload.lanes();
    let lane = lanes.next()?;
    (lanes.next().is_none()
        && workload.route == WorkloadRoute::Append
        && workload.logits == Logits::Last
        && lane.shape.role == WorkloadRole::Supplied
        && lane.shape.context_tokens == 0
        && !lane.conditioned
        && lane.shape.new_tokens > 1)
        .then_some(u64::from(lane.shape.new_tokens))
}

pub(super) fn profile(model: &Model<Mlp>, context: &ProfileContext) -> Result<Option<WorkloadProfile>> {
    if model.config.decoder.max_position_embeddings < 2 {
        return Ok(None);
    }
    let mut rows = Vec::with_capacity(model.layers.len() * 7);
    for layer in &model.layers {
        for projection in layer.attention.projections() {
            if let Some(context) = projection.tuning_context() {
                rows.push(PackedRowBinding {
                    site: context.site(),
                    scale: 1,
                });
            }
        }
        if let Some(context) = layer.mlp.tuning_context() {
            // The concrete Mlp owns these three row-preserving projections.
            // Resolve their retained construction sites once, never in dispatch.
            for name in crate::gated_mlp::PROJECTIONS {
                rows.push(PackedRowBinding {
                    site: context.child(name).site(),
                    scale: 1,
                });
            }
        }
    }
    // HostInput validates one initial text lane and embedding selects one row
    // per token. Norms preserve [Q,H]; attention restores its input row count;
    // the concrete MLP and residual preserve it. Thus all seven projections
    // have M=Q. The Last-logits gather makes the LM head M=1, so it is unbound.
    // This is an owner declaration, not a full-transformer capture or an
    // equality inferred from sampled sizes. Packed selection still verifies
    // actual M, rank, layout, encoding and current resource preparation.
    context
        .workload(
            "tokens",
            2..=model.config.decoder.max_position_embeddings as u64,
            WorkloadPartition {
                phase: "prefill".into(),
                context: vec![
                    ("owner".into(), "smollm3.initial_text".into()),
                    ("batch".into(), "1".into()),
                    ("kv_context".into(), "[0]".into()),
                    ("route".into(), "supplied".into()),
                    ("logits".into(), "last".into()),
                ],
            },
            &rows,
        )
        .map(Some)
}
