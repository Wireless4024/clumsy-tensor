//! Qwen supplies layer order and residency; the shared loader owns preparation.
use super::{
    ARCHITECTURE,
    Config,
    KvFormat,
    LayerKind,
    Model,
    TextLoad,
};
use clumsy_nn::{
    Device,
    LoadOptions,
    Result,
    SourceArchive,
    StreamingReport,
};
use std::path::Path;

/// New inference streaming retains compact pinned weights unless disk is explicit.
/// The pinned budget is checked before payload reads; failure never falls back.
pub use crate::model::WeightSource;
#[derive(Clone, Copy, Debug)]
pub struct RollingOptions {
    /// Reusable GPU slots, not transfer-staging slots. At least two are needed.
    pub slots: usize,
    pub source: WeightSource,
    pub loading: LoadOptions,
    /// Only full-attention history. `None` uses the same inference policy as resident loading.
    pub kv_format: Option<KvFormat>,
}
impl RollingOptions {
    /// Four GPU slots and two bounded 8-MiB transfer slots. Pinned mode does not
    /// allocate the transfer slots. The caller supplies its host memory allowance.
    pub fn new(host_budget: u64) -> Self {
        Self {
            slots: 4,
            source: WeightSource::Pinned { budget: host_budget },
            kv_format: None,
            loading: LoadOptions {
                slot_bytes: 8 << 20,
                ..Default::default()
            },
        }
    }
}
// A 3:1 DeltaNet/attention cycle must not become a three-layer window
// just because three happen to fit. Fall back by halves to a single layer.
pub(super) fn window_lengths(kinds: &[LayerKind]) -> &'static [usize] {
    let repeats = |n: usize| kinds.len() >= n && kinds.iter().enumerate().all(|(i, kind)| kind == &kinds[i % n]);
    if repeats(4) {
        &[4, 2, 1]
    } else if repeats(2) {
        &[2, 1]
    } else {
        &[1]
    }
}

impl Model {
    /// Keep non-layer weights resident and roll consecutive whole decoder layers.
    /// The caller owns the file runtime; no executor is created by the model.
    /// Weight budgets exclude activations, KV/recurrent state and runtime overhead.
    pub async fn load_rolling(
        path: impl AsRef<Path>,
        device: Device,
        weight_budget: u64,
        options: RollingOptions,
    ) -> Result<Self> {
        let (config, weights) = crate::open_archive::<Config>(path).await?;
        Self::from_archive_rolling(config, weights, device, weight_budget, options).await
    }
    pub async fn from_archive_rolling(
        config: Config,
        source: SourceArchive<'_>,
        device: Device,
        weight_budget: u64,
        options: RollingOptions,
    ) -> Result<Self> {
        let format = ARCHITECTURE
            .capabilities
            .resolve_kv_format(options.kv_format, clumsy_nn::LoadMode::Inference)?;
        TextLoad::rolling::<Self>(
            config,
            source,
            device,
            format,
            crate::WeightStreaming {
                budget_bytes: weight_budget,
                slots: options.slots,
                source: options.source,
            },
            options.loading,
        )
        .await
    }
    /// Resolved capacities and resident base, from the same planner as execution.
    pub fn streaming_report(&self) -> Option<&StreamingReport> {
        self.streaming.as_ref().map(|plan| &plan.report)
    }
}

#[test]
fn rolling_windows_follow_the_mixer_period() {
    use LayerKind::{
        FullAttention as F,
        LinearAttention as L,
    };
    assert_eq!(window_lengths(&[L, L, L, F, L, L, L, F]), [4, 2, 1]);
    assert_eq!(window_lengths(&[L, F]), [2, 1]);
    assert_eq!(window_lengths(&[L, L, F, L, L, F]), [1]);
}
