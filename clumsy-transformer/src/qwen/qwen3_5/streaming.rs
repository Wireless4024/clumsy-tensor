//! Qwen supplies layer order and residency; the shared loader owns preparation.
use super::{
    ARCHITECTURE,
    Config,
    KvFormat,
    Model,
};
use clumsy_nn::{
    Device,
    LoadOptions,
    PlacementProfile,
    PlacementRule,
    PlacementSelector,
    Residency,
    Result,
    SourceArchive,
    StreamingReport,
    WeightLoader,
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
        let load = crate::ModelLoadOptions {
            drafting: crate::DraftOptions {
                drafter: crate::Drafter::None,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut model = Self::declare(config, source, device, weight_budget, format, false, &load).await?;
        let loader = WeightLoader::new(model.placement.clone(), options.loading).await?;
        loader.enable_copy_stream()?;
        let (host_cache_bytes, pin_host_cache) = match options.source {
            WeightSource::Pinned { budget } => {
                anyhow::ensure!(
                    budget != 0,
                    "pinned weights need a positive host budget; select Disk explicitly for disk streaming"
                );
                (budget, true)
            }
            WeightSource::Disk => (0, false),
        };
        let profile = PlacementProfile {
            host_cache_bytes,
            pin_host_cache,
            rules: vec![PlacementRule {
                select: PlacementSelector::Kind("decoder_layer".into()),
                compute: "model".into(),
                residency: Residency::Streamed,
            }],
            ..Default::default()
        };
        let kinds = &model.config.decoder.layer_types;
        let preferred = [4, 2]
            .into_iter()
            .find(|&n| kinds.len() >= n && kinds.iter().enumerate().all(|(i, kind)| kind == &kinds[i % n]))
            .unwrap_or(1);
        let lengths = [4, 2, 1].into_iter().filter(|&n| n <= preferred).collect::<Vec<_>>();
        let groups = model.layers.iter().map(|layer| layer.group.clone()).collect::<Vec<_>>();
        let plan = model
            .placement
            .resolve_rolling(&profile, &groups, options.slots, &lengths)?;
        loader.materialize_host().await?;
        loader.materialize_resident().await?;
        model.streaming = Some(plan);
        Ok(model)
    }
    /// Resolved capacities and resident base, from the same planner as execution.
    pub fn streaming_report(&self) -> Option<&StreamingReport> {
        self.streaming.as_ref().map(|plan| &plan.report)
    }
}
