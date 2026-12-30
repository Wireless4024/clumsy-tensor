//! Bounded loading observations shared with Hub callbacks as owned metadata.
use serde::Serialize;
use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        Mutex,
    },
};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AssetState {
    #[default]
    Loading,
    Downloading,
    Ready,
    Absent,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightState {
    Pending,
    Loading,
    Ready,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct AssetProgress {
    pub name: String,
    pub state: AssetState,
    pub completed_bytes: u64,
    pub total_bytes: Option<u64>,
}
#[derive(Clone, Debug, Serialize)]
pub struct WeightProgress {
    pub name: String,
    pub device: String,
    pub bytes: u64,
    pub state: WeightState,
    pub members: Vec<String>,
}
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LoadStage {
    #[default]
    #[serde(rename = "")]
    Pending,
    Resolving,
    ResolvingAdapter,
    OpeningAssets,
    Downloading,
    CheckingMemory,
    LoadingWeights,
    ReadingAdapter,
    AllocatingCache,
    Ready,
    Failed,
    Embedding,
    AudioFrontend,
    AudioEncoder,
    AudioPrefill,
    AudioDecoder,
    TtsSpeaker,
    TtsGeneration,
    TtsWaveform,
    TtsStreaming,
    Completed,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct LoadStatus {
    pub stage: LoadStage,
    pub revision: Option<String>,
    pub assets: Vec<AssetProgress>,
    pub current_group: Option<String>,
    pub completed_groups: usize,
    pub total_groups: usize,
    pub weights: Vec<WeightProgress>,
    pub allocated_weight_bytes: BTreeMap<Box<str>, u64>,
    /// Detached declarations and the latest pre-payload admission snapshot.
    pub resource_bundle: Option<clumsy_nn::resource::Bundle>,
    pub memory_admission: Option<clumsy_nn::resource::Report>,
    pub error: Option<String>,
}
/// Shared only with metadata callbacks; never contains a Device, Placement or Tensor.
#[derive(Clone, Debug, Default)]
pub struct LoadProgress(Arc<Mutex<LoadStatus>>);
impl LoadProgress {
    pub(crate) fn clear_memory(&self) {
        let mut status = self.0.lock().unwrap_or_else(|e| e.into_inner());
        // A component may start inside a larger operation with its own active stage.
        if status.stage == LoadStage::Ready {
            status.stage = LoadStage::Pending;
        }
        status.resource_bundle = None;
        status.memory_admission = None;
        status.allocated_weight_bytes.clear();
        status.weights.clear();
        status.completed_groups = 0;
        status.total_groups = 0;
        status.current_group = None;
    }
    pub(crate) fn memory(&self, bundle: clumsy_nn::resource::Bundle, report: clumsy_nn::resource::Report) {
        let mut status = self.0.lock().unwrap_or_else(|e| e.into_inner());
        status.stage = LoadStage::CheckingMemory;
        status.resource_bundle = Some(bundle);
        status.memory_admission = Some(report);
    }
    /// Read the stage without cloning asset, placement or admission details.
    pub fn current_stage(&self) -> LoadStage {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).stage
    }
    pub fn snapshot(&self) -> LoadStatus {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
    pub fn stage(&self, stage: LoadStage) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).stage = stage;
    }
    pub fn failed(&self, error: String) {
        let mut status = self.0.lock().unwrap_or_else(|e| e.into_inner());
        status.stage = LoadStage::Failed;
        status.error = Some(error);
    }
    pub fn current_revision(&self) -> Option<String> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).revision.clone()
    }
    /// Record the immutable revision selected by an acquisition owner.
    pub fn revision(&self, revision: Option<&str>) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).revision = revision.map(str::to_owned);
    }
    /// Register a required asset or mark its acquisition complete.
    pub fn asset(&self, name: &str, ready: bool) {
        let mut status = self.0.lock().unwrap_or_else(|e| e.into_inner());
        status.stage = LoadStage::OpeningAssets;
        let state = if ready { AssetState::Ready } else { AssetState::Loading };
        if let Some(asset) = status.assets.iter_mut().find(|a| a.name == name) {
            asset.state = state;
            if ready && let Some(total) = asset.total_bytes {
                asset.completed_bytes = total;
            }
        } else {
            status.assets.push(AssetProgress {
                name: name.into(),
                state,
                ..Default::default()
            });
        }
    }
    pub(crate) fn asset_missing(&self, name: &str) {
        let mut status = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(asset) = status.assets.iter_mut().find(|a| a.name == name) {
            asset.state = AssetState::Absent;
        }
    }
    #[cfg(feature = "hf-hub")]
    /// Publish coalesced transfer bytes without blocking a progress callback.
    pub fn download(&self, name: &str, completed: u64, total: u64) {
        // Progress is coalesced. A contended snapshot must never block a Hub callback.
        if let Ok(mut status) = self.0.try_lock() {
            if status.stage == LoadStage::Failed {
                return;
            }
            if let Some(asset) = status.assets.iter_mut().find(|a| a.name == name) {
                if asset.state == AssetState::Ready {
                    return;
                }
                asset.state = AssetState::Downloading;
                asset.completed_bytes = completed;
                asset.total_bytes = Some(total);
                if matches!(status.stage, LoadStage::OpeningAssets | LoadStage::Resolving) {
                    status.stage = LoadStage::Downloading;
                }
            }
        }
    }
    pub(crate) fn placement(&self, report: &clumsy_nn::ResolvedPlacement) {
        let mut status = self.0.lock().unwrap_or_else(|e| e.into_inner());
        status.stage = LoadStage::LoadingWeights;
        status.weights = report
            .groups
            .iter()
            .map(|g| WeightProgress {
                name: g.id.to_string(),
                device: g.compute.to_string(),
                bytes: g.weight_bytes,
                state: WeightState::Pending,
                members: g.members.iter().map(ToString::to_string).collect(),
            })
            .collect();
    }
    pub(crate) fn group(
        &self,
        name: &str,
        ready: bool,
        completed: usize,
        total: usize,
        placement: &clumsy_nn::Placement,
    ) {
        let bytes = placement.stats().ok().map(|stats| stats.resident_weight_bytes);
        let mut status = self.0.lock().unwrap_or_else(|e| e.into_inner());
        status.current_group = Some(name.into());
        status.completed_groups = completed;
        status.total_groups = total;
        if let Some(group) = status.weights.iter_mut().find(|g| g.name == name) {
            group.state = if ready {
                WeightState::Ready
            } else {
                WeightState::Loading
            };
        }
        if let Some(bytes) = bytes {
            status.allocated_weight_bytes = bytes;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_asset_has_a_wire_state() {
        assert_eq!(serde_json::json!(AssetProgress::default())["state"], "loading");
    }

    #[test]
    fn progress_states_keep_their_wire_names() {
        use serde_json::json;
        assert_eq!(json!(LoadStage::default()), "");
        assert_eq!(json!(LoadStage::LoadingWeights), "loading_weights");
        assert_eq!(json!(LoadStage::TtsGeneration), "tts_generation");
        assert_eq!(
            json!([
                AssetState::Loading,
                AssetState::Downloading,
                AssetState::Ready,
                AssetState::Absent
            ]),
            json!(["loading", "downloading", "ready", "absent"])
        );
        assert_eq!(
            json!([WeightState::Pending, WeightState::Loading, WeightState::Ready]),
            json!(["pending", "loading", "ready"])
        );
    }

    #[cfg(feature = "hf-hub")]
    #[test]
    fn completed_assets_do_not_regress_on_late_progress() {
        let progress = LoadProgress::default();
        progress.asset("weights", false);
        progress.download("weights", 50, 100);
        progress.asset("weights", true);
        progress.stage(LoadStage::Ready);
        progress.download("weights", 75, 100);
        let status = progress.snapshot();
        assert_eq!(status.stage, LoadStage::Ready);
        assert_eq!(status.assets[0].state, AssetState::Ready);
        assert_eq!(status.assets[0].completed_bytes, 100);
    }
}
