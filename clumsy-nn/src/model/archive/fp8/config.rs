//! External FP8 contracts. Storage geometry and activation policy are validated
//! together so similar checkpoint encodings cannot silently change computation.
use crate::Result;
use anyhow::{
    Context,
    ensure,
};
use serde::{
    Deserialize,
    Serialize,
};
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct HfFp8Config(Config);

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
enum Config {
    FineGrained(FineGrained),
    MxFp8(MxFp8),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FineGrained {
    quant_method: String,
    activation_scheme: String,
    #[serde(default = "FineGrained::default_weight_block_size")]
    weight_block_size: Option<[usize; 2]>,
    #[serde(default = "FineGrained::default_scale_fmt")]
    scale_fmt: String,
    #[serde(default)]
    dequantize: bool,
    #[serde(default)]
    modules_to_not_convert: Option<Vec<String>>,
    #[serde(default)]
    modules_to_convert: Option<Vec<String>>,
}
impl FineGrained {
    fn default_weight_block_size() -> Option<[usize; 2]> {
        Some([128, 128])
    }
    fn default_scale_fmt() -> String {
        "float".to_owned()
    }
    fn validate(&self) -> Result<()> {
        ensure!(self.quant_method == "fp8", "unsupported HF quantization method");
        ensure!(
            self.activation_scheme == "dynamic",
            "HF FP8 requires dynamic activation scaling"
        );
        ensure!(
            matches!(self.weight_block_size, None | Some([128, 128])),
            "HF FP8 requires tensorwide or 128x128 weight scaling"
        );
        ensure!(
            matches!(self.scale_fmt.as_str(), "float" | "ue8m0"),
            "HF FP8 requires float or ue8m0 weight scales"
        );
        ensure!(
            self.weight_block_size.is_some() || self.scale_fmt == "float",
            "HF tensorwide FP8 requires float weight scales"
        );
        ensure!(
            self.modules_to_convert.as_ref().is_none_or(Vec::is_empty),
            "additional HF FP8 module conversion is unsupported"
        );
        ensure!(!self.dequantize, "dense HF FP8 import is not selected");
        Ok(())
    }
}

/// Only compressed-tensors' MXFP8A16 storage contract is represented here.
/// Producer observers describe calibration; they do not alter scale decoding.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct MxFp8 {
    quant_method: String,
    format: String,
    quantization_status: String,
    config_groups: BTreeMap<String, MxGroup>,
    #[serde(default)]
    ignore: Option<Vec<String>>,
    #[serde(default)]
    kv_cache_scheme: Option<Value>,
    #[serde(default)]
    global_compression_ratio: Option<Value>,
    #[serde(default)]
    moe_sparsity_config: Option<Value>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct MxGroup {
    targets: Vec<String>,
    weights: MxWeights,
    #[serde(default)]
    format: Option<String>,
    #[serde(default)]
    input_activations: Option<Value>,
    #[serde(default)]
    output_activations: Option<Value>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct MxWeights {
    num_bits: usize,
    #[serde(rename = "type")]
    kind: String,
    strategy: String,
    group_size: usize,
    symmetric: bool,
    dynamic: bool,
    #[serde(default)]
    scale_dtype: Option<String>,
    #[serde(default)]
    zp_dtype: Option<String>,
    #[serde(default)]
    actorder: Option<Value>,
    #[serde(default)]
    block_structure: Option<Value>,
    #[serde(default)]
    observer: Option<String>,
    #[serde(default)]
    observer_kwargs: BTreeMap<String, Value>,
}

fn validate_selector(name: &str) -> Result<()> {
    ensure!(
        !name.is_empty()
            && name.split('.').all(|part| !part.is_empty())
            && name
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.')),
        "MXFP8 selectors must be exact module names or Linear: {name}"
    );
    Ok(())
}

impl MxFp8 {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.quant_method == "compressed-tensors",
            "unsupported HF quantization method"
        );
        ensure!(
            self.format == "mxfp8-quantized",
            "unsupported compressed-tensors format"
        );
        ensure!(
            self.quantization_status == "compressed",
            "MXFP8 requires a compressed checkpoint"
        );
        ensure!(
            self.kv_cache_scheme.is_none() && self.moe_sparsity_config.is_none(),
            "MXFP8 KV-cache quantization and expert sparsity are unsupported"
        );
        ensure!(!self.config_groups.is_empty(), "MXFP8 requires quantization groups");
        for group in self.config_groups.values() {
            ensure!(
                group.format.as_deref().is_none_or(|format| format == "mxfp8-quantized"),
                "mixed MXFP8 compression formats are unsupported"
            );
            ensure!(
                group.input_activations.is_none() && group.output_activations.is_none(),
                "MXFP8 requires unquantized input and output activations"
            );
            ensure!(!group.targets.is_empty(), "MXFP8 requires target modules");
            for target in &group.targets {
                validate_selector(target)?;
            }
            let weights = &group.weights;
            ensure!(
                weights.num_bits == 8
                    && weights.kind == "float"
                    && weights.strategy == "group"
                    && weights.group_size == 32
                    && weights.symmetric
                    && !weights.dynamic,
                "MXFP8 requires symmetric static float8 weights in groups of 32"
            );
            ensure!(
                weights
                    .scale_dtype
                    .as_deref()
                    .is_none_or(|dtype| dtype == "torch.uint8")
                    && weights.zp_dtype.as_deref().is_none_or(|dtype| dtype == "torch.uint8"),
                "MXFP8 requires uint8 exponent scales"
            );
            ensure!(
                weights
                    .actorder
                    .as_ref()
                    .is_none_or(|value| *value == Value::Bool(false))
                    && weights.block_structure.is_none(),
                "MXFP8 activation ordering and block transforms are unsupported"
            );
        }
        for name in self.ignore.iter().flatten() {
            validate_selector(name)?;
        }
        Ok(())
    }
}

impl HfFp8Config {
    pub fn from_model_json(json: &Value) -> Result<Option<Self>> {
        let Some(value) = json.get("quantization_config").filter(|v| !v.is_null()) else {
            return Ok(None);
        };
        // Dispatch explicitly to retain useful schema diagnostics. The public
        // serialized representation remains the original quantization object.
        let config = if value["quant_method"] == "compressed-tensors" {
            Self(Config::MxFp8(
                serde_json::from_value(value.clone()).context("parse compressed-tensors MXFP8 configuration")?,
            ))
        } else {
            Self(Config::FineGrained(
                serde_json::from_value(value.clone()).context("parse HF fine-grained FP8 configuration")?,
            ))
        };
        config.validate()?;
        Ok(Some(config))
    }
    pub(super) fn validate(&self) -> Result<()> {
        match &self.0 {
            Config::FineGrained(config) => config.validate(),
            Config::MxFp8(config) => config.validate(),
        }
    }
    pub(crate) fn is_tensorwide(&self) -> bool {
        matches!(&self.0, Config::FineGrained(config) if config.weight_block_size.is_none())
    }
    pub(crate) fn is_mxfp8(&self) -> bool {
        matches!(&self.0, Config::MxFp8(_))
    }
    /// Numeric scale encoding used while materializing native storage. In the
    /// MX contract the external safetensors dtype is U8, containing E8M0 bits.
    pub(crate) fn scale_dtype(&self) -> crate::DType {
        match &self.0 {
            Config::FineGrained(config) if config.scale_fmt == "float" => crate::DType::F32,
            _ => crate::DType::F8E8M0FNU,
        }
    }
    pub(super) fn scale_file_dtype(&self) -> Result<safetensors::Dtype> {
        if self.is_mxfp8() {
            Ok(safetensors::Dtype::U8)
        } else {
            crate::checkpoint::file_dtype(self.scale_dtype())
        }
    }
    pub(super) fn scale_suffix(&self) -> &'static str {
        if self.is_mxfp8() {
            ".weight_scale"
        } else {
            ".weight_scale_inv"
        }
    }
    pub(crate) fn excludes(&self, module: &str) -> bool {
        match &self.0 {
            Config::FineGrained(config) => config.modules_to_not_convert.as_ref().is_some_and(|names| {
                names
                    .iter()
                    .any(|name| module == name || module.strip_prefix(name).is_some_and(|rest| rest.starts_with('.')))
            }),
            Config::MxFp8(config) => config
                .ignore
                .iter()
                .flatten()
                .any(|name| name == module || name == "Linear"),
        }
    }
    pub(super) fn targets(&self, module: &str) -> bool {
        match &self.0 {
            Config::FineGrained(_) => true,
            Config::MxFp8(config) => config
                .config_groups
                .values()
                .any(|group| group.targets.iter().any(|name| name == module || name == "Linear")),
        }
    }
}
