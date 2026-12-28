//! Checked, read-only GGUF v3 sources. The format feature does not add a writer.
use super::{
    ArchiveReadStats,
    MAX_HEADER,
    MetadataArray,
    MetadataValue,
    Source,
    metadata::de,
};
use crate::{
    DType,
    Device,
    Result,
    Tensor,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_runtime::fs::File;
use clumsy_tensor::bytes::from_le_bytes;
use clumsy_tensor::{
    QuantizedFormat,
    StorageFormat,
};
use std::{
    borrow::Cow,
    cell::{
        Cell,
        OnceCell,
    },
    collections::BTreeMap,
    path::Path,
    rc::Rc,
};
mod patch;

const MAX_ENTRIES: usize = 100_000;
const MAX_ARRAY: usize = 1_000_000;
const MAX_STRING: usize = 16_000_000;

#[derive(Clone, Debug, PartialEq)]
pub struct GgufTensor {
    pub ggml_type: u32,
    /// Row-major Tensor dimensions; GGUF's innermost-first dimensions are reversed.
    pub shape: Box<[usize]>,
    /// Source file owning this tensor; offsets are local to that file.
    pub shard: usize,
    pub offset: u64,
    pub length: usize,
    pub source_format: StorageFormat,
}
impl GgufTensor {
    /// Direct and streaming imports preserve the representation in the GGUF file.
    pub fn imported_format(&self) -> StorageFormat {
        self.source_format
    }
}
struct Part<'a> {
    source: Source<'a>,
    header_bytes: usize,
}
/// Inventory is bounded and does not load model weights. File opens use bounded
/// header read-ahead; individual loads copy only the selected compressed tensor.
/// The caller must keep file contents immutable while the archive is in use.
pub struct GgufArchive<'a> {
    parts: Vec<Part<'a>>,
    metadata: BTreeMap<Box<str>, MetadataValue>,
    tensors: BTreeMap<Rc<str>, GgufTensor>,
    // The logical view is requested only after any split inventories are merged.
    text_bindings: OnceCell<Rc<crate::StateAliases>>,
    header_bytes: usize,
    io_options: crate::IoOptions,
    reads: Cell<ArchiveReadStats>,
}
impl<'a> GgufArchive<'a> {
    /// GGML tensor type that this reader imports as the given physical encoding.
    /// This is a tensor-level container mapping, not a GGUF filename preset,
    /// model-family capability or a guarantee of packed execution on a device.
    /// Formats without a GGUF import mapping return `None`.
    pub fn quantization_type(format: QuantizedFormat) -> Option<u32> {
        QUANTIZED_TYPES
            .iter()
            .find_map(|&(kind, supported)| (format == supported).then_some(kind))
    }

    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self> {
        let (metadata, tensors, header_bytes) = parse(bytes, bytes.len() as u64)?;
        Ok(Self {
            parts: vec![Part {
                source: Source::borrowed(bytes),
                header_bytes,
            }],
            metadata,
            tensors,
            text_bindings: OnceCell::new(),
            header_bytes,
            io_options: crate::IoOptions::default(),
            reads: Cell::default(),
        })
    }
    pub fn metadata(&self) -> &BTreeMap<Box<str>, MetadataValue> {
        &self.metadata
    }
    /// Deserialize a flat namespace from the header; `""` selects all keys.
    /// A typed numeric field requires its exact GGUF wire type.
    pub fn deserialize_metadata<'de, T: serde::Deserialize<'de>>(
        &'de self,
        prefix: &str,
    ) -> Result<T, crate::MetadataError> {
        de::header(&self.metadata, prefix)
    }
    pub fn tensors(&self) -> &BTreeMap<Rc<str>, GgufTensor> {
        &self.tensors
    }
    pub fn tensor(&self, name: &str) -> Result<&GgufTensor> {
        self.tensors
            .get(name)
            .with_context(|| format!("GGUF tensor not found: {name}"))
    }
    pub fn header_bytes(&self) -> usize {
        self.header_bytes
    }
    pub fn shard_count(&self) -> usize {
        self.parts.len()
    }
    /// Select the portable payload reader before the first direct import.
    pub fn with_io_options(mut self, options: crate::IoOptions) -> Result<Self> {
        ensure!(
            self.reads.get().requested_bytes == 0,
            "select I/O policy before reading payload"
        );
        options.validate()?;
        self.io_options = options;
        Ok(self)
    }
    /// Direct imports only. Converting the inventory creates a fresh reader.
    pub fn stats(&self) -> ArchiveReadStats {
        ArchiveReadStats {
            header_bytes: self.header_bytes as u64,
            ..self.reads.get()
        }
    }
    /// Hand the original ranges to placement without reading tensor payloads.
    /// Dense weights retain their dtype; encoded weights keep their blocks with
    /// BF16 as their logical dtype for inference or frozen-base adapter training.
    /// Eligible Linear projections use physical blocks and packed activations.
    /// Other uses, including tied embeddings, retain the logical dtype.
    pub fn into_inference_weight_source(self) -> Result<super::SourceArchive<'a>> {
        let mut archive = super::SourceArchive::empty();
        let bindings = self.text_weight_bindings()?;
        let mut state = Vec::with_capacity(self.tensors.len());
        for (name, t) in self.tensors {
            let (dtype, encoding, physical, shape) = match t.source_format {
                StorageFormat::Dense(dtype) => (dtype, None, super::file_dtype(dtype)?, t.shape.clone()),
                StorageFormat::Encoded(format) => {
                    ensure!(
                        format.supports_decode(DType::BF16),
                        "unsupported BF16 decode for {name}"
                    );
                    (DType::BF16, Some(format), safetensors::Dtype::U8, Box::from([t.length]))
                }
            };
            archive.tensors.insert(
                name.clone(),
                super::SourceTensor {
                    dtype: physical,
                    shape,
                    shard: t.shard,
                    offset: t.offset,
                    length: t.length,
                },
            );
            state.push(crate::StateInfo {
                name,
                role: crate::Role::Parameter,
                dtype,
                encoding,
                shape: t.shape.into_vec(),
                policy: None,
                gradient_dtype: None,
                held: None,
            });
        }
        let schema = crate::checkpoint::immutable_schema(&state, &BTreeMap::new(), &BTreeMap::new())?;
        archive.metadata.source = super::MetadataSource::Gguf;
        archive.metadata.values = Rc::new(self.metadata);
        archive.metadata.bindings = bindings;
        archive.original_gguf_parts = self.parts.len();
        archive.io_options = self.io_options;
        for (index, part) in self.parts.into_iter().enumerate() {
            let length = part.source.length();
            archive.append_shard(
                part.source,
                super::SourceShard {
                    name: format!("<gguf:{index}>").into(),
                    length,
                    header_bytes: part.header_bytes as u64,
                    metadata: BTreeMap::new(),
                },
            )?;
        }
        // One schema describes the entire logical model, including all parts.
        archive.shards[0]
            .metadata
            .insert(crate::STATE_METADATA_KEY.into(), schema);
        Ok(archive)
    }
    /// Bind lazy GGUF lookups to an existing store and one execution owner.
    /// VarBuilder::new erases this backend. Opened files own their source and
    /// satisfy its 'static bound; borrowed-byte builders require 'static bytes.
    /// Existing store entries win; source misses never consume initializers.
    pub fn into_backend(self, store: crate::VarStore, device: Device) -> Result<impl crate::Backend + 'a> {
        crate::weights::Weights::gguf(self.into_inference_weight_source()?, store, device)
    }

    /// HF layer-local weight for a standard GGUF block suffix. Does not imply
    /// that any particular block has this weight or uses its values unmodified.
    pub fn text_block_role(architecture: &str, stored: &str) -> Option<&'static str> {
        let qwen_dense = matches!(architecture, "qwen3" | "qwen3vl");
        Some(match stored {
            "ffn_gate.weight" => "mlp.gate_proj.weight",
            "ffn_up.weight" => "mlp.up_proj.weight",
            "ffn_down.weight" => "mlp.down_proj.weight",
            "attn_q.weight" => "self_attn.q_proj.weight",
            "attn_k.weight" => "self_attn.k_proj.weight",
            "attn_v.weight" => "self_attn.v_proj.weight",
            "attn_output.weight" => "self_attn.o_proj.weight",
            "attn_q_norm.weight" => "self_attn.q_norm.weight",
            "attn_k_norm.weight" => "self_attn.k_norm.weight",
            "attn_norm.weight" => "input_layernorm.weight",
            "post_attention_norm.weight" if !qwen_dense => "post_attention_layernorm.weight",
            "ffn_norm.weight" if qwen_dense || architecture == "smollm3" => "post_attention_layernorm.weight",
            "attn_q.bias" if qwen_dense => "self_attn.q_proj.bias",
            "attn_k.bias" if qwen_dense => "self_attn.k_proj.bias",
            "attn_v.bias" if qwen_dense => "self_attn.v_proj.bias",
            "attn_output.bias" if qwen_dense => "self_attn.o_proj.bias",
            "attn_qkv.weight" if architecture == "qwen35" => "linear_attn.in_proj_qkv.weight",
            "attn_gate.weight" if architecture == "qwen35" => "linear_attn.in_proj_z.weight",
            "ssm_alpha.weight" if architecture == "qwen35" => "linear_attn.in_proj_a.weight",
            "ssm_beta.weight" if architecture == "qwen35" => "linear_attn.in_proj_b.weight",
            "ssm_out.weight" if architecture == "qwen35" => "linear_attn.out_proj.weight",
            "ssm_conv1d.weight" if architecture == "qwen35" => "linear_attn.conv1d.weight",
            "ssm_a" if architecture == "qwen35" => "linear_attn.A_log",
            "ssm_dt.bias" if architecture == "qwen35" => "linear_attn.dt_bias",
            "ssm_norm.weight" if architecture == "qwen35" => "linear_attn.norm.weight",
            "ffn_norm.weight" if architecture == "gemma4" => "pre_feedforward_layernorm.weight",
            "post_ffw_norm.weight" if architecture == "gemma4" => "post_feedforward_layernorm.weight",
            "inp_gate.weight" if architecture == "gemma4" => "per_layer_input_gate.weight",
            "proj.weight" if architecture == "gemma4" => "per_layer_projection.weight",
            "post_norm.weight" if architecture == "gemma4" => "post_per_layer_input_norm.weight",
            "layer_output_scale.weight" if architecture == "gemma4" => "layer_scalar",
            _ => return None,
        })
    }

    /// HF text weight requests bound to keys actually present in this inventory.
    /// Qwen3 embedding uses bare names; Qwen3-VL uses its text-tower scope.
    /// Registered text decoders accept both decoder prefixes. Ambiguous names are rejected.
    pub fn text_weight_bindings(&self) -> Result<Rc<crate::StateAliases>> {
        if let Some(bindings) = self.text_bindings.get() {
            return Ok(bindings.clone());
        }
        let mut bindings = crate::StateAliases::new();
        if let Some(MetadataValue::String(arch)) = self.metadata.get("general.architecture") {
            let arch = arch.as_ref();
            let prefixes: &[&str] = match arch {
                "qwen3" => &[""],
                "qwen3vl" => &["model.language_model."],
                "qwen35" | "gemma4" | "smollm3" => &["model.", "model.language_model."],
                _ => return Ok(self.text_bindings.get_or_init(Default::default).clone()),
            };
            let mut bind = |logical: Rc<str>, key: &Rc<str>| -> Result<()> {
                ensure!(
                    !self.tensors.contains_key(&logical),
                    "ambiguous weight {logical}: both {logical} and {key} exist"
                );
                if let Some(other) = bindings.get(&logical) {
                    anyhow::bail!("ambiguous weight {logical}: both {other} and {key} exist");
                }
                bindings.insert(logical, key.clone());
                Ok(())
            };
            for key in self.tensors.keys() {
                let local = if key.as_ref() == "token_embd.weight" {
                    Cow::Borrowed("embed_tokens.weight")
                } else if key.as_ref() == "output_norm.weight" && arch != "qwen3vl" {
                    Cow::Borrowed("norm.weight")
                } else if key.as_ref() == "output.weight" && !matches!(arch, "qwen3" | "qwen3vl") {
                    bind("lm_head.weight".into(), key)?;
                    continue;
                } else if let Some((block, role)) = key.strip_prefix("blk.").and_then(|s| s.split_once('.')) {
                    let Some(role) = Self::text_block_role(arch, role) else {
                        continue;
                    };
                    let Ok(i) = block.parse::<u32>() else { continue };
                    if i.to_string() != block {
                        continue;
                    }
                    Cow::Owned(format!("layers.{i}.{role}"))
                } else if arch == "gemma4" {
                    Cow::Borrowed(match key.as_ref() {
                        "per_layer_token_embd.weight" => "embed_tokens_per_layer.weight",
                        "per_layer_model_proj.weight" => "per_layer_model_projection.weight",
                        "per_layer_proj_norm.weight" => "per_layer_projection_norm.weight",
                        _ => continue,
                    })
                } else {
                    continue;
                };
                for prefix in prefixes {
                    bind(format!("{prefix}{local}").into(), key)?;
                }
            }
        }
        Ok(self.text_bindings.get_or_init(|| Rc::new(bindings)).clone())
    }
    /// Inspect the same weight a model request selects, without reading its bytes.
    /// Use `tensor` for raw exact-key access without interpreting aliases.
    pub fn weight_tensor(&self, name: &str) -> Result<Option<&GgufTensor>> {
        let aliases = self.text_weight_bindings()?;
        Ok(self.tensors.get(super::weight_key(name, &aliases)))
    }
    /// Dense imports retain their dtype. Quantized imports retain the source
    /// blocks and default to F32 reconstruction; use `with_dequant_dtype` to select F16/BF16.
    pub async fn load_tensor(&self, name: &str, device: &Device) -> Result<Tensor> {
        let info = self.tensor(name)?;
        let mut scratch = Vec::new();
        let bytes = self.parts[info.shard]
            .source
            .bytes(info.offset, info.length, &mut scratch, self.io_options, &self.reads)
            .await
            .with_context(|| format!("read GGUF tensor {name}"))?;
        match info.source_format {
            StorageFormat::Dense(dtype) => from_le_bytes(bytes, dtype, &info.shape, device).await,
            StorageFormat::Encoded(format) => clumsy_tensor::quantized::from_encoded_format(format, bytes, device)
                .await?
                .reshape(&info.shape),
        }
        .with_context(|| format!("import GGUF tensor {name}"))
    }
}
impl GgufArchive<'static> {
    /// Open a single-file archive. For a multipart header, pass the complete
    /// ordered set to [`Self::open_split`]; a renamed part is still only a part.
    pub async fn open(path: impl AsRef<Path>) -> Result<Self> {
        let archive = Self::open_part(path.as_ref()).await?;
        ensure!(
            !matches!(archive.metadata.get("split.count"), Some(MetadataValue::U16(2..))),
            "multipart GGUF: use GgufArchive::open_split with the complete ordered set"
        );
        Ok(archive)
    }
    async fn open_part(path: &Path) -> Result<Self> {
        Self::from_file(super::io::open(path).await.context("open GGUF")?).await
    }
    async fn from_file(file: File) -> Result<Self> {
        let (source, (metadata, tensors, header_bytes)) = read_file_header(file, parse).await?;
        Ok(Self {
            parts: vec![Part { source, header_bytes }],
            metadata,
            tensors,
            text_bindings: OnceCell::new(),
            header_bytes,
            io_options: crate::IoOptions::default(),
            reads: Cell::default(),
        })
    }

    /// Open a complete, numerically ordered split set. Each file retains its own
    /// data region and generation; only part zero supplies model/tokenizer metadata.
    /// Empty parts are valid, including a metadata-only first part.
    pub async fn open_split(paths: &[impl AsRef<Path>]) -> Result<Self> {
        let (first, rest) = paths.split_first().context("GGUF split set is empty")?;
        let count = u16::try_from(paths.len()).context("GGUF split.count exceeds UINT16")?;
        let mut archive = Self::open_part(first.as_ref()).await?;
        let expected = split_total(&archive.metadata, 0, count)?;
        ensure!(
            archive.tensors.len() <= expected,
            "GGUF set exceeds declared tensor count"
        );
        for (index, path) in rest.iter().enumerate() {
            let index = index + 1;
            let mut part = Self::open_part(path.as_ref())
                .await
                .with_context(|| format!("open GGUF part {}", path.as_ref().display()))?;
            ensure!(
                split_total(&part.metadata, index as u16, count)? == expected,
                "inconsistent GGUF split.tensors.count"
            );
            for (name, mut tensor) in part.tensors {
                tensor.shard = index;
                ensure!(!archive.tensors.contains_key(&name), "duplicate GGUF tensor {name}");
                archive.tensors.insert(name, tensor);
            }
            ensure!(
                archive.tensors.len() <= expected,
                "GGUF set exceeds declared tensor count"
            );
            archive.header_bytes = archive
                .header_bytes
                .checked_add(part.header_bytes)
                .context("GGUF header byte count overflow")?;
            archive.parts.append(&mut part.parts);
        }
        ensure!(archive.tensors.len() == expected, "incomplete GGUF tensor inventory");
        Ok(archive)
    }

    /// Check a split member's identity and return its declared set-wide tensor
    /// count and local names. File acquisition does not need a tensor decoder.
    pub async fn split_inventory(path: &Path, index: u16, count: u16) -> Result<(usize, Vec<Box<str>>)> {
        let (_, inventory) = read_header(path, |bytes, length| {
            let raw = raw_header(bytes, length)?;
            Ok((
                split_total(&raw.metadata, index, count)?,
                raw.tensors.into_keys().collect(),
            ))
        })
        .await?;
        Ok(inventory)
    }
}
fn split_total(metadata: &BTreeMap<Box<str>, MetadataValue>, index: u16, count: u16) -> Result<usize> {
    let field = |key: &str| metadata.get(key);
    ensure!(
        field("split.no") == Some(&MetadataValue::U16(index)),
        "wrong GGUF split.no"
    );
    ensure!(
        field("split.count") == Some(&MetadataValue::U16(count)),
        "wrong GGUF split.count"
    );
    let Some(MetadataValue::I32(total)) = field("split.tensors.count") else {
        anyhow::bail!("missing or invalid GGUF split.tensors.count");
    };
    Ok(usize::try_from(*total)?)
}
async fn read_header<T>(path: &Path, parse_header: impl Fn(&[u8], u64) -> Result<T>) -> Result<(Source<'static>, T)> {
    let file = super::io::open(path).await.context("open GGUF")?;
    read_file_header(file, parse_header).await
}
async fn read_file_header<T>(
    file: File,
    parse_header: impl Fn(&[u8], u64) -> Result<T>,
) -> Result<(Source<'static>, T)> {
    let stat = file.metadata().await?;
    ensure!(stat.is_file, "GGUF source is not a regular file");
    ensure!(
        stat.length <= i64::MAX as u64,
        "GGUF file exceeds supported offset range"
    );
    let limit = usize::try_from(stat.length.min(MAX_HEADER))?;
    let mut bytes = Vec::new();
    let mut wanted = limit.min(65536);
    let inventory = loop {
        let old = bytes.len();
        let mut tail = vec![0; wanted - old];
        super::io::read_exact(&file, old as u64, &mut tail, wanted - old, crate::IoOptions::default()).await?;
        bytes.extend_from_slice(&tail);
        match parse_header(&bytes, stat.length) {
            Ok(parsed) => break parsed,
            Err(error) => match error.downcast_ref::<IncompleteHeader>() {
                Some(missing) if missing.0 <= limit && bytes.len() < limit => {
                    wanted = missing.0.max(bytes.len().saturating_mul(2)).min(limit);
                }
                _ => return Err(error).context("parse GGUF header"),
            },
        }
    };
    ensure!(
        file.metadata().await? == stat,
        "GGUF source generation changed while reading header"
    );
    Ok((Source::file(file, stat), inventory))
}
#[derive(Debug)]
struct IncompleteHeader(usize);
impl std::fmt::Display for IncompleteHeader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "truncated GGUF header: need at least {} bytes", self.0)
    }
}
impl std::error::Error for IncompleteHeader {}
struct Cursor<'a> {
    bytes: &'a [u8],
    position: usize,
}
impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .position
            .checked_add(n)
            .filter(|&n| n as u64 <= MAX_HEADER)
            .context("GGUF header exceeds 100 MB bound")?;
        let bytes = self.bytes.get(self.position..end).ok_or(IncompleteHeader(end))?;
        self.position = end;
        Ok(bytes)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn count(&mut self, max: usize, what: &str) -> Result<usize> {
        let count = usize::try_from(self.u64()?).with_context(|| format!("GGUF {what} count exceeds address space"))?;
        ensure!(count <= max, "GGUF {what} count exceeds {max}");
        Ok(count)
    }
    fn string(&mut self) -> Result<Box<str>> {
        let length = self.count(MAX_STRING, "string bytes")?;
        Ok(clumsy_simd::utf8::from_utf8(self.take(length)?)
            .context("GGUF string is not UTF-8")?
            .into())
    }
    fn value(&mut self, kind: u32) -> Result<MetadataValue> {
        macro_rules! scalar {
            ($variant:ident,$ty:ty,$width:literal) => {
                MetadataValue::$variant(<$ty>::from_le_bytes(self.take($width)?.try_into()?))
            };
        }
        Ok(match kind {
            0 => scalar!(U8, u8, 1),
            1 => scalar!(I8, i8, 1),
            2 => scalar!(U16, u16, 2),
            3 => scalar!(I16, i16, 2),
            4 => scalar!(U32, u32, 4),
            5 => scalar!(I32, i32, 4),
            6 => scalar!(F32, f32, 4),
            7 => {
                let value = self.take(1)?[0];
                ensure!(value <= 1, "invalid GGUF boolean");
                MetadataValue::Bool(value != 0)
            }
            8 => MetadataValue::String(self.string()?),
            9 => MetadataValue::Array(self.array()?),
            10 => scalar!(U64, u64, 8),
            11 => scalar!(I64, i64, 8),
            12 => scalar!(F64, f64, 8),
            _ => anyhow::bail!("unsupported GGUF metadata type {kind}"),
        })
    }
    fn array(&mut self) -> Result<MetadataArray> {
        let kind = self.u32()?;
        let count = self.count(MAX_ARRAY, "array elements")?;
        macro_rules! array {
            ($variant:ident,$ty:ty,$width:literal) => {{
                let bytes = self.take(
                    count
                        .checked_mul($width)
                        .context("GGUF array byte size overflow")?,
                )?;
                MetadataArray::$variant(
                    bytes
                        .as_chunks::<$width>()
                        .0
                        .iter()
                        .map(|b| <$ty>::from_le_bytes(*b))
                        .collect(),
                )
            }};
        }
        Ok(match kind {
            0 => array!(U8, u8, 1),
            1 => array!(I8, i8, 1),
            2 => array!(U16, u16, 2),
            3 => array!(I16, i16, 2),
            4 => array!(U32, u32, 4),
            5 => array!(I32, i32, 4),
            6 => array!(F32, f32, 4),
            7 => {
                let bytes = self.take(count)?;
                ensure!(bytes.iter().all(|&b| b <= 1), "invalid GGUF boolean array");
                MetadataArray::Bool(bytes.iter().map(|&b| b != 0).collect())
            }
            8 => MetadataArray::String((0..count).map(|_| self.string()).collect::<Result<_>>()?),
            10 => array!(U64, u64, 8),
            11 => array!(I64, i64, 8),
            12 => array!(F64, f64, 8),
            9 => anyhow::bail!("nested GGUF arrays are not supported"),
            _ => anyhow::bail!("unsupported GGUF array element type {kind}"),
        })
    }
}
type Inventory = (BTreeMap<Box<str>, MetadataValue>, BTreeMap<Rc<str>, GgufTensor>, usize);
struct Descriptor {
    shape: Box<[usize]>,
    ggml_type: u32,
    offset: u64,
    length: usize,
}
struct Header {
    metadata: BTreeMap<Box<str>, MetadataValue>,
    tensors: BTreeMap<Box<str>, Descriptor>,
    data_start: usize,
}
fn raw_header(bytes: &[u8], file_length: u64) -> Result<Header> {
    let mut cursor = Cursor { bytes, position: 0 };
    ensure!(cursor.take(4)? == b"GGUF", "not a little-endian GGUF file");
    let version = cursor.u32()?;
    ensure!(
        version == 3,
        "unsupported GGUF version {version}; this reader supports little-endian v3"
    );
    let count = cursor.count(MAX_ENTRIES, "tensors")?;
    let pairs = cursor.count(MAX_ENTRIES, "metadata entries")?;
    let mut metadata = BTreeMap::new();
    for _ in 0..pairs {
        let name = cursor.string()?;
        ensure!(
            !name.is_empty() && !metadata.contains_key(&name),
            "empty or duplicate GGUF metadata key: {name}"
        );
        let kind = cursor.u32()?;
        let value = cursor.value(kind).with_context(|| format!("GGUF metadata {name}"))?;
        metadata.insert(name, value);
    }
    let alignment = match metadata.get("general.alignment") {
        None => 32,
        Some(MetadataValue::U32(value)) => *value as usize,
        _ => anyhow::bail!("GGUF general.alignment must be UINT32"),
    };
    ensure!(
        alignment.is_power_of_two() && alignment <= 1_048_576,
        "GGUF alignment must be a power of two no larger than 1 MiB"
    );
    let mut tensors = BTreeMap::new();
    for _ in 0..count {
        let name = cursor.string()?;
        ensure!(
            !name.is_empty() && !tensors.contains_key(&name),
            "empty or duplicate GGUF tensor name: {name}"
        );
        let rank = cursor.u32()? as usize;
        ensure!((1..=4).contains(&rank), "unsupported GGUF rank {rank} for {name}");
        let mut dimensions = [0usize; 4];
        for dim in &mut dimensions[..rank] {
            *dim = usize::try_from(cursor.u64()?)?;
            ensure!(*dim != 0, "zero GGUF dimension for {name}");
        }
        dimensions[..rank].reverse();
        let shape = Box::<[usize]>::from(&dimensions[..rank]);
        let ggml_type = cursor.u32()?;
        let offset = cursor.u64()?;
        let length = tensor_bytes(ggml_type, &shape).with_context(|| format!("GGUF tensor {name}"))?;
        ensure!(
            offset.is_multiple_of(alignment as u64),
            "unaligned GGUF tensor offset: {name}"
        );
        tensors.insert(
            name,
            Descriptor {
                shape,
                ggml_type,
                offset,
                length,
            },
        );
    }
    let data_start = cursor
        .position
        .checked_next_multiple_of(alignment)
        .context("GGUF data offset overflow")?;
    ensure!(data_start as u64 <= file_length, "GGUF data region is outside file");
    let mut ranges = Vec::with_capacity(tensors.len());
    for (name, info) in &mut tensors {
        info.offset = info
            .offset
            .checked_add(data_start as u64)
            .context("GGUF tensor offset overflow")?;
        let end = info
            .offset
            .checked_add(info.length as u64)
            .context("GGUF tensor end overflow")?;
        ensure!(end <= file_length, "GGUF tensor {name} extends past end of file");
        ranges.push((info.offset, end, name));
    }
    ranges.sort_unstable_by_key(|r| r.0);
    for pair in ranges.windows(2) {
        ensure!(
            pair[0].1 <= pair[1].0,
            "overlapping GGUF tensors: {} and {}",
            pair[0].2,
            pair[1].2
        );
    }
    Ok(Header {
        metadata,
        tensors,
        data_start,
    })
}
fn parse(bytes: &[u8], file_length: u64) -> Result<Inventory> {
    let Header {
        metadata,
        tensors: descriptors,
        data_start,
    } = raw_header(bytes, file_length)?;
    let mut tensors = BTreeMap::new();
    for (
        name,
        Descriptor {
            shape,
            ggml_type,
            offset,
            length,
        },
    ) in descriptors
    {
        let source_format = storage_format(ggml_type)
            .with_context(|| format!("no decoder for GGML tensor type {ggml_type} ({name})"))?;
        tensors.insert(
            Rc::from(name),
            GgufTensor {
                ggml_type,
                shape,
                shard: 0,
                offset,
                length,
                source_format,
            },
        );
    }
    Ok((metadata, tensors, data_start))
}
fn tensor_bytes(kind: u32, shape: &[usize]) -> Result<usize> {
    if let Some(format) = storage_format(kind) {
        // GGUF blocks always follow the innermost wire dimension, even if
        // the same logical shape has a native pointwise channel encoding.
        if let StorageFormat::Encoded(encoding) = format {
            ensure!(
                shape.last().is_some_and(|n| n.is_multiple_of(encoding.block_values())),
                "invalid GGUF block row geometry"
            );
        }
        return format.bytes_for_shape(shape);
    }
    // Wire layouts without a Clumsy decoder: (values per block, bytes per block).
    let (values, bytes): (usize, usize) = match kind {
        2 | 20 => (32, 18), // Q4_0, IQ4_NL
        3 => (32, 20),      // Q4_1
        6 => (32, 22),      // Q5_0
        7 => (32, 24),      // Q5_1
        9 => (32, 36),      // Q8_1
        11 => (256, 110),   // Q3_K
        13 => (256, 176),   // Q5_K
        14 => (256, 210),   // Q6_K
        15 => (256, 292),   // Q8_K
        34 => (256, 54),    // TQ1_0
        35 => (256, 66),    // TQ2_0
        39 => (32, 17),     // MXFP4
        40 => (64, 36),     // NVFP4
        41 => (128, 18),    // Q1_0
        42 => (64, 18),     // Q2_0
        43 => (1, 1),       // F8_E4M3
        _ => anyhow::bail!("unknown GGML wire layout for type {kind}"),
    };
    let (&width, rows) = shape.split_last().context("missing GGUF row width")?;
    ensure!(width.is_multiple_of(values), "invalid GGUF block row geometry");
    rows.iter()
        .try_fold(width / values, |n, &dim| n.checked_mul(dim))
        .and_then(|blocks| blocks.checked_mul(bytes))
        .filter(|&n| n <= isize::MAX as usize)
        .context("GGUF byte size overflow")
}
// Container identities belong to the reader. Both import and public discovery
// consume this mapping; recognizing a wire extent alone does not add an entry.
const QUANTIZED_TYPES: &[(u32, QuantizedFormat)] = &[
    (8, QuantizedFormat::Q8_0),
    (10, QuantizedFormat::Q2_K),
    (12, QuantizedFormat::Q4_K),
    (13, QuantizedFormat::Q5_K),
    (14, QuantizedFormat::Q6_K),
    (16, QuantizedFormat::IQ2_XXS),
    (17, QuantizedFormat::IQ2_XS),
    (18, QuantizedFormat::IQ3_XXS),
    (19, QuantizedFormat::IQ1_S),
    (21, QuantizedFormat::IQ3_S),
    (22, QuantizedFormat::IQ2_S),
    (23, QuantizedFormat::IQ4_XS),
    (29, QuantizedFormat::IQ1_M),
];

fn storage_format(kind: u32) -> Option<StorageFormat> {
    let dense = match kind {
        0 => Some(DType::F32),
        1 => Some(DType::F16),
        24 => Some(DType::I8),
        25 => Some(DType::I16),
        26 => Some(DType::I32),
        27 => Some(DType::I64),
        28 => Some(DType::F64),
        30 => Some(DType::BF16),
        _ => None,
    };
    if let Some(dtype) = dense {
        return Some(StorageFormat::Dense(dtype));
    }
    QUANTIZED_TYPES
        .iter()
        .find_map(|&(id, format)| (kind == id).then_some(StorageFormat::Encoded(format)))
}
