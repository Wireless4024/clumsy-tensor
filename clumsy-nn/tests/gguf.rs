#![cfg(feature = "ggml")]
use clumsy_nn::{
    DType,
    Device,
    ExportOptions,
    GgufArchive,
    Init,
    MetadataArray,
    MetadataValue,
    Module,
    Placement,
    PlacementOwner,
    PlacementProfile,
    Residency,
    Result,
    SourceArchive,
    Tensor,
    TensorMut,
    VarBuilder,
    VarStore,
};
use clumsy_tensor::{
    QuantizedFormat,
    StorageFormat,
};
use std::{
    collections::BTreeMap,
    path::PathBuf,
};

fn string(bytes: &mut Vec<u8>, value: &str) {
    bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
    bytes.extend_from_slice(value.as_bytes());
}
type Entry<'a> = (&'a str, Vec<usize>, u32, Vec<u8>);
fn file(entries: &[Entry<'_>]) -> (Vec<u8>, Vec<usize>) {
    file_with_split(entries, None)
}
fn file_with_split(entries: &[Entry<'_>], split: Option<(u16, u16, i32)>) -> (Vec<u8>, Vec<usize>) {
    file_with_arch(entries, split, "test")
}
fn file_with_arch(entries: &[Entry<'_>], split: Option<(u16, u16, i32)>, architecture: &str) -> (Vec<u8>, Vec<usize>) {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    let metadata = split.is_none_or(|(index, _, _)| index == 0);
    bytes.extend_from_slice(&(u64::from(metadata) + if split.is_some() { 3 } else { 0 }).to_le_bytes());
    if metadata {
        string(&mut bytes, "general.architecture");
        bytes.extend_from_slice(&8u32.to_le_bytes());
        string(&mut bytes, architecture);
    }
    if let Some((index, count, total)) = split {
        for (key, value) in [("split.no", index), ("split.count", count)] {
            string(&mut bytes, key);
            bytes.extend_from_slice(&2u32.to_le_bytes());
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        string(&mut bytes, "split.tensors.count");
        bytes.extend_from_slice(&5u32.to_le_bytes());
        bytes.extend_from_slice(&total.to_le_bytes());
    }
    let mut offset = 0usize;
    let mut positions = Vec::new();
    for (name, shape, kind, payload) in entries {
        string(&mut bytes, name);
        bytes.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        for &dim in shape.iter().rev() {
            bytes.extend_from_slice(&(dim as u64).to_le_bytes());
        }
        bytes.extend_from_slice(&kind.to_le_bytes());
        positions.push(bytes.len());
        bytes.extend_from_slice(&(offset as u64).to_le_bytes());
        offset = (offset + payload.len()).next_multiple_of(32);
    }
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    for (_, _, _, payload) in entries {
        bytes.extend_from_slice(payload);
        bytes.resize(bytes.len().next_multiple_of(32), 0);
    }
    (bytes, positions)
}
const Q8_WEIGHT: f32 = 127. * 0.5;
#[test]
fn typed_header_keeps_integer_widths_and_flat_names_after_binding() -> Result<()> {
    use clumsy_nn::MetadataError;
    #[derive(serde::Deserialize)]
    struct Count<T> {
        #[serde(alias = "attention.head_count")]
        heads: T,
    }
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    bytes.extend(1u64.to_le_bytes());
    string(&mut bytes, "tiny.attention.head_count");
    bytes.extend(2u32.to_le_bytes()); // UINT16, even though 7 fits UINT32.
    bytes.extend(7u16.to_le_bytes());
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    let archive = GgufArchive::from_bytes(&bytes)?;
    assert_eq!(archive.deserialize_metadata::<Count<u16>>("tiny")?.heads, 7);
    let mut source = archive.into_inference_weight_source()?;
    assert_eq!(source.deserialize_metadata::<Count<u16>>("tiny")?.heads, 7);
    for error in [
        source.deserialize_metadata::<Count<u32>>("tiny").err().unwrap(),
        source.deserialize_metadata::<Count<Option<u32>>>("tiny").err().unwrap(),
    ] {
        assert!(matches!(error, MetadataError::Invalid { .. }));
        assert!(error.to_string().contains("tiny.attention.head_count"));
        assert!(error.to_string().contains("UINT32"));
    }
    assert!(matches!(
        source.attach_metadata("tiny", serde_json::json!({})),
        Err(MetadataError::Conflict { .. })
    ));
    source.attach_metadata("example", serde_json::json!({"heads":7}))?;
    assert_eq!(
        source
            .fork()
            .into_owned()
            .deserialize_metadata::<Count<u32>>("example")?
            .heads,
        7
    );
    Ok(())
}
fn q8() -> Vec<u8> {
    let mut bytes = 0x3800u16.to_le_bytes().to_vec();
    bytes.extend_from_slice(&[127; 32]);
    bytes
}

#[test]
fn quantization_catalog_matches_imported_tensor_types() -> Result<()> {
    let mut ids = std::collections::BTreeSet::new();
    for descriptor in QuantizedFormat::ALL {
        let Some(format) = descriptor.fixed_format() else {
            continue;
        };
        let Some(kind) = GgufArchive::quantization_type(format) else {
            continue;
        };
        assert!(ids.insert(kind), "duplicate GGUF tensor type {kind}");
        let shape = vec![1, descriptor.block_values];
        let payload = vec![0; descriptor.bytes_for_shape(&shape)?];
        let (bytes, _) = file(&[("weight", shape, kind, payload)]);
        let archive = GgufArchive::from_bytes(&bytes)?;
        assert_eq!(
            archive.tensor("weight")?.imported_format(),
            StorageFormat::Encoded(format)
        );
    }
    assert_eq!(GgufArchive::quantization_type(QuantizedFormat::Q8_0), Some(8));
    assert_eq!(GgufArchive::quantization_type(QuantizedFormat::ScaledF8E4M3FN), None);
    // The reader knows Q4_0's wire extent but has no import decoder for it.
    let (bytes, _) = file(&[("unsupported", vec![1, 32], 2, vec![0; 18])]);
    let error = GgufArchive::from_bytes(&bytes).err().unwrap();
    assert!(
        error.to_string().contains("no decoder for GGML tensor type 2"),
        "{error}"
    );
    Ok(())
}

#[test]
fn metadata_sizes_repeat_only_scalars_and_check_the_array_tag() -> Result<()> {
    use clumsy_nn::MetadataSizes;

    #[derive(Debug, serde::Deserialize)]
    struct Header {
        widths: MetadataSizes,
    }
    // A single metadata field. `count` distinguishes a scalar from an array,
    // including an empty array whose element tag still matters.
    fn decode(tag: u32, count: Option<u64>, data: &[u8]) -> Result<MetadataSizes> {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        string(&mut bytes, "model.widths");
        if count.is_some() {
            bytes.extend(9u32.to_le_bytes());
        }
        bytes.extend(tag.to_le_bytes());
        if let Some(n) = count {
            bytes.extend(n.to_le_bytes());
        }
        bytes.extend(data);
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        Ok(GgufArchive::from_bytes(&bytes)?
            .deserialize_metadata::<Header>("model")?
            .widths)
    }

    let word = 128u32.to_le_bytes();
    assert_eq!(&*decode(4, None, &word)?.or_repeat(3)?, &[128; 3]);
    assert_eq!(&*Box::<[usize]>::from(decode(4, None, &word)?), &[128]);
    assert!(decode(4, Some(1), &word)?.or_repeat(3).is_err());
    for tag in [4, 5] {
        let sizes = decode(tag, Some(2), [128u32, 256].map(u32::to_le_bytes).as_flattened())?;
        assert_eq!(&*sizes.or_repeat(2)?, &[128, 256]);
        assert!(decode(tag, Some(0), &[])?.or_repeat(0)?.is_empty());
    }
    let negative = decode(5, Some(2), [128i32, -1].map(i32::to_le_bytes).as_flattened()).unwrap_err();
    assert!(
        negative.to_string().contains("model.widths") && negative.to_string().contains("size[1]"),
        "{negative}"
    );
    assert!(decode(2, Some(0), &[]).is_err()); // UINT16[], even when empty.
    assert!(decode(5, None, &word).is_err()); // INT32 scalar is not an accepted encoding.

    let json = serde_json::json!({"widths":[128]});
    let header: Header = serde_json::from_value(json)?;
    assert!(header.widths.or_repeat(3).is_err());
    let scalar: Header = serde_json::from_str(r#"{"widths":128}"#)?;
    assert!(scalar.widths.or_repeat(0)?.is_empty());
    Ok(())
}
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "clumsy-gguf-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[clumsy_compute_macros::test]
#[ignore = "python clumsy-nn/tests/fixture.py gguf-names (see MANUAL_TESTS.md)"]
async fn converter_weights_match_safetensors_by_hf_name() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/generated/gguf-names");
    for (arch, prefix) in [("qwen35", "model"), ("gemma4", "model.language_model")] {
        let directory = root.join(arch);
        let hf = VarBuilder::from_archive(SourceArchive::open(&directory).await?, DType::F32, Device::Cpu);
        let archive = GgufArchive::open(directory.join("model.gguf"))
            .await?
            .into_inference_weight_source()?;
        let gg = VarBuilder::from_archive(archive.fork(), DType::F32, Device::Cpu);
        for (role, physical, shape) in [
            ("embed_tokens", "token_embd.weight", [5, 3]),
            ("layers.1.mlp.gate_proj", "blk.1.ffn_gate.weight", [4, 3]),
            ("layers.1.mlp.up_proj", "blk.1.ffn_up.weight", [4, 3]),
            ("layers.1.mlp.down_proj", "blk.1.ffn_down.weight", [3, 4]),
            ("layers.1.self_attn.q_proj", "blk.1.attn_q.weight", [3, 3]),
            ("layers.1.self_attn.k_proj", "blk.1.attn_k.weight", [3, 3]),
            ("layers.1.self_attn.v_proj", "blk.1.attn_v.weight", [3, 3]),
            ("layers.1.self_attn.o_proj", "blk.1.attn_output.weight", [3, 3]),
        ] {
            let scope = format!("{prefix}.{role}");
            let key = format!("{scope}.weight");
            assert!(hf.contains(&key)? && gg.contains(&key)?);
            let reference = hf.pp(&scope).get(&shape, "weight", Default::default()).await?;
            let loaded = gg.pp(&scope).get(&shape, "weight", Default::default()).await?;
            assert_eq!(loaded.shape(), reference.shape());
            assert_eq!(loaded.as_slice::<f32>()?, reference.as_slice::<f32>()?);
            for prefix in ["model", "model.language_model"] {
                let name = format!("{prefix}.{role}.weight");
                assert!(std::rc::Rc::ptr_eq(
                    archive.weight_name(&name)?,
                    archive.weight_name(physical)?
                ));
                assert!(archive.range(&name).is_err());
                assert!(loaded.shares_storage(&gg.get(&shape, &name, Default::default()).await?));
            }
        }
        assert!(
            gg.get(&[6, 3], "model.embed_tokens.weight", Default::default())
                .await
                .is_err()
        );
        for unknown in [
            "layers.1.mlp.up_proj.weight",
            "model.layers.01.mlp.up_proj.weight",
            "model.layers.1.mlp.up_proj.bias",
        ] {
            assert!(!gg.contains(unknown)?);
            assert!(gg.get(&[4, 3], unknown, Default::default()).await.is_err());
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn archive_bindings_require_unambiguous_architecture_specific_weights() -> Result<()> {
    let physical = "blk.12.ffn_up.weight";
    let logical = "model.layers.12.mlp.up_proj.weight";
    let packed = (physical, vec![1, 32], 8, q8());
    let (bytes, _) = file(std::slice::from_ref(&packed));
    let unknown = GgufArchive::from_bytes(&bytes)?.into_inference_weight_source()?;
    assert!(unknown.weight_name(logical).is_err());
    let (bytes, _) = file_with_arch(&[packed.clone(), (logical, vec![1, 32], 8, q8())], None, "qwen35");
    let error = GgufArchive::from_bytes(&bytes)?
        .into_inference_weight_source()
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains(logical) && error.contains(physical), "{error}");
    let temp = Temp::new();
    let path = temp.0.join("test.gguf");
    let other = "other.weight";
    std::fs::write(
        &path,
        file_with_arch(
            &[packed, (other, vec![1], 0, 7f32.to_le_bytes().into())],
            None,
            "qwen35",
        )
        .0,
    )?;
    let store = VarStore::new();
    let archive = GgufArchive::open(&path).await?;
    assert!(std::ptr::eq(
        archive.weight_tensor(logical)?.unwrap(),
        archive.tensor(physical)?
    ));
    assert!(std::ptr::eq(
        archive.weight_tensor(physical)?.unwrap(),
        archive.tensor(physical)?
    ));
    assert!(archive.tensor(logical).is_err());
    let vb = VarBuilder::new(
        archive.into_backend(store.clone(), Device::Cpu)?,
        DType::F32,
        Device::Cpu,
    );
    let t = vb.get(&[1, 32], logical, Default::default()).await?;
    assert_eq!(clumsy_tensor::quantized::encoded_bytes(&t).await?, q8());
    assert!(t.shares_storage(&store.get(physical)?));
    let explicit = vb.with_bindings(&BTreeMap::from([(logical.into(), other.into())]))?;
    assert_eq!(
        explicit
            .get(&[1], logical, Default::default())
            .await?
            .as_slice::<f32>()?,
        [7.]
    );
    let source = GgufArchive::open(&path).await?.into_inference_weight_source()?;
    let placement = Placement::from_archive(source, vec![PlacementOwner::new("cpu", Device::Cpu, 1024)])?;
    let w = placement
        .builder(DType::BF16)?
        .with_group("mlp", async |v| {
            v.get_weight(&[1, 32], logical, Default::default()).await
        })
        .await?;
    placement.resolve(None)?;
    placement.materialize_resident().await?;
    let t = w.acquire().await?;
    assert_eq!(clumsy_tensor::quantized::encoded_bytes(&t).await?, q8());
    t.finish().await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn qwen35_delta_names_survive_full_native_export() -> Result<()> {
    let packed = "blk.0.attn_qkv.weight";
    let scalar = "blk.0.ssm_a";
    let entries = [
        (packed, vec![1, 32], 8, q8()),
        (scalar, vec![1], 0, 2f32.to_le_bytes().into()),
    ];
    let (bytes, _) = file_with_arch(&entries, None, "gemma4");
    let projection = "model.layers.0.linear_attn.in_proj_qkv";
    let name = format!("{projection}.weight");
    assert!(GgufArchive::from_bytes(&bytes)?.weight_tensor(&name)?.is_none());

    let (bytes, _) = file_with_arch(&entries, None, "qwen35");
    let archive = GgufArchive::from_bytes(&bytes)?;
    assert!(std::ptr::eq(
        archive.weight_tensor(&name)?.unwrap(),
        archive.tensor(packed)?
    ));
    let source = archive.into_inference_weight_source()?.into_owned();
    let placement = Placement::from_profile(source.fork(), Device::Cpu, &Default::default(), None)?;
    placement.configure_qat_projections(&[projection.into()], None)?;
    let builder = placement.builder(DType::BF16)?;
    clumsy_nn::linear_b(32, 1, false, builder.pp(projection)).await?;
    builder
        .with_dtype(DType::F32)
        .with_group("delta", async |v| {
            v.get_weight(&[1], "model.layers.0.linear_attn.A_log", Default::default())
                .await
        })
        .await?;
    placement.resolve(None)?;
    placement.materialize_training().await?;
    let temp = Temp::new();
    let full = temp.0.join("full.safetensors");
    placement
        .export(
            &full,
            clumsy_nn::ExportRequest::Qat {
                mode: clumsy_nn::QatExport::Full,
                metadata: &BTreeMap::new(),
            },
        )
        .await?;
    for archive in [source, SourceArchive::open(full).await?] {
        for prefix in ["model", "model.language_model"] {
            let layer = format!("{prefix}.layers.0.linear_attn");
            let qkv = format!("{layer}.in_proj_qkv.weight");
            assert_eq!(archive.saved_weight(&qkv)?.name.as_ref(), packed);
            assert_eq!(archive.saved_weight(&format!("{layer}.A_log"))?.name.as_ref(), scalar);
            assert!(archive.range(&qkv).is_err());
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn specialist_text_aliases_agree_with_loaded_weights() -> Result<()> {
    for (arch, scope, norm, other, local) in [
        (
            "qwen3",
            "",
            "post_attention_layernorm.weight",
            "blk.0.attn_q.bias",
            "layers.0.self_attn.q_proj.bias",
        ),
        (
            "qwen3vl",
            "model.language_model.",
            "post_attention_layernorm.weight",
            "blk.0.attn_q.bias",
            "layers.0.self_attn.q_proj.bias",
        ),
        (
            "gemma4",
            "model.",
            "pre_feedforward_layernorm.weight",
            "blk.0.layer_output_scale.weight",
            "layers.0.layer_scalar",
        ),
    ] {
        let norm = format!("{scope}layers.0.{norm}");
        let name = format!("{scope}{local}");
        let exact = format!("{scope}norm.weight");
        let entries = [
            ("blk.0.ffn_norm.weight", vec![1], 0, 2f32.to_le_bytes().to_vec()),
            (other, vec![1], 0, 7f32.to_le_bytes().to_vec()),
            (exact.as_str(), vec![1], 0, 5f32.to_le_bytes().to_vec()),
        ];
        let (bytes, _) = file_with_arch(&entries, None, arch);
        let gguf = GgufArchive::from_bytes(&bytes)?;
        assert!(std::ptr::eq(gguf.weight_tensor(&name)?.unwrap(), gguf.tensor(other)?));
        let missing = format!("{scope}layers.1.self_attn.q_proj.weight");
        assert!(gguf.weight_tensor(&missing)?.is_none());
        assert!(std::ptr::eq(gguf.weight_tensor(&exact)?.unwrap(), gguf.tensor(&exact)?));
        let source = gguf.into_inference_weight_source()?;
        assert_eq!(source.weight_name(&exact)?.as_ref(), exact);
        assert_eq!(source.weight_name(&norm)?.as_ref(), "blk.0.ffn_norm.weight");
        let builder = VarBuilder::from_archive(source.into_owned(), DType::F32, Device::Cpu);
        assert_eq!(
            builder.get(&[1], &norm, Default::default()).await?.as_slice::<f32>()?,
            [2.]
        );
        assert_eq!(
            builder.get(&[1], &exact, Default::default()).await?.as_slice::<f32>()?,
            [5.]
        );
        let t = builder.get(&[1], &name, Default::default()).await?;
        assert_eq!(t.as_slice::<f32>()?, [7.]);
        assert!(builder.get(&[1], &missing, Default::default()).await.is_err());
        if arch == "gemma4" {
            assert!(
                t.shares_storage(
                    &builder
                        .get(&[1], &format!("model.language_model.{local}"), Default::default())
                        .await?
                )
            );
        } else {
            assert!(!builder.contains(&format!("model.{local}"))?);
        }

        let mut entries = entries.to_vec();
        entries.push((&name, vec![1], 0, 9f32.to_le_bytes().to_vec()));
        let (bytes, _) = file_with_arch(&entries, None, arch);
        let shadow = GgufArchive::from_bytes(&bytes)?;
        assert!(shadow.weight_tensor(&name).is_err());
        let error = shadow.into_inference_weight_source().err().unwrap().to_string();
        assert!(error.contains(&name) && error.contains(other), "{error}");
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn supplied_weights_and_state_aliases_precede_inferred_archive_names() -> Result<()> {
    let logical = "model.embed_tokens.weight";
    let alternate = "model.language_model.embed_tokens.weight";
    let physical = "token_embd.weight";
    let output = "output.weight";
    let temp = Temp::new();
    let path = temp.0.join("model.gguf");
    let dense = |name, value: f32| (name, vec![1, 1], 0, value.to_le_bytes().into());
    std::fs::write(
        &path,
        file_with_arch(&[dense(physical, 1.), dense(output, 2.)], None, "gemma4").0,
    )?;

    let store = VarStore::new();
    let vb = VarBuilder::new(
        GgufArchive::open(&path)
            .await?
            .into_backend(store.clone(), Device::Cpu)?,
        DType::F32,
        Device::Cpu,
    );
    let supplied = store.insert_parameter(logical, TensorMut::from_slice(&[99f32], &[1, 1])?)?;
    store.alias(alternate, logical)?;
    assert!(supplied.shares_storage(&vb.get(&[1, 1], logical, Default::default()).await?));
    assert!(supplied.shares_storage(&vb.get_existing(alternate).await?));
    assert!(!store.contains(physical)?);
    let explicit = vb.with_bindings(&BTreeMap::from([(logical.into(), physical.into())]))?;
    assert_eq!(
        explicit
            .get(&[1, 1], logical, Default::default())
            .await?
            .as_slice::<f32>()?,
        [1.]
    );

    let source = GgufArchive::open(&path).await?.into_inference_weight_source()?;
    let (resident, store) = VarBuilder::from_archive_for_training(source.fork(), DType::F32, Device::Cpu)?;
    let head = resident.get(&[1, 1], output, Default::default()).await?;
    store.alias(logical, output)?;
    assert!(head.shares_storage(&resident.get(&[1, 1], logical, Default::default()).await?));
    assert!(!store.contains(physical)?);

    let state = source.inspect_state()?.state;
    let placement = Placement::with_state(
        source,
        state,
        [(logical.into(), output.into())].into(),
        vec![PlacementOwner::new("cpu", Device::Cpu, 1024)],
    )?;
    let (declared, inferred) = placement
        .builder(DType::F32)?
        .with_group("embedding", async |v| {
            Ok((
                v.get_weight(&[1, 1], logical, Default::default()).await?,
                v.get_weight(&[1, 1], alternate, Default::default()).await?,
            ))
        })
        .await?;
    placement.resolve(None)?;
    placement.materialize_resident().await?;
    for (weight, expected) in [(declared, 2f32), (inferred, 1f32)] {
        let value = weight.acquire().await?;
        assert_eq!(value.as_slice::<f32>()?, [expected]);
        value.finish().await?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn block_rejects_unrepresentable_gguf_state_before_writing() -> Result<()> {
    let temp = Temp::new();
    let path = temp.0.join("block");
    let size = 3 * clumsy_nn::BlockRegion::page_size()?;
    std::fs::File::create_new(&path)?.set_len(size)?;
    let region = clumsy_nn::BlockRegion::new(&path, 0, size);
    let (bytes, _) = file(&[("__metadata__", vec![1], 0, 1f32.to_le_bytes().into())]);
    let mut source = GgufArchive::from_bytes(&bytes)?.into_inference_weight_source()?;
    let error = source.write_block(region).await.unwrap_err();
    assert!(error.to_string().contains("__metadata__"));
    assert_eq!(source.stats().requested_bytes, 0);
    assert!(std::fs::read(path)?.iter().all(|&b| b == 0));
    Ok(())
}

#[clumsy_compute_macros::test]
async fn native_recipe_uses_persisted_gguf_weight_bindings() -> Result<()> {
    use clumsy_nn::{
        Linear,
        LinearConfig,
        LoadMode,
        Model,
        ModelSpec,
        ModuleRegistry,
        ModuleSpec,
    };
    let temp = Temp::new();
    let directory = temp.0.join("recipe");
    let (bytes, _) = file_with_arch(
        &[("output.weight", vec![1, 1], 0, 3f32.to_le_bytes().into())],
        None,
        "qwen35",
    );
    let source = GgufArchive::from_bytes(&bytes)?
        .into_inference_weight_source()?
        .into_owned();
    let placement = Placement::from_archive(source, vec![PlacementOwner::new("cpu", Device::Cpu, 0)])?;
    assert!(placement.builder(DType::F32)?.contains("lm_head.weight")?);
    placement.resolve(None)?;
    let spec = ModelSpec::new(
        ModuleSpec::typed::<Linear>(LinearConfig {
            in_features: 1,
            out_features: 1,
            bias: false,
            activation: Default::default(),
        })?
        .scoped("lm_head"),
        DType::F32,
    );
    placement
        .export(
            &directory,
            clumsy_nn::ExportRequest::Model {
                options: ExportOptions::default(),
                model: &spec,
            },
        )
        .await?;
    drop(placement);
    let model = Model::load(
        &directory,
        Device::Cpu,
        LoadMode::Inference,
        &ModuleRegistry::with_builtins()?,
    )
    .await?;
    let input = Tensor::from_slice(&[2f32], &[1, 1])?;
    assert_eq!(model.forward_single(&input).await?[0].as_slice::<f32>()?, [6.]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn block_preserves_split_gguf_encoding_bindings_and_typed_metadata() -> Result<()> {
    let temp = Temp::new();
    let paths = [temp.0.join("a.gguf"), temp.0.join("b.gguf")];
    for (index, (path, entry)) in paths
        .iter()
        .zip([
            ("token_embd.weight", vec![1, 32], 8, q8()),
            ("output_norm.weight", vec![1], 0, 3f32.to_le_bytes().to_vec()),
        ])
        .enumerate()
    {
        std::fs::write(path, file_with_arch(&[entry], Some((index as u16, 2, 2)), "qwen35").0)?;
    }
    let mut source = GgufArchive::open_split(&paths).await?.into_inference_weight_source()?;
    source.attach_metadata("custom", serde_json::json!({"value": 7}))?;
    let header = source.metadata().clone();
    let native = temp.0.join("native.safetensors");
    let control = clumsy_nn::ExportControl::new();
    let metadata = BTreeMap::new();
    let observed = |encoding| clumsy_nn::ExportRequest::File {
        buffer_bytes: 7,
        metadata: &metadata,
        encoding,
        observer: Some(&control),
    };
    {
        let partial = Placement::from_archive(source.fork(), vec![PlacementOwner::new("cpu", Device::Cpu, 0)])?;
        assert!(partial.builder(DType::BF16)?.contains("model.embed_tokens.weight")?);
        partial.resolve(None)?;
        let error = partial
            .export(&native, observed(clumsy_nn::EncodingPolicy::Copy))
            .await
            .unwrap_err();
        assert!(error.to_string().contains("complete original logical schema"));
        assert!(!native.exists());
    }
    {
        let placement = Placement::from_archive(source.fork(), vec![PlacementOwner::new("cpu", Device::Cpu, 0)])?;
        let vb = placement.builder(DType::BF16)?;
        assert!(vb.contains("model.embed_tokens.weight")?);
        assert!(vb.contains("model.norm.weight")?);
        placement.resolve(None)?;
        let conflict = BTreeMap::from([("custom".to_owned(), std::rc::Rc::from("0"))]);
        assert!(
            placement
                .export(
                    &native,
                    clumsy_nn::ExportRequest::File {
                        buffer_bytes: 7,
                        metadata: &conflict,
                        encoding: clumsy_nn::EncodingPolicy::Copy,
                        observer: None
                    }
                )
                .await
                .is_err()
        );
        assert!(!native.exists());
        let encode = clumsy_nn::EncodingPolicy::Selected {
            format: QuantizedFormat::Q8_0,
            select: |_| true,
        };
        let error = placement.export(&native, observed(encode)).await.unwrap_err();
        assert!(error.to_string().contains("GGUF export requires unchanged weights"));
        assert!(!native.exists());
        placement
            .export(&native, observed(clumsy_nn::EncodingPolicy::Copy))
            .await?;
        let status = control.snapshot();
        assert_eq!(status.stage, clumsy_nn::ExportStage::Published);
        assert_eq!(status.completed_tensors, 2);
        assert_eq!(status.plan.unwrap().quantized_tensors, 0);
        let directory = temp.0.join("sharded");
        placement
            .export(
                &directory,
                clumsy_nn::ExportRequest::Shards {
                    options: ExportOptions {
                        shard_bytes: 34,
                        buffer_bytes: 7,
                    },
                    metadata: &Default::default(),
                },
            )
            .await?;
        let sharded = SourceArchive::open(&directory).await?;
        assert_eq!(sharded.shards().len(), 2);
        assert_eq!(sharded.metadata(), &header);
    }
    let page = clumsy_nn::BlockRegion::page_size()?;
    let path = temp.0.join("block");
    std::fs::File::create_new(&path)?.set_len(13 * page)?;
    let direct = clumsy_nn::BlockRegion::new(&path, page, 6 * page);
    let region = clumsy_nn::BlockRegion::new(&path, 7 * page, 6 * page);
    let original = source.write_block(direct).await?;
    drop(source);
    for part in paths {
        std::fs::remove_file(part)?;
    }
    let mut repacked = SourceArchive::open(&native).await?;
    assert_eq!(repacked.metadata(), &header);
    let metadata = repacked.write_block(region).await?;
    drop(repacked);
    std::fs::remove_file(native)?;
    assert_eq!(
        SourceArchive::open_block(direct).await?.block_metadata(),
        Some(&original)
    );
    let mut archive = SourceArchive::open_block(region).await?;
    assert_eq!(archive.block_metadata(), Some(&metadata));
    assert_eq!(archive.metadata(), &header);
    assert!(archive.is_gguf());
    assert_eq!(archive.shards().len(), 1);
    assert_eq!(
        &**archive.weight_name("model.embed_tokens.weight")?,
        "token_embd.weight"
    );
    #[derive(serde::Deserialize)]
    struct Split<T> {
        count: T,
    }
    assert_eq!(archive.deserialize_metadata::<Split<u16>>("split")?.count, 2);
    assert!(archive.deserialize_metadata::<Split<u32>>("split").is_err());
    let state = archive.inspect_state()?;
    let info = state.state_info("token_embd.weight")?;
    assert_eq!(info.encoding, Some(QuantizedFormat::Q8_0));
    assert_eq!(info.shape, [1, 32]);
    assert_eq!(archive.stats().payload_bytes, 0);
    let range = archive.leading_range(info, 0..1)?;
    let mut bytes = vec![0; range.len()];
    archive.read_range(&range, &mut bytes).await?;
    assert_eq!(bytes, q8());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn split_reader_preserves_per_file_ranges_and_global_state() -> Result<()> {
    for empty_first in [false, true] {
        let temp = Temp::new();
        let count = 2 + usize::from(empty_first);
        let paths = (0..count)
            .map(|index| temp.0.join(format!("part-{index}.gguf")))
            .collect::<Vec<_>>();
        let dense = (
            "dense",
            vec![2],
            0,
            [3f32, -7.].map(f32::to_le_bytes).as_flattened().to_vec(),
        );
        let packed = ("packed", vec![1, 32], 8, q8());
        for (index, path) in paths.iter().enumerate() {
            let entries = if empty_first && index == 0 {
                &[][..]
            } else if index + 1 == count {
                std::slice::from_ref(&packed)
            } else {
                std::slice::from_ref(&dense)
            };
            std::fs::write(path, file_with_split(entries, Some((index as u16, count as u16, 2))).0)?;
            let error = GgufArchive::open(path)
                .await
                .err()
                .expect("one part is not the archive");
            assert!(error.to_string().contains("open_split"), "{error:#}");
        }
        let archive = GgufArchive::open_split(&paths).await?;
        assert_eq!(archive.shard_count(), count);
        assert_eq!(
            archive.metadata()["general.architecture"],
            MetadataValue::String("test".into())
        );
        assert_eq!(archive.tensors().len(), 2);
        assert_eq!(archive.tensor("dense")?.shard, usize::from(empty_first));
        assert_eq!(archive.tensor("packed")?.shard, count - 1);
        assert_eq!(
            archive.load_tensor("dense", &Device::Cpu).await?.as_slice::<f32>()?,
            [3., -7.]
        );
        assert_eq!(
            clumsy_tensor::quantized::encoded_bytes(&archive.load_tensor("packed", &Device::Cpu).await?).await?,
            q8()
        );
        let archive = archive.into_inference_weight_source()?;
        let state = archive.inspect_state()?;
        assert_eq!(state.state_info("dense")?.shape, [2]);
        assert_eq!(state.state_info("packed")?.encoding, Some(QuantizedFormat::Q8_0));
        assert_eq!(archive.shards().len(), count);
        assert_eq!(archive.stats().payload_bytes, 0);
        let mut retained = archive.fork();
        let range = retained.range("packed")?;
        assert_eq!(range.shard(), count - 1);
        assert_eq!(range.offset(), retained.shards()[count - 1].header_bytes);
        let original = temp.0.join("original.gguf");
        std::fs::rename(&paths[count - 1], &original)?;
        std::fs::write(&paths[count - 1], b"replacement")?;
        let mut bytes = vec![0; range.len()];
        retained.read_range(&range, &mut bytes).await?;
        assert_eq!(bytes, q8());
        std::fs::write(original, b"changed opened source")?;
        assert!(retained.read_range(&range, &mut bytes).await.is_err());
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn split_reader_rejects_invalid_identity_and_inventory() -> Result<()> {
    let temp = Temp::new();
    let paths = [temp.0.join("first.gguf"), temp.0.join("second.gguf")];
    let dense = |name| (name, vec![1], 0, 1f32.to_le_bytes().to_vec());
    std::fs::write(&paths[0], file_with_split(&[dense("a")], Some((0, 2, 2))).0)?;
    for (name, identity, error) in [
        ("b", (0, 2, 2), "split.no"),
        ("b", (1, 3, 2), "split.count"),
        ("b", (1, 2, 3), "split.tensors.count"),
        ("a", (1, 2, 2), "duplicate GGUF tensor"),
    ] {
        std::fs::write(&paths[1], file_with_split(&[dense(name)], Some(identity)).0)?;
        let failure = GgufArchive::open_split(&paths).await.err().unwrap();
        assert!(format!("{failure:#}").contains(error), "{failure:#}");
    }
    std::fs::write(&paths[1], file_with_split(&[], Some((1, 2, 2))).0)?;
    assert!(
        GgufArchive::open_split(&paths)
            .await
            .err()
            .unwrap()
            .to_string()
            .contains("incomplete")
    );
    std::fs::remove_file(&paths[1])?;
    assert!(GgufArchive::open_split(&paths).await.is_err());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn dense_and_q8_0_import_preserve_shape_and_source_bytes() -> Result<()> {
    let data = [1f32, 2., 3., 4., 5., 6.].map(f32::to_le_bytes).as_flattened().to_vec();
    // Adjacent wire records with different scales and opposite signed codes.
    let second = [0x4000u16.to_le_bytes().as_slice(), &[(-127i8) as u8; 32]].concat();
    let pair = [q8(), second].concat();
    let decoded = [[Q8_WEIGHT; 32], [-254.; 32]].concat();
    let (bytes, _) = file(&[
        ("dense", vec![2, 3], 0, data),
        ("q8", vec![1, 64], 8, pair.clone()),
        ("q8_short", vec![1, 32], 8, q8()),
        ("q8_odd", vec![1, 96], 8, q8().repeat(3)),
    ]);
    let archive = GgufArchive::from_bytes(&bytes)?;
    assert_eq!(
        archive.metadata()["general.architecture"],
        MetadataValue::String("test".into())
    );
    assert_eq!(archive.tensor("dense")?.shape.as_ref(), &[2, 3]);
    assert_eq!(
        archive.load_tensor("dense", &Device::Cpu).await?.as_slice::<f32>()?,
        [1., 2., 3., 4., 5., 6.]
    );
    let info = archive.tensor("q8")?;
    assert_eq!(info.source_format, StorageFormat::Encoded(QuantizedFormat::Q8_0));
    assert_eq!(info.imported_format(), info.source_format);
    let weight = archive.load_tensor("q8", &Device::Cpu).await?;
    assert_eq!(weight.quantization(), Some(QuantizedFormat::Q8_0));
    assert_eq!(clumsy_tensor::quantized::encoded_bytes(&weight).await?, pair);
    assert_eq!(
        clumsy_tensor::quantized::dequantize::<f32>(&weight)
            .await?
            .as_slice::<f32>()?,
        decoded
    );
    for (name, blocks) in [("q8_short", 1), ("q8_odd", 3)] {
        let info = archive.tensor(name)?;
        assert_eq!(info.imported_format(), info.source_format);
        let odd = archive.load_tensor(name, &Device::Cpu).await?;
        assert_eq!(odd.quantization(), Some(QuantizedFormat::Q8_0));
        assert_eq!(
            clumsy_tensor::quantized::encoded_bytes(&odd).await?,
            q8().repeat(blocks)
        );
    }
    let store = VarStore::new();
    store.insert_quantized_parameter("q8", weight)?;
    assert!(!store.to_safetensors().await?.is_empty());
    let temp = Temp::new();
    let path = temp.0.join("weights.gguf");
    std::fs::write(&path, &bytes)?;
    let opened = GgufArchive::open(&path).await?;
    assert_eq!(opened.tensors(), archive.tensors());
    assert_eq!(archive.stats().requests, 4);
    assert_eq!(archive.stats().payload_bytes, (24 + 6 * q8().len()) as u64);
    assert_eq!(opened.stats().requests, 0);
    assert_eq!(
        clumsy_tensor::quantized::dequantize::<f32>(&opened.load_tensor("q8", &Device::Cpu).await?)
            .await?
            .as_slice::<f32>()?,
        decoded
    );
    let error = SourceArchive::open(&path).await.err().unwrap();
    assert!(error.to_string().contains("GgufArchive"));
    let mut source = GgufArchive::open(&path).await?.into_inference_weight_source()?;
    assert_eq!(source.stats().payload_bytes, 0);
    let inventory = source.inspect_state()?;
    let logical = inventory.state_info("q8")?;
    assert_eq!(logical.encoding, Some(QuantizedFormat::Q8_0));
    assert_eq!(logical.dtype, DType::BF16);
    assert_eq!(logical.shape, [1, 64]);
    let range = source.range("q8")?;
    assert_eq!(range.offset(), info.offset);
    let mut payload = vec![0; range.len()];
    source.read_range(&range, &mut payload).await?;
    assert_eq!(payload, pair);
    std::fs::write(path, b"changed")?;
    assert!(opened.load_tensor("dense", &Device::Cpu).await.is_err());
    assert_eq!((opened.stats().requests, opened.stats().errors), (2, 1));
    assert_eq!(opened.stats().payload_bytes, pair.len() as u64);
    assert_eq!(opened.stats().requested_bytes, pair.len() as u64 + 24);
    assert!(opened.with_io_options(Default::default()).is_err());
    assert!(source.read_range(&range, &mut payload).await.is_err());
    Ok(())
}
/// Select the tensors under `prefix`, keeping their names.
fn prefixed(prefix: &str) -> impl Fn(&std::rc::Rc<str>) -> Option<std::rc::Rc<str>> {
    move |name| name.starts_with(prefix).then(|| name.clone())
}
/// A GGUF weight view takes the tensors a selector names from a dense
/// safetensors file, declares them in its state schema and reads them from
/// that file. Tensors the selector leaves and files that hold none stay behind.
#[clumsy_compute_macros::test]
async fn a_weight_view_adopts_dense_tensors_from_another_file() -> Result<()> {
    use safetensors::{
        Dtype,
        tensor::TensorView,
    };
    let temp = Temp::new();
    let dense = [1f32, 2., 3., 4., 5., 6.].map(f32::to_le_bytes).as_flattened().to_vec();
    let (bytes, _) = file(&[("dense", vec![2, 3], 0, dense), ("q8", vec![1, 32], 8, q8())]);
    let gguf = temp.0.join("weights.gguf");
    std::fs::write(&gguf, &bytes)?;
    let taken = [7f32, 8.].map(f32::to_le_bytes).as_flattened().to_vec();
    let left = 9f32.to_le_bytes();
    let head = temp.0.join("head.safetensors");
    std::fs::write(
        &head,
        safetensors::serialize(
            [
                ("head.a", TensorView::new(Dtype::F32, vec![2], &taken)?),
                ("other.b", TensorView::new(Dtype::F32, vec![1], &left)?),
            ],
            None,
        )?,
    )?;
    let mut view = GgufArchive::open(&gguf).await?.into_inference_weight_source()?;
    let shards = view.shards().len();
    assert_eq!(view.adopt(SourceArchive::open(&head).await?, prefixed("head."))?, 1);
    assert!(view.is_gguf() && view.shards().len() == shards + 1 && !view.tensors().contains_key("other.b"));
    // Reading the schema checks that it declares every tensor of the view.
    let inventory = view.inspect_state()?;
    let info = inventory.state_info("head.a")?;
    assert_eq!(
        (info.dtype, info.encoding, info.shape.as_slice()),
        (DType::F32, None, &[2][..])
    );
    assert_eq!(inventory.state_info("q8")?.encoding, Some(QuantizedFormat::Q8_0));
    let error = view
        .adopt(SourceArchive::open(&head).await?, prefixed("head."))
        .err()
        .unwrap();
    assert!(error.to_string().contains("duplicate"), "{error}");
    let range = view.range("head.a")?;
    let mut payload = vec![0; range.len()];
    view.read_range(&range, &mut payload).await?;
    assert_eq!(payload, taken);
    // An archive that has been read keeps its sources as they are.
    assert!(
        view.adopt(SourceArchive::open(&head).await?, prefixed("absent."))
            .is_err()
    );
    // A prefix that matches nothing brings no file along.
    let mut view = GgufArchive::open(&gguf).await?.into_inference_weight_source()?;
    assert_eq!(view.adopt(SourceArchive::open(&head).await?, prefixed("absent."))?, 0);
    assert_eq!(view.shards().len(), shards);
    // Plain safetensors take them without a schema.
    let plain = temp.0.join("plain.safetensors");
    std::fs::write(
        &plain,
        safetensors::serialize([("body", TensorView::new(Dtype::F32, vec![1], &left)?)], None)?,
    )?;
    let mut both = SourceArchive::open(&plain).await?;
    assert_eq!(both.adopt(SourceArchive::open(&head).await?, prefixed("head."))?, 1);
    assert!(both.inspect_state().is_err() && both.tensors().contains_key("head.a"));
    // A selector names the tensors it takes, and two cannot take one name.
    let scoped = |name: &std::rc::Rc<str>| name.strip_prefix("other.").map(|rest| format!("scope.{rest}").into());
    assert_eq!(both.adopt(SourceArchive::open(&head).await?, scoped)?, 1);
    assert!(both.tensors().contains_key("scope.b") && !both.tensors().contains_key("other.b"));
    let error = SourceArchive::open(&plain)
        .await?
        .adopt(SourceArchive::open(&head).await?, |_| Some("one".into()))
        .err()
        .unwrap();
    assert!(error.to_string().contains("duplicate"), "{error}");
    Ok(())
}

#[clumsy_compute_macros::test]
async fn native_target_adopts_dense_head_without_changing_its_file() -> Result<()> {
    let temp = Temp::new();
    let head = temp.0.join("head.safetensors");
    let value = 7f32.to_le_bytes();
    let tensor = safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![1], &value)?;
    std::fs::write(&head, safetensors::serialize([("head.a", tensor)], None)?)?;
    let state = temp.0.join("state.safetensors");
    let store = VarStore::new();
    store.insert_constant("base", Tensor::from_slice(&[1f32], &[1])?)?;
    store.alias("tied", "base")?;
    std::fs::write(&state, store.to_safetensors().await?)?;
    let mut target = SourceArchive::open(&state).await?;
    let conflict = target.adopt(SourceArchive::open(&head).await?, |_| Some("tied".into()));
    assert!(conflict.unwrap_err().to_string().contains("alias"));
    let donor = SourceArchive::open(&head).await?;
    let name = donor.tensors().get_key_value("head.a").unwrap().0.clone();
    assert_eq!(target.adopt(donor, prefixed("head."))?, 1);
    let inventory = target.inspect_state()?;
    assert!(std::rc::Rc::ptr_eq(&name, &inventory.state_info("head.a")?.name));
    assert!(std::rc::Rc::ptr_eq(
        &name,
        inventory.tensors.get_key_value("head.a").unwrap().0
    ));
    assert!(std::rc::Rc::ptr_eq(
        &inventory.aliases["tied"],
        &inventory.state_info("base")?.name
    ));
    assert_eq!(inventory.state_info("head.a")?.dtype, DType::F32);
    assert!(!SourceArchive::open(&state).await?.tensors().contains_key("head.a"));
    assert!(
        SourceArchive::open(&head)
            .await?
            .adopt(SourceArchive::open(&state).await?, prefixed(""))
            .is_err()
    );
    Ok(())
}
#[test]
fn metadata_arrays_keep_exact_types_and_fixed_lengths() -> Result<()> {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    bytes.extend_from_slice(&4u64.to_le_bytes());
    for (name, kind, count) in [
        ("integers", 3u32, 3u64),
        ("strings", 8, 3),
        ("flags", 7, 2),
        ("wide", 10, 1),
    ] {
        string(&mut bytes, name);
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&kind.to_le_bytes());
        bytes.extend_from_slice(&count.to_le_bytes());
        match kind {
            3 => bytes.extend_from_slice([-3i16, 0, 32767].map(i16::to_le_bytes).as_flattened()),
            8 => {
                for value in ["", "µ", "token"] {
                    string(&mut bytes, value);
                }
            }
            7 => bytes.extend_from_slice(&[0, 1]),
            10 => bytes.extend_from_slice(&u64::MAX.to_le_bytes()),
            _ => unreachable!(),
        }
    }
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    let archive = GgufArchive::from_bytes(&bytes)?;
    let metadata = archive.metadata();
    assert_eq!(
        metadata["integers"],
        MetadataValue::Array(MetadataArray::I16(Box::new([-3, 0, 32767])))
    );
    assert_eq!(
        metadata["strings"],
        MetadataValue::Array(MetadataArray::String(Box::new(["".into(), "µ".into(), "token".into()])))
    );
    assert_eq!(
        metadata["flags"],
        MetadataValue::Array(MetadataArray::Bool(Box::new([false, true])))
    );
    assert_eq!(
        metadata["wide"],
        MetadataValue::Array(MetadataArray::U64(Box::new([u64::MAX])))
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn inference_projection_uses_packed_vector_without_retyping_the_weight() -> Result<()> {
    use clumsy_nn::BF16;
    // The activation 127 sets the Q8_1 step to one. Select the next lane:
    // its fractional part rounds away only when the product packs its input.
    let mut block = vec![0; 34];
    block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    block[3] = 1;
    let (bytes, _) = file(&[("head.weight", vec![1, 32], 8, block)]);
    let source = GgufArchive::from_bytes(&bytes)?
        .into_inference_weight_source()?
        .into_owned();
    let placement = Placement::from_archive(source, vec![PlacementOwner::new("cpu", Device::Cpu, u64::MAX)])?;
    let layer = clumsy_nn::linear_b(32, 1, false, placement.builder(DType::BF16)?.pp("head")).await?;
    placement.resolve(None)?;
    placement.materialize_resident().await?;
    let mut rows = [[BF16::from_f32(0.); 32]; 8];
    for (t, row) in rows.iter_mut().enumerate() {
        row[0] = BF16::from_f32(127.);
        row[1] = BF16::from_f32(t as f32 + 0.25);
    }
    for m in 1..=8 {
        let input = Tensor::from_slice(rows[..m].as_flattened(), &[m, 32])?;
        let y = layer.forward_single(&input).await?;
        let fraction = if m < 8 { 0. } else { 0.25 };
        for (t, &v) in y.as_slice::<BF16>()?.iter().enumerate() {
            assert_eq!(v, BF16::from_f32(t as f32 + fraction), "M={m}, row={t}");
        }
    }
    let table = layer.weight().acquire().await?;
    assert_eq!(table.dtype(), DType::BF16);
    assert_eq!(
        clumsy_tensor::quantized::dequantize::<BF16>(&table.narrow(0, 0, 1)?)
            .await?
            .as_slice::<BF16>()?[1],
        BF16::from_f32(1.)
    );
    table.finish().await?;
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
async fn split_gate_up_linear(device: Device, native_mmq: bool) -> Result<()> {
    use clumsy_nn::BF16;
    const M: usize = 17;
    const K: usize = 4096;
    const N: usize = 12288;
    const BLOCKS: usize = K / 32;
    // Only the first and last Q8_0 blocks contribute. Opposite signs distinguish
    // the two physical regions; changing codes distinguish adjacent output rows.
    let mut payload = vec![0; 2 * N * BLOCKS * 34];
    for (r, row) in payload.as_chunks_mut::<{ BLOCKS * 34 }>().0.iter_mut().enumerate() {
        let sign: i8 = if r < N { 1 } else { -1 };
        for (b, code) in [(0, 1 + r % 11), (BLOCKS - 1, 1 + r % 7)] {
            row[34 * b..34 * b + 2].copy_from_slice(&0x3c00u16.to_le_bytes()); // scale 1
            row[34 * b + 3] = (if b == 0 { -sign } else { sign } * code as i8) as u8;
        }
    }
    let (bytes, _) = file(&[("gate_up.weight", vec![2 * N, K], 8, payload)]);
    let source = GgufArchive::from_bytes(&bytes)?.into_inference_weight_source()?;
    let parent = source.inspect_state()?.state_info("gate_up.weight")?.clone();
    let placement = Placement::from_archive(
        source.into_owned(),
        vec![PlacementOwner::new("gpu", device.clone(), u64::MAX)],
    )?;
    for (i, name) in ["gate.weight", "up.weight"].iter().enumerate() {
        placement.declare_leading_region(name, &parent, i * N..(i + 1) * N, &[N, K])?;
    }
    let v = placement.builder(DType::BF16)?;
    let gate = clumsy_nn::linear_b(K, N, false, v.pp("gate")).await?;
    let up = clumsy_nn::linear_b(K, N, false, v.pp("up")).await?;
    placement.resolve(None)?;
    placement.materialize_resident().await?;
    let mut x = vec![BF16::from_f32(0.); M * K];
    for (t, row) in x.as_chunks_mut::<K>().0.iter_mut().enumerate() {
        // The first step is one. The last is 64/127, stored in F16 by Q8_1
        // but in F32 by D4. Opposing contributions expose that difference even
        // after rounding the result to BF16 (notably token 0, weight row 0).
        row[0] = BF16::from_f32(127.);
        row[1] = BF16::from_f32(t as f32 + 1.25);
        row[K - 32] = BF16::from_f32(64.);
        row[K - 31] = BF16::from_f32(0.875);
    }
    let x = Tensor::from_slice_on(&x, &[M, K], &device).await?;
    let layers = [gate, up];
    for m in [7, 8, 9, M] {
        let x = x.narrow(0, 0, m)?;
        for (half, layer) in layers.iter().enumerate() {
            let y = layer.forward_single(&x).await?;
            assert_eq!(y.dtype(), DType::BF16);
            assert!(y.layout().dims().eq([m, N]));
            let cpu = y.to_device(&Device::Cpu).await?;
            for (i, &value) in cpu.as_slice::<BF16>()?.iter().enumerate() {
                let t = (i / N) as f32;
                let r = half * N + i % N;
                let (a, b) = if m < 8 {
                    (t + 1., 2. * clumsy_compute::F16::from_f32(64. / 127.).to_f32())
                } else if native_mmq {
                    (t + 1., 128. / 127.)
                } else {
                    (t + 1.25, 0.875)
                };
                let dot = b * (1 + r % 7) as f32 - a * (1 + r % 11) as f32;
                assert_eq!(
                    value,
                    BF16::from_f32(if half == 0 { dot } else { -dot }),
                    "M={m}, token {t}, weight row {r}"
                );
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Q4KPath {
    /// No packed entry: the weight decodes and the dense product multiplies it.
    Decoded,
    Vector,
    Matrix,
}

async fn q4_k_linear_boundary(device: Device, available: Q4KPath) -> Result<()> {
    use clumsy_nn::BF16;
    // Two nonzero weights: 3 * F16(1/3) and 1. MMVQ retains the
    // first product in F32, MMQ rounds it to F16 while staging, and
    // decoded multiplication additionally retains the fractional activation.
    const K: usize = 512;
    let mut payload = vec![0; 288];
    for (b, scale, factor) in [(0, 0x3555u16, 3), (144, 0x3c00, 1)] {
        payload[b..b + 2].copy_from_slice(&scale.to_le_bytes());
        payload[b + 4] = factor;
        payload[b + 17] = 1;
    }
    let (bytes, _) = file(&[("head.weight", vec![1, K], 12, payload)]);
    let source = GgufArchive::from_bytes(&bytes)?.into_inference_weight_source()?;
    let placement = Placement::from_archive(
        source.into_owned(),
        vec![PlacementOwner::new("owner", device.clone(), u64::MAX)],
    )?;
    let layer = clumsy_nn::linear_b(K, 1, false, placement.builder(DType::BF16)?.pp("head")).await?;
    placement.resolve(None)?;
    placement.materialize_resident().await?;
    let mut rows = [[BF16::from_f32(0.); K]; 32];
    for (i, row) in rows.iter_mut().enumerate() {
        let sign = if i % 2 == 0 { 1. } else { -1. };
        row[0] = BF16::from_f32(127.);
        row[1] = BF16::from_f32(sign * 1.25);
        row[256] = BF16::from_f32(127.);
        row[257] = BF16::from_f32(if i % 4 < 2 { -sign } else { sign });
    }
    let input = Tensor::from_slice_on(rows.as_flattened(), &[32, K], &device).await?;
    for m in [7, 8, 32] {
        let result = layer
            .forward_single(&input.narrow(0, 0, m)?)
            .await?
            .to_device(&Device::Cpu)
            .await?;
        let value = if m < 8 && available != Q4KPath::Decoded {
            -1. / 4096.
        } else if available == Q4KPath::Matrix {
            0.
        } else {
            0.25
        };
        for (i, &out) in result.as_slice::<BF16>()?.iter().enumerate() {
            let value = if i % 4 < 2 { value } else { value + 2. };
            assert_eq!(
                out,
                BF16::from_f32(if i % 2 == 0 { value } else { -value }),
                "M={m}, row={i}"
            );
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_q4_k_inference_boundary() -> Result<()> {
    q4_k_linear_boundary(Device::Cpu, Q4KPath::Vector).await
}

#[cfg(feature = "cuda")]
async fn cuda_q4_k(available: Q4KPath) -> Result<()> {
    let path = std::env::var_os("CLUMSY_TEST_KERNEL_IMAGES").expect("selected kernel images");
    let images = clumsy_kernels::Image::from_directory(std::path::Path::new(&path))?;
    q4_k_linear_boundary(Device::cuda_with_images(0, images)?, available).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires a native CUDA Q4_K MMQ image"]
async fn cuda_q4_k_inference_boundary() -> Result<()> {
    cuda_q4_k(Q4KPath::Matrix).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires a Q8_0-only native MMQ image"]
async fn cuda_q4_k_inference_older_image() -> Result<()> {
    cuda_q4_k(Q4KPath::Vector).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA image with the Q4_K decoder but no Q4_K packed entries"]
async fn cuda_q4_k_inference_decoded_image() -> Result<()> {
    cuda_q4_k(Q4KPath::Decoded).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires a native HIP Q4_K MMQ image"]
async fn hip_q4_k_inference_boundary() -> Result<()> {
    let path = std::env::var_os("CLUMSY_TEST_KERNEL_IMAGES").expect("selected kernel images");
    let images = clumsy_kernels::Image::from_directory(std::path::Path::new(&path))?;
    q4_k_linear_boundary(Device::hip_with_images(0, images)?, Q4KPath::Matrix).await
}

#[cfg(feature = "cuda")]
async fn cuda_gate_up(native_mmq: bool) -> Result<()> {
    let path = std::env::var_os("CLUMSY_TEST_KERNEL_IMAGES").expect("selected kernel images");
    let images = clumsy_kernels::Image::from_directory(std::path::Path::new(&path))?;
    split_gate_up_linear(Device::cuda_with_images(0, images)?, native_mmq).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires a native CUDA Q8_0 MMQ GGML image"]
async fn cuda_bf16_split_gate_up_mmq() -> Result<()> {
    cuda_gate_up(true).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires an image without a native GGML MMQ capability on an MMA-capable GPU"]
async fn cuda_bf16_split_gate_up_legacy_image() -> Result<()> {
    cuda_gate_up(false).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires a native HIP Q8_0 MMQ GGML image"]
async fn hip_bf16_split_gate_up_mmq() -> Result<()> {
    let path = std::env::var_os("CLUMSY_TEST_KERNEL_IMAGES").expect("selected kernel images");
    let images = clumsy_kernels::Image::from_directory(std::path::Path::new(&path))?;
    split_gate_up_linear(Device::hip_with_images(0, images)?, true).await
}

#[clumsy_compute_macros::test]
async fn phase_bundle_uses_ggml_q8_backing_and_shared_packed_blocks() -> Result<()> {
    use clumsy_nn::resource::{
        MemoryPolicy,
        Phase,
    };
    for compact in [false, true] {
        let (bytes, _) = file(&[("a.weight", vec![1, 32], 8, q8()), ("b.weight", vec![1, 32], 8, q8())]);
        let source = GgufArchive::from_bytes(&bytes)?
            .into_inference_weight_source()?
            .into_owned();
        let placement = Placement::from_archive(source, vec![PlacementOwner::new("cpu", Device::Cpu, 128)])?;
        let a = clumsy_nn::linear_b(32, 1, false, placement.builder(DType::BF16)?.pp("a")).await?;
        let b = clumsy_nn::linear_b(32, 1, false, placement.builder(DType::BF16)?.pp("b")).await?;
        let limit = std::num::NonZeroU64::new(128).unwrap();
        let report = placement.resolve(Some(&PlacementProfile {
            weight_blocks: Some(if compact {
                clumsy_nn::WeightBlocks::Compact(limit)
            } else {
                clumsy_nn::WeightBlocks::Fixed(limit)
            }),
            ..Default::default()
        }))?;
        assert_eq!(report.blocks.len(), 1);
        assert_eq!(report.blocks[0].payload_bytes, 82); // 34 + 14 alignment + 34.
        let physical = if compact { 82 } else { 128 };
        assert_eq!(report.blocks[0].bytes, physical);
        let bundle = placement.resource_bundle()?;
        assert_eq!(bundle.components[0].backings, bundle.components[1].backings);
        let weight = &bundle.backings[bundle.components[0].backings[0]];
        assert_eq!(weight.bytes, physical);
        assert_eq!(weight.members.iter().map(|m| m.payload_bytes).sum::<u64>(), 68);
        assert!(
            weight
                .members
                .iter()
                .all(|m| m.dtype == DType::BF16 && m.encoding == Some(QuantizedFormat::Q8_0) && m.shape == [1, 32])
        );
        let denied = bundle.evaluate(
            &[Phase::new("load", bundle.all_components())],
            &[],
            MemoryPolicy {
                host_bytes: Some(physical + 82 - 1),
                ..Default::default()
            },
            |_| Ok(None),
        )?;
        assert!(!denied.accepted);
        assert_eq!(denied.phases[0].host_shortfall_bytes, Some(1));
        assert_eq!(placement.stats()?.source.requested_bytes, 0);
        assert_eq!(placement.stats()?.cache.allocated_bytes, [0]);
        let snapshot = serde_json::to_value(&bundle)?;
        placement.materialize_resident().await?;
        assert_eq!(placement.stats()?.cache.allocated_bytes, [physical]);
        assert_eq!(placement.stats()?.source.payload_bytes, 68);
        let a = a.weight().acquire().await?;
        let b = b.weight().acquire().await?;
        assert!(a.shares_storage(&b));
        assert_eq!(a.quantization(), Some(QuantizedFormat::Q8_0));
        assert_eq!(a.storage().num_bytes(), 34);
        a.finish().await?;
        b.finish().await?;
        assert_eq!(placement.resident_plan()?.additional_bytes()?, 0);
        assert_eq!(serde_json::to_value(placement.resource_bundle()?)?, snapshot);
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn backend_shares_existing_store_and_builds_quantized_linear() -> Result<()> {
    let (bytes, _) = file(&[
        ("archive.weight", vec![2, 32], 8, q8().repeat(2)),
        (
            "proj.bias",
            vec![2],
            0,
            [99f32, 100.].map(f32::to_le_bytes).as_flattened().to_vec(),
        ),
        ("unused", vec![1], 0, 42f32.to_le_bytes().to_vec()),
    ]);
    let temp = Temp::new();
    let path = temp.0.join("weights.gguf");
    std::fs::write(&path, &bytes)?;
    let store = VarStore::new();
    let bias = store.insert_parameter("proj.bias", TensorMut::from_slice(&[3f32, 4.], &[2])?)?;
    let archive = GgufArchive::open(&path).await?;
    let vb = VarBuilder::new(
        archive.into_backend(store.clone(), Device::Cpu)?,
        DType::F32,
        Device::Cpu,
    );
    assert!(!vb.allows_initialization());
    assert!(vb.contains("archive.weight")?);
    assert_eq!(store.len(), 1);
    let bindings = BTreeMap::from([("weight".into(), "archive.weight".into())]);
    let layer = clumsy_nn::linear(32, 2, vb.pp("proj").with_bindings(&bindings)?).await?;
    let weight = store.get("archive.weight")?;
    // Two 32-value rows have 68 bytes total, but a native tile cannot span rows.
    assert_eq!(weight.quantization(), Some(QuantizedFormat::Q8_0));
    assert_eq!(clumsy_tensor::quantized::encoded_bytes(&weight).await?, q8().repeat(2));
    assert_eq!(weight.storage().num_bytes(), 68);
    assert!(weight.shares_storage(layer.weight().as_tensor()?));
    assert!(bias.shares_storage(layer.bias().unwrap().as_tensor()?));
    assert!(weight.shares_storage(&vb.get(&[2, 32], "archive.weight", Default::default()).await?));
    assert_eq!(store.len(), 2);
    assert!(!store.contains("unused")?);
    assert!(store.get_mutable("archive.weight").is_err());
    store.alias("tied.weight", "archive.weight")?;
    assert!(vb.contains("tied.weight")?);
    assert!(weight.shares_storage(&vb.get(&[2, 32], "tied.weight", Default::default()).await?));
    let input = Tensor::from_slice(&[1f32; 32], &[1, 32])?;
    // F32 reconstruction selects packed MMVQ on CPU. Ones pack to code 127
    // with the Q8_1 scale stored as a half, not an exactly representable 1/127.
    let dot = 32. * Q8_WEIGHT * 127. * clumsy_tensor::F16::from_f32(1. / 127.).to_f32();
    assert_eq!(
        layer.forward_single(&input).await?.as_slice::<f32>()?,
        [dot + 3., dot + 4.]
    );
    assert_eq!(
        store.residency_groups()?[0].members,
        ["archive.weight", "proj.bias"].map(std::rc::Rc::<str>::from)
    );
    vb.set_metadata("step", &7u32)?;
    assert_eq!(vb.get_metadata::<u32>("step")?, Some(7));
    std::fs::write(&path, b"changed")?;
    assert!(weight.shares_storage(&vb.get_existing("archive.weight").await?));
    assert!(vb.get(&[1], "unused", Default::default()).await.is_err());
    assert!(!store.contains("unused")?);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn backend_preflight_preserves_dense_types_roles_and_compressed_decode_dtype() -> Result<()> {
    let (bytes, _) = file(&[
        (
            "dense",
            vec![2],
            0,
            [1f32, 2.].map(f32::to_le_bytes).as_flattened().to_vec(),
        ),
        (
            "buffer",
            vec![2],
            0,
            [3f32, 4.].map(f32::to_le_bytes).as_flattened().to_vec(),
        ),
        ("iq", vec![1, 256], 22, vec![0; 82]),
    ]);
    let borrowed = GgufArchive::from_bytes(&bytes)?.into_backend(VarStore::new(), Device::Cpu)?;
    let first = clumsy_nn::Backend::get_existing(&borrowed, "iq").await?;
    assert_eq!(first.dtype(), DType::F32);
    assert_eq!(first.quantization(), Some(QuantizedFormat::IQ2_S));
    let temp = Temp::new();
    let path = temp.0.join("weights.gguf");
    std::fs::write(&path, &bytes)?;
    let store = VarStore::new();
    let vb = VarBuilder::new(
        GgufArchive::open(&path)
            .await?
            .into_backend(store.clone(), Device::Cpu)?,
        DType::F32,
        Device::Cpu,
    );
    assert!(vb.get(&[3], "dense", Default::default()).await.is_err());
    assert!(
        vb.with_dtype(DType::F16)
            .get(&[2], "dense", Default::default())
            .await
            .is_err()
    );
    assert!(vb.get_buffer(&[1, 256], "iq", Init::Zeros).await.is_err());
    assert!(
        vb.with_dtype(DType::F64)
            .get(&[1, 256], "iq", Default::default())
            .await
            .is_err()
    );
    assert!(
        vb.clone()
            .with_init(Init::Zeros)
            .get(&[1], "missing", Default::default())
            .await
            .is_err()
    );
    assert!(store.is_empty());
    let iq = vb
        .with_dtype(DType::F16)
        .get(&[1, 256], "iq", Default::default())
        .await?;
    assert_eq!(iq.dtype(), DType::F16);
    assert_eq!(iq.quantization(), Some(QuantizedFormat::IQ2_S));
    assert_eq!(iq.storage().num_bytes(), 82);
    assert_eq!(clumsy_tensor::quantized::encoded_bytes(&iq).await?, vec![0; 82]);
    assert!(
        iq.shares_storage(
            &vb.with_dtype(DType::F16)
                .get(&[1, 256], "iq", Default::default())
                .await?
        )
    );
    assert!(vb.get(&[1, 256], "iq", Default::default()).await.is_err());
    assert!(store.get_mutable("iq").is_err());
    let dense = vb.get_existing("dense").await?;
    assert_eq!(dense.as_slice::<f32>()?, [1., 2.]);
    assert!(vb.get_buffer(&[2], "dense", Init::Zeros).await.is_err());
    let mut buffer = vb.get_buffer_mut(&[2], "buffer", Init::Zeros).await?;
    assert_eq!(buffer.as_slice::<f32>()?, [3., 4.]);
    buffer.set(&Tensor::from_slice(&[5f32, 6.], &[2])?).await?;
    assert_eq!(store.get("buffer")?.as_slice::<f32>()?, [5., 6.]);
    assert_eq!(store.len(), 3);
    Ok(())
}
#[test]
fn malformed_headers_ranges_and_block_rows_are_rejected() {
    let (valid, positions) = file(&[("a", vec![1], 0, vec![0; 4]), ("b", vec![1], 0, vec![0; 4])]);
    for end in 0..positions[1] + 8 {
        assert!(
            GgufArchive::from_bytes(&valid[..end]).is_err(),
            "accepted truncated header at {end}"
        );
    }
    let mut overlap = valid.clone();
    overlap[positions[1]..positions[1] + 8].copy_from_slice(&0u64.to_le_bytes());
    assert!(GgufArchive::from_bytes(&overlap).is_err());
    let mut unaligned = valid.clone();
    unaligned[positions[0]..positions[0] + 8].copy_from_slice(&1u64.to_le_bytes());
    assert!(GgufArchive::from_bytes(&unaligned).is_err());
    let mut overflow = valid.clone();
    overflow[positions[0]..positions[0] + 8].copy_from_slice(&(u64::MAX - 31).to_le_bytes());
    assert!(GgufArchive::from_bytes(&overflow).is_err());
    let mut count = valid.clone();
    count[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(GgufArchive::from_bytes(&count).is_err());
    let mut version = valid.clone();
    version[4..8].copy_from_slice(&2u32.to_le_bytes());
    assert!(GgufArchive::from_bytes(&version).is_err());
    assert!(GgufArchive::from_bytes(&file(&[("q", vec![2, 31], 8, q8())]).0).is_err());
    assert!(GgufArchive::from_bytes(&file(&[("q", vec![1, 32, 1], 8, q8())]).0).is_err());
    assert!(GgufArchive::from_bytes(&file(&[("q", vec![1, 32, 1, 1], 8, q8())]).0).is_err());
    assert!(GgufArchive::from_bytes(&file(&[("x", vec![256], 999, vec![0; 256])]).0).is_err());
    assert!(GgufArchive::from_bytes(&file(&[("x", vec![1], 0, vec![0; 4]), ("x", vec![1], 0, vec![0; 4])]).0).is_err());
    for (kind, payload) in [
        (7, vec![2]),
        (
            9,
            [9u32.to_le_bytes().as_slice(), 0u64.to_le_bytes().as_slice()].concat(),
        ),
        (8, u64::MAX.to_le_bytes().to_vec()),
    ] {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        string(&mut bytes, "bad");
        bytes.extend_from_slice(&(kind as u32).to_le_bytes());
        bytes.extend_from_slice(&payload);
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        assert!(GgufArchive::from_bytes(&bytes).is_err());
    }
}
#[clumsy_compute_macros::test]
async fn qat_master_expands_only_a_source_sized_budget() -> Result<()> {
    let (bytes, _) = file(&[("q.weight", vec![1, 32], 8, q8()), ("k.weight", vec![1, 32], 8, q8())]);
    let source = GgufArchive::from_bytes(&bytes)?
        .into_inference_weight_source()?
        .into_owned();
    for limit in [None, Some(97)] {
        let placement = Placement::from_profile(source.fork(), Device::Cpu, &Default::default(), limit)?;
        placement.configure_qat_projections(&["q".into()], None)?;
        let builder = placement.builder(DType::BF16)?;
        let _k = clumsy_nn::linear_b(32, 1, false, builder.pp("k")).await?;
        // Load the master last so no later allocation can reuse its temporary Q8_0 block.
        let _q = clumsy_nn::linear_b(32, 1, false, builder.pp("q")).await?;
        // One 64-byte BF16 master and one frozen 34-byte Q8_0 block.
        let result = placement.resolve(None);
        if limit.is_none() {
            let report = result?;
            assert_eq!(report.weight_bytes["cpu"], 98);
            assert_eq!(report.weight_budgets["cpu"], 98);
            placement.materialize_training().await?;
            let cache = placement.stats()?.cache;
            assert_eq!(cache.allocated_bytes, [98]);
            assert_eq!(cache.peak_allocated_bytes, [98]);
        } else {
            assert!(result.unwrap_err().to_string().contains("budget"));
            assert_eq!(placement.stats()?.source.payload_bytes, 0);
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn qat_replacements_account_for_both_sources_and_patch_only_selected_bytes() -> Result<()> {
    let temp = Temp::new();
    let base = temp.0.join("base.gguf");
    let patch = temp.0.join("selected.safetensors");
    let (bytes, _) = file(&[("q.weight", vec![1, 32], 8, q8()), ("k.weight", vec![1, 32], 8, q8())]);
    std::fs::write(&base, &bytes)?;
    let source = GgufArchive::open(&base).await?.into_inference_weight_source()?;
    let placement = Placement::from_profile(source.fork(), Device::Cpu, &Default::default(), None)?;
    placement.configure_qat_projections(&["q".into()], None)?;
    let builder = placement.builder(DType::BF16)?;
    for name in ["q", "k"] {
        clumsy_nn::linear_b(32, 1, false, builder.pp(name)).await?;
    }
    placement.resolve(None)?;
    placement.materialize_training().await?;
    placement
        .export(
            &patch,
            clumsy_nn::ExportRequest::Qat {
                mode: clumsy_nn::QatExport::TrainableOnly,
                metadata: &BTreeMap::new(),
            },
        )
        .await?;
    // Make the replacement distinguishable even if QAT reproduced the input exactly.
    let mut replacement = std::fs::read(&patch)?;
    let payload = SourceArchive::from_bytes(&replacement)?.range("q.weight")?;
    let offset = payload.offset() as usize;
    replacement[offset + 2] = 42;
    std::fs::write(&patch, &replacement)?;
    let output = temp.0.join("patched.gguf");
    assert_eq!(GgufArchive::write_patched(&base, &patch, &output).await?, 1);
    let mut expected = bytes;
    let start = source.range("q.weight")?.offset() as usize;
    expected[start..start + payload.len()].copy_from_slice(&replacement[offset..offset + payload.len()]);
    assert_eq!(std::fs::read(output)?, expected);

    let update = SourceArchive::open(patch).await?;
    let headers = source.stats().header_bytes + update.stats().header_bytes;
    let replaced = source.with_gguf_replacements(update).await?;
    assert_eq!(replaced.stats().header_bytes, headers);
    assert_eq!(replaced.stats().requested_bytes, 0);
    assert_eq!(replaced.range("q.weight")?.shard(), 1);
    assert_eq!(replaced.range("k.weight")?.shard(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn deferred_gguf_rejects_training_and_remains_usable_for_inference() -> Result<()> {
    let temp = Temp::new();
    let path = temp.0.join("dense.gguf");
    let (bytes, _) = file(&[("weight", vec![1, 1], 0, 2f32.to_le_bytes().to_vec())]);
    std::fs::write(&path, bytes)?;
    let source = GgufArchive::open(&path).await?.into_inference_weight_source()?;
    let placement = Placement::from_archive(source, vec![PlacementOwner::new("cpu", Device::Cpu, 1024)])?;
    let linear = clumsy_nn::linear_b(1, 1, false, placement.builder(DType::F32)?).await?;
    placement.resolve(Some(&PlacementProfile {
        default_residency: Residency::Deferred,
        ..Default::default()
    }))?;

    let error = placement
        .materialize_training()
        .await
        .expect_err("GGUF must not publish a training store");
    assert!(error.to_string().contains("GGUF"), "{error}");
    assert_eq!(placement.stats()?.source.payload_bytes, 0);
    let input = Tensor::from_slice(&[3f32], &[1, 1])?;
    assert_eq!(linear.forward_single(&input).await?.as_slice::<f32>()?, &[6.]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn imported_ggml_native_state_and_placement_roundtrip() -> Result<()> {
    let q = clumsy_tensor::quantized::from_encoded_format(QuantizedFormat::IQ2_S, &[0; 82], &Device::Cpu)
        .await?
        .reshape(&[1, 256])?;
    let store = VarStore::new();
    store.insert_quantized_parameter("weight", q)?;
    let raw = store.to_safetensors().await?;
    let restored = VarStore::from_safetensors(&raw, Device::Cpu, clumsy_nn::LoadMode::Inference).await?;
    assert_eq!(restored.get("weight")?.quantization(), Some(QuantizedFormat::IQ2_S));
    assert_eq!(
        clumsy_tensor::quantized::encoded_bytes(&restored.get("weight")?).await?,
        [0; 82]
    );
    let temp = Temp::new();
    let output = temp.0.join("native.safetensors");
    store.save(&output).await?;
    let placement = Placement::with_state(
        SourceArchive::open(output).await?,
        store.info(),
        BTreeMap::new(),
        vec![PlacementOwner::new("cpu", Device::Cpu, 1024)],
    )?;
    let _linear = clumsy_nn::linear_b(256, 1, false, placement.builder(DType::F32)?).await?;
    placement.resolve(None)?;
    let directory = temp.0.join("export");
    placement
        .export(
            &directory,
            clumsy_nn::ExportRequest::Shards {
                options: ExportOptions::default(),
                metadata: &Default::default(),
            },
        )
        .await?;
    let restored = VarStore::load(&directory, Device::Cpu, clumsy_nn::LoadMode::Inference).await?;
    assert_eq!(restored.get("weight")?.quantization(), Some(QuantizedFormat::IQ2_S));
    assert_eq!(
        clumsy_tensor::quantized::encoded_bytes(&restored.get("weight")?).await?,
        [0; 82]
    );
    Ok(())
}
#[clumsy_compute_macros::test]
#[ignore = "full GGUF: python clumsy-nn/tests/fixture.py https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF"]
async fn external_gsq_archives_inventory_and_load_each_required_format() -> Result<()> {
    let root =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/generated/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF");
    for name in ["Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf", "Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf"] {
        let archive = GgufArchive::open(root.join(name)).await?;
        assert_eq!(archive.tensors().len(), 851);
        assert_eq!(
            archive.metadata()["general.architecture"],
            MetadataValue::String("qwen35".into())
        );
        let mut chosen = BTreeMap::new();
        for (name, info) in archive.tensors() {
            let entry = chosen.entry(info.ggml_type).or_insert((name, info));
            if info.length < entry.1.length {
                *entry = (name, info);
            }
        }
        let mut bytes = 0;
        for (_, (name, info)) in chosen {
            let value = archive.load_tensor(name, &Device::Cpu).await?;
            assert!(value.layout().dims().eq(info.shape.iter().copied()));
            bytes += info.length;
            if let StorageFormat::Encoded(format) = info.source_format {
                assert_eq!(value.quantization(), Some(format));
                let first = clumsy_tensor::quantized::dequantize::<f32>(
                    &value.view(clumsy_tensor::DynLayout::contiguous(&[format.block_values()])?, 0)?,
                )
                .await?;
                assert!(first.as_slice::<f32>()?.iter().all(|x| x.is_finite()));
            } else {
                assert!(matches!(value.dtype(), DType::F32 | DType::BF16));
            }
        }
        println!(
            "GGUF_MODEL_PASS {name}: 851 tensors, every stored format loaded, selected_payload_bytes={bytes}, header_bytes={}",
            archive.header_bytes()
        );
    }
    Ok(())
}
