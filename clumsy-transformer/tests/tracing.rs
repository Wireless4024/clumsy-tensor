//! Native checkpoint operations retain their async trace parents, including early errors.
#![cfg(feature = "fastrace")]

use clumsy_nn::{
    DType,
    Device,
    ExportOptions,
    Result,
    SourceArchive,
    TensorMut,
    U24,
    VarStore,
};
use clumsy_transformer::{
    AutoTransformerModel,
    Logits,
    ModelLoadOptions,
    TransformerConfig,
};
use fastrace::{
    Span,
    collector::{
        Config,
        Reporter,
        SpanContext,
        SpanRecord,
    },
    future::FutureExt,
};
use std::{
    fs,
    future::Future,
    path::{
        Path,
        PathBuf,
    },
    sync::{
        Arc,
        Mutex,
    },
};

struct RecordingReporter(Arc<Mutex<Vec<SpanRecord>>>);
impl Reporter for RecordingReporter {
    fn report(&mut self, spans: Vec<SpanRecord>) {
        self.0.lock().unwrap().extend(spans);
    }
}

async fn capture<T>(
    records: &Arc<Mutex<Vec<SpanRecord>>>,
    name: &'static str,
    future: impl Future<Output = T>,
) -> (T, Vec<SpanRecord>) {
    let context = SpanContext::random();
    let result = future.in_span(Span::root(name, context)).await;
    fastrace::flush();
    let spans = std::mem::take(&mut *records.lock().unwrap());
    assert!(!spans.is_empty(), "the application-owned reporter must collect {name}");
    assert!(
        spans.iter().all(|span| span.trace_id == context.trace_id),
        "an operation escaped its trace: {spans:?}"
    );
    (result, spans)
}

fn one<'a>(spans: &'a [SpanRecord], name: &str) -> &'a SpanRecord {
    let mut matches = spans.iter().filter(|span| span.name == name);
    let span = matches.next().unwrap_or_else(|| panic!("missing {name}: {spans:?}"));
    assert!(matches.next().is_none(), "duplicate {name}: {spans:?}");
    span
}

fn child(spans: &[SpanRecord], name: &str, parent: &str) {
    assert_eq!(one(spans, name).parent_id, one(spans, parent).span_id, "{name}");
}

fn descendants(spans: &[SpanRecord], name: &str, ancestor: &str) {
    let ancestor = one(spans, ancestor);
    let matches: Vec<_> = spans.iter().filter(|span| span.name == name).collect();
    assert!(!matches.is_empty(), "missing {name}: {spans:?}");
    for mut span in matches {
        for depth in 0..spans.len() {
            if span.parent_id == ancestor.span_id {
                break;
            }
            assert!(depth + 1 < spans.len(), "cycle in the parent chain for {name}");
            span = spans
                .iter()
                .find(|parent| parent.span_id == span.parent_id)
                .unwrap_or_else(|| panic!("{name} is not below {}: {spans:?}", ancestor.name));
        }
    }
}

struct Directory(PathBuf);
impl Directory {
    fn new() -> Result<Self> {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("target")
            .join(format!("checkpoint-tracing-{}-{stamp}", std::process::id()));
        fs::create_dir_all(&path)?;
        Ok(Self(path))
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn options() -> ModelLoadOptions {
    ModelLoadOptions {
        lanes: Some(clumsy_transformer::decoder::DecoderConfig {
            max_seq_len: 32,
            ..Default::default()
        }),
        weight_block_bytes: None,
        ..Default::default()
    }
}

mod fixtures;

#[test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
fn native_checkpoint_spans_cover_io_and_preconstruction_errors() -> Result<()> {
    let records = Arc::new(Mutex::new(Vec::new()));
    fastrace::set_reporter(RecordingReporter(records.clone()), Config::default());
    let directory = Directory::new()?;
    clumsy_runtime::block_on(async {
        let fixture = fixtures::fixture("smollm3");
        let config = TransformerConfig::from_json(serde_json::from_slice(&fs::read(fixture.join("config.json"))?)?)?;
        let mut source = SourceArchive::open(&fixture).await?;
        let store = VarStore::new();
        let names: Vec<_> = source.tensors().keys().cloned().collect();
        for name in names {
            let value = source.load_tensor(&name, &Device::Cpu).await?;
            store.insert_parameter(&name, TensorMut::copy(&value).await?)?;
        }

        let checkpoint = directory.0.join("native.safetensors");
        let (saved, spans) = capture(
            &records,
            "test.checkpoint.save",
            config.save_with_state(&store, &checkpoint),
        )
        .await;
        saved?;
        assert!(checkpoint.is_file());
        child(&spans, "model.checkpoint.save", "test.checkpoint.save");
        child(&spans, "checkpoint.save", "model.checkpoint.save");

        let source = SourceArchive::open(&checkpoint).await?;
        let (loaded, spans) = capture(
            &records,
            "test.checkpoint.from_archive",
            AutoTransformerModel::from_checkpoint(source, Device::Cpu, options()),
        )
        .await;
        loaded?;
        child(&spans, "model.checkpoint.load", "test.checkpoint.from_archive");
        child(&spans, "model.load", "model.checkpoint.load");

        let (loaded, spans) = capture(
            &records,
            "test.checkpoint.load",
            AutoTransformerModel::load_with_options(&checkpoint, Device::Cpu, options()),
        )
        .await;
        let model = loaded?;
        assert_eq!(model.architecture(), config.architecture());
        child(&spans, "model.load_path", "test.checkpoint.load");
        child(&spans, "archive.open", "model.load_path");
        child(&spans, "model.load", "model.load_path");
        child(&spans, "placement.from_profile", "model.load");
        descendants(&spans, "archive.read", "model.materialize");

        let exported = directory.0.join("exported");
        let (exported, spans) = capture(
            &records,
            "test.checkpoint.export",
            model.export(
                &exported,
                clumsy_transformer::TransformerExport::Shards(ExportOptions {
                    shard_bytes: 4096,
                    buffer_bytes: 257,
                }),
            ),
        )
        .await;
        let report = exported?;
        assert!(report.index.is_file());
        assert!(report.shards > 1 && report.payload_bytes > 0);
        child(&spans, "model.checkpoint.export", "test.checkpoint.export");
        child(&spans, "placement.export", "model.checkpoint.export");
        descendants(&spans, "archive.read", "placement.export");

        let (reloaded, spans) = capture(
            &records,
            "test.checkpoint.reload",
            AutoTransformerModel::load_with_options(&report.index, Device::Cpu, options()),
        )
        .await;
        let reloaded = reloaded?;
        child(&spans, "model.load_path", "test.checkpoint.reload");
        child(&spans, "model.load", "model.load_path");
        descendants(&spans, "archive.open_index", "model.load_path");
        let tokens = [1, 2, 3, 4].map(U24::new);
        let expected = model.forward(&tokens, Logits::All).await?.to_dtype(DType::F32).await?;
        let actual = reloaded
            .forward(&tokens, Logits::All)
            .await?
            .to_dtype(DType::F32)
            .await?;
        assert_eq!(actual.as_slice::<f32>()?, expected.as_slice::<f32>()?);
        assert!(actual.as_slice::<f32>()?.iter().all(|value| value.is_finite()));

        let invalid = VarStore::new();
        for (metadata, root, message) in [
            (None, "test.checkpoint.missing", "missing model_config metadata"),
            (
                Some("not json"),
                "test.checkpoint.malformed",
                "parse transformer checkpoint metadata",
            ),
        ] {
            if let Some(metadata) = metadata {
                invalid.put_metadata("clumsy.transformer.v1", metadata)?;
            }
            let bytes = invalid.to_safetensors().await?;
            let source = SourceArchive::from_bytes(&bytes)?;
            let (loaded, spans) = capture(
                &records,
                root,
                AutoTransformerModel::from_checkpoint(source, Device::Cpu, options()),
            )
            .await;
            let error = loaded.err().expect("invalid checkpoint must fail before construction");
            assert!(format!("{error:#}").contains(message), "{error:#}");
            child(&spans, "model.checkpoint.load", root);
            assert!(
                !spans
                    .iter()
                    .any(|span| span.name == "model.load" || span.name == "placement.from_profile"),
                "metadata rejection must precede model construction: {spans:?}"
            );
        }

        let missing = directory.0.join("absent.safetensors");
        let (loaded, spans) = capture(
            &records,
            "test.checkpoint.open_failure",
            AutoTransformerModel::load_with_options(&missing, Device::Cpu, options()),
        )
        .await;
        assert!(loaded.is_err(), "opening a missing checkpoint must fail");
        child(&spans, "model.load_path", "test.checkpoint.open_failure");
        child(&spans, "archive.open", "model.load_path");
        assert!(
            !spans
                .iter()
                .any(|span| span.name == "model.checkpoint.load" || span.name == "model.load"),
            "file-open failure must precede checkpoint interpretation: {spans:?}"
        );
        Ok(())
    })
}
