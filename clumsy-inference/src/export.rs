//! Portable packaging through the existing CPU model loader and native exporter.
use anyhow::{
    Context,
    Result,
    ensure,
};
use clap::Args;
use clumsy_nn::{
    ExportControl,
    ExportReport,
    ExportStage,
};
use clumsy_transformer::{
    EncodingFormat,
    EncodingOptions,
    EncodingPreset,
    HubRuntime,
    ModelLoadOptions,
    PretrainedOptions,
    PretrainedSource,
    chat::{
        ChatAssets,
        ChatTokenizer,
    },
    decoder::DecoderConfig,
};
use std::path::PathBuf;

#[derive(Args)]
pub struct Export {
    /// Local HF directory, native checkpoint, or Hugging Face model ID.
    model: String,
    /// New single-file native bundle. Existing paths are never replaced.
    output: PathBuf,
    /// Use these local chat assets instead of the source's embedded or adjacent assets.
    #[arg(long)]
    chat_assets: Option<PathBuf>,
    /// Include the supported paired vision weights, configuration and processor assets.
    #[arg(long)]
    images: bool,
    /// Hub revision, inherited from the URL or main when omitted.
    #[arg(long)]
    revision: Option<Box<str>>,
    /// Repository subfolder, inherited from the URL or root when omitted.
    #[arg(long)]
    subfolder: Option<Box<str>>,
    #[arg(long)]
    cache_dir: Option<PathBuf>,
    #[arg(long)]
    offline: bool,
    /// Weight-copy buffer in MiB. Model loading still requires model-sized CPU RAM.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u64).range(1..))]
    buffer_mib: u64,
    /// Encode eligible BF16 projections with a registered direct block encoder (e.g. q4_k).
    /// Protected weights stay unchanged.
    /// Quantization adds per-tensor CPU scratch beyond the copy buffer.
    #[arg(long, value_name = "FORMAT", value_parser = EncodingFormat::from_name)]
    quantize_weight: Option<EncodingFormat>,
    /// Uniform encoding or progressive early/middle/late layer tiers.
    #[arg(long, default_value = "uniform", value_parser = EncodingPreset::from_name)]
    encoding_preset: EncodingPreset,
    /// Comma-separated zero-based model layers to encode; other layers stay unchanged.
    #[arg(long, value_delimiter = ',', requires = "quantize_weight")]
    quantize_layers: Option<Vec<usize>>,
    /// Three comma-separated early,middle,late codecs for balanced encoding.
    /// The first must equal --quantize-weight and nominal precision must not decrease.
    #[arg(long, value_delimiter = ',', value_parser = EncodingFormat::from_name, requires = "quantize_weight")]
    encoding_tiers: Option<Vec<EncodingFormat>>,
}

/// Owned inputs shared by CLI and server workers. Construct model/tensor owners
/// on the executing thread; only this request and ExportControl cross threads.
#[derive(Clone, Debug)]
pub(crate) struct BundleExportRequest {
    pub model: String,
    pub output: PathBuf,
    pub chat_assets: Option<PathBuf>,
    pub images: bool,
    pub revision: Option<Box<str>>,
    pub subfolder: Option<Box<str>>,
    pub cache_dir: Option<PathBuf>,
    pub offline: bool,
    pub buffer_bytes: usize,
    pub encoding: Option<EncodingOptions>,
}

pub(crate) async fn export_bundle(options: BundleExportRequest, control: &ExportControl) -> Result<ExportReport> {
    control.check_cancelled()?;
    control.stage(ExportStage::Resolving);
    ensure!(
        !options.output.try_exists()?,
        "export destination already exists: {}",
        options.output.display()
    );
    ensure!(options.buffer_bytes > 0, "export buffer must be nonzero");
    if let Some(encoding) = &options.encoding {
        encoding.validate()?;
    }
    let source = PretrainedSource::resolve(
        &options.model,
        PretrainedOptions {
            revision: options.revision,
            subfolder: options.subfolder,
            cache_dir: options.cache_dir,
            local_files_only: options.offline,
            hub_runtime: HubRuntime::CurrentTokio,
            ..Default::default()
        },
    )
    .await?;
    control.check_cancelled()?;
    if let Some(encoding) = &options.encoding {
        source.config().projection_encoding(encoding)?;
    }
    let assets =
        match options.chat_assets {
            Some(directory) => ChatAssets::load(&directory)
                .with_context(|| format!("load chat assets from {}", directory.display()))?,
            None => source.load_chat_assets().await.context(
                "load bundle chat assets; use --chat-assets DIR for a separate tokenizer/template directory",
            )?,
        };
    // Fail invalid assets before acquiring model weights. Export validates again
    // at its public library interface for callers supplying assets independently.
    let tokenizer = ChatTokenizer::from_assets(&assets)?;
    control.check_cancelled()?;
    control.stage(ExportStage::Loading);
    let model = source
        .load_model(
            clumsy_nn::Device::Cpu,
            ModelLoadOptions {
                images: options.images.then(Default::default),
                lanes: Some(DecoderConfig {
                    max_seq_len: 1,
                    block_size: 1,
                    ..Default::default()
                }),
                weight_block_bytes: None,
                ..Default::default()
            },
        )
        .await?;
    control.check_cancelled()?;
    if let Some(images) = model.image_input() {
        images.validate_tokenizer(&tokenizer)?;
    }
    model
        .export(
            &options.output,
            clumsy_transformer::TransformerExport::Bundle {
                assets: &assets,
                buffer_bytes: options.buffer_bytes,
                encoding: options.encoding.as_ref(),
                observer: Some(control),
            },
        )
        .await
}

pub async fn run(options: Export) -> Result<()> {
    ensure!(
        options.quantize_weight.is_some() || options.encoding_preset == EncodingPreset::Uniform,
        "--encoding-preset requires --quantize-weight"
    );
    let buffer_bytes = options
        .buffer_mib
        .checked_mul(1 << 20)
        .and_then(|bytes| usize::try_from(bytes).ok())
        .context("export buffer size exceeds address space")?;
    let encoding = options.quantize_weight.map(|format| EncodingOptions {
        format,
        preset: options.encoding_preset,
        layers: options.quantize_layers.map(Vec::into_boxed_slice),
        tier_formats: None,
    });
    let mut encoding = encoding;
    if let Some(tiers) = options.encoding_tiers {
        let tiers: [EncodingFormat; 3] = tiers
            .try_into()
            .map_err(|_| anyhow::anyhow!("--encoding-tiers requires exactly three codecs"))?;
        encoding
            .as_mut()
            .context("--encoding-tiers requires --quantize-weight")?
            .tier_formats = Some(tiers);
    }
    let report = export_bundle(
        BundleExportRequest {
            model: options.model,
            output: options.output,
            chat_assets: options.chat_assets,
            images: options.images,
            revision: options.revision,
            subfolder: options.subfolder,
            cache_dir: options.cache_dir,
            offline: options.offline,
            buffer_bytes,
            encoding,
        },
        &ExportControl::new(),
    )
    .await?;
    if let Some(error) = report.directory_sync_error {
        eprintln!("Warning: bundle is published, but directory durability was not confirmed: {error}");
    }
    println!(
        "EXPORTED file={} tensors={} quantized={} retained={} payload_bytes={} buffer_bytes={}",
        report.index.display(),
        report.tensors,
        report.quantized_tensors,
        report.tensors - report.quantized_tensors,
        report.payload_bytes,
        report.buffer_bytes
    );
    Ok(())
}
