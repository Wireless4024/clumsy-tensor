//! Reopenable local sources for epochs and the common `Dataset::load` path.

use crate::{
    Dataset,
    TrainingRecord,
    jsonl::{
        self,
        JsonlOptions,
    },
    lines::{
        LineOptions,
        Lines,
    },
};
use anyhow::{
    Context,
    Result,
    bail,
    ensure,
};
use std::path::{
    Path,
    PathBuf,
};

/// A physical file format, independent of tokenization or a training objective.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SourceFormat {
    /// One document per physical UTF-8 line, including empty lines.
    Text,
    /// One training-record object per nonblank line, decoded with `simd-json`.
    Jsonl,
    /// One top-level UTF-8 text column; requires the `parquet` Cargo feature.
    Parquet,
}
impl SourceFormat {
    fn infer(path: &Path) -> Result<Self> {
        match path
            .extension()
            .and_then(|extension| extension.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("txt" | "text") => Ok(Self::Text),
            Some("jsonl" | "ndjson") => Ok(Self::Jsonl),
            Some("parquet") => Ok(Self::Parquet),
            _ => bail!(
                "{}: unknown dataset extension; choose SourceFormat explicitly (Text, Jsonl or Parquet)",
                path.display()
            ),
        }
    }
}

/// A description that can open a fresh, ordered stream for every epoch.
///
/// File contents are read again when opened; this is not a checkpoint or snapshot.
/// Detection uses the extension, never a guessed training objective. Text and
/// Parquet produce `TrainingRecord::Text`; JSONL chooses its family from fields.
#[derive(Clone, Debug)]
pub struct DatasetSource {
    path: PathBuf,
    format: Option<SourceFormat>,
    text_column: String,
    jsonl: JsonlOptions,
    decode_batch_size: usize,
}
impl DatasetSource {
    pub fn new(path: impl AsRef<Path>) -> Self {
        Self {
            path: path.as_ref().to_owned(),
            format: None,
            text_column: "text".to_owned(),
            jsonl: JsonlOptions::default(),
            decode_batch_size: 64,
        }
    }
    pub fn path(&self) -> &Path {
        &self.path
    }
    /// Override extension-based format selection.
    pub fn format(mut self, format: SourceFormat) -> Self {
        self.format = Some(format);
        self
    }
    /// Select the Parquet text column. Other formats retain their own schemas.
    pub fn text_column(mut self, name: impl Into<String>) -> Self {
        self.text_column = name.into();
        self
    }
    /// Bound text/JSONL framing. Parquet has its own page/row-group allocations.
    pub fn line_options(mut self, options: LineOptions) -> Self {
        self.jsonl.lines = options;
        self
    }
    /// Configure JSONL framing and whether to skip blank physical lines.
    pub fn jsonl_options(mut self, options: JsonlOptions) -> Self {
        self.jsonl = options;
        self
    }
    /// Maximum Parquet rows decoded in one finite worker job (default 64).
    /// This is an item bound, not a bound on Parquet page or dictionary memory.
    pub fn decode_batch_size(mut self, size: usize) -> Self {
        self.decode_batch_size = size;
        self
    }

    pub async fn open(&self) -> Result<Dataset<TrainingRecord>> {
        ensure!(self.decode_batch_size > 0, "dataset decode batch size must be nonzero");
        let format = match self.format {
            Some(format) => format,
            None => SourceFormat::infer(&self.path)?,
        };
        match format {
            SourceFormat::Text => {
                let lines = Lines::open(&self.path, self.jsonl.lines).await?;
                let path = self.path.clone();
                Dataset::from_stream(lines).map_rayon(1, move |line| {
                    clumsy_simd::utf8::from_utf8_owned(line.bytes)
                        .map(TrainingRecord::text)
                        .with_context(|| {
                            format!(
                                "{}: UTF-8 text line {} (byte {})",
                                path.display(),
                                line.number,
                                line.byte_offset
                            )
                        })
                })
            }
            SourceFormat::Jsonl => jsonl::read_with_options(&self.path, self.jsonl).await,
            SourceFormat::Parquet => self.open_parquet(),
        }
    }

    #[cfg(feature = "parquet")]
    fn open_parquet(&self) -> Result<Dataset<TrainingRecord>> {
        let path = self.path.clone();
        let column = self.text_column.clone();
        Dataset::from_blocking_iter(
            move || {
                let reader = crate::parquet::TextReader::open_column(&path, &column)?;
                Ok(reader.enumerate().map(move |(index, row)| {
                    row.map(TrainingRecord::text)
                        .with_context(|| format!("{}: Parquet row {} column {column:?}", path.display(), index + 1))
                }))
            },
            self.decode_batch_size,
        )
    }
    #[cfg(not(feature = "parquet"))]
    fn open_parquet(&self) -> Result<Dataset<TrainingRecord>> {
        bail!(
            "{}: enable clumsy-data-loader's `parquet` Cargo feature to read this source",
            self.path.display()
        )
    }
}

impl Dataset<TrainingRecord> {
    /// Open a local text, JSONL or optional Parquet source using its extension.
    /// For repeated epochs or custom options, retain a [`DatasetSource`] instead.
    pub async fn load(path: impl AsRef<Path>) -> Result<Self> {
        DatasetSource::new(path).open().await
    }
}
