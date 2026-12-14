//! Owned asynchronous JSONL input and output using `simd-json`.
//!
//! Parsing and serialization run on Rayon without occupying filesystem workers.
//! Native file operations and all local stream state stay on the runtime thread.

use crate::{
    Dataset,
    lines::{
        LineOptions,
        Lines,
    },
};
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_runtime::{
    AsyncWriteAt,
    IoBuf,
    fs::OpenOptions,
};
use serde::{
    Deserialize,
    Serialize,
    de::DeserializeOwned,
};
use std::path::Path;

/// Framing, parallel parsing and blank-line policy.
/// Physical line numbers include skipped blanks.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct JsonlOptions {
    pub lines: LineOptions,
    /// Skip lines containing only JSON whitespace (space, tab and CR).
    /// With `false`, a blank line is a JSON parse error.
    pub skip_blank_lines: bool,
    /// Maximum queued, running and completed unconsumed parse jobs (default 2).
    /// Results retain file order. Each lane reuses its own parser buffers.
    /// This bounds records, not bytes; Rayon controls the number of CPU threads.
    pub parse_parallelism: usize,
}
impl Default for JsonlOptions {
    fn default() -> Self {
        Self {
            lines: LineOptions::default(),
            skip_blank_lines: true,
            parse_parallelism: 2,
        }
    }
}

/// One framed record borrowed only for the duration of a [`read_raw`] callback.
///
/// The parser rewrites this owned line buffer to unescape JSON strings. A typed
/// record or [`simd_json::BorrowedValue`] can borrow those strings until the
/// callback returns; only the callback's owned `Send + 'static` output crosses
/// back to the consumer. Parsing scratch is reused after the callback finishes.
/// This avoids per-field string copies, not all parsing/DOM allocations.
///
/// Framing alone does not validate JSON. [`Self::deserialize`] and [`Self::value`]
/// do; they consume this wrapper so the rewritten input cannot be parsed twice
/// through it. Blank-line policy and record-size limits still apply.
pub struct RawRecord<'record> {
    bytes: &'record mut [u8],
    buffers: &'record mut simd_json::Buffers,
    number: u64,
    byte_offset: u64,
}

impl<'record> RawRecord<'record> {
    /// Original physical line number, including skipped blanks.
    pub fn line_number(&self) -> u64 {
        self.number
    }

    /// Original file offset before CRLF removal or in-place string decoding.
    pub fn byte_offset(&self) -> u64 {
        self.byte_offset
    }

    /// Framed bytes before parsing, without the line terminator.
    pub fn as_bytes(&self) -> &[u8] {
        self.bytes
    }

    /// Deserialize a selected schema that may contain borrowed `&str` fields.
    /// Unknown fields follow the schema's normal Serde policy.
    pub fn deserialize<T: Deserialize<'record>>(self) -> Result<T> {
        Ok(simd_json::serde::from_slice_with_buffers(self.bytes, self.buffers)?)
    }

    /// Parse an in-place borrowed JSON tree for dynamic field selection or
    /// mutation. Object/array containers can allocate; strings borrow input.
    pub fn value(self) -> Result<simd_json::BorrowedValue<'record>> {
        Ok(simd_json::to_borrowed_value_with_buffers(self.bytes, self.buffers)?)
    }
}

/// Transform each framed record on Rayon before its input buffer is released.
///
/// The callback can deserialize borrowed fields and retain only selected owned
/// values. It runs synchronously within the parse job; returning a borrow of the
/// input is rejected. Use [`read`] to retain an ordinary fully owned record.
///
/// ```no_run
/// use clumsy_data_loader::jsonl;
/// use serde::Deserialize;
///
/// #[derive(Deserialize)]
/// struct Fields<'a> { prompt: &'a str, completion: &'a str }
///
/// # async fn example() -> anyhow::Result<()> {
/// let mut pairs = jsonl::read_raw("train.jsonl", |raw| {
///     let record: Fields<'_> = raw.deserialize()?;
///     Ok((record.prompt.to_owned(), record.completion.to_owned()))
/// }).await?;
/// while let Some(pair) = pairs.next().await { let (prompt, completion) = pair?; }
/// # Ok(()) }
/// ```
///
/// The borrowed record cannot escape its input buffer:
///
/// ```compile_fail
/// use clumsy_data_loader::jsonl;
/// use serde::Deserialize;
/// #[derive(Deserialize)]
/// struct Fields<'a> { text: &'a str }
/// # async fn example() -> anyhow::Result<()> {
/// let rows = jsonl::read_raw("train.jsonl", |raw| {
///     let record: Fields<'_> = raw.deserialize()?;
///     Ok(record.text) // Returning an input borrow is not allowed.
/// }).await?;
/// # Ok(()) }
/// ```
pub async fn read_raw<U, F>(path: impl AsRef<Path>, map: F) -> Result<Dataset<U>>
where
    U: Send + 'static,
    F: for<'record> Fn(RawRecord<'record>) -> Result<U> + Send + Sync + 'static,
{
    read_raw_with_options(path, JsonlOptions::default(), map).await
}

/// Configure framing, blank lines and bounded ordered concurrency for [`read_raw`].
/// Returned parse and callback errors include the file, physical line and byte offset;
/// they are terminal and published in input order.
pub async fn read_raw_with_options<U, F>(path: impl AsRef<Path>, options: JsonlOptions, map: F) -> Result<Dataset<U>>
where
    U: Send + 'static,
    F: for<'record> Fn(RawRecord<'record>) -> Result<U> + Send + Sync + 'static,
{
    ensure!(options.parse_parallelism > 0, "JSONL parse parallelism must be nonzero");
    let path = path.as_ref().to_owned();
    let lines = Lines::open(&path, options.lines).await?;
    Dataset::from_stream(lines)
        .filter(move |line| {
            Ok(!options.skip_blank_lines || !line.bytes.iter().all(|b| matches!(b, b' ' | b'\t' | b'\r')))
        })
        .map_rayon_init(
            options.parse_parallelism,
            simd_json::Buffers::default,
            move |buffers, mut line| {
                map(RawRecord {
                    bytes: &mut line.bytes,
                    buffers,
                    number: line.number,
                    byte_offset: line.byte_offset,
                })
                .with_context(|| {
                    format!(
                        "{}: JSONL line {} (byte {})",
                        path.display(),
                        line.number,
                        line.byte_offset
                    )
                })
            },
        )
}

/// Decode one owned Serde value per nonblank line with the default limits.
pub async fn read<T>(path: impl AsRef<Path>) -> Result<Dataset<T>>
where
    T: DeserializeOwned + Send + 'static,
{
    read_with_options(path, JsonlOptions::default()).await
}

/// Decode incrementally, reporting the file, physical line and byte offset on
/// failure. Errors are terminal; a malformed record is never silently skipped.
/// Generic `T` chooses its own schema. [`crate::TrainingRecord`] additionally
/// validates supported text, chat and prompt/completion record families.
pub async fn read_with_options<T>(path: impl AsRef<Path>, options: JsonlOptions) -> Result<Dataset<T>>
where
    T: DeserializeOwned + Send + 'static,
{
    read_raw_with_options(path, options, |raw| raw.deserialize::<T>()).await
}

/// Export a stream to a **new** JSONL file and return the number of complete
/// records written. An existing file is never overwritten.
///
/// Each record is serialized on Rayon with `simd_json`, then written with owned
/// asynchronous I/O, including short-write handling. Failure or cancellation may
/// leave a partial file; this is not atomic publication or durable `fsync`.
/// The typed record types write primitive JSON numbers whatever `serde_json`
/// features the build unifies; a `serde_json::Value` or `Number` inside a record
/// under its `arbitrary_precision` feature carries that crate's private number
/// object, so write typed records or serialize such values through your own
/// primitive-number wrapper.
pub async fn write<T>(path: impl AsRef<Path>, dataset: Dataset<T>) -> Result<u64>
where
    T: Serialize + Send + 'static,
{
    let path = path.as_ref();
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .await
        .with_context(|| format!("creating new JSONL file {}", path.display()))?;
    let mut encoded = dataset.map_rayon(1, |value| {
        let mut bytes = simd_json::to_vec(&value)?;
        bytes.push(b'\n');
        Ok(bytes)
    })?;
    let mut offset = 0u64;
    let mut records = 0u64;
    while let Some(bytes) = encoded.next().await {
        let mut bytes = bytes.with_context(|| format!("{}: encoding JSONL record {}", path.display(), records + 1))?;
        let mut written = 0;
        while written < bytes.len() {
            let (result, slice) = file.write_at(bytes.slice(written..), offset).await;
            bytes = slice.into_inner();
            let count = result.with_context(|| format!("{}: writing JSONL record {}", path.display(), records + 1))?;
            ensure!(
                count > 0,
                "{}: zero-length JSONL write before record completion",
                path.display()
            );
            written += count;
            offset = offset.checked_add(count as u64).context("JSONL byte offset overflow")?;
        }
        records = records.checked_add(1).context("JSONL record count overflow")?;
    }
    file.flush()
        .await
        .with_context(|| format!("flushing {}", path.display()))?;
    Ok(records)
}

impl<T: DeserializeOwned + Send + 'static> Dataset<T> {
    /// Load a caller-defined schema from JSONL; use [`Dataset::load`] for the
    /// built-in [`crate::TrainingRecord`] schema and automatic format selection.
    pub async fn jsonl(path: impl AsRef<Path>) -> Result<Self> {
        read(path).await
    }
}

impl<T: Serialize + Send + 'static> Dataset<T> {
    /// Write to a new JSONL file. See [`write()`] for partial-file semantics.
    pub async fn write_jsonl(self, path: impl AsRef<Path>) -> Result<u64> {
        write(path, self).await
    }
}
