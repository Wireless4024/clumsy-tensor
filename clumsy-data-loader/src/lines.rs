//! Native owned asynchronous line framing for local text and JSONL files.

use crate::dataset::Dataset;
use anyhow::{
    Context as _,
    Result,
    ensure,
};
use clumsy_runtime::{
    AsyncReadAt,
    fs::File,
};
use futures_util::{
    Stream,
    stream,
};
use std::{
    path::{
        Path,
        PathBuf,
    },
    pin::Pin,
    task::{
        Context,
        Poll,
    },
};

/// One physical line, with its original position in the input file.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Line {
    /// Bytes excluding LF and, for CRLF, the CR immediately before LF.
    /// A final CR without LF is ordinary content. UTF-8 decoding belongs to
    /// callers; byte framing also handles a code point split across reads.
    pub bytes: Vec<u8>,
    /// One-based physical line number, including blank lines.
    pub number: u64,
    /// Zero-based file byte offset of the first byte, before stripping CRLF.
    pub byte_offset: u64,
}

/// Allocation and record limits for [`Lines`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LineOptions {
    /// Read-buffer capacity. Defaults to 64 KiB and must be nonzero.
    pub chunk_bytes: usize,
    /// Maximum bytes before LF, including a CR in CRLF. Defaults to 8 MiB.
    /// Oversized records fail before their full contents are accumulated.
    pub max_record_bytes: usize,
}

impl Default for LineOptions {
    fn default() -> Self {
        Self {
            chunk_bytes: 64 * 1024,
            max_record_bytes: 8 * 1024 * 1024,
        }
    }
}

impl LineOptions {
    fn validate(self) -> Result<()> {
        ensure!(self.chunk_bytes > 0, "line read chunk size must be nonzero");
        ensure!(self.max_record_bytes > 0, "maximum line size must be nonzero");
        Ok(())
    }
}

/// Ordered asynchronous lines using the active runtime's owned file backend.
///
/// Empty lines are yielded. A final unterminated line is yielded once; a final
/// newline does not invent another empty line. Errors are terminal. Pending I/O
/// and partial bytes belong to the stream, so cancelling `next()` preserves its
/// exact position. Dropping the stream abandons pending reads under the runtime's
/// normal owned-I/O cancellation contract.
pub struct Lines {
    inner: Dataset<Line>,
}

impl Lines {
    /// Open a local file asynchronously. No synchronous adapter is selected.
    pub async fn open(path: impl AsRef<Path>, options: LineOptions) -> Result<Self> {
        options.validate()?;
        let path = path.as_ref().to_owned();
        let file = File::open(&path)
            .await
            .with_context(|| format!("opening {}", path.display()))?;
        let state = LineState {
            file,
            path,
            options,
            chunk: Vec::with_capacity(options.chunk_bytes),
            position: 0,
            read_offset: 0,
            line_start: 0,
            number: 1,
            partial: Vec::new(),
            eof: false,
        };
        let inner = Dataset::from_stream(stream::try_unfold(state, |mut state| async move {
            match state.read_line().await? {
                Some(line) => Ok(Some((line, state))),
                None => Ok(None),
            }
        }));
        Ok(Self { inner })
    }

    /// Await a physical line without moving pending read state out of the stream.
    pub async fn next(&mut self) -> Option<Result<Line>> {
        self.inner.next().await
    }
}

impl Stream for Lines {
    type Item = Result<Line>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.get_mut().inner).poll_next(cx)
    }
}

struct LineState {
    file: File,
    path: PathBuf,
    options: LineOptions,
    chunk: Vec<u8>,
    position: usize,
    read_offset: u64,
    line_start: u64,
    number: u64,
    partial: Vec<u8>,
    eof: bool,
}

impl LineState {
    fn append(&mut self, end: usize) -> Result<()> {
        let length = self.partial.len().checked_add(end - self.position);
        ensure!(
            length.is_some_and(|length| length <= self.options.max_record_bytes),
            "{}: line {} at byte {} exceeds maximum record size {} bytes",
            self.path.display(),
            self.number,
            self.line_start,
            self.options.max_record_bytes,
        );
        self.partial.extend_from_slice(&self.chunk[self.position..end]);
        self.position = end;
        Ok(())
    }

    fn finish_line(&mut self, newline: bool) -> Result<Line> {
        let mut bytes = std::mem::take(&mut self.partial);
        if newline && bytes.last() == Some(&b'\r') {
            bytes.pop();
        }
        let line = Line {
            bytes,
            number: self.number,
            byte_offset: self.line_start,
        };
        self.number = self.number.checked_add(1).context("physical line number overflow")?;
        self.line_start = self.read_offset - (self.chunk.len() - self.position) as u64;
        Ok(line)
    }

    async fn read_line(&mut self) -> Result<Option<Line>> {
        loop {
            if let Some(relative) = clumsy_simd::memchr::memchr(b'\n', &self.chunk[self.position..]) {
                self.append(self.position + relative)?;
                self.position += 1;
                return self.finish_line(true).map(Some);
            }
            self.append(self.chunk.len())?;
            if self.eof {
                return if self.partial.is_empty() {
                    Ok(None)
                } else {
                    self.finish_line(false).map(Some)
                };
            }
            let mut chunk = std::mem::take(&mut self.chunk);
            chunk.clear();
            let (result, chunk) = self.file.read_at(chunk, self.read_offset).await;
            self.chunk = chunk;
            self.position = 0;
            let count = result.with_context(|| {
                format!(
                    "reading {} near line {} at byte {}",
                    self.path.display(),
                    self.number,
                    self.read_offset
                )
            })?;
            self.chunk.truncate(count);
            self.read_offset = self
                .read_offset
                .checked_add(count as u64)
                .context("file byte offset overflow")?;
            self.eof = count == 0;
        }
    }
}
