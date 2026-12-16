//! Parallel line parsing for immutable memory-mapped files.
//!
//! This explicit full-collection path is useful for callers that own a stable
//! local file. For bounded asynchronous JSONL training input, use
//! [`crate::jsonl`] instead. Mapped-byte access and partitioning can page fault;
//! [`MmapLineParser::collect_parallel_auto_async`] keeps them on Rayon and sizes
//! its partition budget from the unread bytes and available CPU parallelism.

use anyhow::{
    Context,
    Result,
    ensure,
};
use memmap2::Mmap;
use rayon::prelude::*;
use std::{
    fs::File,
    path::Path,
    sync::Arc,
};

/// A clonable cursor over whole physical lines in a shared read-only mapping.
///
/// Spaces and empty lines are preserved. LF and an immediately preceding CR are
/// removed; an unterminated final line is returned once, including a final CR.
/// Offsets are absolute within the mapping. Partitions cover only unread input.
#[derive(Clone, Debug)]
pub struct MmapLines {
    backing: Option<Arc<Mmap>>,
    cursor: usize,
    region_start: usize,
    region_end: usize,
    first_line: usize,
    next_line_number: usize,
}

impl MmapLines {
    /// Map a stable file. Empty files produce an empty cursor without a mapping.
    /// Opening and accessing mapped pages are synchronous.
    ///
    /// # Safety
    ///
    /// The caller must ensure that the file is not modified or truncated for
    /// the lifetime of every clone, partition and outstanding parser job. This
    /// includes jobs that continue after their awaiting future is dropped.
    /// A read-only mapping does not protect against writes by other processes.
    pub unsafe fn new(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path).with_context(|| format!("opening mmap input {}", path.display()))?;
        if file.metadata()?.len() == 0 {
            return Ok(Self::empty());
        }
        // SAFETY: the caller guarantees stability until all mapping owners die.
        let backing = unsafe { Mmap::map(&file) }.with_context(|| format!("mapping input {}", path.display()))?;
        Ok(Self::from_raw(backing))
    }

    /// Adopt a mapping whose construction has already established its safety.
    /// Its existing file-stability obligation continues across all clones/jobs.
    pub fn from_raw(backing: Mmap) -> Self {
        Self {
            region_end: backing.len(),
            backing: Some(Arc::new(backing)),
            ..Self::empty()
        }
    }

    fn empty() -> Self {
        Self {
            backing: None,
            cursor: 0,
            region_start: 0,
            region_end: 0,
            first_line: 1,
            next_line_number: 1,
        }
    }

    /// Return to this cursor's own region start, including on a partition.
    pub fn reset(&mut self) {
        self.cursor = self.region_start;
        self.next_line_number = self.first_line;
    }

    /// Skip physical lines, without decoding UTF-8 or invoking a parser.
    pub fn skip(&mut self, count: usize) {
        for _ in 0..count {
            if self.next_range().is_none() {
                break;
            }
        }
    }

    fn automatic_parallelism(&self) -> usize {
        let unread_len = self.region_end - self.cursor;
        let max_parallelism = (unread_len / (64 * 1024)).max(1);
        let cpu_limit = std::thread::available_parallelism().map_or(1, |count| count.get());
        max_parallelism.min(cpu_limit)
    }

    /// Automatically partition the unread suffix using one partition per
    /// complete 64 KiB, clamped to at least one and capped by
    /// [`std::thread::available_parallelism`]. A failed CPU query uses one.
    ///
    /// This is a count limit, not a minimum size for every line-aligned region.
    /// Long lines can produce fewer partitions; empty input produces none.
    /// Use [`Self::partition`] to override the automatic count limit.
    pub fn partition_auto(&self) -> Result<Vec<Self>> {
        self.partition(self.automatic_parallelism())
    }

    /// Split unread input into at most `parallelism` ordered, nonempty regions.
    ///
    /// Zero is rejected. Each cut follows a newline; one long line remains one
    /// partition. No power-of-two rounding or allocation proportional to an
    /// unattainable partition count is performed. This cursor is unchanged.
    pub fn partition(&self, parallelism: usize) -> Result<Vec<Self>> {
        ensure!(parallelism > 0, "mmap parallelism must be nonzero");
        if self.cursor == self.region_end {
            return Ok(Vec::new());
        }
        let bytes = self.backing.as_ref().expect("nonempty mapping");
        let target = (self.region_end - self.cursor).div_ceil(parallelism);
        let mut start = self.cursor;
        let mut line = self.next_line_number;
        let mut partitions = Vec::new();
        while start < self.region_end {
            let candidate = start.saturating_add(target);
            let end = if partitions.len() + 1 < parallelism && candidate < self.region_end {
                if bytes[candidate - 1] == b'\n' {
                    candidate
                } else {
                    clumsy_simd::memchr::memchr(b'\n', &bytes[candidate..self.region_end])
                        .map_or(self.region_end, |offset| candidate + offset + 1)
                }
            } else {
                self.region_end
            };
            partitions.push(Self {
                backing: self.backing.clone(),
                cursor: start,
                region_start: start,
                region_end: end,
                first_line: line,
                next_line_number: line,
            });
            line += clumsy_simd::memchr::count(b'\n', &bytes[start..end]);
            start = end;
        }
        Ok(partitions)
    }

    /// Split the unread region near its middle, if a line boundary permits it.
    pub fn split_half(self) -> (Self, Option<Self>) {
        let mut parts = self.partition(2).expect("two is nonzero").into_iter();
        (parts.next().unwrap_or(self), parts.next())
    }

    fn next_range(&mut self) -> Option<(usize, usize)> {
        if self.cursor == self.region_end {
            return None;
        }
        let start = self.cursor;
        let bytes = self.backing.as_ref().expect("nonempty mapping");
        let end = match clumsy_simd::memchr::memchr(b'\n', &bytes[start..self.region_end]) {
            Some(offset) => {
                let end = start + offset;
                self.cursor = end + 1;
                if end > start && bytes[end - 1] == b'\r' {
                    end - 1
                } else {
                    end
                }
            }
            None => {
                self.cursor = self.region_end;
                self.region_end
            }
        };
        self.next_line_number += 1;
        Some((start, end))
    }

    /// Read one physical line without UTF-8 validation.
    pub fn next_line_raw(&mut self) -> Option<&[u8]> {
        let (start, end) = self.next_range()?;
        Some(&self.backing.as_ref().expect("nonempty mapping")[start..end])
    }

    /// Read UTF-8, reporting invalid bytes once instead of silently ending input.
    /// An error exhausts this cursor until it is explicitly reset.
    pub fn next_line(&mut self) -> Option<Result<&str>> {
        let line = self.next_line_number;
        let (start, end) = self.next_range()?;
        let bytes = &self.backing.as_ref().expect("nonempty mapping")[start..end];
        match clumsy_simd::utf8::from_utf8(bytes) {
            Ok(text) => Some(Ok(text)),
            Err(error) => {
                self.cursor = self.region_end;
                Some(Err(error).with_context(|| format!("mmap UTF-8 line {line} (byte {start})")))
            }
        }
    }

    /// Attach a fallible parser; `Ok(None)` deliberately filters a line.
    pub fn make_parser<T, F>(&self, parser: F) -> MmapLineParser<F>
    where
        F: FnMut(&str) -> Result<Option<T>>,
    {
        MmapLineParser {
            lines: self.clone(),
            parser,
            failed: false,
        }
    }
}

/// A line parser with clonable per-partition state and ordered parallel output.
///
/// Parser failures and invalid UTF-8 are terminal and yielded once as errors.
/// `reset` resets the cursor and failure flag, not the user's mutable closure.
#[derive(Clone)]
pub struct MmapLineParser<F> {
    lines: MmapLines,
    parser: F,
    failed: bool,
}

impl<F> MmapLineParser<F> {
    /// Open a mapped parser. See [`MmapLines::new`] for synchronous I/O behavior.
    ///
    /// # Safety
    /// The file must remain unmodified/untruncated until every parser clone and
    /// outstanding job has finished, including jobs whose awaiters were dropped.
    pub unsafe fn new<T>(path: impl AsRef<Path>, parser: F) -> Result<Self>
    where
        F: FnMut(&str) -> Result<Option<T>>,
    {
        // SAFETY: the caller accepts the mapping's full lifetime obligation.
        Ok(unsafe { MmapLines::new(path) }?.make_parser(parser))
    }

    pub fn skip_lines(&mut self, count: usize) {
        self.lines.skip(count);
    }

    pub fn reset(&mut self) {
        self.lines.reset();
        self.failed = false;
    }

    /// Clone parsers for the unread regions. Named separately from
    /// [`Iterator::partition`], which divides already-parsed items by predicate.
    pub fn partitions(&self, parallelism: usize) -> Result<Vec<Self>>
    where
        F: Clone,
    {
        ensure!(parallelism > 0, "mmap parallelism must be nonzero");
        if self.failed {
            return Ok(Vec::new());
        }
        Ok(self
            .lines
            .partition(parallelism)?
            .into_iter()
            .map(|lines| Self {
                lines,
                parser: self.parser.clone(),
                failed: false,
            })
            .collect())
    }

    /// Parse the unread suffix in parallel and append it in file order.
    ///
    /// This is full collection: all decoded records are retained. On failure,
    /// the earliest failing partition in file order is reported and `output`
    /// stays unchanged. The original parser's cursor/state is unchanged.
    pub fn collect_parallel<T>(&self, parallelism: usize, output: &mut Vec<T>) -> Result<()>
    where
        T: Send,
        F: Clone + Send + FnMut(&str) -> Result<Option<T>>,
    {
        let partitions = self.partitions(parallelism)?;
        // The partitions are parsed where the caller's Rayon work goes, not
        // in whichever pool Rayon would pick for a thread outside one.
        let parsed = clumsy_runtime::PoolSelector::Inherit.install(|| {
            partitions
                .into_par_iter()
                .map(|parser| parser.collect::<Result<Vec<T>>>())
                .collect::<Vec<_>>()
        })?;
        let rows = parsed.into_iter().collect::<Result<Vec<_>>>()?;
        output.extend(rows.into_iter().flatten());
        Ok(())
    }

    /// Append ordered output using the automatic count limit described by
    /// [`MmapLines::partition_auto`]. Full-collection, error and cursor semantics
    /// are identical to [`Self::collect_parallel`].
    pub fn collect_parallel_auto<T>(&self, output: &mut Vec<T>) -> Result<()>
    where
        T: Send,
        F: Clone + Send + FnMut(&str) -> Result<Option<T>>,
    {
        self.collect_parallel(self.lines.automatic_parallelism(), output)
    }

    /// Perform full collection on Rayon, including mapped-page access and
    /// partition scans. Uses no Clumsy file worker and needs no Clumsy runtime.
    /// Dropping this future cannot interrupt an already-running parser.
    pub async fn collect_parallel_async<T>(self, parallelism: usize) -> Result<Vec<T>>
    where
        T: Send + 'static,
        F: Clone + Send + 'static + FnMut(&str) -> Result<Option<T>>,
    {
        ensure!(parallelism > 0, "mmap parallelism must be nonzero");
        clumsy_runtime::spawn_rayon(move || {
            let mut output = Vec::new();
            self.collect_parallel(parallelism, &mut output)?;
            Ok(output)
        })
        .await?
    }

    /// Perform full collection on Rayon with the automatic count limit from
    /// [`MmapLines::partition_auto`]. Mapped-page access, cancellation and runtime
    /// requirements are identical to [`Self::collect_parallel_async`].
    pub async fn collect_parallel_auto_async<T>(self) -> Result<Vec<T>>
    where
        T: Send + 'static,
        F: Clone + Send + 'static + FnMut(&str) -> Result<Option<T>>,
    {
        let parallelism = self.lines.automatic_parallelism();
        self.collect_parallel_async(parallelism).await
    }
}

impl<T, F: FnMut(&str) -> Result<Option<T>>> Iterator for MmapLineParser<F> {
    type Item = Result<T>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.failed {
            return None;
        }
        loop {
            let number = self.lines.next_line_number;
            let offset = self.lines.cursor;
            let result = match self.lines.next_line()? {
                Ok(line) => (self.parser)(line).with_context(|| format!("mmap parser line {number} (byte {offset})")),
                Err(error) => Err(error),
            };
            match result {
                Ok(Some(item)) => return Some(Ok(item)),
                Ok(None) => continue,
                Err(error) => {
                    self.failed = true;
                    return Some(Err(error));
                }
            }
        }
    }
}
