//! Shared GPU recording format. Neither a driver nor a profiling SDK belongs
//! on the reporter thread (or on a machine reading the trace).
use fastrace::collector::SpanRecord;
use std::{
    fs::File,
    io::{
        self,
        Write,
    },
    path::Path,
};

/// Span names and property keys shared by producers and readers. Quantities
/// in the fastrace records are decimal text, not native binary fields.
pub mod record {
    /// Ordered native names: active, then elapsed. Also the keys for raw cycle counts.
    pub const CUDA_CYCLES: [&std::ffi::CStr; 2] = [c"gr__cycles_active.avg", c"gr__cycles_elapsed.avg"];
    pub const HIP_CYCLES: [&std::ffi::CStr; 2] = [c"GRBM_GUI_ACTIVE", c"GRBM_COUNT"];
    pub const COMPLETION: &str = "gpu.completion";
    pub const ACTIVITY: &str = "gpu.activity";
    pub const COUNTER: &str = "gpu.counter";
    pub const COUNTERS: &str = "gpu.counters";
    pub const ACTIVE_PCT: &str = "gpu.active_cycles_pct";
    pub const CLOCK: &str = "gpu.clock";
    pub const COVERAGE: &str = "gpu.coverage";
    pub const LOSS: &str = "gpu.loss";
    pub const PROVIDER: &str = "gpu.provider";
    pub const SUBMISSION: &str = "gpu.submission";
    pub const CORRELATION: &str = "gpu.correlation";
    pub const CLOCK_ID: &str = "gpu.clock_id";
    pub const START_NS: &str = "gpu.start_ns";
    pub const END_NS: &str = "gpu.end_ns";
    pub const START_UNIX_NS: &str = "gpu.start_unix_ns";
    pub const END_UNIX_NS: &str = "gpu.end_unix_ns";
    pub const BACKEND: &str = "gpu.backend";
    pub const DEVICE: &str = "gpu.device";
    pub const OWNER: &str = "gpu.owner";
    pub const STREAM: &str = "gpu.stream";
    pub const OPERATION: &str = "gpu.operation";
    pub const KIND: &str = "gpu.kind";
    pub const DIRECTION: &str = "gpu.direction";
    pub const BYTES: &str = "gpu.bytes";
    pub const STATUS: &str = "gpu.status";
    pub const ERROR: &str = "gpu.error";
    pub const ELAPSED_NS: &str = "gpu.elapsed_ns";
}

const MAGIC: &[u8; 8] = b"CLMSYGPU";
const VERSION: u32 = 1;
const ROW: usize = 112;

/// A single JSON Lines reporter's dense `.gpu` index. Each row is independently
/// addressable; inline values survive an unavailable, lost or truncated file.
#[derive(Default)]
pub struct Attachment {
    file: Option<io::Result<File>>,
    offset: u64,
}

impl Attachment {
    /// Append detail for a native interval and expose its reference only to
    /// the file serializer, not to any reporter receiving the original batch.
    /// Use one attachment per JSONL path. No file opens for ordinary spans.
    pub fn with_detail<T>(&mut self, path: &Path, span: &mut SpanRecord, write: impl FnOnce(&SpanRecord) -> T) -> T {
        if !matches!(span.name.as_ref(), record::ACTIVITY | record::COUNTER) {
            return write(span);
        }
        let link = encode(span).and_then(|row| self.append(path, &row)).map_or_else(
            || "unavailable".into(),
            |offset| format!("v{VERSION}:{offset}:{ROW}").into(),
        );
        span.properties.push(("gpu.detail".into(), link));
        let result = write(span);
        span.properties.pop();
        result
    }

    fn append(&mut self, path: &Path, row: &[u8; ROW]) -> Option<u64> {
        let file = self.file.get_or_insert_with(|| {
            let mut name = path.as_os_str().to_owned();
            name.push(".gpu");
            let mut file = File::create_new(name)?;
            file.write_all(MAGIC)?;
            file.write_all(&VERSION.to_le_bytes())?;
            file.write_all(&(ROW as u32).to_le_bytes())?;
            self.offset = 16;
            Ok(file)
        });
        // No deferred flush: never publish a link before writing the entire
        // row. A partial write disables this sink without disabling JSONL.
        if let Err(error) = file.as_mut().ok()?.write_all(row) {
            *file = Err(error);
            return None;
        }
        let offset = self.offset;
        self.offset += ROW as u64;
        Some(offset)
    }
}

fn encode(span: &SpanRecord) -> Option<[u8; ROW]> {
    use record::*;
    let get = |key: &str| span.properties.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_ref());
    let number = |key| get(key)?.parse::<u64>().ok();
    let (provider, metrics) = match get(PROVIDER)? {
        "cupti" => (1u32, CUDA_CYCLES),
        "rocprofiler-sdk" => (2, HIP_CYCLES),
        _ => return None,
    };
    let mut detail = [0u64; 6];
    let kind: u32 = if span.name == COUNTER {
        for (slot, key) in detail.iter_mut().zip(metrics) {
            *slot = get(key.to_str().ok()?)?.parse::<f64>().ok()?.to_bits();
        }
        3
    } else {
        detail[0] = number(SUBMISSION)?;
        detail[1] = number(CORRELATION)?;
        let kind = match get(KIND)? {
            "kernel" => 1,
            "transfer" => 2,
            _ => return None,
        };
        let keys: &[&str] = match (provider, kind) {
            (1, _) => &["cupti.device", "cupti.context", "cupti.stream"],
            (_, 1) => &[
                "rocprofiler.agent",
                "rocprofiler.queue",
                "rocprofiler.kernel",
                "rocprofiler.dispatch",
            ],
            _ => &["rocprofiler.src_agent", "rocprofiler.dst_agent"],
        };
        for (slot, key) in detail[2..].iter_mut().zip(keys) {
            *slot = number(key)?;
        }
        if kind == 2 {
            detail[5] = number(BYTES)?;
        }
        kind
    };
    let mut row = [0; ROW];
    row[..4].copy_from_slice(&kind.to_le_bytes());
    row[4..8].copy_from_slice(&provider.to_le_bytes());
    row[8..16].copy_from_slice(&number(DEVICE)?.to_le_bytes());
    row[16..32].copy_from_slice(&span.trace_id.0.to_le_bytes());
    let common = [
        span.span_id.0,
        number(CLOCK_ID).unwrap_or(0),
        number(START_NS)?,
        number(END_NS)?,
    ];
    let (words, _) = row[32..].as_chunks_mut::<8>();
    for (bytes, value) in words.iter_mut().zip(common.into_iter().chain(detail)) {
        *bytes = value.to_le_bytes();
    }
    Some(row)
}
