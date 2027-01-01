//! Export a finite fastrace recording to Perfetto. No device, SDK or global reporter
//! installation is involved in the conversion. For longer runs, stream JSON Lines
//! and use [`Recording::read`] after the job instead of retaining spans in memory.
use fastrace::collector::{
    Reporter,
    SpanRecord,
};
use std::{
    io::{
        self,
        Write,
    },
    sync::{
        Arc,
        Mutex,
        Weak,
    },
};

mod file;
#[cfg(test)]
mod tests;
mod timeline;
mod wire;

/// The receiving end of [`capture`]. Dropping it stops retention even if fastrace
/// still owns the reporter.
pub struct Capture(Arc<Mutex<Vec<SpanRecord>>>);

/// Collect the original span batches, including events and links, until [`Capture::finish`].
/// Install the reporter once, for example with [`super::TraceProbe::reporter`].
/// The caller chooses the fastrace configuration and enables collection.
pub fn capture() -> (impl Reporter, Capture) {
    struct Sink(Weak<Mutex<Vec<SpanRecord>>>);
    impl Reporter for Sink {
        fn report(&mut self, spans: Vec<SpanRecord>) {
            if let Some(records) = self.0.upgrade() {
                records.lock().unwrap().extend(spans);
            }
        }
    }
    let capture = Capture(Arc::default());
    (Sink(Arc::downgrade(&capture.0)), capture)
}

impl Capture {
    /// Call on the application thread **after** draining device work and closing
    /// the last root. A reporter batch is not a trace boundary: flush first so the
    /// last root and any late children reach the same recording.
    pub fn finish(self) -> Recording {
        fastrace::flush();
        let spans = std::mem::take(&mut *self.0.lock().unwrap());
        Recording {
            processes: Box::new([Process::new("local", spans)]),
        }
    }
}

/// A complete set of raw spans. The same recording can be written more than once.
pub struct Recording {
    processes: Box<[Process]>,
}

struct Process {
    label: Box<str>,
    spans: Box<[SpanRecord]>,
}

impl Recording {
    /// Write a native `.pftrace` to a byte buffer or another writer. The encoder
    /// uses neither files nor the environment. The caller owns any buffered flush.
    pub fn write_to(&self, writer: &mut impl Write) -> io::Result<()> {
        let timeline = timeline::Timeline::build(&self.processes)?;
        wire::write(&timeline, writer)
    }
}

fn property<'a>(span: &'a SpanRecord, key: &str) -> Option<&'a str> {
    span.properties.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_ref())
}

impl Process {
    fn new(name: &str, spans: Vec<SpanRecord>) -> Self {
        // The launcher has spans about many incarnations. Only a member carries
        // its own slot alongside its gang identity. Keep the file identity too:
        // the same slot can be occupied by more than one process over a job.
        let member = spans.iter().find_map(|span| {
            Some(format!(
                "slot {} · gang {} · epoch {} · incarnation {} · {name}",
                property(span, "slot")?,
                property(span, "gang")?,
                property(span, "epoch")?,
                property(span, "incarnation")?,
            ))
        });
        Self {
            label: member.map_or_else(|| name.into(), String::into_boxed_str),
            spans: spans.into_boxed_slice(),
        }
    }
}
