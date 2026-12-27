//! The windows a mesh program decided, as the process that decides them writes them down.
//!
//! One file holds one epoch of a job: a header line, then one line for each window in the
//! order it was decided. A window's line is on disk before any process hears what the window
//! came to, so every window a process applied is in the file, and only the last one of a file
//! can be a window nobody applied.

use std::fs::{
    File,
    OpenOptions,
};
use std::io::{
    ErrorKind,
    Write as _,
};
use std::path::{
    Path,
    PathBuf,
};
use std::sync::Arc;

use anyhow::{
    Context,
    bail,
    ensure,
};
use clumsy_runtime::gang;
use serde::de::DeserializeOwned;
use serde::{
    Deserialize,
    Serialize,
};

use crate::{
    Result,
    StepControls,
};

const FORMAT: &str = "clumsy.train.windows";
const VERSION: u32 = 2;

/// Where a run of windows stands: how many windows were applied to the state, and how many
/// samples the windows that were decided have passed.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Position {
    /// The number of committed windows the state holds.
    pub version: u64,
    /// The index of the next sample no window has taken.
    pub cursor: u64,
}

/// What a window came to, as a log says it.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Decision {
    /// Every process applied the window.
    Commit,
    /// Nobody applied the window, and its samples are passed.
    Skip,
    /// Nobody applied the window, and its samples are taken again.
    Void,
}

impl From<gang::Verdict> for Decision {
    fn from(verdict: gang::Verdict) -> Self {
        match verdict {
            gang::Verdict::Commit => Self::Commit,
            gang::Verdict::Skip => Self::Skip,
            gang::Verdict::Void => Self::Void,
        }
    }
}

/// How a header writes the [base](gang::Base) of its epoch, which is the launcher's type:
/// its three fields by their names, and no other.
mod base {
    use serde::{
        Deserialize,
        Deserializer,
        Serialize,
        Serializer,
    };

    use super::gang::Base;

    #[derive(Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Written {
        epoch: u64,
        window: u64,
        token: Box<str>,
    }

    pub(super) fn serialize<S: Serializer>(base: &Option<Base>, to: S) -> Result<S::Ok, S::Error> {
        let written = base.as_ref().map(|base| Written {
            epoch: base.epoch,
            window: base.window,
            token: base.token.clone(),
        });
        written.serialize(to)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(from: D) -> Result<Option<Base>, D::Error> {
        let written = Option::<Written>::deserialize(from)?;
        Ok(written.map(|Written { epoch, window, token }| Base { epoch, window, token }))
    }
}

/// The first line of a log: what every window of the file starts from.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Header {
    format: Box<str>,
    version: u32,
    /// The epoch of the lineage the log is kept in: the job's, or the one a process alone
    /// began there.
    pub epoch: u64,
    /// The extents of the mesh along its replica, stage and slice axes.
    pub mesh: [u32; 3],
    /// Where the epoch started.
    pub start: Position,
    /// How many samples each replica takes in a window it has a term of.
    pub takes: Box<[u64]>,
    /// The checkpoint the epoch resumed from, which `start` is the position of. Without
    /// one the epoch started where the program did.
    #[serde(default, skip_serializing_if = "Option::is_none", with = "base")]
    pub base: Option<gang::Base>,
}

impl Header {
    pub(super) fn new(epoch: u64, mesh: [u32; 3], start: Position, takes: &[u64], base: Option<gang::Base>) -> Self {
        Self {
            format: FORMAT.into(),
            version: VERSION,
            epoch,
            mesh,
            start,
            takes: takes.into(),
            base,
        }
    }
}

/// One window, as it was decided.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Record<T> {
    /// The window's number, which is the pass its run was followed under.
    pub window: u64,
    pub generation: u64,
    /// The version of the state the window was computed from.
    pub state: u64,
    /// The index of the first sample the window takes.
    pub cursor: u64,
    /// The gangs the window was sealed with, each with its incarnation. A process alone has
    /// none.
    #[serde(default, skip_serializing_if = "<[_]>::is_empty")]
    pub sealed: Box<[[u64; 2]]>,
    /// The replicas the window has terms of, ascending, each with the number of samples it
    /// takes: the first takes them from the cursor, and each next one follows.
    pub cut: Box<[[u64; 2]]>,
    pub controls: StepControls<T>,
    pub verdict: Decision,
    /// The summed loss, counted once per reporting replica, and the number of samples it covers. A
    /// window that was not committed has none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loss: Option<(f64, u64)>,
}

impl<T> Record<T> {
    /// How many samples the window takes over every replica it has a term of.
    pub fn samples(&self) -> u64 {
        self.cut.iter().map(|[_, count]| count).sum()
    }

    /// Where a run stands once the window is decided.
    pub fn after(&self) -> Position {
        Position {
            version: self.state + u64::from(self.verdict == Decision::Commit),
            cursor: self.cursor
                + if self.verdict == Decision::Void {
                    0
                } else {
                    self.samples()
                },
        }
    }
}

/// One window that a checkpoint was taken in, as it ended. It leaves the version and the
/// cursor where they were.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Checkpointed {
    /// The number of the window, in the one sequence of the epoch's windows.
    pub window: u64,
    pub generation: u64,
    /// The version of the state the checkpoint is of.
    pub state: u64,
    /// The sample the checkpoint stands at.
    pub cursor: u64,
    /// The token of the window's mark in the lineage, or why the window has no mark.
    pub kept: core::result::Result<Box<str>, Box<str>>,
}

/// A line after the header.
#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(super) enum Line<T> {
    Window(Record<T>),
    /// A window that changed nothing. That it was opened says the window before it was
    /// heard, which the line before this one records when no other did.
    Checkpoint(Checkpointed),
    /// Every window above this line was heard by the processes that stood.
    Heard,
}

/// The name of the log of `epoch` in `directory`.
pub fn path(directory: &Path, epoch: u64) -> PathBuf {
    directory.join(format!("windows-{epoch}.jsonl"))
}

/// The end of a log that is being written.
pub(super) struct Writer {
    file: Arc<File>,
    path: PathBuf,
    /// A write or a sync failed: what the file holds is unknown, and nothing more is written.
    failed: bool,
}

impl Writer {
    /// Start the log of the header's epoch in `directory`. An epoch has one log, so a log that
    /// exists is another run's and is [refused](gang::Refusal): nothing is written into it.
    pub(super) fn create(directory: &Path, header: &Header) -> Result<Self> {
        let path = path(directory, header.epoch);
        let created = OpenOptions::new().append(true).create_new(true).open(&path);
        let file = match created {
            Ok(file) => file,
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {
                let reason = format!(
                    "{} exists: an epoch has one log, and this one is another run's",
                    path.display()
                );
                return Err(gang::Refusal::new(reason).into());
            }
            Err(error) => return Err(error).with_context(|| format!("create {}", path.display())),
        };
        let line = format!("{}\n", serde_json::to_string(header)?);
        let written = (&file).write_all(line.as_bytes()).and_then(|()| file.sync_all());
        written.with_context(|| format!("write {}", path.display()))?;
        File::open(directory)
            .and_then(|directory| directory.sync_all())
            .with_context(|| format!("sync {}", directory.display()))?;
        Ok(Self {
            file: Arc::new(file),
            path,
            failed: false,
        })
    }

    /// Append `line` and return once it is on disk. The write and the sync run off the thread
    /// that serves this process's routes. A failure is final: a sync that failed once says
    /// nothing true the next time.
    pub(super) async fn append<T: Serialize>(&mut self, line: &Line<T>) -> Result<()> {
        ensure!(
            !self.failed,
            "{} failed to take a line before, and takes no more",
            self.path.display()
        );
        let line = format!("{}\n", serde_json::to_string(line)?);
        let file = self.file.clone();
        // What the file holds is not known until the line is known to be on disk.
        self.failed = true;
        let written = move || (&*file).write_all(line.as_bytes()).and_then(|()| file.sync_data());
        let written = clumsy_runtime::run_blocking(written).await.and_then(|synced| synced);
        written.with_context(|| format!("write {}", self.path.display()))?;
        self.failed = false;
        Ok(())
    }
}

/// A log as it was read.
#[derive(Clone, Debug, PartialEq)]
pub struct Log<T> {
    /// The header, or nothing for a file that ends before its header does: the log of an
    /// epoch that decided no window.
    pub header: Option<Header>,
    /// The windows that a step was taken in, in the order they were decided.
    pub windows: Box<[Record<T>]>,
    /// The windows that a checkpoint was taken in, in the order they ended. Their numbers
    /// are in one sequence with those of `windows`.
    pub checkpoints: Box<[Checkpointed]>,
    /// Whether the process that wrote the log said that its last window was heard. Without
    /// that, the last window may be one that nobody applied.
    pub heard: bool,
}

impl<T: DeserializeOwned> Log<T> {
    /// Read the log at `path`.
    ///
    /// A last line without its end was never whole on disk, so its window was never heard,
    /// and it is dropped. Any other line that does not read is an error, and so is a window
    /// out of its sequence: each has the number after the last one's, and starts from where
    /// the last one left the version and the cursor. A log of another version of the format
    /// is an error too.
    pub fn read(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        // What follows the last line end is a line that was being written, and it may end
        // inside a character: only what is before it is read as text.
        let whole = bytes.iter().rposition(|byte| *byte == b'\n');
        let whole = whole.map_or(&[][..], |end| &bytes[..end]);
        let whole = core::str::from_utf8(whole).with_context(|| format!("{} is not text", path.display()))?;
        let mut lines = whole.split('\n');
        let mut log = Self {
            header: None,
            windows: Box::default(),
            checkpoints: Box::default(),
            heard: false,
        };
        let Some(first) = lines.next().filter(|first| !first.is_empty()) else {
            return Ok(log);
        };
        let header: Header = serde_json::from_str(first).with_context(|| format!("line 1 of {}", path.display()))?;
        ensure!(
            &*header.format == FORMAT && header.version == VERSION,
            "{} is not a log of windows this build reads",
            path.display()
        );
        let mut at = header.start;
        let mut next = None;
        let mut windows = Vec::new();
        let mut checkpoints = Vec::new();
        for (number, line) in lines.enumerate() {
            let line: Line<T> =
                serde_json::from_str(line).with_context(|| format!("line {} of {}", number + 2, path.display()))?;
            let (window, state, cursor) = match &line {
                Line::Window(window) => (window.window, window.state, window.cursor),
                Line::Checkpoint(kept) => (kept.window, kept.state, kept.cursor),
                Line::Heard => {
                    log.heard = true;
                    continue;
                }
            };
            let follows = next.is_none_or(|next| window == next);
            if !follows || state != at.version || cursor != at.cursor {
                bail!(
                    "line {} of {} is window {window} from version {state} and sample {cursor}, out of its sequence",
                    number + 2,
                    path.display(),
                );
            }
            next = Some(window + 1);
            match line {
                Line::Window(window) => {
                    at = window.after();
                    log.heard = false;
                    windows.push(window);
                }
                Line::Checkpoint(kept) => checkpoints.push(kept),
                Line::Heard => {}
            }
        }
        log.header = Some(header);
        log.windows = windows.into();
        log.checkpoints = checkpoints.into();
        Ok(log)
    }
}

impl<T> Log<T> {
    /// The log up to the window `base` names, a window of its epoch that was opened: the
    /// windows with a lower number, each of which was heard before that window could open.
    ///
    /// This is what an epoch that resumed from `base` was built on. Replayed, it ends at the
    /// position the checkpoint of that window holds. A base of another epoch than the log's
    /// is an error: an epoch that marked nothing hands on the base it resumed from itself,
    /// and the windows of its log are no part of what the next epoch was built on.
    pub fn below(self, base: &gang::Base) -> Result<Self> {
        let epoch = self.header.as_ref().map(|header| header.epoch);
        ensure!(
            epoch == Some(base.epoch),
            "the base is window {} of epoch {}, and the log is {}",
            base.window,
            base.epoch,
            epoch.map_or_else(
                || "of no epoch: it has no header".to_owned(),
                |epoch| format!("of epoch {epoch}")
            )
        );
        let window = base.window;
        let windows: Vec<_> = self
            .windows
            .into_iter()
            .filter(|record| record.window < window)
            .collect();
        let checkpoints: Vec<_> = self
            .checkpoints
            .into_iter()
            .filter(|kept| kept.window < window)
            .collect();
        Ok(Self {
            header: self.header,
            windows: windows.into(),
            checkpoints: checkpoints.into(),
            heard: true,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn window(number: u64, at: Position, verdict: Decision) -> Record<f64> {
        Record {
            window: number,
            generation: 0,
            state: at.version,
            cursor: at.cursor,
            sealed: [[0, 1], [1, 1]].into(),
            cut: [[0, 2], [1, 3]].into(),
            controls: StepControls {
                learning_rate: 0.1,
                weight_decay: 0.01,
            },
            verdict,
            loss: (verdict == Decision::Commit).then_some((1.5, 5)),
        }
    }

    #[clumsy_compute_macros::test]
    async fn a_log_reads_back_what_was_written_and_says_what_was_heard() {
        let directory = std::env::temp_dir().join(format!("clumsy-windows-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        let start = Position { version: 4, cursor: 40 };
        let base = gang::Base {
            epoch: 0,
            window: 9,
            token: "token".into(),
        };
        let header = Header::new(1, [2, 1, 2], start, &[2, 3], Some(base.clone()));
        // A header says its base as three named fields.
        let said = serde_json::to_string(&header).unwrap();
        assert!(
            said.ends_with(r#""base":{"epoch":0,"window":9,"token":"token"}}"#),
            "{said}"
        );
        assert_eq!(serde_json::from_str::<Header>(&said).unwrap(), header);
        let mut writer = Writer::create(&directory, &header).unwrap();
        let path = path(&directory, 1);
        // A header alone is an epoch that decided nothing.
        let read = Log::<f64>::read(&path).unwrap();
        assert_eq!(
            (read.header.as_ref(), read.windows.len(), read.heard),
            (Some(&header), 0, false)
        );

        // A void window leaves the version and the cursor, a skip moves the cursor, a commit both.
        let mut at = start;
        let mut written = Vec::new();
        for (number, verdict) in (0..).zip([Decision::Void, Decision::Skip, Decision::Commit]) {
            let window = window(number, at, verdict);
            at = window.after();
            writer.append(&Line::Window(window.clone())).await.unwrap();
            written.push(window);
        }
        assert_eq!(at, Position { version: 5, cursor: 50 });
        let read = Log::<f64>::read(&path).unwrap();
        assert_eq!((&*read.windows, read.heard), (&*written, false));
        writer.append(&Line::<f64>::Heard).await.unwrap();
        assert!(Log::<f64>::read(&path).unwrap().heard);

        // A line that was being written when the process ended is dropped, with whatever it held.
        let whole = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, format!("{whole}{{\"kind\":\"window\",\"window\":3")).unwrap();
        let read = Log::<f64>::read(&path).unwrap();
        assert_eq!((&*read.windows, read.heard), (&*written, true));
        // So is one that ended inside a character.
        let mut torn = format!("{whole}{{\"kind\":\"checkpoint\",\"kept\":{{\"Err\":\"").into_bytes();
        torn.push("é".as_bytes()[0]);
        std::fs::write(&path, torn).unwrap();
        let read = Log::<f64>::read(&path).unwrap();
        assert_eq!((&*read.windows, read.heard), (&*written, true));
        // A window after the line says nothing of whether it was heard.
        let next = serde_json::to_string(&Line::Window(window(3, at, Decision::Commit))).unwrap();
        std::fs::write(&path, format!("{whole}{next}\n")).unwrap();
        let read = Log::<f64>::read(&path).unwrap();
        assert_eq!((read.windows.len(), read.heard), (4, false));

        // A window out of its sequence is an error: in its number, its version or its cursor.
        for (number, from) in [(4, at), (3, start), (3, Position { cursor: 0, ..at })] {
            let stray = serde_json::to_string(&Line::Window(window(number, from, Decision::Commit))).unwrap();
            std::fs::write(&path, format!("{whole}{stray}\n")).unwrap();
            let told = Log::<f64>::read(&path).unwrap_err().to_string();
            assert!(told.contains("out of its sequence"), "{told}");
        }
        // So is a line that does not read and is not the last, and a field nobody knows.
        std::fs::write(&path, format!("{whole}{{\"kind\":\"window\"\n{next}\n")).unwrap();
        assert!(Log::<f64>::read(&path).is_err());
        std::fs::write(&path, whole.replace("\"epoch\":1", "\"epoch\":1,\"more\":null")).unwrap();
        assert!(Log::<f64>::read(&path).is_err());
        // A log of another version of the format is not read as this one.
        assert!(whole.contains("\"version\":2"), "{whole}");
        std::fs::write(&path, whole.replace("\"version\":2", "\"version\":1")).unwrap();
        let told = Log::<f64>::read(&path).unwrap_err().to_string();
        assert!(told.contains("not a log of windows this build reads"), "{told}");

        // A checkpoint takes a number in the sequence and leaves the position and what was
        // heard as they were. A window after it clears what was heard as any does.
        let kept = |number: u64, at: Position, kept: core::result::Result<&str, &str>| Checkpointed {
            window: number,
            generation: 0,
            state: at.version,
            cursor: at.cursor,
            kept: kept.map(Into::into).map_err(Into::into),
        };
        let line = |line: &Line<f64>| serde_json::to_string(line).unwrap();
        let (third, fourth) = (kept(3, at, Ok("mark")), kept(4, at, Err("a part was not written")));
        let after = window(5, at, Decision::Commit);
        let checkpointed = format!(
            "{whole}{}\n{}\n",
            line(&Line::Checkpoint(third.clone())),
            line(&Line::Checkpoint(fourth.clone()))
        );
        std::fs::write(&path, &checkpointed).unwrap();
        let read = Log::<f64>::read(&path).unwrap();
        assert_eq!((&*read.windows, read.heard), (&*written, true));
        assert_eq!(*read.checkpoints, [third.clone(), fourth.clone()]);
        std::fs::write(&path, format!("{checkpointed}{}\n", line(&Line::Window(after.clone())))).unwrap();
        let read = Log::<f64>::read(&path).unwrap();
        assert_eq!((read.windows.len(), read.checkpoints.len(), read.heard), (4, 2, false));
        // What is below a window is what was decided before it opened, all of it heard.
        let of = |window| gang::Base {
            epoch: 1,
            window,
            token: "mark".into(),
        };
        let below = read.clone().below(&of(4)).unwrap();
        assert_eq!(
            (&*below.windows, &*below.checkpoints, below.heard),
            (&*written, &[third][..], true)
        );
        assert_eq!(read.clone().below(&of(9)).unwrap().windows.len(), 4);
        assert_eq!(read.clone().below(&of(0)).unwrap().windows.len(), 0);
        // The log of an epoch is cut at a window of that epoch: the base this epoch resumed
        // from is a window of another.
        let Err(told) = read.below(&base) else {
            panic!("a base of another epoch");
        };
        assert!(
            told.to_string()
                .contains("window 9 of epoch 0, and the log is of epoch 1"),
            "{told}"
        );
        // A checkpoint out of its sequence is an error as a window is.
        for stray in [kept(4, at, Ok("mark")), kept(3, start, Ok("mark"))] {
            std::fs::write(&path, format!("{whole}{}\n", line(&Line::Checkpoint(stray)))).unwrap();
            let told = Log::<f64>::read(&path).unwrap_err().to_string();
            assert!(told.contains("out of its sequence"), "{told}");
        }

        // A file that ends inside its header, or holds nothing, is an epoch of no windows.
        for torn in ["", "{\"format\":\"clumsy.train"] {
            std::fs::write(&path, torn).unwrap();
            let read = Log::<f64>::read(&path).unwrap();
            assert_eq!((read.header, read.windows.len(), read.heard), (None, 0, false));
        }

        // A log that exists is another run's, and starting again would meet it again.
        let again = Writer::create(&directory, &header).err().unwrap();
        assert!(again.is::<gang::Refusal>(), "{again:#}");
        std::fs::remove_dir_all(&directory).unwrap();
    }
}
