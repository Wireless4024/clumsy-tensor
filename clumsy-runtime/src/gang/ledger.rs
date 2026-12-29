//! The ledger of a lineage: which epochs of a job began in a directory, and which windows of
//! them are complete.
//!
//! A lineage is the directory a job keeps what it resumes from in. Its ledger is flat names
//! in the root of that directory, each a file of one line of [`Entries`] text:
//!
//! - `start-<epoch>` is the record of an epoch. The launcher that began the epoch wrote it before any member of the
//!   epoch started. It names the base of the epoch, the complete window the epoch resumes from, when it has one.
//! - `done-<epoch>-<window>` is the mark of a complete window. It holds a token whoever completed the window chose. The
//!   ledger hands tokens on and never reads what they name. An epoch marks its windows while it is the last one that
//!   began.
//!
//! A name is linked into place once and never written again, and the ledger removes nothing
//! but the pending file it linked a name from. A number in a name counts in canonical decimal
//! form only: `start-07` is not a record. What is newest is computed from the names each time
//! it is asked for, so nothing points at a window that is not there.
//!
//! The directory is on a filesystem that links a file under a second name. Where this says a
//! name is durable, the root was synced after the name was linked. That is so on Unix. Elsewhere
//! a directory cannot be opened to be synced, and a name is as durable as the filesystem makes it.

use std::{
    fs::{
        self,
        File,
        OpenOptions,
    },
    io::{
        self,
        Write,
    },
    path::Path,
    process,
    sync::atomic::{
        AtomicU64,
        Ordering,
    },
};

use super::{
    Entries,
    refuse,
};

/// What a record says it is.
const FORMAT: &str = "clumsy.lineage.v1";

/// Tells the pending files of one process apart.
static PENDING: AtomicU64 = AtomicU64::new(0);

/// Sync the names of published records. Outside Unix a directory cannot
/// generally be opened for syncing; the filesystem determines durability.
pub fn sync_directory(directory: &Path) -> io::Result<()> {
    if cfg!(unix) {
        File::open(directory)?.sync_all()?;
    }
    Ok(())
}

fn write_synced(file: &mut File, write: impl FnOnce(&mut File) -> io::Result<()>) -> io::Result<()> {
    write(file)?;
    file.sync_all()
}

/// Write an already exclusively created record and sync its containing
/// directory. A pending file instead needs its name synced *after* linking.
pub fn write_record(file: &mut File, bytes: &[u8], directory: &Path) -> io::Result<()> {
    write_synced(file, |file| file.write_all(bytes))?;
    sync_directory(directory)
}

/// A complete window an epoch resumes from.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Base {
    /// The epoch the window is of.
    pub epoch: u64,
    /// The number of the window in its epoch.
    pub window: u64,
    /// The token of the window's mark.
    pub token: Box<str>,
}

/// The record of an epoch.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Started {
    /// The epoch.
    pub epoch: u64,
    /// What the epoch resumes from. An epoch without one starts from nothing.
    pub base: Option<Base>,
}

/// The ledger of the lineage in one directory.
#[derive(Debug)]
pub struct Ledger {
    root: Box<Path>,
    /// The epoch this ledger began last.
    minted: Option<u64>,
}

impl Ledger {
    /// The ledger of the lineage in the directory `root`.
    pub fn open(root: &Path) -> io::Result<Self> {
        let found = fs::metadata(root);
        let found = found
            .map_err(|error| io::Error::new(error.kind(), format!("the lineage at {}: {error}", root.display())))?;
        match found.is_dir() {
            true => Ok(Self {
                root: root.into(),
                minted: None,
            }),
            false => Err(io::Error::other(format!(
                "the lineage at {} is not a directory",
                root.display()
            ))),
        }
    }

    /// The directory of the lineage.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The record of `epoch`. Nothing when the epoch never began here.
    pub fn started(&self, epoch: u64) -> io::Result<Option<Started>> {
        let name = format!("start-{epoch}");
        let Some(entries) = self.line(&name)? else {
            return Ok(None);
        };
        let number = |field: &str| entries.get(field).and_then(|text| canonical(text)?.ok());
        if entries.get("format") != Some(FORMAT) || number("epoch") != Some(epoch) {
            return Err(self.damaged(&name));
        }
        let base = (number("base_epoch"), number("base_window"), entries.get("base_token"));
        let base = match (base, entries.iter().count()) {
            ((Some(epoch), Some(window), Some(token)), 5) if !token.is_empty() => Some(Base {
                epoch,
                window,
                token: token.into(),
            }),
            ((None, None, None), 2) => None,
            _ => return Err(self.damaged(&name)),
        };
        Ok(Some(Started { epoch, base }))
    }

    /// The token of the mark of `window` of `epoch`. Nothing while the window is not complete.
    pub fn marked(&self, epoch: u64, window: u64) -> io::Result<Option<Box<str>>> {
        let name = format!("done-{epoch}-{window}");
        let Some(entries) = self.line(&name)? else {
            return Ok(None);
        };
        match (entries.get("token"), entries.iter().count()) {
            (Some(token), 1) if !token.is_empty() => Ok(Some(token.into())),
            _ => Err(self.damaged(&name)),
        }
    }

    /// The epoch that began last and what an epoch after it resumes from: the highest window
    /// of that epoch with a mark, else the base of that epoch. Nothing while no epoch began.
    ///
    /// Reads only. A last record that cannot be read as the record of its epoch is an error,
    /// also when a mark would decide.
    pub fn latest(&self) -> io::Result<Option<(u64, Option<Base>)>> {
        let (starts, marks) = self.names()?;
        let Some(last) = starts.into_iter().max() else {
            return Ok(None);
        };
        let record = self
            .started(last)?
            .ok_or_else(|| self.damaged(&format!("start-{last}")))?;
        let window = marks
            .into_iter()
            .filter(|(epoch, _)| *epoch == last)
            .map(|(_, window)| window)
            .max();
        let base = match window {
            Some(window) => {
                let token = self.marked(last, window)?;
                let token = token.ok_or_else(|| self.damaged(&format!("done-{last}-{window}")))?;
                Some(Base {
                    epoch: last,
                    window,
                    token,
                })
            }
            None => record.base,
        };
        Ok(Some((last, base)))
    }

    /// Begin the next epoch of the lineage and say what it resumes from.
    ///
    /// `base` names an epoch and a window of it to resume from in place of what
    /// [`latest`](Self::latest) computes. The window has a mark, or the choice is refused.
    ///
    /// One launcher begins the epochs of a lineage at a time. A ledger that began an epoch
    /// begins the next only while that epoch is still the last, and a record is linked under
    /// a name nobody holds, so of two launchers on one lineage at most one goes on. The root
    /// is made durable before the choice, so no epoch is based on a mark a crash could take
    /// back, and after the record is linked.
    pub fn mint(&mut self, base: Option<(u64, u64)>) -> io::Result<Started> {
        self.mint_past(base, || {})
    }

    /// [Begin](Self::mint) the next epoch, and call `looked` between the look at the epochs
    /// of the lineage and the link of the record: the two steps another launcher may come
    /// between.
    pub(super) fn mint_past(&mut self, base: Option<(u64, u64)>, looked: impl FnOnce()) -> io::Result<Started> {
        self.sync()?;
        let latest = self.latest()?;
        looked();
        let last = latest.as_ref().map(|(epoch, _)| *epoch);
        if self.minted.is_some() && self.minted != last {
            return Err(io::Error::other(format!(
                "the lineage at {} has an epoch this launcher did not begin: another launcher runs on it",
                self.root.display()
            )));
        }
        let base = match base {
            Some((epoch, window)) => {
                let token = self.marked(epoch, window)?.ok_or_else(|| {
                    refuse(format!(
                        "window {window} of epoch {epoch} is not complete in the lineage at {}",
                        self.root.display()
                    ))
                })?;
                Some(Base { epoch, window, token })
            }
            None => latest.and_then(|(_, base)| base),
        };
        let epoch = last.unwrap_or(0).checked_add(1);
        let epoch = epoch.ok_or_else(|| io::Error::other("a lineage has no epoch number left"))?;
        let mut fields = vec![("format", FORMAT.to_string()), ("epoch", epoch.to_string())];
        if let Some(base) = &base {
            fields.extend([
                ("base_epoch", base.epoch.to_string()),
                ("base_window", base.window.to_string()),
                ("base_token", base.token.to_string()),
            ]);
        }
        self.put(&format!("start-{epoch}"), &Entries::new(fields)?)?;
        self.minted = Some(epoch);
        Ok(Started { epoch, base })
    }

    /// Mark `window` of `epoch` complete, with `token`.
    ///
    /// A token is one or more visible ASCII characters with no comma among them: it is one
    /// value of the one line a mark holds. The caller has made durable everything the token
    /// names: once the mark is linked, an epoch may be based on the window. A window is marked
    /// once. The mark is durable when this returns, and an error after the mark was linked
    /// leaves it in place.
    ///
    /// An epoch marks its windows while it is the last one that began. Once another epoch has
    /// begun, the lineage has gone on without this one, and a mark of this one is
    /// [refused](super::Refusal): whoever still runs in it completes nothing more.
    /// The look at the epochs and the link are two steps, so a mark may still land while the
    /// next epoch begins. It is the mark of a complete window all the same, and nobody
    /// resumes from it unless it is named.
    pub fn mark(&self, epoch: u64, window: u64, token: &str) -> io::Result<()> {
        let reads = !token.is_empty() && token.bytes().all(|byte| byte.is_ascii_graphic() && byte != b',');
        if !reads {
            return Err(io::Error::other(format!(
                "{token:?} is no token of a mark: visible ASCII characters, at least one, and no comma"
            )));
        }
        if self.started(epoch)?.is_none() {
            return Err(io::Error::other(format!(
                "epoch {epoch} did not begin in the lineage at {}",
                self.root.display()
            )));
        }
        let (starts, _) = self.names()?;
        if let Some(last) = starts.into_iter().max().filter(|last| *last > epoch) {
            return Err(refuse(format!(
                "epoch {last} has begun in the lineage at {}, and epoch {epoch} marks no more windows",
                self.root.display()
            )));
        }
        self.put(&format!("done-{epoch}-{window}"), &Entries::new([("token", token)])?)
    }

    /// The epochs with a record and the windows with a mark, by the names in the root.
    fn names(&self) -> io::Result<(Vec<u64>, Vec<(u64, u64)>)> {
        let mut starts = Vec::new();
        let mut marks = Vec::new();
        let listed = |error| self.failed("list the names", error);
        for entry in fs::read_dir(&self.root).map_err(listed)? {
            let name = entry.map_err(listed)?.file_name();
            let Some(name) = name.to_str() else {
                continue;
            };
            if let Some(epoch) = name.strip_prefix("start-") {
                starts.extend(canonical(epoch).transpose()?);
            } else if let Some((epoch, window)) = name.strip_prefix("done-").and_then(|rest| rest.split_once('-')) {
                // A name counts when both of its numbers are in form, and only then is a
                // number that is too large an error.
                if let (Some(epoch), Some(window)) = (canonical(epoch), canonical(window)) {
                    marks.push((epoch?, window?));
                }
            }
        }
        Ok((starts, marks))
    }

    /// The one line of the file `name`. Nothing when there is no such file.
    fn line(&self, name: &str) -> io::Result<Option<Entries>> {
        let text = match fs::read_to_string(self.root.join(name)) {
            Ok(text) => text,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(self.failed(&format!("read {name}"), error)),
        };
        let line = text.strip_suffix('\n').filter(|line| !line.contains('\n'));
        let entries = line.and_then(|line| Entries::parse(line).ok());
        entries.map(Some).ok_or_else(|| self.damaged(name))
    }

    /// Link `line` into place as `name`, durably. An error when the name is taken.
    fn put(&self, name: &str, line: &Entries) -> io::Result<()> {
        let (pending, mut file) = loop {
            let number = PENDING.fetch_add(1, Ordering::Relaxed);
            let path = self.root.join(format!("pending-{}-{number}", process::id()));
            match OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(file) => break (path, file),
                // What a process of this number left behind when it died.
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(self.failed("make a pending file", error)),
            }
        };
        let written = write_synced(&mut file, |file| writeln!(file, "{line}"));
        let written = written.map_err(|error| self.failed("write a pending file", error));
        let target = self.root.join(name);
        let linked = written.and_then(|()| match fs::hard_link(&pending, &target) {
            // A link that says its name is taken may be this one, landed: the file tells.
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => match one_file(&file, &target)? {
                true => Ok(()),
                false => Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    format!("{name} is already in the lineage at {}", self.root.display()),
                )),
            },
            linked => linked.map_err(|error| self.failed(&format!("link {name}"), error)),
        });
        // A pending file that stays is a name the ledger does not count.
        drop(fs::remove_file(&pending));
        linked?;
        self.sync()
    }

    fn sync(&self) -> io::Result<()> {
        sync_directory(&self.root).map_err(|error| self.failed("sync the names", error))
    }

    /// `error`, which stopped `what`, with where it happened.
    fn failed(&self, what: &str, error: io::Error) -> io::Error {
        io::Error::new(
            error.kind(),
            format!("{what} in the lineage at {}: {error}", self.root.display()),
        )
    }

    fn damaged(&self, name: &str) -> io::Error {
        io::Error::other(format!(
            "{name} in the lineage at {} is not what a ledger wrote",
            self.root.display()
        ))
    }
}

/// Whether `own` and the file at `target` are one file under two names.
#[cfg(unix)]
fn one_file(own: &File, target: &Path) -> io::Result<bool> {
    use std::os::unix::fs::MetadataExt as _;
    let (own, taken) = (own.metadata()?, fs::metadata(target)?);
    Ok((own.dev(), own.ino()) == (taken.dev(), taken.ino()))
}

/// Whether `own` and the file at `target` are one file under two names. Where files have
/// no number to tell by, a name that is taken is another's.
#[cfg(not(unix))]
fn one_file(_: &File, _: &Path) -> io::Result<bool> {
    Ok(false)
}

/// The number `text` names in canonical decimal form. Nothing when it is not in that form,
/// and an error when it is and no epoch or window has that number.
fn canonical(text: &str) -> Option<io::Result<u64>> {
    let digits = !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit());
    if !digits || (text.len() > 1 && text.starts_with('0')) {
        return None;
    }
    let number = text.parse();
    Some(number.map_err(|_| io::Error::other(format!("{text} in a lineage is more than a number of it can be"))))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::gang::refusal;

    fn lineage(name: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!("clumsy-ledger-{}-{name}", process::id()));
        drop(fs::remove_dir_all(&root));
        fs::create_dir_all(&root).unwrap();
        root
    }

    fn base(epoch: u64, window: u64, token: &str) -> Option<Base> {
        Some(Base {
            epoch,
            window,
            token: token.into(),
        })
    }

    #[test]
    fn an_epoch_resumes_from_the_newest_complete_window() {
        let root = lineage("newest");
        let mut ledger = Ledger::open(&root).unwrap();
        assert_eq!(ledger.latest().unwrap(), None);
        assert_eq!(ledger.mint(None).unwrap(), Started { epoch: 1, base: None });
        assert_eq!(ledger.mint(None).unwrap(), Started { epoch: 2, base: None });
        ledger.mark(2, 3, "aa").unwrap();
        ledger.mark(2, 10, "bb").unwrap();
        assert_eq!(ledger.marked(2, 3).unwrap().as_deref(), Some("aa"));
        assert_eq!(ledger.marked(2, 4).unwrap(), None);
        assert_eq!(ledger.latest().unwrap(), Some((2, base(2, 10, "bb"))));
        assert_eq!(
            ledger.mint(None).unwrap(),
            Started {
                epoch: 3,
                base: base(2, 10, "bb")
            }
        );
        // An epoch that completed nothing hands its own base on.
        assert_eq!(ledger.latest().unwrap(), Some((3, base(2, 10, "bb"))));
        assert_eq!(
            ledger.mint(None).unwrap(),
            Started {
                epoch: 4,
                base: base(2, 10, "bb")
            }
        );
        assert_eq!(
            ledger.started(3).unwrap(),
            Some(Started {
                epoch: 3,
                base: base(2, 10, "bb")
            })
        );
        assert_eq!(ledger.started(9).unwrap(), None);
        // A ledger opened anew reads what the first left.
        assert_eq!(
            Ledger::open(&root).unwrap().latest().unwrap(),
            Some((4, base(2, 10, "bb")))
        );
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_named_base_has_a_mark() {
        let root = lineage("named");
        let mut ledger = Ledger::open(&root).unwrap();
        ledger.mint(None).unwrap();
        ledger.mark(1, 3, "aa").unwrap();
        ledger.mark(1, 7, "bb").unwrap();
        assert_eq!(
            ledger.mint(Some((1, 3))).unwrap(),
            Started {
                epoch: 2,
                base: base(1, 3, "aa")
            }
        );
        let error = ledger.mint(Some((1, 4))).unwrap_err();
        assert!(refusal(&error).is_some(), "{error}");
        assert_eq!(ledger.latest().unwrap(), Some((2, base(1, 3, "aa"))));
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_window_is_marked_once_and_in_an_epoch_that_began() {
        let root = lineage("once");
        let mut ledger = Ledger::open(&root).unwrap();
        ledger.mint(None).unwrap();
        ledger.mark(1, 5, "aa").unwrap();
        assert_eq!(
            ledger.mark(1, 5, "bb").unwrap_err().kind(),
            io::ErrorKind::AlreadyExists
        );
        assert_eq!(ledger.marked(1, 5).unwrap().as_deref(), Some("aa"));
        assert!(ledger.mark(2, 1, "aa").is_err());
        // A token that would not read back as the one value of one line is no token.
        for token in ["", "a,b", "a\nb", "a\r", "a b", "\u{e9}"] {
            assert!(ledger.mark(1, 6, token).is_err(), "{token:?}");
        }
        assert_eq!(ledger.marked(1, 6).unwrap(), None);
        assert_eq!(ledger.latest().unwrap(), Some((1, base(1, 5, "aa"))));
        let left: Vec<_> = fs::read_dir(&root)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(left.len(), 2, "{left:?}");
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn an_epoch_that_another_has_followed_marks_no_more_windows() {
        let root = lineage("followed");
        let mut ledger = Ledger::open(&root).unwrap();
        ledger.mint(None).unwrap();
        ledger.mark(1, 5, "aa").unwrap();
        // Whoever begins the next epoch: the launcher of this one, or another that was given
        // the directory.
        let next = Ledger::open(&root).unwrap().mint(None).unwrap();
        assert_eq!(
            next,
            Started {
                epoch: 2,
                base: base(1, 5, "aa")
            }
        );
        let error = ledger.mark(1, 6, "bb").unwrap_err();
        assert!(refusal(&error).is_some(), "{error}");
        assert!(error.to_string().contains("epoch 2 has begun"), "{error}");
        // A window the epoch marked before is refused as well, before its name is looked at.
        assert!(refusal(&ledger.mark(1, 5, "aa").unwrap_err()).is_some());
        assert_eq!(ledger.marked(1, 6).unwrap(), None);
        assert_eq!(ledger.marked(1, 5).unwrap().as_deref(), Some("aa"));
        // The epoch that followed marks its own windows.
        ledger.mark(2, 1, "cc").unwrap();
        assert_eq!(ledger.latest().unwrap(), Some((2, base(2, 1, "cc"))));
        let mut left: Vec<_> = fs::read_dir(&root)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        left.sort();
        assert_eq!(left, ["done-1-5", "done-2-1", "start-1", "start-2"]);
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn of_two_launchers_on_a_lineage_one_goes_on() {
        let root = lineage("two");
        let mut first = Ledger::open(&root).unwrap();
        let mut second = Ledger::open(&root).unwrap();
        assert_eq!(first.mint(None).unwrap().epoch, 1);
        assert_eq!(second.mint(None).unwrap().epoch, 2);
        let error = first.mint(None).unwrap_err();
        assert!(error.to_string().contains("another launcher"), "{error}");
        assert_eq!(second.mint(None).unwrap().epoch, 3);
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn only_names_in_canonical_form_count() {
        let root = lineage("names");
        let mut ledger = Ledger::open(&root).unwrap();
        ledger.mint(None).unwrap();
        ledger.mark(1, 2, "aa").unwrap();
        for name in [
            "start-07",
            "start-",
            "start-x",
            "start-+9",
            "done-1-09",
            "done-1-",
            "done-01-9",
            "done-99999999999999999999999-x",
            "pending-1-1",
        ] {
            fs::write(root.join(name), "format=clumsy.lineage.v1,epoch=7\n").unwrap();
        }
        assert_eq!(ledger.latest().unwrap(), Some((1, base(1, 2, "aa"))));
        // A number in form that no epoch or window can have is not passed over.
        let large = root.join("done-1-99999999999999999999999");
        fs::write(&large, "token=aa\n").unwrap();
        assert!(ledger.latest().is_err());
        fs::remove_file(&large).unwrap();
        assert_eq!(ledger.latest().unwrap(), Some((1, base(1, 2, "aa"))));
        fs::write(root.join("start-99999999999999999999999"), "").unwrap();
        assert!(ledger.latest().is_err());
        assert!(ledger.mint(None).is_err());
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_last_record_that_is_not_its_own_is_an_error() {
        for (case, text) in [
            "format=clumsy.lineage.v1,epoch=4\n",
            "format=clumsy.lineage.v9,epoch=5\n",
            "format=clumsy.lineage.v1,epoch=5",
            "format=clumsy.lineage.v1,epoch=5\n\n",
            "format=clumsy.lineage.v1,epoch=5,base_epoch=1\n",
            "format=clumsy.lineage.v1,epoch=5,base_epoch=1,base_window=2,base_token=\n",
            "format=clumsy.lineage.v1,epoch=5,more=1\n",
            "",
        ]
        .into_iter()
        .enumerate()
        {
            let root = lineage(&format!("damaged-{case}"));
            let mut ledger = Ledger::open(&root).unwrap();
            ledger.mint(None).unwrap();
            ledger.mark(1, 2, "aa").unwrap();
            fs::write(root.join("start-5"), text).unwrap();
            assert!(ledger.latest().is_err(), "{text:?}");
            // A ledger that began no epoch has nothing else to refuse the next one for.
            assert!(Ledger::open(&root).unwrap().mint(None).is_err(), "{text:?}");
            assert!(!root.join("start-6").exists(), "{text:?}");
            fs::remove_dir_all(&root).unwrap();
        }
        let root = lineage("damaged-mark");
        let mut ledger = Ledger::open(&root).unwrap();
        ledger.mint(None).unwrap();
        fs::write(root.join("done-1-8"), "token=aa,more=1\n").unwrap();
        assert!(ledger.latest().is_err());
        assert!(ledger.mint(None).is_err());
        assert!(!root.join("start-2").exists());
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_mark_counts_for_the_last_epoch_and_a_reader_links_nothing() {
        let root = lineage("late");
        let mut ledger = Ledger::open(&root).unwrap();
        ledger.mint(None).unwrap();
        ledger.mint(None).unwrap();
        // A mark that landed while the next epoch began is of a complete window, and nobody
        // resumes from it unless it is named.
        fs::write(root.join("done-1-5"), "token=aa\n").unwrap();
        let names = || {
            let mut names: Vec<_> = fs::read_dir(&root)
                .unwrap()
                .map(|entry| entry.unwrap().file_name())
                .collect();
            names.sort();
            names
        };
        let before = names();
        assert_eq!(before, ["done-1-5", "start-1", "start-2"]);
        assert_eq!(ledger.latest().unwrap(), Some((2, None)));
        assert_eq!(ledger.started(2).unwrap(), Some(Started { epoch: 2, base: None }));
        assert_eq!(ledger.marked(1, 5).unwrap().as_deref(), Some("aa"));
        assert_eq!(Ledger::open(&root).unwrap().latest().unwrap(), Some((2, None)));
        assert_eq!(names(), before);
        assert_eq!(ledger.mint(None).unwrap(), Started { epoch: 3, base: None });
        assert_eq!(
            ledger.mint(Some((1, 5))).unwrap(),
            Started {
                epoch: 4,
                base: base(1, 5, "aa")
            }
        );
        fs::remove_dir_all(&root).unwrap();
    }
}
