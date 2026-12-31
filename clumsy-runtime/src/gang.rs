//! One attempt of a gang: members that start together, meet once and end together.
//!
//! A launcher runs the program that starts the members and hands every start the same
//! [`Invitation`]. Each process that takes it [arrives](arrive) at the launcher, which seats
//! it and answers with the same [`Identity`] and its own slot, as a [`Bootstrap`]. The members
//! then gather at one [`MeetingPoint`], which holds no decision: it hands every member the
//! same table once all slots have arrived, and tells them to go once all are bound. In
//! between, each member opens one session with every other and prepares what it will run. A
//! [`Route`] moves bytes over a session.
//!
//! [`launch`] is that launcher, and the `clumsy-gang` program is its command line. Its own
//! runs of the program are processes of its host. What they start may run anywhere inside the
//! job's [`Fabric`]: a member is known by its arrival, not by who started it. The launcher
//! watches each member over a lifeline, ends a gang whose member left badly, stopped or moves
//! nothing, and starts it again as often as its job allows. A member whose launcher is gone
//! or silent ends itself, and on Linux the host kills the launcher's own runs with it.
//!
//! A gang that serves requests is idle between them. The member that accepts a request
//! [announces](Attempt::begin) each pass it takes to its peers, which
//! [wait](Attempt::announced) for that as long as it takes: only a pass has a deadline.
//!
//! An attempt does not survive a failure. A member that fails, is dropped or waits past its
//! deadline poisons its attempt, which closes every session, so its peers end as well. A new
//! attempt is a new incarnation with new sessions, and nothing from the old one can reach it.
//!
//! The gangs of one job that compute the same thing side by side form a cohort around one of
//! them, the hub. Each member of another gang holds one session to the hub's member in its
//! own slot, as a [`Spoke`]. The hub's member in slot 0 is the [`Publisher`], which alone
//! decides what each window of the cohort comes to, and every other member of the hub is a
//! [`Relay`] between the publisher and the spokes in its slot. One gang needs no spokes.
//! [Reduction](Publisher::reduce) is separate from that control tree: corresponding slots
//! can send shares directly to a spoke and receive the result from it. Each member says a short note
//! with what it found, and the publisher's program is handed the verdict and the
//! [notes](Reports) before any member hears the decision. Once the cohort has gathered,
//! losing a spoke gang does not end the hub's attempt: the publisher goes on with the gangs
//! that stand, and its program may [take back](Publisher::admit) a later incarnation of the
//! gang that calls the hub again.
//!
//! Members of one job trust each other. The checks here guard against accidents: a stray
//! process, a member of an earlier incarnation, a build or a setting that differs.

use std::{
    fmt,
    io,
};

mod attempt;
mod bootstrap;
mod cohort;
mod fabric;
mod launch;
mod ledger;
mod lifeline;
mod meeting;
mod route;
mod slots;
#[cfg(feature = "fastrace")]
mod tracing;
mod wire;

pub use attempt::{
    Announced,
    Attempt,
    join,
};
pub use bootstrap::{
    Bootstrap,
    Counterpart,
    Invitation,
};
pub use cohort::{
    Finding,
    Member,
    OUTCOME_NOTE_MAX,
    Outcome,
    Publisher,
    Relay,
    Reports,
    Shards,
    Spoke,
    Verdict,
    Window,
    report_note_max,
    window_note_max,
};
pub use fabric::Fabric;
pub use launch::{
    End,
    Hold,
    Job,
    launch,
    release,
};
pub use ledger::{
    Base,
    Ledger,
    Started,
    sync_directory,
    write_record,
};
pub use lifeline::leaving;
pub use meeting::{
    Hello,
    MeetingPoint,
    Seat,
    Table,
    serve,
};
pub use route::{
    Block,
    Chunk,
    Crossed,
    Gone,
    HostLanding,
    Landing,
    Lane,
    Mismatch,
    NOTE_MAX,
    Route,
    Source,
};
pub use slots::{
    CardWait,
    Descriptor,
    Lender,
};
#[cfg(feature = "fastrace")]
pub use tracing::{
    SPANS_ENV,
    flush_spans,
    flush_spans_when_done,
    pass_span,
    report_spans_from_env,
    report_spans_into,
    span,
    under_span,
};

/// The exit status of a program that was [refused](Refusal), and of a launcher whose job
/// ended over a member that was. A member [tells](leaving) its launcher that it was refused:
/// the status is for whoever started the program or the launcher.
pub const EXIT_REFUSED: u8 = 78;

/// The exit status of a launcher whose job ended with a member that was
/// [not seen gone](End::Lost).
pub const EXIT_LOST: u8 = 75;

/// Arrive at the gang this process was started for: the [`Invitation`] in its environment
/// names the launcher, which seats the process and answers with its [`Bootstrap`]. `None`
/// when the process was not invited and is alone. A process arrives once, and is told the
/// same whenever it asks again.
pub fn arrive() -> io::Result<Option<Bootstrap>> {
    Invitation::from_env()?
        .map(|invitation| invitation.arrive())
        .transpose()
}

/// What every member of one gang incarnation was handed, alike.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Identity {
    pub job: Box<str>,
    /// Changes whenever every gang of the job starts again.
    pub epoch: u64,
    pub gang: u32,
    /// Changes whenever this gang starts again.
    pub incarnation: u64,
    /// The membership is the slots `0..slots`.
    pub slots: u32,
    /// One per job. It keeps a stray process out and is no secret between members.
    pub credential: Box<str>,
}

impl Identity {
    /// The first field in which `other` is another identity.
    pub fn differs(&self, other: &Self) -> Option<&'static str> {
        let Self {
            job,
            epoch,
            gang,
            incarnation,
            slots,
            credential,
        } = self;
        [
            ("job", *job != other.job),
            ("job epoch", *epoch != other.epoch),
            ("gang", *gang != other.gang),
            ("gang incarnation", *incarnation != other.incarnation),
            ("slot count", *slots != other.slots),
            ("credential", *credential != other.credential),
        ]
        .into_iter()
        .find_map(|(field, differs)| differs.then_some(field))
    }

    fn write(&self, out: &mut wire::Writer) {
        out.text(&self.job);
        out.u64(self.epoch);
        out.u32(self.gang);
        out.u64(self.incarnation);
        out.u32(self.slots);
        out.text(&self.credential);
    }

    fn read(from: &mut wire::Reader<'_>) -> io::Result<Self> {
        Ok(Self {
            job: from.text()?,
            epoch: from.u64()?,
            gang: from.u32()?,
            incarnation: from.u64()?,
            slots: from.u32()?,
            credential: from.text()?,
        })
    }
}

impl fmt::Display for Identity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            job,
            epoch,
            gang,
            incarnation,
            ..
        } = self;
        write!(f, "job {job} epoch {epoch} gang {gang} incarnation {incarnation}")
    }
}

/// Named settings, in the order of their names. No name appears twice.
///
/// A name is not empty and holds no `=` or comma, and a value holds no comma, so settings read
/// back from the [text](Self::parse) they are written as.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Entries(Box<[(Box<str>, Box<str>)]>);

impl Entries {
    pub fn new<N: Into<Box<str>>, V: Into<Box<str>>>(entries: impl IntoIterator<Item = (N, V)>) -> io::Result<Self> {
        let mut entries: Vec<(Box<str>, Box<str>)> = entries
            .into_iter()
            .map(|(name, value)| (name.into(), value.into()))
            .collect();
        for (name, value) in &entries {
            if name.is_empty() || name.contains(['=', ',']) {
                return Err(refuse(format!("`{name}` is no name for a setting")));
            }
            if value.contains(',') {
                return Err(refuse(format!("the setting `{name}` has a comma in its value")));
            }
        }
        entries.sort();
        if let Some(twice) = entries.windows(2).find(|pair| pair[0].0 == pair[1].0) {
            return Err(refuse(format!("the setting `{}` is given twice", twice[0].0)));
        }
        Ok(Self(entries.into()))
    }

    /// Comma-separated `name=value` assignments, as [`Display`](fmt::Display) writes them.
    pub fn parse(text: &str) -> io::Result<Self> {
        let assignments = text.split(',').filter(|assignment| !assignment.is_empty());
        let entries = assignments.map(|assignment| {
            assignment
                .split_once('=')
                .ok_or_else(|| refuse(format!("`{assignment}` is not a `name=value` setting")))
        });
        Self::new(entries.collect::<io::Result<Vec<_>>>()?)
    }

    pub fn get(&self, name: &str) -> Option<&str> {
        let at = self.0.binary_search_by(|(known, _)| (**known).cmp(name)).ok()?;
        Some(&self.0[at].1)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.0.iter().map(|(name, value)| (&**name, &**value))
    }

    /// These settings and `more`. A name in both is refused.
    pub fn and(&self, more: &Self) -> io::Result<Self> {
        Self::new(self.0.iter().chain(more.0.iter()).cloned())
    }

    /// The first name that only one side has, or that has another value in `other`. Nothing
    /// is filled in for a side that lacks a name.
    pub fn differs<'a>(&'a self, other: &'a Self) -> Option<&'a str> {
        let unmatched = |here: &'a Self, there: &Self| {
            here.iter()
                .find(|(name, value)| there.get(name) != Some(value))
                .map(|(name, _)| name)
        };
        unmatched(self, other).or_else(|| unmatched(other, self))
    }

    fn write(&self, out: &mut wire::Writer) {
        out.u32(self.0.len() as u32);
        for (name, value) in &self.0 {
            out.text(name);
            out.text(value);
        }
    }

    fn read(from: &mut wire::Reader<'_>) -> io::Result<Self> {
        let count = from.u32()?;
        let entries = (0..count).map(|_| Ok((from.text()?, from.text()?)));
        Self::new(entries.collect::<io::Result<Vec<_>>>()?)
    }
}

impl fmt::Display for Entries {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (at, (name, value)) in self.iter().enumerate() {
            let comma = if at == 0 { "" } else { "," };
            write!(f, "{comma}{name}={value}")?;
        }
        Ok(())
    }
}

/// Why a member was turned away for good: an invitation, a setting, a build or a plan that
/// does not fit its gang, or a [lineage](Ledger::mark) that has gone on without its epoch.
/// Another attempt would be turned away the same, so a member that meets one
/// [tells](leaving) its launcher and leaves with [`EXIT_REFUSED`].
#[derive(Debug)]
pub struct Refusal(Box<str>);

impl Refusal {
    /// A refusal for `reason`, which names what does not fit.
    pub fn new(reason: impl Into<Box<str>>) -> Self {
        Self(reason.into())
    }
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Refusal {}

/// The refusal `error` carries, if it is one.
pub fn refusal(error: &io::Error) -> Option<&Refusal> {
    error.get_ref()?.downcast_ref()
}

/// What a host that is no unix host is told of a gang: nothing of one was run there, so its
/// launcher starts none and a program that was invited joins none. A program that was not
/// invited runs alone on any host.
fn elsewhere() -> io::Error {
    io::Error::new(io::ErrorKind::Unsupported, "a gang runs on unix hosts")
}

fn refuse(reason: impl Into<Box<str>>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, Refusal(reason.into()))
}
