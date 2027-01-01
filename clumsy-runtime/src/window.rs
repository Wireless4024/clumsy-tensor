//! The window contract shared by a local executor, browser peers and native gangs.
//! A local step observes the same note limits as a launched job, so a program that
//! works alone can send the same reports when it runs across processes.
use std::fmt;

/// A configuration, plan or binding error that retrying the same program cannot fix.
/// Native gang members report this to the launcher rather than restarting.
#[derive(Debug)]
pub struct Refusal(pub(crate) Box<str>);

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

/// One incarnation of one gang.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Member {
    pub gang: u32,
    pub incarnation: u64,
}

/// One round of the cohort, as the hub opened it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Window {
    /// Changes whenever the membership does: when gangs are expelled, and when gangs are
    /// taken back.
    pub generation: u64,
    /// The windows of a hub are numbered in order.
    pub number: u64,
    /// The gangs that take part, in the order of their numbers. The hub's own is among them.
    pub sealed: Box<[Member]>,
    /// The version of the state every member computes the window from.
    pub state: u64,
    /// What the hub says of the window. Its meaning is the program's.
    pub note: Box<[u8]>,
}

/// What a window comes to.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Verdict {
    /// Every sealed gang holds the window's results and applies them.
    Commit,
    /// The membership stands and nobody applies the window.
    Skip,
    /// A sealed gang was lost inside the window, and nobody applies it.
    Void,
}

/// The hub's decision on one window.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Outcome {
    pub window: u64,
    pub verdict: Verdict,
    /// What the hub says of its decision. Its meaning is the program's.
    pub note: Box<[u8]>,
}

/// What a member found in a window's results.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Finding {
    Holds,
    /// The member would not apply the window.
    Veto,
}

/// The longest note a pass is announced with, in bytes.
pub const NOTE_MAX: usize = 1 << 12;

// What a relay's word holds beside the notes: its tag, the window, its finding and two counts.
const COLUMN_FIXED: usize = 1 + 8 + 1 + 4 + 4;
// What a relay's word holds of each gang beside its note: the gang as one that is out, and
// the gang and the length of its note.
const COLUMN_EACH: usize = 12 + 4 + 4;

/// The longest note a report carries in a job of `gangs` gangs. A relay says the notes of
/// every gang in its slot in one word, which holds [`NOTE_MAX`] bytes, so
/// the more gangs a job has the shorter each note is. In a job of more than 204 gangs that
/// word can outgrow what one holds with no note in it at all.
pub fn report_note_max(gangs: u32) -> usize {
    let each = (NOTE_MAX - COLUMN_FIXED) / gangs.max(1) as usize;
    each.saturating_sub(COLUMN_EACH)
}

// What a window's word holds beside its note: its tag, its generation, its number, its state
// and the count of its gangs.
const OPEN_FIXED: usize = 1 + 8 + 8 + 8 + 4;
// What a window's word holds of each gang it is sealed with: its number and its incarnation.
const OPEN_EACH: usize = 4 + 8;
// What an outcome's word holds beside its note: its tag, its window and its verdict.
const OUTCOME_FIXED: usize = 1 + 8 + 1;

/// The longest note a window is opened with in a job of `gangs` gangs. A window is said in
/// one word with the gangs it is sealed with, and the bound is that of a window sealed with
/// every gang, so a note that fits once fits whichever gangs stand.
pub fn window_note_max(gangs: u32) -> usize {
    NOTE_MAX.saturating_sub(OPEN_FIXED + OPEN_EACH * gangs as usize)
}

/// The longest note an outcome carries, which is said in one word with its window and its
/// verdict.
pub const OUTCOME_NOTE_MAX: usize = NOTE_MAX - OUTCOME_FIXED;
