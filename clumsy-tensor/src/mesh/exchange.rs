//! The logical name of one hand-off between two coordinates.

use super::MeshCoord;

/// Names one payload handed from one coordinate to another.
///
/// The name is logical. It is made of the pass the payload belongs to, the plan entry that moves
/// it and the two mesh coordinates, never of a device, a process or the order of calls. Two
/// passes in flight at once therefore never match each other's payloads, and a sender and its
/// receiver derive the same key without talking first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExchangeKey {
    pass: u64,
    entry: u32,
    sender: MeshCoord,
    receiver: MeshCoord,
}

impl ExchangeKey {
    pub const fn new(pass: u64, entry: u32, sender: MeshCoord, receiver: MeshCoord) -> Self {
        Self {
            pass,
            entry,
            sender,
            receiver,
        }
    }

    /// The run the payload belongs to. The forward and the backward exchanges of one run share
    /// its pass number and differ by entry.
    pub const fn pass(self) -> u64 {
        self.pass
    }

    /// The position of the exchange among the entries of the plan.
    pub const fn entry(self) -> u32 {
        self.entry
    }

    pub const fn sender(self) -> MeshCoord {
        self.sender
    }

    pub const fn receiver(self) -> MeshCoord {
        self.receiver
    }
}
