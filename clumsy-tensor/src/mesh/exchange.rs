//! The logical name of one hand-off between two coordinates.

use super::MeshCoord;

/// Names one payload handed from one coordinate to another.
///
/// The sender and receiver derive the same key from the pass, the entry within that pass
/// and the ordered pair of coordinates, never from a device, a process or the order of calls.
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

    /// The pass shared by forward and backward. In a training window this is its number.
    pub const fn pass(self) -> u64 {
        self.pass
    }

    /// The plan entry for a transition, or the microbatch index for a 1F1B hand-off.
    /// In 1F1B the ordered coordinates identify the stage boundary and direction.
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
