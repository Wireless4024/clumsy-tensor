//! Memory by the page: blocks that own their pages, where the kernel is asked
//! to put them, and where they are.
//!
//! The kernel places memory a page at a time. A block from the global
//! allocator shares its pages with its neighbours and with whatever used them
//! before, so a placement can be asked only for a block that owns its pages.
//! `Pages` is one: a mapping of its own, placed by a [`PagePolicy`] before
//! its first write.
//!
//! What was asked and what happened are separate answers: `placement` reads
//! the policy the kernel holds for an address, and `residency` the memory
//! node each page is on. Those three need Linux and exist nowhere else.

/// Where a domain asks the kernel to put the pages of its blocks.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum PagePolicy {
    /// No request. A page lands where the thread that first writes it is
    /// running, unless that thread runs under a policy of its own.
    /// An allocator that reads this keeps its blocks where it had them, and
    /// the global allocator hands out pages an earlier block has already
    /// placed, so this promises nothing.
    #[default]
    FirstTouch,
    /// The domain's memory nodes while they have room, another node after.
    /// Several nodes need Linux 5.15 or later.
    Prefer,
    /// The domain's memory nodes and no other. When they have no room the
    /// kernel reclaims memory, and failing that ends a process, rather than
    /// place a page elsewhere.
    Bind,
}

/// The policy the kernel holds for the pages at an address.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PagePlacement {
    pub policy: PagePolicy,
    /// The memory nodes the policy names, in node order; none for
    /// [`PagePolicy::FirstTouch`].
    pub nodes: Box<[u32]>,
}

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
pub(crate) use linux::ThreadPolicy;
#[cfg(target_os = "linux")]
pub use linux::{
    Pages,
    page_size,
    placement,
    residency,
};

#[cfg(all(test, target_os = "linux"))]
mod tests;
