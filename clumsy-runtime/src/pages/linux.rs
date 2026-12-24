//! Linux mappings and memory policy. The policy calls have no `libc`
//! wrappers, so they go through `syscall`, whose arguments are each widened
//! to a register here: a variadic call does not widen them itself.

use super::{
    PagePlacement,
    PagePolicy,
};
use libc::{
    c_int,
    c_long,
    c_ulong,
    c_void,
};
use std::{
    io,
    ptr::NonNull,
    sync::atomic::{
        AtomicUsize,
        Ordering,
    },
};

/// Several preferred nodes, where `MPOL_PREFERRED` takes the first of a set.
/// The `libc` crate does not carry it.
const MPOL_PREFERRED_MANY: c_int = 5;
/// For `get_mempolicy`: answer for the address and not for the thread. The
/// `libc` crate does not carry it.
const MPOL_F_ADDR: c_ulong = 1 << 1;
/// The flags a policy mode can carry beside its number.
const MODE_FLAGS: c_int = libc::MPOL_F_STATIC_NODES | libc::MPOL_F_RELATIVE_NODES | libc::MPOL_F_NUMA_BALANCING;
const LONG_BITS: usize = c_ulong::BITS as usize;
/// The kernel numbers at most this many memory nodes.
const MOST_NODES: usize = 1024;

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

/// The size of a page of memory, in bytes.
pub fn page_size() -> usize {
    static SIZE: AtomicUsize = AtomicUsize::new(0);
    match SIZE.load(Ordering::Relaxed) {
        0 => {
            // SAFETY: `sysconf` reads a constant of the system.
            let size =
                usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).expect("the system has a page size");
            SIZE.store(size, Ordering::Relaxed);
            size
        }
        size => size,
    }
}

/// One bit per node, in as many words as the highest node needs.
fn node_mask(nodes: &[u32]) -> io::Result<Vec<c_ulong>> {
    let mut mask = Vec::new();
    for &node in nodes {
        let node = usize::try_from(node)
            .ok()
            .filter(|&node| node < MOST_NODES)
            .ok_or_else(|| invalid("a memory node number is past what the kernel numbers"))?;
        if mask.len() <= node / LONG_BITS {
            mask.resize(node / LONG_BITS + 1, 0);
        }
        mask[node / LONG_BITS] |= 1 << (node % LONG_BITS);
    }
    Ok(mask)
}

/// The memory policy a thread runs under: where the kernel puts a page the
/// thread is first to write, in a range that has no policy of its own. A
/// thread hands its policy on to the threads and the processes it starts,
/// and a program keeps the policy it was started under.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ThreadPolicy {
    /// The mode with the flags it carries, as the kernel says it.
    mode: c_int,
    mask: [c_ulong; MOST_NODES / LONG_BITS],
}

impl ThreadPolicy {
    /// The policy the calling thread runs under.
    pub(crate) fn current() -> io::Result<Self> {
        let mut policy = Self {
            mode: 0,
            mask: [0; MOST_NODES / LONG_BITS],
        };
        let (no_address, of_the_thread): (*const c_void, c_ulong) = (core::ptr::null(), 0);
        // SAFETY: the mode is one integer and the mask has room for the bits
        // it is said to.
        let failed = unsafe {
            libc::syscall(
                libc::SYS_get_mempolicy,
                &raw mut policy.mode,
                policy.mask.as_mut_ptr(),
                (MOST_NODES + 1) as c_ulong,
                no_address,
                of_the_thread,
            )
        };
        if failed == 0 {
            Ok(policy)
        } else {
            Err(io::Error::last_os_error())
        }
    }

    /// The memory of `nodes` and no other, as [`PagePolicy::Bind`] is for a
    /// block.
    pub(crate) fn bound_to(nodes: &[u32]) -> io::Result<Self> {
        let named = node_mask(nodes)?;
        if named.is_empty() {
            return Err(invalid("a placement names at least one memory node"));
        }
        let mut mask = [0; MOST_NODES / LONG_BITS];
        mask[..named.len()].copy_from_slice(&named);
        Ok(Self {
            mode: libc::MPOL_BIND,
            mask,
        })
    }

    /// Have the calling thread run under this policy from here on.
    pub(crate) fn apply(&self) -> io::Result<()> {
        // SAFETY: the mask holds the bits it is said to, and the call only
        // reads them. The kernel reads one bit fewer than the count it is
        // given.
        let failed = unsafe {
            libc::syscall(
                libc::SYS_set_mempolicy,
                c_long::from(self.mode),
                self.mask.as_ptr(),
                (MOST_NODES + 1) as c_ulong,
            )
        };
        if failed == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }
}

/// A block of whole pages that no other block shares: an anonymous mapping
/// of its own, unmapped when dropped. Its pages are placed as its
/// [`PagePolicy`] asked when they are first written, whichever thread writes.
#[derive(Debug)]
pub struct Pages {
    pointer: NonNull<u8>,
    /// The mapped length: whole pages.
    bytes: usize,
}

// SAFETY: the mapping is the value's own, as a boxed slice is its box's.
unsafe impl Send for Pages {}
// SAFETY: a shared reference gives the address and the length, and no access.
unsafe impl Sync for Pages {}

impl Pages {
    /// Map at least `bytes`, rounded up to whole pages, at an address that
    /// is a multiple of `alignment` and of the page size, and ask `policy`
    /// of `nodes` for it before any page exists. The memory reads as zero.
    ///
    /// `bytes` is not zero and `alignment` is a power of two.
    /// [`PagePolicy::FirstTouch`] asks nothing and ignores `nodes`; the
    /// other policies name at least one node.
    pub fn map(bytes: usize, alignment: usize, policy: PagePolicy, nodes: &[u32]) -> io::Result<Self> {
        if bytes == 0 || !alignment.is_power_of_two() {
            return Err(invalid("pages need a nonzero size and a power-of-two alignment"));
        }
        let page = page_size();
        let alignment = alignment.max(page);
        let too_large = || invalid("the size and alignment of the pages pass the address space");
        let length = bytes.checked_next_multiple_of(page).ok_or_else(too_large)?;
        // An address the kernel picks is a multiple of the page size only, so
        // a stronger alignment maps the slack it may need and gives it back.
        let span = length.checked_add(alignment - page).ok_or_else(too_large)?;
        // SAFETY: a new private anonymous mapping at an address the kernel
        // picks covers no memory anything else uses.
        let base = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                span,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if base == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let head = base.addr().wrapping_neg() & (alignment - 1);
        let tail = span - length - head;
        // SAFETY: `head + length + tail` is the mapping just made, and both
        // parts given back are whole pages of it outside the part kept.
        let start = unsafe {
            let start = base.byte_add(head);
            let end = start.byte_add(length);
            if head != 0 {
                libc::munmap(base, head);
            }
            if tail != 0 {
                libc::munmap(end, tail);
            }
            start
        };
        let pages = Self {
            pointer: NonNull::new(start.cast()).expect("a mapping is never at address zero"),
            bytes: length,
        };
        pages.place(policy, nodes)?;
        Ok(pages)
    }

    fn place(&self, policy: PagePolicy, nodes: &[u32]) -> io::Result<()> {
        let mode = match (policy, nodes.len()) {
            (PagePolicy::FirstTouch, _) => return Ok(()),
            (_, 0) => return Err(invalid("a placement names at least one memory node")),
            (PagePolicy::Prefer, 1) => libc::MPOL_PREFERRED,
            (PagePolicy::Prefer, _) => MPOL_PREFERRED_MANY,
            (PagePolicy::Bind, _) => libc::MPOL_BIND,
        };
        let mask = node_mask(nodes)?;
        // The kernel reads one bit fewer than the count it is given.
        let bits = mask.len() * LONG_BITS + 1;
        let flags: c_ulong = 0;
        // SAFETY: the range is this value's mapping, which has no page yet
        // for the policy to move, and the mask holds the bits it is said to.
        let failed = unsafe {
            libc::syscall(
                libc::SYS_mbind,
                self.pointer.as_ptr(),
                self.bytes as c_ulong,
                c_long::from(mode),
                mask.as_ptr(),
                bits as c_ulong,
                flags,
            )
        };
        if failed == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }

    pub fn as_ptr(&self) -> *mut u8 {
        self.pointer.as_ptr()
    }

    /// The mapped length in bytes: the size asked for, rounded up to whole
    /// pages.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Give up the mapping without unmapping it. [`Self::from_raw`] takes it
    /// back.
    pub fn into_raw(self) -> NonNull<u8> {
        let pointer = self.pointer;
        core::mem::forget(self);
        pointer
    }

    /// Take back a mapping that [`Self::into_raw`] gave up.
    ///
    /// # Safety
    /// `pointer` came from `into_raw` on a value that [`Self::map`] made for
    /// `bytes` or for any size that rounds up to the same whole pages, and
    /// no other value has taken it back.
    pub unsafe fn from_raw(pointer: NonNull<u8>, bytes: usize) -> Self {
        Self {
            pointer,
            bytes: bytes.next_multiple_of(page_size()),
        }
    }
}

impl Drop for Pages {
    fn drop(&mut self) {
        // SAFETY: the range is the mapping this value owns, and nothing can
        // reach it once the value is gone.
        unsafe {
            libc::munmap(self.pointer.as_ptr().cast::<c_void>(), self.bytes);
        }
    }
}

/// The memory node of each page that `bytes` bytes at `address` lie on, in
/// address order. `None` stands for a page that does not exist yet: nothing
/// has written there, or nothing is mapped there.
///
/// The answer is of the moment. Unless a policy holds a page, the kernel may
/// move it to follow the threads that use it.
pub fn residency(address: *const u8, bytes: usize) -> io::Result<Box<[Option<u32>]>> {
    if bytes == 0 {
        return Ok(Box::default());
    }
    let page = page_size();
    let first = address.addr() & !(page - 1);
    let end = address
        .addr()
        .checked_add(bytes)
        .ok_or_else(|| invalid("the range passes the address space"))?;
    let count = (end - first).div_ceil(page);
    // The kernel looks these addresses up and never reads through them.
    let pages: Vec<*const c_void> = (0..count)
        .map(|index| core::ptr::without_provenance(first + index * page))
        .collect();
    let mut status = vec![c_int::MIN; count];
    let (this_process, flags): (c_long, c_long) = (0, 0);
    // SAFETY: both arrays hold `count` entries. Without target nodes the
    // call moves nothing and writes one status per page.
    let failed = unsafe {
        libc::syscall(
            libc::SYS_move_pages,
            this_process,
            count as c_ulong,
            pages.as_ptr(),
            core::ptr::null::<c_int>(),
            status.as_mut_ptr(),
            flags,
        )
    };
    if failed != 0 {
        return Err(io::Error::last_os_error());
    }
    status
        .into_iter()
        .map(|status| match u32::try_from(status) {
            Ok(node) => Ok(Some(node)),
            // No page of its own: absent, or the shared page of zeros that a
            // read of fresh memory sees.
            Err(_) if status == -libc::ENOENT || status == -libc::EFAULT => Ok(None),
            Err(_) => Err(io::Error::from_raw_os_error(status.saturating_neg())),
        })
        .collect()
}

/// The policy the kernel holds for the range `address` lies in: the one a
/// [`Pages`] block was mapped with. An address that no range policy covers
/// answers [`PagePolicy::FirstTouch`], whatever policy its thread runs
/// under: the kernel reports a thread's own policy for no address.
pub fn placement(address: *const u8) -> io::Result<PagePlacement> {
    let mut mode: c_int = 0;
    let mut mask: [c_ulong; MOST_NODES / LONG_BITS] = [0; MOST_NODES / LONG_BITS];
    // The kernel looks the address up and never reads through it.
    let address: *const c_void = core::ptr::without_provenance(address.addr());
    // SAFETY: the mode is one integer and the mask has room for the bits it
    // is said to.
    let failed = unsafe {
        libc::syscall(
            libc::SYS_get_mempolicy,
            &raw mut mode,
            mask.as_mut_ptr(),
            (MOST_NODES + 1) as c_ulong,
            address,
            MPOL_F_ADDR,
        )
    };
    if failed != 0 {
        return Err(io::Error::last_os_error());
    }
    let policy = match mode & !MODE_FLAGS {
        libc::MPOL_DEFAULT | libc::MPOL_LOCAL => PagePolicy::FirstTouch,
        libc::MPOL_PREFERRED | MPOL_PREFERRED_MANY => PagePolicy::Prefer,
        libc::MPOL_BIND => PagePolicy::Bind,
        other => {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("memory policy {other} is not one a domain asks for"),
            ));
        }
    };
    let nodes = (0..MOST_NODES)
        .filter(|node| mask[node / LONG_BITS] & (1 << (node % LONG_BITS)) != 0)
        .map(|node| node as u32)
        .collect();
    Ok(PagePlacement { policy, nodes })
}
