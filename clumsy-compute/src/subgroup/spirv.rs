//! The logical subgroup of a shader record.
//!
//! The device chooses the hardware subgroup size for a pipeline. The logical
//! width is always 32. The hardware record divides a native subgroup into
//! aligned 32-lane segments: one on a 32-lane device, two on a 64-lane device.
//! Each segment has its own lanes `0..WIDTH`; operations never cross segments.
//! A provider runs this record only where the segments are complete and
//! numbered in workgroup invocation order.
//!
//! The portable record groups `WIDTH` consecutive invocations and exchanges
//! through workgroup memory. A collective then involves the whole workgroup:
//! every invocation publishes what its lane holds, crosses a barrier, reads
//! its subgroup's lanes and crosses a second barrier, which frees the storage for
//! the next collective. So every invocation of the workgroup reaches every
//! collective, in the same order and in uniform control flow, whether or not
//! its lane holds a value; a subgroup with nothing to do holds no values and
//! walks the collectives all the same.
//!
//! Both records give a lane the same number, since the first runs only where
//! the subgroup's lanes follow the workgroup's invocations.
use super::{
    ShuffleValue,
    WIDTH,
};
use crate::{
    execution,
    memory::{
        Global,
        Memory,
        ReadWrite,
        bounded,
    },
    spirv::{
        self,
        Native,
    },
};

/// Words an invocation publishes for a collective: its state, then the low
/// half of its value.
const SLOT_WORDS: u32 = 2;
/// State of a lane that executes the collective.
const EXECUTING: u32 = 1;
/// State bit that repeats bit 0 of the published value, so a ballot reads one
/// word for each lane.
const SET: u32 = 2;

/// The calling invocation's index in its workgroup.
#[inline(always)]
fn invocation() -> u32 {
    execution::local_id_x()
        + execution::workgroup_size_x()
            * (execution::local_id_y() + execution::workgroup_size_y() * execution::local_id_z())
}

#[inline(always)]
fn invocations() -> u32 {
    execution::workgroup_size_x() * execution::workgroup_size_y() * execution::workgroup_size_z()
}

/// The published slots of the workgroup, `SLOT_WORDS` for each invocation.
#[inline(always)]
fn slots() -> Global<u32, ReadWrite> {
    // A mutable static gives the declaration a non-mergeable identity.
    static mut SITE: u8 = 0;
    // SAFETY: the site is this declaration's own, and the extent is a
    // constant once the entry's workgroup size is linked in.
    unsafe { spirv::__workgroup(&raw mut SITE, (invocations() * SLOT_WORDS * 4) as usize) }
}

/// Where word `word` of invocation `index`'s slot lies in [`slots`]. Every
/// invocation of the workgroup meets the bound, which [`bounded`] states on
/// each address and not once on the invocation's index.
#[inline(always)]
fn slot(index: u32, word: u32) -> usize {
    bounded(
        (index * SLOT_WORDS + word) as usize,
        (invocations() * SLOT_WORDS) as usize,
    )
}

/// The high halves of published values wider than a word, one for each invocation.
#[inline(always)]
fn high_halves() -> Global<u32, ReadWrite> {
    static mut SITE: u8 = 0;
    // SAFETY: as in `slots`.
    unsafe { spirv::__workgroup(&raw mut SITE, (invocations() * 4) as usize) }
}

/// Where invocation `index`'s word lies in [`high_halves`], bounded as [`slot`] is.
#[inline(always)]
fn high_half(index: u32) -> usize {
    bounded(index as usize, invocations() as usize)
}

#[inline(always)]
fn subgroups() -> bool {
    spirv::native(Native::Subgroup)
}

#[inline(always)]
pub(super) fn lane() -> u32 {
    (if subgroups() {
        spirv::subgroup_lane()
    } else {
        invocation()
    }) & (WIDTH - 1)
}

#[inline(always)]
pub(super) fn width() -> u32 {
    WIDTH
}

/// Start a collective. A record built for subgroups has nothing to prepare.
/// Any other publishes the two `words` of the lane's value, low half first,
/// or that the lane holds none, and waits for the whole workgroup to have
/// done so. `wide` values use both words.
///
/// # Safety
/// In a record without subgroups, every invocation of the workgroup reaches
/// this call in the same order, in uniform control flow, and [`close`] after it.
#[inline(always)]
pub(super) unsafe fn open(words: Option<[u32; 2]>, wide: bool) {
    if subgroups() {
        return;
    }
    let at = invocation();
    // SAFETY: each invocation stores only its own slot, and the barrier
    // orders those stores before any lane's reads.
    unsafe {
        match words {
            Some([low, high]) => {
                slots().set(slot(at, 0), EXECUTING | (low & 1) << 1);
                slots().set(slot(at, 1), low);
                if wide {
                    high_halves().set(high_half(at), high);
                }
            }
            None => slots().set(slot(at, 0), 0),
        }
        spirv::workgroup_barrier();
    }
}

/// End a collective: in a record without subgroups, wait until no lane still
/// reads what this collective published.
///
/// # Safety
/// The call follows [`open`] under the same contract.
#[inline(always)]
pub(super) unsafe fn close() {
    if !subgroups() {
        // SAFETY: every invocation that opened the collective is here.
        unsafe { spirv::workgroup_barrier() }
    }
}

/// The first invocation of the caller's subgroup, by workgroup index.
#[inline(always)]
fn first() -> u32 {
    invocation() & !(WIDTH - 1)
}

/// The lanes of the caller's subgroup whose published state has every bit of `wanted`.
#[inline(always)]
unsafe fn published(wanted: u32) -> u32 {
    let first = first();
    let count = invocations();
    let mut found = 0;
    let mut peer = 0;
    // A workgroup need not end on a subgroup: its last subgroup has the lanes it has.
    while peer < WIDTH && first + peer < count {
        // SAFETY: the slot belongs to an invocation of this workgroup, which
        // published it before the barrier that opened the collective.
        if unsafe { slots().get(slot(first + peer, 0)) } & wanted == wanted {
            found |= 1 << peer;
        }
        peer += 1;
    }
    found
}

/// `value` as lane `source` of the caller's subgroup holds it.
#[inline(always)]
pub(super) unsafe fn shuffle<T: ShuffleValue>(value: T, source: u32) -> T {
    let source = source & (WIDTH - 1);
    let wide = size_of::<T>() > 4;
    if subgroups() {
        let source = (spirv::subgroup_lane() & !(WIDTH - 1)) | source;
        let bits = value.shuffle_bits();
        let low = unsafe { spirv::subgroup_shuffle(bits as u32, source) } as u64;
        let high = if wide {
            (unsafe { spirv::subgroup_shuffle((bits >> 32) as u32, source) } as u64) << 32
        } else {
            0
        };
        T::from_shuffle_bits(low | high)
    } else {
        let peer = first() | source;
        // SAFETY: the source executes the collective, so it is an invocation
        // of the workgroup that published its value before the barrier that
        // opened it.
        let low = unsafe { slots().get(slot(peer, 1)) } as u64;
        let high = if wide {
            (unsafe { high_halves().get(high_half(peer)) } as u64) << 32
        } else {
            0
        };
        T::from_shuffle_bits(low | high)
    }
}

/// The predicates of the caller's subgroup in lane positions; a lane that does
/// not execute the call contributes zero.
#[inline(always)]
pub(super) unsafe fn ballot(predicate: bool) -> u32 {
    if subgroups() {
        unsafe { spirv::subgroup_ballot(predicate, spirv::subgroup_lane() / WIDTH) }
    } else {
        // The collective published each lane's predicate as its value.
        unsafe { published(EXECUTING | SET) }
    }
}

/// The lanes of the caller's subgroup that execute the collective.
#[inline(always)]
unsafe fn executing() -> u32 {
    if subgroups() {
        unsafe { ballot(true) }
    } else {
        unsafe { published(EXECUTING) }
    }
}

/// Visit the executing lanes of the caller's subgroup in ascending order. Every
/// lane of a subgroup sees the same lanes executing, so its lanes take the same
/// steps and each read has its source executing beside it. Apply membership
/// inside f.
#[inline(always)]
pub(super) unsafe fn for_each_active<T: ShuffleValue>(value: T, mut f: impl FnMut(u32, T)) {
    let mut remaining = unsafe { executing() };
    while remaining != 0 {
        let peer = remaining.trailing_zeros();
        f(peer, unsafe { shuffle(value, peer) });
        remaining &= remaining - 1;
    }
}
