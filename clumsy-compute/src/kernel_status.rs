//! Status values shared by device writers and host completion checks.
use crate::memory::{
    AtomicOp,
    Memory,
    Scope,
    Writable,
};
use core::sync::atomic::Ordering;

/// One raw status word; zero means success. The word's width and interpretation
/// are part of the kernel contract: u32 accumulates family-defined error bits,
/// while u64 carries the first invalid logical position plus one.
///
/// A status does not synchronize or own storage. The caller observes it only
/// after the kernel completes and keeps provisional outputs unpublished on
/// failure. Argument packets continue carrying their existing primitive words.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KernelStatus<Word>(Word);

impl<Word: Copy> KernelStatus<Word> {
    pub const fn from_raw(word: Word) -> Self {
        Self(word)
    }
    pub const fn raw(self) -> Word {
        self.0
    }
}

impl KernelStatus<u32> {
    pub const SUCCESS: Self = Self(0);
    pub const fn is_success(self) -> bool {
        self.0 == 0
    }

    /// Merge error bits without losing another worker's failure. The family
    /// owns the bit meanings and their precedence when decoded.
    /// The caller resets the word to zero before each invocation, including
    /// every captured replay; contributions within that invocation accumulate.
    /// # Safety
    /// `output` covers one aligned initialized atomic u32. Concurrent accesses use
    /// atomics; the host reads only after completion. Its storage is disjoint
    /// from the kernel's other inputs and outputs.
    #[inline(always)]
    pub unsafe fn accumulate(self, output: &impl Memory<u32, Access: Writable>) {
        unsafe {
            output.atomic_rmw(AtomicOp::Or, self.0, Ordering::Relaxed, Scope::Device);
        }
    }
}

impl KernelStatus<u64> {
    pub const SUCCESS: Self = Self(0);
    pub const fn is_success(self) -> bool {
        self.0 == 0
    }

    /// Encode an invalid logical position without narrowing its payload.
    /// Panics if `position` is u64::MAX, which cannot be an index below a
    /// representable u64 length. Overflow must never become a success word.
    #[inline(always)]
    pub const fn invalid_position(position: u64) -> Self {
        Self(
            position
                .checked_add(1)
                .expect("invalid position exceeds status payload"),
        )
    }
    pub const fn position(self) -> Option<u64> {
        self.0.checked_sub(1)
    }

    /// Publish a complete single-writer result, including success for empty
    /// input. Unlike accumulated bits, this needs no prior initialization.
    /// # Safety
    /// `output` covers one aligned writable u64, disjoint from other data.
    /// Exactly one designated work item writes it; nobody reads it until completion.
    #[inline(always)]
    pub unsafe fn publish(self, output: &impl Memory<u64, Access: Writable>) {
        unsafe {
            output.store(self.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::Global;

    #[test]
    fn status_words_keep_width_alignment_and_success() {
        assert_eq!(
            (size_of::<KernelStatus<u32>>(), align_of::<KernelStatus<u32>>()),
            (size_of::<u32>(), align_of::<u32>())
        );
        assert_eq!(
            (size_of::<KernelStatus<u64>>(), align_of::<KernelStatus<u64>>()),
            (size_of::<u64>(), align_of::<u64>())
        );
        assert!(KernelStatus::<u32>::SUCCESS.is_success());
        assert!(KernelStatus::<u64>::SUCCESS.is_success());
        assert_eq!(KernelStatus::<u64>::SUCCESS.position(), None);
        assert!(!KernelStatus::from_raw(8u32).is_success());
    }

    #[test]
    fn status_publication_accumulates_bits_and_preserves_wide_positions() {
        let mut bits = 0u32;
        let output = Global::new_mut(&raw mut bits);
        // One initialized atomic word; every publication uses the same protocol.
        unsafe {
            KernelStatus::from_raw(2u32).accumulate(&output);
            KernelStatus::from_raw(1u32).accumulate(&output);
        }
        assert_eq!(bits, 3);
        let mut word = 17u64;
        for position in [0, (1u64 << 40) + 3, u64::MAX - 1] {
            let status = KernelStatus::invalid_position(position);
            assert!(!status.is_success());
            // One writer owns the aligned local word.
            unsafe {
                status.publish(&Global::new_mut(&raw mut word));
            }
            assert_eq!(KernelStatus::from_raw(word).position(), Some(position));
        }
        unsafe {
            KernelStatus::<u64>::SUCCESS.publish(&Global::new_mut(&raw mut word));
        }
        assert_eq!(word, 0);
    }

    #[test]
    #[should_panic(expected = "invalid position exceeds status payload")]
    fn unrepresentable_position_cannot_become_success() {
        let _ = KernelStatus::invalid_position(u64::MAX);
    }
}
