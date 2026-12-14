//! Cooperative unsigned arithmetic over caller-owned, least-significant-first limbs.
//!
//! One complete native subgroup processes one integer. CPU calls evaluate the
//! same algorithm over all logical lanes. Width is independent of execution
//! extent: four limbs per lane are processed at a time, then the next tile.
//! No heap allocation, operand-sized local arrays, or scratch storage is needed.
//! This bounds the source-level tile, not compiler register usage or spills.
//!
//! Views describe physical storage and logical width separately. Truncation and
//! zero-extension are explicit, allocation-free view operations. All arithmetic
//! operands have the same nonzero logical width; output has real storage for that
//! width. Memory handles retain their lifetime, initialization, alignment and
//! access obligations. No implicit signed interpretation or widening occurs.
//! Runtime width preconditions are checked by [`crate::device_assert!`] only
//! under debug assertions; disabling diagnostics does not relax the contract.
//!
//! ```
//! use clumsy_compute::{UBigInteger, big_integer::{UnsignedView, add_into}};
//! let a = UBigInteger { limbs: [u32::MAX, 0] };
//! let b = UBigInteger { limbs: [1, 0] };
//! let mut out = UBigInteger { limbs: [0; 2] };
//! let a = UnsignedView::new(a.limbs.as_ptr(), 2);
//! let b = UnsignedView::new(b.limbs.as_ptr(), 2);
//! let destination = UnsignedView::new(out.limbs.as_mut_ptr(), 2);
//! let mut carry = 0;
//! unsafe { add_into::<32>(&a, &b, &destination).write_lane(&raw mut carry, 0); }
//! assert_eq!(out.limbs, [0, 1]);
//! assert_eq!(carry, 0);
//! ```
use crate::memory::{
    Memory,
    Writable,
};
use crate::subgroup::{
    SubgroupValue,
    SubgroupWidth,
    Width,
};
use core::cmp::Ordering;

/// An unsigned integer view over a `Memory<u32>` handle.
///
/// Construction does not access memory or prove its extent. The Copy handle
/// does not extend the storage lifetime; the caller keeps its allocation alive.
/// Views alias the same backing. Zero-extension never reads beyond stored limbs.
#[derive(Clone)]
pub struct UnsignedView<M> {
    memory: M,
    stored: usize,
    limbs: usize,
}

impl<M: Memory<u32>> UnsignedView<M> {
    /// Describe `limbs` stored U32 values. The width must be nonzero.
    pub fn new(memory: M, limbs: usize) -> Self {
        crate::device_assert!(limbs > 0, "UnsignedView::new");
        Self {
            memory,
            stored: limbs,
            limbs,
        }
    }
    pub fn limbs(&self) -> usize {
        self.limbs
    }
    /// Keep only the low limbs, without copying. Requires `1..=self.limbs()`.
    pub fn truncate(mut self, limbs: usize) -> Self {
        crate::device_assert!(limbs > 0 && limbs <= self.limbs, "UnsignedView::truncate");
        self.stored = self.stored.min(limbs);
        self.limbs = limbs;
        self
    }
    /// Widen with virtual zeros. The result is read-only, not a larger allocation.
    /// The requested width must be at least `self.limbs()`.
    ///
    /// ```compile_fail
    /// use clumsy_compute::big_integer::{UnsignedView, add_into};
    /// let mut word = 0u32;
    /// let output = UnsignedView::new(&raw mut word, 1).zero_extend(2);
    /// unsafe { add_into::<32>(&output, &output, &output); }
    /// ```
    pub fn zero_extend(self, limbs: usize) -> UnsignedView<M::ReadOnly> {
        crate::device_assert!(limbs >= self.limbs, "UnsignedView::zero_extend");
        UnsignedView {
            memory: self.memory.read_only(),
            stored: self.stored,
            limbs,
        }
    }
    #[inline(always)]
    unsafe fn load(&self, index: usize) -> u32 {
        if index < self.stored {
            unsafe { self.memory.get(index) }
        } else {
            0
        }
    }
}

const TILE: usize = 4;

#[derive(Clone, Copy)]
struct Chunk {
    limbs: [u32; TILE],
    generate: bool,
    propagate: bool,
}

// Each chunk maps an incoming bit to G | (P & incoming), with mutually exclusive
// G/P for normalized results. The last preceding non-propagating chunk
// overrides all earlier chunks; otherwise retain incoming.
#[inline(always)]
fn carry(generate: u64, propagate: u64, members: u64, incoming: u32) -> u32 {
    let stops = members & !propagate;
    if stops == 0 {
        incoming
    } else {
        ((generate >> (63 - stops.leading_zeros())) & 1) as u32
    }
}

#[inline(always)]
unsafe fn add_sub<const SUB: bool, const LANES: usize>(
    lhs: &UnsignedView<impl Memory<u32>>,
    rhs: &UnsignedView<impl Memory<u32>>,
    output: &UnsignedView<impl Memory<u32, Access: Writable>>,
) -> SubgroupValue<u32, LANES>
where
    Width<LANES>: SubgroupWidth,
{
    crate::device_assume!(
        lhs.limbs == rhs.limbs && lhs.limbs == output.limbs,
        "big_integer::add_sub"
    );
    let members = SubgroupValue::full_mask();
    let full = Width::<LANES>::mask_bits(Width::<LANES>::FULL_MASK);
    let mut incoming = SubgroupValue::<u32, LANES>::splat(0);
    let mut base = 0;
    while base < lhs.limbs {
        let count = (lhs.limbs - base).min(LANES * TILE);
        let chunks = SubgroupValue::<_, LANES>::from_fn(
            #[inline(always)]
            |lane| {
                let start = lane as usize * TILE;
                let mut chunk = Chunk {
                    limbs: [0; TILE],
                    generate: false,
                    propagate: true,
                };
                let mut bit = false;
                for i in 0..TILE {
                    if start + i < count {
                        let a = unsafe { lhs.load(base + start + i) };
                        let b = unsafe { rhs.load(base + start + i) };
                        let (value, first) = if SUB {
                            a.overflowing_sub(b)
                        } else {
                            a.overflowing_add(b)
                        };
                        let (value, second) = if SUB {
                            value.overflowing_sub(bit as u32)
                        } else {
                            value.overflowing_add(bit as u32)
                        };
                        chunk.limbs[i] = value;
                        bit = first | second;
                        chunk.propagate &= value == if SUB { 0 } else { u32::MAX };
                    }
                }
                chunk.generate = bit;
                chunk
            },
        );
        let generate = unsafe {
            chunks
                .map(
                    #[inline(always)]
                    |c| c.generate,
                )
                .ballot(members)
        };
        let propagate = unsafe {
            chunks
                .map(
                    #[inline(always)]
                    |c| c.propagate,
                )
                .ballot(members)
        };
        let summaries = generate.zip(
            propagate,
            #[inline(always)]
            |g, p| (Width::<LANES>::mask_bits(g), Width::<LANES>::mask_bits(p)),
        );
        let carries = summaries.zip(
            incoming,
            #[inline(always)]
            |(g, p), bit| (g, p, bit),
        );
        let local = carries.zip(
            SubgroupValue::<u32, LANES>::lanes(),
            #[inline(always)]
            |(g, p, bit), lane| carry(g, p, (1u64 << lane) - 1, bit),
        );
        chunks
            .zip(
                local,
                #[inline(always)]
                |chunk, bit| (chunk, bit),
            )
            .for_each(
                #[inline(always)]
                |lane, (chunk, mut bit)| {
                    let start = lane as usize * TILE;
                    for (i, &limb) in chunk.limbs.iter().enumerate() {
                        if start + i < count {
                            let (value, overflow) = if SUB {
                                limb.overflowing_sub(bit)
                            } else {
                                limb.overflowing_add(bit)
                            };
                            bit = overflow as u32;
                            unsafe {
                                output.memory.set(base + start + i, value);
                            }
                        }
                    }
                },
            );
        incoming = carries.map(
            #[inline(always)]
            |(g, p, bit)| carry(g, p, full, bit),
        );
        base += count;
    }
    incoming
}

/// Store the low N limbs of lhs + rhs and return the final carry (0 or 1).
///
/// The returned SubgroupValue replicates the carry to every lane; use `write_lane`
/// for a single-writer flag output. No scratch allocation or implicit widening.
///
/// # Safety
/// Input stored limbs must satisfy Memory::load; output limbs must satisfy
/// Memory::store and must not overlap either input. Views must satisfy their
/// width preconditions, with equal nonzero logical widths for all operands.
/// GPU: one complete native LANES-wide subgroup calls convergently with common
/// views, matching hardware width and no conflicting accesses from other groups.
/// Stores are not a memory publication barrier for subsequent peer consumers.
/// CPU: call once per logical subgroup, with all backing owners alive.
#[inline(always)]
pub unsafe fn add_into<const LANES: usize>(
    lhs: &UnsignedView<impl Memory<u32>>,
    rhs: &UnsignedView<impl Memory<u32>>,
    output: &UnsignedView<impl Memory<u32, Access: Writable>>,
) -> SubgroupValue<u32, LANES>
where
    Width<LANES>: SubgroupWidth,
{
    unsafe { add_sub::<false, LANES>(lhs, rhs, output) }
}

/// Store the low N limbs of lhs - rhs and return the final borrow (0 or 1).
///
/// A borrow means lhs < rhs; the stored result wraps modulo 2^(32*N).
/// # Safety
/// The memory, width, non-overlap and participation contract of [`add_into`] applies.
#[inline(always)]
pub unsafe fn sub_into<const LANES: usize>(
    lhs: &UnsignedView<impl Memory<u32>>,
    rhs: &UnsignedView<impl Memory<u32>>,
    output: &UnsignedView<impl Memory<u32, Access: Writable>>,
) -> SubgroupValue<u32, LANES>
where
    Width<LANES>: SubgroupWidth,
{
    unsafe { add_sub::<true, LANES>(lhs, rhs, output) }
}

/// Store the low N limbs of `lhs * multiplier` and return its high word.
///
/// The returned high word is replicated to every lane and satisfies
/// `lhs * multiplier = output + high * 2^(32*N)`. Four independent products per
/// lane become an addition of their low halves and the preceding high halves;
/// only a Boolean carry crosses chunk and tile boundaries. No scratch is needed.
/// Virtual zero extension participates in the arithmetic; physical padding does
/// not change the logical width.
///
/// # Safety
/// The memory, width, non-overlap and participation contract of [`add_into`]
/// applies, with equal nonzero input/output widths and a uniform multiplier.
/// In particular, this operation is not in-place and does not publish stores to
/// subsequent peer consumers without their explicit group synchronization.
#[inline(always)]
pub unsafe fn mul_word_into<const LANES: usize>(
    lhs: &UnsignedView<impl Memory<u32>>,
    multiplier: u32,
    output: &UnsignedView<impl Memory<u32, Access: Writable>>,
) -> SubgroupValue<u32, LANES>
where
    Width<LANES>: SubgroupWidth,
{
    crate::device_assume!(lhs.limbs == output.limbs, "big_integer::mul_word_into");
    let members = SubgroupValue::full_mask();
    let full = Width::<LANES>::mask_bits(Width::<LANES>::FULL_MASK);
    let mut incoming = SubgroupValue::<u32, LANES>::splat(0);
    let mut base = 0;
    while base < lhs.limbs {
        let count = (lhs.limbs - base).min(LANES * TILE);
        let chunks = SubgroupValue::<_, LANES>::from_fn(
            #[inline(always)]
            |lane| {
                let start = lane as usize * TILE;
                let mut chunk = Chunk {
                    limbs: [0; TILE],
                    generate: false,
                    propagate: true,
                };
                let mut high = if start < count && base + start > 0 {
                    (unsafe { lhs.load(base + start - 1) } as u64 * multiplier as u64) >> 32
                } else {
                    0
                };
                let mut bit = 0;
                for i in 0..TILE {
                    if start + i < count {
                        let product = unsafe { lhs.load(base + start + i) } as u64 * multiplier as u64;
                        let sum = product as u32 as u64 + high + bit;
                        chunk.limbs[i] = sum as u32;
                        chunk.propagate &= sum as u32 == u32::MAX;
                        bit = sum >> 32;
                        high = product >> 32;
                    }
                }
                chunk.generate = bit != 0;
                chunk
            },
        );
        let generate = unsafe {
            chunks
                .map(
                    #[inline(always)]
                    |c| c.generate,
                )
                .ballot(members)
        };
        let propagate = unsafe {
            chunks
                .map(
                    #[inline(always)]
                    |c| c.propagate,
                )
                .ballot(members)
        };
        let carries = generate
            .zip(
                propagate,
                #[inline(always)]
                |g, p| (Width::<LANES>::mask_bits(g), Width::<LANES>::mask_bits(p)),
            )
            .zip(
                incoming,
                #[inline(always)]
                |(g, p), bit| (g, p, bit),
            );
        let local = carries.zip(
            SubgroupValue::<u32, LANES>::lanes(),
            #[inline(always)]
            |(g, p, bit), lane| carry(g, p, (1u64 << lane) - 1, bit),
        );
        chunks
            .zip(
                local,
                #[inline(always)]
                |chunk, bit| (chunk, bit),
            )
            .for_each(
                #[inline(always)]
                |lane, (chunk, mut bit)| {
                    let start = lane as usize * TILE;
                    for (i, &limb) in chunk.limbs.iter().enumerate() {
                        if start + i < count {
                            let (value, overflow) = limb.overflowing_add(bit);
                            bit = overflow as u32;
                            unsafe {
                                output.memory.set(base + start + i, value);
                            }
                        }
                    }
                },
            );
        incoming = carries.map(
            #[inline(always)]
            |(g, p, bit)| carry(g, p, full, bit),
        );
        base += count;
    }
    let high = ((unsafe { lhs.load(lhs.limbs - 1) } as u64 * multiplier as u64) >> 32) as u32;
    // For nonzero multiplier the high half is at most multiplier-1; for zero,
    // both high and bit are zero. Adding the final bit therefore fits.
    incoming.map(
        #[inline(always)]
        |bit| high + bit,
    )
}

/// Compare equal-width unsigned operands, replicating the ordering to every lane.
///
/// # Safety
/// The input memory, width and participation contract of [`add_into`] applies. Inputs
/// may alias each other; there is no output memory or scratch.
#[inline(always)]
pub unsafe fn compare<const LANES: usize>(
    lhs: &UnsignedView<impl Memory<u32>>,
    rhs: &UnsignedView<impl Memory<u32>>,
) -> SubgroupValue<Ordering, LANES>
where
    Width<LANES>: SubgroupWidth,
{
    crate::device_assume!(lhs.limbs == rhs.limbs, "big_integer::compare");
    let members = SubgroupValue::full_mask();
    let mut result = SubgroupValue::<_, LANES>::splat(Ordering::Equal);
    let mut base = 0;
    while base < lhs.limbs {
        let count = (lhs.limbs - base).min(LANES * TILE);
        let local = SubgroupValue::<_, LANES>::from_fn(
            #[inline(always)]
            |lane| {
                let start = lane as usize * TILE;
                let mut order = Ordering::Equal;
                for i in 0..TILE {
                    if start + i < count {
                        let next = unsafe { lhs.load(base + start + i).cmp(&rhs.load(base + start + i)) };
                        if next != Ordering::Equal {
                            order = next;
                        }
                    }
                }
                order
            },
        );
        let less = unsafe {
            local
                .map(
                    #[inline(always)]
                    |o| o == Ordering::Less,
                )
                .ballot(members)
        };
        let greater = unsafe {
            local
                .map(
                    #[inline(always)]
                    |o| o == Ordering::Greater,
                )
                .ballot(members)
        };
        result = less
            .zip(
                greater,
                #[inline(always)]
                |l, g| (Width::<LANES>::mask_bits(l), Width::<LANES>::mask_bits(g)),
            )
            .zip(
                result,
                #[inline(always)]
                |(l, g), previous| {
                    let different = l | g;
                    if different == 0 {
                        previous
                    } else if g & (1u64 << (63 - different.leading_zeros())) != 0 {
                        Ordering::Greater
                    } else {
                        Ordering::Less
                    }
                },
            );
        base += count;
    }
    result
}
