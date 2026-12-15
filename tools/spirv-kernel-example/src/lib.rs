//! A shader donor for the data, unary, binary, ternary, NN and reduce families, plus
//! primitive entries written by hand.
//!
//! Each family `#[kernel]` already exports a zero-argument shader entry under
//! its own name, which decodes its packet through `clumsy_compute::shader_arg`: one
//! storage binding per `Global` field in field order, then the packet's host
//! bytes in the next binding. This crate links those families, with the
//! entries selected by its Cargo features, so the builder can pick them.
//!
//! The primitive entries qualify explicit unaligned U32 memory IO, storage
//! accesses before their root, signed I32 shifts, the other signed I32
//! operations and conversions, four workgroup exchanges through shared
//! memory and the workgroup barrier, the atomic operations on storage and
//! workgroup words, the subgroup operations of both kinds of record, and workgroup
//! workers with a value for each logical subgroup.
//! Bindings 0/1/2 hold input, RHS or alternate input, and output respectively.
//! Binding 3 is an immutable U32 packet: `[len, input_byte_offset,
//! rhs_byte_offset, output_byte_offset, word4]`. The README lists each entry's
//! bounds and use of word 4, such as the workgroup entry's active worker count.
#![no_std]

use clumsy_compute::subgroup::SubgroupValue;

// Rust links a dependency only when the crate names it; these hold the
// generated family entries.
#[cfg(clumsy_spirv)]
extern crate clumsy_kernels_binary;
#[cfg(clumsy_spirv)]
extern crate clumsy_kernels_data;
#[cfg(clumsy_spirv)]
extern crate clumsy_kernels_nn;
#[cfg(clumsy_spirv)]
extern crate clumsy_kernels_reduce;
#[cfg(clumsy_spirv)]
extern crate clumsy_kernels_ternary;
#[cfg(clumsy_spirv)]
extern crate clumsy_kernels_unary;

/// Maximum logical length accepted by this example's bounded packet.
pub const MAX_ELEMENTS: u32 = 0x07ff_ffff;
/// Maximum byte origin accepted by this example's bounded packet.
pub const MAX_BYTE_OFFSET: u32 = 0x3fff_fffc;
/// Number of initialized U32 words in the example metadata packet.
pub const PARAM_WORDS: usize = 5;
/// Workgroup size, in X, that the entries using workgroup memory are written
/// for. A build with another size makes them return without writing.
pub const WORKGROUP_LANES: usize = 64;
/// Largest round count the relay and walk entries accept from packet word 4.
pub const MAX_RELAY_ROUNDS: u32 = 256;
/// Leading output words that the atomic entry's whole dispatch folds into.
pub const TALLY_WORDS: usize = 8;
/// Number of lanes in each logical subgroup, independent of hardware width.
pub const LOGICAL_SUBGROUP_SIZE: usize = 32;
/// U32 words the subgroup entry writes for each lane.
pub const WORDS_PER_LANE: usize = 15;
/// U32 words the workgroup entry writes for each invocation.
pub const WORDS_PER_WORK_ITEM: usize = 6;

/// Stateful byte/half-word constructors, returning the value checksum, final
/// callback state, visit count and index-order checksum. Ordinary arrays keep
/// the constructor's evaluation order visible to the shader qualification.
#[inline(always)]
pub fn private_arrays(seed: u32, half: bool) -> [u32; 4] {
    use clumsy_compute::simd::VectorElement;
    let mut state = seed;
    let mut visits = 0u32;
    let mut order = 0u32;
    macro_rules! construct {
        ($ty:ty) => {{
            let values = <$ty as VectorElement<16>>::mapped(|index| {
                visits += 1;
                order = order.wrapping_mul(17).wrapping_add(index as u32);
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223 + index as u32);
                state as $ty
            });
            let mut checksum = 0u32;
            for value in values {
                checksum = checksum.wrapping_mul(257).wrapping_add(value as u32);
            }
            checksum
        }};
    }
    let checksum = if half { construct!(u16) } else { construct!(u8) };
    [checksum, state, visits, order]
}

/// Exercise each shader collective on one logical subgroup of `values`.
/// `put(word, result)` receives result `word` of
/// `0..WORDS_PER_LANE`: the lane; shuffles by XOR 1, by index `lane + 3`, down 5
/// and, in 16-lane partitions, up 2; the ballot of odd values; a butterfly sum;
/// the sum and the maximum; the XOR of the lane's half; the lanes
/// that share the value's two low bits; the half's votes on bit 7 with its
/// first lane and whether the lane is that one; an XOR 2 shuffle among the
/// even lanes alone; and the sum and match over a subset of lanes. A logical
/// subgroup keeps its first eight lanes if its first value is odd, all 32
/// otherwise. Two logical subgroups sharing a hardware subgroup can therefore
/// walk ballots of different lengths.
///
/// A logical subgroup past the input passes `live = false` and no lane values.
/// It still reaches every collective with the rest of its workgroup.
///
/// # Safety
/// Each logical subgroup calls with its own values and uniform `live`.
/// Every invocation in the workgroup must participate.
#[inline(always)]
pub unsafe fn subgroup_exchange(
    live: bool,
    values: SubgroupValue<u32, LOGICAL_SUBGROUP_SIZE>,
    mut put: impl FnMut(usize, SubgroupValue<u32, LOGICAL_SUBGROUP_SIZE>),
) {
    type Lanes = SubgroupValue<u32, LOGICAL_SUBGROUP_SIZE>;
    // Derive every mask from these two values so idle subgroups stay empty.
    let executing = SubgroupValue::<bool, LOGICAL_SUBGROUP_SIZE>::splat(live);
    let full = Lanes::full_mask().restrict(executing);
    let lanes = Lanes::lanes().restrict(executing);
    let halves = lanes.map(|lane| if lane < 16 { 0x0000_ffffu32 } else { 0xffff_0000 });
    unsafe {
        put(0, lanes);
        put(1, values.shuffle_xor::<32>(full, Lanes::splat(1)));
        put(2, values.shuffle::<32>(full, lanes.map(|lane| lane + 3)));
        put(3, values.shuffle_down::<32>(full, Lanes::splat(5)));
        put(4, values.shuffle_up::<16>(full, Lanes::splat(2)));
        put(5, values.map(|value| value & 1 != 0).ballot(full));
        put(
            6,
            values.fold_shuffle_xor::<32>(full, 16, |distance| distance / 2, u32::wrapping_add),
        );
        put(7, values.reduce_add(full));
        put(8, values.reduce_max(full));
        put(9, values.reduce_xor(halves));
        put(10, values.map(|value| value & 3).match_any(full));
        let high = values.map(|value| value & 0x80 != 0);
        let (first, leader) = halves.elect_first();
        let votes = high
            .any(halves)
            .zip(high.all(halves), |any, all| u32::from(any) | u32::from(all) << 1)
            .zip(high.uniform(halves), |bits, uniform| bits | u32::from(uniform) << 2);
        put(
            11,
            votes
                .zip(first, |bits, first| bits | first << 8)
                .zip(leader, |bits, leader| bits | u32::from(leader) << 16),
        );
        let even = lanes.map(|lane| lane & 1 == 0);
        put(
            12,
            values.restrict(even).shuffle_xor::<32>(
                lanes.map(|_| 0x5555_5555).restrict(even),
                lanes.map(|_| 2).restrict(even),
            ),
        );
        let first = values.shuffle::<32>(full, Lanes::splat(0));
        let kept = lanes.zip(first, |lane, first| first & 1 == 0 || lane < 8);
        let members = first
            .map(|first| if first & 1 == 0 { u32::MAX } else { 0xff })
            .restrict(kept);
        let few = values.restrict(kept);
        put(13, few.reduce_add(members));
        put(14, few.map(|value| value & 3).match_any(members));
    }
}

/// Qualify explicit unaligned U32 IO through existing byte-addressed handles.
///
/// This small primitive exercise is separate from the reused family
/// entries. The normal execution queries assign one contiguous four-byte
/// record at a time to each worker; CPU execution visits every record once.
///
/// # Safety
/// Both views contain `len * 4` valid bytes, with readable initialized input,
/// writable output and disjoint physical storage words. Every touched U32 word
/// is initialized and allocated, including padding. Launch Y/Z dimensions are
/// one; linear coordinates, byte offsets and loop increments fit usize/isize.
/// The shader backend requires atomic masked stores for adjacent unaligned
/// records whose distinct logical bytes share a physical word.
#[inline(always)]
pub unsafe fn copy_u32_unaligned(
    input: clumsy_compute::memory::Global<u8>,
    output: clumsy_compute::memory::Global<u8, clumsy_compute::memory::ReadWrite>,
    len: usize,
) {
    use clumsy_compute::{
        execution,
        memory::Memory,
    };

    let mut at = execution::global_id_x();
    let step = execution::global_size_x();
    while at < len {
        let byte = at * size_of::<u32>();
        let value = unsafe { input.offset_elements(byte).load_unaligned::<u32>() };
        unsafe { output.offset_elements(byte).store_unaligned(value) };
        at += step;
    }
}

#[cfg(clumsy_spirv)]
mod shaders {
    use clumsy_compute::{
        execution,
        memory::{
            AtomicOp,
            Memory,
            Scope,
            bounded,
        },
        spirv::{
            buffer,
            buffer_mut,
            param_u32,
        },
        workgroup,
    };
    use core::sync::atomic::Ordering;

    /// Keep the runtime count and resource origins in a bounded 32-bit domain.
    /// At most eight bytes per element fit this count with the largest
    /// origin in signed WASM32. Wider entries impose a smaller count.
    /// The returned origins clear the bits the alignment check found clear.
    /// The check on `input | rhs | output` does not show LLVM that each origin
    /// is aligned; the mask does, so aligned U32 and F32 accesses lower to
    /// whole words instead of byte-assembly leaves.
    #[inline(always)]
    unsafe fn packet<const ALIGN: u32>() -> Option<(usize, [u32; 3])> {
        let len = unsafe { param_u32(0) };
        let input = unsafe { param_u32(1) };
        let rhs = unsafe { param_u32(2) };
        let output = unsafe { param_u32(3) };
        if len > super::MAX_ELEMENTS
            || input > super::MAX_BYTE_OFFSET
            || rhs > super::MAX_BYTE_OFFSET
            || output > super::MAX_BYTE_OFFSET
            || (input | rhs | output) & (ALIGN - 1) != 0
        {
            return None;
        }
        let aligned = !(ALIGN - 1);
        Some((len as usize, [input & aligned, rhs & aligned, output & aligned]))
    }

    /// Copy through roots placed just after each span, so every access sits
    /// at a negative displacement from its root.
    ///
    /// # Safety
    /// The shared packet/dispatch contract holds; both payloads contain `len`
    /// values after their origins, and each binding extends past the end of
    /// its span so the root stays inside it.
    #[inline(always)]
    unsafe fn copy_from_end<T: clumsy_compute::memory::MemoryValue>(input_offset: u32, output_offset: u32, len: usize) {
        let span = (len * size_of::<T>()) as u32;
        let input = unsafe { buffer::<T, 0>(input_offset + span) };
        let output = unsafe { buffer_mut::<T, 2>(output_offset + span) };
        let mut at = execution::global_id_x();
        let step = execution::global_size_x();
        while at < len {
            let back = (len - at).wrapping_neg();
            let value = unsafe { input.offset_elements(back).get(0usize) };
            unsafe { output.offset_elements(back).set(0usize, value) };
            at += step;
        }
    }

    /// U32 copy whose whole-word accesses all precede their roots.
    ///
    /// # Safety
    /// `copy_from_end`'s contract holds.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn clumsy_spirv_copy_u32_from_end() {
        let Some((len, [input_offset, _, output_offset])) = (unsafe { packet::<4>() }) else {
            return;
        };
        unsafe { copy_from_end::<u32>(input_offset, output_offset, len) };
    }

    /// Byte copy whose packed accesses all precede their roots.
    ///
    /// # Safety
    /// `copy_from_end`'s contract holds. Input/output physical words are
    /// disjoint and initialized, including padding and untouched neighbor bytes.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn clumsy_spirv_copy_u8_from_end() {
        let Some((len, [input_offset, _, output_offset])) = (unsafe { packet::<1>() }) else {
            return;
        };
        unsafe { copy_from_end::<u8>(input_offset, output_offset, len) };
    }

    /// Shift each I32 right by its index modulo 32, keeping the sign.
    ///
    /// # Safety
    /// The shared packet/dispatch contract holds; input and output contain
    /// `len` I32 values.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn clumsy_spirv_shift_right_i32() {
        let Some((len, [input_offset, _, output_offset])) = (unsafe { packet::<4>() }) else {
            return;
        };
        let input = unsafe { buffer::<i32, 0>(input_offset) };
        let output = unsafe { buffer_mut::<i32, 2>(output_offset) };
        let mut at = execution::global_id_x();
        let step = execution::global_size_x();
        while at < len {
            let value = unsafe { input.get(at) };
            unsafe { output.set(at, value >> (at & 31)) };
            at += step;
        }
    }

    /// Shift each ordinary I64 right by its index modulo 64, keeping the sign.
    ///
    /// # Safety
    /// The shared packet/dispatch contract holds; input and output contain
    /// `len` aligned I64 values after their byte origins.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn clumsy_spirv_shift_right_i64() {
        let Some((len, [input_offset, _, output_offset])) = (unsafe { packet::<8>() }) else {
            return;
        };
        let input = unsafe { buffer::<i64, 0>(input_offset) };
        let output = unsafe { buffer_mut::<i64, 2>(output_offset) };
        let mut at = execution::global_id_x();
        let step = execution::global_size_x();
        while at < len {
            let value = unsafe { input.get(at) };
            unsafe { output.set(at, value >> (at & 63)) };
            at += step;
        }
    }

    /// Compute ordinary signed I64 remainder, with zero for an undefined pair.
    ///
    /// # Safety
    /// The shared packet/dispatch contract holds and all three buffers contain
    /// `len` aligned I64 values after their byte origins.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn clumsy_spirv_remainder_i64() {
        let Some((len, [lhs_offset, rhs_offset, output_offset])) = (unsafe { packet::<8>() }) else {
            return;
        };
        let lhs = unsafe { buffer::<i64, 0>(lhs_offset) };
        let rhs = unsafe { buffer::<i64, 1>(rhs_offset) };
        let output = unsafe { buffer_mut::<i64, 2>(output_offset) };
        let mut at = execution::global_id_x();
        let step = execution::global_size_x();
        while at < len {
            let a = unsafe { lhs.get(at) };
            let b = unsafe { rhs.get(at) };
            unsafe { output.set(at, a.checked_rem(b).unwrap_or(0)) };
            at += step;
        }
    }

    /// Compute checked unsigned and signed quotient/remainder from the same bits.
    /// The four output U64 values are unsigned quotient/remainder followed by
    /// signed quotient/remainder bits, with zero for an undefined input pair.
    ///
    /// # Safety
    /// The shared packet/dispatch contract holds. Input and RHS contain `len`
    /// aligned U64 values; output contains `4 * len` aligned U64 values.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn clumsy_spirv_divrem_i64_u64() {
        let Some((len, [lhs_offset, rhs_offset, output_offset])) = (unsafe { packet::<8>() }) else {
            return;
        };
        if len > (super::MAX_ELEMENTS / 4) as usize {
            return;
        }
        let lhs = unsafe { buffer::<u64, 0>(lhs_offset) };
        let rhs = unsafe { buffer::<u64, 1>(rhs_offset) };
        let output = unsafe { buffer_mut::<u64, 2>(output_offset) };
        let mut at = execution::global_id_x();
        let step = execution::global_size_x();
        while at < len {
            let a = unsafe { lhs.get(at) };
            let b = unsafe { rhs.get(at) };
            unsafe {
                output.set(4 * at, a.checked_div(b).unwrap_or(0));
                output.set(4 * at + 1, a.checked_rem(b).unwrap_or(0));
                output.set(4 * at + 2, (a as i64).checked_div(b as i64).unwrap_or(0) as u64);
                output.set(4 * at + 3, (a as i64).checked_rem(b as i64).unwrap_or(0) as u64);
            }
            at += step;
        }
    }

    /// Fold signed I32 minimum and maximum into the first two output words.
    ///
    /// # Safety
    /// The shared packet/dispatch contract holds. Input contains `len` I32
    /// values and output contains two initialized, exclusively atomic words.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn clumsy_spirv_extrema_atomic_i32() {
        let Some((len, [input_offset, _, output_offset])) = (unsafe { packet::<4>() }) else {
            return;
        };
        let input = unsafe { buffer::<i32, 0>(input_offset) };
        let output = unsafe { buffer_mut::<i32, 2>(output_offset) };
        let mut at = execution::global_id_x();
        let step = execution::global_size_x();
        while at < len {
            let value = unsafe { input.get(at) };
            unsafe {
                output.atomic_rmw(AtomicOp::Min, value, Ordering::Relaxed, Scope::Device);
                output
                    .offset_elements(1)
                    .atomic_rmw(AtomicOp::Max, value, Ordering::Relaxed, Scope::Device);
            }
            at += step;
        }
    }

    /// Apply each signed I32 operation and conversion to an input/RHS pair,
    /// writing eight results per element: the quotient of input by RHS and
    /// the remainder of RHS by input (zero where either is undefined), minimum,
    /// maximum, wrapping absolute value, the F32 bits of the input with its
    /// low byte cleared, the saturating I32 of the RHS bits read as F32, and
    /// that F32 truncated where its magnitude is below 10^9 (zero elsewhere).
    /// The remainder swaps its operands so LLVM cannot derive it from the
    /// quotient.
    ///
    /// # Safety
    /// The shared packet/dispatch contract holds with `len` at most
    /// `MAX_ELEMENTS / 8`; input and RHS contain `len` I32 values and output
    /// `8 * len`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn clumsy_spirv_signed_ops_i32() {
        let Some((len, [lhs_offset, rhs_offset, output_offset])) = (unsafe { packet::<4>() }) else {
            return;
        };
        if len > (super::MAX_ELEMENTS / 8) as usize {
            return;
        }
        let lhs = unsafe { buffer::<i32, 0>(lhs_offset) };
        let rhs = unsafe { buffer::<i32, 1>(rhs_offset) };
        let output = unsafe { buffer_mut::<i32, 2>(output_offset) };
        let mut at = execution::global_id_x();
        let step = execution::global_size_x();
        while at < len {
            let a = unsafe { lhs.get(at) };
            let b = unsafe { rhs.get(at) };
            let real = f32::from_bits(b as u32);
            // Compared on the bits: WGSL lets a driver assume that no NaN or
            // infinity occurs.
            let truncated = if (b as u32 & 0x7fff_ffff) < 1.0e9f32.to_bits() {
                unsafe { real.to_int_unchecked::<i32>() }
            } else {
                0
            };
            unsafe {
                output.set(8 * at, a.checked_div(b).unwrap_or(0));
                output.set(8 * at + 1, b.checked_rem(a).unwrap_or(0));
                output.set(8 * at + 2, a.min(b));
                output.set(8 * at + 3, a.max(b));
                output.set(8 * at + 4, a.wrapping_abs());
                output.set(8 * at + 5, ((a & !0xff) as f32).to_bits() as i32);
                output.set(8 * at + 6, real as i32);
                output.set(8 * at + 7, truncated);
            }
            at += step;
        }
    }

    /// Exercise cross-word U32 loads/stores at dynamic byte origins.
    ///
    /// # Safety
    /// The shared packet/dispatch contract and `copy_u32_unaligned`'s complete
    /// storage contract hold. Both payloads contain `len * 4` contiguous bytes.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn clumsy_spirv_copy_u32_unaligned() {
        let Some((len, [input_offset, _, output_offset])) = (unsafe { packet::<1>() }) else {
            return;
        };
        let input = unsafe { buffer::<u8, 0>(input_offset) };
        let output = unsafe { buffer_mut::<u8, 2>(output_offset) };
        unsafe { super::copy_u32_unaligned(input, output, len) };
    }

    /// Copy a 16-byte prefix into each lane's uninitialized workgroup slot,
    /// zero its suffix, then publish the opposite lane's complete slot.
    /// Packet word four supplies valid bytes (0..16) and an advisory hint in bits 8..9.
    ///
    /// # Safety
    /// The shared packet contract holds with 16-byte origins. Each active lane
    /// owns one input/output span of 16 bytes, including physical source padding.
    /// Workgroup size is WORKGROUP_LANES; dispatch at least len.div_ceil(WORKGROUP_LANES) groups.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn clumsy_spirv_copy_prefix_workgroup() {
        use clumsy_compute::memory::{
            AsyncCopyTarget,
            CpAsync,
            L2Prefetch,
        };
        const LANES: usize = super::WORKGROUP_LANES;
        let Some((len, [input_offset, _, output_offset])) = (unsafe { packet::<16>() }) else {
            return;
        };
        let control = unsafe { param_u32(4) };
        let valid = (control & 31) as usize;
        if execution::workgroup_size_x() != LANES as u32 || len > super::MAX_ELEMENTS as usize / 2 || valid > 16 {
            return;
        }
        let lane = execution::local_id_x() as usize % LANES;
        let row = execution::workgroup_id_x() as usize;
        if row >= len.div_ceil(LANES) {
            return;
        }
        let at = row * LANES + lane;
        let input = unsafe { buffer::<u8, 0>(input_offset) };
        let output = unsafe { buffer_mut::<u8, 2>(output_offset) };
        let valid = if at < len { valid } else { 0 };
        let source = if valid != 0 {
            input.offset_elements(at * 16)
        } else {
            input
        };
        let hint = match (control >> 8) & 3 {
            0 => L2Prefetch::None,
            1 => L2Prefetch::B64,
            2 => L2Prefetch::B128,
            _ => L2Prefetch::B256,
        };
        clumsy_compute::shared_memory!(scratch: [u8; LANES * 16], align = 16);
        unsafe {
            AsyncCopyTarget::copy(&source, &scratch.offset_elements(lane * 16), 16, valid, hint);
            CpAsync::commit_group().wait();
            workgroup::barrier();
        }
        if at < len {
            let opposite = LANES - 1 - lane;
            unsafe {
                scratch
                    .offset_elements(opposite * 16)
                    .cp_async(&output.offset_elements(at * 16), 16)
            };
        }
    }

    /// Copy an ordinary Rust value, including arrays and wide integers.
    ///
    /// # Safety
    /// The views own disjoint, initialized spans of `len * size_of::<T>()`
    /// bytes. Physical words include initialized padding. Index arithmetic
    /// fits signed WASM32; adjacent writers own disjoint logical bytes.
    #[inline(always)]
    unsafe fn copy_storage<T: clumsy_compute::memory::MemoryValue>(
        input: clumsy_compute::memory::Global<u8>,
        output: clumsy_compute::memory::Global<u8, clumsy_compute::memory::ReadWrite>,
        len: usize,
    ) {
        let mut at = execution::global_id_x();
        let step = execution::global_size_x();
        while at < len {
            let byte = at * size_of::<T>();
            let value = unsafe { input.offset_elements(byte).load_unaligned::<T>() };
            unsafe { output.offset_elements(byte).store_unaligned(value) };
            at += step;
        }
    }

    /// One through sixteen bytes with original Rust layout and byte origins.
    /// Packet word four selects the byte count in bits 0..4 and input 1 in bit 8.
    ///
    /// # Safety
    /// The shared packet/dispatch contract and `copy_storage`'s contract hold
    /// for the selected width and input. Both inputs' physical words remain
    /// immutable during the dispatch; output words are disjoint from them.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn clumsy_spirv_copy_storage() {
        let Some((len, [input_offset, rhs_offset, output_offset])) = (unsafe { packet::<1>() }) else {
            return;
        };
        if len > super::MAX_ELEMENTS as usize / 2 {
            return;
        }
        let control = unsafe { param_u32(4) };
        let input = if control & 256 == 0 {
            unsafe { buffer::<u8, 0>(input_offset) }
        } else {
            unsafe { buffer::<u8, 1>(rhs_offset) }
        };
        let output = unsafe { buffer_mut::<u8, 2>(output_offset) };
        macro_rules! copy {
            ($ty:ty) => {
                unsafe { copy_storage::<$ty>(input, output, len) }
            };
        }
        match control & 31 {
            1 => copy!(u8),
            2 => copy!(u16),
            3 => copy!(clumsy_compute::U24),
            4 => copy!(u32),
            5 => copy!([u8; 5]),
            6 => copy!([u8; 6]),
            7 => copy!([u8; 7]),
            8 => copy!(u64),
            9 => copy!([u8; 9]),
            10 => copy!([u8; 10]),
            11 => copy!([u8; 11]),
            12 => copy!([u8; 12]),
            13 => copy!([u8; 13]),
            14 => copy!([u8; 14]),
            15 => copy!([u8; 15]),
            16 => copy!(u128),
            _ => {}
        }
    }

    /// Reconstruct and update consecutive U24 values at their three-byte stride.
    ///
    /// # Safety
    /// The shared packet/dispatch contract holds. Input and output each contain
    /// `len * 3` initialized bytes and have the physical padding and ownership
    /// required by `copy_storage`. Packet word four is the U32 XOR operand.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn clumsy_spirv_u24_roundtrip() {
        let Some((len, [input_offset, _, output_offset])) = (unsafe { packet::<1>() }) else {
            return;
        };
        let input = unsafe { buffer::<clumsy_compute::U24, 0>(input_offset) };
        let output = unsafe { buffer_mut::<clumsy_compute::U24, 2>(output_offset) };
        let mask = unsafe { param_u32(4) };
        let mut at = execution::global_id_x();
        let step = execution::global_size_x();
        while at < len {
            let value = unsafe { input.get(at) }.get();
            unsafe { output.set(at, clumsy_compute::U24::new(value ^ mask)) };
            at += step;
        }
    }

    /// Stateful ordinary byte/half-word arrays; word four selects half-words.
    ///
    /// # Safety
    /// The shared packet/dispatch contract holds. Input contains `len` U32
    /// seeds; output owns four U32 results per seed after its byte origin.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn clumsy_spirv_private_arrays() {
        let Some((len, [input_offset, _, output_offset])) = (unsafe { packet::<4>() }) else {
            return;
        };
        if len > super::MAX_ELEMENTS as usize / 2 {
            return;
        }
        let half = unsafe { param_u32(4) } != 0;
        let input = unsafe { buffer::<u32, 0>(input_offset) };
        let output = unsafe { buffer_mut::<u32, 2>(output_offset) };
        let mut at = execution::global_id_x();
        let step = execution::global_size_x();
        while at < len {
            let result = super::private_arrays(unsafe { input.get(at) }, half);
            for (word, value) in result.into_iter().enumerate() {
                unsafe { output.set(4 * at + word, value) };
            }
            at += step;
        }
    }

    /// Sum each `WORKGROUP_LANES`-value F32 row with a butterfly exchange.
    ///
    /// One workgroup owns one row. Each invocation publishes its partial sum in
    /// workgroup memory, waits at the workgroup barrier and adds the partner whose
    /// index differs in the round's bit: the same pairing order as a butterfly
    /// XOR-shuffle reduction, so every invocation ends with the row total. The
    /// two halves of the scratch alternate so one barrier per round also
    /// separates a round's loads from the next round's stores. Positions past
    /// `len` contribute zero without skipping a barrier.
    ///
    /// # Safety
    /// The shared packet contract holds. The workgroup size is
    /// `WORKGROUP_LANES` by one by one and the dispatch covers
    /// `len.div_ceil(WORKGROUP_LANES)` workgroups in X only. Input contains
    /// `len` F32 values; output contains one writable F32 per dispatched row.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn clumsy_spirv_butterfly_sum_f32() {
        const LANES: usize = super::WORKGROUP_LANES;
        let Some((len, [input_offset, _, output_offset])) = (unsafe { packet::<4>() }) else {
            return;
        };
        if execution::workgroup_size_x() != LANES as u32 {
            return;
        }
        let input = unsafe { buffer::<f32, 0>(input_offset) };
        let output = unsafe { buffer_mut::<f32, 2>(output_offset) };
        // The remainder is the identity for this workgroup size; it states the
        // index bound the workgroup-memory lowering has to prove.
        let lane = execution::local_id_x() % LANES as u32;
        let row = execution::workgroup_id_x() as usize;
        // A whole workgroup leaves together, so no barrier loses a participant.
        if row >= len.div_ceil(LANES) {
            return;
        }
        let at = row * LANES + lane as usize;
        let mut sum = if at < len { unsafe { input.get(at) } } else { 0.0 };

        clumsy_compute::shared_memory!(scratch: [f32; 2 * LANES], align = 4);
        let mut half = 0;
        let mut distance = LANES as u32 / 2;
        while distance != 0 {
            unsafe { scratch.set((half + lane) as usize, sum) };
            unsafe { workgroup::barrier() };
            sum += unsafe { scratch.get((half + (lane ^ distance)) as usize) };
            half = LANES as u32 - half;
            distance /= 2;
        }
        if lane == 0 {
            unsafe { output.set(row, sum) };
        }
    }

    /// Pass one U32 word around a workgroup and record what every lane saw.
    ///
    /// One workgroup owns one input seed and `WORKGROUP_LANES` output words.
    /// Lane zero publishes the seed in a one-word workgroup slot. Each round
    /// every lane reads the slot and folds it into its own digest, then a
    /// single lane, which changes with the round, replaces the word with one
    /// derived from what it read. Barriers separate the reads from the write
    /// and the write from the next round's reads, so all lanes of a row end
    /// with the same digest. The slot is re-read across barriers inside a
    /// loop whose trip count is known only at run time.
    ///
    /// # Safety
    /// The shared packet contract holds; packet word 4 supplies the round
    /// count, at most `MAX_RELAY_ROUNDS`. The workgroup size is
    /// `WORKGROUP_LANES` by one by one and the dispatch covers
    /// `len.div_ceil(WORKGROUP_LANES)` workgroups in X only. Input contains one
    /// U32 seed per dispatched row; output contains `len` writable U32 values.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn clumsy_spirv_relay_u32() {
        const LANES: usize = super::WORKGROUP_LANES;
        let Some((len, [input_offset, _, output_offset])) = (unsafe { packet::<4>() }) else {
            return;
        };
        let rounds = unsafe { param_u32(4) };
        if execution::workgroup_size_x() != LANES as u32 || rounds > super::MAX_RELAY_ROUNDS {
            return;
        }
        let input = unsafe { buffer::<u32, 0>(input_offset) };
        let output = unsafe { buffer_mut::<u32, 2>(output_offset) };
        let lane = execution::local_id_x() % LANES as u32;
        let row = execution::workgroup_id_x() as usize;
        // A whole workgroup leaves together, so no barrier loses a participant.
        if row >= len.div_ceil(LANES) {
            return;
        }

        clumsy_compute::shared_memory!(slot: [u32; 1], align = 4);
        if lane == 0 {
            unsafe { slot.set(0, input.get(row)) };
        }
        unsafe { workgroup::barrier() };
        let mut digest = 0u32;
        let mut round = 0;
        while round < rounds {
            let seen = unsafe { slot.get(0) };
            digest = digest.wrapping_mul(0x0100_0193) ^ seen;
            unsafe { workgroup::barrier() };
            let writer = (round + 1) % LANES as u32;
            if lane == writer {
                unsafe { slot.set(0, seen.wrapping_mul(0x9e37_79b9).wrapping_add(writer + 1)) };
            }
            unsafe { workgroup::barrier() };
            round += 1;
        }
        // The mask is the identity for a row of an admitted packet. It restates
        // the index bound after the loop, where LLVM's range analysis no longer
        // carries the packet guard to the store.
        let at = (row * LANES + lane as usize) & super::MAX_ELEMENTS as usize;
        if at < len {
            unsafe { output.set(at, digest) };
        }
    }

    /// Hand each lane's U32 to the opposite lane as a byte, a U16 and an
    /// unaligned U32 held in workgroup memory.
    ///
    /// Every invocation stores the low byte of its input value, the next
    /// sixteen bits and the whole value at byte `1 + 4 * lane`, so neighboring
    /// lanes write different bytes of the same physical words and each U32
    /// spans two of them. After the barrier it loads the three values that lane
    /// `WORKGROUP_LANES - 1 - lane` stored. Positions past `len` store zero
    /// without skipping the barrier.
    ///
    /// # Safety
    /// The shared packet contract holds. The workgroup size is
    /// `WORKGROUP_LANES` by one by one and the dispatch covers
    /// `len.div_ceil(WORKGROUP_LANES)` workgroups in X only. Input contains
    /// `len` U32 values; output contains `3 * len` writable U32 values.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn clumsy_spirv_mirror_packed_u32() {
        const LANES: usize = super::WORKGROUP_LANES;
        let Some((len, [input_offset, _, output_offset])) = (unsafe { packet::<4>() }) else {
            return;
        };
        if execution::workgroup_size_x() != LANES as u32 {
            return;
        }
        let input = unsafe { buffer::<u32, 0>(input_offset) };
        let output = unsafe { buffer_mut::<u32, 2>(output_offset) };
        let lane = execution::local_id_x() % LANES as u32;
        let row = execution::workgroup_id_x() as usize;
        // A whole workgroup leaves together, so no barrier loses a participant.
        if row >= len.div_ceil(LANES) {
            return;
        }
        let at = row * LANES + lane as usize;
        let value = if at < len { unsafe { input.get(at) } } else { 0 };

        clumsy_compute::shared_memory!(bytes: [u8; LANES], align = 4);
        clumsy_compute::shared_memory!(halves: [u16; LANES], align = 4);
        clumsy_compute::shared_memory!(spans: [u8; 4 * LANES + 4], align = 4);
        unsafe {
            bytes.set(lane as usize, value as u8);
            halves.set(lane as usize, (value >> 8) as u16);
            spans.offset_elements((1 + 4 * lane) as usize).store_unaligned(value);
            workgroup::barrier();
        }
        let mirror = LANES as u32 - 1 - lane;
        let byte = unsafe { bytes.get(mirror as usize) };
        let half = unsafe { halves.get(mirror as usize) };
        let span = unsafe { spans.offset_elements((1 + 4 * mirror) as usize).load_unaligned::<u32>() };
        if at < len {
            unsafe {
                output.set(3 * at, byte as u32);
                output.set(3 * at + 1, half as u32);
                output.set(3 * at + 2, span);
            }
        }
    }

    /// Sum the U32 values a lane meets on a walk around its workgroup.
    ///
    /// Every invocation publishes its input value in workgroup memory. After
    /// the barrier it starts at its own lane and, each round, steps `step`
    /// lanes on, wrapping at the workgroup's size, and adds the value
    /// published there. Positions past `len` publish zero without skipping the
    /// barrier.
    ///
    /// The position is carried around a loop whose trip count is known only at
    /// run time, and the wrap is a comparison, not a remainder. The build
    /// proves an index where its access stands and cannot follow that one
    /// around the loop, so the entry states the bound on the index itself.
    ///
    /// # Safety
    /// The shared packet contract holds; packet word 4 holds the step in its
    /// low eight bits and the round count, at most `MAX_RELAY_ROUNDS`, above
    /// them. The workgroup size is `WORKGROUP_LANES` by one by one and the
    /// dispatch covers `len.div_ceil(WORKGROUP_LANES)` workgroups in X only.
    /// Input contains `len` U32 values; output contains `len` writable U32
    /// values.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn clumsy_spirv_walk_u32() {
        const LANES: usize = super::WORKGROUP_LANES;
        let Some((len, [input_offset, _, output_offset])) = (unsafe { packet::<4>() }) else {
            return;
        };
        let walk = unsafe { param_u32(4) };
        let (step, rounds) = ((walk & 0xff) % LANES as u32, walk >> 8);
        if execution::workgroup_size_x() != LANES as u32 || rounds > super::MAX_RELAY_ROUNDS {
            return;
        }
        let input = unsafe { buffer::<u32, 0>(input_offset) };
        let output = unsafe { buffer_mut::<u32, 2>(output_offset) };
        let lane = execution::local_id_x() % LANES as u32;
        let row = execution::workgroup_id_x() as usize;
        // A whole workgroup leaves together, so no barrier loses a participant.
        if row >= len.div_ceil(LANES) {
            return;
        }
        let at = row * LANES + lane as usize;
        let value = if at < len { unsafe { input.get(at) } } else { 0 };

        clumsy_compute::shared_memory!(published: [u32; LANES], align = 4);
        unsafe {
            published.set(lane as usize, value);
            workgroup::barrier();
        }
        let mut position = lane;
        let mut sum = 0u32;
        let mut round = 0;
        while round < rounds {
            position += step;
            if position >= LANES as u32 {
                position -= LANES as u32;
            }
            sum = sum.wrapping_add(unsafe { published.get(bounded(position as usize, LANES)) });
            round += 1;
        }
        if at < len {
            unsafe { output.set(at, sum) };
        }
    }

    /// Fold a dispatch's U32 values with every shader atomic operation.
    ///
    /// Output words 0 to 6 belong to the whole dispatch. Each invocation that
    /// owns an input value folds it in with Add, Sub, Or, And, Xor, Max and
    /// Min, so their final contents do not depend on how invocations
    /// interleave. A workgroup word, stored plainly by lane zero before a
    /// barrier, sums the row's values at workgroup scope and is loaded plainly
    /// after a second barrier. Each invocation then exchanges its own first
    /// output word for its value, and atomically loads and stores its second:
    /// that word receives its old contents, what the exchange returned and the
    /// row's sum.
    ///
    /// # Safety
    /// The shared packet contract holds. The workgroup size is
    /// `WORKGROUP_LANES` by one by one and the dispatch covers
    /// `len.div_ceil(WORKGROUP_LANES)` workgroups in X only. Input contains
    /// `len` U32 values; output contains `TALLY_WORDS + 2 * len` initialized,
    /// writable U32 values.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn clumsy_spirv_tally_atomic_u32() {
        const LANES: usize = super::WORKGROUP_LANES;
        let Some((len, [input_offset, _, output_offset])) = (unsafe { packet::<4>() }) else {
            return;
        };
        if execution::workgroup_size_x() != LANES as u32 {
            return;
        }
        let input = unsafe { buffer::<u32, 0>(input_offset) };
        let output = unsafe { buffer_mut::<u32, 2>(output_offset) };
        let lane = execution::local_id_x() % LANES as u32;
        let row = execution::workgroup_id_x() as usize;
        // A whole workgroup leaves together, so no barrier loses a participant.
        if row >= len.div_ceil(LANES) {
            return;
        }
        let at = row * LANES + lane as usize;
        let owned = at < len;
        let value = if owned { unsafe { input.get(at) } } else { 0 };

        clumsy_compute::shared_memory!(sum: [u32; 1], align = 4);
        if lane == 0 {
            unsafe { sum.set(0, row as u32) };
        }
        unsafe { workgroup::barrier() };
        if owned {
            let bit = 1u32 << (value % 32);
            unsafe {
                sum.atomic_rmw(AtomicOp::Add, value, Ordering::Relaxed, Scope::Workgroup);
                output
                    .cast::<i32>()
                    .atomic_rmw(AtomicOp::Add, value as i32, Ordering::Relaxed, Scope::Device);
                output
                    .offset_elements(1)
                    .atomic_rmw(AtomicOp::Sub, value, Ordering::AcqRel, Scope::Device);
                output
                    .offset_elements(2)
                    .atomic_rmw(AtomicOp::Or, bit, Ordering::Acquire, Scope::Device);
                output
                    .offset_elements(3)
                    .atomic_rmw(AtomicOp::And, !bit, Ordering::Release, Scope::Device);
                output
                    .offset_elements(4)
                    .atomic_rmw(AtomicOp::Xor, value, Ordering::SeqCst, Scope::System);
                output
                    .offset_elements(5)
                    .atomic_rmw(AtomicOp::Max, value, Ordering::Relaxed, Scope::Device);
                output
                    .offset_elements(6)
                    .atomic_rmw(AtomicOp::Min, value, Ordering::Relaxed, Scope::Device);
            }
        }
        unsafe { workgroup::barrier() };
        let summed = unsafe { sum.get(0) };
        if owned {
            let own = output.offset_elements(super::TALLY_WORDS + 2 * at);
            unsafe {
                let previous = own
                    .cast::<f32>()
                    .atomic_rmw(
                        AtomicOp::Exchange,
                        f32::from_bits(value),
                        Ordering::AcqRel,
                        Scope::Device,
                    )
                    .to_bits();
                let next = own.offset_elements(1);
                let before = next.atomic_load(Ordering::Acquire, Scope::Device);
                next.atomic_store(
                    (before ^ previous).wrapping_add(summed),
                    Ordering::Release,
                    Scope::Device,
                );
            }
        }
    }

    /// Run `workgroup::Workgroup` workers and a `WorkgroupValue` over each row of the input.
    ///
    /// One workgroup owns one row of `WORKGROUP_LANES` U32 values and writes
    /// up to `WORDS_PER_WORK_ITEM` words per invocation. Packet word 4 selects
    /// an active prefix of workers, a power of two up to the workgroup size.
    /// Each worker writes its index and coordinates, a shuffle down by one
    /// within its active subgroup lanes, and the mirrored worker's value
    /// read through workgroup memory. With whole logical subgroups of workers,
    /// each worker also writes its subgroup's sum and the first subgroup writes
    /// the sum of all workers. Every invocation writes the last word using
    /// `WorkgroupValue`: its logical subgroup's maximum XOR the subgroup index.
    /// Inactive invocations write only that word but reach every collective
    /// and barrier.
    ///
    /// # Safety
    /// The shared packet contract holds. Launch `WORKGROUP_LANES` by one by
    /// one, covering rows along X. The hardware record requires complete logical
    /// subgroups in invocation order. Input contains `len` U32 values and output
    /// holds `WORDS_PER_WORK_ITEM * len`. Values past the last whole row are not read.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn clumsy_spirv_workgroup_workers_u32() {
        use clumsy_compute::workgroup::{
            Workgroup,
            WorkgroupValue,
        };
        const LANES: usize = super::WORKGROUP_LANES;
        const SUBGROUP_SIZE: usize = super::LOGICAL_SUBGROUP_SIZE;
        const WORDS: usize = super::WORDS_PER_WORK_ITEM;
        type Lanes = super::SubgroupValue<u32, SUBGROUP_SIZE>;
        #[derive(Clone, Copy)]
        struct Worker {
            value: u32,
            peer: u32,
        }
        let Some((len, [input_offset, _, output_offset])) = (unsafe { packet::<4>() }) else {
            return;
        };
        let active = unsafe { param_u32(4) };
        if execution::workgroup_size_x() != LANES as u32 || active > LANES as u32 || !active.is_power_of_two() {
            return;
        }
        let input = unsafe { buffer::<u32, 0>(input_offset) };
        let output = unsafe { buffer_mut::<u32, 2>(output_offset) };
        let row = execution::workgroup_id_x() as usize;
        // A whole workgroup leaves together, so no barrier loses a participant.
        if row >= len / LANES {
            return;
        }
        let base = row * LANES;
        let put =
            |index: u32, word: usize, value: u32| unsafe { output.set((base + index as usize) * WORDS + word, value) };

        let mut workers = Workgroup::<Worker, LANES>::with_active(Worker { value: 0, peer: 0 }, active as usize);
        workers.phase_linear(
            #[inline(always)]
            |index, worker| worker.value = unsafe { input.get(base + index as usize) },
        );
        workers.phase::<LANES>(
            #[inline(always)]
            |item, _| put(item.index, 0, item.index | item.x << 8 | item.y << 16 | 1 << 24),
        );
        unsafe {
            workers.down_pow2(
                1,
                #[inline(always)]
                |worker| worker.value,
                #[inline(always)]
                |worker, value| worker.peer = value,
            );
        }
        workers.phase_linear(
            #[inline(always)]
            |index, worker| put(index, 1, worker.peer),
        );
        clumsy_compute::shared_memory!(scratch: [u32; LANES], align = 4);
        workers.phase_linear(
            #[inline(always)]
            |index, worker| unsafe { scratch.set(bounded(index as usize, LANES), worker.value) },
        );
        unsafe { workgroup::barrier() };
        workers.phase_linear(
            #[inline(always)]
            |index, _| {
                put(index, 2, unsafe {
                    scratch.get(bounded((active - 1 - index) as usize, LANES))
                })
            },
        );
        unsafe { workgroup::barrier() };
        if active >= SUBGROUP_SIZE as u32 {
            let members = Lanes::full_mask();
            let fold = |values: Lanes| unsafe {
                values
                    .fold_shuffle_down::<{ SUBGROUP_SIZE as u32 }>(
                        members,
                        SUBGROUP_SIZE as u32 / 2,
                        |offset| offset / 2,
                        u32::wrapping_add,
                    )
                    .shuffle::<{ SUBGROUP_SIZE as u32 }>(members, Lanes::splat(0))
            };
            unsafe {
                workers.subgroup(
                    #[inline(always)]
                    |worker| worker.value,
                    fold,
                    #[inline(always)]
                    |worker, value| worker.peer = value,
                );
            }
            workers.phase_linear(
                #[inline(always)]
                |index, worker| {
                    put(index, 3, worker.peer);
                    if index.is_multiple_of(SUBGROUP_SIZE as u32) {
                        unsafe { scratch.set(bounded((index / SUBGROUP_SIZE as u32) as usize, LANES), worker.peer) };
                    }
                },
            );
            unsafe { workgroup::barrier() };
            workers.first_subgroup(
                #[inline(always)]
                |workers| {
                    workers.phase_linear(
                        #[inline(always)]
                        |index, worker| {
                            worker.peer = if index < active / SUBGROUP_SIZE as u32 {
                                unsafe { scratch.get(bounded(index as usize, LANES)) }
                            } else {
                                0
                            };
                        },
                    );
                    unsafe {
                        workers.subgroup(
                            #[inline(always)]
                            |worker| worker.peer,
                            fold,
                            #[inline(always)]
                            |worker, value| worker.peer = value,
                        );
                    }
                    workers.phase_linear(
                        #[inline(always)]
                        |index, worker| put(index, 4, worker.peer),
                    );
                },
            );
        }
        let mut subgroups = WorkgroupValue::<_, { LANES / SUBGROUP_SIZE }>::from_fn(
            #[inline(always)]
            |subgroup| {
                Lanes::from_fn(|lane| unsafe { input.get(base + (subgroup * SUBGROUP_SIZE as u32 + lane) as usize) })
            },
        );
        subgroups.for_each_mut(
            #[inline(always)]
            |subgroup, values| *values = unsafe { values.reduce_max(Lanes::full_mask()) }.map(|most| most ^ subgroup),
        );
        subgroups.for_each(
            #[inline(always)]
            |subgroup, values| values.for_each(|lane, value| put(subgroup * SUBGROUP_SIZE as u32 + lane, 5, value)),
        );
    }

    /// Run [`subgroup_exchange`](super::subgroup_exchange) on each complete logical subgroup.
    /// Lane `l` reads `LOGICAL_SUBGROUP_SIZE * subgroup + l` and writes `WORDS_PER_LANE`
    /// words. Groups past the last complete input group still reach every collective
    /// so their workgroup can rendezvous when using the portable record.
    ///
    /// # Safety
    /// The shared packet contract holds. The workgroup size is a multiple of
    /// `LOGICAL_SUBGROUP_SIZE` in X and one in Y and Z. The hardware record needs
    /// whole logical subgroups in invocation order. Input contains `len` U32
    /// values and output has room for `WORDS_PER_LANE * len` values.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn clumsy_spirv_subgroup_exchange_u32() {
        const LANES: usize = super::LOGICAL_SUBGROUP_SIZE;
        let Some((len, [input_offset, _, output_offset])) = (unsafe { packet::<4>() }) else {
            return;
        };
        let width = execution::workgroup_size_x();
        if !width.is_multiple_of(LANES as u32) {
            return;
        }
        let input = unsafe { buffer::<u32, 0>(input_offset) };
        let output = unsafe { buffer_mut::<u32, 2>(output_offset) };
        let subgroup = execution::global_id_x() / LANES;
        let live = subgroup < len / LANES;
        let values = super::SubgroupValue::<u32, LANES>::from_mask(if live { u32::MAX } else { 0 }, |lane| unsafe {
            input.get(subgroup * LANES + lane as usize)
        });
        unsafe {
            super::subgroup_exchange(live, values, |word, result| {
                result.for_each(|lane, value| {
                    output.set((subgroup * LANES + lane as usize) * super::WORDS_PER_LANE + word, value);
                });
            });
        }
    }
}
