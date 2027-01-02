//! Shader entry adapters for the linked LLVM SPIR-V builder.
//!
//! The builder sets `clumsy_spirv` while compiling the WASM32 LLVM donor.
//! These calls establish logical resource origins; they do not encode native
//! device addresses. Construct ordinary argument structs from these handles,
//! then let the builder inline and simplify them before changing data layouts.
//! Buffers use U32 physical storage, including packed narrow values. Actual
//! value widths and operations are checked by the selected artifact profile.

use crate::memory::{
    Global,
    Memory,
    ReadWrite,
};
use crate::shader_arg::{
    ShaderArg,
    ShaderArgSource,
};

/// Hardware subgroup ordinal and count, not the logical 32-lane partition.
#[inline(always)]
pub(crate) fn subgroups() -> (u32, u32) {
    unsafe { (__clumsy_spv_subgroup_id(), __clumsy_spv_num_subgroups()) }
}

// The donor's u32 is only an SSA token. The builder replaces it and its
// loop phis with the hardware subgroup's opaque KHR accumulator type.
#[inline(always)]
pub(crate) fn bf16_zero() -> u32 {
    unsafe { __clumsy_spv_bf16_zero() }
}

/// # Safety
/// One whole subgroup advances its sum with uniform, 16-byte aligned
/// row-major 16×16 panels, readable until the next workgroup barrier.
#[inline(always)]
pub(crate) unsafe fn bf16_step(sum: u32, lhs: *const crate::BF16, rhs: *const crate::BF16) -> u32 {
    unsafe { __clumsy_spv_bf16_step(sum, lhs.cast(), rhs.cast()) }
}

/// # Safety
/// The same whole subgroup stores its sum to an exclusive, 16-byte aligned
/// row-major 16×16 workgroup region. Synchronize before reading it.
#[inline(always)]
pub(crate) unsafe fn bf16_store(sum: u32, dst: *mut f32) {
    unsafe { __clumsy_spv_bf16_store(sum, dst) }
}

unsafe extern "C" {
    fn __clumsy_spv_storage_ptr(binding: u32, byte_offset: u32, writable: u32) -> *mut u8;
    fn __clumsy_spv_is_aligned(pointer: *const u8, alignment: u32) -> bool;
    fn __clumsy_spv_packet_offset(pointer: *const u8, bytes: u32) -> u32;
    fn __clumsy_spv_native(feature: u32) -> bool;
    fn __clumsy_spv_dot4(a: u32, b: u32, c: i32) -> i32;
    fn __clumsy_spv_workgroup_ptr(site: *mut u8, bytes: u32) -> *mut u8;
    fn __clumsy_spv_workgroup_barrier();
    fn __clumsy_spv_index_below(index: u32, count: u32) -> u32;
    fn __clumsy_spv_unsupported_cooperative();
    fn __clumsy_spv_unsupported_workgroup();
    fn __clumsy_spv_unsupported_workers();
    fn __clumsy_spv_subgroup_lane() -> u32;
    fn __clumsy_spv_subgroup_id() -> u32;
    fn __clumsy_spv_num_subgroups() -> u32;
    fn __clumsy_spv_bf16_zero() -> u32;
    fn __clumsy_spv_bf16_step(sum: u32, lhs: *const u16, rhs: *const u16) -> u32;
    fn __clumsy_spv_bf16_store(sum: u32, dst: *mut f32);
    fn __clumsy_spv_subgroup_shuffle(value: u32, source: u32) -> u32;
    fn __clumsy_spv_subgroup_ballot(predicate: u32, word: u32) -> u32;
    fn __clumsy_spv_unsupported_atomic() -> !;
    fn __clumsy_spv_atomic_load(pointer: *mut u8, order: u32, scope: u32) -> u32;
    fn __clumsy_spv_atomic_store(pointer: *mut u8, value: u32, order: u32, scope: u32);
    fn __clumsy_spv_atomic_rmw(pointer: *mut u8, operation: u32, value: u32, order: u32, scope: u32) -> u32;
    // Never defined: the builder's verifier rejects a selected entry that
    // still calls it, naming the packet as the cause.
    fn __clumsy_spv_unsupported_packet();
}

/// Read-only view of a storage binding at a byte offset.
///
/// The binding number is static; the offset may come from a metadata packet.
/// The returned handle uses the existing `Global` API and Rust pointer layout
/// during donor optimization. It must be lowered before shader code generation.
///
/// # Safety
/// Binding `B` supplies the complete accessed extent for the lifetime of the
/// kernel. Its physical storage is padded to U32 words, with every overlapping
/// word initialized and readable. Typed accesses satisfy `Memory`'s alignment,
/// encoding and aliasing contracts. Offsets do not wrap the logical buffer.
/// No invocation writes any physical word exposed through this binding during
/// the dispatch. All uses of binding `B` declare the same access mode.
#[inline(always)]
pub unsafe fn buffer<T, const B: u32>(byte_offset: u32) -> Global<T> {
    Global::new(unsafe { __clumsy_spv_storage_ptr(B, byte_offset, 0) }.cast())
}

/// Writable view of a storage binding at a byte offset.
///
/// # Safety
/// `buffer`'s extent, padding, initialization and typed-access obligations apply.
/// The complete physical words touched by a store must also be writable.
/// All uses of binding `B` declare this writable mode. Handles do not establish
/// exclusive access or synchronization.
#[inline(always)]
pub unsafe fn buffer_mut<T, const B: u32>(byte_offset: u32) -> Global<T, ReadWrite> {
    Global::new_mut(unsafe { __clumsy_spv_storage_ptr(B, byte_offset, 1) }.cast())
}

/// Read one U32 field from the entry metadata buffer at binding 3.
///
/// # Safety
/// The metadata buffer contains an initialized word at `word` and stays
/// immutable for the dispatch. The normal buffer extent and padding contract
/// applies. This reads one field, not a native argument struct's bytes.
#[inline(always)]
pub unsafe fn param_u32(word: u32) -> u32 {
    unsafe { buffer::<u32, 3>(0).get(word as usize) }
}

/// The metadata buffer of a generated entry, at the binding after its packet's
/// storage bindings. Bindings must fold to constants after inlining.
struct Metadata {
    binding: u32,
}

impl ShaderArgSource for Metadata {
    #[inline(always)]
    unsafe fn word(&self, byte: u32) -> u32 {
        let words = Global::<u32>::new(unsafe { __clumsy_spv_storage_ptr(self.binding, 0, 0) }.cast());
        unsafe { words.get((byte / 4) as usize) }
    }
    #[inline(always)]
    unsafe fn storage<T>(&self, binding: u32, offset: u32) -> Global<T> {
        Global::new(unsafe { __clumsy_spv_storage_ptr(binding, offset, 0) }.cast())
    }
    #[inline(always)]
    unsafe fn storage_mut<T>(&self, binding: u32, offset: u32) -> Global<T, ReadWrite> {
        Global::new_mut(unsafe { __clumsy_spv_storage_ptr(binding, offset, 1) }.cast())
    }
}

/// Entry dispatch for `#[kernel]`'s generated shader entries. The kernel macro
/// sees only the packet's tokens, so method resolution picks the path: a packet
/// that implements [`ShaderArg`] decodes from the bindings and runs the kernel, and
/// any other packet reaches `__clumsy_spv_unsupported_packet`, which the
/// builder rejects if that entry is selected.
#[doc(hidden)]
pub mod __entry {
    use super::*;
    use core::marker::PhantomData;

    pub struct Probe<T>(PhantomData<T>);
    impl<T> Probe<T> {
        #[inline(always)]
        pub const fn new() -> Self {
            Self(PhantomData)
        }
    }
    impl<T> Default for Probe<T> {
        fn default() -> Self {
            Self::new()
        }
    }

    // The donor is pointer-32, unlike the host-only ShaderForm callbacks.
    // This description depends only on the packet's declared bindings.
    impl<T: ShaderArg> Probe<T> {
        pub const BINDINGS: u32 = T::BINDINGS;
    }
    pub trait Unregistered {
        const BINDINGS: u32 = u32::MAX;
    }
    impl<T> Unregistered for Probe<T> {}

    pub trait Decoded<T> {
        /// # Safety
        /// The bindings hold the packet and buffers the kernel requires.
        unsafe fn run(&self, kernel: impl FnOnce(T));
    }
    impl<T: ShaderArg> Decoded<T> for Probe<T> {
        #[inline(always)]
        unsafe fn run(&self, kernel: impl FnOnce(T)) {
            let metadata = Metadata { binding: T::BINDINGS };
            if let Some(packet) = unsafe { T::decode(&metadata, 0, 0) } {
                kernel(packet);
            }
        }
    }

    pub trait Undecodable<T> {
        /// # Safety
        /// Never selected: the builder rejects the entry.
        unsafe fn run(&self, kernel: impl FnOnce(T));
    }
    impl<T> Undecodable<T> for &Probe<T> {
        #[inline(always)]
        unsafe fn run(&self, _: impl FnOnce(T)) {
            unsafe { __clumsy_spv_unsupported_packet() }
        }
    }
}

/// An optional device capability a shader record can be built to use. The
/// codes are those of the artifact pass's `native` parameter.
#[derive(Clone, Copy)]
pub(crate) enum Native {
    /// `half` values, converted by the device, rounding to nearest, ties to even.
    Float16 = 0,
    /// Hardware subgroup operations in the compute stage, with complete
    /// 32-lane segments: see [`subgroup`](crate::subgroup).
    Subgroup = 2,
    /// Signed dot product of two words of four packed bytes.
    Dot4 = 4,
}

/// Whether the record being built uses `feature`. The artifact pass replaces
/// the call with a constant, so one donor yields an entry's native record and
/// its portable one, and the untaken side folds away.
#[inline(always)]
pub(crate) fn native(feature: Native) -> bool {
    // SAFETY: the marker has no definition and no effect; the pass consumes
    // every call before anything could run it.
    unsafe { __clumsy_spv_native(feature as u32) }
}

#[inline(always)]
pub(crate) fn dot4(a: u32, b: u32, c: i32) -> i32 {
    // SAFETY: the leaf operates on integer values only.
    unsafe { __clumsy_spv_dot4(a, b, c) }
}

#[inline(always)]
pub(crate) fn is_aligned(pointer: *const u8, alignment: usize) -> bool {
    // The artifact pass consumes this before address-space inference. A logical
    // resource guarantees four-byte base alignment; stronger unknown alignment
    // is reported conservatively instead of converting a pointer to an integer.
    unsafe { __clumsy_spv_is_aligned(pointer, alignment as u32) }
}

#[inline(always)]
pub(crate) fn packet_offset(pointer: *const u8, bytes: usize) -> usize {
    // The compiler follows the complete logical byte origin, including the
    // root's word index. This never exposes physical pointer bits.
    unsafe { __clumsy_spv_packet_offset(pointer, bytes as u32) as usize }
}

/// View of the workgroup variable declared at `site`; exported for `shared_memory!`.
///
/// The artifact pass gives each `(site, bytes)` pair one workgroup variable of
/// U32 words, so every invocation of a workgroup that reaches the same
/// declaration sees the same storage. The handle is a `Global` whose resource
/// origin is that variable, not a storage binding. U8, U16, U32 and F32 values
/// pack into those words as they do in a storage binding.
///
/// # Safety
/// `site` is the declaration's own static and `bytes` its constant extent.
/// Accesses stay inside that extent and are ordered between invocations by
/// [`workgroup::barrier`](crate::workgroup::barrier): between two barriers no
/// invocation loads or stores a byte that another stores. Different bytes of
/// one word are independent. The storage holds no defined values until the
/// workgroup writes them.
#[doc(hidden)]
#[inline(always)]
pub unsafe fn __workgroup<T>(site: *mut u8, bytes: usize) -> Global<T, ReadWrite> {
    Global::new_mut(unsafe { __clumsy_spv_workgroup_ptr(site, bytes as u32) }.cast())
}

/// The shader form of [`crate::memory::bounded`], which owns the contract.
#[inline(always)]
pub(crate) fn below(index: u32, count: u32) -> u32 {
    // SAFETY: the marker reads nothing and has no effect; the artifact pass
    // replaces every call.
    unsafe { __clumsy_spv_index_below(index, count) }
}

/// # Safety
/// Every invocation of the workgroup reaches this call in the same order, and
/// the shader reaches it in uniform control flow: no branch that only some
/// invocations take may enclose it.
#[inline(always)]
pub(crate) unsafe fn workgroup_barrier() {
    unsafe { __clumsy_spv_workgroup_barrier() }
}

#[inline(always)]
pub(crate) fn unsupported_cooperative() {
    unsafe { __clumsy_spv_unsupported_cooperative() }
}

/// Never defined: a call that survives the fold of the workgroup's extents
/// fails the build if a `WorkgroupValue` does not fit the entry's workgroup.
#[inline(always)]
pub(crate) fn unsupported_workgroup() {
    unsafe { __clumsy_spv_unsupported_workgroup() }
}

/// Never defined: a call that survives the fold of the workgroup's extents
/// fails the build of an entry whose workgroup holds fewer invocations than
/// its active work-items.
#[inline(always)]
pub(crate) fn unsupported_workers() {
    unsafe { __clumsy_spv_unsupported_workers() }
}

/// The calling invocation's lane in its hardware subgroup.
#[inline(always)]
pub(crate) fn subgroup_lane() -> u32 {
    // SAFETY: the leaf reads a built-in of the invocation.
    unsafe { __clumsy_spv_subgroup_lane() }
}

/// `value` as the invocation at hardware lane `source` of this subgroup holds it.
///
/// # Safety
/// The record is built for [`Native::Subgroup`]. The invocation at `source`
/// executes this same call, and `source` is below the subgroup's size.
#[inline(always)]
pub(crate) unsafe fn subgroup_shuffle(value: u32, source: u32) -> u32 {
    unsafe { __clumsy_spv_subgroup_shuffle(value, source) }
}

/// Word `word` of the subgroup's ballot: bit `i` is the predicate of hardware
/// lane `32 * word + i`, and zero for a lane that does not execute this call.
///
/// # Safety
/// The record is built for [`Native::Subgroup`] and `word` is below four.
#[inline(always)]
pub(crate) unsafe fn subgroup_ballot(predicate: bool, word: u32) -> u32 {
    unsafe { __clumsy_spv_subgroup_ballot(u32::from(predicate), word) }
}

#[inline(always)]
pub(crate) fn unsupported_atomic() -> ! {
    unsafe { __clumsy_spv_unsupported_atomic() }
}

/// Atomic load of the U32 word at `pointer`. The artifact pass resolves the
/// pointer to a storage binding or workgroup variable and expands the call;
/// `order` and `scope` are constant `memory/atomic/codes.rs` selectors.
///
/// # Safety
/// `Memory::atomic_load`'s obligations for a four-byte value.
#[inline(always)]
pub(crate) unsafe fn atomic_load(pointer: *mut u8, order: u32, scope: u32) -> u32 {
    unsafe { __clumsy_spv_atomic_load(pointer, order, scope) }
}

/// Atomic store of `value` to the U32 word at `pointer`.
///
/// # Safety
/// `Memory::atomic_store`'s obligations for a four-byte value.
#[inline(always)]
pub(crate) unsafe fn atomic_store(pointer: *mut u8, value: u32, order: u32, scope: u32) {
    unsafe { __clumsy_spv_atomic_store(pointer, value, order, scope) }
}

/// Read-modify-write selected by an `RMW` code; returns the previous word.
///
/// # Safety
/// `Memory::atomic_rmw`'s obligations for a four-byte value.
#[inline(always)]
pub(crate) unsafe fn atomic_rmw(pointer: *mut u8, operation: u32, value: u32, order: u32, scope: u32) -> u32 {
    unsafe { __clumsy_spv_atomic_rmw(pointer, operation, value, order, scope) }
}
