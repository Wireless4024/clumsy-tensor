//! Shader atomics on the U32 words of a storage binding or workgroup variable.
//!
//! Each operation calls a marker with constant [`codes`]. The artifact pass
//! resolves the pointer to its resource and expands the marker into the LLVM atomic with the requested
//! operation, ordering and syncscope, which the emitted SPIR-V carries.
//! The caller retains the ordinary alignment and complete-access extent contract.
//! The WGSL translation keeps the operation alone; the shader guide's atomics
//! section states what a WGSL consumer may rely on.
//!
//! Vulkan's memory model has no sequentially consistent semantics, so SeqCst
//! selects the strongest ordering its operation admits. A shader shares
//! memory with nothing beyond its device: Block is the workgroup and every
//! wider scope is the device.
//! <https://docs.vulkan.org/spec/latest/appendices/memorymodel.html>
//!
//! Rejected at build time: eight-byte values; compare-exchange, which LLVM
//! 23's shader encoder cannot emit; floating-point Add and Sub, since the
//! portable profile has no floating-point atomic arithmetic and no
//! compare-exchange loop to emulate them; and any fence that orders, because
//! LLVM's memory barrier fails Vulkan validation. Signed Min and Max are valid
//! native SPIR-V; only their optional WGSL translation is refused, because it
//! would make them unsigned on a U32 word.

#[allow(dead_code, reason = "device builds read the tables; the shader arm reads the codes")]
#[path = "atomic/codes.rs"]
mod codes;

use super::{
    AtomicKind,
    AtomicOp,
    AtomicValue,
    Scope,
};
use core::sync::atomic::Ordering;

#[inline(always)]
fn wide(kind: AtomicKind) -> bool {
    matches!(kind, AtomicKind::U64 | AtomicKind::I64 | AtomicKind::F64)
}

#[inline(always)]
fn scope_code(scope: Scope) -> u32 {
    match scope {
        Scope::Workgroup => codes::BLOCK,
        Scope::Device | Scope::System => codes::DEVICE,
    }
}

#[inline(always)]
pub(super) unsafe fn load<V: AtomicValue>(pointer: *mut V, order: Ordering, scope: Scope) -> V {
    if wide(V::KIND) {
        crate::spirv::unsupported_atomic()
    }
    let order = match order {
        Ordering::Relaxed => codes::RELAXED,
        Ordering::Acquire | Ordering::SeqCst => codes::ACQUIRE,
        _ => panic!("there is no such thing as a release atomic load"),
    };
    V::from_atomic_bits(unsafe { crate::spirv::atomic_load(pointer.cast(), order, scope_code(scope)) } as u64)
}

#[inline(always)]
pub(super) unsafe fn store<V: AtomicValue>(pointer: *mut V, value: V, order: Ordering, scope: Scope) {
    if wide(V::KIND) {
        crate::spirv::unsupported_atomic()
    }
    let order = match order {
        Ordering::Relaxed => codes::RELAXED,
        Ordering::Release | Ordering::SeqCst => codes::RELEASE,
        _ => panic!("there is no such thing as an acquire atomic store"),
    };
    unsafe { crate::spirv::atomic_store(pointer.cast(), value.atomic_bits() as u32, order, scope_code(scope)) }
}

#[inline(always)]
pub(super) unsafe fn rmw<V: AtomicValue>(pointer: *mut V, op: AtomicOp, value: V, order: Ordering, scope: Scope) -> V {
    let signed = V::KIND == AtomicKind::I32;
    let operation = match (V::KIND, op) {
        (AtomicKind::U64 | AtomicKind::I64 | AtomicKind::F64, _) => crate::spirv::unsupported_atomic(),
        (_, AtomicOp::Exchange) => codes::XCHG,
        (AtomicKind::F32, _) => crate::spirv::unsupported_atomic(),
        (_, AtomicOp::Add) => codes::ADD,
        (_, AtomicOp::Sub) => codes::SUB,
        (_, AtomicOp::And) => codes::AND,
        (_, AtomicOp::Or) => codes::OR,
        (_, AtomicOp::Xor) => codes::XOR,
        (_, AtomicOp::Min) if signed => codes::MIN,
        (_, AtomicOp::Min) => codes::UMIN,
        (_, AtomicOp::Max) if signed => codes::MAX,
        (_, AtomicOp::Max) => codes::UMAX,
    };
    let order = match order {
        Ordering::Relaxed => codes::RELAXED,
        Ordering::Acquire => codes::ACQUIRE,
        Ordering::Release => codes::RELEASE,
        _ => codes::ACQ_REL,
    };
    V::from_atomic_bits(unsafe {
        crate::spirv::atomic_rmw(
            pointer.cast(),
            operation,
            value.atomic_bits() as u32,
            order,
            scope_code(scope),
        )
    } as u64)
}

#[inline(always)]
pub(super) unsafe fn compare_exchange<V: AtomicValue>(_: *mut V, _: V, _: V, _: Ordering, _: Scope) -> V {
    crate::spirv::unsupported_atomic()
}

#[inline(always)]
pub(super) fn fence(order: Ordering, _: Scope) {
    if order != Ordering::Relaxed {
        crate::spirv::unsupported_atomic()
    }
}
