//! `core::sync::atomic` adapters for CPU handles.
//!
//! The scope is accepted for API parity and ignored: Rust cannot attach an
//! LLVM syncscope, so these operations carry system scope. NVPTX and AMDGPU
//! use the scoped leaves in memory/atomic.rs instead.
use super::{
    AtomicKind,
    AtomicOp,
    AtomicValue,
    Scope,
};
use core::sync::atomic::{
    AtomicI32,
    AtomicI64,
    AtomicU32,
    AtomicU64,
    Ordering,
};

#[inline(always)]
fn wide(kind: AtomicKind) -> bool {
    matches!(kind, AtomicKind::U64 | AtomicKind::I64 | AtomicKind::F64)
}

#[inline(always)]
pub(super) unsafe fn load<V: AtomicValue>(pointer: *mut V, order: Ordering, _: Scope) -> V {
    V::from_atomic_bits(if wide(V::KIND) {
        AtomicU64::from_ptr(pointer.cast()).load(order)
    } else {
        AtomicU32::from_ptr(pointer.cast()).load(order) as u64
    })
}
#[inline(always)]
pub(super) unsafe fn store<V: AtomicValue>(pointer: *mut V, value: V, order: Ordering, _: Scope) {
    if wide(V::KIND) {
        AtomicU64::from_ptr(pointer.cast()).store(value.atomic_bits(), order);
    } else {
        AtomicU32::from_ptr(pointer.cast()).store(value.atomic_bits() as u32, order);
    }
}
macro_rules! integer_rmw {
    ($atomic:ty, $pointer:expr, $op:expr, $value:expr, $order:expr) => {{
        let atomic = <$atomic>::from_ptr($pointer.cast());
        let value = $value;
        match $op {
            AtomicOp::Add => atomic.fetch_add(value, $order),
            AtomicOp::Sub => atomic.fetch_sub(value, $order),
            AtomicOp::Min => atomic.fetch_min(value, $order),
            AtomicOp::Max => atomic.fetch_max(value, $order),
            AtomicOp::And => atomic.fetch_and(value, $order),
            AtomicOp::Or => atomic.fetch_or(value, $order),
            AtomicOp::Xor => atomic.fetch_xor(value, $order),
            AtomicOp::Exchange => atomic.swap(value, $order),
        }
    }};
}
// Floating-point add is a compare-exchange loop over the bit pattern, as LLVM
// expands it where no native instruction exists.
macro_rules! float_rmw {
    ($atomic:ty, $float:ty, $pointer:expr, $op:expr, $bits:expr, $order:expr) => {{
        let atomic = <$atomic>::from_ptr($pointer.cast());
        let bits = $bits;
        match $op {
            AtomicOp::Exchange => atomic.swap(bits, $order),
            AtomicOp::Add | AtomicOp::Sub => {
                let addend = if $op == AtomicOp::Add {
                    <$float>::from_bits(bits)
                } else {
                    -<$float>::from_bits(bits)
                };
                let mut current = atomic.load(Ordering::Relaxed);
                loop {
                    let next = (<$float>::from_bits(current) + addend).to_bits();
                    match atomic.compare_exchange_weak(current, next, $order, Ordering::Relaxed) {
                        Ok(previous) => break previous,
                        Err(actual) => current = actual,
                    }
                }
            }
            _ => panic!("floating-point atomics support Add, Sub and Exchange only"),
        }
    }};
}
#[inline(always)]
pub(super) unsafe fn rmw<V: AtomicValue>(pointer: *mut V, op: AtomicOp, value: V, order: Ordering, _: Scope) -> V {
    let bits = value.atomic_bits();
    V::from_atomic_bits(match V::KIND {
        AtomicKind::U32 => integer_rmw!(AtomicU32, pointer, op, bits as u32, order) as u64,
        AtomicKind::I32 => integer_rmw!(AtomicI32, pointer, op, bits as u32 as i32, order) as u32 as u64,
        AtomicKind::U64 => integer_rmw!(AtomicU64, pointer, op, bits, order),
        AtomicKind::I64 => integer_rmw!(AtomicI64, pointer, op, bits as i64, order) as u64,
        AtomicKind::F32 => float_rmw!(AtomicU32, f32, pointer, op, bits as u32, order) as u64,
        AtomicKind::F64 => float_rmw!(AtomicU64, f64, pointer, op, bits, order),
    })
}
// A failed exchange may not use a stronger ordering than its load half.
#[inline(always)]
fn failure(order: Ordering) -> Ordering {
    match order {
        Ordering::Release => Ordering::Relaxed,
        Ordering::AcqRel => Ordering::Acquire,
        other => other,
    }
}
#[inline(always)]
pub(super) unsafe fn compare_exchange<V: AtomicValue>(
    pointer: *mut V,
    expected: V,
    desired: V,
    order: Ordering,
    _: Scope,
) -> V {
    V::from_atomic_bits(if wide(V::KIND) {
        match AtomicU64::from_ptr(pointer.cast()).compare_exchange(
            expected.atomic_bits(),
            desired.atomic_bits(),
            order,
            failure(order),
        ) {
            Ok(previous) | Err(previous) => previous,
        }
    } else {
        match AtomicU32::from_ptr(pointer.cast()).compare_exchange(
            expected.atomic_bits() as u32,
            desired.atomic_bits() as u32,
            order,
            failure(order),
        ) {
            Ok(previous) | Err(previous) => previous as u64,
        }
    })
}
#[inline(always)]
pub(super) fn fence(order: Ordering, _: Scope) {
    if order != Ordering::Relaxed {
        core::sync::atomic::fence(order);
    }
}
