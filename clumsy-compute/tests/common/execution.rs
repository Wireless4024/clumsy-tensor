//! The same Memory/operation/grid-stride consumers are compiled for CPU and GPU.
use clumsy_compute::{
    Simd128,
    execution,
    memory::{
        Global,
        Memory,
    },
    ops::{
        Add,
        BinaryOp,
    },
};

/// Valid initialized inputs and disjoint writable output, each with len elements.
/// CUDA launch Y/Z dimensions must be one. CPU needs only scalar alignment.
#[inline(always)]
pub unsafe fn scalar_add(a: *const f32, b: *const f32, out: *mut f32, len: usize) {
    let a = Global::from(a);
    let b = Global::from(b);
    let out = Global::from(out);
    let start = execution::global_id_x();
    let stride = execution::global_size_x();
    for i in (start..len).step_by(stride) {
        out.set(i, Add.scalar(a.get(i), b.get(i)));
    }
}

/// As above, with 16-byte-aligned inputs/output, including short or empty inputs.
/// Packet views have no head, and their scalar tails are assigned independently.
#[inline(always)]
pub unsafe fn packet_add(a: *const f32, b: *const f32, out: *mut f32, len: usize) {
    let a = Global::from(a);
    let b = Global::from(b);
    let out = Global::from(out);
    let (av, at) = Simd128::split_simd::<true>(&a, len);
    let (bv, bt) = Simd128::split_simd::<true>(&b, len);
    let start = execution::global_id_x();
    let stride = execution::global_size_x();
    for i in (start..av.len()).step_by(stride) {
        let values = Simd128::<f32>::from_buffer(BinaryOp::<f32, f32>::vector128(&Add, av.load(i), bv.load(i)));
        values.store_aligned(&out.offset_elements(i * Simd128::<f32>::VALUES));
    }
    let end = av.len() * Simd128::<f32>::VALUES;
    for i in (start..at.len()).step_by(stride) {
        out.set(end + i, Add.scalar(at.load(i), bt.load(i)));
    }
}
