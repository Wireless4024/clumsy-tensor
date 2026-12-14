//! GGML's transient signed-byte operands. The serialized weight format never changes.
//! Packing equations and fragment order follow b12556 `quantize.cu` (MIT; see LICENSE).
use crate::{
    F16,
    memory::{
        Memory,
        MemoryValue,
        Writable,
    },
    subgroup::{
        ShuffleValue,
        SubgroupValue,
    },
};

/// One vector operand block. Only the metadata is rounded to binary16.
#[repr(C, align(4))]
#[derive(Clone, Copy)]
pub struct Q8Block {
    pub d: F16,
    pub s: F16,
    pub codes: [i8; 32],
}
unsafe impl MemoryValue for Q8Block {}
const _: () = assert!(size_of::<Q8Block>() == 36);

/// The first 16 bytes of a 128-value MMQ block share three wire interpretations.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Scales {
    D4,
    Ds4,
    D2s6,
}

#[crate::algebraic]
#[inline(always)]
fn reciprocal(x: f32) -> f32 {
    #[cfg(clumsy_cuda)]
    unsafe {
        clumsy_gpu_intrinsics::nvvm::rcp_approx_ftz_f(x)
    }
    #[cfg(not(clumsy_cuda))]
    {
        1.0 / x
    }
}

/// Reduce each fixed power-of-two group using the donor's descending XOR tree.
/// # Safety
/// The whole subgroup must execute every shuffle with all lanes participating.
#[inline(always)]
pub(crate) unsafe fn butterfly<const WIDTH: u32, T: ShuffleValue>(
    mut v: SubgroupValue<T>,
    combine: impl Fn(T, T) -> T,
) -> SubgroupValue<T> {
    const {
        assert!(WIDTH.is_power_of_two() && WIDTH <= crate::subgroup::DEFAULT_LANES as u32);
    }
    let mask = SubgroupValue::full_mask();
    #[rustc_unroll(full)]
    for bit in (0..WIDTH.trailing_zeros()).rev() {
        let peer = unsafe { v.shuffle_xor::<WIDTH>(mask, SubgroupValue::splat(1 << bit)) };
        v = v.zip(peer, &combine);
    }
    v
}

#[crate::algebraic]
#[inline(always)]
fn quantize(x: f32, inv: f32) -> i8 {
    core::f32::math::round(x * inv) as i8
}

/// Pack one full subgroup, one input value per lane, with zeroes supplied for padding.
/// # Safety
/// All lanes participate; `dst` holds one aligned `Q8Block` per 32 lanes.
#[inline(always)]
pub unsafe fn vector_operand(x: SubgroupValue<f32>, dst: impl Memory<Q8Block, Access: Writable>) {
    #[cfg(clumsy_cuda_cap = "redux_sync")]
    let amax = {
        // Nonnegative floats have signed-integer bit order. NaNs sort below
        // zero; an all-NaN subgroup produces -1, itself a NaN bit pattern.
        let keys = x.map(|v| if v.is_nan() { -1 } else { v.abs().to_bits() as i32 });
        unsafe { keys.reduce_max(SubgroupValue::full_mask()) }.map(|v| f32::from_bits(v as u32))
    };
    #[cfg(not(clumsy_cuda_cap = "redux_sync"))]
    let amax = unsafe { butterfly::<32, _>(x.map(f32::abs), f32::max) };
    let d = amax.map(|a| a * (1.0f32 / 127.0));
    let q = x.zip(d, |x, d| {
        if d == 0.0 {
            return 0;
        }
        // Preserve the vector packer's separately rounded reciprocal and product.
        // Reassociating x * (1/d) into x / d can change a code at a half step.
        #[cfg(clumsy_cuda)]
        let inv = reciprocal(d);
        #[cfg(not(clumsy_cuda))]
        let inv = 1.0 / d;
        core::f32::math::round(x * inv) as i8
    });
    #[cfg(clumsy_cuda_cap = "redux_sync")]
    let sums = unsafe { q.map(i32::from).reduce_add(SubgroupValue::full_mask()) };
    #[cfg(not(clumsy_cuda_cap = "redux_sync"))]
    let sums = unsafe { butterfly::<32, _>(q.map(i32::from), |a, b| a + b) };
    q.for_each(|lane, q| unsafe {
        dst.offset_elements(lane as usize / 32)
            .cast::<i8>()
            .set(4 + lane as usize % 32, q);
    });
    d.zip(sums, |d, s| {
        let lo = F16::from_f32(d).to_bits().to_ne_bytes();
        let hi = F16::from_f32(d * s as f32).to_bits().to_ne_bytes();
        u32::from_ne_bytes([lo[0], lo[1], hi[0], hi[1]])
    })
    .for_each(|lane, ds| {
        if lane % 32 == 0 {
            unsafe {
                dst.offset_elements(lane as usize / 32).cast::<u32>().set(0, ds);
            }
        }
    });
}

/// Produce four signed bytes per lane, and the group's scale and quantized sum.
/// The MMQ and few-row fragment layouts differ only at the stores.
/// # Safety
/// All lanes must participate in the scale and sum reductions.
#[crate::algebraic]
#[inline(always)]
pub unsafe fn matrix_operand(x: SubgroupValue<[f32; 4]>, layout: Scales, mut store: impl FnMut(usize, u32, f32, f32)) {
    let wide = layout == Scales::D2s6;
    let max4 = x.map(|v| v.into_iter().map(f32::abs).fold(0.0, f32::max));
    let amax = unsafe {
        if wide {
            butterfly::<16, _>(max4, f32::max)
        } else {
            butterfly::<8, _>(max4, f32::max)
        }
    };
    // A zero group includes padding. Its codes, scale and sum are zero;
    // avoid relying on 0 * infinity and its conversion to a signed byte.
    let inv = amax.map(|a| if a == 0.0 { 0.0 } else { 127.0 * reciprocal(a) });
    let q = x.zip(inv, |v, inv| v.map(|x| quantize(x, inv)));
    let d = inv.map(|v| if v == 0.0 { 0.0 } else { reciprocal(v) });
    let s = if layout == Scales::D4 {
        SubgroupValue::splat(0)
    } else {
        let sum4 = q.map(|v| v.into_iter().map(i32::from).sum());
        unsafe {
            if wide {
                butterfly::<4, _>(sum4, |a, b| a + b)
            } else {
                butterfly::<8, _>(sum4, |a, b| a + b)
            }
        }
    };
    q.zip(d.zip(s, |d, s| (d, d * s as f32)), |q, (d, s)| {
        (u32::from_le_bytes(q.map(|q| q as u8)), d, s)
    })
    .for_each(|lane, (q, d, s)| store(lane as usize, q, d, s));
}

/// # Safety
/// `out` begins a writable 144-byte MMQ block; `k` is the first of four values
/// within that block (0,4,..124). Concurrent calls own distinct code/scale fields.
#[inline(always)]
pub unsafe fn write_matrix(out: impl Memory<u32, Access: Writable>, layout: Scales, k: usize, q: u32, d: f32, s: f32) {
    unsafe {
        out.set(4 + k / 4, q);
        match layout {
            Scales::D2s6 => {
                let h = out.cast::<F16>();
                if k % 64 == 0 {
                    h.set(k / 64, F16::from_f32(d));
                }
                if k % 16 == 0 && k < 96 {
                    h.set(2 + k / 16, F16::from_f32(s));
                }
            }
            Scales::D4 if k % 32 == 0 => out.set(k / 32, d.to_bits()),
            Scales::Ds4 if k % 32 == 0 => out.cast::<[F16; 2]>().set(k / 32, [F16::from_f32(d), F16::from_f32(s)]),
            _ => {}
        }
    }
}

/// # Safety
/// `out` is the start of one aligned 2304-byte group of eight activation rows.
/// `column < 8`, `k` is a multiple of four below 256, layout is D4 or DS4.
#[inline(always)]
pub unsafe fn write_fragment(
    out: impl Memory<u32, Access: Writable>,
    layout: Scales,
    column: usize,
    k: usize,
    q: u32,
    d: f32,
    sum: f32,
) {
    let sub = k / 32;
    let i = k % 32;
    let bank = (sub / 2) * 32 + 4 * column + (i % 16) / 4;
    unsafe {
        out.set(4 * bank + 2 * (sub % 2) + i / 16, q);
        if i == 0 {
            let scale = 4 * (128 + 4 * (column / 2) + sub / 2) + 2 * (sub % 2) + column % 2;
            if layout == Scales::D4 {
                out.set(scale, d.to_bits());
            } else {
                out.cast::<[F16; 2]>()
                    .set(scale, [F16::from_f32(d), F16::from_f32(sum)]);
            }
        }
    }
}
