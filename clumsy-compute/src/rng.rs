//! Indexed Philox4x32-10 and floating distributions shared by CPU, CUDA and HIP.
//!
//! A seed is the two-word key; a stream occupies counter words 2 and 3.
//! Words 0 and 1 hold the block index. No launch geometry enters this mapping.
//! F32/BF16 use four samples per block; F64 uses two, joining the first word
//! of each pair as the high half. Normal pairs are sine first, cosine second.
//! Raw words and unit uniforms are exact across backends. Normal transforms
//! have floating-point error and do not promise cross-backend bit identity.
//! Radial conversion and Box-Muller arithmetic permit algebraic transforms
//! unless `strict-math` is enabled; their math leaves retain their own policy.
//! [`PhiloxRng`] supplies an owned sequential cursor over the same indexed blocks.
//! Its optional `rand` integration requires neither `std` nor allocation.
use crate::ops::{
    Policy,
    Sqrt,
    UnaryOp,
};
use crate::{
    Simd128,
    VectorElement,
    memory::{
        Memory,
        MemoryValue,
        Writable,
    },
};

mod stream;
pub use stream::PhiloxRng;

/// Philox4x32 with a compile-time round count, in Random123 array order.
/// Indexed fills use ten rounds; zero rounds return the counter unchanged.
/// <https://github.com/DEShawResearch/random123/blob/9545ff6413f258be2f04c1d319d99aaef7521150/tests/kat_vectors>
#[inline(always)]
pub const fn philox4x32<const ROUNDS: u32>(mut counter: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    let mut round = 0;
    #[rustc_unroll(full)]
    while round < ROUNDS {
        let p0 = 0xd251_1f53u64 * counter[0] as u64;
        let p1 = 0xcd9e_8d57u64 * counter[2] as u64;
        counter = [
            (p1 >> 32) as u32 ^ counter[1] ^ key[0],
            p1 as u32,
            (p0 >> 32) as u32 ^ counter[3] ^ key[1],
            p0 as u32,
        ];
        key[0] = key[0].wrapping_add(0x9e37_79b9);
        key[1] = key[1].wrapping_add(0xbb67_ae85);
        round += 1;
    }
    counter
}

#[inline]
pub const fn block(seed: u64, stream: u64, index: u64) -> [u32; 4] {
    philox4x32::<10>(
        [index as u32, (index >> 32) as u32, stream as u32, (stream >> 32) as u32],
        [seed as u32, (seed >> 32) as u32],
    )
}

/// Exactly representable multiples of 2^-24 in [0, 1).
#[inline]
pub fn uniform_f32(word: u32) -> f32 {
    (word >> 8) as f32 * (1.0 / 16_777_216.0)
}

/// Exactly representable multiples of 2^-53 in [0, 1).
#[inline]
pub fn uniform_f64(word: u64) -> f64 {
    (word >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
}

#[inline]
pub const fn join(high: u32, low: u32) -> u64 {
    ((high as u64) << 32) | low as u64
}

/// Dense positive conversion, (0, 1], for the logarithm in Box-Muller.
/// The half-step keeps zero finite without discarding the low-word tail.
#[crate::algebraic]
#[inline]
pub fn radial_f32(word: u32) -> f32 {
    word as f32 * (1.0 / 4_294_967_296.0) + (1.0 / 8_589_934_592.0)
}
#[crate::algebraic]
#[inline]
pub fn radial_f64(word: u64) -> f64 {
    word as f64 * (1.0 / 18_446_744_073_709_551_616.0) + (1.0 / 36_893_488_147_419_103_232.0)
}

/// One F32 Box-Muller pair from two full words, with finite radial support.
#[crate::algebraic]
#[inline(always)]
pub fn normal_f32(angle: u32, radius: u32) -> [f32; 2] {
    let a = (angle as i32) as f32 * (1.0 / 2_147_483_648.0) + (1.0 / 4_294_967_296.0);
    let (sin, cos) = crate::math::sin_cos_pi_f32_bounded(a);
    let log = crate::math::log_f32_unit(radial_f32(radius));
    let r = Sqrt(Policy::Full).scalar(-2.0 * log);
    [r * sin, r * cos]
}

#[crate::algebraic]
#[inline]
pub fn normal_f64(angle: u64, radius: u64) -> [f64; 2] {
    let a = (angle as i64) as f64 * (1.0 / 9_223_372_036_854_775_808.0) + (1.0 / 18_446_744_073_709_551_616.0);
    let (sin, cos) = crate::math::sin_cos_pi_f64_bounded(a);
    let log = crate::math::log_f64_unit(radial_f64(radius));
    let r = Sqrt(Policy::Full).scalar(-2.0 * log);
    [r * sin, r * cos]
}

/// Number of complete generator blocks intersecting a logical sample range.
pub const fn groups(offset: u64, len: u64, lanes: u64) -> Option<u64> {
    if lanes == 0 {
        return None;
    }
    if len == 0 {
        return Some(0);
    }
    match offset.checked_add(len - 1) {
        Some(last) => Some(last / lanes - offset / lanes + 1),
        None => None,
    }
}

/// Generate each intersecting block once; discard lanes outside the request.
/// The logical sample offset is independent of the output pointer's offset.
/// Whole-block requests use 128/64-bit stores when Memory proves alignment;
/// other requests use the scalar fallback without assuming packet alignment.
/// That fallback batches eight complete counters on AVX2 without AVX512F.
/// All writes use Memory, including partial scalar stores.
/// Read-only destinations cannot acquire write permission through generation.
/// ```compile_fail
/// use clumsy_compute::{rng, memory::Global};
/// let output = [0u32; 4];
/// unsafe { rng::fill_blocks::<u32,4>(Global::from(&output), 4, 0, 0, 0, |v| v); }
/// ```
/// # Safety
/// Output satisfies Memory::store for len exclusive writable elements and lives
/// through the fill. CPU permits unaligned output; native GPUs require scalar alignment.
/// Extents fit isize and the logical range fits U64. N is nonzero; values must
/// be a pure value transform, independent of invocation order or batching.
/// Native GPU launches have unit Y/Z axes; shared output needs separate synchronization.
#[inline]
pub unsafe fn fill_blocks<T: MemoryValue + VectorElement<16>, const N: usize>(
    output: impl Memory<T, Access: Writable>,
    len: usize,
    seed: u64,
    stream: u64,
    offset: u64,
    values: impl Fn([u32; 4]) -> [T; N],
) {
    try_fill_blocks::<T, N>(output, len, seed, stream, offset, values).expect("random sample range overflow");
}

/// Checked range variant of [`fill_blocks`]. Invalid N/range returns None
/// before invoking the transform or writing output. This keeps validation in
/// descriptor kernels without relying on LLVM to eliminate a later panic.
/// # Safety
/// For valid ranges, the same memory, launch and pure-transform obligations as
/// fill_blocks apply. N and range validity are checked here; an invalid request
/// accesses no output memory and does not invoke the transform.
#[inline]
pub unsafe fn try_fill_blocks<T: MemoryValue + VectorElement<16>, const N: usize>(
    output: impl Memory<T, Access: Writable>,
    len: usize,
    seed: u64,
    stream: u64,
    offset: u64,
    values: impl Fn([u32; 4]) -> [T; N],
) -> Option<()> {
    let count = groups(offset, len as u64, N as u64)?;
    if len == 0 {
        return Some(());
    }
    let first = offset / N as u64;
    let mut job = crate::execution::global_id_x() as u64;
    let stride = crate::execution::global_size_x() as u64;
    // Qualify once: do not issue predicated scalar stores for every aligned block.
    let bytes = size_of::<[T; N]>();
    if matches!(bytes, 8 | 16)
        && offset.is_multiple_of(N as u64)
        && len.is_multiple_of(N)
        && output.is_aligned_by(bytes)
    {
        while job < count {
            let samples = values(block(seed, stream, first + job));
            let destination = output.offset_elements(job as usize * N);
            if bytes == 16 {
                destination.store_aligned(Simd128::<T>::from_buffer(T::gather(
                    #[inline(always)]
                    |i| samples[i],
                )));
            } else {
                let bits = core::ptr::from_ref(&samples).cast::<u64>().read_unaligned();
                destination.store_aligned(bits);
            }
            match job.checked_add(stride) {
                Some(next) => job = next,
                None => break,
            }
        }
        return Some(());
    }
    while job < count {
        let index = first + job;
        let base = index * N as u64;
        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "avx2",
            not(target_feature = "avx512f")
        ))]
        if let Some(batch_len) = N.checked_mul(8) {
            if count - job >= 8 && len >= batch_len && base >= offset && base - offset <= (len - batch_len) as u64 {
                let words = core::array::from_fn::<_, 8, _>(
                    #[inline(always)]
                    |i| block(seed, stream, index + i as u64),
                );
                let samples = words.map(&values);
                for (i, sample) in samples.into_iter().enumerate() {
                    output.offset_elements((base - offset) as usize + i * N).store(sample);
                }
                job += 8;
                continue;
            }
        }
        let values = values(block(seed, stream, index));
        // The fold path exposes the fixed trip count to NVPTX. A next() loop
        // through ArrayIntoIter kept this small array in thread-local memory.
        values.into_iter().enumerate().for_each(
            #[inline(always)]
            |(lane, value)| {
                if let Some(at) = base.checked_add(lane as u64).and_then(
                    #[inline(always)]
                    |at| at.checked_sub(offset),
                ) && at < len as u64
                {
                    output.set(at as usize, value);
                }
            },
        );
        match job.checked_add(stride) {
            Some(next) => job = next,
            None => break,
        }
    }
    Some(())
}
