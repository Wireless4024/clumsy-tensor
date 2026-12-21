//! GGML blocks used by GSQ/RCO GGUF models. See `QuantizedFormat::supports_encode` for encoder availability.
//! Layouts, codebooks and reconstruction follow llama.cpp commit
//! 4e910a86e8e8818e3619738ae372563a4e0cb42b, ggml-common.h / ggml-quants.c.
//! Upstream MIT notice is retained in ggml/LICENSE.
use super::{
    Block,
    BlockError,
    Decode,
    QuantizedBlock,
    QuantizedFormat,
    q8,
};
use crate::{
    BF16,
    F16,
    memory::{
        Memory,
        MemoryValue,
    },
};
pub mod activation;
mod encode;
#[cfg(any(clumsy_cuda, clumsy_hip))]
pub use encode::affine_workgroup::{
    q4_k_bf16,
    q5_k_bf16,
};
#[cfg(any(clumsy_cuda, clumsy_hip))]
pub use encode::iq4_workgroup::iq4_xs_bf16;
/// Eight 32-value affine groups per encoded block.
pub const AFFINE_K_FIT_WORKGROUP_SIZE: u32 = 64;
/// Candidate lanes per group. HIP wave32 can exchange speculative fits cheaply;
/// CUDA and the wave64 broadcast path spend their lanes on independent groups.
pub const fn affine_k_fit_width(backend: crate::launch::Backend, subgroup_size: u32) -> usize {
    if matches!(backend, crate::launch::Backend::Hip) && subgroup_size == 32 {
        4
    } else {
        1
    }
}
/// Each candidate lane fits one of sixteen scales for one of eight groups.
pub const IQ4_XS_FIT_WORKGROUP_SIZE: u32 = 128;
#[cfg(any(clumsy_cuda, clumsy_hip))]
pub use encode::q6_workgroup::q6_k_bf16;
/// Eight candidate lanes for each of sixteen Q6_K groups.
pub const Q6_K_FIT_WORKGROUP_SIZE: u32 = 128;
mod matrix;
mod tables;
mod tile_codes;
pub mod vecdot;
use tables::*;

/// 32 signed codes and one binary16 scale; no shared header.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Q8_0 {
    pub scale: F16,
    pub codes: [i8; 32],
}
const _: () = {
    assert!(size_of::<Q8_0>() == 34);
    assert!(align_of::<Q8_0>() == 2);
};
// Exact initialized fields, no padding or pointers. Not a promise of one device IO.
unsafe impl MemoryValue for Q8_0 {}
impl Block for Q8_0 {
    type Parameter = ();
    const HEADER_BYTES: usize = 0;
}
impl Q8_0 {
    const CODE_OFFSET: usize = core::mem::offset_of!(Self, codes);

    /// Validate a complete GGML Q8_0 byte stream.
    pub fn validate_bytes(bytes: &[u8]) -> Result<usize, BlockError> {
        <Self as super::QuantizedBlock>::validate_bytes(bytes)
    }
}
impl super::QuantizedBlock for Q8_0 {
    const FORMAT: super::QuantizedFormat = super::QuantizedFormat::Q8_0;
    fn validate_payload(bytes: &[u8]) -> Result<(), BlockError> {
        if bytes
            .as_chunks::<{ size_of::<Self>() }>()
            .0
            .iter()
            .any(|b| u16::from_le_bytes([b[0], b[1]]) & 0x7c00 == 0x7c00)
        {
            Err(BlockError::Scale)
        } else {
            Ok(())
        }
    }
}

#[inline(always)]
unsafe fn load_scale(source: &impl Memory<Q8_0>) -> F16 {
    const {
        assert!(
            cfg!(target_endian = "little"),
            "Q8_0 value/byte codec requires little endian"
        );
    }
    let bits = unsafe { source.load::<u16>() };
    F16::from_bits(u16::from_le(bits))
}
macro_rules! decode_q8_0 {
    ($ty:ty, $scale:ty, $prepare:expr, $value:expr) => {
        impl Decode<$ty> for Q8_0 {
            type Prepared = $scale;
            const ITEMS: usize = 32;

            #[inline(always)]
            unsafe fn prepare_group(source: &impl Memory<Self>, _: &impl Memory<()>, _: usize) -> Self::Prepared {
                ($prepare)(unsafe { load_scale(source) })
            }
            #[inline(always)]
            unsafe fn read_memory(
                source: &impl Memory<Self>,
                _: &impl Memory<()>,
                scale: &Self::Prepared,
                index: usize,
            ) -> $ty {
                let code = unsafe { source.cast::<i8>().get(Self::CODE_OFFSET + index) };
                ($value)(*scale, code)
            }
            #[inline(always)]
            unsafe fn decode_group<O: FnMut(usize, $ty), const LOCAL_INDEX: bool>(
                source: &impl Memory<Self>,
                _: &impl Memory<()>,
                scale: &Self::Prepared,
                group: usize,
                mut operation: O,
            ) {
                unsafe {
                    q8::decode_group::<
                        Self,
                        { <Q8_0 as Decode<$ty>>::GROUP_ITEMS },
                        { Q8_0::CODE_OFFSET },
                        LOCAL_INDEX,
                    >(source, group, |i, code| {
                        operation(i, ($value)(*scale, code));
                    });
                }
            }
        }
    };
}

#[crate::algebraic]
#[inline(always)]
fn reconstruct_q8_0_f32(scale: f32, code: i8) -> f32 {
    scale * f32::from(code)
}

decode_q8_0!(f32, f32, F16::to_f32, reconstruct_q8_0_f32);
decode_q8_0!(F16, F16, |scale| scale, |scale, code| {
    F16::from_f32(code as f32) * scale
});
// Round the reconstructed value once; rounding the scale to BF16 first changes the codec.
decode_q8_0!(BF16, f32, F16::to_f32, |scale, code| {
    BF16::from_f32(reconstruct_q8_0_f32(scale, code))
});

// Byte cursors preserve Memory's address space and support unaligned source
// fragments. Decoding never materializes a 256-value block on a device stack.
#[inline(always)]
unsafe fn byte(source: &impl Memory<u8>, offset: usize) -> u8 {
    unsafe { source.get(offset) }
}
#[inline(always)]
unsafe fn word(source: &impl Memory<u8>, offset: usize) -> u16 {
    unsafe { u16::from_le(source.offset_elements(offset).load_unaligned::<u16>()) }
}
#[inline(always)]
unsafe fn dword(source: &impl Memory<u8>, offset: usize) -> u32 {
    unsafe { u32::from_le(source.offset_elements(offset).load_unaligned::<u32>()) }
}
#[inline(always)]
unsafe fn half(source: &impl Memory<u8>, offset: usize) -> f32 {
    F16::from_bits(unsafe { word(source, offset) }).to_f32()
}
#[inline(always)]
fn grid8(value: u64, index: usize) -> u8 {
    (value >> (8 * index)) as u8
}
#[inline(always)]
fn grid4(value: u32, index: usize) -> u8 {
    (value >> (8 * index)) as u8
}
#[inline(always)]
fn sign(mask: u8, index: usize) -> f32 {
    if mask & (1 << index) != 0 { -1.0 } else { 1.0 }
}
fn finite_scales(bytes: &[u8], offsets: &[usize]) -> bool {
    offsets
        .iter()
        .all(|&i| u16::from_le_bytes([bytes[i], bytes[i + 1]]) & 0x7c00 != 0x7c00)
}
#[inline(always)]
fn iq1m_scale(words: [u16; 4]) -> u16 {
    (words[0] >> 12) | ((words[1] >> 8) & 0x00f0) | ((words[2] >> 4) & 0x0f00) | (words[3] & 0xf000)
}
fn finite_iq1m(bytes: &[u8]) -> bool {
    iq1m_scale(core::array::from_fn(|i| {
        u16::from_le_bytes([bytes[48 + 2 * i], bytes[49 + 2 * i]])
    })) & 0x7c00
        != 0x7c00
}

// The scale group is the public decode unit. Within it, load_codes reads one
// packet of consecutive logical values and returns its lane decoder. Indexed
// reads select just one lane; group traversal reuses the packet for every lane.
macro_rules! decode_group {
    ($name:ident,$items:literal,$packet:literal,$state:ty,$ty:ty,$cast:expr) => {
        impl Decode<$ty> for $name {
            type Prepared = $state;
            const ITEMS: usize = 256;
            const GROUP_ITEMS: usize = $items;

            #[inline(always)]
            unsafe fn prepare_group(source: &impl Memory<Self>, _: &impl Memory<()>, group: usize) -> Self::Prepared {
                const {
                    assert!(
                        cfg!(target_endian = "little"),
                        "GGML codec requires little endian"
                    );
                }
                unsafe { Self::group_state(&source.cast::<u8>(), group) }
            }
            #[inline(always)]
            unsafe fn read_memory(
                source: &impl Memory<Self>,
                _: &impl Memory<()>,
                state: &Self::Prepared,
                index: usize,
            ) -> $ty {
                let lane = index % $packet;
                let bytes = source.cast::<u8>();
                let value = unsafe { Self::load_codes(&bytes, index - lane, *state) };
                ($cast)(value(lane))
            }
            #[inline(always)]
            unsafe fn decode_group<O: FnMut(usize, $ty), const LOCAL_INDEX: bool>(
                source: &impl Memory<Self>,
                _: &impl Memory<()>,
                state: &Self::Prepared,
                group: usize,
                mut operation: O,
            ) {
                let bytes = source.cast::<u8>();
                let first = group * $items;
                let base = if LOCAL_INDEX { 0 } else { first };
                for offset in (0..$items).step_by($packet) {
                    let value = unsafe { Self::load_codes(&bytes, first + offset, *state) };
                    for lane in 0..$packet {
                        operation(base + offset + lane, ($cast)(value(lane)));
                    }
                }
            }
        }
    };
}
macro_rules! block {
    ($name:ident,$size:literal,$align:literal,$items:literal,$packet:literal,$state:ty,$valid:expr) => {
        /// Exact serialized GGML block. Construct/import bytes, then validate before use.
        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        #[repr(C, align($align))]
        pub struct $name {
            pub bytes: [u8; $size],
        }
        impl Default for $name {
            fn default() -> Self {
                Self { bytes: [0; $size] }
            }
        }
        const _: () = {
            assert!(size_of::<$name>() == $size);
            assert!(align_of::<$name>() == $align);
            assert!(256_usize.is_multiple_of($items) && ($items as usize).is_multiple_of($packet));
        };
        // Every byte is initialized, with no padding or pointer fields.
        unsafe impl MemoryValue for $name {}
        impl Block for $name {
            type Parameter = ();
            const HEADER_BYTES: usize = 0;
        }
        impl QuantizedBlock for $name {
            const FORMAT: QuantizedFormat = QuantizedFormat::$name;
            fn validate_payload(bytes: &[u8]) -> Result<(), BlockError> {
                if bytes.as_chunks::<$size>().0.iter().all(|block| ($valid)(block)) {
                    Ok(())
                } else {
                    Err(BlockError::Scale)
                }
            }
        }
        decode_group!($name, $items, $packet, $state, f32, core::convert::identity);
        decode_group!($name, $items, $packet, $state, F16, F16::from_f32);
        decode_group!($name, $items, $packet, $state, BF16, BF16::from_f32);
    };
}
block!(IQ1_S, 50, 2, 32, 8, (f32, u16), |b: &[u8]| finite_scales(b, &[0]));
block!(IQ1_M, 56, 1, 16, 8, (f32, u8), finite_iq1m);
block!(IQ2_XXS, 66, 2, 32, 8, (f32, u32), |b: &[u8]| finite_scales(b, &[0]));
block!(IQ2_XS, 74, 2, 16, 8, f32, |b: &[u8]| finite_scales(b, &[0]));
block!(IQ2_S, 82, 2, 16, 8, (f32, u8), |b: &[u8]| finite_scales(b, &[0]));
block!(IQ3_XXS, 98, 2, 32, 4, (f32, u32), |b: &[u8]| finite_scales(b, &[0]));
block!(IQ3_S, 110, 2, 32, 4, (f32, u8), |b: &[u8]| finite_scales(b, &[0]));
block!(IQ4_XS, 136, 2, 32, 4, f32, |b: &[u8]| finite_scales(b, &[0]));
block!(Q2_K, 84, 2, 16, 4, (f32, f32), |b: &[u8]| finite_scales(b, &[80, 82]));
block!(Q4_K, 144, 2, 32, 4, (f32, f32), |b: &[u8]| finite_scales(b, &[0, 2]));
block!(Q5_K, 176, 2, 32, 4, (f32, f32), |b: &[u8]| finite_scales(b, &[0, 2]));
block!(Q6_K, 210, 2, 16, 4, f32, |b: &[u8]| finite_scales(b, &[208]));

#[inline(always)]
fn iq1_grid(scale: f32, index: usize, negative_delta: bool) -> impl Fn(usize) -> f32 {
    let grid = IQ1S_GRID[index];
    let delta = if negative_delta { -0.125 } else { 0.125 };
    move |lane| scale * (grid8(grid, lane) as i8 as f32 + delta)
}
#[inline(always)]
fn signed_grid(scale: f32, grid: u64, signs: u8) -> impl Fn(usize) -> f32 {
    move |lane| scale * grid8(grid, lane) as f32 * sign(signs, lane)
}
#[inline(always)]
unsafe fn packed_u4(s: &impl Memory<u8>, offset: usize, index: usize) -> u8 {
    (unsafe { byte(s, offset + index / 2) } >> (4 * (index % 2))) & 15
}
#[inline(always)]
fn affine_codes((scale, min): (f32, f32), plane: u32, mask: u8) -> impl Fn(usize) -> f32 {
    move |lane| scale * (grid4(plane, lane) & mask) as f32 - min
}

impl IQ1_S {
    #[inline(always)]
    unsafe fn group_state(s: &impl Memory<u8>, group: usize) -> (f32, u16) {
        let h = unsafe { word(s, 34 + 2 * group) };
        let scale = unsafe { half(s, 0) } * (2 * ((h >> 12) & 7) + 1) as f32;
        (scale, h)
    }
    #[inline(always)]
    unsafe fn load_codes(s: &impl Memory<u8>, first: usize, (scale, h): (f32, u16)) -> impl Fn(usize) -> f32 {
        let packet = first / 8;
        let high = (h >> (3 * (packet % 4))) & 7;
        let index = unsafe { byte(s, 2 + packet) } as usize | ((high as usize) << 8);
        iq1_grid(scale, index, h & 0x8000 != 0)
    }
}

impl IQ1_M {
    #[inline(always)]
    unsafe fn group_state(s: &impl Memory<u8>, group: usize) -> (f32, u8) {
        let words = unsafe { [word(s, 48), word(s, 50), word(s, 52), word(s, 54)] };
        let d = F16::from_bits(iq1m_scale(words)).to_f32();
        // Select a register rather than creating an addressable copy of all four words.
        let packed = match group / 4 {
            0 => words[0],
            1 => words[1],
            2 => words[2],
            3 => words[3],
            _ => unreachable!(),
        };
        let scale = d * (2 * ((packed >> (3 * (group % 4))) & 7) + 1) as f32;
        // Both 8-value grids share this scale, not necessarily the same delta.
        (scale, unsafe { byte(s, 32 + group) })
    }
    #[inline(always)]
    unsafe fn load_codes(s: &impl Memory<u8>, first: usize, (scale, high): (f32, u8)) -> impl Fn(usize) -> f32 {
        let packet = first / 8;
        let h = high >> (4 * (packet % 2));
        let index = unsafe { byte(s, packet) } as usize | (((h & 7) as usize) << 8);
        iq1_grid(scale, index, h & 8 != 0)
    }
}

impl IQ2_XXS {
    #[inline(always)]
    unsafe fn group_state(s: &impl Memory<u8>, group: usize) -> (f32, u32) {
        let aux = unsafe { dword(s, 6 + 8 * group) };
        (unsafe { half(s, 0) } * (0.5 + (aux >> 28) as f32) * 0.25, aux)
    }
    #[inline(always)]
    unsafe fn load_codes(s: &impl Memory<u8>, first: usize, (scale, aux): (f32, u32)) -> impl Fn(usize) -> f32 {
        let packet = first % 32 / 8;
        let index = unsafe { byte(s, 2 + 8 * (first / 32) + packet) };
        let signs = KSIGNS_IQ2XS[((aux >> (7 * packet)) & 127) as usize];
        signed_grid(scale, IQ2XXS_GRID[index as usize], signs)
    }
}

impl IQ2_XS {
    #[inline(always)]
    unsafe fn group_state(s: &impl Memory<u8>, group: usize) -> f32 {
        unsafe { half(s, 0) * (0.5 + packed_u4(s, 66, group) as f32) * 0.25 }
    }
    #[inline(always)]
    unsafe fn load_codes(s: &impl Memory<u8>, first: usize, scale: f32) -> impl Fn(usize) -> f32 {
        let q = unsafe { word(s, 2 + 2 * (first / 8)) };
        signed_grid(scale, IQ2XS_GRID[(q & 511) as usize], KSIGNS_IQ2XS[(q >> 9) as usize])
    }
}

impl IQ2_S {
    #[inline(always)]
    unsafe fn group_state(s: &impl Memory<u8>, group: usize) -> (f32, u8) {
        let scale = unsafe { half(s, 0) * (0.5 + packed_u4(s, 74, group) as f32) * 0.25 };
        (scale, unsafe { packed_u4(s, 66, group) })
    }
    #[inline(always)]
    unsafe fn load_codes(s: &impl Memory<u8>, first: usize, (scale, high): (f32, u8)) -> impl Fn(usize) -> f32 {
        let packet = first / 8;
        let hi = (high >> (2 * (packet % 2))) & 3;
        let index = unsafe { byte(s, 2 + packet) } as usize | ((hi as usize) << 8);
        signed_grid(scale, IQ2S_GRID[index], unsafe { byte(s, 34 + packet) })
    }
}

impl IQ3_XXS {
    #[inline(always)]
    fn group_scale(d: f32, aux: u32) -> f32 {
        d * (0.5 + (aux >> 28) as f32) * 0.5
    }
    #[inline(always)]
    unsafe fn group_state(s: &impl Memory<u8>, group: usize) -> (f32, u32) {
        let aux = unsafe { dword(s, 66 + 4 * group) };
        (Self::group_scale(unsafe { half(s, 0) }, aux), aux)
    }
    #[inline(always)]
    unsafe fn load_codes(s: &impl Memory<u8>, first: usize, (scale, aux): (f32, u32)) -> impl Fn(usize) -> f32 {
        let index = unsafe { byte(s, 2 + first / 4) };
        let signs = KSIGNS_IQ2XS[((aux >> (7 * (first % 32 / 8))) & 127) as usize];
        signed_grid(scale, IQ3XXS_GRID[index as usize] as u64, signs >> (first % 8))
    }
}

impl IQ3_S {
    #[inline(always)]
    unsafe fn group_state(s: &impl Memory<u8>, group: usize) -> (f32, u8) {
        let scale = unsafe { half(s, 0) * (1 + 2 * packed_u4(s, 106, group)) as f32 };
        (scale, unsafe { byte(s, 66 + group) })
    }
    #[inline(always)]
    unsafe fn load_codes(s: &impl Memory<u8>, first: usize, (scale, high): (f32, u8)) -> impl Fn(usize) -> f32 {
        let packet = first / 4;
        let hi = (high >> (packet % 8)) & 1;
        let index = unsafe { byte(s, 2 + packet) } as usize | ((hi as usize) << 8);
        let signs = unsafe { byte(s, 74 + first / 8) } >> (first % 8);
        signed_grid(scale, IQ3S_GRID[index] as u64, signs)
    }
}

impl IQ4_XS {
    #[inline(always)]
    unsafe fn group_state(s: &impl Memory<u8>, group: usize) -> f32 {
        unsafe {
            let high = (word(s, 2) >> (2 * group)) & 3;
            let scale = packed_u4(s, 4, group) as i32 | ((high as i32) << 4);
            half(s, 0) * (scale - 32) as f32
        }
    }
    #[inline(always)]
    unsafe fn load_codes(s: &impl Memory<u8>, first: usize, scale: f32) -> impl Fn(usize) -> f32 {
        let codes = unsafe { dword(s, 8 + 16 * (first / 32) + first % 16) };
        let plane = codes >> (4 * (first % 32 / 16));
        move |lane| scale * KVALUES_IQ4NL[(grid4(plane, lane) & 15) as usize] as f32
    }
}

impl Q2_K {
    #[inline(always)]
    unsafe fn group_state(s: &impl Memory<u8>, group: usize) -> (f32, f32) {
        unsafe {
            let scale = byte(s, group);
            (half(s, 80) * (scale & 15) as f32, half(s, 82) * (scale >> 4) as f32)
        }
    }
    #[inline(always)]
    unsafe fn load_codes(s: &impl Memory<u8>, first: usize, affine: (f32, f32)) -> impl Fn(usize) -> f32 {
        let codes = unsafe { dword(s, 16 + 32 * (first / 128) + first % 32) };
        affine_codes(affine, codes >> (2 * (first % 128 / 32)), 3)
    }
}

impl Q4_K {
    #[inline(always)]
    unsafe fn scale_min(s: &impl Memory<u8>, group: usize) -> (u8, u8) {
        unsafe {
            let packed = byte(s, 8 + group);
            if group < 4 {
                (byte(s, 4 + group) & 63, packed & 63)
            } else {
                (
                    (packed & 15) | ((byte(s, group) >> 6) << 4),
                    (packed >> 4) | ((byte(s, 4 + group) >> 6) << 4),
                )
            }
        }
    }
    #[inline(always)]
    unsafe fn group_state(s: &impl Memory<u8>, group: usize) -> (f32, f32) {
        unsafe {
            let (scale, min) = Self::scale_min(s, group);
            (half(s, 0) * scale as f32, half(s, 2) * min as f32)
        }
    }
    #[inline(always)]
    unsafe fn load_codes(s: &impl Memory<u8>, first: usize, affine: (f32, f32)) -> impl Fn(usize) -> f32 {
        let codes = unsafe { dword(s, 16 + 32 * (first / 64) + first % 32) };
        affine_codes(affine, codes >> (4 * (first % 64 / 32)), 15)
    }
}

impl Q5_K {
    #[inline(always)]
    unsafe fn group_state(s: &impl Memory<u8>, group: usize) -> (f32, f32) {
        unsafe { Q4_K::group_state(s, group) }
    }
    #[inline(always)]
    fn codes(lo: u32, hi: u32, side: usize) -> u32 {
        ((lo >> (4 * side)) & 0x0f0f0f0f) | (((hi >> side) & 0x01010101) << 4)
    }
    #[inline(always)]
    unsafe fn load_codes(s: &impl Memory<u8>, first: usize, affine: (f32, f32)) -> impl Fn(usize) -> f32 {
        let pair = first / 64;
        let lo = unsafe { dword(s, 48 + pair * 32 + first % 32) };
        let hi = unsafe { dword(s, 16 + first % 32) } >> (2 * pair);
        affine_codes(affine, Self::codes(lo, hi, first % 64 / 32), 31)
    }
}

impl Q6_K {
    #[inline(always)]
    unsafe fn group_state(s: &impl Memory<u8>, group: usize) -> f32 {
        unsafe { half(s, 208) * (byte(s, 192 + group) as i8 as f32) }
    }
    /// Four signed six-bit weights, each in its own byte. The guard bits keep
    /// the zero-point subtraction from borrowing across byte boundaries.
    #[inline(always)]
    pub(crate) fn codes(lo: u32, hi: u32, side: usize) -> u32 {
        let raw = ((lo >> (4 * side)) & 0x0f0f0f0f) | (((hi >> (4 * side)) & 0x03030303) << 4);
        ((raw | 0x80808080) - 0x20202020) ^ 0x80808080
    }
    #[inline(always)]
    unsafe fn load_codes(s: &impl Memory<u8>, first: usize, scale: f32) -> impl Fn(usize) -> f32 {
        let lo = unsafe { dword(s, 64 * (first / 128) + first % 64) };
        let hi = unsafe { dword(s, 128 + 32 * (first / 128) + first % 32) } >> (2 * (first % 64 / 32));
        let codes = Self::codes(lo, hi, first % 128 / 64);
        move |lane| scale * grid4(codes, lane) as i8 as f32
    }
}
