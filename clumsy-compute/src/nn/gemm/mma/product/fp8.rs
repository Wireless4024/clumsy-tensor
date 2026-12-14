use super::*;
use crate::{
    Cast,
    F8E4M3FN,
    F8E5M2,
};

type Packet = SubgroupValue<[u32; 2], 32>;
type Tile = SubgroupValue<[f32; 8], 32>;

pub(super) trait Format: crate::memory::MemoryValue {
    #[cfg(not(clumsy_hip))]
    fn decode(byte: u8) -> f32;
    #[cfg(clumsy_hip)]
    unsafe fn wmma(a: [u32; 2], b: [u32; 2], c: [f32; 8]) -> [f32; 8];
}
macro_rules! format {
    ($t:ty, $wmma:ident) => {
        impl Format for $t {
            #[cfg(not(clumsy_hip))]
            fn decode(byte: u8) -> f32 {
                Self::from_bits(byte).to_f32()
            }
            #[cfg(clumsy_hip)]
            #[inline(always)]
            unsafe fn wmma(a: [u32; 2], b: [u32; 2], c: [f32; 8]) -> [f32; 8] {
                unsafe { clumsy_gpu_intrinsics::amdgpu::$wmma(a, b, c) }
            }
        }
    };
}
format!(F8E4M3FN, wmma_f32_16x16x16_fp8_fp8);
format!(F8E5M2, wmma_f32_16x16x16_bf8_bf8);

/// Each lane reads one aligned K8 from a row of A or a column of transposed B.
/// The LDS swizzle keeps the low four byte-address bits intact.
#[inline(always)]
unsafe fn packet<const COLUMN: bool>(
    source: &impl Memory<u8>,
    layout: &impl Mapping<Input = [usize; 2], Output = usize>,
    outer: usize,
    k: usize,
) -> Packet {
    Packet::from_fn(
        #[inline(always)]
        |lane| unsafe {
            let x = outer + (lane % 16) as usize;
            let k = k + (8 * (lane / 16)) as usize;
            let offset = layout.map_unchecked(if COLUMN { [k, x] } else { [x, k] });
            let bits = source.offset_elements(offset).load_aligned::<u64>();
            [bits as u32, (bits >> 32) as u32]
        },
    )
}

#[cfg(clumsy_hip)]
#[inline(always)]
unsafe fn accumulate<F: Format>(a: Packet, b: Packet, c: &mut Tile) {
    *c = a
        .zip(
            b,
            #[inline(always)]
            |a, b| (a, b),
        )
        .zip(
            *c,
            #[inline(always)]
            |(a, b), c| unsafe { F::wmma(a, b, c) },
        );
}

#[cfg(not(clumsy_hip))]
unsafe fn accumulate<F: Format>(a: Packet, b: Packet, c: &mut Tile) {
    fn decode<F: Format>(packet: Packet) -> [[f32; 16]; 16] {
        let mut rows = [[0.; 16]; 16];
        packet.for_each(|lane, words| {
            let x = (lane % 16) as usize;
            let k = (8 * (lane / 16)) as usize;
            for (i, byte) in words.into_iter().flat_map(u32::to_le_bytes).enumerate() {
                rows[x][k + i] = F::decode(byte);
            }
        });
        rows
    }
    let (a, b) = (decode::<F>(a), decode::<F>(b));
    c.for_each_mut(|lane, acc| {
        for (i, v) in acc.iter_mut().enumerate() {
            let row = (8 * (lane / 16)) as usize + i;
            let col = (lane % 16) as usize;
            for k in 0..16 {
                *v = crate::FusedMulAdd::mul_add(a[row][k], b[col][k], *v);
            }
        }
    });
}

/// A logical K32 step consumes two consecutive native K16 slices. All sixteen
/// columns of each WMMA contribute to output; no subgroup shuffle is needed.
pub(crate) struct Fp8Product<const MR: usize, const NT: usize>;
impl<F: Format, const MR: usize, const NT: usize> Product<F> for Fp8Product<MR, NT>
where
    f32: CastImpl<F>,
{
    type Acc = [[Tile; NT]; MR];
    #[inline(always)]
    fn zero(&self) -> Self::Acc {
        [[Tile::splat([0.; 8]); NT]; MR]
    }
    #[inline(always)]
    unsafe fn step<const BT: bool>(
        &self,
        c: &mut Self::Acc,
        a: &impl Memory<u8>,
        b: &impl Memory<u8>,
        al: impl Mapping<Input = [usize; 2], Output = usize> + Copy,
        bl: impl Mapping<Input = [usize; 2], Output = usize>,
        [row, col, k]: [usize; 3],
    ) {
        // Fixed fragment indices let the compiler keep the subgroup tile in registers.
        #[cfg_attr(clumsy_hip, rustc_unroll(full))]
        for slice in 0..2 {
            let k = k + 16 * slice;
            let bf: [_; NT] = if BT {
                core::array::from_fn(
                    #[inline(always)]
                    |n| unsafe { packet::<true>(b, &bl, col + 16 * n, k) },
                )
            } else {
                const {
                    assert!(NT == 4);
                }
                // A lane owns four consecutive columns. Each aligned LDS word
                // supplies one byte to each of its four native B fragments.
                let rows = SubgroupValue::<[u32; 8], 32>::from_fn(
                    #[inline(always)]
                    |lane| {
                        let x = col + 4 * (lane % 16) as usize;
                        let k = k + (8 * (lane / 16)) as usize;
                        core::array::from_fn(
                            #[inline(always)]
                            |i| unsafe { b.offset_elements(bl.map_unchecked([k + i, x])).load_aligned::<u32>() },
                        )
                    },
                );
                core::array::from_fn(
                    #[inline(always)]
                    |n| {
                        rows.map(
                            #[inline(always)]
                            |r| {
                                core::array::from_fn(
                                    #[inline(always)]
                                    |w| {
                                        u32::from_le_bytes(core::array::from_fn(
                                            #[inline(always)]
                                            |i| (r[4 * w + i] >> (8 * n)) as u8,
                                        ))
                                    },
                                )
                            },
                        )
                    },
                )
            };
            #[cfg_attr(clumsy_hip, rustc_unroll(full))]
            for m in 0..MR {
                let af = unsafe { packet::<false>(a, &al, row + 16 * m, k) };
                #[cfg_attr(clumsy_hip, rustc_unroll(full))]
                for n in 0..NT {
                    unsafe { accumulate::<F>(af, bf[n], &mut c[m][n]) };
                }
            }
        }
    }
    #[inline(always)]
    unsafe fn store<const BT: bool, const MASK_M: bool>(
        &self,
        c: &Self::Acc,
        output: &impl Memory<F, Access: Writable>,
        pitch: usize,
        [row, col]: [usize; 2],
        rows: usize,
    ) {
        #[cfg_attr(clumsy_hip, rustc_unroll(full))]
        for m in 0..MR {
            #[cfg_attr(clumsy_hip, rustc_unroll(full))]
            for n in 0..NT {
                c[m][n].for_each(
                    #[inline(always)]
                    |lane, values| {
                        let r = row + m * 16 + (8 * (lane / 16)) as usize;
                        let lane_col = (lane % 16) as usize;
                        let x = col + if BT { n * 16 + lane_col } else { 4 * lane_col + n };
                        #[cfg_attr(clumsy_hip, rustc_unroll(full))]
                        for i in 0..8 {
                            if !MASK_M || r + i < rows {
                                unsafe { output.set((r + i) * pitch + x, values[i].conv()) };
                            }
                        }
                    },
                );
            }
        }
    }
}
