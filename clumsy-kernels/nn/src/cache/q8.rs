//! Q8_0 page addressing. The GGML codec owns both fitting and reconstruction.
use super::*;
use clumsy_compute::{
    encoding::{
        Decode,
        Q8_0,
        empty,
    },
    subgroup::DEFAULT_LANES,
};

/// Two-byte aligned `[slot, head, ceil(dim/32)]` Q8_0 blocks.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct Blocks {
    pub bytes: Global<u8>,
}

impl Blocks {
    /// Read consecutive coordinates of a single block, relative to the start of a head.
    #[inline(always)]
    pub(crate) unsafe fn channels<const N: usize>(self, col: usize) -> [BF16; N] {
        let source = self.bytes.cast::<Q8_0>().offset_elements(col / 32);
        unsafe {
            let scale = <Q8_0 as Decode<BF16>>::prepare_group(&source, &empty(), 0);
            core::array::from_fn(|i| <Q8_0 as Decode<BF16>>::read_memory(&source, &empty(), &scale, col % 32 + i))
        }
    }
}

#[cfg(not(clumsy_spirv))]
impl crate::flash::Source for Blocks {
    const PIPELINED_DECODE: bool = true;

    #[inline(always)]
    unsafe fn read<const N: usize>(
        self,
        _: [u64; 3],
        heads: usize,
        dim: usize,
        slot: usize,
        head: usize,
        col: usize,
    ) -> [BF16; N] {
        let row = (slot * heads + head) * dim.div_ceil(32) * size_of::<Q8_0>();
        unsafe {
            Self {
                bytes: self.bytes.offset_elements(row),
            }
            .channels(col)
        }
    }
}

// Four consecutive channels amortize the address calculation and scale fit.
const VALUES: usize = 4;
const LANES: usize = 32 / VALUES;
const BLOCKS: usize = DEFAULT_LANES / LANES;

#[clumsy_compute::kernel(plan)]
fn admit(a: &Append<BF16, u8>) -> Result<u64, LaunchError> {
    elements(a.tokens, a.heads, a.dim)?;
    let count = elements(a.tokens, a.heads, a.dim.div_ceil(32))?;
    if count > usize::MAX as u64 / size_of::<Q8_0>() as u64 {
        return Err(LaunchError::ArithmeticOverflow);
    }
    Ok(count)
}

#[clumsy_compute::kernel(plan)]
fn plan(a: &Append<BF16, u8>, _: &(), ctx: &LaunchContext<'_>) -> PlanResult {
    // These short fits need more parallelism than the reduction grid cap allows.
    const THREADS: u32 = 128;
    let blocks = admit(a)?;
    let groups = blocks.div_ceil(u64::from(THREADS) / LANES as u64);
    LaunchPlan::subgroups(blocks, THREADS / ctx.gpu.lanes()?.get(), groups, 0, ctx)
}

/// # Safety
/// As for [`clumsy_cache_bf16`], with complete subgroups and cache regions
/// as in [`Blocks`]. Projections must be finite and encodable as Q8_0.
#[cfg(not(clumsy_spirv))]
#[clumsy_compute::kernel(admit=admit, launch=plan)]
pub unsafe fn clumsy_cache_q8(a: Append<BF16, u8>) {
    unsafe { append(a) }
}

#[clumsy_compute::kernel(plan)]
fn slab_work(a: &Slab<BF16, u8>) -> Result<u64, LaunchError> {
    Ok(admit(&(*a).into())? * LANES as u64)
}

/// # Safety
/// As for [`clumsy_cache_q8`], with disjoint byte offsets in one exclusive slab.
#[cfg(any(clumsy_host, clumsy_spirv))]
#[clumsy_compute::kernel(admit=slab_work, shader_workgroup=[32,1,1])]
pub unsafe fn clumsy_slab_q8(a: Slab<BF16, u8>) {
    unsafe { append(a.into()) }
}

#[inline(always)]
unsafe fn append(a: Append<BF16, u8>) {
    if a.heads == 0 || a.dim == 0 {
        return;
    }
    let blocks = (a.dim as usize).div_ceil(32);
    let count = a.tokens as usize * a.heads as usize * blocks;
    unsafe {
        row::each_row(count.div_ceil(BLOCKS), DEFAULT_LANES, || {
            |row, _| {
                // K and V share a slot and block, but not necessarily strides.
                let positions = Value::<_>::from_fn(|lane| {
                    let i = row * BLOCKS + lane as usize / LANES;
                    if i >= count {
                        return None;
                    }
                    let group = i % blocks;
                    let v = i / blocks;
                    let token = v / a.heads as usize;
                    let head = v % a.heads as usize;
                    let col = group * 32 + lane as usize % LANES * VALUES;
                    let slot = a.slots.get(token) as usize;
                    let dst = ((slot * a.heads as usize + head) * blocks + group) * size_of::<Q8_0>();
                    Some((token, head, col, dst))
                });
                // Shader bindings cannot be indexed by a runtime plane selector.
                #[cfg_attr(clumsy_spirv, rustc_unroll(full))]
                for part in 0..2 {
                    // Pad missing coordinates and whole absent blocks so the
                    // last subgroup still participates in every shuffle.
                    let values = positions.map(|pos| {
                        let Some((token, head, col, _)) = pos else {
                            return [0.; VALUES];
                        };
                        if col >= a.dim as usize {
                            return [0.; VALUES];
                        }
                        let at = offset(a.strides[part], token, head, col);
                        core::array::from_fn(|j| {
                            if col + j < a.dim as usize {
                                a.input[part].get(at + j * a.strides[part][2] as usize).to_f32()
                            } else {
                                0.
                            }
                        })
                    });
                    Q8_0::encode_lanes(values)
                        .zip(positions, |encoded, pos| (encoded, pos))
                        .for_each(|lane, (encoded, pos)| {
                            let Some((_, _, _, dst)) = pos else {
                                return;
                            };
                            // Shaders cannot trap. Poison the whole invalid block rather
                            // than leaving an earlier occupant's K/V in a recycled page.
                            #[cfg(clumsy_spirv)]
                            let (scale, codes) = encoded.unwrap_or((clumsy_compute::F16::NAN, [0; VALUES]));
                            #[cfg(not(clumsy_spirv))]
                            let (scale, codes) = encoded.expect("invalid Q8_0 KV projection");
                            let dst = a.cache[part].offset_elements(dst);
                            let local = lane as usize % LANES;
                            if local == 0 {
                                dst.cast::<u16>().store(scale.to_bits().to_le());
                            }
                            // A 34-byte block guarantees only halfword alignment.
                            let out = dst.offset_elements(core::mem::offset_of!(Q8_0, codes) + local * VALUES);
                            for j in 0..VALUES / 2 {
                                out.cast::<u16>()
                                    .set(j, u16::from_ne_bytes([codes[2 * j] as u8, codes[2 * j + 1] as u8]));
                            }
                        });
                }
            }
        });
    }
}
