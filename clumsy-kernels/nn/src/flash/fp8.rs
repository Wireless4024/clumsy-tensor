//! Scaled E4M3FN attention. Shares FA2 traversal, masking, online statistics
//! and split output with BF16. Adapted from Dao-AILab/flash-attention;
//! Copyright (c) 2024, Tri Dao. BSD-3-Clause; see LICENSE-FLASH-ATTENTION
//! and THIRD_PARTY_NOTICES.md.
use super::*;
use crate::cache::fp8::scale_from_peak;
use clumsy_compute::F8E4M3FN as Fp8;

mod adjoint;
pub use adjoint::*;

// All three atoms have the same lane-to-cell mapping as the BF16 atom on
// their respective targets. Wave64 widens in registers, not in the cache.
#[cfg(any(clumsy_host, clumsy_cuda_cap = "mma_m16n8k32_fp8_f32", clumsy_gfx12_wave32_wmma))]
type Step = clumsy_compute::nn::tile::mma::Mma<Fp8>;
#[cfg(all(clumsy_hip, not(clumsy_gfx12_wave32_wmma)))]
type Step = clumsy_compute::nn::tile::Fma<f32, 16, 2, 8, Fp8>;
type Bytes = WorkgroupScratch<Fp8>;
const D: usize = 64;
const C: usize = D / 16;

/// Each aligned 16-byte header starts with an F32 decode multiplier.
/// `offset` counts payload elements after the header. `page_bytes == 0`
/// uses one header and linear physical slot indices for a tensor view.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct Pages {
    pub bytes: Global<u8>,
    pub page_bytes: u64,
    pub offset: u64,
}

impl Pages {
    #[inline(always)]
    fn locate(self, slot: usize, size: u32) -> (Global<u8>, usize) {
        if self.page_bytes == 0 {
            return (self.bytes, slot);
        }
        let size = size as usize;
        (
            self.bytes.offset_elements(slot / size * self.page_bytes as usize),
            slot % size,
        )
    }
}

/// Q points into the E4M3FN payload (including any view offset), never its
/// header. Use the tensor codec's AbsMax encoding for other query formats.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct Scaled {
    pub work: Forward<Fp8, Pages, BF16>,
    pub query_scale: Global<f32>,
}

#[cfg(clumsy_host)]
impl Scaled {
    // Fitting the P·V-scale operand jointly over these keys is observable.
    pub fn columns(dim: u32) -> u32 {
        match dim {
            0..=64 => 128,
            65..=256 => 64,
            _ => 32,
        }
    }
    pub fn entry(&self) -> TypedKernel<Self> {
        Self::select(self.work.input.dim)
    }
    pub fn select(dim: u32) -> TypedKernel<Self> {
        match Self::columns(dim) {
            128 => clumsy_flash_fp8_128::TYPED,
            64 => clumsy_flash_fp8_64::TYPED,
            _ => clumsy_flash_fp8_32::TYPED,
        }
    }
    pub fn suggested_splits(&self, units: u32) -> u32 {
        self.work.shape().splits(units, Self::columns(self.work.input.dim))
    }

    fn jobs(&self) -> Result<u64, LaunchError> {
        let count = self.work.partitions()?;
        let a = &self.work.input;
        for pages in [a.key, a.value] {
            if pages.page_bytes != 0
                && (a.block_size == 0 || !pages.page_bytes.is_multiple_of(4) || pages.page_bytes <= 16)
            {
                return Err(LaunchError::InvalidWork("invalid FP8 page stride"));
            }
        }
        Ok(count * u64::from(a.dim.div_ceil(D as u32)))
    }
}

#[clumsy_compute::kernel(plan)]
fn admit<const N: usize>(p: &Scaled) -> Result<u64, LaunchError> {
    if Scaled::columns(p.work.input.dim) as usize != N {
        return Err(LaunchError::InvalidWork("wrong FP8 panel width"));
    }
    p.jobs()
}

#[inline(always)]
const fn panel_bytes(keys: usize) -> usize {
    (ROWS + keys) * D + ROWS * keys + 2 * keys * size_of::<f32>()
}

#[clumsy_compute::kernel(plan)]
fn launch<const N: usize>(p: &Scaled, _: &(), ctx: &LaunchContext<'_>) -> PlanResult {
    plan(admit::<N>(p)?, panel_bytes(N), ctx)
}

#[inline(always)]
unsafe fn fill<const R: usize, const W: usize>(dst: Bytes, layout: PanelLayout, f: impl Fn(usize, usize) -> Fp8) {
    const { assert!((R * W).is_multiple_of(THREADS)) };
    WorkItemDomain::Full(THREADS as u32).for_each_item(
        #[inline(always)]
        |item| {
            #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(never))]
            for i in 0..R * W / THREADS {
                let at = i * THREADS + item as usize;
                unsafe { dst.set(layout.index::<W>(at), f(at / W, at % W)) };
            }
        },
    );
}

#[derive(Clone, Copy)]
struct Panel<'a> {
    a: &'a Attention<Fp8, Pages>,
    tile: Tile,
    first: u32,
}

impl Panel<'_> {
    #[inline(always)]
    unsafe fn locate(self, pages: Pages, col: u32) -> Option<(Global<u8>, usize)> {
        let (lo, hi) = self.tile.range(self.a);
        let key = self.first + col;
        (key >= lo && key < hi).then(|| pages.locate(unsafe { self.tile.slot(self.a, key) }, self.a.block_size))
    }

    #[inline(always)]
    unsafe fn scales<const N: usize>(self, key: WorkgroupScratch<f32>, value: WorkgroupScratch<f32>) {
        // Share the header reads across query rows. The first dot barrier
        // publishes both arrays, the last product barrier retires readers.
        const { assert!(N <= THREADS) };
        WorkItemDomain::Prefix(N as u32).for_each_item(
            #[inline(always)]
            |col| unsafe {
                let scale = |pages| {
                    self.locate(pages, col)
                        .map_or(0., |(header, _)| header.cast::<f32>().get(0))
                };
                key.set(col as usize, scale(self.a.key));
                value.set(col as usize, scale(self.a.value));
            },
        );
    }

    #[inline(always)]
    unsafe fn stage<const R: usize, const TRANSPOSE: bool>(
        self,
        dst: Bytes,
        layout: PanelLayout,
        channel: usize,
        stride: usize,
        source: impl Fn(usize) -> Option<Global<Fp8>>,
    ) {
        // One lookup per 16 input bytes. Q and transposed K have consecutive
        // shared packets. V needs a scatter into the matrix atom's B layout.
        let dim = self.a.dim as usize;
        let linear = if TRANSPOSE {
            matches!(layout, PanelLayout::Columns16)
        } else {
            matches!(layout, PanelLayout::Rows | PanelLayout::Xor16)
        };
        let index = |r, c| {
            if TRANSPOSE {
                layout.index::<R>(c * R + r)
            } else {
                layout.index::<D>(r * D + c)
            }
        };
        WorkItemDomain::Full(THREADS as u32).for_each_item(
            #[inline(always)]
            |item| unsafe {
                for packet in 0..R * D / (16 * THREADS) {
                    let at = (packet * THREADS + item as usize) * 16;
                    let (r, c) = (at / D, at % D);
                    let col = channel + c;
                    let src = if col < dim {
                        source(r).map(|p| p.offset_elements(col * stride))
                    } else {
                        None
                    };
                    if let Some(p) = src
                        && stride == 1
                        && col + 16 <= dim
                        && (p.as_ptr() as usize).is_multiple_of(16)
                    {
                        if linear {
                            p.cp_async(&dst.offset_elements(index(r, c)), 16);
                        } else {
                            let bytes = p.load_aligned::<[Fp8; 16]>();
                            for (i, x) in bytes.into_iter().enumerate() {
                                dst.set(index(r, c + i), x);
                            }
                        }
                    } else if src.is_none() && linear {
                        dst.offset_elements(index(r, c)).store_aligned([0u32; 4]);
                    } else {
                        #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(never))]
                        for i in 0..16 {
                            let x = if col + i < dim
                                && let Some(p) = src
                            {
                                p.get(i * stride)
                            } else {
                                Fp8::from_bits(0)
                            };
                            dst.set(index(r, c + i), x);
                        }
                    }
                }
            },
        );
    }

    #[inline(always)]
    unsafe fn kv<const N: usize, const TRANSPOSE: bool>(self, dst: Bytes, value: bool, channel: usize) {
        let a = self.a;
        let (src, strides) = if value {
            (a.value, a.value_strides)
        } else {
            (a.key, a.key_strides)
        };
        unsafe {
            // A full panel inside one page has a single row pitch. For the
            // non-transposed product, publish four whole column words rather
            // than scattering the individual bytes of a source row.
            let (start, end) = self.tile.range(a);
            if !TRANSPOSE
                && matches!(Step::B_LAYOUT, PanelLayout::Columns16)
                && self.first >= start
                && self.first + ((N - 1) as u32) < end
                && a.block_size.is_multiple_of(N as u32)
                && channel + D <= a.dim as usize
                && strides[2] == 1
                && strides[0].is_multiple_of(4)
                && strides[0] <= u64::from(u32::MAX) / N as u64
            {
                let (header, row) = src.locate(self.tile.slot(a, self.first), a.block_size);
                let at = crate::cache::offset(strides, row, self.tile.kv_head as usize, channel);
                let base = header.offset_elements(16 + src.offset as usize + at);
                if (base.as_ptr() as usize).is_multiple_of(4) {
                    WorkItemDomain::Full(THREADS as u32).for_each_item(
                        #[inline(always)]
                        |item| {
                            for i in 0..N * D / (16 * THREADS) {
                                let id = i * THREADS + item as usize;
                                clumsy_compute::nn::tile::ColumnPacket::<D>::load(base, strides[0] as u32, id)
                                    .store(dst.cast(), id);
                            }
                        },
                    );
                    return;
                }
            }
            self.stage::<N, TRANSPOSE>(dst, Step::B_LAYOUT, channel, strides[2] as usize, |key| {
                let (header, row) = self.locate(src, key as u32)?;
                let at = crate::cache::offset(strides, row, self.tile.kv_head as usize, 0);
                Some(header.cast::<Fp8>().offset_elements(16 + src.offset as usize + at))
            });
        }
    }

    #[inline(always)]
    unsafe fn query(self, dst: Bytes, layout: PanelLayout, grad: Option<Global<Fp8>>, channel: usize) {
        let a = self.a;
        let stride = if grad.is_some() { 1 } else { a.query_strides[2] as usize };
        unsafe {
            self.stage::<ROWS, false>(dst, layout, channel, stride, |row| {
                if row >= self.tile.count as usize {
                    return None;
                }
                let (token, head) = self.tile.query(row as u32);
                Some(if let Some(grad) = grad {
                    grad.offset_elements((token * a.heads as usize + head as usize) * a.dim as usize)
                } else {
                    a.query
                        .offset_elements(crate::cache::offset(a.query_strides, token, head as usize, 0))
                })
            });
        }
    }

    // Q·Kᵀ and dO·Vᵀ have identical ownership. Finish the raw byte dot
    // across all channel chunks before applying either decode multiplier.
    #[inline(always)]
    unsafe fn dots<const N: usize>(self, grad: Option<Global<Fp8>>, q: Bytes, kv: Bytes, mut dot: impl FnMut()) {
        unsafe {
            for chunk in 0..(self.a.dim as usize).div_ceil(D) {
                self.query(q, Step::A_LAYOUT, grad, chunk * D);
                self.kv::<N, true>(kv, grad.is_some(), chunk * D);
                CpAsync::wait_all();
                shared_barrier();
                dot();
                shared_barrier();
            }
        }
    }
}

#[inline(always)]
unsafe fn run<const N: usize, const B: usize>(p: Scaled, q: Bytes) {
    use forward::{
        LOCAL,
        local,
    };
    let a = &p.work.input;
    let kv = q.offset_elements(ROWS * D);
    let prob = kv.offset_elements(N * D);
    let key_scale = prob.offset_elements(ROWS * N).cast::<f32>();
    let value_scale = key_scale.offset_elements(N);
    unsafe {
        let qs = p.query_scale.get(0);
        forward::online::<_, _, _, D, N, C, B>(
            &p.work,
            true,
            #[inline(always)]
            |tile, channel, lo, hi, state| {
                for block in (lo..hi).rev() {
                    let first = block * N as u32;
                    let panel = Panel { a, tile, first };
                    panel.scales::<N>(key_scale, value_scale);
                    panel.dots::<N>(
                        None,
                        q,
                        kv,
                        #[inline(always)]
                        || {
                            state.phase_linear(
                                #[inline(always)]
                                |item, s| product::<Step, D, N, B>(item, q, kv, &mut s.scores),
                            );
                        },
                    );
                    state.phase_linear(
                        #[inline(always)]
                        |item, s| {
                            cells(
                                item,
                                N,
                                &mut s.scores,
                                #[inline(always)]
                                |_, c, _, x| *x *= qs * key_scale.get(c as usize),
                            );
                        },
                    );
                    forward::softmax::<_, N, C, B>(a, tile, first, state, None);
                    state.phase_linear(
                        #[inline(always)]
                        |item, s| {
                            s.next = [0.; LOCAL];
                            cells(
                                item,
                                N,
                                &mut s.scores,
                                #[inline(always)]
                                |_, c, i, x| {
                                    *x *= value_scale.get(c as usize);
                                    s.next[local(i)] = s.next[local(i)].max(x.abs());
                                },
                            );
                        },
                    );
                    forward::reduce::<C, B, true>(state);
                    state.phase_linear(
                        #[inline(always)]
                        |item, s| {
                            s.next = s.next.map(|x| scale_from_peak(x, 1.));
                            cells(
                                item,
                                N,
                                &mut s.scores,
                                #[inline(always)]
                                |r, c, i, x| {
                                    let index = Step::A_LAYOUT.index::<N>(r as usize * N + c as usize);
                                    prob.set(index, Fp8::from_f32_saturating(*x / s.next[local(i)]));
                                    *x = 0.;
                                },
                            );
                        },
                    );
                    panel.kv::<N, false>(kv, true, channel);
                    CpAsync::wait_all();
                    shared_barrier();
                    state.phase_linear(
                        #[inline(always)]
                        |item, s| {
                            let mut pv = [[[0.; 8]; C]];
                            product::<Step, N, D, C>(item, prob, kv, &mut pv);
                            for j in 0..C {
                                for i in 0..8 {
                                    s.output[0][j][i] =
                                        FusedMulAdd::mul_add(pv[0][j][i], s.next[local(i)], s.output[0][j][i]);
                                }
                            }
                        },
                    );
                    shared_barrier();
                }
            },
        );
    }
}

macro_rules! entry {
    ($name:ident,$n:literal) => {
        /// # Safety
        /// Supply the selected plan and [`Scaled`] buffers following [`Attention`]
        /// and [`Forward`]. Scales are initialized, finite and positive, and
        /// every visible row fits its storage. Outputs are disjoint.
        #[clumsy_compute::kernel(admit=admit::<$n>,launch=launch::<$n>,max_threads=THREADS)]
        pub unsafe fn $name(p: Scaled) {
            const SIZE: usize = panel_bytes($n);
            unsafe {
                LaunchShared::<Fp8>::first(SIZE).with_scratch::<SIZE>(
                    #[inline(always)]
                    |q| run::<$n, { $n / 16 }>(p, q),
                );
            }
        }
    };
}
entry!(clumsy_flash_fp8_128, 128);
entry!(clumsy_flash_fp8_64, 64);
entry!(clumsy_flash_fp8_32, 32);
