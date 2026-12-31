//! Online softmax and split-KV traversal adapted from FlashAttention-2
//! (flash_fwd_kernel.h, softmax.h, flash_api.cpp). Copyright (c) 2024, Tri Dao.
//! BSD-3-Clause; see LICENSE-FLASH-ATTENTION and THIRD_PARTY_NOTICES.md.
use super::*;

/// With one split, write `[tokens, heads, dim]` and optionally `lse[tokens, heads]`.
/// BF16 K/V round the output to BF16 even for F32 Q. F32 K/V and
/// the TurboQuant value basis retain F32 results.
/// With multiple splits, write normalized F32 `partial` and mandatory `lse`,
/// each with a leading split dimension.
/// Natural-log LSE is +∞ for a final row without mass, −∞ for such a partial.
/// `grouped` packs heads sharing K/V instead of tokens: every tile then
/// represents a single query token. Unused pointers may be null.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct Forward<T = BF16, S = Global<BF16>, O = T> {
    pub input: Attention<T, S>,
    pub output: Global<O, ReadWrite>,
    pub partial: Global<f32, ReadWrite>,
    pub lse: Global<f32, ReadWrite>,
    pub splits: u32,
    pub grouped: u32,
}

/// The host chooses an entry and allocates split buffers before binding any
/// addresses. Use the same geometry for preflight and bound packets.
#[cfg(clumsy_host)]
#[derive(Clone, Copy)]
pub struct ForwardShape {
    pub heads: u32,
    pub kv_heads: u32,
    pub tile_count: u32,
    pub dim: u32,
    pub max_len: u32,
    pub window: u32,
    pub grouped: bool,
    pub padding_mask: bool,
}

#[inline(always)]
fn work_heads(heads: u32, kv_heads: u32, grouped: bool) -> u32 {
    if grouped {
        kv_heads * (heads / kv_heads).div_ceil(ROWS as u32)
    } else {
        heads
    }
}

#[cfg(clumsy_host)]
impl ForwardShape {
    // BF16 P is rounded against the running maximum, so the number of
    // keys in a softmax update matters. Padding masks use 64 ascending keys.
    pub fn columns(dim: u32, padding_mask: bool) -> u32 {
        if dim <= 64 && !padding_mask { 128 } else { 64 }
    }
    pub fn keys(&self) -> u32 {
        Self::columns(self.dim, self.padding_mask)
    }
    fn jobs(&self) -> u64 {
        self.tile_count as u64 * u64::from(work_heads(self.heads, self.kv_heads, self.grouped))
    }
    /// Workspace bound for this query geometry at any length up to `max_len`.
    /// The most efficient split count at capacity need not bound shorter runs.
    pub fn split_limit(&self, units: u32, keys: u32) -> u32 {
        let jobs = self.jobs();
        let slots = u64::from(units) * 2;
        if jobs == 0 || jobs as f32 >= 0.8 * slots as f32 || self.padding_mask {
            return 1;
        }
        self.max_len
            .div_ceil(keys)
            .clamp(1, slots.min(MAX_SPLITS as u64) as u32)
    }
    /// Budget two resident blocks per compute unit. Take the fewest
    /// nonredundant partitions within 85% of the best wave efficiency.
    pub fn splits(&self, units: u32, keys: u32) -> u32 {
        let limit = self.split_limit(units, keys);
        if limit == 1 {
            return 1;
        }
        let jobs = self.jobs();
        let slots = u64::from(units) * 2;
        let blocks = self.max_len.div_ceil(keys);
        let mut candidates = (1..=limit).filter(|&s| s == 1 || blocks.div_ceil(s) != blocks.div_ceil(s - 1));
        let efficiency = |s: u32| {
            let work = jobs * u64::from(s);
            work as f32 / work.div_ceil(slots) as f32
        };
        let best = candidates.clone().map(efficiency).fold(0., f32::max);
        candidates.find(|&s| efficiency(s) >= best * 0.85).unwrap_or(1)
    }
}

#[cfg(clumsy_host)]
pub trait Select<T>: Sized {
    fn select(shape: ForwardShape) -> TypedKernel<Self>;
    const COMBINE: TypedKernel<Combine<T>>;
}

impl<T, S, O> Forward<T, S, O> {
    #[inline(always)]
    fn work_heads(&self) -> u32 {
        work_heads(self.input.heads, self.input.kv_heads, self.grouped != 0)
    }
    #[cfg(clumsy_host)]
    pub(super) fn shape(&self) -> ForwardShape {
        let a = &self.input;
        ForwardShape {
            heads: a.heads,
            kv_heads: a.kv_heads,
            tile_count: a.tile_count,
            dim: a.dim,
            max_len: a.max_len,
            window: a.window,
            grouped: self.grouped != 0,
            padding_mask: a.masked != 0 && a.causal == 0,
        }
    }
    #[cfg(clumsy_host)]
    pub(super) fn partitions(&self) -> Result<u64, LaunchError> {
        let p = self;
        let a = &p.input;
        a.validate()?;
        if !(1..=MAX_SPLITS).contains(&p.splits)
            || p.grouped > 1
            || (p.grouped == 1 && a.tile_count != a.tokens)
            || (p.splits > 1 && p.lse.as_ptr().is_null())
        {
            return Err(LaunchError::InvalidWork("invalid attention partitions"));
        }
        extent(a.tokens as u64 * a.heads as u64, a.dim, p.splits)?;
        Ok(a.tile_count as u64 * p.work_heads() as u64 * p.splits as u64)
    }

    #[inline(always)]
    pub(super) fn strips<const M: usize>(&self) -> usize {
        const { assert!(ROWS.is_multiple_of(M)) };
        if M == ROWS {
            return 1;
        }
        let a = &self.input;
        let rows = if self.grouped == 0 {
            a.tokens
        } else {
            a.heads / a.kv_heads
        };
        (rows as usize).min(ROWS).div_ceil(M)
    }

    #[inline(always)]
    pub(super) unsafe fn traverse<const M: usize, const D: usize, const N: usize>(
        &self,
        mut visit: impl FnMut(Tile, usize, usize, u32, u32),
    ) {
        let args = self;
        let a = &self.input;
        let heads = args.work_heads() as usize;
        let chunks = (a.dim as usize).div_ceil(D);
        let strips = args.strips::<M>();
        let jobs = a.tile_count as usize * heads * chunks * strips * args.splits as usize;
        let per_split = a.max_len.div_ceil(N as u32).div_ceil(args.splits);
        let mut job = execution::workgroup_id_x() as usize;
        unsafe {
            while job < jobs {
                let split = job % args.splits as usize;
                let strip = job / args.splits as usize % strips;
                let part = job / args.splits as usize / strips;
                let channel = part % chunks * D;
                let tile = a.tile(part / chunks / heads, (part / chunks % heads) as u32, args.grouped != 0);
                job += execution::num_workgroups_x() as usize;
                let tile = if M == ROWS {
                    tile
                } else if let Some(t) = tile.strip((strip * M) as u32, M as u32) {
                    t
                } else {
                    continue;
                };
                let (start, end) = tile.range(a);
                let lo = (split as u32 * per_split).max(start / N as u32);
                let hi = ((split as u32 + 1) * per_split).min(end.div_ceil(N as u32));
                visit(tile, split, channel, lo, hi);
            }
        }
    }
}

#[clumsy_compute::kernel(plan)]
fn admit<T, S: Source, const D: usize>(p: &Forward<T, S>) -> Result<u64, LaunchError> {
    let jobs = p.partitions()?;
    p.input.key.validate()?;
    p.input.value.validate()?;
    if (p.shape().keys() == 128) != (D == 64) {
        return Err(LaunchError::InvalidWork("incorrect attention panel width"));
    }
    Ok(jobs * p.input.dim.div_ceil(D as u32) as u64)
}

// One 64×D query panel, N×D K/V arena and 64×N probabilities.
const SIZE: usize = 5 * PANEL;

const fn scratch<S: Source>() -> usize {
    SIZE + 2 * S::TABLE * (size_of::<f32>() / size_of::<BF16>())
}

#[clumsy_compute::kernel(plan)]
fn launch<T, S: Source, const D: usize>(p: &Forward<T, S>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    plan(admit::<T, S, D>(p)?, scratch::<S>() * size_of::<BF16>(), context)
}

// A lane holds two distinct rows on MMA, eight on WMMA and its CPU
// emulation, one on the widening FMA. Reduce only lanes sharing a row.
pub(super) const LOCAL: usize = if BF16Step::K == 1 {
    1
} else if cfg!(clumsy_cuda) {
    2
} else {
    8
};
const LANES: u32 = 2 * LOCAL as u32;
#[inline(always)]
pub(super) fn local(i: usize) -> usize {
    match LOCAL {
        1 => 0,
        2 => i / 2 % 2,
        rows => i % rows,
    }
}

#[derive(Clone, Copy)]
pub(super) struct Online<const C: usize, const B: usize> {
    pub(super) scores: Acc<B>,
    pub(super) output: Acc<C>,
    max: [f32; LOCAL],
    pub(super) next: [f32; LOCAL],
    sum: [f32; LOCAL],
}

#[inline(always)]
pub(super) unsafe fn reduce<const C: usize, const B: usize, const MAX: bool>(
    state: &mut Workgroup<Online<C, B>, THREADS>,
) {
    #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
    for i in 0..LOCAL {
        unsafe {
            state.subgroup(
                #[inline(always)]
                |s| if MAX { s.next[i] } else { s.sum[i] },
                #[inline(always)]
                |v| {
                    v.fold_shuffle_xor::<LANES>(
                        SubgroupValue::full_mask(),
                        LANES / 2,
                        |n| n / 2,
                        #[inline(always)]
                        |x, y| if MAX { x.max(y) } else { x + y },
                    )
                },
                #[inline(always)]
                |s, x| if MAX { s.next[i] = x } else { s.sum[i] = x },
            );
        }
    }
}

#[inline(always)]
pub(super) unsafe fn softmax<T, const N: usize, const C: usize, const B: usize>(
    a: &Attention<T, impl Copy>,
    tile: Tile,
    panel: u32,
    state: &mut Workgroup<Online<C, B>, THREADS>,
    p: Option<Shared>,
) {
    let scale = a.scale * core::f32::consts::LOG2_E;
    // Both edges of the visible interval move right with the query. If the
    // last row sees the first key and the first row sees the last key, no
    // live row needs a mask. Padded query rows never contribute to a peer.
    if !tile.visible(a, tile.count - 1, panel) || !tile.visible(a, 0, panel + (N - 1) as u32) {
        state.phase_linear(
            #[inline(always)]
            |item, s| {
                cells(
                    item,
                    N,
                    &mut s.scores,
                    #[inline(always)]
                    |row, col, _, x| {
                        if !tile.visible(a, row, panel + col) {
                            *x = f32::NEG_INFINITY;
                        }
                    },
                );
            },
        );
    }
    state.phase_linear(
        #[inline(always)]
        |item, s| {
            s.next = s.max;
            cells(
                item,
                N,
                &mut s.scores,
                #[inline(always)]
                |_, _, i, x| {
                    s.next[local(i)] = s.next[local(i)].max(*x);
                },
            );
        },
    );
    unsafe {
        reduce::<C, B, true>(state);
    }
    state.phase_linear(
        #[inline(always)]
        |item, s| {
            let mut factor = [0.; LOCAL];
            let mut origin = [0.; LOCAL];
            #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
            for i in 0..LOCAL {
                let max = if s.next[i] == f32::NEG_INFINITY { 0. } else { s.next[i] };
                factor[i] = exp2((s.max[i] - max) * scale);
                origin[i] = max * scale;
            }
            s.max = s.next;
            cells(
                item,
                C * 16,
                &mut s.output,
                #[inline(always)]
                |_, _, i, x| *x *= factor[local(i)],
            );
            let mut first = [true; LOCAL];
            let mut low = BF16::from_bits(0);
            cells(
                item,
                N,
                &mut s.scores,
                #[inline(always)]
                |r, c, i, x| {
                    let j = local(i);
                    // UNFUSE_FMA: round the product before subtracting the maximum.
                    let prob = exp2(*x * scale - origin[j]);
                    s.sum[j] = if first[j] {
                        FusedMulAdd::mul_add(s.sum[j], factor[j], prob)
                    } else {
                        s.sum[j] + prob
                    };
                    first[j] = false;
                    // FP8 must fold in the per-key V scale and fit a new
                    // row scale *after* the unrounded denominator update.
                    let Some(p) = p else {
                        *x = prob;
                        return;
                    };
                    let value = BF16::from_f32(prob);
                    if !cfg!(clumsy_cuda_cap = "mma_m16n8k16_bf16_f32") {
                        unsafe { p.set(BF16Step::A_LAYOUT.index::<N>(r as usize * N + c as usize), value) };
                    } else if i.is_multiple_of(2) {
                        low = value;
                    } else {
                        // CUDA MMA visits aligned pairs. Xor8 repeats every eight rows
                        // and 64 columns: keep eight lane bases, not a pointer per cell.
                        let (row, col) = (r as usize, c as usize - 1);
                        let base = BF16Step::A_LAYOUT.index::<N>((row & !8) * N + col % 64);
                        let offset = (row & 8) * N + col / 64 * 64;
                        let pair = clumsy_compute::BF16x2::from_lanes([low, value]);
                        unsafe { p.offset_elements(base + offset).store_aligned(pair) };
                    }
                    *x = 0.;
                },
            );
        },
    );
}

#[inline(always)]
pub(super) unsafe fn online<T, S, O: MemoryValue, const D: usize, const N: usize, const C: usize, const B: usize>(
    args: &Forward<T, S, O>,
    round: bool,
    mut panels: impl FnMut(Tile, usize, u32, u32, &mut Workgroup<Online<C, B>, THREADS>),
) where
    BF16: CastImpl<O>,
    f32: CastImpl<O>,
{
    let a = &args.input;
    unsafe {
        args.traverse::<ROWS, D, N>(
            #[inline(always)]
            |tile, split, channel, lo, hi| {
                let mut state = Workgroup::<_, THREADS>::new(Online::<C, B> {
                    scores: [[[0.; 8]; B]],
                    output: [[[0.; 8]; C]],
                    max: [f32::NEG_INFINITY; LOCAL],
                    next: [0.; LOCAL],
                    sum: [0.; LOCAL],
                });
                panels(tile, channel, lo, hi, &mut state);
                reduce::<C, B, false>(&mut state);
                state.phase_linear(
                    #[inline(always)]
                    |item, s| {
                        cells(
                            item,
                            D,
                            &mut s.output,
                            #[inline(always)]
                            |r, c, i, x| {
                                let col = channel + c as usize;
                                if r < tile.count && col < a.dim as usize {
                                    let row = split * a.tokens as usize * a.heads as usize + tile.output(r, a.heads);
                                    let index = row * a.dim as usize + col;
                                    let sum = s.sum[local(i)];
                                    let empty = sum == 0. || sum.is_nan();
                                    let value = *x * if empty { 1. } else { 1. / sum };
                                    if args.splits == 1 {
                                        args.output.set(
                                            index,
                                            if round {
                                                BF16::from_f32(value).conv::<O>()
                                            } else {
                                                value.conv::<O>()
                                            },
                                        );
                                    } else {
                                        args.partial.set(index, value);
                                    }
                                    if col == 0 && !args.lse.as_ptr().is_null() {
                                        let marker = if args.splits == 1 {
                                            f32::INFINITY
                                        } else {
                                            f32::NEG_INFINITY
                                        };
                                        args.lse.set(
                                            row,
                                            if empty {
                                                marker
                                            } else {
                                                FusedMulAdd::mul_add(s.max[local(i)], a.scale, log(sum))
                                            },
                                        );
                                    }
                                }
                            },
                        );
                    },
                );
            },
        );
    }
}

#[inline(always)]
unsafe fn run<
    T: MemoryValue + CastImpl<BF16>,
    S: Source,
    const D: usize,
    const N: usize,
    const OUT: usize,
    const STRIP: usize,
    const C: usize,
    const B: usize,
>(
    args: Forward<T, S>,
    q: Shared,
) where
    BF16: CastImpl<T>,
    f32: CastImpl<T>,
{
    let a = &args.input;
    let kv = q.offset_elements(ROWS * D);
    const { assert!(ROWS * D + N * D + ROWS * N == SIZE) };
    const { assert!(OUT.is_multiple_of(D)) };
    let p = kv.offset_elements(N * D);
    let chunks = (a.dim as usize).div_ceil(D);
    unsafe {
        // Both codebooks are invariant through the entire split traversal.
        let tables = q.offset_elements(SIZE).cast::<f32>();
        let key = (a.key.prepare(tables), a.key_strides);
        let value = (a.value.prepare(tables.offset_elements(S::TABLE)), a.value_strides);
        if S::TABLE != 0 {
            shared_barrier();
        }
        online::<_, _, _, OUT, N, C, B>(
            &args,
            S::ROUND,
            #[inline(always)]
            |tile, channel, lo, hi, state| {
                let copy_q = |d| {
                    stage::<_, THREADS, ROWS, D, false>(
                        a.query,
                        a.query_strides,
                        a.heads,
                        a.dim,
                        d,
                        q,
                        Dot::A_LAYOUT,
                        #[inline(always)]
                        |r| (r < tile.count).then(|| tile.query(r)),
                    )
                };
                if chunks == 1 && lo < hi {
                    copy_q(0);
                }
                for b in lo..hi {
                    let block = if a.masked != 0 && a.causal == 0 {
                        b
                    } else {
                        hi - 1 - (b - lo)
                    };
                    let panel = block * N as u32;
                    for chunk in 0..chunks {
                        if chunks != 1 {
                            copy_q(chunk * D);
                        }
                        stage_kv::<_, THREADS, N, D, true>(a, tile, panel, chunk * D, kv, key);
                        CpAsync::wait_all();
                        shared_barrier();
                        state.phase_linear(
                            #[inline(always)]
                            |item, s| product::<Dot, D, N, B>(item, q, kv, &mut s.scores),
                        );
                        shared_barrier();
                    }
                    // Overlap the first copy with softmax, except when several
                    // decoded packets would compete with live scores for registers.
                    let copy_v = |start| stage_kv::<_, THREADS, N, D, false>(a, tile, panel, start, kv, value);
                    if !S::PIPELINED_DECODE {
                        copy_v(channel);
                    }
                    softmax::<_, N, C, B>(a, tile, panel, state, Some(p));
                    // Reuse P across output strips. Only one strip of V occupies
                    // the shared arena at a time; each has its own accumulators.
                    #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                    for part in 0..OUT / D {
                        let start = channel + part * D;
                        if part != 0 && start >= a.dim as usize {
                            break;
                        }
                        if S::PIPELINED_DECODE || part != 0 {
                            copy_v(start);
                        }
                        CpAsync::wait_all();
                        shared_barrier();
                        state.phase_linear(
                            #[inline(always)]
                            |item, s| {
                                let strips = s.output[0].as_chunks_mut::<STRIP>().0;
                                product::<BF16Step, N, D, STRIP>(item, p, kv, core::array::from_mut(&mut strips[part]));
                            },
                        );
                        shared_barrier();
                    }
                }
            },
        );
    }
}

macro_rules! entry {
    ($name:ident, $ty:ty, $source:ty, $d:literal, $n:literal, $out:literal) => {
        /// # Safety
        /// Supply the selected launch geometry and the mapped inputs and disjoint
        /// writable buffers described by [`Attention`] and [`Forward`].
        #[clumsy_compute::kernel(admit = admit::<$ty,$source,$out>, launch = launch::<$ty,$source,$out>, max_threads = THREADS)]
        pub unsafe fn $name(args: Forward<$ty, $source>) {
            unsafe {
                const CAP: usize = scratch::<$source>();
                LaunchShared::<BF16>::first(CAP).with_scratch::<CAP>(
                    #[inline(always)]
                    |q| run::<$ty, $source, $d, $n, $out, { $d / 16 }, { $out / 16 }, { $n / 16 }>(args, q),
                );
            }
        }
    };
}

macro_rules! entries {
    ($ty:ty, $source:ty, $combine:ident, $small:ident, $wide:ident $(, $double:ident)?) => {
        entry!($small, $ty, $source, 64, 128, 64);
        entry!($wide, $ty, $source, 128, 64, 128);
        $(entry!($double, $ty, $source, 128, 64, 256);)?
        #[cfg(clumsy_host)]
        impl Forward<$ty, $source> {
            pub fn suggested_splits(&self, units: u32) -> u32 {
                self.shape().splits(units,self.shape().keys())
            }
            pub fn entry(&self) -> TypedKernel<Self> { Self::select(self.shape()) }
        }
        #[cfg(clumsy_host)]
        impl Select<$ty> for Forward<$ty, $source> {
            const COMBINE: TypedKernel<Combine<$ty>> = $combine::TYPED;
            fn select(a: ForwardShape) -> TypedKernel<Self> {
                $(
                    // A window can leave very few live splits in grouped decode.
                    // Keep both output strips parallel then, rather than sharing K.
                    let windowed_decode = a.grouped && a.window != 0 && a.window < a.max_len;
                    if a.dim > 128 && !windowed_decode {
                        return $double::TYPED;
                    }
                )?
                if a.keys() == 128 {
                    $small::TYPED
                } else {
                    $wide::TYPED
                }
            }
        }
    };
}
entries!(
    BF16,
    Global<BF16>,
    clumsy_flash_combine_bf16,
    clumsy_flash_bf16_64,
    clumsy_flash_bf16_128
);
entries!(
    f32,
    Global<BF16>,
    clumsy_flash_combine_f32,
    clumsy_flash_f32_64,
    clumsy_flash_f32_128
);
#[cfg(feature = "ggml")]
entries!(
    BF16,
    crate::cache::q8::Blocks,
    clumsy_flash_combine_bf16,
    clumsy_flash_q8_64,
    clumsy_flash_q8_128,
    clumsy_flash_q8_256
);
entries!(
    f32,
    crate::cache::turboquant::Basis,
    clumsy_flash_combine_basis,
    clumsy_flash_basis_64,
    clumsy_flash_basis_128
);
