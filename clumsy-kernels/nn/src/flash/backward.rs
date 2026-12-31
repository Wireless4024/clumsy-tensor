//! Key-panel adjoint and probability reconstruction adapted from FlashAttention-2
//! (flash_bwd_kernel.h, kernel_traits.h, softmax.h, flash_api.cpp), revision
//! 6c4f74fb338e0c3cdb07ac6f5eab5f54fc367c15. Copyright (c) 2024, Tri Dao.
//! BSD-3-Clause; see LICENSE-FLASH-ATTENTION and THIRD_PARTY_NOTICES.md.
use super::*;
use clumsy_compute::memory::{
    AtomicOp,
    Scope,
};
mod convert;
pub use convert::*;
mod dense;
pub use dense::*;
#[cfg(any(clumsy_host, clumsy_cuda_cap = "mma_m16n8k16_bf16_f32"))]
mod resident;
#[cfg(any(clumsy_host, clumsy_cuda_cap = "mma_m16n8k16_bf16_f32"))]
pub use resident::*;

/// Saved BF16 inputs and dense `[tokens, heads, dim]` cotangent. `groups`
/// contains one `[first_tile, past_tile]` pair per sequence, partitioning the
/// saved tiles. Tiles in a group share a table and direct-address origin.
/// `lse` is the final forward statistic (after combining, if split).
///
/// Request any subset with bits 1=Q, 2=K, 4=V. Unrequested destinations may
/// be null. Q and K scratch contain **unscaled** derivatives. Finish each
/// requested result with [`Finalize`], using the attention scale for Q/K,
/// 1 for V. K/V scratch is `[physical_slots, heads, dim]`, not logical keys:
/// page aliases must accumulate before rounding and GQA reduction.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct Backward {
    pub input: Attention,
    pub groups: Global<u32>,
    pub group_count: u32,
    pub grad: Global<BF16>,
    pub lse: Global<f32>,
    pub delta: Global<f32>,
    pub dq: Global<f32, ReadWrite>,
    pub dk: Global<f32, ReadWrite>,
    pub dv: Global<f32, ReadWrite>,
    pub requested: u32,
}

const SIZE: usize = 5 * PANEL;
const RESIDENT_SIZE: usize = 10 * PANEL;

// Above 128 channels, share score reconstruction across two dK/dV strips.
// Twice the workers keep each strip's accumulator at 32 floats per worker.
const WIDE_THREADS: usize = THREADS * 2;
const WIDE_COLS: usize = 2 * ROWS;
const WIDE_STRIPS: usize = 2;

#[clumsy_compute::kernel(plan)]
fn jobs(p: &Backward, keys: u32, channels: u32) -> Result<u64, LaunchError> {
    let a = &p.input;
    a.validate()?;
    if p.group_count > a.tile_count || (p.group_count == 0 && a.tile_count != 0) || !(1..=7).contains(&p.requested) {
        return Err(LaunchError::InvalidWork(
            "invalid attention gradient groups or destinations",
        ));
    }
    (p.group_count as u64 * a.heads as u64)
        .checked_mul(a.max_len.div_ceil(keys) as u64)
        .and_then(|n| n.checked_mul(a.dim.div_ceil(channels) as u64))
        .filter(|&n| n <= usize::MAX as u64)
        .ok_or(LaunchError::ArithmeticOverflow)
}

#[cfg(clumsy_host)]
impl Backward {
    /// Select the 40 KiB schedule for this head width. Separate entries keep
    /// the wide accumulator set out of the narrow kernel's register budget.
    pub fn entry(&self) -> TypedKernel<Self> {
        Self::select(self.input.dim)
    }
    pub fn select(dim: u32) -> TypedKernel<Self> {
        if dim as usize > WIDE_COLS {
            clumsy_flash_backward_256::TYPED
        } else {
            clumsy_flash_backward::TYPED
        }
    }
}

#[clumsy_compute::kernel(plan)]
fn admit(p: &Backward) -> Result<u64, LaunchError> {
    jobs(p, ROWS as u32, ROWS as u32)
}

#[clumsy_compute::kernel(plan)]
fn launch(p: &Backward, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    plan(admit(p)?, SIZE * 2, context)
}

/// Accumulate one physical key panel per group, head and channel slice.
/// # Safety
/// Supply the planned geometry and initialized inputs of [`Backward`] and
/// [`Attention`]. On every invocation, prepare `delta` and clear requested
/// dQ with [`Prepare`], and zero requested dK/dV buffers. The writable buffers
/// must be disjoint from each other and all inputs. Their extents fit usize.
#[clumsy_compute::kernel(admit = admit, launch = launch, max_threads = THREADS)]
pub unsafe fn clumsy_flash_backward(args: Backward) {
    unsafe {
        LaunchShared::<BF16>::first(SIZE).with_scratch::<SIZE>(
            #[inline(always)]
            |base| run::<THREADS, ROWS, ROWS, 4, 4, true, 1>(args, base),
        );
    }
}

#[clumsy_compute::kernel(plan)]
fn admit_wide(p: &Backward) -> Result<u64, LaunchError> {
    jobs(p, ROWS as u32, (WIDE_COLS * WIDE_STRIPS) as u32)
}

#[clumsy_compute::kernel(plan)]
fn launch_wide(p: &Backward, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    wide_plan(admit_wide(p)?, context)
}

#[clumsy_compute::kernel(plan)]
fn wide_plan(jobs: u64, context: &LaunchContext<'_>) -> PlanResult {
    let lanes = context.gpu.lanes()?.get();
    LaunchPlan::subgroups(jobs, WIDE_THREADS as u32 / lanes, jobs, SIZE * 2, context)
}

/// Accumulate up to 256 output channels per key panel in 40 KiB.
/// # Safety
/// Same requirements as [`clumsy_flash_backward`], with this entry's geometry.
#[clumsy_compute::kernel(admit = admit_wide, launch = launch_wide, max_threads = WIDE_THREADS)]
pub unsafe fn clumsy_flash_backward_256(args: Backward) {
    unsafe {
        LaunchShared::<BF16>::first(SIZE).with_scratch::<SIZE>(
            #[inline(always)]
            |base| run::<WIDE_THREADS, ROWS, ROWS, 2, 2, true, WIDE_STRIPS>(args, base),
        );
    }
}

#[derive(Clone, Copy)]
struct Gradients<const B: usize, const S: usize> {
    stats: [(f32, f32); forward::LOCAL],
    score: Acc<B>,
    dp: Acc<B>,
    dk: [Scores; S],
    dv: [Scores; S],
}

impl<const B: usize, const S: usize> Gradients<B, S> {
    #[inline(always)]
    fn zero() -> Self {
        Self {
            stats: [(0., 0.); forward::LOCAL],
            score: [[[0.; 8]; B]],
            dp: [[[0.; 8]; B]],
            dk: [[[[0.; 8]; 4]]; S],
            dv: [[[[0.; 8]; 4]]; S],
        }
    }
}

// Per-query inputs shared by the grouped and single-owner key sweeps.
struct Sweep {
    input: Attention,
    grad: Global<BF16>,
    lse: Global<f32>,
    delta: Global<f32>,
    dq: Global<f32, ReadWrite>,
    requested: u32,
}

// Compact: dO and V give way to Pᵀ and dSᵀ, then Q and K are
// restaged for each requested product. Resident: keep all four inputs
// and read P and dS in either orientation from one copy apiece.
struct Panels {
    q: Shared,
    grad: Shared,
    k: Shared,
    v: Shared,
    prob: Shared,
    dst: Shared,
    ds: Shared,
}

impl Panels {
    #[inline(always)]
    fn new<const COMPACT: bool, const N: usize, const D: usize>(q: Shared) -> Self {
        if COMPACT {
            let k = q.offset_elements(PANEL);
            let prob = k.offset_elements(PANEL);
            let dst = prob.offset_elements(PANEL);
            let ds = dst.offset_elements(PANEL);
            Self {
                q,
                grad: prob,
                k,
                v: dst,
                prob,
                dst,
                ds,
            }
        } else {
            let grad = q.offset_elements(ROWS * D);
            let k = grad.offset_elements(ROWS * D);
            let v = k.offset_elements(N * D);
            let prob = v.offset_elements(N * D);
            let ds = prob.offset_elements(ROWS * N);
            Self {
                q,
                grad,
                k,
                v,
                prob,
                dst: ds,
                ds,
            }
        }
    }
}

#[inline(always)]
unsafe fn query<const W: usize, const D: usize>(
    p: &Sweep,
    tile: Tile,
    channel: usize,
    dst: Shared,
    grad: bool,
    layout: PanelLayout,
) {
    let a = &p.input;
    let (src, strides) = if grad {
        (p.grad, [a.heads as u64 * a.dim as u64, a.dim as u64, 1])
    } else {
        (a.query, a.query_strides)
    };
    unsafe {
        stage::<_, W, ROWS, D, false>(
            src,
            strides,
            a.heads,
            a.dim,
            channel,
            dst,
            layout,
            #[inline(always)]
            |r| (r < tile.count).then(|| tile.query(r)),
        );
    }
}

#[inline(always)]
fn shared_index<const PITCH: usize>(row: u32, col: u32) -> usize {
    let (r, c) = (row as usize, col as usize);
    let layout = BF16Step::A_LAYOUT;
    if matches!(layout, PanelLayout::Xor8) {
        // The swizzle repeats every eight rows and preserves adjacent
        // pairs. Keep lane bases live, not one address for every store.
        let base = layout.index::<PITCH>(r % 8 * PITCH + (c & !1));
        base + r / 8 * (8 * PITCH) + c % 2
    } else {
        layout.index::<PITCH>(r * PITCH + c)
    }
}

#[inline(always)]
unsafe fn adjoint<const COMPACT: bool, const N: usize, const B: usize, const S: usize, const MASK: bool>(
    p: &Sweep,
    tile: Tile,
    panel: u32,
    s: &Panels,
    item: u32,
    g: &mut Gradients<B, S>,
) {
    let a = &p.input;
    let scale = (a.scale as f64 * core::f64::consts::LOG2_E) as f32;
    let (row_base, col_base) = origin::<B>(item, N);
    #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
    for j in 0..B {
        #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
        for i in 0..8 {
            let (r, c) = BF16Step::cell(item % 32, i);
            let row = row_base + r;
            let col = col_base + j as u32 * 16 + c;
            let mut prob = BF16::from_bits(0);
            let mut diff = prob;
            if !MASK || tile.visible(a, row, panel + col) {
                let (lse, delta) = g.stats[forward::local(i)];
                let value = exp2(g.score[0][j][i] * scale - lse * core::f32::consts::LOG2_E);
                prob = BF16::from_f32(value);
                let mass = if a.masked != 0 { prob.to_f32() } else { value };
                diff = BF16::from_f32(mass * (g.dp[0][j][i] - delta));
            }
            g.score[0][j][i] = 0.;
            g.dp[0][j][i] = 0.;
            unsafe {
                if COMPACT {
                    let transposed = shared_index::<ROWS>(col, row);
                    if p.requested & 4 != 0 {
                        s.prob.set(transposed, prob);
                    }
                    if p.requested & 2 != 0 {
                        s.dst.set(transposed, diff);
                    }
                    if p.requested & 1 != 0 {
                        s.ds.set(shared_index::<N>(row, col), diff);
                    }
                } else {
                    let at = shared_index::<N>(row, col);
                    if p.requested & 4 != 0 {
                        s.prob.set(at, prob);
                    }
                    if p.requested & 3 != 0 {
                        s.ds.set(at, diff);
                    }
                }
            }
        }
    }
}

#[inline(always)]
pub(super) unsafe fn add(buffer: Global<f32, ReadWrite>, index: usize, value: f32) {
    unsafe {
        buffer.offset_elements(index).atomic_rmw(
            AtomicOp::Add,
            value,
            core::sync::atomic::Ordering::Relaxed,
            Scope::Device,
        );
    }
}

#[inline(always)]
unsafe fn scores<const COMPACT: bool, const N: usize, const D: usize, const B: usize>(
    item: u32,
    query: Shared,
    keys: Shared,
    acc: &mut Acc<B>,
) {
    unsafe {
        #[cfg(any(clumsy_host, clumsy_cuda_cap = "mma_m16n8k16_bf16_f32"))]
        if !COMPACT {
            return resident::transpose_product::<D, N, B, ROWS, false>(item, query, keys, acc);
        }
        product::<Dot, D, N, B>(item, query, keys, acc);
    }
}

#[inline(always)]
unsafe fn key_gradient<const COMPACT: bool, const N: usize, const D: usize>(
    item: u32,
    weights: Shared,
    query: Shared,
    acc: &mut Scores,
) {
    unsafe {
        #[cfg(any(clumsy_host, clumsy_cuda_cap = "mma_m16n8k16_bf16_f32"))]
        if !COMPACT {
            return resident::transpose_product::<ROWS, D, 4, N, true>(item, weights, query, acc);
        }
        product::<BF16Step, ROWS, D, 4>(item, weights, query, acc);
    }
}

// A group can visit disjoint ranges. Never look up pages in a gap, even
// for a zero contribution. Each word covers 64 logical keys.
#[inline(always)]
fn covered(base: u32, lo: u32, hi: u32) -> u64 {
    let start = lo.saturating_sub(base);
    let end = hi.saturating_sub(base).min(64);
    if start < end {
        (u64::MAX >> (64 - (end - start))) << start
    } else {
        0
    }
}

// W workers reconstruct a ROWS × N tile in D-channel chunks. B and C
// count 16-column fragments per warp for scores and dQ respectively.
// S is the number of independent dK/dV accumulator strips per job.
#[inline(always)]
unsafe fn step<
    const W: usize,
    const N: usize,
    const D: usize,
    const B: usize,
    const C: usize,
    const COMPACT: bool,
    const S: usize,
>(
    p: &Sweep,
    s: &Panels,
    state: &mut Workgroup<Gradients<B, S>, W>,
    tile: Tile,
    panel: u32,
    channel: usize,
    reload: bool,
) {
    let width = const {
        let width = if S == 1 { D } else { WIDE_COLS };
        if COMPACT {
            assert!(D == ROWS && N == ROWS);
        } else {
            assert!(S == 1);
            assert!(2 * (N * D + ROWS * (D + N)) == RESIDENT_SIZE);
        }
        assert!(W / 32 * 16 * (B * 16) == ROWS * N);
        assert!(W / 32 * 16 * (C * 16) == ROWS * D);
        assert!(W / 32 * 16 * 64 == N * width);
        width
    };
    let a = &p.input;
    let dim = if COMPACT { a.dim as usize } else { D };
    let chunks = dim.div_ceil(D);
    unsafe {
        // LSE and Prepare's delta are defined for every real row, even
        // on V-only calls. Fetch them ahead of both dot products.
        state.phase_linear(
            #[inline(always)]
            |item, g| {
                let (base, _) = origin::<B>(item, N);
                #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                for j in 0..forward::LOCAL {
                    // The first cell of each local MMA row is 0 or 2.
                    let i = if forward::LOCAL == 2 { 2 * j } else { j };
                    let r = base + BF16Step::cell(item % 32, i).0;
                    g.stats[j] = if r < tile.count {
                        let index = tile.output(r, a.heads);
                        (p.lse.get(index), p.delta.get(index))
                    } else {
                        (0., 0.)
                    };
                }
            },
        );
        for chunk in 0..chunks {
            let copy = |dest, source| {
                if COMPACT {
                    stage_kv::<_, W, N, D, true>(a, tile, panel, chunk * D, dest, source);
                } else if reload {
                    stage_kv::<_, W, N, D, false>(a, tile, panel, 0, dest, source);
                }
            };
            query::<W, D>(p, tile, chunk * D, s.q, false, Dot::A_LAYOUT);
            copy(s.k, (a.key, a.key_strides));
            // Overlap dO/V with QKᵀ. Commit even an empty second
            // group so wait_group<1> always publishes Q and K.
            CpAsync::commit_raw();
            if !COMPACT || p.requested & 3 != 0 {
                query::<W, D>(p, tile, chunk * D, s.grad, true, Dot::A_LAYOUT);
            }
            if p.requested & 3 != 0 {
                copy(s.v, (a.value, a.value_strides));
            }
            CpAsync::commit_raw();
            CpAsync::wait_group::<1>();
            shared_barrier();
            state.phase_linear(
                #[inline(always)]
                |item, g| scores::<COMPACT, N, D, B>(item, s.q, s.k, &mut g.score),
            );
            CpAsync::wait_group::<0>();
            shared_barrier();
            if p.requested & 3 != 0 {
                state.phase_linear(
                    #[inline(always)]
                    |item, g| scores::<COMPACT, N, D, B>(item, s.grad, s.v, &mut g.dp),
                );
                if COMPACT {
                    shared_barrier();
                }
            }
        }
        // Both visibility bounds move right. Unlike forward, padded
        // queries can't be ignored here: they would contribute to dK/V.
        let full = tile.visible(a, ROWS as u32 - 1, panel) && tile.visible(a, 0, panel + (N - 1) as u32);
        state.phase_linear(
            #[inline(always)]
            |item, g| {
                if full {
                    adjoint::<COMPACT, N, B, S, false>(p, tile, panel, s, item, g);
                } else {
                    adjoint::<COMPACT, N, B, S, true>(p, tile, panel, s, item, g);
                }
            },
        );
        if S > 1 {
            // One wide dO or Q operand spans both released Q/K panels.
            #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
            for strip in 0..S {
                let channel = channel + strip * width;
                if strip != 0 && channel >= dim {
                    break;
                }
                let mut update = |grad| {
                    query::<W, WIDE_COLS>(p, tile, channel, s.q, grad, BF16Step::B_LAYOUT);
                    CpAsync::wait_all();
                    shared_barrier();
                    state.phase_linear(
                        #[inline(always)]
                        |item, g| {
                            let (weights, acc) = if grad {
                                (s.prob, &mut g.dv[strip])
                            } else {
                                (s.dst, &mut g.dk[strip])
                            };
                            key_gradient::<COMPACT, N, WIDE_COLS>(item, weights, s.q, acc);
                        },
                    );
                    shared_barrier();
                };
                if p.requested & 4 != 0 {
                    update(true);
                }
                if p.requested & 2 != 0 {
                    update(false);
                }
            }
        } else {
            let (grad, query) = if COMPACT {
                if p.requested & 4 != 0 {
                    query::<W, D>(p, tile, channel, s.q, true, BF16Step::B_LAYOUT);
                }
                if p.requested & 2 != 0 {
                    query::<W, D>(p, tile, channel, s.k, false, BF16Step::B_LAYOUT);
                }
                CpAsync::wait_all();
                (s.q, s.k)
            } else {
                (s.grad, s.q)
            };
            shared_barrier();
            state.phase_linear(
                #[inline(always)]
                |item, g| {
                    if p.requested & 4 != 0 {
                        key_gradient::<COMPACT, N, D>(item, s.prob, grad, &mut g.dv[0]);
                    }
                    if p.requested & 2 != 0 {
                        key_gradient::<COMPACT, N, D>(item, s.dst, query, &mut g.dk[0]);
                    }
                },
            );
            shared_barrier();
        }
        if p.requested & 1 != 0 {
            for strip in 0..width * S / D {
                let channel = channel + strip * D;
                if strip != 0 && channel >= dim {
                    break;
                }
                if COMPACT {
                    stage_kv::<_, W, N, D, false>(a, tile, panel, channel, s.k, (a.key, a.key_strides));
                    CpAsync::wait_all();
                    shared_barrier();
                }
                // Exchange lane ownership through two released BF16
                // panels (Pᵀ/dSᵀ or Q/dO) for consecutive F32 atomics.
                let partial = if COMPACT { s.prob } else { s.q }.cast::<f32>();
                WorkItemDomain::Full(W as u32).for_each_item(
                    #[inline(always)]
                    |item| {
                        let mut dq = [[[0.; 8]; C]];
                        product::<BF16Step, N, D, C>(item, s.ds, s.k, &mut dq);
                        let mut low = 0.;
                        cells(
                            item,
                            D,
                            &mut dq,
                            #[inline(always)]
                            |r, c, i, x| {
                                if !cfg!(clumsy_cuda_cap = "mma_m16n8k16_bf16_f32") {
                                    partial.set(shared_index::<D>(r, c), *x);
                                } else if i.is_multiple_of(2) {
                                    low = *x;
                                } else {
                                    // MMA owns aligned pairs and Xor8 keeps both halves together.
                                    let at = shared_index::<D>(r, c - 1);
                                    partial.offset_elements(at).store_aligned([low, *x]);
                                }
                            },
                        );
                    },
                );
                shared_barrier();
                WorkItemDomain::Full(W as u32).for_each_item(
                    #[inline(always)]
                    |item| {
                        let mut at = item as usize;
                        let col = channel + at % D;
                        let r = item / D as u32;
                        if (COMPACT && col >= dim) || r >= tile.count {
                            return;
                        }
                        let mut out = tile.output(r, a.heads) * dim + col;
                        let stride = (W / D) * a.heads as usize * dim;
                        #[cfg_attr(clumsy_cuda, rustc_unroll(4))]
                        while at < tile.count as usize * D {
                            let x = partial.get(BF16Step::A_LAYOUT.index::<D>(at));
                            add(p.dq, out, x);
                            out += stride;
                            at += W;
                        }
                    },
                );
                shared_barrier();
            }
        }
    }
}

#[inline(always)]
unsafe fn run<
    const W: usize,
    const N: usize,
    const D: usize,
    const B: usize,
    const C: usize,
    const COMPACT: bool,
    const S: usize,
>(
    p: Backward,
    q: Shared,
) {
    let width = if S == 1 { D } else { WIDE_COLS };
    let sweep = Sweep {
        input: p.input,
        grad: p.grad,
        lse: p.lse,
        delta: p.delta,
        dq: p.dq,
        requested: p.requested,
    };
    let a = &p.input;
    let s = Panels::new::<COMPACT, N, D>(q);
    let panels = (a.max_len as usize).div_ceil(N);
    let dim = if COMPACT { a.dim as usize } else { D };
    let slices = dim.div_ceil(width * S);
    let jobs = p.group_count as usize * a.heads as usize * panels * slices;
    let mut job = execution::workgroup_id_x() as usize;
    unsafe {
        while job < jobs {
            let channel = job % slices * width * S;
            let part = job / slices;
            let head = (part % a.heads as usize) as u32;
            let panel = (part / a.heads as usize % panels * N) as u32;
            let group = part / a.heads as usize / panels;
            let [first, end] = p.groups.offset_elements(group * 2).load::<[u32; 2]>();
            let mut state = Workgroup::new(Gradients::zero());
            let mut touched = [0u64; 2];
            let mut loaded = (0, 0);
            for index in (first..end).rev() {
                let tile = a.tile(index as usize, head, false);
                let (start, finish) = tile.range(a);
                let lo = start.max(panel);
                let hi = finish.min(panel.saturating_add(N as u32));
                if lo >= hi {
                    continue;
                }
                touched[0] |= covered(panel, lo, hi);
                if N > 64 {
                    touched[1] |= covered(panel + 64, lo, hi);
                }
                // The K/V origin is common to a group, not necessarily the
                // live keys. Reload on either edge change, zeroing stale rows.
                let reload = loaded != (lo, hi);
                loaded = (lo, hi);
                step::<W, N, D, B, C, COMPACT, S>(&sweep, &s, &mut state, tile, panel, channel, reload);
            }
            if touched != [0, 0] && p.requested & 6 != 0 {
                let tile = a.tile(first as usize, head, false);
                state.phase_linear(
                    #[inline(always)]
                    |item, g| {
                        #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                        for strip in 0..S {
                            let channel = channel + strip * width;
                            let publish = |out, acc: &mut Scores| {
                                cells(
                                    item,
                                    width,
                                    acc,
                                    #[inline(always)]
                                    |r, c, _, x| {
                                        let col = channel + c as usize;
                                        let word = if r < 64 { touched[0] } else { touched[1] };
                                        if word & (1 << (r % 64)) != 0 && (!COMPACT || col < dim) {
                                            let slot = tile.slot(a, panel + r);
                                            add(out, (slot * a.heads as usize + head as usize) * dim + col, *x);
                                        }
                                    },
                                );
                            };
                            if p.requested & 2 != 0 {
                                publish(p.dk, &mut g.dk[strip]);
                            }
                            if p.requested & 4 != 0 {
                                publish(p.dv, &mut g.dv[strip]);
                            }
                        }
                    },
                );
            }
            job += execution::num_workgroups_x() as usize;
        }
    }
}
