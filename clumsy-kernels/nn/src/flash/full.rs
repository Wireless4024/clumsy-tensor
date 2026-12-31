//! Full F32 forward. The matrix instructions used with BF16 K/V would
//! narrow the operands. Use register tiles of F32 FMAs for both products.
use super::*;
use clumsy_compute::nn::tile::Fma;

type Full = Forward<f32, Global<f32>>;
type Panel = WorkgroupScratch<f32>;
const M: usize = 32;
const N: usize = 32;
const D: usize = 128;
const LANES: usize = 16;
const R: usize = M * LANES / THREADS;
// A packet of padding shifts the bank of each row's first four floats.
const PITCH: usize = D + 4;
const PROB: usize = N + 4;
const SIZE: usize = (M + N) * PITCH + M * PROB;
type Av = Registers<Fma<f32, 1, LANES, 4>, 1, { D / (LANES * 4) }>;

#[cfg(clumsy_host)]
impl Full {
    pub fn suggested_splits(&self, units: u32) -> u32 {
        self.shape().splits(units, N as u32)
    }

    pub fn entry(&self) -> TypedKernel<Self> {
        clumsy_flash_full_f32::TYPED
    }
}

#[clumsy_compute::kernel(plan)]
fn admit(p: &Full) -> Result<u64, LaunchError> {
    let jobs = p.partitions()?;
    if p.input.dim > D as u32 {
        return Err(LaunchError::InvalidWork(
            "full F32 attention supports heads up to 128 channels",
        ));
    }
    Ok(jobs * p.strips::<M>() as u64)
}

#[clumsy_compute::kernel(plan)]
fn launch(p: &Full, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    plan(admit(p)?, SIZE * size_of::<f32>(), context)
}

/// Fused F32 QK, online softmax and AV. Use [`clumsy_flash_combine_basis`]
/// for split-KV: the BF16-cache F32 combine rounds the result to BF16.
///
/// # Safety
/// Supply the planned geometry, mapped inputs and disjoint output buffers
/// described by [`Attention`] and [`Forward`]. Head widths are 1..=128.
#[clumsy_compute::kernel(admit = admit, launch = launch, max_threads = THREADS)]
pub unsafe fn clumsy_flash_full_f32(args: Full) {
    unsafe {
        LaunchShared::<f32>::first(SIZE).with_scratch::<SIZE>(|q| run(args, q));
    }
}

#[inline(always)]
unsafe fn copy(
    dst: Panel,
    src: Global<f32>,
    strides: [u64; 3],
    dim: u32,
    linear: Option<(usize, u32)>,
    locate: impl Fn(u32) -> Option<(usize, u32)>,
) {
    const { assert!(M == N && (N * D).is_multiple_of(THREADS * 4)) };
    let packed = strides[2] == 1
        && (strides[0] | strides[1] | dim as u64).is_multiple_of(4)
        && (src.as_ptr() as usize).is_multiple_of(16);
    // For a complete linear panel the per-packet address is affine. Keep
    // table lookups and tail predicates out of this copy loop.
    if packed
        && dim as usize == D
        && let Some((slot, head)) = linear
    {
        let base = src.offset_elements(crate::cache::offset(strides, slot, head as usize, 0));
        WorkItemDomain::Full(THREADS as u32).for_each_item(
            #[inline(always)]
            |item| unsafe {
                #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                for i in 0..N * D / (4 * THREADS) {
                    let at = (i * THREADS + item as usize) * 4;
                    let (r, d) = (at / D, at % D);
                    base.offset_elements(r * strides[0] as usize + d)
                        .cp_async(&dst.offset_elements(r * PITCH + d), 4);
                }
            },
        );
        return;
    }
    WorkItemDomain::Full(THREADS as u32).for_each_item(
        #[inline(always)]
        |item| unsafe {
            for i in 0..N * D / (4 * THREADS) {
                let at = (i * THREADS + item as usize) * 4;
                let (r, d) = (at / D, at % D);
                let target = dst.offset_elements(r * PITCH + d);
                if d < dim as usize
                    && let Some((slot, head)) = locate(r as u32)
                {
                    let source = src.offset_elements(crate::cache::offset(strides, slot, head as usize, d));
                    if packed {
                        source.cp_async(&target, 4);
                    } else {
                        for j in 0..4 {
                            target.set(
                                j,
                                if d + j < dim as usize {
                                    source.get(j * strides[2] as usize)
                                } else {
                                    0.
                                },
                            );
                        }
                    }
                } else {
                    target.store_aligned([0f32; 4]);
                }
            }
        },
    );
}

// A team owns R queries. Each lane scores every LANES-th key and then
// accumulates every LANES-th four-channel packet of V for those queries.
#[derive(Clone, Copy)]
struct State {
    output: [<Av as MatrixTile>::Acc; R],
    scores: [[f32; N / LANES]; R],
    max: [f32; R],
    next: [f32; R],
    sum: [f32; R],
}

#[inline(always)]
unsafe fn reduce_rows<const MAX: bool>(state: &mut Workgroup<State, THREADS>) {
    #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
    for r in 0..R {
        unsafe {
            state.subgroup(
                |s| if MAX { s.next[r] } else { s.sum[r] },
                |v| {
                    v.fold_shuffle_xor::<{ LANES as u32 }>(
                        SubgroupValue::full_mask(),
                        LANES as u32 / 2,
                        |n| n / 2,
                        |x, y| if MAX { x.max(y) } else { x + y },
                    )
                },
                |s, x| if MAX { s.next[r] = x } else { s.sum[r] = x },
            );
        }
    }
}

#[inline(always)]
unsafe fn scores(q: Panel, k: Panel, row: usize, lane: usize) -> [[f32; N / LANES]; R] {
    let mut dots = [[0f32; N / LANES]; R];
    unsafe {
        #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(4))]
        for pack in 0..D / 4 {
            let load = |panel: Panel, r| panel.offset_elements(r * PITCH + 4 * pack).load_aligned::<[f32; 4]>();
            let left: [_; R] = core::array::from_fn(|i| load(q, row + i));
            let right: [_; N / LANES] = core::array::from_fn(|i| load(k, lane + i * LANES));
            // Nested zip iterators make the dot accumulators addressable
            // on device. Keep every register coordinate compile-time fixed.
            #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
            for r in 0..R {
                #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                for c in 0..N / LANES {
                    for j in 0..4 {
                        dots[r][c] = FusedMulAdd::mul_add(left[r][j], right[c][j], dots[r][c]);
                    }
                }
            }
        }
    }
    dots
}

#[inline(always)]
unsafe fn run(args: Full, q: Panel) {
    let a = &args.input;
    let kv = q.offset_elements(M * PITCH);
    let p = kv.offset_elements(N * PITCH);
    unsafe {
        args.traverse::<M, D, N>(
            #[inline(always)]
            |tile, split, _, lo, hi| {
                let mut state = Workgroup::<_, THREADS>::new(State {
                    output: [Av::zero(); R],
                    scores: [[0.; N / LANES]; R],
                    max: [f32::NEG_INFINITY; R],
                    next: [0.; R],
                    sum: [0.; R],
                });
                let (start, end) = tile.range(a);
                if lo < hi {
                    copy(q, a.query, a.query_strides, a.dim, None, |r| {
                        (r < tile.count).then(|| tile.query(r))
                    });
                }
                for b in lo..hi {
                    let first = b * N as u32;
                    let last = first + (N as u32 - 1);
                    let whole = tile.visible(a, tile.count - 1, first) && tile.visible(a, 0, last);
                    let linear = (first >= start && last < end && a.block_size.is_multiple_of(N as u32))
                        .then(|| (tile.slot(a, first), tile.kv_head));
                    let locate = |r| {
                        let key = first + r;
                        (start <= key && key < end).then(|| (tile.slot(a, key), tile.kv_head))
                    };
                    copy(kv, a.key, a.key_strides, a.dim, linear, locate);
                    CpAsync::wait_all();
                    shared_barrier();
                    state.phase_linear(
                        #[inline(always)]
                        |item, s| {
                            let (row, lane) = (item as usize / LANES * R, item as usize % LANES);
                            s.scores = scores(q, kv, row, lane);
                            s.next = s.max;
                            #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                            for r in 0..R {
                                for (j, x) in s.scores[r].iter_mut().enumerate() {
                                    *x = if whole
                                        || tile.visible(a, (row + r) as u32, first + (lane + j * LANES) as u32)
                                    {
                                        *x * a.scale
                                    } else {
                                        f32::NEG_INFINITY
                                    };
                                    s.next[r] = s.next[r].max(*x);
                                }
                            }
                        },
                    );
                    // Retire K, then overlap V traffic with the online update.
                    shared_barrier();
                    copy(kv, a.value, a.value_strides, a.dim, linear, locate);
                    reduce_rows::<true>(&mut state);
                    state.phase_linear(
                        #[inline(always)]
                        |item, s| {
                            let (row, lane) = (item as usize / LANES * R, item as usize % LANES);
                            #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                            for r in 0..R {
                                let origin = if s.next[r] == f32::NEG_INFINITY { 0. } else { s.next[r] };
                                let weight = |x| exp2((x - origin) * core::f32::consts::LOG2_E);
                                let factor = weight(s.max[r]);
                                s.max[r] = s.next[r];
                                s.sum[r] *= factor;
                                for packet in &mut s.output[r][0] {
                                    for x in packet {
                                        *x *= factor;
                                    }
                                }
                                #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                                for j in 0..N / LANES {
                                    let w = weight(s.scores[r][j]);
                                    p.set((row + r) * PROB + lane + j * LANES, w);
                                    s.sum[r] += w;
                                }
                            }
                        },
                    );
                    CpAsync::wait_all();
                    shared_barrier();
                    state.phase_linear(
                        #[inline(always)]
                        |item, s| {
                            let row = item as usize / LANES * R;
                            let lane = item % LANES as u32;
                            let mut accumulate = |j, r: usize| {
                                Av::step::<PROB, PITCH>(lane, &mut s.output[r], p, kv, (row + r) * PROB + j, j * PITCH);
                            };
                            if whole {
                                #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                                for j in 0..N {
                                    #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                                    for r in 0..R {
                                        accumulate(j, r);
                                    }
                                }
                            } else {
                                // Zero probability alone would not mask a future NaN in V.
                                for j in 0..N {
                                    #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                                    for r in 0..R {
                                        if tile.visible(a, (row + r) as u32, first + j as u32) {
                                            accumulate(j, r);
                                        }
                                    }
                                }
                            }
                        },
                    );
                    shared_barrier();
                }
                reduce_rows::<false>(&mut state);
                state.phase_linear(
                    #[inline(always)]
                    |item, s| {
                        let lane = item as usize % LANES;
                        // A dynamic final row index also spills the hot AV accumulator.
                        #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                        for r in 0..R {
                            let row = (item as usize / LANES * R + r) as u32;
                            if row < tile.count {
                                let index = split * a.tokens as usize * a.heads as usize + tile.output(row, a.heads);
                                let dst = if args.splits == 1 { args.output } else { args.partial };
                                let empty = s.sum[r] == 0.;
                                let inv = if empty { 0. } else { 1. / s.sum[r] };
                                for (i, packet) in s.output[r][0].iter().enumerate() {
                                    for (j, &x) in packet.iter().enumerate() {
                                        let d = (i * LANES + lane) * 4 + j;
                                        if d < a.dim as usize {
                                            dst.set(index * a.dim as usize + d, x * inv);
                                        }
                                    }
                                }
                                if lane == 0 && !args.lse.as_ptr().is_null() {
                                    let marker = if args.splits == 1 {
                                        f32::INFINITY
                                    } else {
                                        f32::NEG_INFINITY
                                    };
                                    args.lse
                                        .set(index, if empty { marker } else { s.max[r] + log(s.sum[r]) });
                                }
                            }
                        }
                    },
                );
            },
        );
    }
}
