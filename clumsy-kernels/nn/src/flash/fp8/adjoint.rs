//! First-order logical gradients of scaled FP8 attention. Quantizer scales
//! are not differentiable. Probability reconstruction follows FlashAttention-2
//! (Copyright (c) 2024, Tri Dao; BSD-3-Clause, see LICENSE-FLASH-ATTENTION
//! and THIRD_PARTY_NOTICES.md).
use super::*;

/// Save unsplit forward work including its natural-log LSE. `grad` is the
/// contiguous E4M3FN encoding of dO, but `delta` uses the original F32 dO
/// and saved BF16 O (see [`clumsy_flash_prepare_f32`]). Gradients are dense
/// logical values: dQ in query order, dK and dV in physical slot order.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct Adjoint {
    pub saved: Scaled,
    pub grad: Global<Fp8>,
    pub grad_scale: Global<f32>,
    pub delta: Global<f32>,
    pub dq: Global<f32, ReadWrite>,
    pub dk: Global<f32, ReadWrite>,
    pub dv: Global<f32, ReadWrite>,
}

// Fit dS·K-scale per query over 32 keys, and Pᵀ/dSᵀ per key over the
// query tile. The three operands take turns in one shared byte panel.
const N: usize = 32;
const B: usize = N / 16;
const SIZE: usize = 2 * ROWS * D + ROWS * N + (2 * ROWS * N + ROWS + 4 * N) * size_of::<f32>();

#[clumsy_compute::kernel(plan)]
fn admit(p: &Adjoint) -> Result<u64, LaunchError> {
    if p.saved.work.splits != 1 || p.saved.work.lse.as_ptr().is_null() {
        return Err(LaunchError::InvalidWork(
            "FP8 backward requires unsplit saved attention and LSE",
        ));
    }
    p.saved.jobs()
}

#[clumsy_compute::kernel(plan)]
fn launch(p: &Adjoint, _: &(), ctx: &LaunchContext<'_>) -> PlanResult {
    plan(admit(p)?, SIZE, ctx)
}

/// # Safety
/// Provide the selected plan and initialized [`Adjoint`] inputs (immutable
/// through completion), fresh dQ, and zeroed dK/dV covering every physical
/// slot, KV head and channel. All three outputs are disjoint from each other
/// and all inputs. All address arithmetic fits usize.
#[clumsy_compute::kernel(admit=admit,launch=launch,max_threads=THREADS)]
pub unsafe fn clumsy_flash_fp8_backward(p: Adjoint) {
    unsafe {
        LaunchShared::<Fp8>::first(SIZE).with_scratch::<SIZE>(
            #[inline(always)]
            |q| run(p, q),
        );
    }
}

#[derive(Clone, Copy)]
struct State {
    score: Acc<B>,
    dp: Acc<B>,
    dq: Acc<C>,
}

#[inline(always)]
unsafe fn run(p: Adjoint, q: Bytes) {
    let work = &p.saved.work;
    let a = &work.input;
    let kv = q.offset_elements(ROWS * D);
    let operand = kv.offset_elements(ROWS * D);
    let prob = operand.offset_elements(ROWS * N).cast::<f32>();
    let ds = prob.offset_elements(ROWS * N);
    let qs = ds.offset_elements(ROWS * N);
    let ks = qs.offset_elements(ROWS);
    let vs = ks.offset_elements(N);
    let key_scale = vs.offset_elements(N);
    let value_scale = key_scale.offset_elements(N);
    unsafe {
        let query_scale = p.saved.query_scale.get(0);
        let grad_scale = p.grad_scale.get(0);
        work.traverse::<ROWS, D, N>(
            #[inline(always)]
            |tile, _, channel, lo, hi| {
                let mut state = Workgroup::<_, THREADS>::new(State {
                    score: [[[0.; 8]; B]],
                    dp: [[[0.; 8]; B]],
                    dq: [[[0.; 8]; C]],
                });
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
                                |item, s| product::<Step, D, N, B>(item, q, kv, &mut s.score),
                            );
                        },
                    );
                    panel.dots::<N>(
                        Some(p.grad),
                        q,
                        kv,
                        #[inline(always)]
                        || {
                            state.phase_linear(
                                #[inline(always)]
                                |item, s| product::<Step, D, N, B>(item, q, kv, &mut s.dp),
                            );
                        },
                    );
                    state.phase_linear(
                        #[inline(always)]
                        |item, s| {
                            for j in 0..B {
                                for i in 0..8 {
                                    let (r, c) = Step::cell(item % 32, i);
                                    let row = item / 32 * 16 + r;
                                    let col = j as u32 * 16 + c;
                                    let (mass, diff) = if tile.visible(a, row, first + col) {
                                        let at = tile.output(row, a.heads);
                                        let score = s.score[0][j][i] * (query_scale * key_scale.get(col as usize));
                                        let mass = exp2(
                                            score * (a.scale * core::f32::consts::LOG2_E)
                                                - work.lse.get(at) * core::f32::consts::LOG2_E,
                                        );
                                        let dp = s.dp[0][j][i] * (grad_scale * value_scale.get(col as usize));
                                        (mass, (dp - p.delta.get(at)) * (mass * a.scale))
                                    } else {
                                        (0., 0.)
                                    };
                                    s.score[0][j][i] = 0.;
                                    s.dp[0][j][i] = 0.;
                                    prob.set(row as usize * N + col as usize, mass);
                                    ds.set(row as usize * N + col as usize, diff);
                                }
                            }
                        },
                    );
                    shared_barrier();
                    // Each of the 128 producers fits exactly one operand row.
                    let weighted = |r: usize, c: usize| ds.get(r * N + c) * key_scale.get(c);
                    WorkItemDomain::Full(THREADS as u32).for_each_item(
                        #[inline(always)]
                        |item| {
                            let i = item as usize;
                            let mut peak = 0f32;
                            if i < ROWS {
                                for c in 0..N {
                                    peak = peak.max(weighted(i, c).abs());
                                }
                                qs.set(i, scale_from_peak(peak, 1.));
                            } else {
                                let (src, dst) = if i < ROWS + N { (ds, ks) } else { (prob, vs) };
                                let key = (i - ROWS) % N;
                                for r in 0..ROWS {
                                    peak = peak.max(src.get(r * N + key).abs());
                                }
                                dst.set(key, scale_from_peak(peak, 1.));
                            }
                        },
                    );
                    shared_barrier();
                    fill::<ROWS, N>(operand, Step::A_LAYOUT, |r, c| {
                        Fp8::from_f32_saturating(weighted(r, c) / qs.get(r))
                    });
                    panel.kv::<N, false>(kv, false, channel);
                    CpAsync::wait_all();
                    shared_barrier();
                    state.phase_linear(
                        #[inline(always)]
                        |item, s| {
                            let mut dq = [[[0.; 8]; C]];
                            product::<Step, N, D, C>(item, operand, kv, &mut dq);
                            for j in 0..C {
                                for i in 0..8 {
                                    let row = (item / 32 * 16 + Step::cell(item % 32, i).0) as usize;
                                    s.dq[0][j][i] = FusedMulAdd::mul_add(dq[0][j][i], qs.get(row), s.dq[0][j][i]);
                                }
                            }
                        },
                    );
                    shared_barrier();
                    // Two 16×32 fragments cover each 16-key strip. Aliased
                    // pages and grouped queries contribute to the same dK/dV.
                    for value in [false, true] {
                        let (source, scales, factor, target) = if value {
                            (prob, vs, grad_scale, p.dv)
                        } else {
                            (ds, ks, query_scale, p.dk)
                        };
                        fill::<N, ROWS>(operand, Step::A_LAYOUT, |r, c| {
                            Fp8::from_f32_saturating(source.get(c * N + r) / scales.get(r))
                        });
                        panel.query(kv, Step::B_LAYOUT, value.then_some(p.grad), channel);
                        CpAsync::wait_all();
                        shared_barrier();
                        WorkItemDomain::Full(THREADS as u32).for_each_item(
                            #[inline(always)]
                            |item| {
                                let mut grad = [[[0.; 8]; 2]];
                                product::<Step, ROWS, D, 2>(item, operand, kv, &mut grad);
                                cells(
                                    item,
                                    D,
                                    &mut grad,
                                    #[inline(always)]
                                    |r, c, _, x| {
                                        let col = channel + c as usize;
                                        let pos = first + r;
                                        let (start, end) = tile.range(a);
                                        if pos >= start && pos < end && col < a.dim as usize {
                                            let slot = tile.slot(a, pos);
                                            let at = (slot * a.kv_heads as usize + tile.kv_head as usize)
                                                * a.dim as usize
                                                + col;
                                            backward::add(target, at, *x * (scales.get(r as usize) * factor));
                                        }
                                    },
                                );
                            },
                        );
                        shared_barrier();
                    }
                }
                state.phase_linear(
                    #[inline(always)]
                    |item, s| {
                        cells(
                            item,
                            D,
                            &mut s.dq,
                            #[inline(always)]
                            |r, c, _, x| {
                                let col = channel + c as usize;
                                if r < tile.count && col < a.dim as usize {
                                    p.dq.set(tile.output(r, a.heads) * a.dim as usize + col, *x);
                                }
                            },
                        );
                    },
                );
            },
        );
    }
}
