//! Matrix-based first-order adjoint of scaled FP8 FlashAttention. QK, dO V^T,
//! dS K, dS^T Q and P^T dO all use FP8 operands and F32 accumulators. Quantization
//! metadata is stop-gradient; dK/dV collect logical-value gradients by atomic add.
//! Reuses the parent FA2 traversal. Copyright (c) 2024, Tri Dao. BSD-3-Clause;
//! see LICENSE-FLASH-ATTENTION and THIRD_PARTY_NOTICES.md.
use super::fp8::Args as ForwardArgs;
#[cfg(not(clumsy_spirv))]
use super::fp8::{
    quantize_rows,
    stage_bytes,
};
use super::*;
use clumsy_compute::F8E4M3FN as Fp8;
#[cfg(not(clumsy_spirv))]
use clumsy_compute::{
    matrix::Fp8E4M3Engine as E,
    memory::{
        AtomicOp,
        Scope,
    },
    subgroup::SubgroupValue,
};

#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct Args {
    pub forward: ForwardArgs,
    pub grad: Global<Fp8>,
    pub grad_scale: Global<f32>,
    pub delta: Global<f32>,
    pub dq: Global<f32, ReadWrite>,
    pub dk: Global<f32, ReadWrite>,
    pub dv: Global<f32, ReadWrite>,
}
const N: usize = 32;
#[cfg(not(clumsy_spirv))]
const NR: usize = N / E::N;
const fn v_bytes(dim: usize) -> usize {
    let workspace = (10 * tile_rows(dim) + 8) * N;
    let values = N * dim;
    if values > workspace { values } else { workspace }
}
pub const fn shared_bytes(dim: usize, stages: usize) -> usize {
    2 * tile_rows(dim) * dim + stages * (N * dim + v_bytes(dim))
}
#[cfg(not(clumsy_spirv))]
struct State<const DR: usize> {
    scores: <E as MatrixEngine>::Acc<NR>,
    dp: <E as MatrixEngine>::Acc<NR>,
    dq: <E as MatrixEngine>::Acc<DR>,
}

/// Transpose an F32 intermediate into explicitly scaled FP8 matrix rows. The
/// workspace is disjoint from the input and retains one decode scale per key.
#[cfg(not(clumsy_spirv))]
#[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
unsafe fn transpose(source: Scratch<f32>, target: Scratch<u8>, scales: Scratch<f32>, m: u32) {
    let mut subgroups = WorkgroupValue::<_, W>::from_fn(
        #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
        |_| (),
    );
    subgroups.for_each_mut(
        #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
        |subgroup, _| {
            let mut key = subgroup;
            while key < N as u32 {
                let peak = SubgroupValue::<f32>::from_prefix::<32>(
                    #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
                    |lane| {
                        let mut peak = 0f32;
                        let mut row = lane;
                        while row < m {
                            peak = peak.max(unsafe { source.get((row * N as u32 + key) as usize) }.abs());
                            row += 32;
                        }
                        peak
                    },
                );
                let scale = unsafe {
                    peak.fold_shuffle_xor::<32>(
                        SubgroupValue::splat_prefix::<32>(0xffff_ffff),
                        1,
                        #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
                        |offset| if offset < 16 { offset * 2 } else { 0 },
                        #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
                        |a, b| a.max(b),
                    )
                }
                .map(
                    #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
                    |peak| crate::paged::fp8::scale_from_peak(peak, 1.),
                );
                scale.for_each(
                    #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
                    |lane, scale| {
                        if lane == 0 {
                            unsafe {
                                scales.set(key as usize, scale);
                            }
                        }
                        let mut row = lane;
                        while row < m {
                            let value = unsafe { source.get((row * N as u32 + key) as usize) };
                            unsafe {
                                target.set(
                                    (key * m + row) as usize,
                                    Fp8::from_f32_saturating(value / scale).to_bits(),
                                );
                            }
                            row += 32;
                        }
                    },
                );
                key += W as u32;
            }
        },
    );
}
#[cfg(not(clumsy_spirv))]
#[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
unsafe fn run<const D: usize, const DR: usize, const DKR: usize, const SW: u32, const STAGES: usize>(
    packet: Args,
    scratch: Scratch<u8>,
) {
    if STAGES == 2 {
        unsafe { bound_tile_work_items::<D>() };
    }
    let args = packet.forward.attention;
    let m = tile_rows(D);
    let row_subgroups = m / E::M;
    const {
        assert!(D == DR * E::N * (W * E::M / tile_rows(D)) && D == DKR * E::N * 2 && tile_rows(D).is_multiple_of(E::K));
    }
    let q = scratch;
    let grad = q.offset_elements(m * D);
    let q_layout = Layout::row_major::<Fp8>([m, D]).then(XorSwizzle::<SW, 4, 3>);
    let kv_layout = Layout::row_major::<Fp8>([N, D]).then(XorSwizzle::<SW, 4, 3>);
    let kt_layout = Layout::strided_bytes([D, N], [1, D]).then(XorSwizzle::<SW, 4, 3>);
    let transpose_layout = Layout::row_major::<Fp8>([N, m]);
    let q_copy = TiledCopy::<Fp8, W, 16>::new([m, D]);
    let kv_copy = TiledCopy::<Fp8, W, 16>::new([N, D]);
    let q_scale = unsafe { packet.forward.query_scale.load::<f32>() };
    let grad_scale = unsafe { packet.grad_scale.load::<f32>() };
    let mut work = execution::workgroup_id_x() as usize;
    while work < args.work(m as u32) {
        let tile = unsafe { args.tile(work, m as u32) };
        let (start, end) = tile.visible_range(args.window, args.causal != 0);
        let begin = start / N as u32;
        let finish = end.div_ceil(N as u32);
        let mut state = WorkgroupValue::<_, W>::from_fn(
            #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
            |_| State::<DR> {
                scores: E::zero::<NR>(),
                dp: E::zero::<NR>(),
                dq: E::zero::<DR>(),
            },
        );
        q_copy.for_each(
            #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
            |[row, col]| {
                let offset = unsafe { q_layout.map_unchecked([row, col]) };
                let target = q.offset_elements(offset);
                let gradient = grad.offset_elements(offset);
                if (row as u32) < tile.rows && (col as u32) < args.dim {
                    let index = tile.query_offset(row as u32, col as u32, args.query_strides);
                    let gi = (tile.row_offset(row as u32, args.heads)) * args.dim as usize + col;
                    unsafe {
                        stage_bytes(
                            args.query.offset_elements(index).cast::<u8>(),
                            args.query_strides[2] as usize,
                            col as u32,
                            args.dim,
                            target,
                        );
                        stage_bytes(
                            packet.grad.offset_elements(gi).cast::<u8>(),
                            1,
                            col as u32,
                            args.dim,
                            gradient,
                        );
                    }
                } else {
                    unsafe {
                        target.cast::<u32>().store([0u32; 4]);
                        gradient.cast::<u32>().store([0u32; 4]);
                    }
                }
            },
        );
        unsafe {
            CpAsync::wait_all();
            clumsy_compute::workgroup::shared_barrier();
        }
        unsafe {
            CpAsync::staged_shared::<STAGES, false>(
                finish.saturating_sub(begin) as usize,
                #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
                |step, stage| {
                    let block = finish - 1 - step as u32;
                    let k = scratch.offset_elements(2 * m * D + stage * (N * D + v_bytes(D)));
                    let v = k.offset_elements(N * D);
                    for operand in 0..2 {
                        let source = if operand == 0 { args.key } else { args.value };
                        let strides = if operand == 0 {
                            args.key_strides
                        } else {
                            args.value_strides
                        };
                        let destination = if operand == 0 { k } else { v };
                        kv_copy.for_each(
                            #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
                            |[row, col]| {
                                let position = block * N as u32 + row as u32;
                                let target = destination.offset_elements(kv_layout.map_unchecked([row, col]));
                                if position >= start && position < end && (col as u32) < args.dim {
                                    source.stage(
                                        strides,
                                        tile.slot(&args, position),
                                        tile.kv_head,
                                        col as u32,
                                        args.dim,
                                        args.block_size,
                                        target,
                                    );
                                } else {
                                    target.cast::<u32>().store([0u32; 4]);
                                }
                            },
                        );
                    }
                },
                #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
                |step, stage| {
                    let block = finish - 1 - step as u32;
                    let k = scratch.offset_elements(2 * m * D + stage * (N * D + v_bytes(D)));
                    let v = k.offset_elements(N * D);
                    state.for_each_mut(
                        #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
                        |subgroup, s| {
                            s.scores = E::zero::<NR>();
                            s.dp = E::zero::<NR>();
                            for chunk in 0..D / E::K {
                                let origin = [(subgroup % row_subgroups as u32) as usize * E::M, chunk * E::K];
                                E::accumulate::<NR>(
                                    &mut s.scores,
                                    E::load_a(&q, q_layout, origin),
                                    E::load_b::<NR, true>(&k, kt_layout, [chunk * E::K, 0]),
                                );
                                E::accumulate::<NR>(
                                    &mut s.dp,
                                    E::load_a(&grad, q_layout, origin),
                                    E::load_b::<NR, true>(&v, kt_layout, [chunk * E::K, 0]),
                                );
                            }
                        },
                    );
                    // V is dead after dP. Its stage becomes the P/dS transpose workspace
                    // while any other stage retains its prefetched K/V tile.
                    clumsy_compute::workgroup::shared_barrier();
                    let p = v.cast::<f32>();
                    let ds = p.offset_elements(m * N);
                    let pt = v.offset_elements(8 * m * N);
                    let dst = pt.offset_elements(m * N);
                    let ps = v.offset_elements(10 * m * N).cast::<f32>();
                    let dss = ps.offset_elements(N);
                    state.for_each_mut(
                        #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
                        |subgroup, s| {
                            E::for_each_mut::<NR, true>(
                                &mut s.scores,
                                #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
                                |[row, col], score| {
                                    let row = subgroup % row_subgroups as u32 * E::M as u32 + row as u32;
                                    let position = block * N as u32 + col as u32;
                                    let visible = row < tile.rows
                                        && position >= start
                                        && position < end
                                        && (args.causal == 0 || position <= tile.position(row))
                                        && (args.window == 0
                                            || position >= tile.position(row).saturating_sub(args.window - 1));
                                    *score = if visible {
                                        let slot = tile.slot(&args, position);
                                        let index = tile.row_offset(row, args.heads);
                                        let qk = *score * (q_scale * args.key.scale(slot.page));
                                        exp2(
                                            qk * (args.scale * core::f32::consts::LOG2_E)
                                                - args.lse.get(index) * core::f32::consts::LOG2_E,
                                        )
                                    } else {
                                        0.
                                    };
                                    if subgroup < row_subgroups as u32 {
                                        p.set(row as usize * N + col, *score);
                                    }
                                },
                            );
                            E::for_each_mut::<NR, true>(
                                &mut s.dp,
                                #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
                                |[row, col], dp| {
                                    let row = subgroup % row_subgroups as u32 * E::M as u32 + row as u32;
                                    let position = block * N as u32 + col as u32;
                                    *dp = if row < tile.rows && position >= start && position < end {
                                        let index = tile.row_offset(row, args.heads);
                                        *dp * (grad_scale * args.value.scale(tile.slot(&args, position).page))
                                            - packet.delta.get(index)
                                    } else {
                                        0.
                                    };
                                },
                            );
                        },
                    );
                    clumsy_compute::workgroup::shared_barrier();
                    state.for_each_mut(
                        #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
                        |subgroup, s| {
                            E::for_each_mut::<NR, true>(
                                &mut s.dp,
                                #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
                                |[row, col], dp| {
                                    let row = subgroup % row_subgroups as u32 * E::M as u32 + row as u32;
                                    let position = block * N as u32 + col as u32;
                                    *dp *= p.get(row as usize * N + col) * args.scale;
                                    if subgroup < row_subgroups as u32 {
                                        ds.set(row as usize * N + col, *dp);
                                    }
                                    if position >= start && position < end {
                                        *dp *= args.key.scale(tile.slot(&args, position).page);
                                    }
                                },
                            );
                            let scale = quantize_rows::<NR>(&mut s.dp);
                            let column = (subgroup / row_subgroups as u32) as usize * DR * E::N;
                            let mut contribution = E::zero::<DR>();
                            E::accumulate::<DR>(
                                &mut contribution,
                                E::narrow::<NR>(&s.dp, 0),
                                E::load_b::<DR, false>(&k, kv_layout, [0, column]),
                            );
                            E::add_scaled::<DR>(&mut s.dq, &contribution, scale);
                        },
                    );
                    clumsy_compute::workgroup::shared_barrier();
                    transpose(p, pt, ps, m as u32);
                    transpose(ds, dst, dss, m as u32);
                    clumsy_compute::workgroup::shared_barrier();
                    let mut subgroups = WorkgroupValue::<_, W>::from_fn(
                        #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
                        |_| (),
                    );
                    subgroups.for_each_mut(
                        #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
                        |subgroup, _| {
                            let row = (subgroup % 2) as usize * E::M;
                            let column = (subgroup / 2) as usize * DKR * E::N;
                            let mut dk = E::zero::<DKR>();
                            let mut dv = E::zero::<DKR>();
                            for chunk in 0..m / E::K {
                                E::accumulate::<DKR>(
                                    &mut dk,
                                    E::load_a(&dst, transpose_layout, [row, chunk * E::K]),
                                    E::load_b::<DKR, false>(&q, q_layout, [chunk * E::K, column]),
                                );
                                E::accumulate::<DKR>(
                                    &mut dv,
                                    E::load_a(&pt, transpose_layout, [row, chunk * E::K]),
                                    E::load_b::<DKR, false>(&grad, q_layout, [chunk * E::K, column]),
                                );
                            }
                            for operand in 0..2 {
                                let result = if operand == 0 { &dk } else { &dv };
                                let scales = if operand == 0 { dss } else { ps };
                                let factor = if operand == 0 { q_scale } else { grad_scale };
                                let target = if operand == 0 { packet.dk } else { packet.dv };
                                E::for_each::<DKR, true>(
                                    result,
                                    #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
                                    |[r, c], value| {
                                        let key = row + r;
                                        let position = block * N as u32 + key as u32;
                                        let col = column + c;
                                        if position >= start && position < end && (col as u32) < args.dim {
                                            let index = (tile.slot(&args, position).linear(args.block_size)
                                                * args.kv_heads as usize
                                                + tile.kv_head as usize)
                                                * args.dim as usize
                                                + col;
                                            target.offset_elements(index).atomic_rmw(
                                                AtomicOp::Add,
                                                value * (scales.get(key) * factor),
                                                core::sync::atomic::Ordering::Relaxed,
                                                Scope::Device,
                                            );
                                        }
                                    },
                                );
                            }
                        },
                    );
                },
            );
        }
        state.for_each_mut(
            #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
            |subgroup, s| {
                E::for_each::<DR, true>(
                    &s.dq,
                    #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
                    |[row, col], value| {
                        let row = subgroup % row_subgroups as u32 * E::M as u32 + row as u32;
                        let col = subgroup / row_subgroups as u32 * (DR * E::N) as u32 + col as u32;
                        if row < tile.rows && col < args.dim {
                            let index = (tile.row_offset(row, args.heads)) * args.dim as usize + col as usize;
                            unsafe {
                                packet.dq.set(index, value);
                            }
                        }
                    },
                );
            },
        );
        unsafe {
            clumsy_compute::workgroup::shared_barrier();
        }
        work += execution::num_workgroups_x() as usize;
    }
}
/// Adjoint metadata admission; saved forward work must be unsplit. No encoded
/// scales, payloads, LSE or gradients are read by this check.
#[cfg(clumsy_host)]
pub fn admit<const D: usize>(args: &Args) -> Result<u64, LaunchError> {
    if args.forward.attention.splits != 1 {
        return Err(LaunchError::InvalidWork(
            "FP8 attention adjoint requires unsplit forward work",
        ));
    }
    super::admit::<D, _, _, _>(&args.forward.attention)
}
// Exported with the forward entries: see `fp8::entries`.
macro_rules! entries {($(($name:ident,$d:literal,$dr:literal,$dkr:literal,$sw:literal)),+)=>{paste::paste! {
    $(#[clumsy_compute::kernel(plan)]
    fn [<$name _plan>](args:&Args,_:&(),context:&LaunchContext<'_>)->PlanResult {plan(admit::<$d>(args)?,context,shared_bytes($d,2))}
    #[clumsy_compute::kernel(launch=[<$name _plan>], admit=admit::<$d>,
                            shader_exclude="FP8 attention backward requires matrix fragments and device F32 atomic add",
                            cuda_requires=cfg(target_feature="sm_89"))]
    /// # Safety
    /// Immutable saved forward metadata/payloads, dense encoded dO and dense delta.
    /// Forward splits is one, LSE is final, dQ/dK/dV are disjoint and zero initialized;
    /// dK/dV cover physical slots*kv_heads*dim. Launch four complete native subgroups along X.
    /// Metadata satisfies admit; actual tile rows fit the compiled row count.
    pub unsafe fn $name(args:Args) {
        #[cfg(any(clumsy_cuda, clumsy_hip))]
        let scratch = unsafe { LaunchShared::<u8>::first(shared_bytes($d,2)).view() };
        #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
        let mut storage = crate::Aligned(core::mem::MaybeUninit::<[u8; shared_bytes($d,2)]>::uninit());
        #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
        let scratch = storage.0.as_mut_ptr().cast::<u8>();
        unsafe {run::<$d,$dr,$dkr,$sw,2>(args, scratch);}
    }
    #[clumsy_compute::kernel(plan)]
    fn [<$name _single_plan>](args:&Args,_:&(),context:&LaunchContext<'_>)->PlanResult {plan(admit::<$d>(args)?,context,shared_bytes($d,1))}
    #[clumsy_compute::kernel(launch=[<$name _single_plan>], admit=admit::<$d>,
                            shader_exclude="FP8 attention backward requires matrix fragments and device F32 atomic add",
                            cuda_requires=cfg(target_feature="sm_89"))]
    /// # Safety
    /// Same saved payloads, metadata and gradient regions as the two-stage entry.
    /// Four full subgroups and the one-stage shared allocation are required.
    /// Metadata satisfies admit; actual tile rows fit the compiled row count.
    pub unsafe fn [<$name _single>](args:Args) {
        #[cfg(any(clumsy_cuda, clumsy_hip))]
        let scratch = unsafe { LaunchShared::<u8>::first(shared_bytes($d,1)).view() };
        #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
        let mut storage = crate::Aligned(core::mem::MaybeUninit::<[u8; shared_bytes($d,1)]>::uninit());
        #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
        let scratch = storage.0.as_mut_ptr().cast::<u8>();
        unsafe {run::<$d,$dr,$dkr,$sw,1>(args, scratch);}
    })+
    pub fn entry(dim:usize,shared_limit:usize)->Option<(&'static clumsy_compute::TypedKernel<Args>,usize)> {
        let (double,single)=match dim {$($d=>(&$name::TYPED,&[<$name _single>]::TYPED),)+_=>return None};
        let stages=if shared_bytes(dim,2)<=shared_limit {2}else{1};let bytes=shared_bytes(dim,stages);
        (bytes<=shared_limit).then_some((if stages==2 {double}else{single},bytes))
    }
}};}
entries!(
    (clumsy_fp8_backward_d32, 32, 4, 2, 2),
    (clumsy_fp8_backward_d64, 64, 8, 4, 3),
    (clumsy_fp8_backward_d128, 128, 16, 8, 3),
    (clumsy_fp8_backward_d256, 256, 32, 16, 3),
    (clumsy_fp8_backward_d512, 512, 32, 32, 3)
);
