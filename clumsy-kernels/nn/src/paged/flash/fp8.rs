//! Scaled FP8 specialization of the shared FlashAttention-2 traversal.
//! Adapted from the same donor as the parent module. Copyright (c) 2024, Tri Dao.
//! BSD-3-Clause; see LICENSE-FLASH-ATTENTION and THIRD_PARTY_NOTICES.md.
//! Raw FP8 operands remain bytes through global/shared transport and MMA loads.
use super::*;
use clumsy_compute::F8E4M3FN as Fp8;
#[cfg(not(clumsy_spirv))]
use clumsy_compute::matrix::Fp8E4M3Engine as E;

/// A single scaled tensor (page_bytes=0), or aligned fixed-header physical pages.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct Source {
    pub bytes: Global<u8>,
    pub page_bytes: u64,
    pub offset: u64,
}
impl Source {
    #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
    fn header(self, page: u32) -> Global<u8> {
        self.bytes.offset_elements(page as usize * self.page_bytes as usize)
    }
    /// Read the selected tensor or page scale.
    ///
    /// # Safety
    /// The header must contain an initialized, aligned `f32` readable on the
    /// executing processor without conflicting access. For paged storage,
    /// `page * page_bytes` must fit `usize` and select a live header. With
    /// `page_bytes == 0`, every row uses the single header at `bytes`.
    #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
    pub unsafe fn scale(self, page: u32) -> f32 {
        unsafe { self.header(page).cast::<f32>().load::<f32>() }
    }
    #[cfg(not(clumsy_spirv))]
    #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
    pub(super) unsafe fn stage(
        self,
        strides: [u64; 3],
        slot: Slot,
        head: u32,
        col: u32,
        dim: u32,
        block_size: u32,
        target: Scratch<u8>,
    ) {
        let row = if self.page_bytes == 0 {
            slot.linear(block_size)
        } else {
            slot.row as usize
        };
        let index = self.offset as usize
            + row * strides[0] as usize
            + head as usize * strides[1] as usize
            + col as usize * strides[2] as usize;
        let source = self.header(slot.page).offset_elements(16 + index);
        unsafe {
            stage_bytes(source, strides[2] as usize, col, dim, target);
        }
    }
}
#[cfg(not(clumsy_spirv))]
#[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
pub(super) unsafe fn stage_bytes(source: Global<u8>, stride: usize, col: u32, dim: u32, target: Scratch<u8>) {
    if stride == 1 && col + 16 <= dim && (source.as_ptr() as usize).is_multiple_of(16) {
        unsafe {
            source.cp_async(&target, 16);
        }
    } else {
        let mut words = [0u32; 4];
        #[cfg_attr(clumsy_cuda, rustc_unroll(full))]
        for i in 0..16 {
            if col + i < dim {
                words[(i / 4) as usize] |= (unsafe { source.get(i as usize * stride) } as u32) << (8 * (i % 4));
            }
        }
        unsafe {
            target.cast::<u32>().store(words);
        }
    }
}
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct Args {
    pub attention: FlashArgs<BF16, Source, Fp8>,
    pub query_scale: Global<f32>,
}

pub const fn columns(dim: usize) -> usize {
    if dim <= 64 {
        128
    } else if dim <= 256 {
        64
    } else {
        32
    }
}
pub const fn shared_bytes(dim: usize, stages: usize) -> usize {
    (tile_rows(dim) + 2 * stages * columns(dim)) * dim
}

#[cfg(not(clumsy_spirv))]
#[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
pub(super) unsafe fn quantize_rows<const NR: usize>(
    values: &mut <E as MatrixEngine>::Acc<NR>,
) -> <E as MatrixEngine>::Rows {
    let mut scale = <E as MatrixEngine>::Rows::splat_row(0.);
    E::fold_rows::<NR>(
        &mut scale,
        values,
        #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
        |a, b| a.max(b.abs()),
    );
    unsafe {
        E::reduce_rows(
            &mut scale,
            #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
            |a, b| a.max(b),
        );
    }
    scale = scale.map_rows(
        #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
        |peak| crate::paged::fp8::scale_from_peak(peak, 1.),
    );
    E::broadcast_rows::<NR>(
        values,
        scale,
        #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
        |p, scale| *p /= scale,
    );
    scale
}

#[cfg(not(clumsy_spirv))]
#[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
unsafe fn run<const D: usize, const NR: usize, const DR: usize, const SW: u32, const STAGES: usize>(
    packet: Args,
    scratch: Scratch<u8>,
) {
    if STAGES == 2 {
        unsafe { bound_tile_work_items::<D>() };
    }
    let args = packet.attention;
    let m = tile_rows(D);
    let n = NR * E::N;
    let row_subgroups = m / E::M;
    const {
        assert!(
            D.is_multiple_of(E::K) && (NR * E::N).is_multiple_of(E::K) && D == DR * E::N * (W * E::M / tile_rows(D))
        );
    }
    let q = scratch;
    let q_layout = Layout::row_major::<Fp8>([m, D]).then(XorSwizzle::<SW, 4, 3>);
    let kv_layout = Layout::row_major::<Fp8>([n, D]).then(XorSwizzle::<SW, 4, 3>);
    let kt_layout = Layout::strided_bytes([D, n], [1, D]).then(XorSwizzle::<SW, 4, 3>);
    let q_copy = TiledCopy::<Fp8, W, 16>::new([m, D]);
    let kv_copy = TiledCopy::<Fp8, W, 16>::new([n, D]);
    let q_scale = unsafe { packet.query_scale.load::<f32>() };
    let mut work = execution::workgroup_id_x() as usize;
    while work < args.work(m as u32) {
        let split = (work % args.splits as usize) as u32;
        let job = work / args.splits as usize;
        let tile = unsafe { args.tile(job, m as u32) };
        let (start, end) = tile.visible_range(args.window, args.causal != 0);
        let (begin, finish) = split_blocks(start, end, n as u32, args.max_len, split, args.splits);
        let mut state = WorkgroupValue::<_, W>::from_fn(
            #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
            |_| Online::<E, DR> {
                output: E::zero::<DR>(),
                max: <E as MatrixEngine>::Rows::splat_row(f32::NEG_INFINITY),
                sum: <E as MatrixEngine>::Rows::splat_row(0.),
            },
        );
        if begin < finish {
            q_copy.for_each(
                #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
                |[row, col]| {
                    let target = q.offset_elements(unsafe { q_layout.map_unchecked([row, col]) });
                    if (row as u32) < tile.rows && (col as u32) < args.dim {
                        let index = tile.query_offset(row as u32, col as u32, args.query_strides);
                        unsafe {
                            stage_bytes(
                                args.query.offset_elements(index).cast::<u8>(),
                                args.query_strides[2] as usize,
                                col as u32,
                                args.dim,
                                target,
                            );
                        }
                    } else {
                        unsafe {
                            target.cast::<u32>().store([0u32; 4]);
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
                    (finish - begin) as usize,
                    #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
                    |step, stage| {
                        let block = finish - 1 - step as u32;
                        for operand in 0..2 {
                            let source = if operand == 0 { args.key } else { args.value };
                            let strides = if operand == 0 {
                                args.key_strides
                            } else {
                                args.value_strides
                            };
                            let destination = scratch.offset_elements((m + (stage * 2 + operand) * n) * D);
                            kv_copy.for_each(
                                #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
                                |[row, col]| {
                                    let position = block * n as u32 + row as u32;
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
                        let k = scratch.offset_elements((m + stage * 2 * n) * D);
                        let v = k.offset_elements(n * D);
                        state.for_each_mut(
                            #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
                            |subgroup, s| {
                                let mut scores = E::zero::<NR>();
                                let mut a =
                                    E::load_a(&q, q_layout, [(subgroup % row_subgroups as u32) as usize * E::M, 0]);
                                let mut b = E::load_b::<NR, true>(&k, kt_layout, [0, 0]);
                                #[cfg_attr(clumsy_cuda, rustc_unroll(full))]
                                for chunk in 0..D / E::K {
                                    let next_a = if chunk + 1 < D / E::K {
                                        E::load_a(
                                            &q,
                                            q_layout,
                                            [(subgroup % row_subgroups as u32) as usize * E::M, (chunk + 1) * E::K],
                                        )
                                    } else {
                                        a
                                    };
                                    let next_b = if chunk + 1 < D / E::K {
                                        E::load_b::<NR, true>(&k, kt_layout, [(chunk + 1) * E::K, 0])
                                    } else {
                                        b
                                    };
                                    E::accumulate::<NR>(&mut scores, a, b);
                                    a = next_a;
                                    b = next_b;
                                }
                                E::for_each_mut::<NR, true>(
                                    &mut scores,
                                    #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
                                    |[row, c], score| {
                                        let row = subgroup % row_subgroups as u32 * E::M as u32 + row as u32;
                                        let position = block * n as u32 + c as u32;
                                        if row >= tile.rows
                                            || position < start
                                            || position >= end
                                            || (args.causal != 0 && position > tile.position(row))
                                            || (args.window != 0
                                                && position < tile.position(row).saturating_sub(args.window - 1))
                                        {
                                            *score = f32::NEG_INFINITY;
                                        } else {
                                            *score *= q_scale * args.key.scale(tile.slot(&args, position).page);
                                        }
                                    },
                                );
                                s.softmax::<NR>(&mut scores, step == 0, args.scale * core::f32::consts::LOG2_E);
                                // The denominator has already consumed unrounded P. Fold each
                                // column's V scale into the next operand, including mixed-page tiles.
                                E::for_each_mut::<NR, true>(
                                    &mut scores,
                                    #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
                                    |[_, c], p| {
                                        let position = block * n as u32 + c as u32;
                                        if position >= start && position < end {
                                            *p *= args.value.scale(tile.slot(&args, position).page);
                                        }
                                    },
                                );
                                let p_scale = quantize_rows::<NR>(&mut scores);
                                let column = (subgroup / row_subgroups as u32) as usize * DR * E::N;
                                let mut contribution = E::zero::<DR>();
                                #[cfg_attr(clumsy_cuda, rustc_unroll(full))]
                                for chunk in 0..n / E::K {
                                    let b = E::load_b::<DR, false>(&v, kv_layout, [chunk * E::K, column]);
                                    E::accumulate::<DR>(&mut contribution, E::narrow::<NR>(&scores, chunk * E::K), b);
                                }
                                E::add_scaled::<DR>(&mut s.output, &contribution, p_scale);
                            },
                        );
                    },
                );
            }
        }
        state.for_each_mut(
            #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
            |subgroup, s| {
                let lse = s.normalize(args.scale, args.splits != 1);
                if subgroup < row_subgroups as u32 && !args.lse.as_ptr().is_null() {
                    E::for_each_row(
                        lse,
                        #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
                        |row, value| {
                            let row = subgroup * E::M as u32 + row as u32;
                            if row < tile.rows {
                                let index = split as usize * args.tokens as usize * args.heads as usize
                                    + tile.row_offset(row, args.heads);
                                unsafe {
                                    args.lse.set(index, value);
                                }
                            }
                        },
                    );
                }
                E::for_each::<DR, true>(
                    &s.output,
                    #[cfg_attr(any(clumsy_cuda, clumsy_hip), inline(always))]
                    |[row, col], value| {
                        let row = subgroup % row_subgroups as u32 * E::M as u32 + row as u32;
                        let col = subgroup / row_subgroups as u32 * (DR * E::N) as u32 + col as u32;
                        if row < tile.rows && col < args.dim {
                            let index = (split as usize * args.tokens as usize * args.heads as usize
                                + tile.row_offset(row, args.heads))
                                * args.dim as usize
                                + col as usize;
                            if args.splits == 1 {
                                unsafe {
                                    args.output.set(index, BF16::from_f32(value));
                                }
                            } else {
                                unsafe {
                                    args.partial.set(index, value);
                                }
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
/// Forward packet admission without reading encoded scales or payloads.
#[cfg(clumsy_host)]
pub fn admit<const D: usize>(args: &Args) -> Result<u64, LaunchError> {
    super::admit::<D, _, _, _>(&args.attention)
}
// A CUDA image exports these entries only for a processor with FP8 matrix
// instructions. Elsewhere every matrix site would carry the software atom, several
// times the code of the instruction, so that image has no FP8 attention.
macro_rules! entries {($(($name:ident,$d:literal,$nr:literal,$dr:literal,$sw:literal)),+)=>{paste::paste! {
    $(#[clumsy_compute::kernel(plan)]
    fn [<$name _plan>](args:&Args,_:&(),context:&LaunchContext<'_>)->PlanResult {plan(admit::<$d>(args)?,context,shared_bytes($d,2))}
    #[clumsy_compute::kernel(launch=[<$name _plan>], admit=admit::<$d>,
                            shader_exclude="tiled attention requires the FP8 matrix engine and launch-owned scratch",
                            cuda_requires=cfg(target_feature="sm_89"))]
    /// # Safety
    /// Valid mapped payload/header regions and four full native subgroups along X; the launch
    /// allocates Q plus two disjoint K/V shared stages. Outputs do not alias inputs.
    /// Metadata satisfies admit; actual tile rows fit the compiled row count.
    pub unsafe fn $name(args:Args) {
        #[cfg(any(clumsy_cuda, clumsy_hip))]
        let scratch = unsafe { LaunchShared::<u8>::first(shared_bytes($d,2)).view() };
        #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
        let mut storage = crate::Aligned(core::mem::MaybeUninit::<[u8; shared_bytes($d,2)]>::uninit());
        #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
        let scratch = storage.0.as_mut_ptr().cast::<u8>();
        unsafe {run::<$d,$nr,$dr,$sw,2>(args, scratch);}
    }
    #[clumsy_compute::kernel(plan)]
    fn [<$name _single_plan>](args:&Args,_:&(),context:&LaunchContext<'_>)->PlanResult {plan(admit::<$d>(args)?,context,shared_bytes($d,1))}
    #[clumsy_compute::kernel(launch=[<$name _single_plan>], admit=admit::<$d>,
                            shader_exclude="tiled attention requires the FP8 matrix engine and launch-owned scratch",
                            cuda_requires=cfg(target_feature="sm_89"))]
    /// # Safety
    /// Same mapped regions and non-aliasing outputs as the two-stage entry; Q
    /// and one K/V stage fit the launch's shared allocation. Four full subgroups launch.
    /// Metadata satisfies admit; actual tile rows fit the compiled row count.
    pub unsafe fn [<$name _single>](args:Args) {
        #[cfg(any(clumsy_cuda, clumsy_hip))]
        let scratch = unsafe { LaunchShared::<u8>::first(shared_bytes($d,1)).view() };
        #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
        let mut storage = crate::Aligned(core::mem::MaybeUninit::<[u8; shared_bytes($d,1)]>::uninit());
        #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
        let scratch = storage.0.as_mut_ptr().cast::<u8>();
        unsafe {run::<$d,$nr,$dr,$sw,1>(args, scratch);}
    })+
    /// Prefer two stages; retain the same traversal with one when memory requires it.
    pub fn entry(dim:usize,shared_limit:usize)->Option<(&'static clumsy_compute::TypedKernel<Args>,usize)> {
        let (double,single)=match dim {$($d=>(&$name::TYPED,&[<$name _single>]::TYPED),)+_=>return None};
        let stages=if shared_bytes(dim,2)<=shared_limit {2}else{1};let bytes=shared_bytes(dim,stages);
        (bytes<=shared_limit).then_some((if stages==2 {double}else{single},bytes))
    }
}};}
entries!(
    (clumsy_fp8_d32, 32, 16, 4, 2),
    (clumsy_fp8_d64, 64, 16, 8, 3),
    (clumsy_fp8_d128, 128, 8, 16, 3),
    (clumsy_fp8_d256, 256, 8, 32, 3),
    (clumsy_fp8_d512, 512, 4, 32, 3)
);
