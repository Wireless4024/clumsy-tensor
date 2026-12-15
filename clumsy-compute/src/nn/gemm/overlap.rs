//! Reusable full-FP32 overlap ALU tile and register worker.
use super::{
    Dense,
    fragment::Fragment4,
};
use crate::{
    Simd128,
    execution,
    layout::{
        ByteOffset,
        Layout,
        Mapping,
    },
    memory::{
        AsyncCopyTarget,
        CpAsync,
        Global,
        Memory,
        ReadWrite,
        TiledCopy,
    },
    workgroup::Workgroup,
};
pub type Shape = super::AluGemm<f32, 8, 1, 8, 128, 16, 2>;
const BM: usize = Shape::M;
const BN: usize = Shape::N;
// Keep Shape's full-tile K admission. Two K8 shader stages fit the 16 KiB
// profile; native targets retain their two K16 stages.
const PANEL_K: usize = if cfg!(clumsy_spirv) { 8 } else { Shape::K };
const TPAD: usize = 4;
const STAGES: usize = Shape::STAGES;
pub const AWORDS: usize = PANEL_K * (BM + TPAD) * STAGES;
pub const BWORDS: usize = PANEL_K * BN * STAGES;

/// # Safety
/// The same matrix, alignment and convergent-workgroup contract as `direct::run`.
/// The two-stage worker requires disjoint 16-byte-aligned workgroup shared buffers
/// of BWORDS u32 and AWORDS f32 elements, kept private until all lanes return.
#[inline(always)]
pub unsafe fn run<S: Memory<u32, Access = ReadWrite>, A: Memory<f32, Access = ReadWrite>>(
    args: &impl Dense<f32, Dim = u64>,
    b_stage: S,
    a_transpose: A,
) where
    S::Rebind<u8>: AsyncCopyTarget<Global<u8>>,
    <S::Rebind<u8> as Memory<u8>>::Rebind<u8>: AsyncCopyTarget<Global<u8>>,
{
    unsafe { run_panel::<S, A, PANEL_K>(args, b_stage, a_transpose) };
}

// Same matrix contract as run, with PANEL * BN * STAGES B words and
// PANEL * (BM + TPAD) * STAGES A values. All workers still compute and synchronize;
// only A's four-value producer groups beyond the selected panel are inactive.
#[inline(always)]
pub(super) unsafe fn run_panel<
    S: Memory<u32, Access = ReadWrite>,
    A: Memory<f32, Access = ReadWrite>,
    const PANEL: usize,
>(
    args: &impl Dense<f32, Dim = u64>,
    b_stage: S,
    a_transpose: A,
) where
    S::Rebind<u8>: AsyncCopyTarget<Global<u8>>,
    <S::Rebind<u8> as Memory<u8>>::Rebind<u8>: AsyncCopyTarget<Global<u8>>,
{
    const { assert!(PANEL == 8 || PANEL == Shape::K) };
    let (m, n, k) = (args.m() as usize, args.n() as usize, args.k() as usize);

    let bbytes = b_stage.cast::<u8>();
    let source_a = Global::new(args.lhs().as_ptr());
    let source_b = Global::new(args.rhs().as_ptr()).cast::<u8>();
    let output = unsafe { args.output().read_write() };
    let lb = Layout::row_major::<u8>([PANEL, BN * 4]);
    let copy_b = TiledCopy::<u8, { 256 / crate::subgroup::DEFAULT_LANES }, 16>::new([PANEL, BN * 4]);
    let tiles_n = n / BN;
    let total = m / BM * tiles_n;
    let mut tile = execution::workgroup_id_x() as usize;
    while tile < total {
        // A zero column-tile count makes total zero and this loop inactive.
        let tiles_n = unsafe { core::num::NonZeroUsize::new_unchecked(tiles_n) }.get();
        // The caller supplies a complete, addressable row-major B matrix;
        // its byte extent proves these affine offsets are representable.
        let gb = unsafe { Layout::strided_bytes_unchecked([k, n * 4], [n * 4, 1]) };
        let row = tile / tiles_n * BM;
        let col = tile % tiles_n * BN;
        let mut workgroup = Workgroup::<_, 256>::new((Fragment4::zero(), Fragment4::zero()));
        let panels = k / PANEL;
        // Prefill stage 0. The asynchronous B copy overlaps the initial
        // global A vector load and four transposed shared stores.
        copy_b.copy_async_with_hint(
            super::COPY_PREFETCH,
            &source_b,
            gb.tile([PANEL, BN * 4], [0, col * 4]),
            &bbytes,
            lb,
        );
        unsafe {
            CpAsync::commit_raw();
        }
        Workgroup::<_, 256>::new(()).phase::<256>(
            #[inline(always)]
            |work_item, _| {
                let lane = work_item.x % 32;
                let subgroup = work_item.x / 32;
                let ar = (subgroup * 8 + lane / 4) as usize;
                let pbase = ((lane % 4) * 4) as usize;
                if pbase < PANEL {
                    let initial = source_a
                        .offset_elements((row + ar) * k + pbase)
                        .load::<Simd128<f32>>()
                        .into_buffer();
                    #[allow(clippy::needless_range_loop, reason = "explicit vector-to-transposed-tile mapping")]
                    for j in 0..4 {
                        a_transpose.set((pbase + j) * (BM + TPAD) + ar, initial[j]);
                    }
                }
            },
        );
        unsafe {
            CpAsync::wait_group::<0>();
            clumsy_compute::workgroup::shared_barrier();
        }
        for step in 0..panels {
            let current_slot = step % STAGES;
            let next_step = step + 1;
            let next_slot = next_step % STAGES;
            let has_next = next_step < panels;
            // The next B copy can progress asynchronously while computing
            // this panel. A for that future panel is fetched to registers,
            // rather than stored to shared until after current work.
            if has_next {
                copy_b.copy_async_with_hint(
                    super::COPY_PREFETCH,
                    &source_b,
                    gb.tile([PANEL, BN * 4], [next_step * PANEL, col * 4]),
                    &bbytes,
                    lb.then(ByteOffset(next_slot * PANEL * BN * 4)),
                );
                unsafe {
                    CpAsync::commit_raw();
                }
            }
            workgroup.phase::<256>(
                #[inline(always)]
                |work_item, (acc00, acc10)| {
                    let lane = work_item.x % 32;
                    let subgroup = work_item.x / 32;
                    let local_r = (subgroup * 8) as usize;
                    let local_c = (lane * 4) as usize;
                    let ar = (subgroup * 8 + lane / 4) as usize;
                    let pbase = ((lane % 4) * 4) as usize;
                    let next_a = if has_next && pbase < PANEL {
                        source_a
                            .offset_elements((row + ar) * k + next_step * PANEL + pbase)
                            .load::<Simd128<f32>>()
                            .into_buffer()
                    } else {
                        [0f32; 4]
                    };
                    let apanel = a_transpose.offset_elements(current_slot * PANEL * (BM + TPAD));
                    let bpanel = b_stage.cast::<f32>().offset_elements(current_slot * PANEL * BN);
                    for p in 0..PANEL {
                        let a0 = apanel
                            .offset_elements(p * (BM + TPAD) + local_r)
                            .load::<Simd128<f32>>()
                            .into_buffer();
                        let a1 = apanel
                            .offset_elements(p * (BM + TPAD) + local_r + 4)
                            .load::<Simd128<f32>>()
                            .into_buffer();
                        let b0 = bpanel
                            .offset_elements(p * BN + local_c)
                            .load::<Simd128<f32>>()
                            .into_buffer();
                        acc00.step(a0, b0);
                        acc10.step(a1, b0);
                    }
                    if has_next && pbase < PANEL {
                        let abase = next_slot * PANEL * (BM + TPAD);
                        #[allow(clippy::needless_range_loop, reason = "explicit vector-to-transposed-tile mapping")]
                        for j in 0..4 {
                            a_transpose.set(abase + (pbase + j) * (BM + TPAD) + ar, next_a[j]);
                        }
                    }
                },
            );
            if has_next {
                unsafe {
                    CpAsync::wait_group::<0>();
                }
            }
            // Wait for the whole workgroup to publish the next A panel and for
            // all previous consumers before either scratch slot is reused.
            clumsy_compute::workgroup::shared_barrier();
        }
        workgroup.phase::<256>(
            #[inline(always)]
            |work_item, (acc00, acc10)| {
                let local_r = (work_item.x / 32 * 8) as usize;
                let local_c = (work_item.x % 32 * 4) as usize;
                unsafe {
                    acc00.write_vector(output, n, row + local_r, col + local_c);
                }
                unsafe {
                    acc10.write_vector(output, n, row + local_r + 4, col + local_c);
                }
            },
        );
        tile += execution::num_workgroups_x() as usize;
    }
}
