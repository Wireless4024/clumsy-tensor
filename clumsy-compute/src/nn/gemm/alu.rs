//! One storage-generic ALU tile. Arithmetic owns operand/accumulator precision.
//! Plain cooperative loads and workgroup barriers make this independent of native
//! subgroup width. Each of 256 work items owns an 8x4 output fragment.
use super::{
    Dense,
    arithmetic::AluMath,
};
use crate::{
    FloatConstants,
    execution,
    memory::{
        Memory,
        MemoryInfo,
        ReadWrite,
    },
    workgroup::Workgroup,
};

pub mod gemv;
pub mod small;

pub const BM: usize = 64;
pub const BN: usize = 128;
pub const BK: usize = 16;
pub const WORKGROUP_SIZE: usize = 256;
/// K panel for the compiled storage profile. Double-width shader storage uses
/// half the panel to keep the 64x128 tile below the portable 16 KiB shared cap.
pub const fn panel_k<T>() -> usize {
    if cfg!(clumsy_spirv) && core::mem::size_of::<T>() == 8 {
        8
    } else {
        BK
    }
}
// Transpose A while staging, keeping each four-row register group aligned.
// Padding follows storage width; arithmetic/register width is separate.
pub const fn a_stride<T>() -> usize {
    BM + if core::mem::size_of::<T>() < 4 {
        16 / core::mem::size_of::<T>()
    } else {
        4
    }
}
pub const fn shared_elements<T>() -> usize {
    panel_k::<T>() * (a_stride::<T>() + BN)
}

/// Storage-specific transfers for one four-column register fragment.
/// FP64 uses two 16-byte transfers; smaller formats use one complete group.
pub trait TileStorage: crate::memory::MemoryValue {
    /// # Safety
    /// Four initialized consecutive elements, aligned to `min(4*size_of::<Self>(),16)`.
    unsafe fn load_columns<S: Memory<Self>>(rhs: S) -> [Self; 4];
    /// # Safety
    /// Four writable consecutive elements with the same alignment as load_columns.
    unsafe fn store_columns<S: Memory<Self, Access = ReadWrite>>(dst: S, value: [Self; 4]);
}
macro_rules! columns {($($ty:ty=>$word:ty),*)=>{$(
    impl TileStorage for $ty {
        #[inline(always)]
        unsafe fn load_columns<S:Memory<Self>>(rhs:S)->[Self;4] {
            core::mem::transmute::<$word,[Self;4]>(rhs.load::<$word>())
        }
        #[inline(always)]
        unsafe fn store_columns<S:Memory<Self,Access=ReadWrite>>(dst:S,value:[Self;4]) {
            dst.store(core::mem::transmute::<[Self;4],$word>(value));
        }
    }
)*};}
columns!(crate::F16=>u64,crate::BF16=>u64);
columns!(crate::F8E4M3FN=>u32,crate::F8E5M2=>u32);
impl TileStorage for f32 {
    #[inline(always)]
    unsafe fn load_columns<S: Memory<Self>>(rhs: S) -> [Self; 4] {
        rhs.load::<crate::Simd128<Self>>().into_buffer()
    }
    #[inline(always)]
    unsafe fn store_columns<S: Memory<Self, Access = ReadWrite>>(dst: S, value: [Self; 4]) {
        dst.store(crate::Simd128::<Self>::from_buffer(value));
    }
}
impl TileStorage for f64 {
    #[inline(always)]
    unsafe fn load_columns<S: Memory<Self>>(rhs: S) -> [Self; 4] {
        let lo = rhs.load::<crate::Simd128<Self>>().into_buffer();
        let hi = rhs.offset_elements(2).load::<crate::Simd128<Self>>().into_buffer();
        [lo[0], lo[1], hi[0], hi[1]]
    }
    #[inline(always)]
    unsafe fn store_columns<S: Memory<Self, Access = ReadWrite>>(dst: S, value: [Self; 4]) {
        dst.store(crate::Simd128::<Self>::from_buffer([value[0], value[1]]));
        dst.offset_elements(2)
            .store(crate::Simd128::<Self>::from_buffer([value[2], value[3]]));
    }
}

/// Dense operands for this staging layout. Transposing a panel in shared
/// memory is reserved for outputs covering at least one full tile.
pub fn tiled<const BT: bool, T>(args: &impl Dense<T, Dim = u64>) -> bool {
    args.batch_rank() == 0
        && args.m() > 0
        && args.n() > 0
        && args.k() > 0
        && args.lhs_strides() == [args.k(), 1]
        && if BT {
            args.m() >= BM as u64 && args.n() >= BN as u64 && args.rhs_strides() == [1, args.k()]
        } else {
            args.rhs_strides() == [args.n(), 1]
        }
}

#[derive(Clone, Copy)]
struct Accumulators<A: Copy> {
    c00: A,
    c02: A,
    c10: A,
    c12: A,
    c20: A,
    c22: A,
    c30: A,
    c32: A,
    c40: A,
    c42: A,
    c50: A,
    c52: A,
    c60: A,
    c62: A,
    c70: A,
    c72: A,
}

/// # Safety
/// Dense, disjoint initialized inputs/output accepted by `tiled::<BT, _>`; on native
/// targets, 256 convergent work items. Exclusive 16-aligned scratch storage of
/// shared_elements::<M::Storage>() elements on every target.
/// Edges are masked; only actual K terms participate in the arithmetic.
#[inline(always)]
pub unsafe fn run<M: AluMath, S: Memory<M::Storage, Access = ReadWrite>, const BT: bool>(
    args: &impl Dense<M::Storage, Dim = u64>,
    scratch: S,
) where
    M::Storage: TileStorage,
{
    if panel_k::<M::Storage>() == 8 {
        unsafe { run_panel::<M, S, BT, 8>(args, scratch) };
    } else {
        unsafe { run_panel::<M, S, BT, BK>(args, scratch) };
    }
}

// Same contract as run, with PANEL * (a_stride::<Storage>() + BN) scratch
// elements. Kept private to GEMM so CPU checks can exercise the shader panel.
#[inline(always)]
pub(super) unsafe fn run_panel<
    M: AluMath,
    S: Memory<M::Storage, Access = ReadWrite>,
    const BT: bool,
    const PANEL: usize,
>(
    args: &impl Dense<M::Storage, Dim = u64>,
    scratch: S,
) where
    M::Storage: TileStorage,
{
    const {
        assert!(PANEL == 8 || PANEL == 16);
        assert!(PANEL.is_multiple_of(4) && (PANEL * BN).is_multiple_of(WORKGROUP_SIZE * 4));
    }
    let (m, n, k) = (args.m() as usize, args.n() as usize, args.k() as usize);
    // The memory view owns alignment knowledge, including pointerless adapters.
    // A multiple-of-four row width makes each accepted vector fully in bounds.
    let alignment = (4 * core::mem::size_of::<M::Storage>()).min(16);
    let packed_a = k % 4 == 0 && args.lhs().is_aligned_by(alignment);
    let packed_b = (if BT { k } else { n }) % 4 == 0 && args.rhs().is_aligned_by(alignment);
    let a_stride = a_stride::<M::Storage>();
    let b_start = PANEL * a_stride;
    let tiles_n = n.div_ceil(BN);
    let total = m.div_ceil(BM) * tiles_n;
    let mut tile = execution::workgroup_id_x() as usize;
    while tile < total {
        let row = tile / tiles_n * BM;
        let col = tile % tiles_n * BN;
        let mut workgroup = Workgroup::<_, WORKGROUP_SIZE>::new(Accumulators {
            c00: M::zero(),
            c02: M::zero(),
            c10: M::zero(),
            c12: M::zero(),
            c20: M::zero(),
            c22: M::zero(),
            c30: M::zero(),
            c32: M::zero(),
            c40: M::zero(),
            c42: M::zero(),
            c50: M::zero(),
            c52: M::zero(),
            c60: M::zero(),
            c62: M::zero(),
            c70: M::zero(),
            c72: M::zero(),
        });
        let mut panel = 0;
        while panel < k {
            workgroup.phase::<WORKGROUP_SIZE>(
                #[inline(always)]
                |work_item, _| {
                    let local_id = work_item.index as usize;
                    if packed_a {
                        for pos in (local_id * 4..BM * PANEL).step_by(WORKGROUP_SIZE * 4) {
                            let r = row + pos / PANEL;
                            let p = panel + pos % PANEL;
                            let values = if r < m && p < k {
                                M::Storage::load_columns(args.lhs().offset_elements(r * k + p))
                            } else {
                                [M::Storage::ZERO; 4]
                            };
                            #[allow(clippy::needless_range_loop, reason = "explicit vector-to-transposed-tile mapping")]
                            for j in 0..4 {
                                scratch.set((pos % PANEL + j) * a_stride + pos / PANEL, values[j]);
                            }
                        }
                    } else {
                        for pos in (local_id..BM * PANEL).step_by(WORKGROUP_SIZE) {
                            let r = row + pos / PANEL;
                            let p = panel + pos % PANEL;
                            let value = if r < m && p < k {
                                args.lhs().get(r * k + p)
                            } else {
                                M::Storage::ZERO
                            };
                            scratch.set(pos % PANEL * a_stride + pos / PANEL, value);
                        }
                    }
                    if BT && packed_b {
                        // Read four adjacent K values from physical B[N,K].
                        // The register loop always sees the same B[K,N] panel.
                        for chunk in 0..PANEL * BN / (WORKGROUP_SIZE * 4) {
                            let pos = local_id * 4 + chunk * WORKGROUP_SIZE * 4;
                            let p = panel + pos % PANEL;
                            let c = col + pos / PANEL;
                            let values = if c < n && p < k {
                                M::Storage::load_columns(args.rhs().offset_elements(c * k + p))
                            } else {
                                [M::Storage::ZERO; 4]
                            };
                            let base = b_start + pos % PANEL * BN + pos / PANEL;
                            // Constant packet lanes avoid addressable operand arrays.
                            scratch.set(base, values[0]);
                            scratch.set(base + BN, values[1]);
                            scratch.set(base + 2 * BN, values[2]);
                            scratch.set(base + 3 * BN, values[3]);
                        }
                    } else if packed_b {
                        for chunk in 0..PANEL * BN / (WORKGROUP_SIZE * 4) {
                            let pos = local_id * 4 + chunk * WORKGROUP_SIZE * 4;
                            let p = panel + pos / BN;
                            let c = col + pos % BN;
                            let values = if p < k && c < n {
                                M::Storage::load_columns(args.rhs().offset_elements(p * n + c))
                            } else {
                                [M::Storage::ZERO; 4]
                            };
                            M::Storage::store_columns(scratch.offset_elements(b_start + pos), values);
                        }
                    } else {
                        for pos in (local_id..PANEL * BN).step_by(WORKGROUP_SIZE) {
                            let (dk, dc) = if BT {
                                (pos % PANEL, pos / PANEL)
                            } else {
                                (pos / BN, pos % BN)
                            };
                            let p = panel + dk;
                            let c = col + dc;
                            let value = if p < k && c < n {
                                args.rhs().get(if BT { c * k + p } else { p * n + c })
                            } else {
                                M::Storage::ZERO
                            };
                            scratch.set(b_start + dk * BN + dc, value);
                        }
                    }
                },
            );
            crate::workgroup::shared_barrier();
            workgroup.phase::<WORKGROUP_SIZE>(
                #[inline(always)]
                |work_item, state| {
                    let local_r = (work_item.x / 32 * 8) as usize;
                    let local_c = (work_item.x % 32 * 4) as usize;
                    let valid = PANEL.min(k - panel);
                    macro_rules! step {
                        ($p:expr) => {{
                            // Retain the panel range as an optional compiler hint;
                            // scratch access remains covered by the unsafe tile contract.
                            let p = crate::memory::bounded($p, PANEL);
                            let lo = M::Storage::load_columns(scratch.offset_elements(p * a_stride + local_r));
                            let hi = M::Storage::load_columns(scratch.offset_elements(p * a_stride + local_r + 4));
                            let a0 = M::splat(lo[0]);
                            let a1 = M::splat(lo[1]);
                            let a2 = M::splat(lo[2]);
                            let a3 = M::splat(lo[3]);
                            let a4 = M::splat(hi[0]);
                            let a5 = M::splat(hi[1]);
                            let a6 = M::splat(hi[2]);
                            let a7 = M::splat(hi[3]);
                            // Each work item reads four adjacent columns, aligned as one group.
                            // Explicit groups retain wide loads with a launch-sized base.
                            let rhs = scratch.offset_elements(b_start + p * BN + local_c);
                            // Widened FP8 operands use scalar byte decoders; native narrow
                            // loads extract those bytes without separate unpack instructions.
                            let b = if core::mem::size_of::<M::Storage>() == 1 && core::mem::size_of::<M::Operand>() > 4
                            {
                                [rhs.load::<M::Storage>(), rhs.get(1), rhs.get(2), rhs.get(3)]
                            } else {
                                M::Storage::load_columns(rhs)
                            };
                            let b0 = M::pair(b[0], b[1]);
                            let b2 = M::pair(b[2], b[3]);
                            state.c00 = M::madd(a0, b0, state.c00);
                            state.c02 = M::madd(a0, b2, state.c02);
                            state.c10 = M::madd(a1, b0, state.c10);
                            state.c12 = M::madd(a1, b2, state.c12);
                            state.c20 = M::madd(a2, b0, state.c20);
                            state.c22 = M::madd(a2, b2, state.c22);
                            state.c30 = M::madd(a3, b0, state.c30);
                            state.c32 = M::madd(a3, b2, state.c32);
                            state.c40 = M::madd(a4, b0, state.c40);
                            state.c42 = M::madd(a4, b2, state.c42);
                            state.c50 = M::madd(a5, b0, state.c50);
                            state.c52 = M::madd(a5, b2, state.c52);
                            state.c60 = M::madd(a6, b0, state.c60);
                            state.c62 = M::madd(a6, b2, state.c62);
                            state.c70 = M::madd(a7, b0, state.c70);
                            state.c72 = M::madd(a7, b2, state.c72);
                        }};
                    }
                    // Two consecutive terms expose load scheduling without changing K order.
                    for p in 0..valid / 2 {
                        step!(p * 2);
                        step!(p * 2 + 1);
                    }
                    if valid % 2 != 0 {
                        step!(valid - 1);
                    }
                },
            );
            crate::workgroup::shared_barrier();
            panel += PANEL;
        }
        workgroup.phase::<WORKGROUP_SIZE>(
            #[inline(always)]
            |work_item, state| {
                let local_r = (work_item.x / 32 * 8) as usize;
                let local_c = (work_item.x % 32 * 4) as usize;
                macro_rules! store {
                    ($acc:ident,$r:literal,$c:literal) => {{
                        let r = row + local_r + $r;
                        let c = col + local_c + $c;
                        if r < m {
                            let values = M::finish(state.$acc);
                            if c < n {
                                args.output().set(r * n + c, values[0]);
                            }
                            if c + 1 < n {
                                args.output().set(r * n + c + 1, values[1]);
                            }
                        }
                    }};
                }
                store!(c00, 0, 0);
                store!(c02, 0, 2);
                store!(c10, 1, 0);
                store!(c12, 1, 2);
                store!(c20, 2, 0);
                store!(c22, 2, 2);
                store!(c30, 3, 0);
                store!(c32, 3, 2);
                store!(c40, 4, 0);
                store!(c42, 4, 2);
                store!(c50, 5, 0);
                store!(c52, 5, 2);
                store!(c60, 6, 0);
                store!(c62, 6, 2);
                store!(c70, 7, 0);
                store!(c72, 7, 2);
            },
        );
        tile += execution::num_workgroups_x() as usize;
    }
}
