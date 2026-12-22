//! FlashAttention-2 paged forward, adapted from Dao-AILab/flash-attention
//! c055bdc6444a1a1984082a64b7fd62d6cb42a93d, flash_fwd_kernel.h, softmax.h and mask.h.
//! Softmax arithmetic also follows the pinned 6c4f74fb338e0c3cdb07ac6f5eab5f54fc367c15.
//! Copyright (c) 2024, Tri Dao. BSD-3-Clause; see LICENSE-FLASH-ATTENTION
//! and THIRD_PARTY_NOTICES.md in this package for complete provenance and terms.
//!
//! In the BF16 traversal, Q uses BF16 or is narrowed from F32 while staging; K/V stage as BF16. QK and PV use
//! BF16 matrix operands and F32 accumulators. Probabilities are narrowed in
//! registers, not written to global memory. Split partials are F32. For unsplit
//! output, `Source::ROUND_OUTPUT` selects BF16 rounding before the store;
//! rotated values stay in F32 until the inverse transform rounds them.
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchDecision,
    LaunchError,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::{
    BF16,
    Cast,
    CastImpl,
    FusedMulAdd,
    execution,
    matrix::{
        Bf16Engine,
        MatrixEngine,
    },
    memory::{
        Global,
        Memory,
        MemoryValue,
        ReadWrite,
        TiledCopy,
    },
    ops::{
        Exp,
        Log,
        UnaryOp,
    },
    subgroup::SubgroupValue,
    workgroup::WorkgroupValue,
};
#[cfg(not(clumsy_spirv))]
use clumsy_compute::{
    Simd128,
    VectorElement,
    layout::{
        Layout,
        Mapping,
        XorSwizzle,
    },
    math::{
        exp2_f32_approx as exp2,
        log_f32_approx as log,
    },
    matrix::RowTile,
    memory::{
        CpAsync,
        MemoryInfo,
    },
};

#[cfg(any(clumsy_cuda, clumsy_hip))]
use clumsy_compute::memory::LaunchShared;

/// Nonowning staging view; the CPU caller owns the aligned stack array.
#[cfg(any(clumsy_cuda, clumsy_hip))]
pub type Scratch<T> = clumsy_compute::memory::SharedMemory<T>;
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
pub type Scratch<T> = *mut T;

const W: usize = 4;

/// # Safety
/// The native launch plan runs four full subgroups along X. Expose that
/// bound to the compiler while the D64/D128 tile coordinates and fragments are live.
#[cfg(not(clumsy_spirv))]
#[inline(always)]
unsafe fn bound_tile_work_items<const D: usize>() {
    if D == 64 || D == 128 {
        clumsy_compute::device_assume!(
            execution::local_id_y() == 0
                && execution::local_id_z() == 0
                && execution::local_id_x() < (W * clumsy_compute::subgroup::DEFAULT_LANES) as u32,
            "FA2::local_id"
        );
    }
}

pub const fn tile_rows(dim: usize) -> usize {
    if dim > 256 { 32 } else { 64 }
}

// The shader inventory needs the excluded entry declarations too. Only the
// matrix traversal helpers are native-only; prepare, combine and finalize run on shaders.
pub(super) mod bf16_backward;
#[cfg(not(clumsy_spirv))]
mod layout;
#[cfg(not(clumsy_spirv))]
use layout::{
    SharedTile,
    Transposed,
};
pub mod finalize;
pub mod fp8;
pub mod fp8_backward;
pub mod prepare;

/// Staging for one query or K/V representation. The common FA2 body owns masking, page
/// lookup, shared layout and synchronization; adapters contain no collectives.
pub trait Source: Copy {
    /// Dense attention rounds its final result. Rotated values retain F32 until
    /// their inverse transform performs the final BF16 rounding.
    const ROUND_OUTPUT: bool;
    /// # Safety
    /// The visible slot/head and source parameters are initialized. Destination
    /// is an aligned sixteen-byte shared segment; channel is below dim and
    /// is a multiple of eight BF16 coordinates.
    unsafe fn stage(
        self,
        strides: [u64; 3],
        slot: usize,
        head: u32,
        heads: u32,
        channel: u32,
        dim: u32,
        destination: Scratch<u8>,
    );
}
impl Source for Global<BF16> {
    const ROUND_OUTPUT: bool = true;
    #[inline(always)]
    unsafe fn stage(self, strides: [u64; 3], slot: usize, head: u32, _: u32, col: u32, dim: u32, target: Scratch<u8>) {
        let index =
            slot * strides[0] as usize + head as usize * strides[1] as usize + col as usize * strides[2] as usize;
        let source = self.offset_elements(index).cast::<u8>();
        if dim.is_multiple_of(8) && strides[2] == 1 && (source.as_ptr() as usize).is_multiple_of(16) {
            unsafe {
                source.cp_async(&target, 16);
            }
        } else {
            let mut values = [0u32; 4];
            #[cfg_attr(clumsy_cuda, rustc_unroll(full))]
            for i in 0..8 {
                if col + i < dim {
                    let bits = unsafe { source.cast::<BF16>().get(i as usize * strides[2] as usize) }.to_bits() as u32;
                    values[(i / 2) as usize] |= bits << (16 * (i % 2));
                }
            }
            unsafe {
                target.cast::<u32>().store(values);
            }
        }
    }
}

impl Source for Global<f32> {
    const ROUND_OUTPUT: bool = true;
    #[inline(always)]
    unsafe fn stage(self, strides: [u64; 3], slot: usize, head: u32, _: u32, col: u32, dim: u32, target: Scratch<u8>) {
        let index =
            slot * strides[0] as usize + head as usize * strides[1] as usize + col as usize * strides[2] as usize;
        let source = self.offset_elements(index);
        let mut values = [0u32; 4];
        #[cfg_attr(clumsy_cuda, rustc_unroll(full))]
        for i in 0..8 {
            if col + i < dim {
                let bits = unsafe { source.get(i as usize * strides[2] as usize) }
                    .conv::<BF16>()
                    .to_bits() as u32;
                values[(i / 2) as usize] |= bits << (16 * (i % 2));
            }
        }
        unsafe {
            target.cast::<u32>().store(values);
        }
    }
}

/// Tiles are `[first_token, count, table_offset, first_position, first_key, end_key]`.
/// A tile fits the selected entry's compiled row count, or consecutive heads in grouped
/// decode. K/V have independent pointers and element strides. A zero block size
/// selects dense addressing relative to first_key; otherwise tables map absolute
/// logical positions to physical slots. Only the visible, masked range is read.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct FlashArgs<T = f32, S = Global<BF16>, Q = T> {
    pub query: Global<Q>,
    pub key: S,
    pub value: S,
    pub tables: Global<u32>,
    pub tiles: Global<u32>,
    pub output: Global<T, ReadWrite>,
    pub partial: Global<f32, ReadWrite>,
    /// Natural-log sum of exponentials per `[split, token, head]`; may be null.
    /// An unsplit launch stores final values and a split launch stores the
    /// partials that [`CombineArgs`] merges. A row has no probability mass when
    /// its sum is zero or NaN: no key contributes, or a score is NaN or positive
    /// infinity. Such a row stores negative infinity as a partial and positive
    /// infinity as a final value. A consumer that rebuilds probabilities from
    /// the final value as `exp2(scaled_score - lse)` then gets zero for every
    /// finite score.
    pub lse: Global<f32, ReadWrite>,
    pub query_strides: [u64; 3],
    pub key_strides: [u64; 3],
    pub value_strides: [u64; 3],
    pub tokens: u32,
    pub tile_count: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub dim: u32,
    pub block_size: u32,
    pub max_len: u32,
    pub splits: u32,
    pub grouped: u32,
    /// Natural-log softmax scale: a positive normal F32 whose product with
    /// `LOG2_E` is finite. Masked scores are negative infinity and are
    /// multiplied by it, so the caller rejects any other value before launch.
    pub scale: f32,
    pub causal: u32,
    /// Number of visible positions including the query; zero means unbounded.
    pub window: u32,
}
#[cfg(not(clumsy_spirv))]
impl<T, S, Q> FlashArgs<T, S, Q> {
    #[inline(always)]
    fn work_heads(&self, rows: u32) -> u32 {
        if self.grouped != 0 {
            self.kv_heads * (self.heads / self.kv_heads).div_ceil(rows)
        } else {
            self.heads
        }
    }
    #[inline(always)]
    fn work(&self, rows: u32) -> usize {
        self.tile_count as usize * self.work_heads(rows) as usize * self.splits as usize
    }
    #[inline(always)]
    unsafe fn tile(&self, job: usize, m: u32) -> Tile {
        let heads = self.work_heads(m) as usize;
        let h = (job % heads) as u32;
        let metadata = unsafe { self.tiles.offset_elements(job / heads * 6).load::<[u32; 6]>() };
        let [token, rows, table, position, first_key, end_key] = metadata;
        let group = self.heads / self.kv_heads;
        let grouped = self.grouped != 0;
        let (head, kv_head, rows) = if grouped {
            let tiles = group.div_ceil(m);
            let kv_head = h / tiles;
            let first = h % tiles * m;
            (kv_head * group + first, kv_head, (group - first).min(m))
        } else {
            (h, h / group, rows)
        };
        Tile {
            token,
            rows,
            table: table as usize,
            position,
            head,
            kv_head,
            grouped,
            first_key,
            end_key,
        }
    }
}
/// Metadata admission for an entry compiled with dimension `D`. Runtime head
/// dimensions may be smaller than `D`. Tile-table contents, scale and mapped memory remain
/// unsafe caller obligations; each table tile must fit `tile_rows(D)` rows.
#[cfg(clumsy_host)]
pub fn admit<const D: usize, T, S, Q>(args: &FlashArgs<T, S, Q>) -> Result<u64, LaunchError> {
    admit_rows::<D, _, _, _>(args, tile_rows(D))
}
#[cfg(clumsy_host)]
fn admit_shape<const D: usize, const M: usize, T, S, Q>(args: &FlashArgs<T, S, Q>) -> Result<u64, LaunchError> {
    if M != tile_rows(D) && (args.block_size != 0 || args.grouped != 0 || args.splits != 1) {
        return Err(LaunchError::InvalidWork(
            "dense attention geometry requires an unsplit ungrouped packet",
        ));
    }
    admit_rows::<D, _, _, _>(args, M)
}
#[cfg(clumsy_host)]
fn admit_rows<const D: usize, T, S, Q>(args: &FlashArgs<T, S, Q>, rows: usize) -> Result<u64, LaunchError> {
    if args.dim == 0 || args.dim as usize > D {
        return Err(LaunchError::InvalidWork(
            "attention dimension does not fit the compiled entry",
        ));
    }
    if args.heads == 0 || args.kv_heads == 0 || !args.heads.is_multiple_of(args.kv_heads) || args.splits == 0 {
        return Err(LaunchError::InvalidWork(
            "attention needs complete nonzero head groups and positive splits",
        ));
    }
    let heads = if args.grouped != 0 {
        let group = args.heads / args.kv_heads;
        let tiles = group.div_ceil(tile_rows(args.dim as usize) as u32);
        if tiles != group.div_ceil(rows as u32) {
            return Err(LaunchError::InvalidWork(
                "grouped attention rows do not fit the compiled entry",
            ));
        }
        u64::from(args.kv_heads) * u64::from(tiles)
    } else {
        u64::from(args.heads)
    };
    u64::from(args.tile_count)
        .checked_mul(heads)
        .and_then(|work| work.checked_mul(u64::from(args.splits)))
        .filter(|&work| work <= usize::MAX as u64)
        .ok_or(LaunchError::ArithmeticOverflow)
}
#[clumsy_compute::kernel(plan)]
fn plan(work: u64, context: &LaunchContext<'_>, bytes: usize) -> PlanResult {
    let gpu = context.gpu;
    gpu.lanes()?;
    if work == 0 {
        return Ok(LaunchDecision::Skip);
    }
    LaunchPlan::subgroups(work, W as u32, work, bytes, context)
}

/// Split-KV occupancy heuristic from flash_api.cpp. `slots` budgets two four-subgroup
/// workgroups per compute unit. CPU uses one split.
pub fn num_splits(jobs: usize, slots: usize, n_blocks: usize) -> usize {
    if slots == 0 || jobs as f32 >= 0.8 * slots as f32 {
        return 1;
    }
    let max_splits = 128.min(slots).min(n_blocks);
    let eligible = #[inline(always)]
    |s| s == 1 || n_blocks.div_ceil(s) != n_blocks.div_ceil(s - 1);
    let efficiency = #[inline(always)]
    |s: usize| {
        let rounds = (jobs * s) as f32 / slots as f32;
        rounds / (jobs * s).div_ceil(slots) as f32
    };
    let mut best = 0f32;
    for s in 1..=max_splits {
        if eligible(s) {
            best = best.max(efficiency(s));
        }
    }
    for s in 1..=max_splits {
        if eligible(s) && efficiency(s) >= 0.85 * best {
            return s;
        }
    }
    1
}

#[cfg(not(clumsy_spirv))]
struct Tile {
    token: u32,
    rows: u32,
    position: u32,
    table: usize,
    head: u32,
    kv_head: u32,
    grouped: bool,
    first_key: u32,
    end_key: u32,
}
/// Tile widths are powers of two >= 2. Even the last padded tile ends at
/// most at key `u32::MAX` (inclusive); its exclusive end needn't fit `u32`.
#[cfg(not(clumsy_spirv))]
#[inline(always)]
fn split_blocks(start: u32, end: u32, n: u32, max_len: u32, split: u32, splits: u32) -> (u32, u32) {
    debug_assert!(n >= 2 && n.is_power_of_two() && split < splits);
    let per_split = max_len.div_ceil(n).div_ceil(splits);
    (
        (split * per_split).max(start / n),
        ((split + 1) * per_split).min(end.div_ceil(n)),
    )
}

#[cfg(not(clumsy_spirv))]
#[derive(Clone, Copy)]
struct Slot {
    page: u32,
    row: u32,
}
#[cfg(not(clumsy_spirv))]
impl Slot {
    #[inline(always)]
    fn linear(self, block_size: u32) -> usize {
        self.page as usize * block_size as usize + self.row as usize
    }
}
#[cfg(not(clumsy_spirv))]
impl Tile {
    #[inline(always)]
    fn token(&self, row: u32) -> u32 {
        self.token + if self.grouped { 0 } else { row }
    }
    #[inline(always)]
    fn head(&self, row: u32) -> u32 {
        self.head + if self.grouped { row } else { 0 }
    }
    #[inline(always)]
    fn position(&self, row: u32) -> u32 {
        self.position + if self.grouped { 0 } else { row }
    }
    #[inline(always)]
    fn query_offset(&self, row: u32, col: u32, strides: [u64; 3]) -> usize {
        self.token(row) as usize * strides[0] as usize
            + self.head(row) as usize * strides[1] as usize
            + col as usize * strides[2] as usize
    }
    #[inline(always)]
    fn row_offset(&self, row: u32, heads: u32) -> usize {
        self.token(row) as usize * heads as usize + self.head(row) as usize
    }
    #[inline(always)]
    fn visible_range(&self, window: u32, causal: bool) -> (u32, u32) {
        let start = if window == 0 {
            self.first_key
        } else {
            self.first_key.max(self.position.saturating_sub(window - 1))
        };
        let end = if causal {
            self.end_key.min(self.position(self.rows - 1).saturating_add(1))
        } else {
            self.end_key
        };
        (start, end)
    }
    #[inline(always)]
    unsafe fn slot<T, S, Q>(&self, args: &FlashArgs<T, S, Q>, position: u32) -> Slot {
        if args.block_size == 0 {
            return Slot {
                page: 0,
                row: position - self.first_key,
            };
        }
        let page = unsafe { args.tables.get(self.table + (position / args.block_size) as usize) };
        Slot {
            page,
            row: position % args.block_size,
        }
    }
}

#[cfg(not(clumsy_spirv))]
struct Online<E: MatrixEngine, const DR: usize> {
    output: E::Acc<DR>,
    max: E::Rows,
    sum: E::Rows,
}
#[cfg(not(clumsy_spirv))]
impl<E: MatrixEngine, const DR: usize> Online<E, DR> {
    #[inline(always)]
    fn softmax<const NR: usize>(&mut self, scores: &mut E::Acc<NR>, first: bool, scale: f32) {
        let previous = self.max;
        if first {
            self.max = E::Rows::splat_row(f32::NEG_INFINITY);
        }
        E::fold_rows::<NR>(
            &mut self.max,
            scores,
            #[inline(always)]
            |a, b| a.max(b),
        );
        unsafe {
            E::reduce_rows(
                &mut self.max,
                #[inline(always)]
                |a, b| a.max(b),
            );
        }
        let factor = if !first {
            let factor = previous.zip_rows(
                self.max,
                #[inline(always)]
                |old, max| {
                    let current = if max == f32::NEG_INFINITY { 0.0 } else { max };
                    exp2((old - current) * scale)
                },
            );
            E::broadcast_rows::<DR>(
                &mut self.output,
                factor,
                #[inline(always)]
                |o, f| *o *= f,
            );
            factor
        } else {
            self.sum = E::Rows::splat_row(0.0);
            E::Rows::splat_row(1.0)
        };
        let max = self.max.map_rows(
            #[inline(always)]
            |m| {
                if m == f32::NEG_INFINITY { 0.0 } else { m * scale }
            },
        );
        E::broadcast_rows::<NR>(
            scores,
            max,
            #[inline(always)]
            |s, m| {
                // PyTorch selects the donor's UNFUSE_FMA variant: round the
                // scale product before subtracting the scaled row maximum.
                *s = exp2(*s * scale - m);
            },
        );
        // The donor fuses the old sum's rescale with the first probability,
        // while UNFUSE_FMA applies only to the score-scale subtraction above.
        E::sum_rows_scaled::<NR>(&mut self.sum, scores, factor);
    }
    /// Normalizes the output rows and returns each row's natural-log sum of
    /// exponentials. `partial` selects the marker for a row without
    /// probability mass; see [`FlashArgs::lse`].
    #[inline(always)]
    fn normalize(&mut self, scale: f32, partial: bool) -> E::Rows {
        unsafe {
            E::reduce_rows(
                &mut self.sum,
                #[inline(always)]
                |a, b| a + b,
            );
        }
        // The donor uses ordinary division; approximate division can change
        // the final BF16 rounding even when all preceding operands match.
        let inverse = self.sum.map_rows(
            #[inline(always)]
            |s| {
                if s == 0.0 || s.is_nan() { 1.0 } else { 1f32 / s }
            },
        );
        E::broadcast_rows::<DR>(
            &mut self.output,
            inverse,
            #[inline(always)]
            |o, s| *o *= s,
        );
        let empty = if partial { f32::NEG_INFINITY } else { f32::INFINITY };
        self.max.zip_rows(
            self.sum,
            #[inline(always)]
            |m, s| {
                if s == 0.0 || s.is_nan() {
                    empty
                } else {
                    FusedMulAdd::mul_add(m, scale, log(s))
                }
            },
        )
    }
}

#[cfg(not(clumsy_spirv))]
#[cfg_attr(any(not(feature = "fast-cpu-compile"), clumsy_cuda, clumsy_hip), inline(always))]
#[cfg_attr(all(feature = "fast-cpu-compile", not(any(clumsy_cuda, clumsy_hip))), optimize(none))]
unsafe fn run<
    E: MatrixEngine<Input = BF16>,
    T: MemoryValue + CastImpl<BF16> + VectorElement<16>,
    S: Source,
    const D: usize,
    const M: usize,
    const N: usize,
    const MR: usize,
    const NR: usize,
    const DR: usize,
    const NK: usize,
    const ASCENDING: bool,
>(
    args: FlashArgs<T, S>,
    scratch: Scratch<u8>,
) where
    Global<T>: Source,
    BF16: CastImpl<T>,
    f32: CastImpl<T>,
{
    const {
        let row_subgroups = if M / E::M < W { M / E::M } else { W };
        assert!(
            M == MR * row_subgroups * E::M
                && W.is_multiple_of(row_subgroups)
                && D == DR * E::N * (W / row_subgroups)
                && D.is_multiple_of(E::K)
                && (NR * E::N).is_multiple_of(E::K)
                && NK * E::K == N
                && N == NR * E::N
        );
    }
    unsafe { bound_tile_work_items::<D>() };
    let m = M;
    let row_subgroups = (M / E::M).min(W);
    let n = N;
    let q = scratch;
    let k = scratch.offset_elements(m * D * 2);
    let v = scratch.offset_elements((m + n) * D * 2);
    let q_layout = SharedTile::<M, D>;
    let kv_layout = SharedTile::<N, D>;
    let kt_layout = Transposed(kv_layout);
    let width = if D.is_multiple_of(64) { 64 } else { 32 };
    let q_copy = TiledCopy::<BF16, W, 16>::new([m * (D / width), width]);
    let kv_copy = TiledCopy::<BF16, W, 16>::new([n * (D / width), width]);
    let mut work = execution::workgroup_id_x() as usize;
    #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(never))]
    while work < args.work(m as u32) {
        let split = (work % args.splits as usize) as u32;
        let job = work / args.splits as usize;
        let tile = unsafe { args.tile(job, m as u32) };
        let (start, end) = tile.visible_range(args.window, args.causal != 0);
        let (begin, finish) = split_blocks(start, end, n as u32, args.max_len, split, args.splits);
        let mut state = WorkgroupValue::<_, W>::from_fn(
            #[inline(always)]
            |_| {
                core::array::from_fn::<_, MR, _>(
                    #[inline(always)]
                    |_| Online::<E, DR> {
                        output: E::zero::<DR>(),
                        max: E::Rows::splat_row(f32::NEG_INFINITY),
                        sum: E::Rows::splat_row(0.0),
                    },
                )
            },
        );
        if begin < finish {
            q_copy.for_each(
                #[inline(always)]
                |[r, c]| {
                    let row = r % M;
                    let col = c + r / M * width;
                    let target = q.offset_elements(unsafe { q_layout.map_unchecked([row, col]) });
                    if (row as u32) < tile.rows && (col as u32) < args.dim {
                        unsafe {
                            args.query.stage(
                                args.query_strides,
                                tile.token(row as u32) as usize,
                                tile.head(row as u32),
                                args.heads,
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
            let copy_kv = #[inline(always)]
            |block: u32, source: S, strides: [u64; 3], destination: &Scratch<u8>| {
                kv_copy.for_each(
                    #[inline(always)]
                    |[r, c]| {
                        let row = r % N;
                        let col = c + r / N * width;
                        let position = block * n as u32 + row as u32;
                        let target = destination.offset_elements(unsafe { kv_layout.map_unchecked([row, col]) });
                        if position >= start && position < end && (col as u32) < args.dim {
                            let slot = unsafe { tile.slot(&args, position) };
                            unsafe {
                                source.stage(
                                    strides,
                                    slot.linear(args.block_size),
                                    tile.kv_head,
                                    args.kv_heads,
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
            };
            unsafe {
                copy_kv(
                    if ASCENDING { begin } else { finish - 1 },
                    args.key,
                    args.key_strides,
                    &k,
                );
                CpAsync::commit_raw();
            }
            let mut remaining = finish - begin;
            while remaining > 0 {
                let first = remaining == finish - begin;
                remaining -= 1;
                let block = if ASCENDING {
                    finish - 1 - remaining
                } else {
                    begin + remaining
                };
                unsafe {
                    CpAsync::wait_group::<0>();
                    // Only the staged Q/K/V tiles cross work-item boundaries in
                    // this loop; no global writes need publication here.
                    clumsy_compute::workgroup::shared_barrier();
                }
                unsafe {
                    copy_kv(block, args.value, args.value_strides, &v);
                    CpAsync::commit_raw();
                }
                let masked = args.window != 0
                    || block * (n as u32) < start
                    || block >= end / n as u32
                    || (args.causal != 0 && block * n as u32 + (n as u32 - 1) > tile.position(0));
                let scores = WorkgroupValue::<_, W>::from_fn(
                    #[inline(always)]
                    |subgroup| {
                        let mut scores: [E::Acc<NR>; MR] = core::array::from_fn(
                            #[inline(always)]
                            |_| E::zero::<NR>(),
                        );
                        let load_q = #[inline(always)]
                        |mr: usize, chunk: usize| {
                            let origin = [
                                subgroup as usize % row_subgroups * E::M + mr * row_subgroups * E::M,
                                chunk * E::K,
                            ];
                            if D == 64 {
                                unsafe { E::load_a_packet(&q, q_layout, origin) }
                            } else {
                                unsafe { E::load_a(&q, q_layout, origin) }
                            }
                        };
                        let mut a: [E::A; MR] = core::array::from_fn(
                            #[inline(always)]
                            |mr| load_q(mr, 0),
                        );
                        let load_k = #[inline(always)]
                        |chunk: usize| {
                            let origin = [chunk * E::K, 0];
                            if D == 64 {
                                unsafe { E::load_b_k_packet::<NR>(&k, kt_layout, origin) }
                            } else {
                                unsafe { E::load_b::<NR, true>(&k, kt_layout, origin) }
                            }
                        };
                        let mut b = load_k(0);
                        #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                        for chunk in 0..D / E::K {
                            let next_b = if chunk + 1 < D / E::K { load_k(chunk + 1) } else { b };
                            #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                            for mr in 0..MR {
                                let next_a = if chunk + 1 < D / E::K {
                                    load_q(mr, chunk + 1)
                                } else {
                                    a[mr]
                                };
                                unsafe {
                                    E::accumulate::<NR>(&mut scores[mr], a[mr], b);
                                }
                                a[mr] = next_a;
                            }
                            b = next_b;
                        }
                        if masked {
                            #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                            for (mr, scores) in scores.iter_mut().enumerate() {
                                E::for_each_mut::<NR, true>(
                                    scores,
                                    #[inline(always)]
                                    |[row, c], value| {
                                        let row = (subgroup as usize % row_subgroups * E::M
                                            + mr * row_subgroups * E::M
                                            + row) as u32;
                                        let key = block * n as u32 + c as u32;
                                        if row >= tile.rows
                                            || key < start
                                            || key >= end
                                            || (args.causal != 0 && key > tile.position(row))
                                            || (args.window != 0
                                                && key < tile.position(row).saturating_sub(args.window - 1))
                                        {
                                            *value = f32::NEG_INFINITY;
                                        }
                                    },
                                );
                            }
                        }
                        scores
                    },
                );
                unsafe {
                    CpAsync::wait_group::<0>();
                    clumsy_compute::workgroup::shared_barrier();
                }
                if remaining != 0 {
                    unsafe {
                        copy_kv(
                            if ASCENDING { block + 1 } else { block - 1 },
                            args.key,
                            args.key_strides,
                            &k,
                        );
                        CpAsync::commit_raw();
                    }
                }
                state.zip_mut(
                    scores,
                    #[inline(always)]
                    |subgroup, state, scores| {
                        #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                        for mr in 0..MR {
                            state[mr].softmax::<NR>(&mut scores[mr], first, args.scale * core::f32::consts::LOG2_E);
                        }
                        // P has a separate packed owner; native scheduling may
                        // still overlap its production with the PV contraction.
                        let mut probability = [[unsafe { E::narrow::<NR>(&scores[0], 0) }; NK]; MR];
                        #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                        for mr in 0..MR {
                            #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                            for chunk in 0..NK {
                                probability[mr][chunk] = unsafe { E::narrow::<NR>(&scores[mr], chunk * E::K) };
                            }
                        }
                        let column = (subgroup / row_subgroups as u32) as usize * DR * E::N;
                        let load_v =
                            #[inline(always)]
                            |chunk: usize| unsafe { E::load_b::<DR, false>(&v, kv_layout, [chunk * E::K, column]) };
                        let mut b = load_v(0);
                        #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                        for chunk in 0..NK {
                            let next = if chunk + 1 < NK { load_v(chunk + 1) } else { b };
                            #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                            for mr in 0..MR {
                                unsafe {
                                    E::accumulate::<DR>(&mut state[mr].output, probability[mr][chunk], b);
                                }
                            }
                            b = next;
                        }
                    },
                );
            }
        }
        let rounded = S::ROUND_OUTPUT && (M != tile_rows(D) || args.splits == 1);
        if !rounded {
            // F32 publication can overlap V. BF16 publication only reuses Q,
            // whose last readers completed at the final V wait and barrier.
            unsafe {
                clumsy_compute::workgroup::shared_barrier();
            }
        }
        state.for_each_mut(
            #[inline(always)]
            |subgroup, state| {
                #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                for (mr, s) in state.iter_mut().enumerate() {
                    let lse = s.normalize(args.scale, args.splits != 1);
                    if subgroup < row_subgroups as u32 && !args.lse.as_ptr().is_null() {
                        E::for_each_row(
                            lse,
                            #[inline(always)]
                            |row, value| {
                                let row = (subgroup as usize * E::M + mr * row_subgroups * E::M + row) as u32;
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
                        #[inline(always)]
                        |[row, col], value| {
                            let row =
                                (subgroup as usize % row_subgroups * E::M + mr * row_subgroups * E::M + row) as u32;
                            let col = subgroup / row_subgroups as u32 * (DR * E::N) as u32 + col as u32;
                            let offset = unsafe { q_layout.map_unchecked([row as usize, col as usize]) };
                            // Initialize the padded tile too, so packet reads never
                            // depend on validity of neighboring logical channels.
                            unsafe {
                                if rounded {
                                    scratch
                                        .offset_elements(offset)
                                        .cast::<BF16>()
                                        .store(BF16::from_f32(value));
                                } else {
                                    scratch.offset_elements(2 * offset).cast::<f32>().store(value);
                                }
                            }
                        },
                    );
                }
            },
        );
        unsafe {
            // Only the shared output tile is consumed within this kernel;
            // global output and LSE consumers run after kernel completion.
            clumsy_compute::workgroup::shared_barrier();
            if M != tile_rows(D) || args.splits == 1 {
                copy_output::<T, _, _, _, M, D>(&args, tile, split, scratch, args.output, rounded);
            } else {
                copy_output::<f32, _, _, _, M, D>(&args, tile, split, scratch, args.partial, false);
            }
            clumsy_compute::workgroup::shared_barrier();
        }
        work += execution::num_workgroups_x() as usize;
    }
}

/// Redistribute matrix-owned values into aligned global packets. The complete
/// padded shared tile has been initialized and synchronized by the caller.
#[cfg(not(clumsy_spirv))]
#[inline(always)]
unsafe fn copy_output<T: MemoryValue + VectorElement<16>, U, S, Q, const M: usize, const D: usize>(
    args: &FlashArgs<U, S, Q>,
    tile: Tile,
    split: u32,
    scratch: Scratch<u8>,
    output: Global<T, ReadWrite>,
    rounded: bool,
) where
    BF16: CastImpl<T>,
    f32: CastImpl<T>,
{
    let width = if D.is_multiple_of(64) { 64 } else { 32 };
    TiledCopy::<T, W, 16>::new([M * (D / width), width]).for_each(
        #[inline(always)]
        |[r, c]| {
            let row = (r % M) as u32;
            let col = c + r / M * width;
            if row < tile.rows && col < args.dim as usize {
                let index = (split as usize * args.tokens as usize * args.heads as usize
                    + tile.row_offset(row, args.heads))
                    * args.dim as usize
                    + col;
                let destination = output.offset_elements(index);
                let offset = unsafe { SharedTile::<M, D>.map_unchecked([row as usize, col]) };
                let value = #[inline(always)]
                |i: usize| unsafe {
                    if rounded {
                        scratch.offset_elements(offset).cast::<BF16>().get(i).conv::<T>()
                    } else {
                        scratch.offset_elements(2 * offset).cast::<f32>().get(i).conv::<T>()
                    }
                };
                if col + Simd128::<T>::VALUES <= args.dim as usize && destination.is_aligned_by(16) {
                    unsafe {
                        destination.store_aligned(Simd128::<T>::from_buffer(T::gather(value)));
                    }
                } else {
                    #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                    for i in 0..Simd128::<T>::VALUES {
                        if col + i < args.dim as usize {
                            unsafe {
                                destination.set(i, value(i));
                            }
                        }
                    }
                }
            }
        },
    );
}

struct EntryShape<const D: usize, const M: usize, const N: usize>;
impl<const D: usize, const M: usize, const N: usize> EntryShape<D, M, N> {
    const NR: usize = N / Bf16Engine::N;
    #[cfg(not(clumsy_spirv))]
    const NK: usize = N / Bf16Engine::K;
    const ROW_SUBGROUPS: usize = if M / Bf16Engine::M < W { M / Bf16Engine::M } else { W };
    const MR: usize = M / (Self::ROW_SUBGROUPS * Bf16Engine::M);
    // D512 uses two column groups, each covering 256 columns.
    const DR: usize = D / (Bf16Engine::N * (W / Self::ROW_SUBGROUPS));
    #[cfg(not(clumsy_spirv))]
    const SHARED_BYTES: usize = (M + 2 * N) * D * 2;
    const VALID: () = {
        assert!(matches!(D, 32 | 64 | 128 | 256 | 512));
        assert!(N > 0 && N == Self::NR * Bf16Engine::N);
        assert!(D.is_multiple_of(Bf16Engine::K) && N.is_multiple_of(Bf16Engine::K));
        assert!(M == Self::MR * Self::ROW_SUBGROUPS * Bf16Engine::M);
        assert!(W.is_multiple_of(Self::ROW_SUBGROUPS));
        assert!(D == Self::DR * Bf16Engine::N * (W / Self::ROW_SUBGROUPS));
    };
}

macro_rules! entry {
    ($name:ident,$ty:ty,$source:ty,$dim:literal,$n:literal) => {
        entry!($name,$ty,$source,$dim,$n,ascending=false);
    };
    ($name:ident,$ty:ty,$source:ty,$dim:literal,$n:literal,ascending=$asc:expr) => {
        entry!($name,$ty,$source,$dim,$n,rows={tile_rows($dim)},ascending=$asc);
    };
    ($name:ident,$ty:ty,$source:ty,$dim:literal,$n:literal,rows=$m:expr,ascending=$asc:expr)=>{paste::paste! {
    const _: () = EntryShape::<$dim,{$m},$n>::VALID;
    #[clumsy_compute::kernel(plan)]
    fn [<$name _plan>](args:&FlashArgs<$ty,$source>,_:&(),context:&LaunchContext<'_>)->PlanResult {plan(admit_shape::<$dim,{$m},_,_,_>(args)?,context,EntryShape::<$dim,{$m},$n>::SHARED_BYTES)}
    #[clumsy_compute::kernel(launch=[<$name _plan>], admit=admit_shape::<$dim,{$m},_,_,_>,
                            shader_exclude="tiled attention requires the BF16 matrix engine and launch-owned scratch")]
    /// # Safety
    /// The packet's mapped regions are valid and disjoint. Launch four full
    /// subgroups along X as in the launch plan; shared memory covers Q, K and V. An
    /// unsplit launch writes output and, through a non-null `lse`, final LSE
    /// values; a split launch writes F32 partials and their LSE only.
    /// Runtime dim fits the compiled dimension and each tile fits its row count.
    /// Nondefault row counts require block_size=0, grouped=0 and splits=1.
    pub unsafe fn $name(args:FlashArgs<$ty,$source>) {
        type Shape = EntryShape<$dim,{$m},$n>;
        #[cfg(any(clumsy_cuda, clumsy_hip))]
        let scratch = unsafe { LaunchShared::<u8>::first(Shape::SHARED_BYTES).view() };
        #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
        let mut storage = crate::Aligned(core::mem::MaybeUninit::<[u8; Shape::SHARED_BYTES]>::uninit());
        #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
        let scratch = storage.0.as_mut_ptr().cast::<u8>();
        unsafe {run::<Bf16Engine,$ty,$source,$dim,{$m},$n,{Shape::MR},{Shape::NR},{Shape::DR},{Shape::NK},{$asc}>(args, scratch);}
    }
}};}
/// Storage specialization of the shared BF16 matrix algorithm.
pub trait Element<S = Global<BF16>>: Copy + 'static {
    fn entry(dim: usize, n: usize) -> Option<&'static clumsy_compute::TypedKernel<FlashArgs<Self, S>>>;
    fn dense_entry(
        _dim: usize,
        _rows: usize,
        _n: usize,
    ) -> Option<&'static clumsy_compute::TypedKernel<FlashArgs<Self, S>>> {
        None
    }
    fn masked_noncausal_entry(_dim: usize) -> Option<&'static clumsy_compute::TypedKernel<FlashArgs<Self, S>>> {
        None
    }
    /// Select a combine export for dim 1..=512 and splits 2..=128.
    /// Pass the same dimension and split count in the unchanged CombineArgs packet.
    fn combine(dim: usize, splits: usize) -> Option<&'static clumsy_compute::TypedKernel<CombineArgs<Self>>>;
}
macro_rules! entries {($(($dim:literal,$n:literal)),+)=>{paste::paste! {
    $(entry!([<clumsy_bf16_d $dim _n $n>],f32,Global<BF16>,$dim,$n);entry!([<clumsy_bf16_d $dim _n $n _native>],BF16,Global<BF16>,$dim,$n);
      entry!([<clumsy_bf16_d $dim _n $n _turboquant>],f32,crate::paged::turboquant::Source,$dim,$n);
      #[cfg(feature="ggml")]
      entry!([<clumsy_bf16_d $dim _n $n _q8>],BF16,crate::paged::q8::Source,$dim,$n);)+
    impl Element for f32 {
        fn dense_entry(dim:usize,rows:usize,n:usize)->Option<&'static clumsy_compute::TypedKernel<FlashArgs<Self>>> {
            if rows != 128 { return None; }
            match (dim,n) {
                (32,128) => Some(&clumsy_bf16_d32_m128_n128::TYPED),
                (64,128) => Some(&clumsy_bf16_d64_m128_n128::TYPED),
                (128,32) => Some(&clumsy_bf16_d128_m128_n32::TYPED),
                (128,64) => Some(&clumsy_bf16_d128_m128_n64::TYPED),
                _ => None,
            }
        }
        fn entry(dim:usize,n:usize)->Option<&'static clumsy_compute::TypedKernel<FlashArgs<Self>>> {
            match (dim,n) {$(( $dim,$n)=>Some(&[<clumsy_bf16_d $dim _n $n>]::TYPED),)+ _=>None}
        }
        fn combine(dim:usize,splits:usize)->Option<&'static clumsy_compute::TypedKernel<CombineArgs<Self>>> {
            clumsy_flash_combine_entry(dim,splits)
        }
    }
    impl Element for BF16 {
        fn dense_entry(dim:usize,rows:usize,n:usize)->Option<&'static clumsy_compute::TypedKernel<FlashArgs<Self>>> {
            if rows != 128 { return None; }
            match (dim,n) {
                (32,128) => Some(&clumsy_bf16_d32_m128_n128_native::TYPED),
                (64,128) => Some(&clumsy_bf16_d64_m128_n128_native::TYPED),
                (128,32) => Some(&clumsy_bf16_d128_m128_n32_native::TYPED),
                (128,64) => Some(&clumsy_bf16_d128_m128_n64_native::TYPED),
                _ => None,
            }
        }
        fn masked_noncausal_entry(dim:usize)->Option<&'static clumsy_compute::TypedKernel<FlashArgs<Self>>> {
            match dim {
                32 => Some(&clumsy_masked_d32::TYPED), 64 => Some(&clumsy_masked_d64::TYPED),
                128 => Some(&clumsy_masked_d128::TYPED), 256 => Some(&clumsy_masked_d256::TYPED),
                512 => Some(&clumsy_masked_d512::TYPED), _ => None,
            }
        }
        fn entry(dim:usize,n:usize)->Option<&'static clumsy_compute::TypedKernel<FlashArgs<Self>>> {
            match (dim,n) {$(( $dim,$n)=>Some(&[<clumsy_bf16_d $dim _n $n _native>]::TYPED),)+ _=>None}
        }
        fn combine(dim:usize,splits:usize)->Option<&'static clumsy_compute::TypedKernel<CombineArgs<Self>>> {
            clumsy_flash_combine_bf16_entry(dim,splits)
        }
    }
    impl Element<super::turboquant::Source> for f32 {
        fn entry(dim:usize,n:usize)->Option<&'static clumsy_compute::TypedKernel<FlashArgs<Self,super::turboquant::Source>>> {
            match (dim,n) {$(( $dim,$n)=>Some(&[<clumsy_bf16_d $dim _n $n _turboquant>]::TYPED),)+ _=>None}
        }
        fn combine(dim:usize,splits:usize)->Option<&'static clumsy_compute::TypedKernel<CombineArgs<Self>>> {
            clumsy_flash_combine_basis_entry(dim,splits)
        }
    }
    #[cfg(feature="ggml")]
    impl Element<super::q8::Source> for BF16 {
        fn entry(dim:usize,n:usize)->Option<&'static clumsy_compute::TypedKernel<FlashArgs<Self,super::q8::Source>>> {
            match (dim,n) {$(( $dim,$n)=>Some(&[<clumsy_bf16_d $dim _n $n _q8>]::TYPED),)+ _=>None}
        }
        fn combine(dim:usize,splits:usize)->Option<&'static clumsy_compute::TypedKernel<CombineArgs<Self>>> {
            clumsy_flash_combine_bf16_entry(dim,splits)
        }
    }
}};}
entries!(
    (32, 128),
    (32, 256),
    (64, 64),
    (64, 128),
    (64, 256),
    (128, 64),
    (128, 128),
    (256, 32),
    (256, 64),
    (512, 16)
);
macro_rules! dense_entries {($(($dim:literal,$n:literal)),+) => {paste::paste! {$(
    entry!([<clumsy_bf16_d $dim _m128_n $n>],f32,Global<BF16>,$dim,$n,rows=128,ascending=false);
    entry!([<clumsy_bf16_d $dim _m128_n $n _native>],BF16,Global<BF16>,$dim,$n,rows=128,ascending=false);
)+}};}
dense_entries!((32, 128), (64, 128), (128, 32), (128, 64));
// Explicit padding-mask SDPA streams 64-key tiles in ascending order. BF16
// rounding before the V contraction makes the online maximum order observable.
macro_rules! masked_entries {($($dim:literal),+) => {paste::paste! {$(
    entry!([<clumsy_masked_d $dim>],BF16,Global<BF16>,$dim,64,ascending=true);
)+}};}
masked_entries!(32, 64, 128, 256, 512);

/// Split partials are `[split, token, head, dim]` and LSE is `[split, token, head]`.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct CombineArgs<T = f32> {
    pub partial: Global<f32>,
    pub lse: Global<f32>,
    pub output: Global<T, ReadWrite>,
    /// Natural-log LSE for the final combined rows. Native inference may pass
    /// null; a shader always binds and writes `rows` values (zero is a byte origin).
    /// A row whose partials are all negative infinity stores positive infinity,
    /// the final marker of [`FlashArgs::lse`]. Any other negative-infinity
    /// partial adds nothing to the sum, so a row with mass in some splits keeps
    /// a finite value even when another split saw NaN or infinite scores.
    pub final_lse: Global<f32, ReadWrite>,
    pub rows: u32,
    pub dim: u32,
    pub splits: u32,
}
#[cfg(not(clumsy_spirv))]
fn combine_rows(dim: u32) -> usize {
    if dim <= 32 {
        16
    } else if dim <= 64 {
        8
    } else {
        4
    }
}
/// Match the split bucket, row grouping and accumulator capacity of a combine
/// entry. This checks metadata only; partials, LSE and outputs remain borrowed.
#[cfg(clumsy_host)]
pub fn combine_admit<const BM: usize, const S: usize, const ACC: usize, T>(
    args: &CombineArgs<T>,
) -> Result<u64, LaunchError> {
    if args.splits <= (S / 2) as u32 || args.splits > S as u32 {
        return Err(LaunchError::InvalidWork(
            "attention splits do not fit the compiled combine entry",
        ));
    }
    if args.dim == 0 || args.dim > 512 || combine_rows(args.dim) != BM || (args.dim > 256) != (ACC == 16) {
        return Err(LaunchError::InvalidWork(
            "attention dimension does not fit the compiled combine entry",
        ));
    }
    Ok(u64::from(args.rows.div_ceil(BM as u32)))
}
#[clumsy_compute::kernel(plan)]
fn combine_plan<const BM: usize, const S: usize, const ACC: usize, T>(
    args: &CombineArgs<T>,
    _: &(),
    context: &LaunchContext<'_>,
) -> PlanResult {
    let gpu = context.gpu;
    let work = combine_admit::<BM, S, ACC, T>(args)?;
    gpu.lanes()?;
    if work == 0 {
        return Ok(LaunchDecision::Skip);
    }
    LaunchPlan::subgroups(
        work,
        W as u32,
        work,
        args.splits.next_power_of_two() as usize * (BM + 1) * 4,
        context,
    )
}
// A masked split contributes exactly zero. Decode the sentinel before any
// arithmetic: portable shaders need not preserve infinities through exp or
// the subtraction of the final +infinity marker for a fully masked row.
#[inline(always)]
fn split_weight(value: f32, origin: f32) -> f32 {
    if value.to_bits() == f32::NEG_INFINITY.to_bits() {
        0.
    } else {
        Exp.scalar(value - origin)
    }
}

#[inline(always)]
// Closure adapters carry explicit inlining for native device lowering.
#[allow(clippy::redundant_closure)]
unsafe fn combine<T: MemoryValue, const ROUND: bool, const BM: usize, const S: usize, const ACC: usize>(
    args: CombineArgs<T>,
    lses: impl Memory<f32, Access = ReadWrite>,
) where
    BF16: CastImpl<T>,
    f32: CastImpl<T>,
{
    // The host selects this specialization from the packet's dimension and split count.
    clumsy_compute::device_assume!(
        args.splits > (S / 2) as u32 && args.splits <= S as u32,
        "FA2::combine_splits"
    );
    clumsy_compute::device_assume!(
        args.dim >= 1 && args.dim <= 512 && combine_rows(args.dim) == BM && (args.dim > 256) == (ACC == 16),
        "FA2::combine_dim"
    );
    // The split-combine schedule uses the lower logical32 lanes of each native
    // subgroup. Staging and barriers still involve the whole workgroup.
    #[cfg(any(clumsy_cuda, clumsy_hip))]
    clumsy_compute::device_assume!(
        execution::workgroup_size_x() * execution::workgroup_size_y() * execution::workgroup_size_z()
            == (W * clumsy_compute::subgroup::DEFAULT_LANES) as u32,
        "FA2::combine_workgroup_size"
    );
    let per_work_item = (S * BM).div_ceil(128);
    let group = (128 / BM).min(S) as u32;
    let mut block = execution::workgroup_id_x();
    while block < args.rows.div_ceil(BM as u32) {
        // Coalesced LSE reads, then the same shared transpose as FA2's combine.
        TiledCopy::<f32, W, 4>::new([S, BM]).for_each(
            #[inline(always)]
            |[split, row]| {
                let index = block * BM as u32 + row as u32;
                let value = if (split as u32) < args.splits && index < args.rows {
                    unsafe { args.lse.get(split * args.rows as usize + index as usize) }
                } else {
                    f32::NEG_INFINITY
                };
                unsafe {
                    lses.set(split * (BM + 1) + row, value);
                }
            },
        );
        unsafe {
            clumsy_compute::workgroup::shared_barrier();
        }
        let _phase = WorkgroupValue::<(), W>::from_fn(
            #[inline(always)]
            |subgroup| {
                let local: SubgroupValue<[f32; 16]> = SubgroupValue::from_prefix::<32>(
                    #[inline(always)]
                    |lane| {
                        let local_id = subgroup * 32 + lane;
                        let col = local_id / group;
                        let mut values = [f32::NEG_INFINITY; 16];
                        for l in 0..per_work_item {
                            let row = l as u32 * group + local_id % group;
                            if row < S as u32 && col < BM as u32 {
                                values[l] = unsafe { lses.get((row * (BM as u32 + 1) + col) as usize) };
                            }
                        }
                        values
                    },
                );
                let maximum = local.map(
                    #[inline(always)]
                    |v| {
                        let mut m = v[0];
                        for &x in &v[1..per_work_item] {
                            m = m.max(x);
                        }
                        m
                    },
                );
                let maximum = maximum
                    .fold_shuffle_xor::<32>(
                        SubgroupValue::splat_prefix::<32>(0xffff_ffff),
                        group / 2,
                        #[inline(always)]
                        |offset| offset / 2,
                        #[inline(always)]
                        |a, b| f32::max(a, b),
                    )
                    .map(
                        #[inline(always)]
                        |v| if v == f32::NEG_INFINITY { 0.0 } else { v },
                    );
                // Split combination uses ordinary expf/logf, unlike tile softmax's
                // exp2/__logf. The existing vendor-math feature selects vendor leaves.
                let sum = local.zip(
                    maximum,
                    #[inline(always)]
                    |values, max| {
                        let mut sum = split_weight(values[0], max);
                        for &value in &values[1..per_work_item] {
                            sum += split_weight(value, max);
                        }
                        sum
                    },
                );
                let total = sum.fold_shuffle_xor::<32>(
                    SubgroupValue::splat_prefix::<32>(0xffff_ffff),
                    group / 2,
                    #[inline(always)]
                    |offset| offset / 2,
                    #[inline(always)]
                    |a, b| a + b,
                );
                let logsum = total.zip(
                    maximum,
                    #[inline(always)]
                    |sum, max| {
                        if sum == 0.0 || sum.is_nan() {
                            f32::INFINITY
                        } else {
                            Log.scalar(sum) + max
                        }
                    },
                );
                local
                    .zip(
                        logsum,
                        #[inline(always)]
                        |values, lse| (values, lse),
                    )
                    .for_each(
                        #[inline(always)]
                        |lane, (values, lse)| {
                            let local_id = subgroup * 32 + lane;
                            let col = local_id / group;
                            if local_id.is_multiple_of(group)
                                && col < BM as u32
                                && block * BM as u32 + col < args.rows
                                && (cfg!(clumsy_spirv) || !args.final_lse.as_ptr().is_null())
                            {
                                unsafe {
                                    args.final_lse.set((block * BM as u32 + col) as usize, lse);
                                }
                            }
                            for l in 0..per_work_item {
                                let row = l as u32 * group + local_id % group;
                                if row < args.splits && col < BM as u32 {
                                    unsafe {
                                        lses.set((row * (BM as u32 + 1) + col) as usize, split_weight(values[l], lse));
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
        let _phase = WorkgroupValue::<(), W>::from_fn(
            #[inline(always)]
            |subgroup| {
                SubgroupValue::<_>::from_prefix::<32>(
                    #[inline(always)]
                    |lane| subgroup * 32 + lane,
                )
                .for_each(
                    #[inline(always)]
                    |_, local_id| {
                        let row = local_id / (128 / BM as u32);
                        let col = local_id % (128 / BM as u32) * 4;
                        let index = block * BM as u32 + row;
                        if index < args.rows {
                            let mut output = [0f32; ACC];
                            for split in 0..args.splits {
                                let scale = unsafe { lses.get((split * (BM as u32 + 1) + row) as usize) };
                                // Static fragment slots keep the accumulator in registers.
                                #[cfg_attr(clumsy_cuda, rustc_unroll(full))]
                                for i in 0..ACC {
                                    let d = col + i as u32 / 4 * (128 / BM as u32 * 4) + i as u32 % 4;
                                    if d < args.dim {
                                        let value = unsafe {
                                            args.partial.get(
                                                (split as usize * args.rows as usize + index as usize)
                                                    * args.dim as usize
                                                    + d as usize,
                                            )
                                        };
                                        output[i] = FusedMulAdd::mul_add(scale, value, output[i]);
                                    }
                                }
                            }
                            #[cfg_attr(clumsy_cuda, rustc_unroll(full))]
                            for i in 0..ACC {
                                let d = col + i as u32 / 4 * (128 / BM as u32 * 4) + i as u32 % 4;
                                if d < args.dim {
                                    unsafe {
                                        args.output.set(
                                            index as usize * args.dim as usize + d as usize,
                                            if ROUND {
                                                BF16::from_f32(output[i]).conv::<T>()
                                            } else {
                                                output[i].conv::<T>()
                                            },
                                        );
                                    }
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
        block = block.saturating_add(execution::num_workgroups_x());
    }
}
macro_rules! combine_splits {($name:ident,$ty:ty,$round:literal,$bm:literal,$acc:literal,$($s:literal),+)=>{paste::paste! {
    $(#[clumsy_compute::kernel(launch=combine_plan::<$bm,$s,$acc,_>, admit=combine_admit::<$bm,$s,$acc,_>, shader_workgroup=[128,1,1])]
    /// # Safety
    /// Select this entry with Element::combine for the packet's dim and splits.
    /// All partials/LSE are initialized and output is disjoint. Four complete
    /// logical32 subgroups participate; launch shared storage covers
    /// next_power_of_two(splits)*(combine_rows(dim)+1) F32 values.
    pub unsafe fn [<$name _s $s>](args:CombineArgs<$ty>) {
        #[cfg(any(clumsy_cuda, clumsy_hip))]
        let lses = unsafe { LaunchShared::<f32>::first($s * ($bm + 1)).view() };
        #[cfg(clumsy_spirv)]
        clumsy_compute::shared_memory!(lses: [f32; $s * ($bm + 1)]);
        #[cfg(clumsy_host)]
        let mut storage = crate::Aligned(core::mem::MaybeUninit::<[f32; $s * ($bm + 1)]>::uninit());
        #[cfg(clumsy_host)]
        let lses = storage.0.as_mut_ptr().cast::<f32>();
        unsafe {combine::<$ty,$round,$bm,$s,$acc>(args, lses);}
    })+
    fn $name(splits:usize)->Option<&'static clumsy_compute::TypedKernel<CombineArgs<$ty>>> {
        match splits.checked_next_power_of_two()? {$($s=>Some(&[<$name _s $s>]::TYPED),)+ _=>None}
    }
}};}
macro_rules! combine_entries {($name:ident,$ty:ty,$round:literal)=>{paste::paste! {
    combine_splits!([<$name _d32>],$ty,$round,16,8,2,4,8,16,32,64,128);
    combine_splits!([<$name _d64>],$ty,$round,8,8,2,4,8,16,32,64,128);
    combine_splits!([<$name _d256>],$ty,$round,4,8,2,4,8,16,32,64,128);
    combine_splits!([<$name _d512>],$ty,$round,4,16,2,4,8,16,32,64,128);
    fn [<$name _entry>](dim:usize,splits:usize)->Option<&'static clumsy_compute::TypedKernel<CombineArgs<$ty>>> {
        match dim {
            1..=32=>[<$name _d32>](splits),33..=64=>[<$name _d64>](splits),
            65..=256=>[<$name _d256>](splits),257..=512=>[<$name _d512>](splits),_=>None,
        }
    }
}};}
combine_entries!(clumsy_flash_combine, f32, true);
combine_entries!(clumsy_flash_combine_bf16, BF16, true);
combine_entries!(clumsy_flash_combine_basis, f32, false);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_atoms_cover_aligned_tiles() {
        #[inline(never)]
        fn check<const ROWS: usize, const COLS: usize>() {
            let layout = SharedTile::<ROWS, COLS>;
            let mut seen = [false; 128 * 512];
            for row in 0..ROWS {
                for col in 0..COLS {
                    let byte = layout.map([row, col]);
                    assert!(byte < ROWS * COLS * 2 && byte.is_multiple_of(2));
                    assert!(!seen[byte / 2]);
                    seen[byte / 2] = true;
                    assert_eq!(Transposed(layout).map([col, row]), byte);
                    if col.is_multiple_of(8) {
                        assert!(byte.is_multiple_of(16));
                        for offset in 0..8 {
                            assert_eq!(layout.map([row, col + offset]), byte + 2 * offset);
                        }
                    }
                }
            }
            assert!(seen[..ROWS * COLS].iter().all(|value| *value));
        }
        check::<16, 512>();
        check::<32, 256>();
        check::<32, 512>();
        check::<64, 32>();
        check::<64, 64>();
        check::<64, 128>();
        check::<64, 256>();
        check::<128, 32>();
        check::<128, 64>();
        check::<128, 128>();
        check::<256, 32>();
        check::<256, 64>();
    }

    #[test]
    fn last_partial_key_tile_does_not_wrap() {
        let tile = Tile {
            token: 0,
            rows: 2,
            position: u32::MAX - 1,
            table: 0,
            head: 0,
            kv_head: 0,
            grouped: false,
            first_key: 0,
            end_key: u32::MAX,
        };
        let (start, end) = tile.visible_range(3, true);
        assert_eq!((start, end), (u32::MAX - 3, u32::MAX));
        let (begin, finish) = split_blocks(start, end, 32, u32::MAX, 127, 128);
        assert_eq!(begin + 1, finish);
        assert_eq!(begin * 32 + 31, end); // Last lane is masked, not key zero.
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn physical_slot_is_not_limited_to_four_billion_rows() {
        let slot = Slot { page: 1 << 30, row: 6 };
        assert_eq!(slot.linear(7), (7usize << 30) + 6);
    }
}
