//! Page-aware FlashAttention-2. Tile traversal, staging and softmax adapted
//! from Dao-AILab/flash-attention, c055bdc6444a1a1984082a64b7fd62d6cb42a93d
//! and 6c4f74fb338e0c3cdb07ac6f5eab5f54fc367c15. Copyright (c) 2024, Tri Dao.
//! BSD-3-Clause; see LICENSE-FLASH-ATTENTION and THIRD_PARTY_NOTICES.md.
//!
//! The page map belongs to the saved input, not to the differentiation mode.
//! Forward, recomputation and physical gradient publication all use `Tile::slot`.
//! Only one score panel is live at a time. Wider heads stream through the same
//! panel and partition the output channels, never the softmax denominator.

mod backward;
mod combine;
mod forward;
#[cfg(any(clumsy_host, clumsy_hip, clumsy_cuda_cap = "mma_m16n8k32_fp8_f32"))]
pub mod fp8;
mod full;
pub use backward::*;
pub use combine::*;
pub use forward::*;
pub use full::*;

use crate::gemm::BF16Step;
use clumsy_compute::{
    BF16,
    Cast,
    CastImpl,
    FusedMulAdd,
    execution,
    math::{
        exp2_f32_approx as exp2,
        log_f32_approx as log,
    },
    memory::{
        CpAsync,
        Global,
        LaunchShared,
        Memory,
        MemoryValue,
        ReadWrite,
        WorkgroupScratch,
    },
    nn::tile::{
        Atom,
        PanelLayout,
        Registers,
        Tile as MatrixTile,
    },
    subgroup::SubgroupValue,
    workgroup::{
        WorkItemDomain,
        Workgroup,
        shared_barrier,
    },
};
#[cfg(clumsy_host)]
use clumsy_compute::{
    TypedKernel,
    launch::{
        LaunchContext,
        LaunchError,
        LaunchPlan,
        PlanResult,
    },
};

/// Maximum query tokens per saved tile.
pub const ROWS: usize = 64;
const THREADS: usize = ROWS / 16 * 32;
const PANEL: usize = ROWS * ROWS;
const MAX_SPLITS: u32 = 128;
type Shared = WorkgroupScratch<BF16>;
type Acc<const C: usize> = [[[f32; 8]; C]; 1];
type Scores = Acc<4>;

// Both steps have the same lane ownership. On widening images the copy
// transposes K/V into ordinary B panels for the packed FMA step instead.
#[cfg(any(clumsy_host, clumsy_cuda_cap = "mma_m16n8k16_bf16_f32", clumsy_gfx12_wave32_wmma))]
type Dot = clumsy_compute::nn::tile::mma::Mma<BF16, f32, true>;
#[cfg(not(any(clumsy_host, clumsy_cuda_cap = "mma_m16n8k16_bf16_f32", clumsy_gfx12_wave32_wmma)))]
type Dot = BF16Step;

/// Q is `[tokens, heads, dim]`, K and V are `[slots, kv_heads, dim]`.
/// Strides are independent, in elements. Q8_0 and TurboQuant use canonical
/// packed K/V rows and ignore K/V strides. Each six-word tile is
/// `[first_token, count, table_offset, first_position, first_key, end_key]`.
/// Tiles partition the tokens, with 1..=64 rows per tile; positions and
/// half-open key ranges fit u32 and `end_key <= max_len`. A nonzero window
/// clips the left edge (including the current position). For BF16 products,
/// `masked` selects ascending panels for noncausal padding masks and BF16
/// probabilities in the score derivative for both mask kinds. Scaled FP8
/// uses its own probability quantization and descending panels.
///
/// With `block_size == 0`, slot zero corresponds to `first_key` and `tables`
/// is unused. Otherwise tables contain physical page IDs, indexed by absolute
/// logical position within the sequence. Every visible slot must be initialized.
/// All address calculations and buffer extents must fit usize.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct Attention<T = BF16, S = Global<BF16>> {
    pub query: Global<T>,
    pub key: S,
    pub value: S,
    pub tables: Global<u32>,
    pub tiles: Global<u32>,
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
    pub scale: f32,
    pub causal: u32,
    pub window: u32,
    pub masked: u32,
}

#[derive(Clone, Copy)]
struct Tile {
    token: u32,
    count: u32,
    table: usize,
    position: u32,
    first: u32,
    end: u32,
    head: u32,
    kv_head: u32,
    grouped: bool,
}

#[cfg(clumsy_host)]
pub(crate) fn valid_scale(scale: f32) -> bool {
    scale > 0. && scale.is_normal() && (scale * core::f32::consts::LOG2_E).is_finite()
}

impl<T, S> Attention<T, S> {
    #[cfg(clumsy_host)]
    fn validate(&self) -> Result<(), LaunchError> {
        if !(1..=512).contains(&self.dim)
            || self.heads == 0
            || self.kv_heads == 0
            || !self.heads.is_multiple_of(self.kv_heads)
            || self.causal > 1
            || self.masked > 1
            || !valid_scale(self.scale)
            || self.tile_count > self.tokens
            || self.tile_count < self.tokens.div_ceil(ROWS as u32)
        {
            return Err(LaunchError::InvalidWork("invalid attention geometry or scale"));
        }
        extent(self.tokens as u64 * self.heads as u64, self.dim, 1)?;
        Ok(())
    }

    #[inline(always)]
    unsafe fn tile(&self, index: usize, head: u32, grouped: bool) -> Tile {
        let [token, count, table, position, first, end] =
            unsafe { self.tiles.offset_elements(index * 6).load::<[u32; 6]>() };
        let group = self.heads / self.kv_heads;
        let (head, count) = if grouped {
            let parts = group.div_ceil(ROWS as u32);
            let start = head % parts * ROWS as u32;
            (head / parts * group + start, (group - start).min(ROWS as u32))
        } else {
            (head, count)
        };
        Tile {
            token,
            count,
            table: table as usize,
            position,
            first,
            end,
            head,
            kv_head: head / group,
            grouped,
        }
    }
}

#[cfg(clumsy_host)]
pub(crate) fn extent(rows: u64, dim: u32, planes: u32) -> Result<u64, LaunchError> {
    rows.checked_mul(u64::from(dim))
        .and_then(|n| n.checked_mul(u64::from(planes)))
        .filter(|&n| n <= usize::MAX as u64 / 4)
        .ok_or(LaunchError::ArithmeticOverflow)
}

#[cfg(clumsy_host)]
fn plan(jobs: u64, bytes: usize, context: &LaunchContext<'_>) -> PlanResult {
    let lanes = context.gpu.lanes()?.get();
    LaunchPlan::subgroups(jobs, THREADS as u32 / lanes, jobs, bytes, context)
}

impl Tile {
    // A smaller register tile partitions either tokens or grouped heads,
    // never the key range or the saved 64-row metadata format.
    #[inline(always)]
    fn strip(mut self, start: u32, rows: u32) -> Option<Self> {
        if start >= self.count {
            return None;
        }
        self.count = (self.count - start).min(rows);
        if self.grouped {
            self.head += start;
        } else {
            self.token += start;
            self.position += start;
        }
        Some(self)
    }

    #[inline(always)]
    fn query(self, row: u32) -> (usize, u32) {
        if self.grouped {
            (self.token as usize, self.head + row)
        } else {
            ((self.token + row) as usize, self.head)
        }
    }

    #[inline(always)]
    fn output(self, row: u32, heads: u32) -> usize {
        let (token, head) = self.query(row);
        token * heads as usize + head as usize
    }

    #[inline(always)]
    fn range<T, S>(self, a: &Attention<T, S>) -> (u32, u32) {
        let start = if a.window == 0 {
            self.first
        } else {
            self.first.max(self.position.saturating_sub(a.window - 1))
        };
        let past = self.position.saturating_add(if self.grouped { 1 } else { self.count });
        (start, if a.causal == 0 { self.end } else { self.end.min(past) })
    }

    #[inline(always)]
    fn visible<T, S>(self, a: &Attention<T, S>, row: u32, key: u32) -> bool {
        let position = self.position.saturating_add(if self.grouped { 0 } else { row });
        row < self.count
            && key >= self.first
            && key < self.end
            && (a.causal == 0 || key <= position)
            && (a.window == 0 || key >= position.saturating_sub(a.window - 1))
    }

    #[inline(always)]
    unsafe fn slot<T, S>(self, a: &Attention<T, S>, key: u32) -> usize {
        if let Some(index) = key.checked_div(a.block_size) {
            let page = unsafe { a.tables.get(self.table + index as usize) };
            page as usize * a.block_size as usize + (key % a.block_size) as usize
        } else {
            (key - self.first) as usize
        }
    }
}

/// A producer of BF16 matrix cells. Encoded K/V use canonical slot/head
/// order instead of strides, and decode only the live panel's coordinates.
pub(crate) trait Source: Copy {
    const ENCODED: bool = true;
    /// Overlap independent loads when each packet needs scalar code reads.
    const PIPELINED_DECODE: bool = false;
    const ROUND: bool = true;
    /// Number of F32 lookup entries retained per operand for a workgroup.
    const TABLE: usize = 0;
    #[inline(always)]
    unsafe fn prepare(self, _: WorkgroupScratch<f32>) -> impl Source {
        self
    }
    #[cfg(clumsy_host)]
    fn validate(&self) -> Result<(), LaunchError> {
        Ok(())
    }
    fn packets(self) -> Option<Global<BF16>> {
        None
    }
    /// Read one channel or eight consecutive channels starting on an eight-channel boundary.
    unsafe fn read<const N: usize>(
        self,
        strides: [u64; 3],
        heads: usize,
        dim: usize,
        row: usize,
        head: usize,
        col: usize,
    ) -> [BF16; N];
}

impl<T: MemoryValue + CastImpl<BF16>> Source for Global<T> {
    const ENCODED: bool = false;
    #[inline(always)]
    fn packets(self) -> Option<Global<BF16>> {
        (size_of::<T>() == size_of::<BF16>()).then(|| self.cast())
    }

    #[inline(always)]
    unsafe fn read<const N: usize>(
        self,
        strides: [u64; 3],
        _: usize,
        _: usize,
        row: usize,
        head: usize,
        col: usize,
    ) -> [BF16; N] {
        let offset = row * strides[0] as usize + head * strides[1] as usize + col * strides[2] as usize;
        core::array::from_fn(|i| unsafe { self.get(offset + i * strides[2] as usize).conv::<BF16>() })
    }
}

// Eight consecutive channels per producer. The column-major dot operand
// still takes a contiguous packet; only the shared destination changes.
#[inline(always)]
unsafe fn stage<S: Source, const W: usize, const R: usize, const D: usize, const TRANSPOSE: bool>(
    source: S,
    strides: [u64; 3],
    heads: u32,
    dim: u32,
    channel: usize,
    dest: Shared,
    layout: PanelLayout,
    locate: impl Fn(u32) -> Option<(usize, u32)>,
) {
    const { assert!((R * D).is_multiple_of(8 * W)) };
    // Decide packet eligibility once for the whole view. On CUDA, copy
    // aligned BF16 packets straight to shared memory instead of keeping
    // several rows live in registers alongside the matrix accumulators.
    let contiguous = if TRANSPOSE {
        matches!(layout, PanelLayout::Columns16Xor8)
    } else {
        !matches!(layout, PanelLayout::RowPairs)
    };
    let packets = source.packets();
    let aligned = match packets {
        Some(p) => {
            strides[2] == 1
                && (strides[0] | strides[1] | u64::from(dim)).is_multiple_of(8)
                && (p.as_ptr() as usize).is_multiple_of(16)
        }
        None => S::ENCODED && dim.is_multiple_of(8),
    };
    if contiguous && aligned {
        WorkItemDomain::Full(W as u32).for_each_item(
            #[inline(always)]
            |item| unsafe {
                let copy = |packet: usize, full: bool| {
                    let at = (packet * W + item as usize) * 8;
                    let (r, c) = (at / D, at % D);
                    let target = dest.offset_elements(if TRANSPOSE {
                        layout.index::<R>(c * R + r)
                    } else {
                        layout.index::<D>(at)
                    });
                    if (full || channel + c < dim as usize)
                        && let Some((row, head)) = locate(r as u32)
                    {
                        if let Some(p) = packets {
                            let offset = row * strides[0] as usize + head as usize * strides[1] as usize + channel + c;
                            p.offset_elements(offset).cp_async(&target, 8);
                        } else {
                            target.store_aligned(source.read::<8>(
                                strides,
                                heads as usize,
                                dim as usize,
                                row,
                                head as usize,
                                channel + c,
                            ));
                        }
                    } else {
                        target.store_aligned([0u32; 4]);
                    }
                };
                let count = R * D / (8 * W);
                // Prove channel bounds once: a branch between code loads
                // serializes the packets. Four in flight leave room for O.
                if S::PIPELINED_DECODE && channel + D <= dim as usize {
                    #[cfg_attr(clumsy_cuda, rustc_unroll(4))]
                    #[cfg_attr(clumsy_hip, rustc_unroll(full))]
                    for packet in 0..count {
                        copy(packet, true);
                    }
                } else {
                    #[cfg_attr(clumsy_hip, rustc_unroll(full))]
                    for packet in 0..count {
                        copy(packet, false);
                    }
                }
            },
        );
        return;
    }
    // For arbitrary views let adjacent lanes cover adjacent channels.
    // No per-thread temporary packet competes with the matrix fragments.
    WorkItemDomain::Full(W as u32).for_each_item(
        #[inline(always)]
        |item| unsafe {
            #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(never))]
            for cell in 0..R * D / W {
                let at = cell * W + item as usize;
                let (r, c) = (at / D, at % D);
                let col = channel + c;
                let data = if col < dim as usize
                    && let Some((row, head)) = locate(r as u32)
                {
                    source.read::<1>(strides, heads as usize, dim as usize, row, head as usize, col)[0]
                } else {
                    BF16::from_bits(0)
                };
                let index = if TRANSPOSE {
                    layout.index::<R>(c * R + r)
                } else {
                    layout.index::<D>(at)
                };
                dest.set(index, data);
            }
        },
    );
}

#[inline(always)]
unsafe fn stage_kv<T, const W: usize, const N: usize, const D: usize, const TRANSPOSE: bool>(
    a: &Attention<T, impl Copy>,
    tile: Tile,
    panel: u32,
    channel: usize,
    dest: Shared,
    (source, strides): (impl Source, [u64; 3]),
) {
    let layout = if TRANSPOSE { Dot::B_LAYOUT } else { BF16Step::B_LAYOUT };
    let (start, end) = tile.range(a);
    // An N-aligned panel fits in one page when N divides the page size.
    // Direct storage (size zero) is linear too. Translate a complete panel
    // once; only boundary and cross-page panels need per-row checks.
    unsafe {
        if panel >= start && panel + (N as u32 - 1) < end && a.block_size.is_multiple_of(N as u32) {
            let base = tile.slot(a, panel);
            return stage::<_, W, N, D, TRANSPOSE>(
                source,
                strides,
                a.kv_heads,
                a.dim,
                channel,
                dest,
                layout,
                #[inline(always)]
                |row| Some((base + row as usize, tile.kv_head)),
            );
        }
        stage::<_, W, N, D, TRANSPOSE>(
            source,
            strides,
            a.kv_heads,
            a.dim,
            channel,
            dest,
            layout,
            #[inline(always)]
            |row| {
                let pos = panel + row;
                (pos >= start && pos < end).then(|| (tile.slot(a, pos), tile.kv_head))
            },
        );
    }
}

// One logical 32-lane unit owns 16 rows by C atoms. The resident
// backward schedule can split a row between two such units.
#[inline(always)]
fn origin<const C: usize>(item: u32, columns: usize) -> (u32, u32) {
    let units = (columns / (16 * C)) as u32;
    let warp = item / 32;
    (warp / units * 16, warp % units * (16 * C) as u32)
}

#[inline(always)]
unsafe fn product<Op: Atom<Acc = [f32; 8]>, const K: usize, const N: usize, const C: usize>(
    item: u32,
    a: WorkgroupScratch<Op::A>,
    b: WorkgroupScratch<Op::B>,
    acc: &mut Acc<C>,
) {
    const { assert!(N.is_multiple_of(C * 16) && K.is_multiple_of(Op::K)) };
    let (row, col) = origin::<C>(item, N);
    let mut k = 0;
    while k < K {
        unsafe {
            // Each B step is a whole period of the layout: one linear row
            // for widening, 16 rows for the packed or swizzled panels. Slide
            // the base so the same lane addresses serve every reduction step.
            Registers::<Op, 1, C>::step::<K, N>(
                item % 32,
                acc,
                a,
                b.offset_elements(k * N),
                row as usize * K + k,
                col as usize,
            );
        }
        k += Op::K;
    }
}

#[inline(always)]
fn cells<const C: usize>(
    item: u32,
    columns: usize,
    acc: &mut Acc<C>,
    mut visit: impl FnMut(u32, u32, usize, &mut f32),
) {
    let (r, c) = origin::<C>(item, columns);
    #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
    for (j, fragment) in acc[0].iter_mut().enumerate() {
        #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
        for (i, value) in fragment.iter_mut().enumerate() {
            let (row, col) = BF16Step::cell(item % 32, i);
            visit(r + row, c + j as u32 * 16 + col, i, value);
        }
    }
}
