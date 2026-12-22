//! FA2 key-panel adjoint, adapted from flash_bwd_kernel.h and kernel_traits.h
//! at 6c4f74fb338e0c3cdb07ac6f5eab5f54fc367c15. Copyright (c) 2024, Tri Dao.
//! BSD-3-Clause; see LICENSE-FLASH-ATTENTION and THIRD_PARTY_NOTICES.md.
//!
//! Preparation clears a permuted F32 dQ accumulator. This stage retains V and
//! dK/dV in registers, shares BF16 P/dS through transpose views, and publishes
//! unscaled dQ directly from registers. Conversion restores logical dQ and
//! applies its scale once. Saved tiles adapt dense ownership to arbitrary pages.
#[cfg(not(clumsy_spirv))]
use super::layout::{
    ColumnGroups,
    SharedTile,
    Transposed,
};
use super::*;
#[cfg(not(clumsy_spirv))]
use crate::paged::backward::BackwardArgs;
use clumsy_compute::ops::NumericalPolicy;
#[cfg(not(clumsy_spirv))]
use clumsy_compute::{
    matrix::Bf16Engine as E,
    memory::{
        AtomicOp,
        Scope,
    },
    subgroup::DEFAULT_LANES,
};

const M: usize = 64;
#[cfg(not(clumsy_spirv))]
const W: usize = 256 / DEFAULT_LANES;

#[inline(always)]
pub(crate) fn padded_dimension(dim: u32) -> Option<usize> {
    if matches!(NumericalPolicy::default(), NumericalPolicy::Fast) && (1..=128).contains(&dim) {
        Some((dim as usize).next_power_of_two().max(32))
    } else {
        None
    }
}
/// The tiled path needs what only the host's preparation supplies: its launch
/// shape and shared storage, the row delta and a cleared accumulator. A caller
/// that prepared none of it leaves `delta` and `dq_accum` null, as a host built
/// with another numerical policy does, and gets the scalar path.
#[cfg(not(clumsy_spirv))]
#[inline(always)]
pub(crate) fn dimension(a: &BackwardArgs) -> Option<usize> {
    if a.tokens != 0
        && a.tile_count != 0
        && !a.tiles.as_ptr().is_null()
        && a.group_count != 0
        && !a.groups.as_ptr().is_null()
        && !a.delta.as_ptr().is_null()
        && !a.dq_accum.as_ptr().is_null()
    {
        padded_dimension(a.dim)
    } else {
        None
    }
}
pub(crate) const fn columns(dim: usize) -> usize {
    if dim <= 64 { 128 } else { 64 }
}
pub(crate) const fn shared_bytes(dim: usize, schedule: u32) -> usize {
    let n = columns(dim);
    let q = (if schedule == 1 { 3 } else { 2 }) * M * dim * 2;
    let kv = n * dim * 2;
    let ps = 4 * M * n;
    q + kv + if kv > ps { kv } else { ps }
}
#[cfg(not(clumsy_spirv))]
#[inline(always)]
fn publication_offset<const D: usize>(row: usize, col: usize) -> usize {
    row * D + (col ^ (row & 1) ^ ((row & 6) << 2))
}
#[cfg(not(clumsy_spirv))]
#[inline(always)]
fn accumulator_offset<const D: usize, const MR: usize>(subgroup: usize, mr: usize, coordinate: [usize; 2]) -> usize {
    let [lane, slot] = E::accumulator_slot(coordinate);
    let values = E::M * E::N / E::LANES;
    let serial = slot % values + values * (mr + MR * (slot / values));
    let local_id = subgroup * DEFAULT_LANES + lane;
    (local_id / 32 + 8 * (serial % (M / 8))) * D + local_id % 32 + 32 * (serial / (M / 8))
}
#[cfg(clumsy_host)]
pub(crate) fn plan(a: &BackwardArgs, dim: usize, context: &LaunchContext<'_>) -> PlanResult {
    if a.schedule > 1 || !matches!(a.tile_rows, 64 | 128) {
        return Err(LaunchError::InvalidGeometry(
            "unsupported BF16 backward schedule or saved tile rows",
        ));
    }
    let work = u64::from(a.group_count)
        .checked_mul(u64::from(a.key_length).div_ceil(columns(dim) as u64))
        .and_then(|work| work.checked_mul(u64::from(a.heads)))
        .ok_or(LaunchError::ArithmeticOverflow)?;
    if work == 0 {
        return Ok(LaunchDecision::Skip);
    }
    LaunchPlan::subgroups(
        work,
        256 / context.gpu.lanes()?.get(),
        work,
        shared_bytes(dim, a.schedule),
        context,
    )
}

#[cfg(not(clumsy_spirv))]
#[inline(always)]
pub(crate) unsafe fn launch<const ROUND_PROBABILITY: bool>(a: BackwardArgs, dim: usize) {
    #[cfg(any(clumsy_cuda, clumsy_hip))]
    let scratch = unsafe { LaunchShared::<u8>::first(shared_bytes(dim, a.schedule)).view() };
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    let mut storage = crate::Aligned(core::mem::MaybeUninit::<[u8; shared_bytes(128, 1)]>::uninit());
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    let scratch = storage.0.as_mut_ptr().cast::<u8>();
    macro_rules! run {
        ($d:literal, $n:literal, $sa:literal, $ka:literal, $qa:literal, $buffered:literal) => {
            run::<
                $d,
                $n,
                $sa,
                $ka,
                $qa,
                { M / (16 * $sa) },
                { $n / (16 * $ka) },
                { $d / (16 * (W / $ka)) * (16 / E::N) },
                { M / (16 * $qa) },
                { $d / (16 * (W / $qa)) * (16 / E::N) },
                { $n / (W / $sa) / E::N },
                { $d / E::K },
                $buffered,
                ROUND_PROBABILITY,
            >(a, scratch)
        };
    }
    unsafe {
        match (dim, a.schedule) {
            (32, 0) => run!(32, 128, 2, 4, 4, false),
            (32, 1) => run!(32, 128, 2, 4, 4, true),
            (64, 0) => run!(64, 128, 2, 4, 4, false),
            (64, 1) => run!(64, 128, 2, 4, 4, true),
            (128, 0) => run!(128, 64, 4, 2, 2, false),
            (128, 1) => run!(128, 64, 4, 2, 2, true),
            _ => unreachable!(),
        }
    }
}

#[cfg(not(clumsy_spirv))]
struct State<const DR: usize, const MR: usize, const SR: usize, const DK: usize> {
    dk: [<E as MatrixEngine>::Acc<DR>; MR],
    dv: [<E as MatrixEngine>::Acc<DR>; MR],
    v: [<E as MatrixEngine>::B<SR>; DK],
}

#[cfg(not(clumsy_spirv))]
struct ScoreTile<'a, const N: usize> {
    packet: &'a BackwardArgs,
    tile: &'a Tile,
    panel: u32,
    start: u32,
    end: u32,
    scale_log2: f32,
    probability: Scratch<u8>,
    adjoint: Scratch<u8>,
}
#[cfg(not(clumsy_spirv))]
impl<const N: usize> ScoreTile<'_, N> {
    #[inline(always)]
    fn full(&self) -> bool {
        if self.tile.rows != M as u32 || self.start != self.panel || self.end.checked_sub(self.panel) != Some(N as u32)
        {
            return false;
        }
        let Some(last_query) = self.tile.position.checked_add(M as u32 - 1) else {
            return false;
        };
        // end-panel==N proves that the last key and the full key interval fit u32.
        (self.packet.causal == 0 || self.end - 1 <= self.tile.position)
            && (self.packet.window == 0 || self.panel >= last_query.saturating_sub(self.packet.window - 1))
    }
    #[inline(always)]
    fn visible(&self, row: usize, col: usize) -> bool {
        let position = self.panel + col as u32;
        row < self.tile.rows as usize
            && position >= self.start
            && position < self.end
            && (self.packet.causal == 0 || position <= self.tile.position(row as u32))
            && (self.packet.window == 0
                || position >= self.tile.position(row as u32).saturating_sub(self.packet.window - 1))
    }
    #[inline(always)]
    unsafe fn normalize<const FULL: bool, const SA: usize, const SMR: usize, const SR: usize>(
        &self,
        subgroup: u32,
        probability: &mut [<E as MatrixEngine>::Acc<SR>; SMR],
    ) {
        unsafe {
            let column = subgroup as usize / SA * SR * E::N;
            #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
            for (mr, probability) in probability.iter_mut().enumerate() {
                let row = subgroup as usize % SA * 16 + mr * 16 * SA;
                let lse = E::load_rows(
                    #[inline(always)]
                    |r| {
                        if FULL || row + r < self.tile.rows as usize {
                            self.packet
                                .lse
                                .get(self.tile.row_offset((row + r) as u32, self.packet.heads))
                                * core::f32::consts::LOG2_E
                        } else {
                            0.0
                        }
                    },
                );
                E::broadcast_rows::<SR>(
                    probability,
                    lse,
                    #[inline(always)]
                    |x, lse| *x = *x * self.scale_log2 - lse,
                );
                E::for_each_mut::<SR, true>(
                    probability,
                    #[inline(always)]
                    |[r, c], x| {
                        let r = row + r;
                        *x = if FULL || self.visible(r, column + c) {
                            exp2(*x)
                        } else {
                            0.0
                        };
                    },
                );
                E::store_narrowed::<SR, true>(probability, &self.probability, SharedTile::<M, N>, [row, column]);
            }
        }
    }
    #[inline(always)]
    unsafe fn differentiate<const FULL: bool, const ROUND: bool, const SA: usize, const SMR: usize, const SR: usize>(
        &self,
        subgroup: u32,
        dp: &mut [<E as MatrixEngine>::Acc<SR>; SMR],
        probability: &[<E as MatrixEngine>::Acc<SR>; SMR],
    ) {
        unsafe {
            let column = subgroup as usize / SA * SR * E::N;
            #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
            for mr in 0..SMR {
                let row = subgroup as usize % SA * 16 + mr * 16 * SA;
                let delta = E::load_rows(
                    #[inline(always)]
                    |r| {
                        if FULL || row + r < self.tile.rows as usize {
                            self.packet
                                .delta
                                .get(self.tile.row_offset((row + r) as u32, self.packet.heads))
                        } else {
                            0.0
                        }
                    },
                );
                E::broadcast_rows::<SR>(
                    &mut dp[mr],
                    delta,
                    #[inline(always)]
                    |x, d| *x -= d,
                );
                E::for_each_pair_mut::<SR, true>(
                    &mut dp[mr],
                    &probability[mr],
                    #[inline(always)]
                    |[r, c], x, probability| {
                        let probability = if ROUND {
                            BF16::from_f32(probability).to_f32()
                        } else {
                            probability
                        };
                        // A visible zero probability still multiplies dP, preserving NaNs.
                        *x = if FULL || self.visible(row + r, column + c) {
                            probability * *x
                        } else {
                            0.0
                        };
                    },
                );
                E::store_narrowed::<SR, true>(&dp[mr], &self.adjoint, SharedTile::<M, N>, [row, column]);
            }
        }
    }
}

#[cfg(not(clumsy_spirv))]
#[derive(Default)]
struct TouchedRows(u32, u32, u32, u32);
#[cfg(not(clumsy_spirv))]
impl TouchedRows {
    #[inline(always)]
    fn include<const N: usize>(&mut self, panel: u32, start: u32, end: u32) {
        let word = #[inline(always)]
        |index: u32| {
            let low = start.saturating_sub(panel + index * 32).min(32);
            let high = end.saturating_sub(panel + index * 32).min(32);
            (((1u64 << high) - 1) ^ ((1u64 << low) - 1)) as u32
        };
        self.0 |= word(0);
        self.1 |= word(1);
        if N == 128 {
            self.2 |= word(2);
            self.3 |= word(3);
        }
    }
    #[inline(always)]
    fn contains(&self, row: usize) -> bool {
        let word = match row / 32 {
            0 => self.0,
            1 => self.1,
            2 => self.2,
            _ => self.3,
        };
        word & (1 << (row % 32)) != 0
    }
}

#[inline(always)]
#[cfg(not(clumsy_spirv))]
unsafe fn query_tile(a: &BackwardArgs, index: usize, head: u32) -> Tile {
    let parts = a.tile_rows as usize / M;
    let first = (index % parts * M) as u32;
    let saved = a.tiles.offset_elements(index / parts * 6);
    unsafe {
        Tile {
            token: saved.get(0) + first,
            rows: saved.get(1).saturating_sub(first).min(M as u32),
            position: saved.get(3) + first,
            table: saved.get(2) as usize,
            head,
            kv_head: head / (a.heads / a.kv_heads),
            grouped: false,
            first_key: saved.get(4),
            end_key: saved.get(5),
        }
    }
}
#[inline(always)]
#[cfg(not(clumsy_spirv))]
unsafe fn previous_tile<const N: usize>(
    a: &BackwardArgs,
    first: usize,
    end: &mut usize,
    head: u32,
    panel: u32,
) -> Option<(usize, Tile, u32, u32)> {
    while *end > first {
        *end -= 1;
        let tile = unsafe { query_tile(a, *end, head) };
        if tile.rows == 0 {
            continue;
        }
        let (start, finish) = tile.visible_range(a.window, a.causal != 0);
        let start = start.max(panel);
        let finish = finish.min(panel.saturating_add(N as u32));
        if start < finish {
            return Some((*end, tile, start, finish));
        }
    }
    None
}

#[inline(always)]
#[cfg(not(clumsy_spirv))]
unsafe fn stage_query<const D: usize>(a: &BackwardArgs, tile: &Tile, target: Scratch<u8>, gradient: bool) {
    let width = if D >= 64 { 64 } else { 32 };
    let copy = const {
        TiledCopy::<BF16, W, 16>::new([M * (D / if D >= 64 { 64 } else { 32 }), if D >= 64 { 64 } else { 32 }])
    };
    let layout = SharedTile::<M, D>;
    unsafe {
        copy.for_each(
            #[inline(always)]
            |[r, c]| {
                let row = r % M;
                let col = c + r / M * width;
                let destination = target.offset_elements(layout.map_unchecked([row, col]));
                if row < tile.rows as usize && col < a.dim as usize {
                    let (source, strides) = if gradient {
                        (a.grad, [u64::from(a.heads) * u64::from(a.dim), u64::from(a.dim), 1])
                    } else {
                        (a.query, a.query_strides)
                    };
                    source.stage(
                        strides,
                        tile.token(row as u32) as usize,
                        tile.head,
                        a.heads,
                        col as u32,
                        a.dim,
                        destination,
                    );
                } else {
                    destination.cast::<u32>().store([0u32; 4]);
                }
            },
        );
    }
}
#[inline(always)]
#[cfg(not(clumsy_spirv))]
unsafe fn stage_kv<const D: usize, const N: usize>(
    a: &FlashArgs<BF16>,
    tile: &Tile,
    panel: u32,
    start: u32,
    end: u32,
    key: Scratch<u8>,
    value: Scratch<u8>,
) {
    let width = if D >= 64 { 64 } else { 32 };
    let copy = const {
        TiledCopy::<BF16, W, 16>::new([N * (D / if D >= 64 { 64 } else { 32 }), if D >= 64 { 64 } else { 32 }])
    };
    let layout = SharedTile::<N, D>;
    unsafe {
        for operand in 0..2 {
            copy.for_each(
                #[inline(always)]
                |[r, c]| {
                    let row = r % N;
                    let col = c + r / N * width;
                    let position = panel + row as u32;
                    let target =
                        if operand == 0 { key } else { value }.offset_elements(layout.map_unchecked([row, col]));
                    if position >= start && position < end && col < a.dim as usize {
                        let slot = tile.slot(a, position).linear(a.block_size);
                        let source = if operand == 0 { a.key } else { a.value };
                        source.stage(a.key_strides, slot, tile.kv_head, a.kv_heads, col as u32, a.dim, target);
                    } else {
                        target.cast::<u32>().store([0u32; 4]);
                    }
                },
            );
        }
    }
}

#[cfg(not(clumsy_spirv))]
#[inline(always)]
unsafe fn run<
    const D: usize,
    const N: usize,
    const SA: usize,
    const KA: usize,
    const QA: usize,
    const SMR: usize,
    const KMR: usize,
    const DR: usize,
    const QMR: usize,
    const QR: usize,
    const SR: usize,
    const DK: usize,
    const BUFFERED: bool,
    const ROUND_PROBABILITY: bool,
>(
    packet: BackwardArgs,
    scratch: Scratch<u8>,
) {
    const {
        assert!(M == 16 * SA * SMR && N == 16 * KA * KMR);
        assert!(D == (W / KA) * DR * E::N && D == (W / QA) * QR * E::N);
        assert!(M == 16 * QA * QMR && N == (W / SA) * SR * E::N);
    }
    unsafe {
        clumsy_compute::device_assume!(
            execution::local_id_y() == 0 && execution::local_id_z() == 0 && execution::local_id_x() < 256,
            "FA2 backward local ID"
        );
        let width = u64::from(packet.kv_heads) * u64::from(packet.dim);
        let args = FlashArgs::<BF16> {
            query: packet.query,
            key: packet.cache,
            value: packet.cache.offset_elements(packet.value_offset as usize),
            tables: packet.tables,
            tiles: packet.tiles,
            output: Global::new_mut(core::ptr::null_mut()),
            partial: Global::new_mut(core::ptr::null_mut()),
            lse: Global::new_mut(core::ptr::null_mut()),
            query_strides: packet.query_strides,
            key_strides: [width, u64::from(packet.dim), 1],
            value_strides: [width, u64::from(packet.dim), 1],
            tokens: packet.tokens,
            tile_count: packet.tile_count,
            heads: packet.heads,
            kv_heads: packet.kv_heads,
            dim: packet.dim,
            block_size: packet.block_size,
            max_len: packet.key_length,
            splits: 1,
            grouped: 0,
            scale: packet.scale,
            causal: packet.causal,
            window: packet.window,
        };
        let scale_log2 = (f64::from(packet.scale) * core::f64::consts::LOG2_E) as f32;
        let q = scratch;
        let grad = q.offset_elements((if BUFFERED { 2 } else { 1 }) * 2 * M * D);
        let k = grad.offset_elements(2 * M * D);
        let v = k.offset_elements(2 * N * D);
        // V's shared bytes are reused only after every subgroup has retained its fragments.
        let p = v;
        let ds = p.offset_elements(2 * M * N);
        let q_layout = SharedTile::<M, D>;
        let kv_layout = SharedTile::<N, D>;
        let kt_layout = Transposed(kv_layout);
        let ps_layout = SharedTile::<M, N>;
        let pst_layout = Transposed(ps_layout);
        let publication = scratch.cast::<f32>();
        let gradient_copy = const { TiledCopy::<f32, W, 4>::new([N, D]) };
        let panels = packet.key_length.div_ceil(N as u32) as usize;
        let work_count = packet.group_count as usize * panels * packet.heads as usize;
        let parts = packet.tile_rows as usize / M;
        let mut work = execution::workgroup_id_x() as usize;
        while work < work_count {
            let head = (work % packet.heads as usize) as u32;
            let panel = (work / packet.heads as usize % panels * N) as u32;
            let group = work / packet.heads as usize / panels;
            let first = packet.groups.get(group * 2) as usize * parts;
            let mut remaining = packet.groups.get(group * 2 + 1) as usize * parts;
            let Some(mut current) = previous_tile::<N>(&packet, first, &mut remaining, head, panel) else {
                work += execution::num_workgroups_x() as usize;
                continue;
            };
            stage_query::<D>(&packet, &current.1, q, false);
            stage_query::<D>(&packet, &current.1, grad, true);
            stage_kv::<D, N>(&args, &current.1, panel, current.2, current.3, k, v);
            CpAsync::wait_all();
            clumsy_compute::workgroup::shared_barrier();
            let mut state = WorkgroupValue::<_, W>::from_fn(
                #[inline(always)]
                |subgroup| State::<DR, KMR, SR, DK> {
                    dk: core::array::from_fn(
                        #[inline(always)]
                        |_| E::zero::<DR>(),
                    ),
                    dv: core::array::from_fn(
                        #[inline(always)]
                        |_| E::zero::<DR>(),
                    ),
                    v: if DK > 4 {
                        let column = subgroup as usize / SA * SR * E::N;
                        let mut resident = [E::load_b::<SR, true>(&v, kt_layout, [0, column]); DK];
                        #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                        for chunk in 1..DK {
                            resident[chunk] = E::load_b::<SR, true>(&v, kt_layout, [chunk * E::K, column]);
                        }
                        resident
                    } else {
                        core::array::from_fn(
                            #[inline(always)]
                            |chunk| {
                                E::load_b::<SR, true>(&v, kt_layout, [chunk * E::K, subgroup as usize / SA * SR * E::N])
                            },
                        )
                    },
                },
            );
            clumsy_compute::workgroup::shared_barrier();
            let mut touched = TouchedRows::default();
            let mut buffer = 0usize;
            loop {
                let (index, tile, start, end) = &current;
                let query = q.offset_elements(buffer * 2 * M * D);
                touched.include::<N>(panel, *start, *end);
                let score_tile = ScoreTile::<N> {
                    packet: &packet,
                    tile,
                    panel,
                    start: *start,
                    end: *end,
                    scale_log2,
                    probability: p,
                    adjoint: ds,
                };
                let full = score_tile.full();
                state.for_each_mut(
                    #[inline(always)]
                    |subgroup, state| {
                        let column = subgroup as usize / SA * SR * E::N;
                        let mut probability: [<E as MatrixEngine>::Acc<SR>; SMR] = core::array::from_fn(
                            #[inline(always)]
                            |_| E::zero::<SR>(),
                        );
                        // Convert the shared base before mapping fragment offsets so native
                        // matrix loads can reuse lane bases with immediate displacements.
                        let key_load = k.as_ptr();
                        #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                        for chunk in 0..DK {
                            let key = E::load_b::<SR, true>(&key_load, kt_layout, [chunk * E::K, column]);
                            for mr in 0..SMR {
                                let row = subgroup as usize % SA * 16 + mr * 16 * SA;
                                E::accumulate::<SR>(
                                    &mut probability[mr],
                                    E::load_a(&query, q_layout, [row, chunk * E::K]),
                                    key,
                                );
                            }
                        }
                        if full {
                            score_tile.normalize::<true, SA, SMR, SR>(subgroup, &mut probability);
                        } else {
                            score_tile.normalize::<false, SA, SMR, SR>(subgroup, &mut probability);
                        }
                        if packet.requested & 3 != 0 {
                            let mut dp: [<E as MatrixEngine>::Acc<SR>; SMR] = core::array::from_fn(
                                #[inline(always)]
                                |_| E::zero::<SR>(),
                            );
                            #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                            for chunk in 0..DK {
                                for mr in 0..SMR {
                                    let row = subgroup as usize % SA * 16 + mr * 16 * SA;
                                    E::accumulate::<SR>(
                                        &mut dp[mr],
                                        E::load_a(&grad, q_layout, [row, chunk * E::K]),
                                        state.v[chunk],
                                    );
                                }
                            }
                            if full {
                                score_tile.differentiate::<true, ROUND_PROBABILITY, SA, SMR, SR>(
                                    subgroup,
                                    &mut dp,
                                    &probability,
                                );
                            } else {
                                score_tile.differentiate::<false, ROUND_PROBABILITY, SA, SMR, SR>(
                                    subgroup,
                                    &mut dp,
                                    &probability,
                                );
                            }
                        }
                    },
                );
                let next = previous_tile::<N>(&packet, first, &mut remaining, head, panel);
                if BUFFERED {
                    if let Some((_, next, _, _)) = &next {
                        stage_query::<D>(&packet, next, q.offset_elements((1 - buffer) * 2 * M * D), false);
                    }
                    CpAsync::commit_raw();
                }
                clumsy_compute::workgroup::shared_barrier();
                if packet.requested & 4 != 0 {
                    state.for_each_mut(
                        #[inline(always)]
                        |subgroup, state| {
                            let columns = ColumnGroups(subgroup as usize / KA, W / KA);
                            for chunk in 0..M / E::K {
                                let gradient = E::load_b::<DR, false>(&grad, columns.then(q_layout), [chunk * E::K, 0]);
                                for mr in 0..KMR {
                                    let row = subgroup as usize % KA * 16 + mr * 16 * KA;
                                    E::accumulate::<DR>(
                                        &mut state.dv[mr],
                                        E::load_a_transposed(&p, pst_layout, [row, chunk * E::K]),
                                        gradient,
                                    );
                                }
                            }
                        },
                    );
                }
                clumsy_compute::workgroup::shared_barrier();
                if BUFFERED {
                    if let Some((_, next, _, _)) = &next {
                        stage_query::<D>(&packet, next, grad, true);
                    }
                    CpAsync::commit_raw();
                }
                if packet.requested & 1 != 0 {
                    let mut subgroups = WorkgroupValue::<_, W>::from_fn(
                        #[inline(always)]
                        |_| (),
                    );
                    subgroups.for_each_mut(
                        #[inline(always)]
                        |subgroup, _| {
                            let columns = ColumnGroups(subgroup as usize / QA, W / QA);
                            let mut dq: [<E as MatrixEngine>::Acc<QR>; QMR] = core::array::from_fn(
                                #[inline(always)]
                                |_| E::zero::<QR>(),
                            );
                            for chunk in 0..N / E::K {
                                let key = E::load_b::<QR, false>(&k, columns.then(kv_layout), [chunk * E::K, 0]);
                                for (mr, dq) in dq.iter_mut().enumerate() {
                                    let row = subgroup as usize % QA * 16 + mr * 16 * QA;
                                    E::accumulate::<QR>(dq, E::load_a(&ds, ps_layout, [row, chunk * E::K]), key);
                                }
                            }
                            let base = (*index * args.heads as usize + head as usize) * M * D;
                            for (mr, dq) in dq.iter().enumerate() {
                                E::for_each::<QR, true>(
                                    dq,
                                    #[inline(always)]
                                    |coordinate, value| {
                                        packet
                                            .dq_accum
                                            .offset_elements(
                                                base + accumulator_offset::<D, QMR>(subgroup as usize, mr, coordinate),
                                            )
                                            .atomic_rmw(
                                                AtomicOp::Add,
                                                value,
                                                core::sync::atomic::Ordering::Relaxed,
                                                Scope::Device,
                                            );
                                    },
                                );
                            }
                        },
                    );
                }
                if packet.requested & 2 != 0 {
                    state.for_each_mut(
                        #[inline(always)]
                        |subgroup, state| {
                            let columns = ColumnGroups(subgroup as usize / KA, W / KA);
                            for chunk in 0..M / E::K {
                                let query = E::load_b::<DR, false>(&query, columns.then(q_layout), [chunk * E::K, 0]);
                                for mr in 0..KMR {
                                    let row = subgroup as usize % KA * 16 + mr * 16 * KA;
                                    E::accumulate::<DR>(
                                        &mut state.dk[mr],
                                        E::load_a_transposed(&ds, pst_layout, [row, chunk * E::K]),
                                        query,
                                    );
                                }
                            }
                        },
                    );
                }
                clumsy_compute::workgroup::shared_barrier();
                let Some(next) = next else { break };
                if BUFFERED {
                    buffer = 1 - buffer;
                } else {
                    stage_query::<D>(&packet, &next.1, q, false);
                    stage_query::<D>(&packet, &next.1, grad, true);
                }
                let changed = next.2 != current.2 || next.3 != current.3;
                if changed {
                    stage_kv::<D, N>(&args, &next.1, panel, next.2, next.3, k, v);
                }
                CpAsync::wait_all();
                clumsy_compute::workgroup::shared_barrier();
                if changed {
                    state.for_each_mut(
                        #[inline(always)]
                        |subgroup, state| {
                            #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                            for chunk in 0..DK {
                                state.v[chunk] = E::load_b::<SR, true>(
                                    &v,
                                    kt_layout,
                                    [chunk * E::K, subgroup as usize / SA * SR * E::N],
                                );
                            }
                        },
                    );
                    clumsy_compute::workgroup::shared_barrier();
                }
                current = next;
            }
            // Drain a possibly empty final committed group before reusing Q's arena.
            CpAsync::wait_all();
            clumsy_compute::workgroup::shared_barrier();
            #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
            for operand in 0..2 {
                let requested = packet.requested & (2 << operand) != 0;
                if requested {
                    state.for_each_mut(
                        #[inline(always)]
                        |subgroup, state| {
                            let columns = ColumnGroups(subgroup as usize / KA, W / KA);
                            #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                            for mr in 0..KMR {
                                let row = subgroup as usize % KA * 16 + mr * 16 * KA;
                                let gradient = if operand == 0 { &state.dk[mr] } else { &state.dv[mr] };
                                E::for_each::<DR, true>(
                                    gradient,
                                    #[inline(always)]
                                    |[r, c], value| {
                                        publication.set(publication_offset::<D>(row + r, columns.column(c)), value);
                                    },
                                );
                            }
                        },
                    );
                }
                clumsy_compute::workgroup::shared_barrier();
                if requested {
                    gradient_copy.for_each(
                        #[inline(always)]
                        |[row, col]| {
                            if touched.contains(row) && col < args.dim as usize {
                                let slot = current.1.slot(&args, panel + row as u32).linear(args.block_size);
                                let index = (slot * args.heads as usize + head as usize) * args.dim as usize + col;
                                let output = if operand == 0 { packet.dk } else { packet.dv };
                                output.offset_elements(index).atomic_rmw(
                                    AtomicOp::Add,
                                    publication.get(publication_offset::<D>(row, col)),
                                    core::sync::atomic::Ordering::Relaxed,
                                    Scope::Device,
                                );
                            }
                        },
                    );
                }
                clumsy_compute::workgroup::shared_barrier();
            }
            work += execution::num_workgroups_x() as usize;
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct ConvertArgs {
    pub accumulator: Global<f32>,
    pub tiles: Global<u32>,
    pub dq: Global<f32, ReadWrite>,
    pub tile_count: u32,
    pub heads: u32,
    pub dim: u32,
    pub tile_rows: u32,
    pub scale: f32,
}
#[clumsy_compute::kernel(plan)]
fn convert_plan(a: &ConvertArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    if !(1..=128).contains(&a.dim) || !matches!(a.tile_rows, 64 | 128) {
        return Err(LaunchError::InvalidGeometry("unsupported FA2 conversion geometry"));
    }
    let dim = (a.dim as usize).next_power_of_two().max(32);
    let work = u64::from(a.tile_count) * u64::from(a.heads) * u64::from(a.tile_rows / M as u32);
    if work == 0 {
        return Ok(LaunchDecision::Skip);
    }
    LaunchPlan::subgroups(work, 256 / context.gpu.lanes()?.get(), work, M * dim * 4, context)
}
#[clumsy_compute::kernel(launch=convert_plan, shader_exclude="dQ conversion requires the producing BF16 matrix engine's fragment layout")]
/// Restore logical dQ from the FA2 register-order accumulator and scale once.
///
/// # Safety
/// Accumulator covers tile_count*(tile_rows/64)*heads*64*padded_dim initialized
/// F32 elements, produced by preparation/main on this same matrix engine. Tiles
/// partition all logical token rows, with at most tile_rows rows per record.
/// dq covers their dense [tokens,heads,dim] output, disjoint from all inputs.
/// Native launches use 256 work items and the planned shared extent.
pub unsafe fn clumsy_attention_backward_convert(a: ConvertArgs) {
    let dim = (a.dim as usize).next_power_of_two().max(32);
    #[cfg(any(clumsy_cuda, clumsy_hip))]
    let scratch = unsafe { LaunchShared::<f32>::first(M * dim).view() };
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    let mut storage = crate::Aligned(core::mem::MaybeUninit::<[f32; M * 128]>::uninit());
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    let scratch = storage.0.as_mut_ptr().cast::<f32>();
    unsafe {
        match dim {
            32 => convert::<32, 4, 1, { 32 / (W / 4) / E::N }>(a, scratch),
            64 => convert::<64, 4, 1, { 64 / (W / 4) / E::N }>(a, scratch),
            128 => convert::<128, 2, 2, { 128 / (W / 2) / E::N }>(a, scratch),
            _ => unreachable!(),
        }
    }
}
#[cfg(not(clumsy_spirv))]
#[inline(always)]
unsafe fn convert<const D: usize, const QA: usize, const MR: usize, const QR: usize>(
    a: ConvertArgs,
    scratch: Scratch<f32>,
) {
    let parts = a.tile_rows as usize / M;
    let work = a.tile_count as usize * parts * a.heads as usize;
    let mut block = execution::workgroup_id_x() as usize;
    let copy = const { TiledCopy::<f32, W, 16>::new([M, D]) };
    unsafe {
        while block < work {
            let head = block % a.heads as usize;
            let index = block / a.heads as usize;
            let saved = a.tiles.offset_elements(index / parts * 6);
            let first = index % parts * M;
            let token = saved.get(0) as usize + first;
            let rows = (saved.get(1) as usize).saturating_sub(first).min(M);
            let subgroups = WorkgroupValue::<_, W>::from_fn(
                #[inline(always)]
                |_| (),
            );
            subgroups.for_each(
                #[inline(always)]
                |subgroup, _| {
                    let columns = ColumnGroups(subgroup as usize / QA, W / QA);
                    for mr in 0..MR {
                        let row = subgroup as usize % QA * 16 + mr * 16 * QA;
                        E::for_each::<QR, true>(
                            &E::zero::<QR>(),
                            #[inline(always)]
                            |coordinate @ [r, c], _| {
                                let value = a.accumulator.get(
                                    block * M * D + accumulator_offset::<D, MR>(subgroup as usize, mr, coordinate),
                                );
                                scratch.set(publication_offset::<D>(row + r, columns.column(c)), value * a.scale);
                            },
                        );
                    }
                },
            );
            clumsy_compute::workgroup::shared_barrier();
            copy.for_each(
                #[inline(always)]
                |[row, col]| {
                    if row < rows && col < a.dim as usize {
                        let target =
                            a.dq.offset_elements(((token + row) * a.heads as usize + head) * a.dim as usize + col);
                        let values: [f32; 4] = core::array::from_fn(
                            #[inline(always)]
                            |i| scratch.get(publication_offset::<D>(row, col + i)),
                        );
                        if col + 4 <= a.dim as usize && (target.as_ptr() as usize).is_multiple_of(16) {
                            target.store(values);
                        } else {
                            for (i, value) in values.into_iter().enumerate() {
                                if col + i < a.dim as usize {
                                    target.set(i, value);
                                }
                            }
                        }
                    }
                },
            );
            clumsy_compute::workgroup::shared_barrier();
            block += execution::num_workgroups_x() as usize;
        }
    }
}
