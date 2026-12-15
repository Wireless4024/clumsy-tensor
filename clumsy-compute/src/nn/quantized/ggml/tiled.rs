//! 32-lane subgroup integer MMQ scheduling over format-owned cooperative weight staging.
use super::*;
use crate::{
    matrix::i8::I8Tile,
    memory::{
        AsyncCopyTarget,
        support_cp_async,
    },
    workgroup::Workgroup,
};
pub mod weight;
use weight::{
    GroupScale,
    MmqWeight,
    WeightTile,
};

#[cfg(not(clumsy_hip))]
type Tile = I8Tile<8>;
#[cfg(clumsy_hip)]
type Tile = I8Tile<16>;

const WEIGHT_PITCH: u32 = weight::pitch(32);

/// A contiguous share of the tile-major K chunks. K128 schedules 128 values;
/// K256 and K512 share 256-value boundaries, with K512 unrolling two chunks.
/// Only the two tiles cut by a worker boundary can need scratch from this worker.
#[derive(Clone, Copy)]
pub struct StreamK {
    pub chunks: u32,
    pub total: u32,
    pub workers: u32,
}
impl StreamK {
    pub fn new(tiles: u32, k: usize, workers: u32, k_chunk: u32) -> Option<Self> {
        let quantum = match k_chunk {
            128 => 128,
            256 | 512 => 256,
            _ => return None,
        };
        let chunks = u32::try_from(k.div_ceil(quantum)).ok()?;
        let total = tiles.checked_mul(chunks)?;
        (workers > 0 && workers <= total).then_some(Self { chunks, total, workers })
    }
    #[inline(always)]
    fn boundary(self, worker: u32) -> u32 {
        (u64::from(worker) * u64::from(self.total) / u64::from(self.workers)) as u32
    }
    #[inline(always)]
    fn owner(self, chunk: u32) -> u32 {
        (((u64::from(chunk) + 1) * u64::from(self.workers) - 1) / u64::from(self.total)) as u32
    }
    /// The tail of a tile that began on another worker uses slot 0; a tile
    /// that starts here and continues on another worker uses slot 1.
    fn slot(worker: u32, starts_tile: bool) -> usize {
        worker as usize * 2 + usize::from(starts_tile)
    }
}

/// Number of native column fragments per subgroup for a fixed workgroup output shape.
pub const fn token_tiles(rows: u32, tokens: u32) -> usize {
    assert!(matches!((rows, tokens), (64, 16 | 32 | 64) | (128, 32)));
    let column_subgroups = (MMQ_WORKGROUP_SIZE as u32 / 32) / (rows / Tile::ROWS);
    assert!(tokens.is_multiple_of(column_subgroups * Tile::COLS));
    (tokens / (column_subgroups * Tile::COLS)) as usize
}
const fn tile_rows<const TOKENS: u32, const COLS: usize>() -> u32 {
    const {
        let rows = Tile::ROWS * (MMQ_WORKGROUP_SIZE as u32 / 32) / (TOKENS / (COLS as u32 * Tile::COLS));
        assert!(token_tiles(rows, TOKENS) == COLS);
        rows
    }
}
/// Aligned shared scratch in words, including one synchronous or two asynchronous panels.
pub const fn tile_words<B: MmqWeight, const TOKENS: u32, const COLS: usize, Y, S: AsyncCopyTarget<Y>>() -> usize {
    (tile_rows::<TOKENS, COLS>() * B::PITCH + TOKENS * 36 * (1 + support_cp_async::<Y, S>() as u32)) as usize
}

/// # Safety
/// Requires a complete, halfword-aligned `B` block stream and positive K divisible by `B::ITEMS`.
/// `y` is a finished matrix pack with the layout specified by `B::Scale::ACTIVATION`.
/// The output and packed coordinates must fit Matmul32; scratch
/// is 16-byte aligned and contains `tile_words` for this geometry and transport.
/// The workgroup has 256 work items and exclusive use of its async copy groups.
/// `parts` is positive, no larger than the number of 256-value chunks, and
/// `tiles * parts` fits u32 for static split K, whose output holds one F32 plane per part.
/// For Stream-K, `parts` is the worker count, its `StreamK` schedule fits u32,
/// and the pack is followed by two writable F32 tile slots per worker.
/// `STREAM_K` is zero for whole/static tiles or one of 128, 256 and 512.
#[inline(always)]
pub unsafe fn run<
    B: MmqWeight,
    const SPLIT: bool,
    const STREAM_K: u32,
    const TOKENS: u32,
    const TOKEN_TILES: usize,
    Y: Memory<u32, Access = ReadWrite>,
    S: Memory<u32, Access = ReadWrite> + AsyncCopyTarget<Y>,
>(
    args: &Matmul<impl Memory<u8>, impl Memory<u8>, impl Memory<u8, Access: Writable>, impl Memory<u64>>,
    bf16: bool,
    parts: u32,
    y: Y,
    extent: usize,
    scratch: S,
) {
    let workgroup_id = execution::workgroup_id_x();
    let stride = execution::num_workgroups_x();
    // The largest tiles can remain out of line, beyond the shader entry's
    // nonempty-grid check. A zero step cannot start either schedule.
    if stride == 0 {
        return;
    }
    let stop = if STREAM_K != 0 { parts } else { workgroup_id + 1 };
    for worker in (workgroup_id..stop).step_by(stride as usize) {
        if args.rhs.is_aligned_by(4) {
            unsafe {
                product::<B, SPLIT, STREAM_K, TOKENS, TOKEN_TILES, true, _, _>(
                    args, bf16, parts, worker, y, extent, scratch,
                )
            }
        } else {
            unsafe {
                product::<B, SPLIT, STREAM_K, TOKENS, TOKEN_TILES, false, _, _>(
                    args, bf16, parts, worker, y, extent, scratch,
                )
            }
        }
    }
}
// One copy per format, schedule and alignment: a host build with debug
// assertions leaves them unoptimized, as it does `mmvq`.
#[cfg_attr(any(not(debug_assertions), clumsy_device), inline(always))]
#[cfg_attr(all(debug_assertions, clumsy_host), optimize(none))]
unsafe fn product<
    B: MmqWeight,
    const SPLIT: bool,
    const STREAM_K: u32,
    const TOKENS: u32,
    const TOKEN_TILES: usize,
    const ALIGNED: bool,
    Y: Memory<u32, Access = ReadWrite>,
    S: Memory<u32, Access = ReadWrite> + AsyncCopyTarget<Y>,
>(
    args: &Matmul<impl Memory<u8>, impl Memory<u8>, impl Memory<u8, Access: Writable>, impl Memory<u64>>,
    bf16: bool,
    parts: u32,
    worker: u32,
    y: Y,
    extent: usize,
    scratch: S,
) {
    const {
        assert!(matches!(B::ITEMS, 32 | 256) && size_of::<B>() % 2 == 0);
        assert!(B::PITCH == weight::pitch(B::GROUP_VALUES));
        assert!(matches!(STREAM_K, 0 | 128 | 256 | 512) && (!SPLIT || STREAM_K == 0));
    }
    let rows = tile_rows::<TOKENS, TOKEN_TILES>();
    let weight_lookahead = STREAM_K != 128 && B::LOOKAHEAD_64X32 && rows == 64 && TOKENS == 32;
    let row_subgroups = rows / Tile::ROWS;
    let tokens_per_subgroup = TOKEN_TILES as u32 * Tile::COLS;
    let pipelined = support_cp_async::<Y, S>();
    let (n, m) = (args.n as u32, args.m as u32);
    let nr = n.div_ceil(rows);
    let nt = m.div_ceil(TOKENS);
    let matrix = args.n * args.m;
    if nr == 0 || nt == 0 || matrix == 0 || (SPLIT && parts == 0) {
        return;
    }
    let tiles = nr * nt * (args.len / matrix) as u32;
    let ys = scratch.offset_elements((rows * B::PITCH) as usize);
    let words = size_of::<B>() / 2;
    let stride = args.rhs_strides[1] / B::ITEMS * words;
    let chunks = args.k.div_ceil(256);
    let (first, stop, stride_jobs, lo, hi, stream_chunks) = if STREAM_K != 0 {
        let Some(schedule) = StreamK::new(tiles, args.k, parts, STREAM_K) else {
            return;
        };
        if schedule.chunks == 0 {
            return;
        }
        let (lo, hi) = (schedule.boundary(worker), schedule.boundary(worker + 1));
        (
            lo / schedule.chunks,
            hi.div_ceil(schedule.chunks),
            1,
            lo,
            hi,
            schedule.chunks,
        )
    } else {
        (
            worker,
            tiles * if SPLIT { parts } else { 1 },
            execution::num_workgroups_x(),
            0,
            0,
            0,
        )
    };
    let packed_words = || args.len / args.n * (extent / 128) * 36;
    for job in (first..stop).step_by(stride_jobs as usize) {
        let (tile, part, begin, end) = if STREAM_K != 0 {
            let base = job * stream_chunks;
            (
                job,
                0,
                lo.saturating_sub(base) as usize,
                (hi - base).min(stream_chunks) as usize,
            )
        } else if !SPLIT {
            (job, 0, 0, chunks)
        } else {
            let part = job % parts;
            let width = chunks / parts as usize;
            let extra = chunks % parts as usize;
            let begin = part as usize * width + (part as usize).min(extra);
            (
                job / parts,
                part,
                begin,
                begin + width + usize::from((part as usize) < extra),
            )
        };
        let row = tile % nr * rows;
        let token = tile / nr % nt * TOKENS;
        let batch = tile / nr / nt;
        let (_, offset) = unsafe { args.offsets(0, row as usize, batch as usize) };
        let weights = args.rhs.cast::<u16>().offset_elements(offset / B::ITEMS * words);
        let panel_row = batch * (extent / 128) as u32 * m + token;
        // Matmul32 bounds the packed base of a 32-token tile, not its second 16-token half.
        let packed = y;
        let y = y.offset_elements(if TOKENS == 16 {
            panel_row as usize * 36
        } else {
            (panel_row * 36) as usize
        });
        let mut workgroup = Workgroup::<_, MMQ_WORKGROUP_SIZE>::new([[0f32; Tile::CELLS as usize]; TOKEN_TILES]);
        let issue = #[inline(always)]
        |workgroup: &mut Workgroup<[[f32; Tile::CELLS as usize]; TOKEN_TILES], MMQ_WORKGROUP_SIZE>,
                     step: usize,
                     slot: u32| {
            let source = y.offset_elements(step * args.m * 36);
            let dest = ys.offset_elements((slot * TOKENS * 36) as usize);
            workgroup.phase::<MMQ_WORKGROUP_SIZE>(
                #[inline(always)]
                |th, _| {
                    for v in (th.x..TOKENS * 9).step_by(MMQ_WORKGROUP_SIZE) {
                        let t = (v / 9).min(m - token - 1);
                        let src = source.offset_elements(((t * 9 + v % 9) * 4) as usize);
                        unsafe { src.cp_async(&dest.offset_elements((v * 4) as usize), 4) };
                    }
                },
            );
            if pipelined {
                unsafe { crate::memory::CpAsync::commit_raw() };
            }
        };
        if pipelined {
            issue(
                &mut workgroup,
                if STREAM_K == 128 { begin } else { 2 * begin },
                if STREAM_K == 128 { begin as u32 % 2 } else { 0 },
            );
        }
        let weight_tile = #[inline(always)]
        |kb: usize| WeightTile {
            first: weights.offset_elements(kb * (256 / B::ITEMS) * words),
            stride,
            last: n - row - 1,
            rows,
            groups: (args.k / 32 - kb * 8).clamp(B::ITEMS / 32, 8) as u32,
        };
        let unroll = if STREAM_K == 512 { 2 } else { 1 };
        for base in (begin..end).step_by(unroll) {
            #[rustc_unroll(full)]
            for j in 0..unroll {
                let step = base + j;
                if j != 0 && step >= end {
                    break;
                }
                let kb = if STREAM_K == 128 { step / 2 } else { step };
                let src = weight_tile(kb);
                let groups = src.groups;
                if STREAM_K != 128 || step == begin || step % 2 == 0 {
                    workgroup.phase::<MMQ_WORKGROUP_SIZE>(
                        #[inline(always)]
                        |th, _| unsafe {
                            B::stage::<ALIGNED>(src, scratch, th.x, weight_lookahead.then_some(kb == begin));
                        },
                    );
                }
                #[rustc_unroll(full)]
                for i in 0..if STREAM_K == 128 { 1 } else { 2 } {
                    let panel = if STREAM_K == 128 { step as u32 % 2 } else { i };
                    if panel * 4 >= groups {
                        break;
                    }
                    if pipelined {
                        unsafe { crate::memory::CpAsync::wait_group::<0>() };
                    } else {
                        issue(&mut workgroup, 2 * kb + panel as usize, 0);
                    }
                    unsafe { shared_barrier() };
                    // Start the next activation panel transfer before computing, even across weight blocks.
                    let has_next = if STREAM_K == 128 {
                        step + 1 < end
                    } else {
                        (panel == 0 && groups > 4) || kb + 1 < end
                    };
                    if pipelined && has_next {
                        issue(&mut workgroup, 2 * kb + (panel + 1) as usize, 1 - panel);
                    }
                    let ys = if pipelined {
                        ys.offset_elements((panel * TOKENS * 36) as usize)
                    } else {
                        ys
                    };
                    workgroup.phase::<MMQ_WORKGROUP_SIZE>(
                        #[inline(always)]
                        |th, sum| {
                            let local_id = th.x;
                            // Panel 0 looks ahead within this chunk; panel 1 looks into the next.
                            // Never form a source for a panel past the last valid K group.
                            let next_codes = if weight_lookahead && has_next {
                                let next = weight_tile(kb + panel as usize);
                                Some(unsafe { B::prefetch(next, scratch, 1 - panel, local_id) })
                            } else {
                                None
                            };
                            let tile = Tile::for_lane(local_id % 32);
                            let subgroup = local_id / 32;
                            let w =
                                scratch.offset_elements((subgroup % row_subgroups * Tile::ROWS * B::PITCH) as usize);
                            let ys = ys.offset_elements((subgroup / row_subgroups * tokens_per_subgroup * 36) as usize);
                            if matches!(B::FORMAT, crate::encoding::QuantizedFormat::Q6_K) {
                                // Each adjacent pair shares one activation scale. Its two signed
                                // scale-weighted dots fit in i32 (2 * 16 * 32 * 128 * 128).
                                // Apply the half-precision block scale to the bounded integer dot
                                // before the activation scale: the unscaled product can overflow.
                                const P: u32 = weight::pitch(16);
                                #[cfg(not(clumsy_hip))]
                                let a: [_; 4] = core::array::from_fn(|k| unsafe {
                                    tile.load_a::<P>(w.offset_elements((32 * panel + 8 * k as u32) as usize))
                                });
                                #[rustc_unroll(full)]
                                for col in 0..TOKEN_TILES {
                                    let x = ys.offset_elements(col * Tile::COLS as usize * 36);
                                    #[rustc_unroll(full)]
                                    for k in 0..4u32 {
                                        let xq = x.offset_elements((4 + 8 * k) as usize);
                                        #[cfg(not(clumsy_hip))]
                                        let dots = unsafe {
                                            let b = tile.load_b::<36>(xq);
                                            [0, 1].map(|h| Tile::dot_half(a[k as usize], b, h))
                                        };
                                        #[cfg(clumsy_hip)]
                                        let dots = [0, 1].map(|h| unsafe {
                                            tile.product16::<36>(
                                                |r, j| w.get((r * P + 32 * panel + 8 * k + 4 * h + j) as usize),
                                                xq.offset_elements(4 * h as usize),
                                            )
                                        });
                                        #[rustc_unroll(full)]
                                        for i in 0..Tile::CELLS as usize {
                                            let (r, t) = tile.cell(i as u32);
                                            let scales = unsafe { w.get((r * P + 64 + 2 * panel + k / 2) as usize) };
                                            let pair = scales >> (16 * (k % 2));
                                            let dot = dots[0][i] * i32::from(pair as i8)
                                                + dots[1][i] * i32::from((pair >> 8) as i8);
                                            let dx = f32::from_bits(unsafe { x.get((t * 36 + k) as usize) });
                                            let dw = f32::from_bits(unsafe { w.get((r * P + 68) as usize) });
                                            sum[col][i] = core::f32::math::mul_add(dot as f32 * dw, dx, sum[col][i]);
                                        }
                                    }
                                }
                                return;
                            }
                            if B::GROUP_VALUES == 16 {
                                // Constant column and group indices keep CUDA accumulators in registers
                                // and resolve the packed activation scale/sum offsets at compile time.
                                #[cfg_attr(clumsy_cuda, rustc_unroll(full))]
                                for col in 0..TOKEN_TILES {
                                    let acc = &mut sum[col];
                                    let x = ys.offset_elements(col * Tile::COLS as usize * 36);
                                    #[cfg_attr(clumsy_cuda, rustc_unroll(full))]
                                    for s in 0..8 {
                                        let g = 8 * panel + s;
                                        let xq = x.offset_elements((4 + 4 * s) as usize);
                                        let dot = unsafe {
                                            tile.product16::<36>(|r, k| w.get((r * B::PITCH + 4 * g + k) as usize), xq)
                                        };
                                        let sums = if B::Scale::needs_sum16(s) {
                                            unsafe { tile.product16::<36>(|_, _| 0x0101_0101, xq) }
                                        } else {
                                            [0; Tile::CELLS as usize]
                                        };
                                        #[rustc_unroll(full)]
                                        for i in 0..dot.len() {
                                            let (r, t) = tile.cell(i as u32);
                                            let dw = unsafe { w.get((r * B::PITCH + 64 + g) as usize) };
                                            let dx = unsafe {
                                                B::Scale::activation16(x.offset_elements((t * 36) as usize), s, sums[i])
                                            };
                                            let decode = unsafe {
                                                B::Scale::weights(w.offset_elements(((r + 1) * B::PITCH - 4) as usize))
                                            };
                                            acc[i] = decode(dw).add(dot[i], dx, acc[i]);
                                        }
                                    }
                                }
                                return;
                            }
                            #[cfg(clumsy_hip)]
                            #[rustc_unroll(full)]
                            for col in 0..TOKEN_TILES {
                                let mut group = sum[col];
                                let x = ys.offset_elements(col * Tile::COLS as usize * 36);
                                #[rustc_unroll(full)]
                                for k in 0..4 {
                                    let g = panel * 4 + k;
                                    if g >= groups {
                                        break;
                                    }
                                    let dot = unsafe {
                                        tile.product::<WEIGHT_PITCH, 36>(
                                            w.offset_elements((g * Tile::K_WORDS) as usize),
                                            x.offset_elements((4 + k * Tile::K_WORDS) as usize),
                                        )
                                    };
                                    let update = #[inline(always)]
                                    |i: usize, previous: f32| {
                                        let (r, t) = tile.cell(i as u32);
                                        let dw = unsafe { w.get((r * WEIGHT_PITCH + 64 + g) as usize) };
                                        let dx = unsafe { x.get((t * 36 + k) as usize) };
                                        let decode = unsafe {
                                            B::Scale::weights(w.offset_elements(((r + 1) * B::PITCH - 4) as usize))
                                        };
                                        decode(dw).add(dot[i], B::Scale::unpack(dx), previous)
                                    };
                                    // The wave32 fragment has eight values per lane. Fixed indices
                                    // keep them in registers across K groups rather than private scratch.
                                    group = [
                                        update(0, group[0]),
                                        update(1, group[1]),
                                        update(2, group[2]),
                                        update(3, group[3]),
                                        update(4, group[4]),
                                        update(5, group[5]),
                                        update(6, group[6]),
                                        update(7, group[7]),
                                    ];
                                }
                                sum[col] = group;
                            }
                            #[cfg(not(clumsy_hip))]
                            {
                                let a: [_; 4] = core::array::from_fn(
                                    #[inline(always)]
                                    |k| unsafe {
                                        tile.load_a::<WEIGHT_PITCH>(
                                            w.offset_elements((32 * panel + Tile::K_WORDS * k as u32) as usize),
                                        )
                                    },
                                );
                                let scales: [[_; 4]; 2] = core::array::from_fn(
                                    #[inline(always)]
                                    |r| {
                                        let meta = w.offset_elements(
                                            (tile.cell(2 * r as u32).0 * WEIGHT_PITCH + 64 + 4 * panel) as usize,
                                        );
                                        let base = w.offset_elements(
                                            ((tile.cell(2 * r as u32).0 + 1) * WEIGHT_PITCH - 4) as usize,
                                        );
                                        (unsafe { meta.cast::<[u32; 4]>().get(0) })
                                            .map(unsafe { B::Scale::weights(base) })
                                    },
                                );
                                #[rustc_unroll(full)]
                                for col in 0..TOKEN_TILES as u32 {
                                    let x = ys.offset_elements((col * Tile::COLS * 36) as usize);
                                    let group = &mut sum[col as usize];
                                    let mut accumulate = #[inline(always)]
                                    |k: u32| {
                                        let b = unsafe {
                                            tile.load_b::<36>(x.offset_elements((4 + Tile::K_WORDS * k) as usize))
                                        };
                                        let dot = unsafe { Tile::dot(a[k as usize], b) };
                                        let ds: [_; 2] = core::array::from_fn(
                                            #[inline(always)]
                                            |t| {
                                                B::Scale::unpack(unsafe {
                                                    x.get((tile.cell(t as u32).1 * 36 + k) as usize)
                                                })
                                            },
                                        );
                                        #[rustc_unroll(full)]
                                        for i in 0..dot.len() {
                                            group[i] = scales[i / 2][k as usize].add(dot[i], ds[i % 2], group[i]);
                                        }
                                    };
                                    // Constant indices keep fragments out of local memory, including partial K panels.
                                    let count = groups - panel * 4;
                                    accumulate(0);
                                    if count > 1 {
                                        accumulate(1);
                                    }
                                    if count > 2 {
                                        accumulate(2);
                                    }
                                    if count > 3 {
                                        accumulate(3);
                                    }
                                }
                            }
                            if let Some(store) = next_codes {
                                // Only the opposite half is written. The existing workgroup barrier
                                // publishes it before any subgroup consumes the next panel.
                                store();
                            }
                        },
                    );
                    unsafe { shared_barrier() };
                }
            }
        }
        workgroup.phase::<MMQ_WORKGROUP_SIZE>(
            #[inline(always)]
            |th, sum| {
                let local_id = th.x;
                let tile = Tile::for_lane(local_id % 32);
                #[rustc_unroll(full)]
                for (col, group) in sum.iter().enumerate() {
                    let col = col as u32;
                    #[rustc_unroll(full)]
                    for (i, &v) in group.iter().enumerate() {
                        let (r, t) = tile.cell(i as u32);
                        let r = row + (local_id / 32 % row_subgroups) * Tile::ROWS + r;
                        let t = token + (local_id / 32 / row_subgroups) * tokens_per_subgroup + col * Tile::COLS + t;
                        if r < n && t < m {
                            let out = (batch * m + t) * n + r;
                            if STREAM_K != 0 && (begin != 0 || end != stream_chunks as usize) {
                                let slot = StreamK::slot(worker, begin == 0);
                                let index = (slot * TOKENS as usize + (t - token) as usize) * rows as usize
                                    + (r - row) as usize;
                                unsafe { packed.set(packed_words() + index, v.to_bits()) };
                            } else if SPLIT {
                                unsafe {
                                    args.output
                                        .cast::<f32>()
                                        .set(part as usize * args.len + out as usize, v)
                                }
                            } else if bf16 {
                                unsafe { args.output.cast::<BF16>().set(out as usize, BF16::from_f32(v)) }
                            } else {
                                unsafe { args.output.cast::<f32>().set(out as usize, v) }
                            }
                        }
                    }
                }
            },
        );
    }
}

/// Combine only tiles cut by worker boundaries, in increasing K order.
/// # Safety
/// `partial` contains the finished worker slots from `run` with the same
/// geometry; `out` is the disjoint final contiguous F32 or BF16 destination.
pub unsafe fn finish_stream<const ROWS: u32, const TOKENS: u32>(
    m: u32,
    n: u32,
    tiles: u32,
    schedule: StreamK,
    bf16: bool,
    partial: impl Memory<f32>,
    out: impl Memory<u8, Access: Writable>,
) {
    let nr = n.div_ceil(ROWS);
    let nt = m.div_ceil(TOKENS);
    for tile in (execution::workgroup_id_x()..tiles).step_by(execution::num_workgroups_x() as usize) {
        let base = tile * schedule.chunks;
        let first = schedule.owner(base);
        let last = schedule.owner(base + (schedule.chunks - 1));
        if first == last {
            continue;
        }
        let row = tile % nr * ROWS;
        let token = tile / nr % nt * TOKENS;
        let batch = tile / nr / nt;
        for p in (execution::local_id_x()..TOKENS * ROWS).step_by(execution::workgroup_size_x() as usize) {
            let (r, t) = (row + p % ROWS, token + p / ROWS);
            if r < n && t < m {
                let value = |worker| unsafe {
                    partial.get(StreamK::slot(worker, worker == first) * (TOKENS * ROWS) as usize + p as usize)
                };
                let mut v = value(first);
                for worker in first + 1..=last {
                    v += value(worker);
                }
                let idx = ((batch * m + t) * n + r) as usize;
                if bf16 {
                    unsafe { out.cast::<BF16>().set(idx, BF16::from_f32(v)) };
                } else {
                    unsafe { out.cast::<f32>().set(idx, v) };
                }
            }
        }
    }
}
