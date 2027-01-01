//! Parallelize long contractions. One launch writes disjoint F32 planes;
//! the next reads them in a fixed tree.
use super::*;
#[cfg(clumsy_host)]
use clumsy_compute::ops::NumericalPolicy;

type Matrix = GemmArgs<BF16, BF16, f32>;

/// The ordinary entry is always available. Prefer `split` when present
/// and workspace is available; never retry after submitting either pass.
#[cfg(clumsy_host)]
pub struct Bf16Plan<A, O> {
    pub direct: clumsy_compute::TypedKernel<A>,
    pub split: Option<SplitK<O>>,
}

#[cfg(clumsy_host)]
fn split_image<'a, D>(args: &GemmArgs<BF16, BF16, D>, image: Option<&'a HalfImage>) -> Option<&'a HalfImage> {
    // Even eight partitions must each own a full K64 panel.
    image.filter(|_| matches!(NumericalPolicy::default(), NumericalPolicy::Fast) && args.len != 0 && args.k >= 512)
}

// A GEMV preference compares short stacks with direct tiles, not with
// partitioned products. Keep a direct choice even when ranking splits.
#[cfg(clumsy_host)]
fn candidates<'a, D>(
    args: &GemmArgs<BF16, BF16, D>,
    tile: HalfTile,
    image: Option<&'a HalfImage>,
) -> (HalfTile, Option<&'a HalfImage>) {
    let Some(image) = image else { return (tile, None) };
    if args.n == 1 {
        return (tile, None);
    }
    let units = u64::from(image.gpu.compute_unit_count);
    let hip = image.gpu.backend == Backend::Hip;
    // A few lane reductions cost less than a second HIP launch. For
    // long dots, require both inputs to stream K and fewer outputs.
    let stream_k = args.lhs_strides[1] == 1 && args.rhs_strides[0] == 1 && args.rhs_strides[1] > 1;
    if hip && ((stream_k && args.len <= 16 * units) || (args.k < 1024 && args.len <= 64 * units)) {
        return (HalfTile::Vector, None);
    }
    // On small masked grids, four times as many jobs can outweigh the
    // extra reads. In particular, CUDA's 32×32 tile overlaps the two
    // gathers when neither origin supports 16-byte packets.
    let grid = units * (LARGE * LARGE) as u64;
    if matches!(tile, HalfTile::Large) && args.batch_rank == 0 && args.len < 2 * grid {
        let tail = !args.k.is_multiple_of(16);
        let prefer_small = if hip {
            tail && args.rhs_strides[1] == 1
        } else {
            (tail && args.len < grid) || (!args.lhs.is_aligned_by(16) && !args.rhs.is_aligned_by(16))
        };
        if prefer_small {
            return (HalfTile::Small, Some(image));
        }
    }
    (tile, Some(image))
}

/// Select with the actual operand addresses and loaded image. CPU (`None`)
/// and policies other than `Fast` never partition a product across groups.
#[cfg(clumsy_host)]
pub fn select_bf16_f32(args: &Matrix, image: Option<&HalfImage>) -> Bf16Plan<Matrix, Global<f32, ReadWrite>> {
    let gpu = image.map(|i| &i.gpu);
    let splits = split_image(args, image.filter(|i| i.split_bf16_f32));
    let packets = |tile| {
        if args.rhs_strides[0] == 1 && matches!(NumericalPolicy::default(), NumericalPolicy::Fast) {
            packed::bf16_f32(args, Some(image?), tile, 1)
        } else {
            None
        }
    };
    if let Some(plan) = vector_plan::<4, _, _, _>(args, args.output, splits, HalfTile::Vector.bf16_f32(), packets) {
        return plan;
    }
    let tile = half_tile(args, gpu, image.is_none_or(|i| i.wide_bf16_f32));
    let (tile, splits) = candidates(args, tile, splits);
    // For row-major B, prefer full unmasked panels as soon as we'd have
    // enough work for 64×64, even at half as many jobs.
    let tile = match tile {
        HalfTile::Large if splits.is_some() && full_panels(args, Panels::native(TALL, LARGE, gpu)) => HalfTile::Tall,
        _ => tile,
    };
    let packed = packets(tile);
    let split = splits.and_then(|image| SplitK::select::<false, _>(args, args.output, image, packed.is_some()));
    Bf16Plan {
        direct: packed.unwrap_or_else(|| tile.bf16_f32()),
        split,
    }
}

#[cfg(clumsy_host)]
fn bf16_output(args: &Bf16Args) -> Bf16Output {
    Bf16Output {
        values: args.gemm.output,
        n: args.gemm.n,
        bias: args.bias,
        bias_stride: args.bias_stride,
    }
}

/// As [`select_bf16_f32`], rounding once after the optional column bias.
#[cfg(clumsy_host)]
pub fn select_bf16(args: &Bf16Args, image: Option<&HalfImage>) -> Bf16Plan<Bf16Args, Bf16Output> {
    let a = &args.gemm;
    let output = bf16_output(args);
    let splits = split_image(a, image.filter(|i| i.split_bf16));
    if let Some(plan) = vector_plan::<8, _, _, _>(a, output, splits, HalfTile::Vector.bf16(), |tile| {
        packed::bf16(a, image, tile, 1)
    }) {
        return plan;
    }
    let gpu = image.map(|i| &i.gpu);
    let tile = half_tile(a, gpu, image.is_none_or(|i| i.wide_bf16));
    let (tile, splits) = candidates(a, tile, splits);
    let fast = fast_half(a, gpu);
    let (packet_tile, fallback) = match tile {
        HalfTile::Vector if splits.is_some() => (HalfTile::Small, false),
        HalfTile::Small if fast.is_some_and(|g| promote_packet(a, g)) => (HalfTile::Large, false),
        _ if cuda_packet_fallback(a, tile, fast, nn_words(a)) => (HalfTile::Large, true),
        _ => (tile, false),
    };
    let packed = packed::bf16(a, image, packet_tile, if splits.is_some() { 1 } else { 2 });
    // A K32 fallback improves the direct alternative, but doesn't provide
    // the 32² grid of pipelined K64 copies priced against a split.
    let packed_direct = packed.is_some() && !fallback;
    let split = splits.and_then(|image| SplitK::select::<true, _>(a, output, image, packed_direct));
    Bf16Plan {
        direct: packed.unwrap_or_else(|| tile.bf16()),
        split,
    }
}

#[cfg(clumsy_host)]
fn broad_grid(cells: u64, gpu: &Gpu) -> bool {
    gpu.compute_unit_count != 0 && cells > u64::from(gpu.compute_unit_count) * (2 * SMALL * SMALL) as u64
}

#[cfg(clumsy_host)]
fn crosses_sector(base: Global<BF16>, pitch: u32) -> bool {
    !pitch.is_multiple_of(16) || !base.is_aligned_by(32)
}

#[cfg(clumsy_host)]
fn promote_packet(args: &GemmArgs<BF16>, gpu: &Gpu) -> bool {
    let bt = args.rhs_strides[0] == 1;
    let small = packet_panel(gpu, bt, SMALL);
    if args.m.min(args.n) == 1 || small.stages == 1 || !broad_grid(args.len, gpu) {
        return false;
    }
    // The 32² tile can stage three K64 panels at once. Beyond that,
    // reusing the staged inputs pays sooner if rows straddle sectors.
    // With whole sectors, keep the extra jobs for twice as much K.
    let a_crosses = crosses_sector(args.lhs, args.lhs_strides[0]);
    let b_crosses = crosses_sector(args.rhs, args.rhs_strides[usize::from(bt)]);
    let panels = if a_crosses || b_crosses { 4 } else { 8 };
    if args.k < panels * small.depth as u32 {
        return false;
    }
    // With word copies of B, keep the deeper K panels through three
    // rounds if there's only one column of large tiles, or if the last
    // is short and A already reads whole sectors.
    if !bt
        && nn_words(args)
        && args.k.is_multiple_of(small.depth as u32)
        && small.tiles(args.m, args.n) <= 3 * u64::from(gpu.compute_unit_count)
    {
        return args.n > LARGE as u32 && (args.n.is_multiple_of(LARGE as u32) || a_crosses);
    }
    true
}

// The unsplit grid and the finish grid are independent of plane storage.
#[cfg(clumsy_host)]
const GROUPS_PER_UNIT: u32 = 4;

#[cfg(clumsy_host)]
fn cell_budget<D>(a: &GemmArgs<BF16, BF16, D>, units: u64) -> u64 {
    // Six 32² F32 tiles per unit for one matrix; batches and vectors
    // keep the four-tile allowance. Only real cells occupy storage.
    let tiles = if a.batch_rank == 0 && a.m.min(a.n) > 1 { 6 } else { 4 };
    units * (SMALL * SMALL) as u64 * tiles
}

#[cfg(clumsy_host)]
type Worker = clumsy_compute::TypedKernel<PartialArgs>;

#[cfg(clumsy_host)]
fn packet_panel(gpu: &Gpu, bt: bool, cols: usize) -> Panels {
    packed::panels(gpu.backend == Backend::Cuda, bt, SMALL, cols)
}

#[cfg(clumsy_host)]
fn can_pair(gpu: &Gpu) -> bool {
    gpu.backend == Backend::Hip
}

#[cfg(clumsy_host)]
fn nn_words<D>(args: &GemmArgs<BF16, BF16, D>) -> bool {
    !(args.n | args.rhs_strides[0]).is_multiple_of(8)
}

// Rank only whole-panel copies here. BT has a separate entry for word
// copies, whereas the ordinary NN entry chooses its own copy width.
#[cfg(clumsy_host)]
fn packet_worker<D>(
    args: &GemmArgs<BF16, BF16, D>,
    image: &HalfImage,
    panel: Panels,
    parts: u32,
    prefer_words: bool,
) -> Option<(Worker, bool)> {
    let bt = args.rhs_strides[0] == 1;
    if !prefer_words && image.split_packed_bf16_f32 && packed::eligible(args, parts, panel, false) {
        Some((clumsy_gemm_bf16_f32_packed_parts::TYPED, !bt && nn_words(args)))
    } else if bt && image.split_bt && packed::eligible(args, parts, panel, true) {
        Some((BT_PARTS, true))
    } else {
        None
    }
}

// On a single row or column there's no second use of the large operand to
// amortize the padded tile. Rank the worker and the partition count together:
// in particular, pairing columns doubles the work per job and halves the grid.
#[cfg(clumsy_host)]
fn vector_plan<const MAX: u32, D, A, O>(
    args: &GemmArgs<BF16, BF16, D>,
    output: O,
    image: Option<&HalfImage>,
    gemv: clumsy_compute::TypedKernel<A>,
    packets: impl FnOnce(HalfTile) -> Option<clumsy_compute::TypedKernel<A>>,
) -> Option<Bf16Plan<A, O>> {
    let image = image?;
    let bt = args.rhs_strides[0] == 1;
    if args.m.min(args.n) != 1
        || args.batch_rank != 0
        || args.len != u64::from(args.m) * u64::from(args.n)
        || args.lhs_strides[1] != 1
        || (!bt && (args.n == 1 || args.rhs_strides[1] != 1))
    {
        return None;
    }
    let gpu = &image.gpu;
    let units = u64::from(gpu.compute_unit_count);
    let general = Panels::native(SMALL, SMALL, Some(gpu));
    let tiles = jobs(args, general).ok()?;
    if tiles > u64::from(GROUPS_PER_UNIT) * units {
        return None;
    }
    // At most 32 real cells per tile: even eight planes fit the same budget.
    let small = packet_panel(gpu, bt, SMALL);
    let pitch = if args.n == 1 {
        args.lhs_strides[0]
    } else {
        args.rhs_strides[usize::from(bt)]
    };
    let crosses = bt && args.n > 1 && crosses_sector(args.rhs, pitch);
    let rounds = tiles as f32 / units as f32;
    // Count independent tiles of transposed B before splitting. A single
    // column streams A instead; a broadcast reuses just one B row.
    let bt_rounds = if bt && args.n > 1 && pitch != 0 { rounds } else { 0.0 };
    // Count the useful B payload once, not once per plane. Broadcast or
    // overlapping rows don't create that many independent reads.
    let nn_bytes = if !bt && pitch >= args.n {
        args.n as f32 * args.k as f32 * size_of::<BF16>() as f32
    } else {
        0.0
    };
    // On pipelined NN copies, wider grids lose the benefit of splitting
    // sooner as B outgrows L2. Use the extra rounds *before* splitting.
    // This is a fitted crossover, not a prediction of cache residency.
    let nn_pressure = if nn_bytes > 0.0 && small.stages > 1 && tiles > units && gpu.l2_bytes != 0 {
        ((nn_bytes / gpu.l2_bytes as f32 - 1.0) * (rounds - 1.0)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    // Each strip divides its 32 lanes across `columns` independent sums.
    // Include the initial loads and the final shuffle tree even on tiny grids.
    let layout = vector::Layout::new(args);
    let columns = layout.columns::<BF16>();
    let groups = layout.jobs(1, columns) as f32 / units as f32;
    let mut strips = (groups + 2.0).max(3.0);
    if args.rhs_strides[0] > 1 {
        // The same 32 lanes now read eight 8-byte fragments of different
        // B rows. Once the grid fills, charge the estimated relative cost
        // of sustaining those loads, not just the wait for the first ones.
        strips = strips.max(1.6 * groups);
    }
    let mut best = args.k as f32 * columns as f32 * strips + 1024.0;
    let direct_words = if bt {
        !args.k.is_multiple_of(small.depth as u32) || !pitch.is_multiple_of(8)
    } else {
        nn_words(args)
    };
    let word_rate = if bt_rounds > 0.0 && direct_words {
        // Eight GEMV groups cover one 32-column tile. Beyond the first
        // round, charge setup per group and the less overlapped remainder
        // of the unrolled K loop (eight steps of 32 lanes).
        best += (128.0 + (args.k % 256) as f32) * (groups - 8.0).max(0.0);
        // Sustained word-copy cost grows over the first MiB of B per
        // unit. This is a fitted rate, not a cache capacity.
        let terms = args.n as f32 * args.k as f32 / units as f32;
        9.0 * (terms / 524_288.0).min(1.0)
    } else {
        0.0
    };

    // Relative costs calibrated against complete operations, in units of a
    // streaming GEMV group's K term. Take the greater of a single job's
    // dependent chain and sustained work per unit. On pipelined BT copies
    // the unsplit grid can already hide part of the last round's idle time.
    // Estimate one round per stage before another batch pays the full tail;
    // this is a measured crossover, not a residency limit.
    let coverage = if bt_rounds <= small.stages as f32 {
        bt_rounds.max(1.0)
    } else {
        1.0
    };
    let steps = args.k.div_ceil(16);
    let cost = |p: Panels, parts: u32, (chain, issue, tail): (f32, f32, f32)| {
        let jobs = p.tiles(args.m, args.n) * u64::from(parts);
        let longest = steps.div_ceil(parts) as f32;
        let work = if !bt && p.stages == 1 {
            // K16 divides the actual steps across planes. A packed split
            // can end every plane with a short synchronous panel instead.
            let issued = if p.depth == 16 {
                tiles as f32 * steps as f32
            } else {
                jobs as f32 * longest
            };
            (chain * longest).max(issue * issued / units as f32)
        } else {
            let idle = jobs.next_multiple_of(units) - jobs;
            let exposed = jobs as f32 + idle as f32 * (p.stages - 1) as f32 / p.stages as f32 / coverage;
            chain.max(issue * exposed / units as f32) * longest
        };
        // Only the last column tile pays the mask cost, once per K step.
        let work = (work + tail * longest) * 16.0;
        if parts == 1 {
            return work;
        }
        // Charge submission of the finish once, then group setup and real
        // plane traffic separately. The fixed weights fit whole operations
        // on pipelined and synchronous images, not isolated launch times.
        let launch = if small.stages > 1 { 2048.0 } else { 8192.0 };
        let planes = args.len as f32 * parts as f32 / SMALL as f32;
        work + launch + 256.0 * (jobs as f32 + planes) / units as f32
    };
    // Synchronous copy_row_words needs separate half loads for an odd column.
    let packet_tail = if !bt && small.stages == 1 && !args.n.is_multiple_of(2) {
        4.0
    } else {
        0.0
    };
    let packet_cost = |p, parts, words| {
        let (chain, mut issue) = copy_cost(p, parts, bt, bt_rounds, pitch, crosses, words);
        // Packed jobs interleave the planes of each column tile. Price
        // each independent stream of four-byte copies against GEMV.
        if words {
            issue *= 1.0 + nn_pressure * parts as f32;
        }
        // BT splits shorten the chain but still stream B once. Charge
        // only the excess over the rate already priced into this worker.
        let excess = (word_rate - issue).max(0.0) * bt_rounds * args.k as f32;
        cost(p, parts, (chain, issue, packet_tail)) + excess
    };
    // A single column already streams A once, without a padded tile. Only
    // extra parallelism along K can justify switching away from that fallback.
    let mut direct = gemv;
    if args.n > 1
        && let Some(kernel) = packets(HalfTile::Small)
    {
        let score = packet_cost(small, 1, direct_words);
        if score < best {
            direct = kernel;
            best = score;
        }
    }
    let edge = image.split_edges && edges(args, small);
    let prefer_words = crosses && small.depth == 64 && image.split_bt;
    let paired = (can_pair(gpu) && args.n > SMALL as u32).then(|| packet_panel(gpu, bt, LARGE));
    let general_cost = (!bt).then(|| {
        let wide = |base: Global<BF16>, pitch: u32| base.is_aligned_by(16) && pitch.is_multiple_of(8);
        let wide_b = wide(args.rhs, pitch);
        let sync = general.stages == 1;
        let issue = if sync {
            // As the stream grows, even aligned K16 copies approach the
            // synchronous K32 issue cost. Fit the rate per MiB of B per unit.
            let mib = nn_bytes / (1_048_576.0 * units as f32);
            (8.5 * mib).clamp(if wide_b { 7.0 } else { 9.0 }, 10.0)
        } else if wide_b {
            // Unlike packed splits, adjacent jobs read adjacent tiles in
            // one plane. Price full 16-byte copies separately from the tail.
            12.0 / (1.0 + nn_pressure)
        } else if !wide(args.lhs, args.lhs_strides[0]) {
            // The two-slot loop in `product` overlaps both gathers.
            14.0
        } else {
            18.0
        };
        // A short B tile forces a gather even with aligned rows. Only the
        // synchronous gather pays extra if the full tiles already gather.
        let masked = (sync || wide_b) && !args.n.is_multiple_of(SMALL as u32);
        (40.0, issue, if masked { 14.0 } else { 0.0 })
    });
    let mut choice = None;
    for parts in [2, 4, 8] {
        if parts > MAX {
            break;
        }
        let mut offer = |p: Panels, worker, score| {
            if score < best {
                best = score;
                choice = Some((parts, p.cols, worker));
            }
        };
        if let Some((worker, words)) = packet_worker(args, image, small, parts, prefer_words) {
            offer(small, worker, packet_cost(small, parts, words));
        } else if edge {
            let score = packet_cost(small, parts, true);
            offer(small, clumsy_gemm_bf16_f32_edge_parts::TYPED, score);
        }
        if let Some(pair) = paired
            && let Some((worker, words)) = packet_worker(args, image, pair, parts, false)
        {
            offer(pair, worker, packet_cost(pair, parts, words));
        }
        if let Some(rates) = general_cost {
            let score = cost(general, parts, rates);
            offer(general, clumsy_gemm_bf16_f32_parts::TYPED, score);
        }
    }
    let split = choice.and_then(|(parts, cols, worker)| SplitK::new(args, output, parts, cols, worker));
    Some(Bf16Plan { direct, split })
}

// (Serial K cost per job, sustained cost per job) relative to a GEMV group.
// K16 and K32 stage synchronously. The K64 pipeline overlaps wide copies,
// but loses much of that advantage on narrower copies or split sectors.
#[cfg(clumsy_host)]
fn copy_cost(p: Panels, parts: u32, bt: bool, bt_rounds: f32, pitch: u32, crosses: bool, words: bool) -> (f32, f32) {
    let staggered = !pitch.is_multiple_of(16);
    match (p.cols, p.depth, bt) {
        (LARGE, _, true) => {
            // Paired K32 jobs reuse A but stream twice as many B rows.
            // Repeated offsets within 1 KiB, especially 4 KiB, cost more
            // as the grid grows, even with whole, aligned partitions.
            let pressure = if pitch.is_multiple_of(2048) {
                3.0
            } else if pitch.is_multiple_of(512) {
                0.5
            } else {
                0.0
            };
            (if staggered { 20.0 } else { 14.0 }, 10.0 + pressure * bt_rounds)
        }
        (LARGE, _, false) => (24.0, 15.0),
        // The synchronous K16 chain is longer when B rows start at
        // different offsets within 32 bytes. Splitting changes the chain
        // but not the rate once enough independent loads are in flight.
        (_, 16, _) if bt_rounds > 0.0 && staggered => (if parts == 1 { 30.0 } else { 28.0 }, 7.0),
        (_, 16, _) => {
            let chain = if bt_rounds > 0.0 && parts > 1 { 24.0 } else { 20.0 };
            (chain, if pitch.is_multiple_of(2048) { 9.0 } else { 6.0 })
        }
        (_, 32, _) => (20.0, 10.0),
        // A narrow NN pitch staggers the word loads on successive rows.
        // More jobs can hide this wait; price stream pressure separately.
        (_, _, false) if !pitch.is_multiple_of(8) => (20.0, 9.0),
        _ if words => (16.0, if bt { 10.0 } else { 9.0 }),
        _ if crosses => (16.0, 12.0),
        _ => (8.0, if bt { 6.0 } else { 5.0 }),
    }
}

/// A split of the given views, including all original batch axes.
#[cfg(clumsy_host)]
#[derive(Clone, Copy)]
pub struct SplitK<O> {
    /// First pass for the selected views and image. Launch before the matching sum.
    pub partial: clumsy_compute::TypedKernel<PartialArgs>,
    packet: PartialArgs,
    output: O,
}

#[cfg(clumsy_host)]
impl<O> SplitK<O> {
    fn select<const STORE_BF16: bool, D>(
        args: &GemmArgs<BF16, BF16, D>,
        output: O,
        image: &HalfImage,
        packed_direct: bool,
    ) -> Option<Self> {
        let gpu = &image.gpu;
        let panels = Panels::native(SMALL, SMALL, Some(gpu));
        let units = u64::from(gpu.compute_unit_count);
        let cell_budget = cell_budget(args, units);
        if args.m == 1 || args.len > cell_budget / 2 {
            return None;
        }
        let tiles = jobs(args, panels).ok()?;
        if tiles > u64::from(GROUPS_PER_UNIT) * units {
            return None;
        }
        let sparse = tiles <= units / 2;
        let thin = tiles <= units / 4;
        let bt = args.rhs_strides[0] == 1;
        let panel = |cols| packet_panel(gpu, bt, cols);
        let edge = image.split_edges && edges(args, panel(SMALL));
        let packets = |parts| packet_worker(args, image, panel(SMALL), parts, false).is_some();
        let whole_halves = packets(2);
        let staged = edge || whole_halves;
        let pipelined = panel(SMALL).stages > 1;
        let broad = broad_grid(args.len, gpu);
        let columns = args.n.div_ceil(SMALL as u32);
        let pairs = columns.is_multiple_of(2);
        let saves_two_reads = columns >= 4;

        // F32 output also has direct BT packets for short K panels. A
        // broad grid can hide those copies. Synchronous splits can still
        // pair columns and copy words, even for relatively short dots.
        let prefer_direct = if !packed_direct || STORE_BF16 {
            packed_direct
        } else if pipelined {
            broad || args.k < 1024 || (args.k < 4096 && packed::eligible(args, 1, panel(SMALL), false))
        } else {
            broad
                && args.k < 2048
                && (args.k < 1024
                    || !packet_worker(args, image, panel(LARGE), 2, false).is_some_and(|(_, words)| words))
        };
        if !staged && (prefer_direct || (pipelined && broad)) {
            return None;
        }

        // Complete BT strips keep every gather lane busy. Once the
        // third round is half full, splitting adds traffic to the same
        // strided reads. For masked copies, keep direct packets on an
        // odd strip count when halves can't both use whole panels.
        let full_bt = bt && args.batch_rank == 0 && args.m >= SMALL as u32 && args.n.is_multiple_of(SMALL as u32);
        if full_bt && 2 * tiles >= 5 * units && !whole_halves && (!edge || (packed_direct && !pairs)) {
            return None;
        }
        let a_crosses = crosses_sector(args.lhs, args.lhs_strides[0]);
        let b_pitch = args.rhs_strides[usize::from(bt)];
        let b_crosses = crosses_sector(args.rhs, b_pitch);
        // A K64 row starting halfway through a 32-byte sector costs extra
        // L2 reads. Only the split can switch a wide BT copy to words.
        let bt_words = bt && pipelined && image.split_bt && args.m.min(args.n) >= SMALL as u32 && b_crosses;
        let wave = |parts| can_pair(gpu) && image.split_wave && gpu.subgroup_size == 32 && wave_eligible(args, parts);
        let paired = |parts| packet_worker(args, image, panel(LARGE), parts, false).map(|(worker, _)| worker);

        // A grid of whole 16×16 tiles per plane can keep halves busy
        // without staging four masked planes. For NN the lane exchanges
        // only pay when a 32×32 tile would also compute padding.
        let wave_halves = args.len >= units * (NARROW * NARROW) as u64
            && (bt || !(args.m | args.n).is_multiple_of(SMALL as u32))
            && wave(2)
            && !wave(4);

        // Five rounds of quarters shorten three rounds of halves. Only
        // pay for this on staggered B rows spanning more than a pair of
        // tiles. Don't introduce a K tail just to save one round.
        let staggered_words = pipelined && edge && b_crosses;
        let word_quarters = staggered_words
            && columns > 2
            && args.k >= 2048
            && tiles > units
            && 4 * tiles <= 5 * units
            && (!whole_halves || packets(4));

        // Just into a third direct round, halves can shorten the long
        // word-copy loop. Unlike quarters vs halves, this adds a finish
        // launch: require a B pitch that rules out wide copies and no
        // more than half a fifth round of jobs.
        let word_halves = staggered_words
            && !b_pitch.is_multiple_of(8)
            && args.k >= 4096
            && tiles > 2 * units
            && 4 * tiles <= 9 * units;

        // A short dot rarely repays the second launch. For long dots a
        // full grid can hide wide pipelined copies. If splitting can also
        // save sector reads, keep it through two direct rounds.
        if prefer_direct && !word_quarters && !word_halves {
            let limit = if args.k < 1024 {
                units / 4
            } else if args.k < 2048 {
                // Synchronous copies still expose the full K chain on
                // a single row of tiles. Wave halves can skip staging.
                if !pipelined && (args.m <= SMALL as u32 || wave_halves) {
                    units
                } else {
                    units / 2
                }
            } else if !pipelined {
                // An unpaired NN column still needs a full A panel.
                // Require two saved reads and long enough dots to pay
                // for a second launch when direct copies are wide.
                let reuse = pairs || (saves_two_reads && (args.k > 2048 || nn_words(args)));
                if !bt && broad && !reuse {
                    return None;
                }
                3 * units
            } else if args.m < SMALL as u32 || bt_words {
                2 * units
            } else if !bt && nn_words(args) {
                // Both choices copy words. Four rounds of halves would
                // take as many K steps as two rounds of direct tiles.
                3 * units / 2
            } else {
                units
            };
            if tiles > limit {
                return None;
            }
        }

        // Above one square grid, compare whole pairs before ruling out
        // quarters. Count a short final pair as a job, but not as storage.
        // Three rounds beat two rounds of halves. Narrow BT copies can
        // also use a fourth round to overlap more loads. Keep waves when
        // they can avoid padding an entire grid of short rows.
        let four_fit = args.len <= cell_budget / 4;
        if four_fit && can_pair(gpu) && tiles > units && args.k > 2048 {
            let rounds = if bt && !b_pitch.is_multiple_of(8) { 4 } else { 3 };
            if 4 * panel(LARGE).tiles(args.m, args.n) <= rounds * units
                && (args.n >= LARGE as u32 || !wave(2))
                && let Some(worker) = paired(4)
            {
                return Self::new(args, output, 4, LARGE, worker);
            }
        }

        // Register tiles already expose four times as many jobs. Gathers
        // and synchronous K16 tails benefit from more planes instead.
        let long_sync = !pipelined && args.k >= 4096 && ((!bt && pairs) || !wave(4));
        let quarters = if !staged {
            // With full BT strips, stop doubling once halves supply
            // three rounds. A partial strip leaves lanes idle.
            tiles <= units || (!pipelined && (!full_bt || 2 * tiles < 3 * units))
        } else if pipelined {
            sparse || (args.k > 2048 && 4 * tiles <= 3 * units) || word_quarters
        } else if tiles <= units {
            sparse || !(bt && args.k < 1024 && wave(2))
        } else {
            // Above two square tiles per CU, halves already give the
            // masked K16 worker more than four groups per CU.
            bt && args.k > 2048 && !whole_halves && tiles <= 2 * units
        };
        let mut parts = if STORE_BF16 && (thin || (sparse && (!staged || long_sync))) {
            8
        } else if quarters && four_fit && !wave_halves {
            4
        } else {
            2
        };
        debug_assert!(args.len * u64::from(parts) <= cell_budget);

        // With few rows, most traffic is B. Keep whole row-major copies
        // rather than introduce a gather at the end of each partition.
        let short_rows = !bt && args.m < SMALL as u32;
        let prefer_whole = pipelined && (short_rows || (!a_crosses && !b_crosses)) && tiles * u64::from(parts) > units;
        while parts > 2 && staged && !packets(parts) {
            if edge
                && !(prefer_whole
                    && image.split_packed_bf16_f32
                    && packed::eligible(args, parts / 2, panel(SMALL), false))
            {
                break;
            }
            parts /= 2;
        }
        let groups = tiles * u64::from(parts);

        // Above three quarters of an unsplit round, B alone supplies enough pressure.
        // Smaller grids need sector crossings on A too and enough split
        // jobs to hide the extra copy instructions.
        let prefer_words = bt_words
            && (4 * tiles > 3 * units || (a_crosses && (2 * groups > 3 * units || well_filled(groups, units))));
        // With more than four rounds even the masked word loop can
        // amortize its extra instructions and avoid wide sector reads.
        let prefer_edge = staggered_words && groups > 4 * units;
        let can_wave = wave(parts);
        let prefer_wave = can_wave && args.n < LARGE as u32 && args.rhs_strides[0] == args.n && args.k / parts >= 1024;
        let share_a = if bt {
            // Pairing halves the number of K panels (K32 vs K16).
            // Even against register tiles, two grids of real cells can
            // feed pairs with one column left over if they save two reads.
            (!can_wave && columns > 1) || (saves_two_reads && broad)
        } else {
            // Save at least two A reads per row and fill a grid of pairs
            // with real cells before paying for an unpaired column.
            saves_two_reads && args.len * u64::from(parts) >= units * (SMALL * LARGE) as u64
        };
        let (cols, partial) = if can_pair(gpu)
            && !prefer_wave
            && ((pairs && groups >= 3 * units) || share_a)
            && let Some(worker) = paired(parts)
        {
            (LARGE, worker)
        } else if can_wave {
            (NARROW, clumsy_gemm_bf16_f32_wave_parts::TYPED)
        } else if !prefer_edge && let Some((worker, _)) = packet_worker(args, image, panel(SMALL), parts, prefer_words)
        {
            (SMALL, worker)
        } else if edge {
            (SMALL, clumsy_gemm_bf16_f32_edge_parts::TYPED)
        } else if image.split_bt && odd_columns(args, panel(SMALL)) {
            // Substitute for the general worker only after choosing its K16
            // boundaries. The aligned-packet cost model would change the tree.
            (SMALL, BT_PARTS)
        } else {
            (SMALL, clumsy_gemm_bf16_f32_parts::TYPED)
        };
        Self::new(args, output, parts, cols, partial)
    }

    fn new<D>(
        args: &GemmArgs<BF16, BF16, D>,
        output: O,
        parts: u32,
        cols: usize,
        partial: clumsy_compute::TypedKernel<PartialArgs>,
    ) -> Option<Self> {
        let cells = usize::try_from(args.len.checked_mul(u64::from(parts))?).ok()?;
        core::alloc::Layout::array::<f32>(cells).ok()?;
        Some(Self {
            partial,
            output,
            packet: PartialArgs {
                matrix: Matrix {
                    lhs: args.lhs,
                    rhs: args.rhs,
                    output: Global::new_mut(core::ptr::null_mut()),
                    axes: args.axes,
                    len: args.len,
                    m: args.m,
                    n: args.n,
                    k: args.k,
                    batch_rank: args.batch_rank,
                    lhs_strides: args.lhs_strides,
                    rhs_strides: args.rhs_strides,
                },
                parts,
                cols: cols as u32,
            },
        })
    }

    /// Worker width and plane count distinguish launches of the same entry.
    pub fn geometry(&self) -> (u32, u32) {
        (self.packet.cols, self.packet.parts)
    }

    /// Number of F32 elements, not bytes. No initialization is needed.
    pub fn scratch_len(&self) -> usize {
        self.packet.matrix.len as usize * self.packet.parts as usize
    }

    /// Bind both passes to the same exclusive temporary storage. Launch
    /// `self.partial` then `clumsy_gemm_sum_f32` or `clumsy_gemm_sum_bf16` in order.
    pub fn bind(self, scratch: *mut f32) -> (PartialArgs, SumArgs<O>) {
        let mut packet = self.packet;
        let sum = SumArgs {
            source: Global::new(scratch),
            output: self.output,
            len: packet.matrix.len,
            parts: packet.parts,
        };
        packet.matrix.output = Global::new_mut(scratch);
        (packet, sum)
    }
}

/// Rebuild only supported plane counts. Never copy a cached count or width
/// into `PartialArgs`: both device passes rely on the same bounded geometry.
#[cfg(clumsy_host)]
fn workers<'a, D, O: Copy>(
    a: &'a GemmArgs<BF16, BF16, D>,
    output: O,
    image: &'a HalfImage,
    parts: u32,
    enabled: bool,
) -> impl Iterator<Item = SplitK<O>> {
    let gpu = &image.gpu;
    let units = u64::from(gpu.compute_unit_count);
    let bt = a.rhs_strides[0] == 1;
    let allowed = enabled
        && split_image(a, Some(image)).is_some()
        && a.len <= cell_budget(a, units) / u64::from(parts)
        && jobs(a, Panels::native(SMALL, SMALL, Some(gpu))).is_ok_and(|n| n <= u64::from(GROUPS_PER_UNIT) * units);
    let packets = |cols, bt_only| {
        (cols == SMALL || can_pair(gpu))
            && (if bt_only {
                image.split_bt && bt
            } else {
                image.split_packed_bf16_f32
            })
            && split_packets(a, parts, packet_panel(gpu, bt, cols), bt_only)
    };
    allowed
        .then(|| {
            [
                (packets(SMALL, false), SMALL, clumsy_gemm_bf16_f32_packed_parts::TYPED),
                (packets(SMALL, true), SMALL, BT_PARTS),
                (
                    image.split_edges && edges(a, packet_panel(gpu, bt, SMALL)),
                    SMALL,
                    clumsy_gemm_bf16_f32_edge_parts::TYPED,
                ),
                (packets(LARGE, false), LARGE, clumsy_gemm_bf16_f32_packed_parts::TYPED),
                (packets(LARGE, true), LARGE, BT_PARTS),
                (
                    image.split_wave && can_pair(gpu) && gpu.subgroup_size == 32 && wave_eligible(a, parts),
                    NARROW,
                    clumsy_gemm_bf16_f32_wave_parts::TYPED,
                ),
                (true, SMALL, clumsy_gemm_bf16_f32_parts::TYPED),
            ]
        })
        .into_iter()
        .flatten()
        .filter_map(move |(ok, cols, worker)| {
            if ok {
                SplitK::new(a, output, parts, cols, worker)
            } else {
                None
            }
        })
}

#[cfg(clumsy_host)]
pub fn splits_bf16<'a>(
    args: &'a Bf16Args,
    image: &'a HalfImage,
    parts: u32,
) -> impl Iterator<Item = SplitK<Bf16Output>> + 'a {
    workers(
        &args.gemm,
        bf16_output(args),
        image,
        parts,
        image.split_bf16 && matches!(parts, 2 | 4 | 8),
    )
}

#[cfg(clumsy_host)]
pub fn splits_bf16_f32<'a>(
    a: &'a Matrix,
    image: &'a HalfImage,
    parts: u32,
) -> impl Iterator<Item = SplitK<Global<f32, ReadWrite>>> + 'a {
    workers(
        a,
        a.output,
        image,
        parts,
        image.split_bf16_f32 && matches!(parts, 2 | 4),
    )
}

/// `matrix.len` counts final elements; `matrix.output` points to `parts`
/// consecutive planes of that many elements, not the final destination.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct PartialArgs {
    matrix: Matrix,
    parts: u32,
    // Width of the first-pass tile. The general worker always uses SMALL.
    cols: u32,
}

impl Packet for PartialArgs {
    type Input = BF16;
    type Output = f32;

    fn matrix(&self) -> &Matrix {
        &self.matrix
    }

    fn parts(&self) -> u32 {
        // SAFETY: only SplitK::new constructs this packet, with two,
        // four or eight planes. Don't emit the arbitrary-divisor schedule.
        unsafe { clumsy_compute::device_assume!(self.parts > 1 && self.parts.is_power_of_two(), "gemm_split_parts") };
        self.parts
    }
}

tile_kernel!(clumsy_gemm_bf16_f32_parts, PartialArgs, Registers<BF16Step, 1, 1>, f32;
    SMALL, SMALL, WORKGROUP_SIZE, full = false, launch = plan_matrix, registers = 128);

#[cfg(any(clumsy_host, clumsy_gfx12_wave32_wmma))]
const WAVE: Panels = Panels {
    stages: 0,
    ..Panels::new(NARROW, NARROW, false)
};

#[clumsy_compute::kernel(plan)]
fn wave_eligible<D>(a: &GemmArgs<BF16, BF16, D>, parts: u32) -> bool {
    (a.m | a.n).is_multiple_of(NARROW as u32) && packed::eligible(a, parts, WAVE, false)
}

#[clumsy_compute::kernel(plan)]
fn plan_wave(
    a: &PartialArgs,
    _: &(),
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    use clumsy_compute::launch::LaunchError;
    if context.gpu.backend != Backend::Hip || context.gpu.subgroup_size != 32 {
        return Err(LaunchError::InvalidGeometry("BF16 wave tiles require HIP wave32"));
    }
    let jobs = jobs(&a.matrix, WAVE)?
        .checked_mul(u64::from(a.parts))
        .ok_or(LaunchError::ArithmeticOverflow)?;
    if jobs != 0 && (a.cols != NARROW as u32 || !wave_eligible(&a.matrix, a.parts)) {
        return Err(LaunchError::InvalidWork(
            "BF16 wave tiles require complete aligned panels",
        ));
    }
    plan_tile::<BF16>(jobs, WAVE, 32, context)
}

/// One wave per full 16×16 tile of a BF16 partial product.
/// # Safety
/// Use the plan for these exact views. Even on CPU, meet [`product`]'s
/// storage contract for all planes. Each partition consists of full K16
/// steps. Input origins, A rows and transposed B columns are 16-byte
/// aligned; row-major B rows are word aligned.
#[cfg(any(clumsy_host, clumsy_gfx12_wave32_wmma))]
#[clumsy_compute::kernel(launch = plan_wave, max_threads = 32)]
pub unsafe fn clumsy_gemm_bf16_f32_wave_parts(a: PartialArgs) {
    use clumsy_compute::nn::tile::{
        Atom,
        mma::Mma,
    };

    type Op = Mma<BF16>;
    const {
        assert!(Op::M == WAVE.rows && Op::N == WAVE.cols && Op::K == WAVE.depth && Op::ITEMS == 32);
    }
    let args = a.matrix;
    if args.len == 0 {
        return;
    }
    let cols = args.n as usize / Op::N;
    let tiles = args.m as usize / Op::M * cols;
    let steps = args.k as usize / Op::K / a.parts as usize;
    let mut job = execution::workgroup_id_x() as usize;
    while job < tiles * a.parts as usize {
        let plane = job / tiles;
        let row = (job % tiles / cols) * Op::M;
        let col = job % cols * Op::N;
        let first = plane * steps * Op::K;
        // SAFETY: whole panels and planes. All lanes participate and the
        // wave's output cells are disjoint, including across grid strides.
        unsafe {
            Workgroup::<_, { Op::ITEMS }>::new(()).phase_linear(
                #[inline(always)]
                |item, _| {
                    let lda = args.lhs_strides[0] as usize;
                    let [bk, bn] = args.rhs_strides.map(|s| s as usize);
                    let lane_col = item as usize % Op::N;
                    let b = args.rhs.offset_elements((col + lane_col) * bn + first * bk);
                    // Keep the B order outside the loop. With few waves per SIMD,
                    // issue several steps' loads ahead of their dependent WMMAs.
                    let mut sum = Op::zero();
                    let mut dot = |bt: bool| {
                        #[cfg_attr(clumsy_hip, rustc_unroll(8))]
                        for step in 0..steps {
                            let k = step * Op::K;
                            #[cfg(clumsy_host)]
                            let left = core::array::from_fn(|i| {
                                let r = row + Op::cell(item, i).0 as usize;
                                core::array::from_fn(|j| args.lhs.get(r * lda + first + k + j).to_f32())
                            });
                            #[cfg(clumsy_host)]
                            let right = core::array::from_fn(|j| b.get((k + j) * if bt { 1 } else { bk }).to_f32());
                            #[cfg(clumsy_hip)]
                            let (left, right) = {
                                // Each half-wave supplies eight terms of each A row and B column.
                                let at = k + item as usize / Op::N * 8;
                                let r = row + item as usize % Op::M;
                                let left = args.lhs.offset_elements(r * lda + first + at).load_aligned();
                                let right = if bt {
                                    b.offset_elements(at).load_aligned()
                                } else {
                                    let odd = item as usize & 1;
                                    let pair = col + (lane_col & !1);
                                    let rows = args.rhs.offset_elements(pair + (first + at + odd) * bk);
                                    Op::column_words(rows, bk, item)
                                };
                                (left, right)
                            };
                            Op::mac(left, right, &mut sum);
                        }
                    };
                    if bk == 1 {
                        dot(true);
                    } else {
                        dot(false);
                    }
                    #[cfg_attr(clumsy_hip, rustc_unroll(full))]
                    for cell in 0..sum.len() {
                        let (r, c) = Op::cell(item, cell);
                        let index = (row + r as usize) * args.n as usize + col + c as usize;
                        args.output.set(plane * args.len as usize + index, sum.get(cell));
                    }
                },
            );
        }
        job += execution::num_workgroups_x() as usize;
    }
}

#[clumsy_compute::kernel(plan)]
fn edges<D>(args: &GemmArgs<BF16, BF16, D>, panels: Panels) -> bool {
    let [k, n] = args.rhs_strides;
    packet_layout(args, panels, if k == 1 { [n, k] } else { [k, n] }, 4)
}

#[clumsy_compute::kernel(plan)]
fn plan_edges(
    a: &PartialArgs,
    _: &(),
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    packed::plan::<_, SMALL>(a, SMALL, context, |p| a.cols == SMALL as u32 && edges(&a.matrix, p))
}

/// As [`clumsy_gemm_bf16_f32_parts`], copying B in words up to the last
/// column and gathering at most one short K panel per partition.
/// # Safety
/// Use the plan for these exact views. Even on CPU, meet [`product`]'s
/// `PACKED` contract with 16-byte aligned origins and A rows, and a
/// 4-byte aligned B pitch along either contiguous axis.
#[clumsy_compute::kernel(launch = plan_edges, max_threads = WORKGROUP_SIZE, target_registers_per_thread = 128)]
pub unsafe fn clumsy_gemm_bf16_f32_edge_parts(a: PartialArgs) {
    // SAFETY: only the order of the staged panel changes, not the K steps.
    unsafe {
        if a.matrix.rhs_strides[0] == 1 {
            packed::run!(a, BF16, SMALL, SMALL, true, Identity::masked_words());
        } else {
            packed::run!(a, BF16, SMALL, SMALL, false, Identity::masked_words());
        }
    }
}

/// Whether this build's split-K BT worker also accepts odd column pitches.
pub const ODD_BT: bool = clumsy_compute::clumsy_config_select! {
    /// Include element-aligned K-contiguous B copies in Fast BF16 split K.
    "clumsy.gemm.bf16.odd_bt";
    On => { true },
    #[default]
    Off => { false },
};

#[clumsy_compute::kernel(plan)]
fn odd_columns<D>(args: &GemmArgs<BF16, BF16, D>, p: Panels) -> bool {
    let [k, n] = args.rhs_strides;
    ODD_BT && p.cols == SMALL && !n.is_multiple_of(2) && packet_layout(args, p, [n, k], 2)
}

#[clumsy_compute::kernel(plan)]
fn split_packets<D>(args: &GemmArgs<BF16, BF16, D>, parts: u32, p: Panels, bt_only: bool) -> bool {
    packed::eligible(args, parts, p, bt_only) || (bt_only && odd_columns(args, p))
}

#[clumsy_compute::kernel(plan)]
fn plan_packed_parts<const BT_ONLY: bool>(
    a: &PartialArgs,
    _: &(),
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    use clumsy_compute::launch::LaunchError;

    if a.cols != SMALL as u32 && (a.cols != LARGE as u32 || !can_pair(context.gpu)) {
        return Err(LaunchError::InvalidWork("paired tiles require HIP"));
    }
    packed::plan::<_, SMALL>(a, a.cols as usize, context, |p| {
        split_packets(&a.matrix, a.parts, p, BT_ONLY)
    })
}

/// As [`clumsy_gemm_bf16_f32_parts`], copying aligned packets along the contiguous axis.
/// # Safety
/// Meet [`product`]'s `PACKED` contract and use the launch plan for these
/// exact addresses. Even on CPU, each partition must cover complete K panels.
/// For row-major B, use an even N and pitch; other inputs need 16-byte rows.
#[clumsy_compute::kernel(launch = plan_packed_parts::<false>, max_threads = WORKGROUP_SIZE, target_registers_per_thread = 128)]
pub unsafe fn clumsy_gemm_bf16_f32_packed_parts(a: PartialArgs) {
    // SAFETY: the plan checks the contiguous axis and packet alignment.
    // All A slots precede all B slots in the aligned allocation.
    unsafe {
        if !cfg!(clumsy_cuda) && a.cols == LARGE as u32 {
            packed::run!(a, BF16, SMALL, LARGE);
        } else {
            packed::run!(a, BF16, SMALL, SMALL);
        }
    }
}

// The symbol identifies the image's alignment contract. A host built with
// odd pitches enabled must never bind a word-only image to its wider plan.
macro_rules! bt_parts {
    ($name:ident) => {
        /// The single K-contiguous B entry expected in the loaded image.
        #[cfg(clumsy_host)]
        pub const BT_PARTS: Worker = $name::TYPED;

        /// Stage K-contiguous B along K. Choose the copy width before the K loop.
        /// # Safety
        /// Use the plan for these exact views with 16-byte aligned origins and A
        /// rows. Even pitches require whole K panels per partition. Odd pitches
        /// require [`ODD_BT`] and 32×32 tiles and allow a short final panel.
        #[clumsy_compute::kernel(launch = plan_packed_parts::<true>, max_threads = WORKGROUP_SIZE, target_registers_per_thread = 128)]
        pub unsafe fn $name(a: PartialArgs) {
            // SAFETY: only a whole, word-aligned partition can pair column tiles.
            unsafe {
                if !cfg!(clumsy_cuda) && a.cols == LARGE as u32 {
                    packed::run!(a, BF16, SMALL, LARGE, true, Identity::words());
                } else if ODD_BT && !a.matrix.rhs_strides[1].is_multiple_of(2) {
                    packed::run!(a, BF16, SMALL, SMALL, true, Identity::masked_bt());
                } else {
                    packed::run!(a, BF16, SMALL, SMALL, true, Identity::words());
                }
            }
        }
    };
}

#[clumsy_compute::clumsy_config_cfg("clumsy.gemm.bf16.odd_bt" = "On")]
bt_parts!(clumsy_gemm_bf16_f32_bt_parts);
#[clumsy_compute::clumsy_config_cfg(not("clumsy.gemm.bf16.odd_bt" = "On"))]
bt_parts!(clumsy_gemm_bf16_f32_bt_word_parts);

#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct SumArgs<O> {
    source: Global<f32>,
    output: O,
    len: u64,
    parts: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Bf16Output {
    values: Global<BF16, ReadWrite>,
    n: u32,
    bias: Global<BF16>,
    bias_stride: u64,
}

#[clumsy_compute::kernel(plan)]
fn plan_sum<O>(
    a: &SumArgs<O>,
    _: &(),
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    // HIP finishes large planes faster by striding within the same group
    // budget as the partials. CUDA can launch one thread per output cell.
    let cap = match context.gpu.backend {
        Backend::Hip => GROUPS_PER_UNIT,
        Backend::Cuda => GROUPS_PER_UNIT * (SMALL * SMALL / WORKGROUP_SIZE) as u32,
    };
    context.linear(a.len, WORKGROUP_SIZE as u32, cap)
}

// SAFETY: two, four or eight complete planes, with one writer per output cell.
#[inline(always)]
unsafe fn reduce<const MAX: u32, O>(a: &SumArgs<O>, store: impl Fn(usize, f32)) {
    let n = a.len as usize;
    let mut i = execution::global_id_x();
    while i < n {
        unsafe {
            let mut sum = a.source.get(i) + a.source.get(i + n);
            if a.parts >= 4 {
                sum += a.source.get(i + 2 * n) + a.source.get(i + 3 * n);
            }
            if MAX == 8 && a.parts == 8 {
                let lo = a.source.get(i + 4 * n) + a.source.get(i + 5 * n);
                let hi = a.source.get(i + 6 * n) + a.source.get(i + 7 * n);
                sum += lo + hi;
            }
            store(i, sum);
        }
        i += execution::global_size_x();
    }
}

/// Finish the partial sums without atomics or a per-tile arrival counter.
/// # Safety
/// The matching first pass must have finished writing two or four `len`-cell
/// planes. The exclusive output covers `len` cells and aliases none of them.
#[clumsy_compute::kernel(launch = plan_sum)]
pub unsafe fn clumsy_gemm_sum_f32(a: SumArgs<Global<f32, ReadWrite>>) {
    unsafe { reduce::<4, _>(&a, |i, sum| a.output.set(i, sum)) };
}

/// Add the optional BF16 column bias to the complete F32 sum before conversion.
/// # Safety
/// As [`clumsy_gemm_sum_f32`], also admitting eight planes, with a BF16
/// output and the same nonempty contraction, columns and bias as [`Bf16Args`].
#[clumsy_compute::kernel(launch = plan_sum)]
pub unsafe fn clumsy_gemm_sum_bf16(a: SumArgs<Bf16Output>) {
    let out = a.output;
    unsafe {
        reduce::<8, _>(&a, |i, sum| {
            let value = epilogue::bf16(sum, i % out.n as usize, out.bias, out.bias_stride, false);
            out.values.set(i, value);
        });
    }
}
