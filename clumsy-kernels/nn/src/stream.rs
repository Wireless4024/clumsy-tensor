//! Streaming attention for targets without a BF16 matrix engine. One forward
//! workgroup owns a query row. Its scores, online normalization and output
//! row fit in fixed workgroup storage, independently of the history length.
mod backward;
mod finalize;
pub use backward::StreamBackwardArgs;
use clumsy_compute::{
    BF16,
    BF16x2,
    FusedMulAdd,
    execution,
    math::exp2_f32_approx as exp2,
    memory::{
        Global,
        Memory,
        ReadWrite,
        WorkgroupScratch,
    },
    workgroup::{
        WorkItemDomain,
        shared_barrier,
    },
};
pub use finalize::*;

#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct StreamArgs<K = BF16> {
    pub query: Global<BF16>,
    pub key: Global<K>,
    pub value: Global<K>,
    pub tables: Global<u32>,
    pub queries: Global<u32>,
    pub output: Global<BF16, ReadWrite>,
    /// Element strides of Q/K/V. Q8_0 planes are byte rows with contiguous
    /// codes; their last coordinate is a logical channel within the row.
    pub strides: [[u64; 3]; 3],
    pub tokens: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub dim: u32,
    /// Zero selects dense K/V; otherwise use the per-query page table.
    pub block_size: u32,
    pub max_len: u32,
    pub window: u32,
    pub causal: u32,
    pub ascending: u32,
    pub columns: u32,
    pub scale: f32,
}

const WIDTH: u32 = 64;
const MAX_COLUMNS: usize = 128;
const OUTPUT: usize = MAX_COLUMNS;
const FACTOR: usize = OUTPUT + 512;
const MASS: usize = FACTOR + 1;
const CURRENT: usize = MASS + 1;

#[clumsy_compute::kernel(plan)]
fn admit<K>(args: &StreamArgs<K>) -> Result<u64, clumsy_compute::launch::LaunchError> {
    use clumsy_compute::launch::LaunchError;
    if !(1..=512).contains(&args.dim)
        || args.heads == 0
        || args.kv_heads == 0
        || !args.heads.is_multiple_of(args.kv_heads)
        || args.max_len == 0
        || !matches!(args.columns, 16 | 32 | 64 | 128)
    {
        return Err(LaunchError::InvalidWork("invalid streaming attention dimensions"));
    }
    let rows = u64::from(args.tokens) * u64::from(args.heads);
    if rows > i32::MAX as u64 / 2 / u64::from(args.dim) {
        return Err(LaunchError::ArithmeticOverflow);
    }
    Ok(rows * u64::from(WIDTH))
}

#[inline(always)]
fn row_base(strides: [u64; 3], token: usize, head: usize) -> usize {
    token * strides[0] as usize + head * strides[1] as usize
}

/// Only a tracked forward binds the additional F32 statistics buffer.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct TrainingArgs<K = BF16> {
    pub stream: StreamArgs<K>,
    pub lse: Global<f32, ReadWrite>,
}

#[clumsy_compute::kernel(plan)]
fn admit_training(args: &TrainingArgs) -> Result<u64, clumsy_compute::launch::LaunchError> {
    admit(&args.stream)
}

/// # Safety
/// As for [`clumsy_attention_stream_bf16`], with disjoint writable LSE storage
/// for one natural-log sum of exponentials per token and query head.
#[clumsy_compute::kernel(admit=admit_training, shader_workgroup=[WIDTH,1,1])]
pub unsafe fn clumsy_attention_stream_training_bf16(args: TrainingArgs) {
    unsafe { stream(args.stream, Some(args.lse)) }
}

/// # Safety
/// The validated packet covers readable Q/K/V and `[table, position]` per query.
/// Each visible position has a valid initialized slot. Causal positions are below
/// `max_len`. Output covers all query elements, exclusively and disjointly.
/// Launch a one-dimensional grid of complete workgroups.
#[clumsy_compute::kernel(admit=admit::<BF16>, shader_workgroup=[WIDTH,1,1])]
pub unsafe fn clumsy_attention_stream_bf16(args: StreamArgs) {
    unsafe { stream(args, None) }
}

/// # Safety
/// As for [`clumsy_attention_stream_bf16`], with two-byte aligned Q8_0 rows
/// of `ceil(dim / 32)` initialized blocks per visible slot and KV head.
#[cfg(feature = "ggml")]
#[clumsy_compute::kernel(admit=admit::<u8>, shader_workgroup=[WIDTH,1,1])]
pub unsafe fn clumsy_attention_stream_q8(args: StreamArgs<u8>) {
    unsafe { stream(args, None) }
}

trait Kv: Copy {
    /// A score lane consumes a complete key row, in channel order.
    unsafe fn dot(args: &StreamArgs<Self>, query: usize, key: usize) -> f32;

    /// An output lane needs just one value or a four-channel strip.
    unsafe fn read_values<const N: usize>(row: Global<Self>, col: usize) -> [BF16; N];
}

impl Kv for BF16 {
    #[inline(always)]
    unsafe fn dot(args: &StreamArgs, query: usize, key: usize) -> f32 {
        let q = args.query.offset_elements(query);
        let k = args.key.offset_elements(key);
        let dim = args.dim as usize;
        let mut score = 0.;
        let mut d = 0;
        // A view can start halfway through a word. Load only complete pairs
        // from both rows, then consume their lanes in the scalar FMA order.
        if cfg!(target_endian = "little") && args.strides[0][2] == 1 && args.strides[1][2] == 1 {
            while d + 1 < dim {
                let a = q.offset_elements(d).load_unaligned::<BF16x2>().lanes();
                let b = k.offset_elements(d).load_unaligned::<BF16x2>().lanes();
                for j in 0..2 {
                    score = FusedMulAdd::mul_add(operand(a[j]), operand(b[j]), score);
                }
                d += 2;
            }
        }
        for j in d..dim {
            let a = q.get(j * args.strides[0][2] as usize);
            let b = k.get(j * args.strides[1][2] as usize);
            score = FusedMulAdd::mul_add(operand(a), operand(b), score);
        }
        score
    }

    #[inline(always)]
    unsafe fn read_values<const N: usize>(row: Global<Self>, col: usize) -> [BF16; N] {
        let mut values = [BF16::from_bits(0); N];
        if N == 1 {
            values[0] = row.get(col);
        } else {
            for (j, pair) in values.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                *pair = row.offset_elements(col + j * 2).load_unaligned::<BF16x2>().lanes();
            }
        }
        values
    }
}

#[cfg(feature = "ggml")]
impl Kv for u8 {
    #[inline(always)]
    unsafe fn dot(args: &StreamArgs<u8>, query: usize, key: usize) -> f32 {
        use clumsy_compute::encoding::{
            Decode,
            Q8_0,
            empty,
        };

        let q = args.query.offset_elements(query);
        let k = args.key.offset_elements(key).cast::<Q8_0>();
        let dim = args.dim as usize;
        let mut score = 0.;
        for block in 0..dim.div_ceil(32) {
            // Decode one scale per block directly into the dot product. Only K
            // is padded, so do not fetch Q for the tail of the last block.
            unsafe {
                <Q8_0 as Decode<BF16>>::decode(&k.offset_elements(block), &empty(), |i, b| {
                    let d = block * 32 + i;
                    if d < dim {
                        let a = q.get(d * args.strides[0][2] as usize);
                        score = FusedMulAdd::mul_add(operand(a), operand(b), score);
                    }
                });
            }
        }
        score
    }

    #[inline(always)]
    unsafe fn read_values<const N: usize>(row: Global<Self>, col: usize) -> [BF16; N] {
        unsafe { crate::cache::q8::Blocks { bytes: row }.channels(col) }
    }
}

// Both dot products consume BF16 operands as F32. The exponent is already
// in place after the shift, even for subnormals; no normalization is needed.
#[inline(always)]
fn operand(value: BF16) -> f32 {
    f32::from_bits(u32::from(value.to_bits()) << 16)
}

// Each lane walks the keys once for N adjacent output channels. Only full,
// contiguous strips use paired reads; elsewhere N is one.
#[inline(always)]
unsafe fn values<const N: usize, K: Kv>(
    args: &StreamArgs<K>,
    scratch: WorkgroupScratch<f32>,
    bases: WorkgroupScratch<usize>,
    keys: core::ops::Range<usize>,
    channels: core::ops::Range<usize>,
    first: bool,
    output: Option<usize>,
) {
    WorkItemDomain::Virtual((channels.len() / N) as u32).for_each_item(|lane| {
        let start = channels.start + lane as usize * N;
        let mut sums = [0f32; N];
        if !first {
            for (j, sum) in sums.iter_mut().enumerate() {
                *sum = scratch.get(OUTPUT + start + j) * scratch.get(FACTOR);
            }
        }
        for i in keys.clone() {
            let p = scratch.get(i);
            let row = args.value.offset_elements(bases.get(i));
            let v = K::read_values::<N>(row, start * args.strides[2][2] as usize);
            for j in 0..N {
                sums[j] = FusedMulAdd::mul_add(p, operand(v[j]), sums[j]);
            }
        }
        for (j, sum) in sums.into_iter().enumerate() {
            let d = start + j;
            if let Some(row_base) = output {
                let mass = scratch.get(MASS);
                let inverse = if mass == 0. || mass.is_nan() { 1. } else { 1. / mass };
                args.output.set(row_base + d, BF16::from_f32(sum * inverse));
            } else {
                scratch.set(OUTPUT + d, sum);
            }
        }
    });
}

#[inline(always)]
unsafe fn stream<K: Kv>(args: StreamArgs<K>, lse: Option<Global<f32, ReadWrite>>) {
    let scale = args.scale * core::f32::consts::LOG2_E;
    let dim = args.dim as usize;
    let heads = args.heads as usize;
    let columns = args.columns as usize;
    if heads == 0 || args.kv_heads == 0 || columns == 0 {
        return;
    }
    let Some(group) = core::num::NonZeroUsize::new(heads / args.kv_heads as usize) else {
        return;
    };
    clumsy_compute::with_workgroup_scratch!(|scratch: [f32; CURRENT + 1], value_bases: [usize; MAX_COLUMNS]| {
        let mut row = execution::workgroup_id_x() as usize;
        while row < args.tokens as usize * heads {
            let token = row / heads;
            let head = row % heads;
            let kv_head = head / group;
            let table = args.queries.get(token * 2) as usize;
            let end = if args.causal != 0 {
                args.queries.get(token * 2 + 1) + 1
            } else {
                args.max_len
            } as usize;
            let start = if args.window == 0 {
                0
            } else {
                end.saturating_sub(args.window as usize)
            };
            let slot = |position: usize| {
                if let Some(size) = core::num::NonZeroUsize::new(args.block_size as usize) {
                    args.tables.get(table + position / size) as usize * size.get() + position % size
                } else {
                    position
                }
            };
            let first = start / columns;
            let last = (end - 1) / columns;
            let mut maximum = f32::NEG_INFINITY;
            let mut low = 0f32;
            let mut high = 0f32;
            for step in 0..=last - first {
                let block = if args.ascending != 0 { first + step } else { last - step };
                let begin = block * columns;
                let from = start.saturating_sub(begin);
                let to = columns.min(end - begin);
                WorkItemDomain::Virtual(args.columns).for_each_item(|i| {
                    let i = i as usize;
                    let mut score = f32::NEG_INFINITY;
                    if i >= from && i < to {
                        let k = slot(begin + i);
                        // Resolve the slot once per visible key and share its V
                        // row across output channels. K and V strides can differ.
                        value_bases.set(i, row_base(args.strides[2], k, kv_head));
                        let query = row_base(args.strides[0], token, head);
                        let key = row_base(args.strides[1], k, kv_head);
                        score = K::dot(&args, query, key);
                    }
                    scratch.set(i, score);
                });
                shared_barrier();
                WorkItemDomain::Prefix(1).for_each_item(|_| {
                    let old = maximum;
                    for i in 0..columns {
                        maximum = maximum.max(scratch.get(i));
                    }
                    let current = if maximum == f32::NEG_INFINITY { 0. } else { maximum };
                    let factor = if step == 0 { 1. } else { exp2((old - current) * scale) };
                    scratch.set(FACTOR, factor);
                    scratch.set(CURRENT, current);
                });
                shared_barrier();
                WorkItemDomain::Virtual(args.columns).for_each_item(|i| {
                    let i = i as usize;
                    scratch.set(i, exp2(scratch.get(i) * scale - scratch.get(CURRENT) * scale));
                });
                shared_barrier();
                // Keep the two eight-column halves of each 16-column fragment
                // separate until normalization, as in the portable matrix engine.
                WorkItemDomain::Prefix(1).for_each_item(|_| {
                    let factor = scratch.get(FACTOR);
                    for i in 0..columns {
                        let p = scratch.get(i);
                        if i % 16 < 8 {
                            low = if i == 0 {
                                FusedMulAdd::mul_add(low, factor, p)
                            } else {
                                low + p
                            };
                        } else {
                            high = if i == 8 {
                                FusedMulAdd::mul_add(high, factor, p)
                            } else {
                                high + p
                            };
                        }
                    }
                    let mass = low + high;
                    scratch.set(MASS, mass);
                    if let Some(lse) = lse
                        && step == last - first
                    {
                        // An unsplit empty row uses +inf so backward reconstructs zero mass.
                        let value = if mass == 0. || mass.is_nan() {
                            f32::INFINITY
                        } else {
                            FusedMulAdd::mul_add(maximum, args.scale, clumsy_compute::math::log_f32_approx(mass))
                        };
                        lse.set(row, value);
                    }
                });
                shared_barrier();
                // The mass uses unrounded probabilities. Only the value product
                // consumes BF16, and it never reads the masked columns.
                WorkItemDomain::Virtual(args.columns).for_each_item(|i| {
                    let i = i as usize;
                    if i >= from && i < to {
                        scratch.set(i, operand(BF16::from_f32(scratch.get(i))));
                    }
                });
                shared_barrier();
                // Read complete strips together (two BF16 words or one Q8_0
                // scale and four codes). Use scalar reads on short heads and tails.
                const PACK: usize = 4;
                let full = if cfg!(target_endian = "little") && args.strides[2][2] == 1 {
                    dim - dim % (PACK * WIDTH as usize)
                } else {
                    0
                };
                let output = (step == last - first).then_some(row * dim);
                values::<PACK, K>(&args, scratch, value_bases, from..to, 0..full, step == 0, output);
                values::<1, K>(&args, scratch, value_bases, from..to, full..dim, step == 0, output);
                // Finish consuming the probabilities before the next score tile.
                shared_barrier();
            }
            row += execution::num_workgroups_x() as usize;
        }
    });
}

#[clumsy_compute::kernel(plan)]
fn admit_backward(a: &StreamBackwardArgs) -> Result<u64, clumsy_compute::launch::LaunchError> {
    use clumsy_compute::launch::LaunchError;
    if a.heads == 0
        || a.kv_heads == 0
        || !a.heads.is_multiple_of(a.kv_heads)
        || !(1..=512).contains(&a.dim)
        || a.block_size == 0
        || a.key_length == 0
    {
        return Err(LaunchError::InvalidWork("invalid streaming attention gradients"));
    }
    let limit = i32::MAX as u64 / 4;
    if u64::from(a.tokens) * u64::from(a.heads) > limit / u64::from(a.dim)
        || a.value_offset > limit / u64::from(a.heads / a.kv_heads)
    {
        return Err(LaunchError::ArithmeticOverflow);
    }
    Ok(u64::from(a.heads) * 32)
}

/// # Safety
/// Saved BF16 query, dense cache (K then V), output, rounded gradient, LSE
/// and maps cover every visible position. dQ covers the logical query shape;
/// dK and dV are zeroed F32 `[physical slots, query heads, dim]` buffers.
/// Writes are disjoint from each other and all inputs. Launch full subgroups.
#[clumsy_compute::kernel(admit=admit_backward, shader_workgroup=[32,1,1])]
pub unsafe fn clumsy_attention_stream_backward_bf16(a: StreamBackwardArgs) {
    // The shader compiler cannot see the host admission checks on divisors.
    if a.kv_heads == 0 || a.block_size == 0 || a.key_length == 0 {
        return;
    }
    unsafe { backward::by_head(a) }
}

#[test]
fn attention_operands_match_scalar_widening() {
    for bits in 0..=u16::MAX {
        let value = BF16::from_bits(bits);
        if value.is_nan() {
            assert!(operand(value).is_nan());
        } else {
            assert_eq!(operand(value).to_bits(), value.to_f32().to_bits());
        }
    }
}
