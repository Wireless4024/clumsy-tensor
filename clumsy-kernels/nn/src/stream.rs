//! Streaming attention for targets without a BF16 matrix engine. One forward
//! workgroup owns a query row. Its scores, online normalization and output
//! row fit in fixed workgroup storage, independently of the history length.
mod backward;
mod finalize;
pub use backward::StreamBackwardArgs;
use clumsy_compute::{
    BF16,
    FusedMulAdd,
    execution,
    math::exp2_f32_approx as exp2,
    memory::{
        Global,
        Memory,
        ReadWrite,
    },
    workgroup::{
        WorkItemDomain,
        shared_barrier,
    },
};
pub use finalize::*;

#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct StreamArgs {
    pub query: Global<BF16>,
    pub key: Global<BF16>,
    pub value: Global<BF16>,
    pub tables: Global<u32>,
    pub queries: Global<u32>,
    pub output: Global<BF16, ReadWrite>,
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
fn admit(args: &StreamArgs) -> Result<u64, clumsy_compute::launch::LaunchError> {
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
fn offset(strides: [u64; 3], token: usize, head: usize, channel: usize) -> usize {
    token * strides[0] as usize + head * strides[1] as usize + channel * strides[2] as usize
}

/// Only a tracked forward binds the additional F32 statistics buffer.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct TrainingArgs {
    pub stream: StreamArgs,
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
#[clumsy_compute::kernel(admit=admit, shader_workgroup=[WIDTH,1,1])]
pub unsafe fn clumsy_attention_stream_bf16(args: StreamArgs) {
    unsafe { stream(args, None) }
}

// Both dot products consume BF16 operands as F32. The exponent is already
// in place after the shift, even for subnormals; no normalization is needed.
#[inline(always)]
fn operand(value: BF16) -> f32 {
    f32::from_bits(u32::from(value.to_bits()) << 16)
}

#[inline(always)]
unsafe fn stream(args: StreamArgs, lse: Option<Global<f32, ReadWrite>>) {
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
                        value_bases.set(i, offset(args.strides[2], k, kv_head, 0));
                        score = 0.;
                        for d in 0..dim {
                            let q = args.query.get(offset(args.strides[0], token, head, d));
                            let key = args.key.get(offset(args.strides[1], k, kv_head, d));
                            score = FusedMulAdd::mul_add(operand(q), operand(key), score);
                        }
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
                WorkItemDomain::Virtual(args.dim).for_each_item(|d| {
                    let d = d as usize;
                    let mut sum = if step == 0 {
                        0.
                    } else {
                        scratch.get(OUTPUT + d) * scratch.get(FACTOR)
                    };
                    for i in from..to {
                        let value = args.value.get(value_bases.get(i) + d * args.strides[2][2] as usize);
                        sum = FusedMulAdd::mul_add(scratch.get(i), operand(value), sum);
                    }
                    if step == last - first {
                        let mass = scratch.get(MASS);
                        let inverse = if mass == 0. || mass.is_nan() { 1. } else { 1. / mass };
                        args.output.set(row * dim + d, BF16::from_f32(sum * inverse));
                    } else {
                        scratch.set(OUTPUT + d, sum);
                    }
                });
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
