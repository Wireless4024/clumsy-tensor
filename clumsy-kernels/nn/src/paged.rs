//! Direct block-table KV access. CPU/CUDA/HIP execute the same indexed dot and
//! value-reduction bodies; only logical-subgroup execution differs. Softmax is owned
//! by the existing reduction family. No dense copy of KV history is constructed.
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
use clumsy_compute::launch::{
    LaunchContext,
    PlanResult,
};
use clumsy_compute::{
    BF16,
    Cast,
    CastImpl,
    FusedMulAdd,
    execution,
    memory::{
        Global,
        Memory,
        MemoryValue,
        ReadWrite,
    },
    row::{
        self,
        Value,
    },
};
pub mod backward;
pub mod flash;
pub mod fp8;
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
pub mod portable;
#[cfg(feature = "ggml")]
pub mod q8;
pub mod turboquant;

/// Packed projections are `[token, kv_head, channel]`, with readable strides.
/// Each physical slot is written by exactly one token. Offsets count cache values.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct AppendArgs<T = f32, I = f32> {
    pub key: Global<I>,
    pub value: Global<I>,
    pub slots: Global<u32>,
    pub cache: Global<T, ReadWrite>,
    pub key_strides: [u64; 3],
    pub value_strides: [u64; 3],
    pub key_offset: u64,
    pub value_offset: u64,
    pub len: u64,
    pub heads: u32,
    pub dim: u32,
}
#[clumsy_compute::kernel(plan)]
fn append_plan<T, I>(args: &AppendArgs<T, I>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    clumsy_compute::launch::LaunchPlan::linear(args.len, 256, 4, context)
}
#[clumsy_compute::kernel(plan)]
fn admit_append<T, I>(args: &AppendArgs<T, I>) -> Result<u64, clumsy_compute::launch::LaunchError> {
    if args.heads == 0 || args.dim == 0 || !args.len.is_multiple_of(u64::from(args.heads) * u64::from(args.dim)) {
        return Err(clumsy_compute::launch::LaunchError::InvalidWork(
            "invalid KV projection dimensions",
        ));
    }
    Ok(args.len)
}
#[clumsy_compute::kernel(launch=append_plan, admit=admit_append)]
/// # Safety
/// Projections and slots are readable for the declared domains. Slots are unique
/// and in range; cache offsets address initialized, exclusively writable storage.
/// All extents/strides fit usize. No committed prefix slot is overwritten.
pub unsafe fn clumsy_kv_append_f32(args: AppendArgs) {
    unsafe {
        append(args);
    }
}
#[clumsy_compute::kernel(launch=append_plan, admit=admit_append)]
/// # Safety
/// The append packet's unique slots and mapped regions satisfy clumsy_kv_append_f32.
pub unsafe fn clumsy_kv_append_bf16(args: AppendArgs<BF16>) {
    unsafe {
        append(args);
    }
}
#[clumsy_compute::kernel(launch=append_plan, admit=admit_append)]
/// # Safety
/// The append packet's unique slots and mapped regions satisfy clumsy_kv_append_f32.
pub unsafe fn clumsy_kv_append_native_bf16(args: AppendArgs<BF16, BF16>) {
    unsafe {
        append(args);
    }
}
#[inline(always)]
unsafe fn append<T: MemoryValue, I: MemoryValue + CastImpl<T>>(args: AppendArgs<T, I>) {
    let dim = args.dim as usize;
    let width = args.heads as usize * dim;
    if dim == 0 || width == 0 {
        return;
    }
    let mut index = execution::global_id_x();
    while index < args.len as usize {
        let token = index / width;
        let column = index % width;
        let head = column / dim;
        let channel = column % dim;
        let slot = args.slots.get(token) as usize;
        let key = args.key.get(
            token * args.key_strides[0] as usize
                + head * args.key_strides[1] as usize
                + channel * args.key_strides[2] as usize,
        );
        let value = args.value.get(
            token * args.value_strides[0] as usize
                + head * args.value_strides[1] as usize
                + channel * args.value_strides[2] as usize,
        );
        args.cache
            .set(args.key_offset as usize + slot * width + column, key.conv::<T>());
        args.cache
            .set(args.value_offset as usize + slot * width + column, value.conv::<T>());
        index += execution::global_size_x();
    }
}

/// `queries` has `[table_offset, absolute_position]` per packed query token.
/// Tables contain physical block IDs, and history includes the query's own slot.
/// The cache has positive `dim`, `block_size`, `kv_heads` and `max_len`;
/// `heads` is a positive multiple of `kv_heads`.
/// QK output is `[token, query_head, max_len]`; AV output is `[token, query_head, dim]`.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct AttentionArgs {
    pub query: Global<f32>,
    pub cache: Global<f32>,
    pub tables: Global<u32>,
    pub queries: Global<u32>,
    pub weights: Global<f32>,
    pub output: Global<f32, ReadWrite>,
    pub query_strides: [u64; 3],
    pub key_offset: u64,
    pub value_offset: u64,
    pub len: u64,
    pub heads: u32,
    pub kv_heads: u32,
    pub dim: u32,
    pub block_size: u32,
    pub max_len: u32,
    pub scale: f32,
}
#[clumsy_compute::kernel(plan)]
fn attention_plan(args: &AttentionArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    row::plan(args.len, context)
}
impl AttentionArgs {
    #[inline(always)]
    fn heads_per_kv(&self) -> Option<core::num::NonZeroUsize> {
        if self.block_size == 0 || self.dim == 0 || self.max_len == 0 || self.heads == 0 {
            return None;
        }
        core::num::NonZeroUsize::new(self.heads.checked_div(self.kv_heads)? as usize)
    }

    #[inline(always)]
    unsafe fn slot(&self, token: usize, position: usize) -> usize {
        let table = self.queries.get(token * 2) as usize;
        let block = self.tables.get(table + position / self.block_size as usize) as usize;
        block * self.block_size as usize + position % self.block_size as usize
    }
    #[inline(always)]
    unsafe fn position(&self, token: usize) -> usize {
        self.queries.get(token * 2 + 1) as usize
    }
}
#[clumsy_compute::kernel(plan)]
fn admit_attention(args: &AttentionArgs) -> Result<u64, clumsy_compute::launch::LaunchError> {
    if args.heads_per_kv().is_none() || !args.heads.is_multiple_of(args.kv_heads) {
        return Err(clumsy_compute::launch::LaunchError::InvalidWork(
            "invalid paged attention dimensions",
        ));
    }
    // Each indexed row uses one complete logical subgroup.
    args.len
        .checked_mul(32)
        .ok_or(clumsy_compute::launch::LaunchError::ArithmeticOverflow)
}
#[clumsy_compute::kernel(launch=attention_plan, admit=admit_attention, shader_workgroup=[32,1,1])]
/// # Safety
/// Packet domains and all block mappings are valid; each readable KV position is
/// initialized. Complete logical subgroups participate. Output is fresh and disjoint.
pub unsafe fn clumsy_paged_qk_f32(args: AttentionArgs) {
    let Some(group) = args.heads_per_kv() else {
        return;
    };
    row::each_row(args.len as usize, args.dim as usize, || {
        |index, row| {
            let key_position = index % args.max_len as usize;
            let query_head = index / args.max_len as usize;
            let token = query_head / args.heads as usize;
            let head = query_head % args.heads as usize;
            if key_position > args.position(token) {
                Value::<f32>::splat(f32::NEG_INFINITY).for_each(|lane, value| {
                    if lane == 0 {
                        args.output.set(index, value);
                    }
                });
                return;
            }
            let kv_head = head / group;
            let key = args.key_offset as usize
                + (args.slot(token, key_position) * args.kv_heads as usize + kv_head) * args.dim as usize;
            let query = token * args.query_strides[0] as usize + head * args.query_strides[1] as usize;
            let partial = row.fold(Value::splat(()), 0f32, |sum, channel, _| {
                let q = args.query.get(query + channel * args.query_strides[2] as usize);
                let k = args.cache.get(key + channel);
                FusedMulAdd::mul_add(q, k, sum)
            });
            row.combine(partial, |a, b| a + b).for_each(|lane, value| {
                if lane == 0 {
                    args.output.set(index, value * args.scale);
                }
            });
        }
    });
}
#[clumsy_compute::kernel(launch=attention_plan, admit=admit_attention, shader_workgroup=[32,1,1])]
/// # Safety
/// Same mapping/participation contract as QK. Weights are contiguous softmax
/// probabilities `[token, head, max_len]`. Output is fresh and disjoint.
pub unsafe fn clumsy_paged_av_f32(args: AttentionArgs) {
    let Some(group) = args.heads_per_kv() else {
        return;
    };
    row::each_row(args.len as usize, args.max_len as usize, || {
        |index, row| {
            let channel = index % args.dim as usize;
            let query_head = index / args.dim as usize;
            let token = query_head / args.heads as usize;
            let head = query_head % args.heads as usize;
            let kv_head = head / group;
            let position = args.position(token);
            let partial = row.fold(Value::splat(()), 0f32, |sum, key_position, _| {
                if key_position > position {
                    return sum;
                }
                let weight = args.weights.get(query_head * args.max_len as usize + key_position);
                let value = args.value_offset as usize
                    + (args.slot(token, key_position) * args.kv_heads as usize + kv_head) * args.dim as usize
                    + channel;
                FusedMulAdd::mul_add(weight, args.cache.get(value), sum)
            });
            row.combine(partial, |a, b| a + b).for_each(|lane, value| {
                if lane == 0 {
                    args.output.set(index, value);
                }
            });
        }
    });
}
