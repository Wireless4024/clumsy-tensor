//! First-order paged FA2 adjoint. The saved natural-log LSE/output reconstruct
//! probabilities without a dense score matrix. Matrix operands round to BF16;
//! statistics and accumulated gradients are F32. Physical K/V slots collect all
//! visible queries per query head through unordered F32 addition on CPU/CUDA/HIP.
//! The streaming schedule gives each query head exclusive ownership of its
//! physical-slot accumulators, including repeated mappings of a shared page.
//! The caller rounds each head's dK/dV to BF16 before the GQA head reduction.
use super::flash::bf16_backward;
pub use super::flash::bf16_backward::{
    ConvertArgs,
    clumsy_attention_backward_convert,
};
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchContext,
    PlanResult,
};
use clumsy_compute::{
    BF16,
    memory::{
        Global,
        ReadWrite,
    },
};
use clumsy_compute::{
    FusedMulAdd,
    math::exp2_f32_approx as exp2,
    memory::{
        AtomicOp,
        Memory,
        Scope,
    },
    row::{
        self,
        Value,
    },
};

#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct BackwardArgs {
    pub query: Global<BF16>,
    pub cache: Global<BF16>,
    pub output: Global<BF16>,
    pub grad: Global<BF16>,
    /// Final log-sum-exp saved by the forward pass, from its unsplit launch or
    /// its combine, including the marker for rows without probability mass;
    /// see [`FlashArgs::lse`](super::flash::FlashArgs::lse).
    pub lse: Global<f32>,
    pub tables: Global<u32>,
    pub queries: Global<u32>,
    pub dq: Global<f32, ReadWrite>,
    /// Accumulates `dS * Q` without the softmax scale: the caller multiplies
    /// the finished gradient by [`Self::scale`]. dQ is scaled by the kernel.
    pub dk: Global<f32, ReadWrite>,
    pub dv: Global<f32, ReadWrite>,
    pub query_strides: [u64; 3],
    pub value_offset: u64,
    pub tokens: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub dim: u32,
    pub block_size: u32,
    pub scale: f32,
    pub window: u32,
    pub causal: u32,
    pub key_length: u32,
    /// Zero uses one Q buffer; one overlaps the next Q/dO tile with MMA work.
    /// The host selects this against the loaded function's shared-memory limit.
    pub schedule: u32,
    /// Saved six-word forward tiles. Fast traverses them through groups;
    /// zero tile_count keeps the scalar path for raw callers without tiles.
    pub tiles: Global<u32>,
    pub tile_count: u32,
    pub group_count: u32,
    /// Half-open tile ranges [first, end), one pair per group. Ranges partition
    /// the tiles; every group shares one table and declared first/end key domain.
    pub groups: Global<u32>,
    /// F32 row delta produced by flash::prepare before a Fast tiled launch.
    /// Dense [tokens, heads]; ignored by the scalar numerical-policy path.
    pub delta: Global<f32>,
    /// Permuted F32 dQ scratch, cleared by preparation and consumed by conversion.
    /// Fast writes this allocation; the scalar path instead writes logical dq.
    pub dq_accum: Global<f32, ReadWrite>,
    /// Maximum rows in a saved tile record, 64 or 128. Backward subdivides it.
    pub tile_rows: u32,
    /// Requested Fast tiled products: bit0 Q, bit1 K, bit2 V. The scalar
    /// numerical-policy path computes all three regardless of this mask.
    /// All input/output extents and initialization requirements still apply.
    pub requested: u32,
}

/// The scalar rule only needs saved rows and page maps. No nullable tile or
/// scratch bindings are part of the streaming shader's packet.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct StreamBackwardArgs {
    pub query: Global<BF16>,
    pub cache: Global<BF16>,
    pub output: Global<BF16>,
    pub grad: Global<BF16>,
    pub lse: Global<f32>,
    pub tables: Global<u32>,
    pub queries: Global<u32>,
    pub dq: Global<f32, ReadWrite>,
    pub dk: Global<f32, ReadWrite>,
    pub dv: Global<f32, ReadWrite>,
    pub query_strides: [u64; 3],
    pub value_offset: u64,
    pub tokens: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub dim: u32,
    pub block_size: u32,
    pub scale: f32,
    pub window: u32,
    pub causal: u32,
    pub key_length: u32,
    /// Computed at host precision so the shader does not require Float64.
    pub scale_log2: f32,
    pub round_probability: u32,
}

#[cfg(not(clumsy_spirv))]
impl BackwardArgs {
    #[inline(always)]
    pub fn stream(&self, round_probability: bool) -> StreamBackwardArgs {
        StreamBackwardArgs {
            query: self.query,
            cache: self.cache,
            output: self.output,
            grad: self.grad,
            lse: self.lse,
            tables: self.tables,
            queries: self.queries,
            dq: self.dq,
            dk: self.dk,
            dv: self.dv,
            query_strides: self.query_strides,
            value_offset: self.value_offset,
            tokens: self.tokens,
            heads: self.heads,
            kv_heads: self.kv_heads,
            dim: self.dim,
            block_size: self.block_size,
            scale: self.scale,
            window: self.window,
            causal: self.causal,
            key_length: self.key_length,
            scale_log2: (f64::from(self.scale) * core::f64::consts::LOG2_E) as f32,
            round_probability: u32::from(round_probability),
        }
    }
}

/// Dynamic shared storage for the selected BF16 backward policy and head width.
/// CUDA callers configure this on the chosen backward entry before planning.
pub fn shared_bytes(dim: u32, schedule: u32) -> usize {
    bf16_backward::padded_dimension(dim).map_or(0, |dim| bf16_backward::shared_bytes(dim, schedule))
}
/// Prefer buffered FA2 when its exact arena fits; otherwise use one Q buffer.
pub fn select_schedule(dim: u32, available_shared_bytes: usize) -> Option<u32> {
    let dim = bf16_backward::padded_dimension(dim)?;
    (0..=1)
        .rev()
        .find(|&schedule| bf16_backward::shared_bytes(dim, schedule) <= available_shared_bytes)
}
/// F32 elements in the register-order dQ scratch, including padded tile tails.
pub fn accumulator_elements(tile_count: u32, heads: u32, dim: u32, tile_rows: u32) -> Option<u64> {
    if !(1..=128).contains(&dim) || !matches!(tile_rows, 64 | 128) {
        return None;
    }
    u64::from(tile_count)
        .checked_mul(u64::from(heads))?
        .checked_mul(u64::from(tile_rows))?
        .checked_mul(u64::from(dim.next_power_of_two().max(32)))
}
#[clumsy_compute::kernel(plan)]
fn plan(args: &BackwardArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    if let Some(dim) = bf16_backward::dimension(args) {
        return bf16_backward::plan(args, dim, context);
    }
    row::plan(u64::from(args.tokens) * u64::from(args.heads), context)
}
#[clumsy_compute::kernel(launch=plan, shader_exclude="attention backward requires device F32 atomic add")]
/// # Safety
/// Saved Q/O/dO/LSE, block tables and cache cover their declared domains and
/// remain immutable. Tables map every visible key position to initialized KV.
/// Q may be strided; O/dO and outputs are dense. dK/dV are initialized to zero
/// and have `[physical_slots, query_heads, dim]` shape.
/// The three writable outputs are disjoint from one another and every input.
/// Complete native subgroups participate; mappings/strides and products fit usize.
/// Noncausal calls have no window and every key below `key_length` is mapped.
/// Nonempty tile metadata partitions the same tokens and visible key domains
/// as queries, with at most tile_rows contiguous tokens per tile and no grouped heads.
/// Nonempty groups partition all tiles into nonempty ranges bounded by tile_count;
/// tiles in each range share their table and first/end key domain, with end_key
/// at most key_length. Group order does not imply table order or unique pages.
/// Fast tiled calls require delta and a zero-initialized dq_accum from preparation;
/// dq_accum covers accumulator_elements and is disjoint from every other resource.
/// Unscaled partials are atomically accumulated there; conversion follows main
/// to publish logical scaled dQ. Preparation must run before every invocation.
/// The scalar path ignores delta/dq_accum and overwrites logical dq.
/// Missing tiles, groups, delta or dq_accum select that scalar path, including under Fast.
/// Native Fast tile launches use exactly 256 work items in complete native subgroups along X and the
/// dynamic shared extent returned by the launch plan; other axes have size one.
pub unsafe fn clumsy_paged_backward_bf16(a: BackwardArgs) {
    unsafe { backward::<false>(a) }
}

#[clumsy_compute::kernel(launch=plan, shader_exclude="attention backward requires device F32 atomic add")]
/// BF16 adjoint for explicit-mask SDPA. Unlike FA2, the score adjoint
/// multiplies by the probability as stored in BF16.
///
/// # Safety
/// The argument extents and aliasing requirements are those of
/// [`clumsy_paged_backward_bf16`].
pub unsafe fn clumsy_masked_backward_bf16(a: BackwardArgs) {
    unsafe { backward::<true>(a) }
}

#[cfg(not(clumsy_spirv))]
#[inline(always)]
unsafe fn backward<const ROUND_PROBABILITY: bool>(a: BackwardArgs) {
    if let Some(dim) = bf16_backward::dimension(&a) {
        unsafe { bf16_backward::launch::<ROUND_PROBABILITY>(a, dim) };
        return;
    }
    unsafe { scalar::<false>(a.stream(ROUND_PROBABILITY)) }
}

#[inline(always)]
pub(super) unsafe fn scalar<const BY_HEAD: bool>(a: StreamBackwardArgs) {
    let dim = a.dim as usize;
    let width = a.kv_heads as usize * dim;
    let scale_log2 = a.scale_log2;
    each_query::<BY_HEAD>(
        a.tokens as usize,
        a.heads as usize,
        dim,
        #[inline(always)]
        move |index, row| {
            let token = index / a.heads as usize;
            let head = (index % a.heads as usize) as u32;
            let kv_head = head / (a.heads / a.kv_heads);
            let table = a.queries.get(token * 2) as usize;
            let position = a.queries.get(token * 2 + 1);
            let q = token * a.query_strides[0] as usize + head as usize * a.query_strides[1] as usize;
            let output = index * dim;
            let delta = unsafe {
                row.fold_sum(
                    Value::splat(()),
                    #[inline(always)]
                    |sum, d, _| {
                        FusedMulAdd::mul_add(a.grad.get(output + d).to_f32(), a.output.get(output + d).to_f32(), sum)
                    },
                )
            };
            row.for_each(
                Value::splat(()),
                #[inline(always)]
                |d, _| a.dq.set(output + d, 0f32),
            );
            let lse = a.lse.get(index);
            let start = if a.window == 0 {
                0
            } else {
                position.saturating_sub(a.window - 1)
            };
            // Keep one explicit range for both modes. The shader must visit
            // causal rows too, including the query's own position.
            let last = if a.causal != 0 {
                position
            } else if a.key_length != 0 {
                a.key_length - 1
            } else {
                return; // dQ is already zero, and there are no K/V contributions.
            };
            for position in start..=last {
                let block = a.tables.get(table + (position / a.block_size) as usize);
                let slot = block as usize * a.block_size as usize + (position % a.block_size) as usize;
                let key = slot * width + kv_head as usize * dim;
                let value = a.value_offset as usize + key;
                let kv_grad = (slot * a.heads as usize + head as usize) * dim;
                let score = unsafe {
                    row.fold_sum(
                        Value::splat(()),
                        #[inline(always)]
                        |sum, d, _| {
                            FusedMulAdd::mul_add(
                                a.query.get(q + d * a.query_strides[2] as usize).to_f32(),
                                a.cache.get(key + d).to_f32(),
                                sum,
                            )
                        },
                    )
                };
                let dp = unsafe {
                    row.fold_sum(
                        Value::splat(()),
                        #[inline(always)]
                        |sum, d, _| {
                            FusedMulAdd::mul_add(a.grad.get(output + d).to_f32(), a.cache.get(value + d).to_f32(), sum)
                        },
                    )
                };
                // PyTorch's UNFUSE_FMA path scales the score and LSE separately.
                // Reassociating the subtraction can change the BF16 dS rounding.
                let probability = score.map(
                    #[inline(always)]
                    |score| exp2(score * scale_log2 - lse * core::f32::consts::LOG2_E),
                );
                let ds = probability.zip(
                    dp.zip(
                        delta,
                        #[inline(always)]
                        |dp, delta| dp - delta,
                    ),
                    #[inline(always)]
                    |p, dp| {
                        let p = if a.round_probability != 0 {
                            BF16::from_f32(p).to_f32()
                        } else {
                            p
                        };
                        BF16::from_f32(p * dp).to_f32()
                    },
                );
                row.for_each(
                    probability.zip(
                        ds,
                        #[inline(always)]
                        |p, ds| (BF16::from_f32(p).to_f32(), ds),
                    ),
                    #[inline(always)]
                    |d, (p, ds)| {
                        let query = a.query.get(q + d * a.query_strides[2] as usize).to_f32();
                        let key_value = a.cache.get(key + d).to_f32();
                        let grad = a.grad.get(output + d).to_f32();
                        let prior = a.dq.get(output + d);
                        a.dq.set(output + d, FusedMulAdd::mul_add(ds, key_value, prior));
                        if BY_HEAD {
                            let i = kv_grad + d;
                            a.dk.set(i, a.dk.get(i) + ds * query);
                            a.dv.set(i, a.dv.get(i) + p * grad);
                            return;
                        }
                        a.dk.offset_elements(kv_grad + d).atomic_rmw(
                            AtomicOp::Add,
                            ds * query,
                            core::sync::atomic::Ordering::Relaxed,
                            Scope::Device,
                        );
                        a.dv.offset_elements(kv_grad + d).atomic_rmw(
                            AtomicOp::Add,
                            p * grad,
                            core::sync::atomic::Ordering::Relaxed,
                            Scope::Device,
                        );
                    },
                );
            }
            row.for_each(
                Value::splat(()),
                #[inline(always)]
                |d, _| {
                    let value = a.dq.get(output + d);
                    a.dq.set(output + d, value * a.scale);
                },
            );
        },
    );
}

/// A streaming subgroup walks *all* queries of one head. The same lane
/// revisits each (slot, head, channel), even for shared or repeated pages.
#[inline(always)]
unsafe fn each_query<const BY_HEAD: bool>(tokens: usize, heads: usize, dim: usize, visit: impl Fn(usize, row::Row)) {
    if BY_HEAD {
        row::each_row(heads, dim, || {
            |head, row| {
                for token in 0..tokens {
                    visit(token * heads + head, row);
                }
            }
        });
    } else {
        row::each_row(tokens * heads, dim, || visit);
    }
}
