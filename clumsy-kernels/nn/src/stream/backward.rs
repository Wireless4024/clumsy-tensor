//! A streaming subgroup walks all queries for one head. A lane revisits the
//! same (slot, head, channel) even for repeated physical pages, without atomics.
use super::*;
use clumsy_compute::row::{
    self,
    Value,
};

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

#[inline(always)]
pub(super) unsafe fn by_head(a: StreamBackwardArgs) {
    let dim = a.dim as usize;
    let width = a.kv_heads as usize * dim;
    let scale_log2 = a.scale_log2;
    let Some(group) = core::num::NonZeroUsize::new((a.heads / a.kv_heads) as usize) else {
        return;
    };
    row::each_row(a.heads as usize, dim, || {
        |head, row| {
            let kv_head = head / group;
            for token in 0..a.tokens as usize {
                let index = token * a.heads as usize + head;
                let table = a.queries.get(token * 2) as usize;
                let position = a.queries.get(token * 2 + 1);
                let q = token * a.query_strides[0] as usize + head * a.query_strides[1] as usize;
                let output = index * dim;
                let delta = unsafe {
                    row.fold_sum(
                        Value::splat(()),
                        #[inline(always)]
                        |sum, d, _| {
                            FusedMulAdd::mul_add(
                                a.grad.get(output + d).to_f32(),
                                a.output.get(output + d).to_f32(),
                                sum,
                            )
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
                let last = if a.causal != 0 { position } else { a.key_length - 1 };
                for position in start..=last {
                    let block = a.tables.get(table + (position / a.block_size) as usize);
                    let slot = block as usize * a.block_size as usize + (position % a.block_size) as usize;
                    let key = slot * width + kv_head * dim;
                    let value = a.value_offset as usize + key;
                    let kv_grad = (slot * a.heads as usize + head) * dim;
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
                                FusedMulAdd::mul_add(
                                    a.grad.get(output + d).to_f32(),
                                    a.cache.get(value + d).to_f32(),
                                    sum,
                                )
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
                            let i = kv_grad + d;
                            a.dk.set(i, a.dk.get(i) + ds * query);
                            a.dv.set(i, a.dv.get(i) + p * grad);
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
            }
        }
    });
}
