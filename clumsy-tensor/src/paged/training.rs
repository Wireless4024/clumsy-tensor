//! Persistent page values carry K/V producer edges. Copies are limited to
//! tracked execution: inference retains the mutable slab and its launch path.
use super::*;
use crate::operation::kernel::{
    Input,
    Output,
};
use crate::operation::shape;
use crate::operation::{
    self,
    BackwardContext,
    Contribution,
    Forward,
    ForwardContext,
    Operation,
    Saved,
    TensorOperation,
    Vjp,
};
use crate::{
    GradientSpec,
    OutputSpec,
    ValueSpec,
};
use clumsy_kernels::nn::paged::backward::{
    BackwardArgs,
    ConvertArgs,
    accumulator_elements,
    clumsy_attention_backward_convert,
    clumsy_masked_backward_bf16,
    clumsy_paged_backward_bf16,
    select_schedule,
};
use clumsy_kernels::nn::paged::flash::finalize::{
    FinalizeArgs,
    clumsy_attention_backward_finalize,
};
use clumsy_kernels::nn::paged::flash::prepare::{
    PrepareArgs,
    clumsy_attention_backward_prepare,
};
#[cfg(feature = "dynamic")]
use clumsy_kernels::nn::paged::portable::clumsy_attention_stream_backward_bf16;

pub(super) async fn copy_page<const B: bool>(cache: &mut PagedKv<B>, source: u32, destination: u32) -> Result<()> {
    if cache.history.iter().all(Option::is_none) {
        return Ok(());
    }
    let size = cache.block_size as usize;
    let start = destination as usize * size;
    let slots = (start..start + size).map(|i| i as u32).collect::<Vec<_>>();
    let indices = Tensor::from_slice_on(&slots, &[size, 1, 1], &cache.device)
        .await?
        .broadcast_as(&[size, cache.heads as usize, cache.dim as usize])?;
    for values in cache.history.iter_mut().flatten() {
        for value in values {
            *value = value
                .scatter(&indices, &value.narrow(0, source as usize * size, size)?, 0)
                .await?;
        }
    }
    Ok(())
}

pub(super) async fn append<const B: bool>(
    cache: &mut PagedKv<B>,
    layer: usize,
    batch: &PagedBatch,
    key: &Tensor,
    value: &Tensor,
) -> Result<()> {
    if crate::autograd::recording() {
        crate::execution::family::bf16_gradient(&[key, value], "paged append")?;
    }
    let shape = [cache.capacity, cache.heads as usize, cache.dim as usize];
    let old = match &cache.history[layer] {
        Some(values) => values.clone(),
        None => cache.layer_values(layer)?,
    };
    let slots = TensorMut::copy(&batch.slots).await?;
    let indices = slots
        .reshape(&[batch.tokens, 1, 1])?
        .broadcast_as(&[batch.tokens, shape[1], shape[2]])?;
    let keys = old[0].scatter(&indices, key, 0).await?;
    let values = old[1].scatter(&indices, value, 0).await?;
    let region = shape.iter().product::<usize>();
    crate::autograd::no_grad(cache.append(
        &clumsy_kv_append_native_bf16::TYPED,
        batch,
        key,
        value,
        layer * 2 * region,
        (layer * 2 + 1) * region,
    ))
    .await?;
    cache.history[layer] = if keys.requires_grad() || values.requires_grad() {
        Some([keys, values])
    } else {
        None
    };
    Ok(())
}
pub(super) async fn attention<const B: bool>(
    cache: &PagedKv<B>,
    layer: usize,
    batch: &PagedBatch,
    query: &Tensor,
    scale: f32,
    window: Option<u32>,
) -> Result<Tensor> {
    let values = match &cache.history[layer] {
        Some(values) => values.clone(),
        None => {
            let [key, value] = cache.layer_values(layer)?;
            [key.copy().await?, value.copy().await?]
        }
    };
    apply(batch, query, &values[0], &values[1], scale, window, false).await
}
pub(super) async fn apply(
    batch: &PagedBatch,
    query: &Tensor,
    keys: &Tensor,
    values: &Tensor,
    scale: f32,
    window: Option<u32>,
    round_probability: bool,
) -> Result<Tensor> {
    if crate::autograd::recording() {
        crate::execution::family::bf16_gradient(&[query, keys, values], "paged attention")?;
    }
    // The caller may update or reuse all of these buffers immediately after
    // forward. Saved maps therefore own their bytes, not writable batch aliases.
    let batch = batch.snapshot().await?;
    let tracked = crate::autograd::recording() && [keys, values, query].iter().any(|v| v.requires_grad());
    operation::invoke(
        Attention {
            batch,
            kv_heads: u32::try_from(keys.layout().dim(1))?,
            dim: u32::try_from(keys.layout().dim(2))?,
            capacity: keys.layout().dim(0),
            scale,
            window,
            round_probability,
            tracked,
        },
        &[query.clone(), keys.clone(), values.clone()],
    )
    .await
}

struct Attention {
    batch: PagedBatch,
    kv_heads: u32,
    dim: u32,
    capacity: usize,
    scale: f32,
    window: Option<u32>,
    tracked: bool,
    round_probability: bool,
}
impl Operation for Attention {
    const KEY: &'static str = "clumsy.nn.paged_attention";
    const INPUTS: &'static [&'static str] = &["query", "keys", "values"];
}
impl TensorOperation<3, 1> for Attention {
    type Output = Tensor;
    type Backward = Backward;
    fn resolve(&self, inputs: &[ValueSpec; 3], gradients: &[Option<GradientSpec>; 3]) -> Result<[OutputSpec; 1]> {
        let dims = inputs[0].layout.dims().collect::<Vec<_>>();
        let owner = inputs[0].owner.clone();
        for (value, gradient) in inputs.iter().zip(gradients) {
            ensure!(
                value.dtype == DType::BF16 && value.owner.same_device(&owner),
                "paged attention requires local BF16 values"
            );
            ensure!(
                gradient
                    .as_ref()
                    .is_none_or(|g| matches!(g.dtype(), DType::BF16 | DType::F32)),
                "paged attention requires BF16/F32 cotangents"
            );
        }
        let gradient = if gradients.iter().flatten().any(|g| g.dtype() == DType::F32) {
            GradientSpec::dense::<f32>(&dims, owner.clone())?
        } else {
            GradientSpec::dense::<BF16>(&dims, owner.clone())?
        };
        Ok([OutputSpec {
            value: ValueSpec::dense::<BF16>(&dims, owner)?,
            cotangent: Some(gradient),
        }])
    }
    async fn forward(self, inputs: &[Tensor; 3], cx: ForwardContext<'_>) -> Result<Forward<Tensor, Backward>> {
        let [query, keys, values] = inputs;
        let heads = u32::try_from(query.layout().dim(1))?;
        let cache = shape::cat(&[keys, values], 0).await?;
        let (output, lse) = flash_attention::<BF16>(
            &query.device().to_owned(),
            keys,
            values,
            &self.batch,
            query,
            heads,
            self.kv_heads,
            self.dim,
            self.batch.block_size,
            self.scale,
            self.window,
            self.tracked,
        )
        .await?;
        cx.finish(output.clone(), |save| {
            let flash = self.batch.flash.as_ref().context("missing attention metadata")?;
            let lse = lse.context("tracked attention needs final LSE")?;
            let backward = Backward {
                query: save.input(0)?,
                keys: save.input(1)?,
                values: save.input(2)?,
                output: save.output(0)?,
                cache: save.auxiliary(&cache),
                lse: save.auxiliary(&lse),
                tables: save.auxiliary(&self.batch.tables),
                queries: save.auxiliary(&self.batch.queries),
                tiles: save.auxiliary(&flash.tiles),
                groups: save.auxiliary(&flash.groups),
                tile_count: u32::try_from(flash.tiles.layout().dim(0))?,
                group_count: u32::try_from(flash.groups.layout().dim(0))?,
                tile_rows: u32::try_from(flash.rows)?,
                block_size: if self.batch.block_size == 0 {
                    self.capacity as u32
                } else {
                    self.batch.block_size
                },
                scale: self.scale,
                window: self.window,
                round_probability: self.round_probability,
                causal: flash.causal,
                key_length: self.batch.max_len,
            };
            #[cfg(feature = "dynamic")]
            if let Device::Dynamic(provider) = query.device().to_owned() {
                // Check the adjoint before publishing a tracked result. The new
                // dense BF16 output also models the eventual packed BF16 seed.
                let device = query.device().to_owned();
                let shape = [self.batch.tokens, heads as usize, self.dim as usize];
                let expanded = [self.capacity, shape[1], shape[2]];
                let dq = ValueSpec::dense::<f32>(&shape, device.clone())?;
                let kv = ValueSpec::dense::<f32>(&expanded, device.clone())?;
                Kernel::new(&device, &MODULE, &clumsy_attention_stream_backward_bf16::TYPED).offered_fresh(
                    &provider,
                    &[
                        query,
                        &cache,
                        &output,
                        &output,
                        &lse,
                        &self.batch.tables,
                        &self.batch.queries,
                    ],
                    &[dq, kv.clone(), kv.clone()],
                    |i, o, _| Ok(backward.packet(i, o, None, [true; 3])?.stream(self.round_probability)),
                )?;
                let group = heads as usize / self.kv_heads as usize;
                if (keys.requires_grad() || values.requires_grad()) && use_finalize(group, keys.numel()) {
                    let shape = [self.capacity, self.kv_heads as usize, self.dim as usize];
                    let result = ValueSpec::dense::<BF16>(&shape, device.clone())?;
                    Kernel::new(&device, &MODULE, &clumsy_attention_backward_finalize::TYPED).offered_fresh(
                        &provider,
                        &[],
                        &[kv, result],
                        |_, o, _| finalize_packet(o[0].dense::<f32>()?, &o[1], group, Some(self.scale)),
                    )?;
                }
            }
            Ok(backward)
        })
    }
}
struct Backward {
    query: Saved,
    keys: Saved,
    values: Saved,
    output: Saved,
    cache: Saved,
    lse: Saved,
    tables: Saved,
    queries: Saved,
    tiles: Saved,
    groups: Saved,
    tile_count: u32,
    group_count: u32,
    tile_rows: u32,
    block_size: u32,
    scale: f32,
    window: Option<u32>,
    causal: bool,
    round_probability: bool,
    key_length: u32,
}
impl Backward {
    fn packet(
        &self,
        input: &[Input<'_>],
        output: &[Output<'_>],
        schedule: Option<u32>,
        needed: [bool; 3],
    ) -> Result<BackwardArgs> {
        let prepared = schedule.is_some();
        let q = input[0].layout();
        let cache = input[1].layout();
        Ok(BackwardArgs {
            query: Global::new(input[0].dense()?),
            cache: Global::new(input[1].dense()?),
            output: Global::new(input[2].dense()?),
            grad: Global::new(input[3].dense()?),
            lse: Global::new(input[4].dense()?),
            tables: Global::new(input[5].dense()?),
            queries: Global::new(input[6].dense()?),
            dq: Global::new_mut(if prepared {
                core::ptr::null_mut()
            } else {
                output[0].dense()?
            }),
            dk: Global::new_mut(output[1].dense()?),
            dv: Global::new_mut(output[2].dense()?),
            query_strides: std::array::from_fn(|i| q.stride(i) as u64),
            value_offset: (cache.numel() / 2) as u64,
            tokens: u32::try_from(q.dim(0))?,
            heads: u32::try_from(q.dim(1))?,
            kv_heads: u32::try_from(cache.dim(1))?,
            dim: u32::try_from(q.dim(2))?,
            block_size: self.block_size,
            scale: self.scale,
            window: self.window.unwrap_or(0),
            causal: u32::from(self.causal),
            key_length: self.key_length,
            schedule: schedule.unwrap_or(0),
            tiles: Global::new(if prepared { input[7].dense()? } else { core::ptr::null() }),
            tile_count: if prepared { self.tile_count } else { 0 },
            group_count: if prepared { self.group_count } else { 0 },
            groups: Global::new(if prepared { input[8].dense()? } else { core::ptr::null() }),
            delta: Global::new(if prepared { input[9].dense()? } else { core::ptr::null() }),
            dq_accum: Global::new_mut(if prepared {
                output[0].dense()?
            } else {
                core::ptr::null_mut()
            }),
            tile_rows: self.tile_rows,
            requested: u32::from(needed[0]) | (u32::from(needed[1]) << 1) | (u32::from(needed[2]) << 2),
        })
    }
}

fn use_finalize(group: usize, elements: usize) -> bool {
    // Larger groups may select the column tree; a single retained element
    // selects the native full-sum tree. Preserve those routes.
    group == 1 || ((2..128).contains(&group) && elements != 1)
}

fn finalize_packet(source: *const f32, output: &Output<'_>, group: usize, scale: Option<f32>) -> Result<FinalizeArgs> {
    Ok(FinalizeArgs {
        source: Global::new(source),
        output: Global::new_mut(output.dense()?),
        elements: u64::try_from(output.layout().numel())?,
        dim: u32::try_from(output.layout().dim(2))?,
        group: u32::try_from(group)?,
        scale: scale.unwrap_or(1.0),
        scaled: u32::from(scale.is_some()),
    })
}

impl Vjp<3, 1> for Backward {
    async fn gradients(
        &self,
        cx: &BackwardContext<'_>,
        [grad]: &[Option<&Tensor>; 1],
        needed: [bool; 3],
    ) -> Result<[Contribution; 3]> {
        let Some(grad) = grad else {
            return Ok(needed.map(|needed| {
                if needed {
                    Contribution::Zero
                } else {
                    Contribution::Unrequested
                }
            }));
        };
        let query = cx.value(&self.query)?;
        let keys = cx.value(&self.keys)?;
        let values = cx.value(&self.values)?;
        let output = cx.value(&self.output)?;
        let cache = cx.value(&self.cache)?;
        let lse = cx.value(&self.lse)?;
        let tables = cx.value(&self.tables)?;
        let queries = cx.value(&self.queries)?;
        let grad = grad.to_dtype(DType::BF16).await?.contiguous().await?;
        let device = query.device().to_owned();
        let shape = query.layout().dims().collect::<Vec<_>>();
        let kv_shape = keys.layout().dims().collect::<Vec<_>>();
        let expanded = [kv_shape[0], shape[1], shape[2]];
        let dim = u32::try_from(shape[2])?;
        let entry = if self.round_probability {
            &clumsy_masked_backward_bf16::TYPED
        } else {
            &clumsy_paged_backward_bf16::TYPED
        };
        let schedule = if clumsy_kernels::nn::paged::backward::shared_bytes(dim, 0) != 0
            && shape[0] != 0
            && self.tile_count != 0
            && self.group_count != 0
        {
            let available = match &device {
                Device::Cpu => Some(usize::MAX),
                #[cfg(feature = "cuda")]
                Device::Cuda(device) => {
                    let resources = device.modules().borrow_mut().resources(&MODULE, entry)?;
                    Some(
                        device
                            .gpu()
                            .shared_bytes_per_workgroup_optin
                            .saturating_sub(resources.static_shared_bytes),
                    )
                }
                #[cfg(feature = "hip")]
                Device::Hip(device) => {
                    let resources = device.modules().borrow_mut().resources(&MODULE, entry)?;
                    Some(
                        resources.max_dynamic_shared_bytes.min(
                            device
                                .gpu()
                                .shared_bytes_per_workgroup_optin
                                .saturating_sub(resources.static_shared_bytes),
                        ),
                    )
                }
                #[cfg(feature = "dynamic")]
                Device::Dynamic(_) => None,
            };
            available
                .map(|bytes| select_schedule(dim, bytes).context("insufficient shared memory for FA2 backward"))
                .transpose()?
        } else {
            None
        };
        let prepared = schedule.is_some();
        let dq_elements = if prepared {
            accumulator_elements(self.tile_count, u32::try_from(shape[1])?, dim, self.tile_rows)
                .context("FA2 gradient accumulator extent overflow")?
        } else {
            0
        };
        let (mut dq, delta) = if prepared {
            // SAFETY: saved O and rounded dO are dense BF16 of the same shape.
            // Preparation initializes every fresh delta and dQ value; the main
            // launch follows it on the owner stream before reading either output.
            let [delta, dq] = unsafe {
                Kernel::new(&device, &MODULE, &clumsy_attention_backward_prepare::TYPED)
                    .allocate_mut(
                        &[&output, &grad],
                        [
                            ValueSpec::dense::<f32>(&shape[..2], device.clone())?,
                            ValueSpec::dense::<f32>(&[usize::try_from(dq_elements)?], device.clone())?,
                        ],
                        &[],
                        &(),
                        |input, output, _| {
                            Ok(PrepareArgs {
                                output: Global::new(input[0].dense()?),
                                grad: Global::new(input[1].dense::<BF16>()?.cast::<u8>()),
                                delta: Global::new_mut(output[0].dense()?),
                                dq: Global::new_mut(output[1].dense()?),
                                rows: u64::try_from(shape[0] * shape[1])?,
                                dim: u32::try_from(shape[2])?,
                                grad_is_f32: 0,
                                dq_elements,
                            })
                        },
                    )
                    .await?
            };
            (dq, Some(delta.into_tensor()))
        } else {
            (TensorMut::full(0f32, &shape, &device).await?, None)
        };
        let mut dk = TensorMut::full(0f32, &expanded, &device).await?;
        let mut dv = TensorMut::full(0f32, &expanded, &device).await?;
        // SAFETY: `write_into` rejects aliasing among dq/dk/dv and the inputs; outputs are fresh zero-filled F32 of the
        // kernel's shapes, `cache` is cat(keys, values) split at `keys.numel()`, and tables, queries and LSE are the
        // forward's saved snapshot.
        unsafe {
            #[cfg(feature = "cuda")]
            if let (Device::Cuda(device), Some(schedule)) = (&device, schedule) {
                let shared = clumsy_kernels::nn::paged::backward::shared_bytes(dim, schedule);
                if shared != 0 {
                    device.set_max_dynamic_shared_bytes(&MODULE, entry, shared)?;
                }
            }
            let mut inputs = vec![&query, &cache, &output, &grad, &lse, &tables, &queries];
            let (tiles, groups);
            if let Some(delta) = &delta {
                tiles = cx.value(&self.tiles)?;
                groups = cx.value(&self.groups)?;
                inputs.extend([&tiles, &groups]);
                inputs.push(delta);
            }
            let gradients = &mut [&mut dq, &mut dk, &mut dv];
            match &device {
                #[cfg(feature = "dynamic")]
                Device::Dynamic(_) => {
                    Kernel::new(&device, &MODULE, &clumsy_attention_stream_backward_bf16::TYPED)
                        .write_into(&inputs, gradients, &[], &(), |i, o, _| {
                            Ok(self.packet(i, o, None, needed)?.stream(self.round_probability))
                        })
                        .await?
                }
                _ => {
                    Kernel::new(&device, &MODULE, entry)
                        .write_into(&inputs, gradients, &[], &(), |i, o, _| {
                            self.packet(i, o, schedule, needed)
                        })
                        .await?
                }
            }
        }
        // Raw launch preparation keeps all three buffers. Fast skips unrequested
        // products; both policies finalize only the requested gradients.
        let dq = if !needed[0] {
            None
        } else if prepared {
            let tiles = cx.value(&self.tiles)?;
            // SAFETY: preparation initialized every padded accumulator slot;
            // main has finished enqueueing its unscaled additions on this owner.
            // Saved tiles partition the dense logical output, including empty keys.
            let [result] = unsafe {
                Kernel::new(&device, &MODULE, &clumsy_attention_backward_convert::TYPED)
                    .allocate(
                        &[&dq, &tiles],
                        [ValueSpec::dense::<f32>(&shape, device.clone())?],
                        &[],
                        &(),
                        |input, output, _| {
                            Ok(ConvertArgs {
                                accumulator: Global::new(input[0].dense()?),
                                tiles: Global::new(input[1].dense()?),
                                dq: Global::new_mut(output[0].dense()?),
                                tile_count: self.tile_count,
                                heads: u32::try_from(shape[1])?,
                                dim,
                                tile_rows: self.tile_rows,
                                scale: self.scale,
                            })
                        },
                    )
                    .await?
            };
            Some(result)
        } else {
            Some(dq.into_tensor())
        };
        // ATen FlashAttention writes per-query-head BF16 dK/dV, then sums
        // grouped heads. Combining the F32 head accumulators first differs.
        async fn grouped(value: &Tensor, shape: &[usize], heads: usize, scale: Option<f32>) -> Result<Tensor> {
            let group = heads / shape[1];
            if use_finalize(group, shape.iter().product()) {
                let device = value.device().to_owned();
                // SAFETY: raw accumulators are dense F32 in physical slot,
                // query-head, channel order. The completed backward launch has
                // accumulated all aliases before this disjoint BF16 allocation.
                let [output] = unsafe {
                    Kernel::new(&device, &MODULE, &clumsy_attention_backward_finalize::TYPED)
                        .allocate(
                            &[value],
                            [ValueSpec::dense::<BF16>(shape, device.clone())?],
                            &[],
                            &(),
                            |input, output, _| finalize_packet(input[0].dense()?, &output[0], group, scale),
                        )
                        .await?
                };
                return Ok(output);
            }
            let value = if let Some(scale) = scale {
                value.mul_scalar(scale).await?
            } else {
                value.clone()
            };
            crate::reduce::sum_to_shape(
                &value
                    .to_dtype(DType::BF16)
                    .await?
                    .to_dtype(DType::F32)
                    .await?
                    .reshape(&[shape[0], shape[1], heads / shape[1], shape[2]])?,
                &[shape[0], shape[1], 1, shape[2]],
            )
            .await?
            .reshape(shape)?
            .to_dtype(DType::BF16)
            .await
        }
        let dk = if needed[1] {
            Some(grouped(&dk, &kv_shape, shape[1], Some(self.scale)).await?)
        } else {
            None
        };
        let dv = if needed[2] {
            Some(grouped(&dv, &kv_shape, shape[1], None).await?)
        } else {
            None
        };
        let mut result = [
            Contribution::Unrequested,
            Contribution::Unrequested,
            Contribution::Unrequested,
        ];
        for (i, (input, gradient)) in [&query, &keys, &values].into_iter().zip([dq, dk, dv]).enumerate() {
            if let Some(gradient) = gradient {
                result[i] = Contribution::Value(
                    gradient
                        .to_dtype(input.gradient_spec().context("requested attention input")?.dtype())
                        .await?,
                );
            }
        }
        Ok(result)
    }
}
