//! Persistent page values carry K/V producer edges. Copies are limited to
//! tracked execution: inference retains the mutable slab and its launch path.
use super::*;
use crate::operation::kernel::Input;
#[cfg(feature = "dynamic")]
use crate::operation::kernel::Output;
#[cfg(feature = "dynamic")]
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
#[cfg(feature = "dynamic")]
use clumsy_kernels::nn::stream::{
    FinalizeArgs,
    StreamBackwardArgs,
    clumsy_attention_backward_finalize,
    clumsy_attention_stream_backward_bf16,
};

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
        &cache::clumsy_cache_bf16::TYPED,
        #[cfg(feature = "dynamic")]
        &cache::clumsy_slab_bf16::TYPED,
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
        // Only the shader needs a single descriptor for K and V. Native
        // adjoints consume the saved, independently strided inputs directly.
        #[cfg(feature = "dynamic")]
        let cache = if matches!(query.device(), crate::DeviceRef::Dynamic(_)) {
            Some(shape::cat(&[keys, values], 0).await?)
        } else {
            None
        };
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
                #[cfg(feature = "dynamic")]
                cache: cache.as_ref().map(|v| save.auxiliary(v)),
                lse: save.auxiliary(&lse),
                tables: save.auxiliary(&self.batch.tables),
                #[cfg(feature = "dynamic")]
                queries: save.auxiliary(&self.batch.queries),
                tiles: save.auxiliary(&flash.tiles),
                groups: save.auxiliary(&flash.groups),
                tile_count: u32::try_from(flash.tiles.layout().dim(0))?,
                group_count: u32::try_from(flash.groups.layout().dim(0))?,
                block_size: self.batch.block_size,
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
                let capacity = keys.layout().dim(0);
                let expanded = [capacity, shape[1], shape[2]];
                let dq = ValueSpec::dense::<f32>(&shape, device.clone())?;
                let kv = ValueSpec::dense::<f32>(&expanded, device.clone())?;
                Kernel::new(&device, &MODULE, &clumsy_attention_stream_backward_bf16::TYPED).offered_fresh(
                    &provider,
                    &[
                        query,
                        cache.as_ref().context("missing shader KV")?,
                        &output,
                        &output,
                        &lse,
                        &self.batch.tables,
                        &self.batch.queries,
                    ],
                    &[dq, kv.clone(), kv.clone()],
                    |i, o, _| backward.stream(i, o),
                )?;
                let group = heads as usize / self.kv_heads as usize;
                if (keys.requires_grad() || values.requires_grad()) && use_finalize(group, keys.numel()) {
                    let shape = [capacity, self.kv_heads as usize, self.dim as usize];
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
    #[cfg(feature = "dynamic")]
    cache: Option<Saved>,
    lse: Saved,
    tables: Saved,
    #[cfg(feature = "dynamic")]
    queries: Saved,
    tiles: Saved,
    groups: Saved,
    tile_count: u32,
    group_count: u32,
    block_size: u32,
    scale: f32,
    window: Option<u32>,
    causal: bool,
    round_probability: bool,
    key_length: u32,
}
#[cfg(feature = "dynamic")]
impl Backward {
    fn stream(&self, input: &[Input<'_>], output: &[Output<'_>]) -> Result<StreamBackwardArgs> {
        let q = input[0].layout();
        let cache = input[1].layout();
        Ok(StreamBackwardArgs {
            query: Global::new(input[0].dense()?),
            cache: Global::new(input[1].dense()?),
            output: Global::new(input[2].dense()?),
            grad: Global::new(input[3].dense()?),
            lse: Global::new(input[4].dense()?),
            tables: Global::new(input[5].dense()?),
            queries: Global::new(input[6].dense()?),
            dq: Global::new_mut(output[0].dense()?),
            dk: Global::new_mut(output[1].dense()?),
            dv: Global::new_mut(output[2].dense()?),
            query_strides: std::array::from_fn(|i| q.stride(i) as u64),
            value_offset: (cache.numel() / 2) as u64,
            tokens: u32::try_from(q.dim(0))?,
            heads: u32::try_from(q.dim(1))?,
            kv_heads: u32::try_from(cache.dim(1))?,
            dim: u32::try_from(q.dim(2))?,
            block_size: if self.block_size == 0 {
                self.key_length
            } else {
                self.block_size
            },
            scale: self.scale,
            window: self.window.unwrap_or(0),
            causal: u32::from(self.causal),
            key_length: self.key_length,
            scale_log2: (f64::from(self.scale) * std::f64::consts::LOG2_E) as f32,
            round_probability: u32::from(self.round_probability),
        })
    }
}

#[cfg(feature = "dynamic")]
fn use_finalize(group: usize, elements: usize) -> bool {
    // Larger groups may select the column tree; a single retained element
    // selects the native full-sum tree. Preserve those routes.
    group == 1 || ((2..128).contains(&group) && elements != 1)
}

#[cfg(feature = "dynamic")]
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
        let lse = cx.value(&self.lse)?;
        let tables = cx.value(&self.tables)?;
        let grad = grad.to_dtype(DType::BF16).await?.contiguous().await?;
        let device = query.device().to_owned();
        let shape = query.layout().dims().collect::<Vec<_>>();
        let kv_shape = keys.layout().dims().collect::<Vec<_>>();
        let expanded = [kv_shape[0], shape[1], shape[2]];
        let dim = u32::try_from(shape[2])?;
        #[cfg(feature = "dynamic")]
        let stream = matches!(device, Device::Dynamic(_));
        #[cfg(not(feature = "dynamic"))]
        let stream = false;
        let resident = match &device {
            Device::Cpu => true,
            #[cfg(feature = "cuda")]
            Device::Cuda(cuda)
                if matches!(dim, 64 | 128) && cuda.gpu().shared_bytes_per_workgroup_optin >= flash::RESIDENT_BYTES =>
            {
                cuda.with_module(&MODULE, |r| Ok(r.image_fact::<AttentionImage>()?.resident))?
            }
            #[allow(unreachable_patterns)]
            _ => false,
        };
        let dense = !stream
            && needed == [true; 3]
            && self.block_size == 0
            && self.causal
            && !self.round_probability
            && self.window.is_none()
            && shape[0] == self.key_length as usize
            && (matches!(dim, 256 | 512) || (dim == 128 && resident));
        let (mut dq, delta) = if stream {
            (TensorMut::full(0f32, &shape, &device).await?, None)
        } else {
            // SAFETY: O and the packed cotangent are equal-sized dense BF16
            // rows. Preparation writes one delta per row and clears all dQ.
            let [delta, dq] = unsafe {
                Kernel::new(&device, &MODULE, &flash::clumsy_flash_prepare::TYPED)
                    .allocate_mut(
                        &[&output, &grad],
                        [
                            ValueSpec::dense::<f32>(&shape[..2], device.clone())?,
                            ValueSpec::dense::<f32>(&shape, device.clone())?,
                        ],
                        &[],
                        &(),
                        |i, o, _| {
                            Ok(flash::Prepare {
                                output: Global::new(i[0].dense()?),
                                grad: Global::new(i[1].dense()?),
                                delta: Global::new_mut(o[0].dense()?),
                                dq: Global::new_mut(o[1].dense()?),
                                rows: u64::try_from(shape[0] * shape[1])?,
                                dim,
                            })
                        },
                    )
                    .await?
            };
            (dq, Some(delta.into_tensor()))
        };
        let kv = async || {
            if dense {
                TensorMut::full(BF16::from_f32(0.), &expanded, &device).await
            } else {
                TensorMut::full(0f32, &expanded, &device).await
            }
        };
        let mut dk = kv().await?;
        let mut dv = kv().await?;
        let gradients = &mut [&mut dq, &mut dk, &mut dv];
        if let Some(delta) = delta {
            let tiles = cx.value(&self.tiles)?;
            let groups = cx.value(&self.groups)?;
            let inputs = [&query, &keys, &values, &grad, &lse, &tables, &tiles, &groups, &delta];
            let attention = |i: &[Input<'_>]| -> Result<flash::Attention> {
                let strides = |index: usize| std::array::from_fn(|a| i[index].layout().stride(a) as u64);
                Ok(flash::Attention {
                    query: Global::new(i[0].dense()?),
                    key: Global::new(i[1].dense()?),
                    value: Global::new(i[2].dense()?),
                    tables: Global::new(i[5].dense()?),
                    tiles: Global::new(i[6].dense()?),
                    query_strides: strides(0),
                    key_strides: strides(1),
                    value_strides: strides(2),
                    tokens: u32::try_from(shape[0])?,
                    heads: u32::try_from(shape[1])?,
                    kv_heads: u32::try_from(kv_shape[1])?,
                    dim,
                    tile_count: self.tile_count,
                    block_size: self.block_size,
                    max_len: self.key_length,
                    scale: self.scale,
                    causal: u32::from(self.causal),
                    window: self.window.unwrap_or(0),
                    masked: u32::from(self.round_probability),
                })
            };
            // SAFETY: the saved tables, tiles and groups describe the forward's
            // immutable inputs. dQ is prepared and dK/dV cover all physical
            // slots, expanded by query head. Only a complete self-attention
            // sequence has a unique writer for every BF16 KV destination.
            unsafe {
                if dense {
                    let entry = flash::DenseBackward::select(dim);
                    #[cfg(feature = "cuda")]
                    if dim == 128
                        && let Device::Cuda(gpu) = &device
                    {
                        gpu.set_max_dynamic_shared_bytes(&MODULE, &entry, flash::RESIDENT_BYTES)?;
                    }
                    Kernel::new(&device, &MODULE, &entry)
                        .write_into(&inputs, gradients, &[], &(), |i, o, _| {
                            Ok(flash::DenseBackward {
                                input: attention(i)?,
                                grad: Global::new(i[3].dense()?),
                                lse: Global::new(i[4].dense()?),
                                delta: Global::new(i[8].dense()?),
                                dq: Global::new_mut(o[0].dense()?),
                                dk: Global::new_mut(o[1].dense()?),
                                dv: Global::new_mut(o[2].dense()?),
                            })
                        })
                        .await?;
                } else {
                    let entry = if resident && matches!(dim, 64 | 128) {
                        let entry = flash::clumsy_flash_backward_resident::TYPED;
                        #[cfg(feature = "cuda")]
                        if let Device::Cuda(gpu) = &device {
                            gpu.set_max_dynamic_shared_bytes(&MODULE, &entry, flash::RESIDENT_BYTES)?;
                        }
                        entry
                    } else {
                        flash::Backward::select(dim)
                    };
                    Kernel::new(&device, &MODULE, &entry)
                        .write_into(&inputs, gradients, &[], &(), |i, o, _| {
                            Ok(flash::Backward {
                                input: attention(i)?,
                                groups: Global::new(i[7].dense()?),
                                group_count: self.group_count,
                                grad: Global::new(i[3].dense()?),
                                lse: Global::new(i[4].dense()?),
                                delta: Global::new(i[8].dense()?),
                                dq: Global::new_mut(o[0].dense()?),
                                dk: Global::new_mut(o[1].dense()?),
                                dv: Global::new_mut(o[2].dense()?),
                                requested: u32::from(needed[0])
                                    | (u32::from(needed[1]) << 1)
                                    | (u32::from(needed[2]) << 2),
                            })
                        })
                        .await?;
                }
            }
        } else {
            #[cfg(feature = "dynamic")]
            {
                let cache = cx.value(self.cache.as_ref().context("missing shader KV")?)?;
                let queries = cx.value(&self.queries)?;
                // SAFETY: as in preflight, the shader reads the saved contiguous
                // K/V pair and maps, with separate zeroed F32 destinations.
                unsafe {
                    Kernel::new(&device, &MODULE, &clumsy_attention_stream_backward_bf16::TYPED)
                        .write_into(
                            &[&query, &cache, &output, &grad, &lse, &tables, &queries],
                            gradients,
                            &[],
                            &(),
                            |i, o, _| self.stream(i, o),
                        )
                        .await?;
                }
            }
        }
        let dq = if !needed[0] {
            None
        } else if stream {
            Some(dq.into_tensor())
        } else if query.gradient_spec().context("requested attention query")?.dtype() == DType::F32 {
            // The stream worker already scaled dQ. On native backends keep
            // the accumulated F32 bits unless the query asks for BF16.
            Some(dq.into_tensor().mul_scalar(self.scale).await?)
        } else {
            Some(finish(&dq, &shape, 1, self.scale, &flash::clumsy_flash_finalize::TYPED).await?)
        };
        // ATen FlashAttention writes per-query-head BF16 dK/dV, then sums
        // grouped heads. Combining the F32 head accumulators first differs.
        async fn grouped(value: &Tensor, shape: &[usize], heads: usize, scale: Option<f32>) -> Result<Tensor> {
            let group = heads / shape[1];
            #[cfg(feature = "dynamic")]
            if matches!(value.device(), crate::DeviceRef::Dynamic(_)) {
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
                return crate::reduce::sum_to_shape(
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
                .await;
            }
            if value.dtype() == DType::BF16 {
                if group == 1 {
                    return Ok(value.clone());
                }
                finish(value, shape, group, 1., &flash::clumsy_flash_finalize_bf16::TYPED).await
            } else {
                finish(
                    value,
                    shape,
                    group,
                    scale.unwrap_or(1.),
                    &flash::clumsy_flash_finalize::TYPED,
                )
                .await
            }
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

async fn finish<T: TensorElement>(
    value: &Tensor,
    shape: &[usize],
    group: usize,
    scale: f32,
    entry: &clumsy_compute::TypedKernel<flash::Finalize<T>>,
) -> Result<Tensor> {
    let device = value.device().to_owned();
    // SAFETY: the accumulator covers shape[0] physical rows, each expanded
    // by query head. Finalize rounds per head before reducing each group.
    let [result] = unsafe {
        Kernel::new(&device, &MODULE, entry)
            .allocate(
                &[value],
                [ValueSpec::dense::<BF16>(shape, device.clone())?],
                &[],
                &(),
                |i, o, _| {
                    Ok(flash::Finalize {
                        source: Global::new(i[0].dense()?),
                        output: Global::new_mut(o[0].dense()?),
                        rows: u64::try_from(shape[0] * shape[1])?,
                        dim: u32::try_from(shape[2])?,
                        group: u32::try_from(group)?,
                        scale,
                    })
                },
            )
            .await?
    };
    Ok(result)
}
