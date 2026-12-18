//! Logical-value STE edges and immutable FP8 page versions. Producer slices are
//! retained instead of building a dense BF16 history; the shared matrix adjoint
//! returns dense logical gradients to those original projection inputs.
use super::*;
use crate::Fp8Scale;
use crate::operation::{
    Contribution,
    record::{
        OutputSlot,
        Recorded,
    },
    sink::Targets,
};
use clumsy_kernels::nn::paged::flash::fp8_backward as backward;
use clumsy_kernels::nn::paged::flash::prepare::{
    PrepareArgs,
    clumsy_attention_backward_prepare,
};
use futures_util::FutureExt;
use futures_util::future::LocalBoxFuture;

#[derive(Clone)]
pub(super) struct Producer {
    page: u32,
    start: usize,
    count: usize,
    values: [Tensor; 2],
}
pub(super) fn copy_page(cache: &mut Fp8PagedKv, source: u32, destination: u32) {
    for history in &mut cache.history {
        let copied = history
            .iter()
            .filter(|p| p.page == source)
            .cloned()
            .map(|mut p| {
                p.page = destination;
                p
            })
            .collect::<Vec<_>>();
        history.retain(|p| p.page != destination);
        history.extend(copied);
    }
}
pub(super) async fn append(
    cache: &mut Fp8PagedKv,
    layer: usize,
    batch: &PagedBatch,
    key: &Tensor,
    value: &Tensor,
) -> Result<()> {
    let history = &mut cache.history[layer];
    let size = cache.block_size as usize;
    let mut token = 0;
    while token < batch.tokens {
        let slot = batch.slots_host[token] as usize;
        let page = (slot / size) as u32;
        let first = slot % size;
        let mut count = 1;
        while token + count < batch.tokens
            && count < size - first
            && batch.slots_host[token + count] as usize == slot + count
        {
            count += 1;
        }
        history.retain(|p| p.page != page || p.start < first);
        for producer in history
            .iter_mut()
            .filter(|p| p.page == page && p.start + p.count > first)
        {
            producer.count = first - producer.start;
            producer.values = crate::autograd::with_recording(async {
                Ok::<_, anyhow::Error>([
                    producer.values[0].narrow(0, 0, producer.count)?,
                    producer.values[1].narrow(0, 0, producer.count)?,
                ])
            })
            .await?;
        }
        if crate::autograd::recording() && (key.requires_grad() || value.requires_grad()) {
            history.push(Producer {
                page,
                start: first,
                count,
                values: [key.narrow(0, token, count)?, value.narrow(0, token, count)?],
            });
        }
        token += count;
    }
    Ok(())
}
#[derive(Clone, Copy)]
struct Binding {
    operand: usize,
    start: usize,
    count: usize,
}
pub(super) async fn direct(
    batch: &PagedBatch,
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    options: Options,
) -> Result<Tensor> {
    let count = key.layout().dim(0);
    apply(
        batch,
        query,
        key,
        value,
        options,
        vec![query.clone(), key.clone(), value.clone()],
        vec![
            Binding {
                operand: 1,
                start: 0,
                count,
            },
            Binding {
                operand: 2,
                start: 0,
                count,
            },
        ],
        count,
    )
    .await
}
pub(super) async fn paged(
    cache: &Fp8PagedKv,
    layer: usize,
    batch: &PagedBatch,
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    options: Options,
) -> Result<Tensor> {
    let mut inputs = vec![query.clone()];
    let mut bindings = Vec::new();
    for producer in &cache.history[layer] {
        if batch.tables_host.contains(&producer.page) {
            for part in 0..2 {
                inputs.push(producer.values[part].clone());
                bindings.push(Binding {
                    operand: part + 1,
                    start: producer.page as usize * cache.block_size as usize + producer.start,
                    count: producer.count,
                });
            }
        }
    }
    apply(
        batch,
        query,
        key,
        value,
        options,
        inputs,
        bindings,
        cache.block_count as usize * cache.block_size as usize,
    )
    .await
}
async fn apply(
    batch: &PagedBatch,
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    options: Options,
    inputs: Vec<Tensor>,
    bindings: Vec<Binding>,
    capacity: usize,
) -> Result<Tensor> {
    let tracked = inputs.iter().any(Tensor::requires_grad);
    for input in &inputs {
        if let Some(spec) = input.gradient_spec() {
            ensure!(
                matches!(spec.dtype(), DType::BF16 | DType::F32),
                "FP8 attention requires BF16/F32 logical cotangents"
            );
        }
    }
    // The edge keeps the original logical inputs; backward reads the prepared
    // matrix operands. Scale selection and payload conversion are stop-gradient.
    let encoded = crate::autograd::no_grad(crate::quantized::fp8_to_e4(query)).await?;
    let key = if options.page_bytes == 0 {
        crate::autograd::no_grad(crate::quantized::fp8_to_e4(key)).await?
    } else {
        key.clone()
    };
    let value = if options.page_bytes == 0 {
        crate::autograd::no_grad(crate::quantized::fp8_to_e4(value)).await?
    } else {
        value.clone()
    };
    let (output, lse) = crate::autograd::no_grad(attention(batch, &encoded, &key, &value, options, tracked)).await?;
    let output = if tracked {
        let key = if options.page_bytes == 0 {
            key.detach()
        } else {
            key.copy().await?
        };
        let value = if options.page_bytes == 0 {
            value.detach()
        } else {
            value.copy().await?
        };
        let producer = std::rc::Rc::new(Attention {
            inputs,
            bindings,
            batch: batch.snapshot().await?,
            options,
            capacity,
            query: encoded.detach(),
            key,
            value,
            output: output.clone(),
            lse: lse.context("FP8 backward requires saved LSE")?,
            slots: [OutputSlot::new(Some(crate::spec::services::<f32>()))],
        });
        output.record_producer(producer, 0)?
    } else {
        output
    };
    output.to_dtype(query.dtype()).await
}
struct Attention {
    inputs: Vec<Tensor>,
    bindings: Vec<Binding>,
    batch: PagedBatch,
    options: Options,
    capacity: usize,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    output: Tensor,
    lse: Tensor,
    slots: [OutputSlot; 1],
}
impl std::fmt::Debug for Attention {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Fp8Attention")
            .field("inputs", &self.inputs.len())
            .finish_non_exhaustive()
    }
}
impl Recorded for Attention {
    fn key(&self) -> &'static str {
        "clumsy.nn.fp8_attention"
    }
    fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }
    fn slots(&self) -> &[OutputSlot] {
        &self.slots
    }
    fn saved_values<'a>(&'a self, visit: &mut dyn FnMut(&'a Tensor)) {
        for value in [
            &self.query,
            &self.key,
            &self.value,
            &self.output,
            &self.lse,
            &self.batch.tables,
            &self.batch.queries,
            &self.batch.slots,
        ] {
            visit(value);
        }
        if let Some(flash) = &self.batch.flash {
            visit(&flash.tiles);
        }
    }
    fn supports_graph(&self) -> bool {
        false
    }
    fn backward<'a>(
        &'a self,
        _: &'a std::rc::Rc<dyn Recorded>,
        _: &'a Tensor,
        gradients: &'a [Option<Tensor>],
        targets: &'a mut dyn Targets,
        graph: bool,
    ) -> LocalBoxFuture<'a, Result<()>> {
        async move {
            ensure!(!graph, "FP8 attention supports first-order gradients only");
            let values = if let Some(grad) = &gradients[0] {
                Some(self.gradients(grad).await?)
            } else {
                None
            };
            for (i, input) in self.inputs.iter().enumerate() {
                let contribution = if !targets.needed(i) {
                    Contribution::Unrequested
                } else if let Some(values) = &values {
                    let value = if i == 0 {
                        values[0].clone()
                    } else {
                        let binding = self.bindings[i - 1];
                        values[binding.operand].narrow(0, binding.start, binding.count)?
                    };
                    Contribution::Value(
                        value
                            .to_dtype(input.gradient_spec().context("requested FP8 input cotangent")?.dtype())
                            .await?,
                    )
                } else {
                    Contribution::Zero
                };
                targets.contribute(i, contribution).await?;
            }
            Ok(())
        }
        .boxed_local()
    }
}
impl Attention {
    async fn gradients(&self, grad: &Tensor) -> Result<[Tensor; 3]> {
        let device = self.query.device().to_owned();
        let shape = self.query.layout().dims().collect::<Vec<_>>();
        let dim = shape[2].next_power_of_two().max(32);
        let grad = grad.to_dtype(DType::F32).await?.contiguous().await?;
        let encoded = crate::quantized::quantize_with::<ScaledF8E4M3FN>(&grad, Fp8Scale::AbsMax).await?;
        // SAFETY: `output` is the saved dense BF16 [tokens, heads, dim] FA2 result and `grad` a contiguous F32 of the
        // same shape; preparation initializes every fresh delta row and dQ element.
        let [delta, mut dq] = unsafe {
            Kernel::new(&device, &MODULE, &clumsy_attention_backward_prepare::TYPED)
                .allocate_mut(
                    &[&self.output, &grad],
                    [
                        ValueSpec::dense::<f32>(&shape[..2], device.clone())?,
                        ValueSpec::dense::<f32>(&shape, device.clone())?,
                    ],
                    &[],
                    &(),
                    |input, output, _| {
                        Ok(PrepareArgs {
                            output: Global::new(input[0].dense()?),
                            grad: Global::new(input[1].dense::<f32>()?.cast::<u8>()),
                            delta: Global::new_mut(output[0].dense()?),
                            dq: Global::new_mut(output[1].dense()?),
                            rows: u64::try_from(shape[0] * shape[1])?,
                            dim: u32::try_from(shape[2])?,
                            grad_is_f32: 1,
                            dq_elements: u64::try_from(shape.iter().product::<usize>())?,
                        })
                    },
                )
                .await?
        };
        let delta = delta.into_tensor();
        let mut dk = TensorMut::full(
            0f32,
            &[self.capacity, self.options.kv_heads as usize, shape[2]],
            &device,
        )
        .await?;
        let mut dv = TensorMut::full(
            0f32,
            &[self.capacity, self.options.kv_heads as usize, shape[2]],
            &device,
        )
        .await?;
        let shared_limit = match &device {
            Device::Cpu => usize::MAX,
            #[cfg(feature = "dynamic")]
            Device::Dynamic(_) => anyhow::bail!("dynamic backend does not provide native FP8 attention backward"),
            #[cfg(feature = "cuda")]
            Device::Cuda(device) => device.gpu().shared_bytes_per_workgroup_optin,
            #[cfg(feature = "hip")]
            Device::Hip(device) => device.gpu().shared_bytes_per_workgroup,
        };
        let (entry, _shared) = backward::entry(dim, shared_limit)
            .context("unsupported FP8 backward tile or insufficient shared memory")?;
        #[cfg(feature = "cuda")]
        if let Device::Cuda(device) = &device {
            device.set_max_dynamic_shared_bytes(&MODULE, entry, _shared)?;
        }
        let metadata = self.batch.flash.as_ref().context("missing FP8 backward metadata")?;
        // SAFETY: the forward saved splits-one metadata, the final LSE (read only despite its mutable binding) and
        // immutable Q/K/V; dq/dk/dv are fresh zero-filled F32 covering tokens and `capacity` slots, and `write_into`
        // rejects aliasing.
        unsafe {
            Kernel::new(&device, &MODULE, entry)
                .write_into(
                    &[
                        &self.query,
                        &self.key,
                        &self.value,
                        &self.batch.tables,
                        &metadata.tiles,
                        &encoded,
                        &delta,
                        &self.lse,
                    ],
                    &mut [&mut dq, &mut dk, &mut dv],
                    &[],
                    &(),
                    |input, output, _| {
                        let mut forward =
                            arguments(input, &self.batch, [&self.query, &self.key, &self.value], self.options)?;
                        forward.attention.lse = Global::new_mut(input[7].dense::<f32>()?.cast_mut());
                        Ok(backward::Args {
                            forward,
                            grad: Global::new(input[5].encoded::<ScaledF8E4M3FN>()?.cast::<crate::F8E4M3FN>()),
                            grad_scale: Global::new(input[5].encoded_parameters::<ScaledF8E4M3FN>()?.cast::<f32>()),
                            delta: Global::new(input[6].dense()?),
                            dq: Global::new_mut(output[0].dense()?),
                            dk: Global::new_mut(output[1].dense()?),
                            dv: Global::new_mut(output[2].dense()?),
                        })
                    },
                )
                .await?;
        }
        Ok([dq.into_tensor(), dk.into_tensor(), dv.into_tensor()])
    }
}
