use super::*;
use crate::operation::{
    Contribution,
    GradientSink,
    record::{
        SingleRule,
        record_single,
    },
};
use clumsy_compute::memory::Global;
use clumsy_kernels::indexing::backward::{
    IndexBackwardArgs,
    flat::{
        self,
        FlatArgs,
        FlatKernel,
    },
};

#[derive(Debug)]
struct Index {
    axis: usize,
    op: IndexOp,
    name: &'static str,
    graph: bool,
}
impl<const N: usize> SingleRule<N> for Index {
    fn key(&self) -> &'static str {
        self.name
    }
    fn names(&self) -> &'static [&'static str] {
        if N == 2 {
            &["source", "indices"]
        } else {
            &["source", "indices", "base"]
        }
    }
    fn graph(&self) -> bool {
        self.graph
    }
    fn supports_jvp(&self, _: bool) -> bool {
        self.graph
    }
    async fn tangent(
        &self,
        inputs: &[Tensor; N],
        output: &Tensor,
        tangents: &[Option<&Tensor>; N],
    ) -> Result<Option<Tensor>> {
        let source = tangents[0];
        let base = tangents.get(2).copied().flatten();
        let indices = &inputs[1];
        if source.is_none() && base.is_none() {
            return Ok(None);
        }
        match self.op {
            IndexOp::IndexSelect => {
                return match source {
                    Some(value) => Ok(Some(value.index_select(indices, self.axis).await?)),
                    None => Ok(None),
                };
            }
            IndexOp::Gather => {
                return match source {
                    Some(value) => Ok(Some(value.gather(indices, self.axis).await?)),
                    None => Ok(None),
                };
            }
            IndexOp::IndexAdd | IndexOp::ScatterAdd if source.is_none() => {
                // The base-only tangent is an identity, but the saved map must
                // still reject an index alias made invalid since forward.
                let prepared = PreparedIndex::new(
                    self.op,
                    inputs[0].layout(),
                    indices.layout(),
                    inputs.get(2).map(Tensor::layout),
                    self.axis,
                )?;
                validate_saved(indices, &prepared).await?;
                return Ok(base.cloned());
            }
            _ => {}
        }
        let zero = async |value: &Tensor| {
            crate::data::scalar_like(value, 0.)
                .await?
                .broadcast_as(&value.layout().dims().collect::<crate::ShapeVec>())
        };
        let source = match source {
            Some(value) => value.clone(),
            None => zero(&inputs[0]).await?,
        };
        let base = match base {
            Some(value) => value.clone(),
            None => zero(output).await?,
        };
        // Apply one checked map: this retains overwrite selection and base-first
        // additive accumulation, in the operation's own duplicate order, without
        // zero-mask products.
        Ok(Some(match self.op {
            IndexOp::Scatter => base.scatter(indices, &source, self.axis).await?,
            IndexOp::ScatterAdd => base.scatter_add(indices, &source, self.axis).await?,
            IndexOp::IndexAdd => base.index_add(indices, &source, self.axis).await?,
            _ => unreachable!("selection JVP returned above"),
        }))
    }
    async fn backward(
        &self,
        inputs: &[Tensor; N],
        _: &Tensor,
        grad: &Tensor,
        sink: &mut GradientSink<'_>,
    ) -> Result<()> {
        let (source, base) = gradients(&inputs[0], &inputs[1], inputs.get(2), self.axis, self.op, grad).await?;
        sink.contribute(0, source.map_or(Contribution::Unrequested, Contribution::Value))
            .await?;
        sink.contribute(1, Contribution::Unrequested).await?;
        if N == 3 {
            sink.contribute(2, base.map_or(Contribution::Unrequested, Contribution::Value))
                .await?;
        }
        Ok(())
    }
}
pub(super) fn record(
    output: Tensor,
    inputs: &[&Tensor],
    axis: usize,
    op: IndexOp,
    name: &'static str,
    gradient: &'static crate::spec::GradientServices,
) -> Result<Tensor> {
    let (source, indices) = (inputs[0], inputs[1]);
    let rule = Index {
        axis,
        op,
        name,
        graph: source.dtype() != DType::BF16,
    };
    if let Some(&base) = inputs.get(2) {
        record_single(output, [source.clone(), indices.clone(), base.clone()], rule, gradient)
    } else {
        record_single(output, [source.clone(), indices.clone()], rule, gradient)
    }
}
// The shared adjoint kernels are linear in their actual seed. Retain that
// operand, not the primal values, and transpose with the checked forward maps.
#[derive(Debug)]
struct IndexAdjoint {
    axis: usize,
    mode: u32,
}
impl SingleRule<2> for IndexAdjoint {
    fn key(&self) -> &'static str {
        "clumsy.index.adjoint"
    }
    fn names(&self) -> &'static [&'static str] {
        &["seed", "indices"]
    }
    fn graph(&self) -> bool {
        true
    }
    fn supports_jvp(&self, _: bool) -> bool {
        true
    }
    #[allow(clippy::await_holding_refcell_ref)] // Keep validation and the seeded adjoint on the same IDs.
    async fn tangent(
        &self,
        [seed, indices]: &[Tensor; 2],
        output: &Tensor,
        [tangent, _]: &[Option<&Tensor>; 2],
    ) -> Result<Option<Tensor>> {
        let Some(tangent) = tangent else {
            return Ok(None);
        };
        let prepared = match self.mode {
            0 => PreparedIndex::new(IndexOp::Gather, output.layout(), indices.layout(), None, self.axis)?,
            2 => PreparedIndex::new(
                IndexOp::Scatter,
                output.layout(),
                indices.layout(),
                Some(seed.layout()),
                self.axis,
            )?,
            3 => PreparedIndex::new(
                IndexOp::Scatter,
                indices.layout(),
                indices.layout(),
                Some(seed.layout()),
                self.axis,
            )?,
            _ => unreachable!("recorded gather/overwrite adjoint"),
        };
        let _ids = indices.storage().read()?;
        validate_saved(indices, &prepared).await?;
        // This rule is linear in seed: its tangent uses the SAME fused map,
        // with the actual tangent's strides/history, rather than its transpose.
        macro_rules! values {
            ($I:ty) => {
                match tangent.dtype() {
                    DType::F32 => {
                        run_adjoint::<$I, f32, f32>(indices, tangent, output.layout(), self.axis, self.mode, false)
                            .await
                    }
                    DType::F64 => {
                        run_adjoint::<$I, f64, f64>(indices, tangent, output.layout(), self.axis, self.mode, false)
                            .await
                    }
                    _ => unreachable!("validated JVP domain"),
                }
            };
        }
        Ok(Some(match indices.dtype() {
            DType::U8 => values!(u8),
            DType::U16 => values!(u16),
            DType::U24 => values!(crate::U24),
            DType::U32 => values!(u32),
            DType::I64 => values!(i64),
            _ => unreachable!("validated index dtype"),
        }?))
    }
    async fn backward(
        &self,
        [seed, indices]: &[Tensor; 2],
        _: &Tensor,
        grad: &Tensor,
        sink: &mut GradientSink<'_>,
    ) -> Result<()> {
        if crate::autograd::recording() {
            family::check_same_dtype(grad, "index adjoint backward")?;
        }
        let zero = async |layout: &DynLayout| {
            family::float_gradient(grad.dtype(), "index adjoint backward")?
                .zeros_on(layout, &grad.device().to_owned(), None)
                .await
                .map(|value| value.into_tensor())
        };
        let value = match self.mode {
            0 => grad.gather(indices, self.axis).await?,
            2 => zero(seed.layout()).await?.scatter(indices, grad, self.axis).await?,
            3 => grad.scatter(indices, &zero(indices.layout()).await?, self.axis).await?,
            _ => unreachable!("recorded gather/overwrite adjoint"),
        };
        sink.contribute(0, Contribution::Value(value)).await?;
        sink.contribute(1, Contribution::Unrequested).await
    }
}
async fn validate_saved(indices: &Tensor, prepared: &PreparedIndex) -> Result<()> {
    match indices.dtype() {
        DType::U8 => super::validate::<u8>(indices, prepared, "index JVP").await,
        DType::U16 => super::validate::<u16>(indices, prepared, "index JVP").await,
        DType::U24 => super::validate::<crate::U24>(indices, prepared, "index JVP").await,
        DType::U32 => super::validate::<u32>(indices, prepared, "index JVP").await,
        DType::I64 => super::validate::<i64>(indices, prepared, "index JVP").await,
        dtype => Err(TensorError::UnsupportedOperation {
            operation: "index dtype",
            dtype,
        }
        .into()),
    }
}
async fn gradients(
    source: &Tensor,
    indices: &Tensor,
    base: Option<&Tensor>,
    axis: usize,
    op: IndexOp,
    grad: &Tensor,
) -> Result<(Option<Tensor>, Option<Tensor>)> {
    let prepared = PreparedIndex::new(op, source.layout(), indices.layout(), base.map(Tensor::layout), axis)?;
    if !grad.layout().dims().eq(prepared.output_layout().dims()) {
        return Err(TensorError::ShapeMismatch.into());
    }
    let (source_grad, base_grad) = match indices.dtype() {
        DType::U8 => typed::<u8>(source, indices, base, axis, op, grad, &prepared).await,
        DType::U16 => typed::<u16>(source, indices, base, axis, op, grad, &prepared).await,
        DType::U24 => typed::<crate::U24>(source, indices, base, axis, op, grad, &prepared).await,
        DType::U32 => typed::<u32>(source, indices, base, axis, op, grad, &prepared).await,
        DType::I64 => typed::<i64>(source, indices, base, axis, op, grad, &prepared).await,
        dtype => Err(TensorError::UnsupportedOperation {
            operation: "index dtype",
            dtype,
        }
        .into()),
    }?;
    let source_grad = match source_grad {
        Some(value) => Some(
            value
                .to_dtype(source.gradient_spec().expect("tracked index source").dtype())
                .await?,
        ),
        None => None,
    };
    let base_grad = match base_grad {
        Some(value) => Some(
            value
                .to_dtype(base.unwrap().gradient_spec().expect("tracked index base").dtype())
                .await?,
        ),
        None => None,
    };
    Ok((source_grad, base_grad))
}
fn source_mode(op: IndexOp) -> u32 {
    match op {
        IndexOp::IndexSelect | IndexOp::Gather => 0,
        IndexOp::Scatter => 2,
        IndexOp::IndexAdd | IndexOp::ScatterAdd => 1,
    }
}

// Admission and execution must choose the same entry, including when a BF16
// update has a different cotangent precision on each side.
macro_rules! adjoint_types {
    ($seed:expr, $target:expr, $run:ident) => {
        match ($seed, $target) {
            (DType::BF16, DType::BF16) => $run!(crate::BF16, crate::BF16),
            (DType::BF16, DType::F32) => $run!(crate::BF16, f32),
            (DType::F32, DType::BF16) => $run!(f32, crate::BF16),
            (DType::F32, DType::F32) => $run!(f32, f32),
            (DType::F64, DType::F64) => $run!(f64, f64),
            _ => Err(TensorError::UnsupportedOperation {
                operation: "index backward",
                dtype: $seed,
            }
            .into()),
        }
    };
}

#[cfg(feature = "dynamic")]
pub(super) fn offered<I>(
    device: &crate::DynamicDevice,
    inputs: &[&Tensor],
    prepared: &PreparedIndex,
    axis: usize,
    checked: bool,
    seed: DType,
) -> Result<()>
where
    I: TensorElement
        + ValidateKernel
        + FlatKernel<f32>
        + FlatKernel<f64>
        + FlatKernel<crate::BF16>
        + FlatKernel<crate::BF16, f32>
        + FlatKernel<f32, crate::BF16>,
{
    use crate::execution::dynamic::planned_kernel;
    use clumsy_kernels::indexing::backward::IndexBackwardKernel;
    let indices = inputs[1];
    let ids = core::ptr::null::<I>().wrapping_add(indices.start_offset());
    // Even an unchecked selection revalidates its saved IDs in backward.
    if !checked && prepared.needs_validation() && indices.numel() != 0 {
        let args = ValidateArgs::new(
            ids,
            core::ptr::null_mut(),
            core::ptr::null(),
            indices.layout().rank(),
            indices.numel(),
            prepared.index_bound(),
        );
        planned_kernel::<u64, _>(
            device,
            &clumsy_kernels::INDEXING,
            I::VALIDATE,
            args,
            &[0, 1, 2],
            clumsy_kernels::indexing::arguments::validation_status_count(indices.numel()),
        )?;
    }
    let op = prepared.operation();
    let vector = op.vector_indices();
    let count = index_count(indices, axis, vector);
    let check = |target: &Tensor, mode| -> Result<()> {
        if target.numel() == 0 {
            return Ok(());
        }
        macro_rules! offer {
            ($G:ty, $O:ty) => {
                planned_kernel::<$O, _>(
                    device,
                    &clumsy_kernels::INDEXING,
                    <I as IndexBackwardKernel<$G, $O>>::BACKWARD,
                    adjoint_args(
                        target.layout(),
                        axis,
                        mode,
                        vector,
                        count,
                        [ids as usize, 0, 0, 0],
                    ),
                    &[0, 1, 2, 3],
                    target.numel(),
                )
            };
        }
        adjoint_types!(
            seed,
            target.gradient_spec().expect("tracked index value").dtype(),
            offer
        )
    };
    if inputs[0].requires_grad() {
        check(inputs[0], source_mode(op))?;
    }
    if let Some(&base) = inputs.get(2)
        && let Some(gradient) = base.gradient_spec()
    {
        if op == IndexOp::Scatter {
            check(base, 3)?;
        } else if gradient.dtype() != seed {
            // Additive updates return the seed itself, narrowed only at the base boundary.
            crate::cast::contiguous_cast_offered::<f32, crate::BF16>(device, 0, base.numel())?;
        }
    }
    Ok(())
}

#[allow(clippy::await_holding_refcell_ref)] // Hold saved IDs across validation and both gradient writes.
async fn typed<I>(
    source: &Tensor,
    indices: &Tensor,
    base: Option<&Tensor>,
    axis: usize,
    op: IndexOp,
    grad: &Tensor,
    prepared: &PreparedIndex,
) -> Result<(Option<Tensor>, Option<Tensor>)>
where
    I: TensorElement
        + ValidateKernel
        + FlatKernel<f32>
        + FlatKernel<f64>
        + FlatKernel<crate::BF16>
        + FlatKernel<crate::BF16, f32>
        + FlatKernel<f32, crate::BF16>,
{
    let graph = crate::autograd::recording();
    if graph {
        family::check_same_dtype(grad, "index backward")?;
    }
    // Saved index tensors can have writable aliases. Revalidate before any
    // gradient write instead of treating forward-time validation as a snapshot.
    let _ids = indices.storage().read()?;
    super::validate::<I>(indices, prepared, "index backward").await?;
    if graph && matches!(op, IndexOp::IndexSelect | IndexOp::IndexAdd | IndexOp::ScatterAdd) {
        // The vector-index pair is closed under reverse differentiation. Reuse
        // ordered accumulation and sentinel branches with the actual seed.
        let source_grad = if source.requires_grad() {
            Some(if op == IndexOp::IndexSelect {
                let zero = source
                    .gradient_spec()
                    .expect("index source contract")
                    .zeros(None)
                    .await?
                    .into_tensor();
                zero.index_add(indices, grad, axis).await?
            } else if op == IndexOp::IndexAdd {
                grad.index_select(indices, axis).await?
            } else {
                grad.gather(indices, axis).await?
            })
        } else {
            None
        };
        let base_grad = base.filter(|value| value.requires_grad()).map(|_| grad.clone());
        return Ok((source_grad, base_grad));
    }
    let run = async |target: &Tensor, mode: u32| {
        macro_rules! run {
            ($G:ty, $O:ty) => {
                run_adjoint::<I, $G, $O>(indices, grad, target.layout(), axis, mode, op.vector_indices()).await
            };
        }
        adjoint_types!(
            grad.dtype(),
            target.gradient_spec().expect("tracked index value").dtype(),
            run
        )
    };
    let source_grad = if source.requires_grad() {
        Some(run(source, source_mode(op)).await?)
    } else {
        None
    };
    let base_grad = if let Some(base) = base
        && base.requires_grad()
    {
        Some(if op == IndexOp::Scatter {
            run(base, 3).await?
        } else {
            grad.clone()
        })
    } else {
        None
    };
    Ok((source_grad, base_grad))
}
fn index_count(indices: &Tensor, axis: usize, vector: bool) -> usize {
    if vector {
        indices.numel()
    } else {
        indices.layout().dim(axis)
    }
}

fn adjoint_args<I, T, O>(
    target: &DynLayout,
    axis: usize,
    mode: u32,
    vector: bool,
    count: usize,
    [ids, grad, out, metadata]: [usize; 4],
) -> IndexBackwardArgs<I, T, O> {
    IndexBackwardArgs {
        indices: Global::new(ids as *const I),
        gradient: Global::new(grad as *const T),
        output: Global::new_mut(out as *mut O),
        axes: clumsy_compute::element::packet::Axes::external(Global::new(metadata as *const u64), target.rank()),
        len: target.numel() as u64,
        axis: axis as u64,
        index_count: count as u64,
        mode,
        vector_indices: u32::from(vector),
    }
}

async fn run_adjoint<
    I: TensorElement + FlatKernel<T, O>,
    T: TensorElement + IndexValue,
    O: TensorElement + IndexValue,
>(
    indices: &Tensor,
    grad: &Tensor,
    target: &DynLayout,
    axis: usize,
    mode: u32,
    vector: bool,
) -> Result<Tensor> {
    let count = index_count(indices, axis, vector);
    let rank = target.rank();
    let mut axes = Vec::with_capacity(rank * 4);
    axes.extend(target.dims().map(|n| n as u64));
    axes.extend(grad.layout().dims().map(|n| n as u64));
    axes.extend(
        grad.layout()
            .strides()
            .map(|s| if grad.numel() == 0 { 0 } else { s as u64 }),
    );
    axes.extend((0..rank).map(|a| {
        if indices.numel() == 0 {
            0
        } else if vector {
            if a == axis {
                indices.layout().stride(0) as u64
            } else {
                0
            }
        } else {
            indices.layout().stride(a) as u64
        }
    }));
    let bytes = family::output_bytes(target.numel(), size_of::<O>())?;
    let bind = |p: &[usize], out: usize, metadata: usize| {
        adjoint_args::<I, T, O>(target, axis, mode, vector, count, [p[0], p[1], out, metadata])
    };
    let use_flat = if mode == 0 && vector && target.numel() != 0 {
        let shared_bytes = match grad.device() {
            crate::DeviceRef::Cpu => clumsy_kernels::indexing::operations::SCATTER_SHARED_BYTES,
            #[cfg(feature = "cuda")]
            crate::DeviceRef::Cuda(device) => {
                let function = device
                    .modules()
                    .borrow_mut()
                    .resources(&clumsy_kernels::INDEXING, &I::BACKWARD)?;
                clumsy_kernels::indexing::backward::shared_bytes(&clumsy_compute::launch::LaunchContext {
                    gpu: device.gpu(),
                    function: &function,
                })
            }
            #[cfg(feature = "hip")]
            crate::DeviceRef::Hip(device) => {
                let function = device
                    .modules()
                    .borrow_mut()
                    .resources(&clumsy_kernels::INDEXING, &I::BACKWARD)?;
                clumsy_kernels::indexing::backward::shared_bytes(&clumsy_compute::launch::LaunchContext {
                    gpu: device.gpu(),
                    function: &function,
                })
            }
            #[cfg(feature = "dynamic")]
            crate::DeviceRef::Dynamic(_) => 0,
        };
        flat::admitted(target.numel(), target.dim(axis), count, shared_bytes)
    } else {
        false
    };
    let layout = DynLayout::contiguous(target)?;
    let allocation = match grad.device() {
        #[cfg(feature = "dynamic")]
        crate::DeviceRef::Dynamic(device) => {
            // SAFETY: every target gathers its own validated contributions
            // from the seed and writes exactly one result, including zeros.
            unsafe {
                super::launch_shader::<O, _>(
                    device,
                    &[indices, grad],
                    &layout,
                    &axes,
                    I::BACKWARD,
                    |reads, out, axes| {
                        Ok(bind(
                            &[reads[0].dense::<I>()? as usize, reads[1].dense::<T>()? as usize],
                            out as usize,
                            axes as usize,
                        ))
                    },
                )
                .await?
            }
        }
        _ if use_flat => family::launch(
            family::Family::Indexing,
            &[indices, grad],
            bytes,
            &axes,
            I::FLAT,
            "index backward",
            |p, out, metadata| FlatArgs {
                selection: bind(p, out, metadata),
                destinations: target.dim(axis) as u64,
            },
        )?,
        _ => family::launch(
            family::Family::Indexing,
            &[indices, grad],
            bytes,
            &axes,
            I::BACKWARD,
            "index backward",
            bind,
        )?,
    };
    let output = Tensor::from_storage(
        // SAFETY: the index backward entry generates all len = target numel O values of this fresh allocation
        // (zero for absent contributors), inline on CPU or enqueued on the grad owner's stream by
        // family::launch.
        unsafe { Storage::initialized(O::DTYPE, allocation) },
        layout,
        0,
    )?;
    // Mode 0 owns gather's smaller off-axis domains; modes 2/3 own the
    // last-writer decisions. Keep their exact branch-before-read behavior.
    if crate::autograd::recording() && grad.requires_grad() {
        record_single(
            output,
            [grad.clone(), indices.clone()],
            IndexAdjoint { axis, mode },
            family::float_gradient(O::DTYPE, "index backward")?,
        )
    } else {
        Ok(output)
    }
}
