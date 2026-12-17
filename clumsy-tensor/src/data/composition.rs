//! Semantic subranges and concatenation over the existing view/copy/index paths.
use crate::storage::Allocation;
use crate::{
    DynLayout,
    Result,
    Storage,
    Tensor,
    TensorError,
};
use anyhow::{
    Context,
    ensure,
};

impl Tensor {
    /// A logical axis subrange sharing this allocation. Unlike raw view, start is
    /// relative to this value and cannot reach outside its logical domain. Empty
    /// slices retain a valid origin. First-order BF16/F32/F64 cotangents are independent
    /// of forward storage on CPU/CUDA/HIP; graph backward
    /// requires matching F32/F64. Registered decimals also support graph VJP,
    /// JVP and Taylor on CPU/CUDA/HIP. Capture is not implemented.
    pub fn narrow(&self, dim: impl crate::Dim, start: usize, length: usize) -> Result<Self> {
        crate::reject_capture("narrow capture is not implemented")?;
        let dim = dim.to_index(self.layout(), "narrow")?;
        ensure!(
            start <= self.layout().dim(dim) && length <= self.layout().dim(dim) - start,
            "narrow range out of bounds"
        );
        if crate::autograd::recording() && self.requires_grad() {
            gradient_owner(self, "narrow")?;
        }
        let mut shape = self.layout().dims().collect::<Vec<_>>();
        shape[dim] = length;
        let strides = self.layout().strides().collect::<Vec<_>>();
        let layout = DynLayout::strided(&shape, &strides)?;
        let offset = if layout.numel() == 0 {
            self.start_offset()
        } else {
            start
                .checked_mul(self.layout().stride(dim))
                .and_then(|v| v.checked_add(self.start_offset()))
                .ok_or(TensorError::StorageBounds)?
        };
        let output = self.view_unrecorded(layout, offset)?;
        let output = if crate::autograd::recording() && self.requires_grad() {
            let gradient = self.backprop().expect("tracked slice").gradient;
            let graph = matches!(
                self.dtype(),
                crate::DType::F32 | crate::DType::F64 | crate::DType::DECIMAL128 | crate::DType::DECIMAL512
            ) && gradient.dtype == self.dtype();
            crate::operation::record::record_single(
                output,
                [self.clone()],
                Slice {
                    dim,
                    start,
                    length,
                    graph,
                },
                gradient,
            )?
        } else {
            output
        };
        Ok(output)
    }
    /// Pack dense values along one axis into fresh contiguous storage. Non-axis
    /// dimensions and forward dtypes agree; arbitrary readable strides are legal.
    /// Mixed owners need auto-transfer permission and execute on the first input.
    /// Tracked inputs share one cotangent dtype, except BF16 inputs may mix BF16
    /// and F32 cotangents. The joined gradient is F32 in that case and each slice
    /// is returned at its parent's declared precision. CPU/CUDA/HIP first-order;
    /// matching F32/F64 graph rules are qualified on CPU. This is not raw-view
    /// inference, encoded concatenation or captured execution. Registered decimals
    /// support matching graph VJP, JVP and Taylor through the same copy owner.
    pub async fn cat(inputs: &[&Self], dim: impl crate::Dim) -> Result<Self> {
        let dim = dim.to_index(inputs.first().context("cat needs at least one input")?.layout(), "cat")?;
        Self::concatenate(inputs, dim).await
    }
    async fn concatenate(inputs: &[&Self], dim: usize) -> Result<Self> {
        let attempt = Self::concatenate_on_owner(inputs, dim).await;
        #[cfg(feature = "dynamic")]
        if let Some(crate::DeviceRef::Dynamic(device)) = inputs.first().map(|first| first.device()) {
            return match attempt {
                Err(refusal) => {
                    crate::execution::dynamic::last_resort_of(device, refusal, inputs, async |moved: Vec<Self>| {
                        Box::pin(Self::concatenate(&moved.iter().collect::<Vec<_>>(), dim)).await
                    })
                    .await
                }
                output => output,
            };
        }
        attempt
    }
    async fn concatenate_on_owner(inputs: &[&Self], dim: usize) -> Result<Self> {
        async {
            crate::reject_capture("concatenation capture is not implemented")?;
            let first = *inputs.first().context("cat needs at least one input")?;
            ensure!(dim < first.layout().rank(), "cat axis out of bounds");
            let mut shape = first.layout().dims().collect::<Vec<_>>();
            shape[dim] = 0;
            for value in inputs {
                value.storage().require_dense("cat")?;
                ensure!(value.dtype() == first.dtype(), "cat input dtype mismatch");
                ensure!(
                    value.layout().rank() == shape.len()
                        && value
                            .layout()
                            .dims()
                            .enumerate()
                            .all(|(i, n)| i == dim || n == shape[i]),
                    "cat non-axis shape mismatch"
                );
                shape[dim] = shape[dim]
                    .checked_add(value.layout().dim(dim))
                    .context("cat axis extent overflow")?;
            }
            let layout = DynLayout::contiguous(&shape)?;
            let bytes = crate::execution::family::output_bytes(layout.numel(), first.dtype().size_in_bytes())?;
            let gradient = if crate::autograd::recording() {
                let mut selected: Option<&'static crate::spec::GradientServices> = None;
                for value in inputs {
                    if let Some(node) = value.backprop() {
                        gradient_owner(value, "cat")?;
                        selected = Some(match selected {
                            Some(g) if g.dtype != node.gradient.dtype => {
                                ensure!(
                                    first.dtype() == crate::DType::BF16
                                        && matches!(g.dtype, crate::DType::BF16 | crate::DType::F32)
                                        && matches!(node.gradient.dtype, crate::DType::BF16 | crate::DType::F32),
                                    "cat input cotangent dtypes differ"
                                );
                                crate::spec::services::<f32>()
                            }
                            _ => node.gradient,
                        });
                    }
                }
                selected
            } else {
                None
            };
            if inputs.iter().any(|v| !v.device().same_device(&first.device())) {
                crate::transfer::check_implicit_inputs("cat", first, inputs)?;
                let mut prepared = Vec::with_capacity(inputs.len());
                for value in inputs {
                    prepared.push(
                        crate::transfer::prepare_input(value, first.device())
                            .await?
                            .into_owned(),
                    );
                }
                return Box::pin(Self::concatenate_on_owner(&prepared.iter().collect::<Vec<_>>(), dim)).await;
            }
            let pack_axis = bytes != 0
                && shape[..dim].iter().any(|&n| n > 1)
                && inputs.iter().filter(|value| value.numel() != 0).count() > 1;
            let axes = std::iter::once(dim)
                .chain(0..dim)
                .chain(dim + 1..shape.len())
                .collect::<Vec<_>>();
            let packed_layout = if pack_axis {
                DynLayout::contiguous(&axes.iter().map(|&axis| shape[axis]).collect::<Vec<_>>())?
            } else {
                layout.clone()
            };
            let format = crate::StorageFormat::Dense(first.dtype());
            let mut allocation = Allocation::new_format(bytes, format, first.device()).await?;
            let mut destination = 0usize;
            for value in inputs {
                if value.numel() == 0 {
                    continue;
                }
                // Moving the joined axis first lets one copy consume each complete
                // input. Copying each outer row separately can launch once per scalar.
                let part = if pack_axis {
                    value.view_unrecorded(
                        value.layout().permute(&axes).map_err(TensorError::from)?,
                        value.start_offset(),
                    )?
                } else {
                    (*value).clone()
                };
                super::copy_into(&part, &mut allocation, destination).await?;
                destination = destination
                    .checked_add(part.numel())
                    .context("cat output extent overflow")?;
            }
            ensure!(destination == layout.numel(), "cat did not cover its output");
            // All disjoint output segments were initialized through the copy owner.
            // SAFETY: the copies cover exactly `0..layout.numel()` of this `first.dtype()` allocation (checked above).
            let mut output = Tensor::from_storage(
                unsafe { Storage::initialized(first.dtype(), allocation) },
                packed_layout,
                0,
            )?;
            if pack_axis {
                let mut inverse = vec![0; axes.len()];
                for (position, &axis) in axes.iter().enumerate() {
                    inverse[axis] = position;
                }
                let view = output.view_unrecorded(output.layout().permute(&inverse).map_err(TensorError::from)?, 0)?;
                // Preserve contiguous output and value bits with one final strided
                // copy. This keeps one output-sized temporary live through enqueue.
                output = super::copy_new(&view).await?;
            }
            let output = if let Some(gradient) = gradient {
                let graph = matches!(
                    first.dtype(),
                    crate::DType::F32 | crate::DType::F64 | crate::DType::DECIMAL128 | crate::DType::DECIMAL512
                ) && gradient.dtype == first.dtype();
                let producer = std::rc::Rc::new(Concat {
                    inputs: inputs.iter().map(|v| (*v).clone()).collect(),
                    dim,
                    graph,
                    slots: [crate::operation::record::OutputSlot::new(Some(gradient))],
                });
                output.record_producer(producer, 0)?
            } else {
                output
            };
            Ok(output)
        }
        .await
        .context("cat")
    }
}

fn gradient_owner(value: &Tensor, operation: &'static str) -> Result<()> {
    let dtype = value.backprop().expect("tracked composition").gradient.dtype;
    ensure!(
        matches!(
            dtype,
            crate::DType::BF16
                | crate::DType::F32
                | crate::DType::F64
                | crate::DType::DECIMAL128
                | crate::DType::DECIMAL512
        ),
        "{operation} needs BF16/F32/F64 or registered decimal cotangents"
    );
    Ok(())
}
#[derive(Debug)]
struct Slice {
    dim: usize,
    start: usize,
    length: usize,
    graph: bool,
}
impl crate::operation::record::SingleRule<1> for Slice {
    fn key(&self) -> &'static str {
        "clumsy.view.narrow"
    }
    fn names(&self) -> &'static [&'static str] {
        &["input"]
    }
    fn graph(&self) -> bool {
        self.graph
    }
    fn supports_jvp(&self, _: bool) -> bool {
        self.graph
    }
    fn supports_taylor(&self, _: bool) -> bool {
        self.graph
    }
    async fn taylor(
        &self,
        [input]: &[crate::autograd::TaylorSeries; 1],
        output: &Tensor,
        order: usize,
    ) -> Result<crate::autograd::TaylorSeries> {
        let mut result = crate::autograd::TaylorSeries::constant(output.clone())?;
        for k in 1..=order {
            result.push(input.coefficient(k).await?.narrow(self.dim, self.start, self.length)?)?;
        }
        Ok(result)
    }
    async fn tangent(&self, _: &[Tensor; 1], _: &Tensor, [tangent]: &[Option<&Tensor>; 1]) -> Result<Option<Tensor>> {
        tangent
            .map(|value| value.narrow(self.dim, self.start, self.length))
            .transpose()
    }
    async fn backward(
        &self,
        [input]: &[Tensor; 1],
        _: &Tensor,
        grad: &Tensor,
        sink: &mut crate::operation::GradientSink<'_>,
    ) -> Result<()> {
        use crate::operation::Contribution;
        if crate::autograd::recording() {
            crate::execution::family::check_same_dtype(grad, "narrow backward")?;
        }
        if grad.numel() == 0 {
            return sink.contribute(0, Contribution::Zero).await;
        }
        // Restore the sliced axis with copies when there is no index-add
        // kernel, including the two columns of retained LayerNorm statistics.
        let pad = matches!(grad.dtype(), crate::DType::DECIMAL128 | crate::DType::DECIMAL512);
        #[cfg(feature = "dynamic")]
        let pad = pad || (grad.dtype() == crate::DType::F32 && matches!(grad.device(), crate::DeviceRef::Dynamic(_)));
        if pad {
            let zero = super::scalar_like(grad, 0.).await?;
            let mut shape = input.layout().dims().collect::<Vec<_>>();
            let length = shape[self.dim];
            let mut parts = Vec::with_capacity(3);
            if self.start != 0 {
                shape[self.dim] = self.start;
                parts.push(zero.broadcast_as(&shape)?);
            }
            parts.push(grad.clone());
            let remaining = length - self.start - self.length;
            if remaining != 0 {
                shape[self.dim] = remaining;
                parts.push(zero.broadcast_as(&shape)?);
            }
            let value = Tensor::cat(&parts.iter().collect::<Vec<_>>(), self.dim).await?;
            return sink.contribute(0, Contribution::Value(value)).await;
        }
        let indices = (self.start..self.start + self.length)
            .map(i64::try_from)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let indices = Tensor::from_slice_on(&indices, &[indices.len()], &grad.device().to_owned()).await?;
        let zero = input
            .gradient_spec()
            .expect("slice input contract")
            .zeros(None)
            .await?
            .into_tensor();
        sink.contribute(0, Contribution::Value(zero.index_add(&indices, grad, self.dim).await?))
            .await
    }
}
#[derive(Debug)]
struct Concat {
    inputs: Vec<Tensor>,
    dim: usize,
    graph: bool,
    slots: [crate::operation::record::OutputSlot; 1],
}
impl crate::operation::record::Recorded for Concat {
    fn key(&self) -> &'static str {
        "clumsy.view.cat"
    }
    fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }
    fn slots(&self) -> &[crate::operation::record::OutputSlot] {
        &self.slots
    }
    fn supports_graph(&self) -> bool {
        self.graph
    }
    fn supports_jvp(&self, _: bool) -> bool {
        self.graph
    }
    fn supports_taylor(&self, _: bool) -> bool {
        self.graph
    }
    fn taylor<'a>(
        &'a self,
        _: &'a std::rc::Rc<dyn crate::operation::record::Recorded>,
        output: &'a Tensor,
        inputs: &'a [crate::autograd::TaylorSeries],
        order: usize,
    ) -> crate::LocalFuture<'a, Result<Vec<Option<crate::autograd::TaylorSeries>>>> {
        Box::pin(async move {
            ensure!(inputs.len() == self.inputs.len(), "cat Taylor input arity mismatch");
            let mut result = crate::autograd::TaylorSeries::constant(output.clone())?;
            for k in 1..=order {
                let mut values = Vec::with_capacity(inputs.len());
                for input in inputs {
                    values.push(input.coefficient(k).await?);
                }
                result.push(Tensor::cat(&values.iter().collect::<Vec<_>>(), self.dim).await?)?;
            }
            Ok(vec![Some(result)])
        })
    }
    fn tangents<'a>(
        &'a self,
        _: &'a std::rc::Rc<dyn crate::operation::record::Recorded>,
        _: &'a Tensor,
        tangents: &'a [Option<&Tensor>],
        _: bool,
    ) -> crate::LocalFuture<'a, Result<Vec<Option<Tensor>>>> {
        Box::pin(async move {
            ensure!(tangents.len() == self.inputs.len(), "cat JVP input arity mismatch");
            if tangents.iter().all(Option::is_none) {
                return Ok(vec![None]);
            }
            let mut values = Vec::with_capacity(tangents.len());
            for (tangent, input) in tangents.iter().zip(&self.inputs) {
                values.push(match tangent {
                    Some(value) => (*value).clone(),
                    None => super::scalar_like(input, 0.)
                        .await?
                        .broadcast_as(&input.layout().dims().collect::<Vec<_>>())?,
                });
            }
            Ok(vec![Some(
                Tensor::cat(&values.iter().collect::<Vec<_>>(), self.dim).await?,
            )])
        })
    }
    fn backward<'a>(
        &'a self,
        _: &'a std::rc::Rc<dyn crate::operation::record::Recorded>,
        _: &'a Tensor,
        gradients: &'a [Option<Tensor>],
        targets: &'a mut dyn crate::operation::sink::Targets,
        _: bool,
    ) -> crate::LocalFuture<'a, Result<()>> {
        Box::pin(async move {
            use crate::operation::Contribution;
            if crate::autograd::recording()
                && let Some(grad) = &gradients[0]
            {
                crate::execution::family::check_same_dtype(grad, "cat backward")?;
            }
            let mut start = 0;
            for (i, input) in self.inputs.iter().enumerate() {
                let length = input.layout().dim(self.dim);
                let value = if !targets.needed(i) {
                    Contribution::Unrequested
                } else if let Some(grad) = &gradients[0] {
                    let slice = grad.narrow(self.dim, start, length)?;
                    Contribution::Value(
                        slice
                            .to_dtype(input.gradient_spec().expect("requested cat input").dtype())
                            .await?,
                    )
                } else {
                    Contribution::Zero
                };
                targets
                    .contribute(i, value)
                    .await
                    .with_context(|| format!("cat input {i}"))?;
                start += length;
            }
            Ok(())
        })
    }
}
