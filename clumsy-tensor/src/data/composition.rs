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
use futures_util::FutureExt;
use futures_util::future::LocalBoxFuture;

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
        let mut shape = self.layout().dims().collect::<crate::ShapeVec>();
        shape[dim] = length;
        let strides = self.layout().strides().collect::<crate::ShapeVec>();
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
}

// Validation, copying and recording must see the same handle at each index.
// An arbitrary AsRef implementation need not return the same value twice.
trait Handle: AsRef<Tensor> {}
impl Handle for Tensor {}
impl Handle for crate::TensorMut {}
impl<T: Handle> Handle for &T {}
impl<T: Handle> Handle for &mut T {}

// Keep the storage bound private so only stable collections reach the copy loop.
pub trait HandleSlice: AsRef<[Self::Item]> {
    type Item: AsRef<Tensor>;
}
impl<T: Handle> HandleSlice for &[T] {
    type Item = T;
}
impl<T: Handle, const N: usize> HandleSlice for &[T; N] {
    type Item = T;
}
impl<T: Handle> HandleSlice for &Vec<T> {
    type Item = T;
}
impl<T: Handle> HandleSlice for Vec<T> {
    type Item = T;
}
impl<T: Handle> HandleSlice for &Box<[T]> {
    type Item = T;
}

/// Indexed access to [`Tensor`] or [`crate::TensorMut`] handles or references.
/// Borrow a slice, array, vector or boxed slice for a copyable view.
pub trait TensorSlice: HandleSlice {
    /// Number of handles in the slice.
    fn len(&self) -> usize;

    /// Whether the slice contains no handles.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrow the tensor at `index`, or `None` outside the slice.
    fn get(&self, index: usize) -> Option<&Tensor>;

    /// Borrow the tensors in slice order.
    fn tensors(&self) -> impl ExactSizeIterator<Item = &Tensor> {
        (0..self.len()).map(|i| self.get(i).expect("index within tensor slice"))
    }
}

impl<S: HandleSlice> TensorSlice for S {
    fn len(&self) -> usize {
        self.as_ref().len()
    }

    fn get(&self, index: usize) -> Option<&Tensor> {
        self.as_ref().get(index).map(AsRef::as_ref)
    }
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
pub async fn cat(inputs: impl TensorSlice + Copy, dim: impl crate::Dim) -> Result<Tensor> {
    let first = inputs.get(0).context("cat needs at least one input")?;
    let dim = dim.to_index(first.layout(), "cat")?;
    let attempt = concatenate_on_owner(inputs, dim).await;
    #[cfg(feature = "dynamic")]
    let attempt = match (first.device(), attempt) {
        (crate::DeviceRef::Dynamic(device), Err(refusal)) => {
            crate::execution::dynamic::last_resort_of(device, refusal, inputs, |moved: Vec<Tensor>| {
                concatenate_on_owner(moved, dim)
            })
            .await
        }
        (_, result) => result,
    };
    attempt.context("cat")
}

async fn concatenate_on_owner(inputs: impl TensorSlice, dim: usize) -> Result<Tensor> {
    crate::reject_capture("concatenation capture is not implemented")?;
    let first = inputs.get(0).context("cat needs at least one input")?;
    ensure!(dim < first.layout().rank(), "cat axis out of bounds");
    let (bytes, gradient, packed_layout, axes) = {
        let mut shape = first.layout().dims().collect::<crate::ShapeVec>();
        shape[dim] = 0;
        for value in inputs.tensors() {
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
        let layout = DynLayout::contiguous(shape.as_slice())?;
        let bytes = crate::execution::family::output_bytes(layout.numel(), first.dtype().size_in_bytes())?;
        let gradient = if crate::autograd::recording() {
            let mut selected: Option<&'static crate::spec::GradientServices> = None;
            for value in inputs.tensors() {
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
        if let Some(other) = inputs.tensors().find(|v| !v.device().same_device(&first.device())) {
            crate::transfer::check_implicit("cat", first, other)?;
        }
        let pack_axis = bytes != 0
            && shape[..dim].iter().any(|&n| n > 1)
            && inputs.tensors().filter(|value| value.numel() != 0).count() > 1;
        let (packed_layout, axes) = if pack_axis {
            shape[..=dim].rotate_right(1);
            let mut axes = (0..shape.len()).collect::<Vec<_>>();
            axes[..=dim].rotate_right(1);
            (DynLayout::contiguous(shape.as_slice())?, Some(axes))
        } else {
            (layout, None)
        };
        (bytes, gradient, packed_layout, axes)
    };
    let format = crate::StorageFormat::Dense(first.dtype());
    let mut allocation = Allocation::new_format(bytes, format, first.device()).await?;
    let mut destination = 0usize;
    let mut recording = gradient.map(|g| (g, Vec::with_capacity(inputs.len())));
    for input in inputs.tensors() {
        let value = crate::transfer::prepare_input(input, first.device())
            .await?
            .into_owned();
        if let Some((_, parents)) = &mut recording {
            parents.push(value.clone());
        }
        if value.numel() == 0 {
            continue;
        }
        // Moving the joined axis first lets one copy consume each complete
        // input. Copying each outer row separately can launch once per scalar.
        let part = if let Some(axes) = &axes {
            value.view_unrecorded(
                value.layout().permute(axes).map_err(TensorError::from)?,
                value.start_offset(),
            )?
        } else {
            value
        };
        super::copy_into(&part, &mut allocation, destination).await?;
        destination = destination
            .checked_add(part.numel())
            .context("cat output extent overflow")?;
    }
    ensure!(destination == packed_layout.numel(), "cat did not cover its output");
    // All disjoint output segments were initialized through the copy owner.
    // SAFETY: the copies cover exactly `0..numel` of this `first.dtype()` allocation (checked above).
    let mut output = Tensor::from_storage(
        unsafe { Storage::initialized(first.dtype(), allocation) },
        packed_layout,
        0,
    )?;
    if let Some(axes) = axes {
        let view = {
            let mut inverse = crate::ShapeVec::new();
            inverse.resize(axes.len(), 0);
            for (position, axis) in axes.into_iter().enumerate() {
                inverse[axis] = position;
            }
            output.view_unrecorded(output.layout().permute(&inverse).map_err(TensorError::from)?, 0)?
        };
        // Preserve contiguous output and value bits with one final strided
        // copy. This keeps one output-sized temporary live through enqueue.
        output = super::copy_new(&view).await?;
    }
    let output = if let Some((gradient, parents)) = recording {
        let graph = matches!(
            first.dtype(),
            crate::DType::F32 | crate::DType::F64 | crate::DType::DECIMAL128 | crate::DType::DECIMAL512
        ) && gradient.dtype == first.dtype();
        let producer = std::rc::Rc::new(Concat {
            inputs: parents.into(),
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
            let mut shape = input.layout().dims().collect::<crate::ShapeVec>();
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
            let value = cat(&parts, self.dim).await?;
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
    inputs: Box<[Tensor]>,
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
    ) -> LocalBoxFuture<'a, Result<Vec<Option<crate::autograd::TaylorSeries>>>> {
        async move {
            ensure!(inputs.len() == self.inputs.len(), "cat Taylor input arity mismatch");
            let mut result = crate::autograd::TaylorSeries::constant(output.clone())?;
            for k in 1..=order {
                let mut values = Vec::with_capacity(inputs.len());
                for input in inputs {
                    values.push(input.coefficient(k).await?);
                }
                result.push(cat(&values, self.dim).await?)?;
            }
            Ok(vec![Some(result)])
        }
        .boxed_local()
    }
    fn tangents<'a>(
        &'a self,
        _: &'a std::rc::Rc<dyn crate::operation::record::Recorded>,
        _: &'a Tensor,
        tangents: &'a [Option<&Tensor>],
        _: bool,
    ) -> LocalBoxFuture<'a, Result<Vec<Option<Tensor>>>> {
        async move {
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
                        .broadcast_as(&input.layout().dims().collect::<crate::ShapeVec>())?,
                });
            }
            Ok(vec![Some(cat(&values, self.dim).await?)])
        }
        .boxed_local()
    }
    fn backward<'a>(
        &'a self,
        _: &'a std::rc::Rc<dyn crate::operation::record::Recorded>,
        _: &'a Tensor,
        gradients: &'a [Option<Tensor>],
        targets: &'a mut dyn crate::operation::sink::Targets,
        _: bool,
    ) -> LocalBoxFuture<'a, Result<()>> {
        async move {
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
        }
        .boxed_local()
    }
}
