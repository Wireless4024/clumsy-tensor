//! One-call batch-axis lifting over the ordinary Tensor execution graph.
//! BatchedTensor exposes a logical sample shape and keeps its physical value
//! private. Every supported operation protects the mapped axis explicitly;
//! numerical kernels and derivative recording remain owned by Tensor.
use crate::operation::{
    creation,
    shape,
};
use crate::{
    DType,
    DeviceRef,
    DynLayout,
    Gemm,
    Result,
    Tensor,
    TensorError,
};
use anyhow::{
    Context,
    ensure,
};
use std::{
    cell::Cell,
    rc::Rc,
};

#[derive(Debug)]
struct Batch {
    size: usize,
    active: Cell<bool>,
}
struct Scope(Rc<Batch>);
impl Drop for Scope {
    fn drop(&mut self) {
        self.0.active.set(false);
    }
}

/// Per-input mapped axes and per-output placement. Negative axes count from
/// the end. None inputs are shared; None outputs must be unmapped.
/// An explicit size permits a constant-only map and must agree with every
/// mapped input, including zero and one. There is no implicit size-one mapping.
#[derive(Clone, Copy, Debug)]
pub struct Vmap<const I: usize, const O: usize> {
    pub in_axes: [Option<isize>; I],
    pub out_axes: [Option<isize>; O],
    pub axis_size: Option<usize>,
}
impl<const I: usize, const O: usize> Vmap<I, O> {
    pub const fn new(in_axes: [Option<isize>; I], out_axes: [Option<isize>; O]) -> Self {
        Self {
            in_axes,
            out_axes,
            axis_size: None,
        }
    }
    pub const fn with_axis_size(mut self, size: usize) -> Self {
        self.axis_size = Some(size);
        self
    }
    /// Invoke body exactly once, including an empty batch. The body receives
    /// logical sample views; operations lift the whole batch into Tensor calls.
    /// There is no per-example callback or execution fallback. Body side effects
    /// are not rolled back on error. Mapped views expire on return, cancellation
    /// or unwind; unrelated/interleaved futures need no process-global mode.
    pub async fn run(
        &self,
        inputs: [&Tensor; I],
        body: impl core::ops::AsyncFnOnce([BatchedTensor; I]) -> Result<[BatchedTensor; O]>,
    ) -> Result<[Tensor; O]> {
        let attempt = crate::capture::Attempt::new();
        let result = async {
            ensure!(O != 0, "vmap requires at least one output");
            let mut size = self.axis_size;
            let mut axes = [None; I];
            for (i, (input, axis)) in inputs.iter().zip(self.in_axes).enumerate() {
                if let Some(axis) = axis {
                    let axis = normalize_axis(axis, input.layout().rank(), false)?;
                    let n = input.layout().dim(axis);
                    ensure!(
                        size.is_none_or(|size| size == n),
                        "vmap mapped extents must agree: {:?} versus {n}",
                        size
                    );
                    size = Some(n);
                    axes[i] = Some(axis);
                }
            }
            let size = size.context("vmap needs a mapped input or an explicit axis_size")?;
            let scope = Scope(Rc::new(Batch {
                size,
                active: Cell::new(true),
            }));
            let mut values = Vec::with_capacity(I);
            for (input, axis) in inputs.into_iter().zip(axes) {
                values.push(BatchedTensor::new(input.clone(), axis, axis.map(|_| scope.0.clone()))?);
            }
            let values = values.try_into().expect("fixed input arity");
            let outputs = body(values).await?;
            let mut axes = [None; O];
            for (i, (output, axis)) in outputs.iter().zip(self.out_axes).enumerate() {
                output.check()?;
                if let Some(batch) = &output.batch {
                    ensure!(
                        Rc::ptr_eq(batch, &scope.0),
                        "vmap output belongs to a different mapping"
                    );
                }
                axes[i] = axis
                    .map(|axis| normalize_axis(axis, output.layout.rank(), true))
                    .transpose()?;
                ensure!(
                    axes[i].is_some() || output.axis.is_none(),
                    "vmap cannot discard a mapped output axis"
                );
            }
            let mut results = Vec::with_capacity(O);
            for (output, axis) in outputs.into_iter().zip(axes) {
                let value = if let Some(axis) = axis {
                    let value = output.aligned(output.layout.rank(), &scope.0)?;
                    move_axis(&value, 0, axis)?
                } else {
                    output.value
                };
                results.push(value);
            }
            Ok(results.try_into().expect("fixed output arity"))
        }
        .await;
        attempt.finish(result)
    }
}

/// Lift one callback over the specified input axes. For an explicit batch size,
/// use Vmap::with_axis_size. Results are ordinary Tensors, retaining the physical
/// input/parameter graph for outer VJP, JVP, Taylor and higher derivatives.
///
/// The callback uses BatchedTensor rather than arbitrary Tensor methods.
/// Inner vmap(grad(...)), nested mapping of a BatchedTensor, mutation, scalar
/// extraction and operations without a batch rule are not supplied by this API.
///
/// ```
/// use clumsy_tensor::{Tensor,vmap};
/// # clumsy_runtime::block_on(async {
/// let x=Tensor::from_slice(&[1f64,10.,100.,1000.],&[2,2])?;
/// let b=Tensor::from_slice(&[2f64,3.],&[2])?;
/// let [y]=vmap([&x,&b],[Some(0),Some(0)],[Some(0)],
///     async |[x,b]|Ok([x.add(&b).await?])).await?;
/// assert_eq!(&*y.as_slice::<f64>()?,&[3.,12.,103.,1003.]);
/// # Ok::<(),clumsy_tensor::Error>(())
/// # })?;
/// # Ok::<(),clumsy_tensor::Error>(())
/// ```
pub async fn vmap<const I: usize, const O: usize>(
    inputs: [&Tensor; I],
    in_axes: [Option<isize>; I],
    out_axes: [Option<isize>; O],
    body: impl core::ops::AsyncFnOnce([BatchedTensor; I]) -> Result<[BatchedTensor; O]>,
) -> Result<[Tensor; O]> {
    Vmap::new(in_axes, out_axes).run(inputs, body).await
}

/// One logical sample view. The mapped axis is absent from layout()/numel().
/// No Deref, raw Tensor, storage borrow or scalar extraction bypasses its batch
/// rules. Shared values can be introduced explicitly with unmapped().
#[derive(Clone)]
pub struct BatchedTensor {
    value: Tensor,
    layout: DynLayout,
    axis: Option<usize>,
    batch: Option<Rc<Batch>>,
}
impl core::fmt::Debug for BatchedTensor {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BatchedTensor")
            .field("layout", &self.layout)
            .field("dtype", &self.dtype())
            .field("device", &self.device())
            .field("axis_size", &self.batch.as_ref().map(|b| b.size))
            .finish()
    }
}
fn normalize_axis(axis: isize, rank: usize, insert: bool) -> Result<usize> {
    let count = rank.checked_add(usize::from(insert)).context("vmap rank overflow")?;
    let count = isize::try_from(count).context("vmap rank exceeds signed axis range")?;
    let axis = if axis < 0 {
        axis.checked_add(count).context("vmap axis overflow")?
    } else {
        axis
    };
    ensure!(
        axis >= 0 && axis < count,
        "vmap axis {axis} is out of bounds for {} dimensions",
        count
    );
    Ok(axis as usize)
}
fn move_axis(value: &Tensor, source: usize, target: usize) -> Result<Tensor> {
    if source == target {
        return Ok(value.clone());
    }
    let mut axes = (0..value.layout().rank()).collect::<crate::ShapeVec>();
    let axis = axes.remove(source);
    axes.insert(target, axis);
    value.permute(axes.as_slice())
}
// Insert singleton logical axes without a raw view or a payload copy, even for
// strided/offset inputs. Broadcast's and permute's existing adjoints own history.
fn insert_ones(value: &Tensor, position: usize, count: usize) -> Result<Tensor> {
    if count == 0 {
        return Ok(value.clone());
    }
    let mut dims = crate::ShapeVec::new();
    dims.resize(count, 1);
    dims.extend(value.layout().dims());
    let value = value.broadcast_as(&dims)?;
    let mut axes = (count..count + position).collect::<crate::ShapeVec>();
    axes.extend(0..count);
    axes.extend(count + position..dims.len());
    value.permute(axes.as_slice())
}
macro_rules! binary {
    ($($name:ident=>$op:ident),+ $(,)?) => {$(
        pub async fn $name(&self,rhs:&Self)->Result<Self> {
            self.map_binary(rhs,&clumsy_compute::ops::$op::default()).await
        }
    )+};
}
macro_rules! unary {
    ($($name:ident=>$op:ident),+ $(,)?) => {$(
        pub async fn $name(&self)->Result<Self> {self.apply(clumsy_compute::ops::$op::default()).await}
    )+};
}
impl BatchedTensor {
    fn new(value: Tensor, axis: Option<usize>, batch: Option<Rc<Batch>>) -> Result<Self> {
        ensure!(axis.is_some() == batch.is_some(), "vmap internal axis/context mismatch");
        if let Some(batch) = &batch {
            ensure!(batch.active.get(), "vmap view has expired");
        }
        let layout = if let Some(axis) = axis {
            ensure!(axis < value.layout().rank(), "vmap internal axis out of bounds");
            ensure!(
                value.layout().dim(axis) == batch.as_ref().expect("mapped axis").size,
                "vmap internal extent mismatch"
            );
            let dims = value
                .layout()
                .dims()
                .enumerate()
                .filter_map(|(i, n)| (i != axis).then_some(n))
                .collect::<Vec<_>>();
            let strides = value
                .layout()
                .strides()
                .enumerate()
                .filter_map(|(i, n)| (i != axis).then_some(n))
                .collect::<Vec<_>>();
            DynLayout::strided(&dims, &strides)?
        } else {
            value.layout().clone()
        };
        Ok(Self {
            value,
            layout,
            axis,
            batch,
        })
    }
    /// A shared Tensor, including an actual tracked parameter. This does not
    /// detach or copy its values. It never marks an existing dimension as mapped.
    pub fn unmapped(value: Tensor) -> Self {
        let layout = value.layout().clone();
        Self {
            value,
            layout,
            axis: None,
            batch: None,
        }
    }
    pub fn layout(&self) -> &DynLayout {
        &self.layout
    }
    pub fn numel(&self) -> usize {
        self.layout.numel()
    }
    pub fn is_empty(&self) -> bool {
        self.layout.is_empty()
    }
    pub fn dtype(&self) -> DType {
        self.value.dtype()
    }
    pub fn device(&self) -> DeviceRef<'_> {
        self.value.device()
    }
    pub fn requires_grad(&self) -> bool {
        self.value.requires_grad()
    }
    fn check(&self) -> Result<()> {
        ensure!(
            self.batch.as_ref().is_none_or(|b| b.active.get()),
            "vmap view has expired"
        );
        Ok(())
    }
    fn scope(inputs: &[&Self]) -> Result<Option<Rc<Batch>>> {
        let mut result: Option<Rc<Batch>> = None;
        for input in inputs {
            input.check()?;
            if let Some(batch) = &input.batch {
                ensure!(
                    result.as_ref().is_none_or(|other| Rc::ptr_eq(batch, other)),
                    "vmap values belong to different mappings"
                );
                result = Some(batch.clone());
            }
        }
        Ok(result)
    }
    fn front(&self) -> Result<Tensor> {
        self.check()?;
        match self.axis {
            Some(axis) => move_axis(&self.value, axis, 0),
            None => Ok(self.value.clone()),
        }
    }
    fn aligned(&self, rank: usize, batch: &Rc<Batch>) -> Result<Tensor> {
        self.check()?;
        ensure!(batch.active.get(), "vmap view has expired");
        ensure!(
            rank >= self.layout.rank(),
            "vmap cannot remove logical axes while aligning"
        );
        let padding = rank - self.layout.rank();
        if let Some(own) = &self.batch {
            ensure!(Rc::ptr_eq(own, batch), "vmap values belong to different mappings");
            insert_ones(&self.front()?, 1, padding)
        } else {
            let mut dims = vec![batch.size];
            dims.extend(std::iter::repeat_n(1, padding));
            dims.extend(self.layout.dims());
            self.value.broadcast_as(&dims)
        }
    }
    fn result(&self, value: Tensor) -> Result<Self> {
        Self::new(value, self.axis, self.batch.clone())
    }
    /// Apply an existing scalar UnaryOp. Dtype, backend, parameter and derivative
    /// admission remain the underlying Tensor operation's responsibility.
    pub async fn apply<Op: 'static>(&self, op: Op) -> Result<Self> {
        self.check()?;
        self.result(self.value.apply(op).await?)
    }
    pub async fn map_binary<Op: 'static>(&self, rhs: &Self, op: &Op) -> Result<Self> {
        let batch = Self::scope(&[self, rhs])?;
        let (lhs, rhs) = if let Some(batch) = &batch {
            let rank = self.layout.rank().max(rhs.layout.rank());
            (self.aligned(rank, batch)?, rhs.aligned(rank, batch)?)
        } else {
            (self.value.clone(), rhs.value.clone())
        };
        Self::new(lhs.map_binary(&rhs, op).await?, batch.as_ref().map(|_| 0), batch)
    }
    binary!(add=>Add,sub=>Sub,mul=>Mul,div=>Div,maximum=>Maximum,minimum=>Minimum,
        eq=>Equal,ne=>NotEqual,lt=>Less,le=>LessEqual,gt=>Greater,ge=>GreaterEqual);
    unary!(identity=>Identity,neg=>Neg,abs=>Abs,sqr=>Sqr,cube=>Cube,
        exp=>Exp,exp2=>Exp2,cbrt=>Cbrt,expm1=>Expm1,gamma=>Gamma,tanh=>Tanh,tanh_slope=>TanhSlope,
        sqrt=>Sqrt,rsqrt=>Rsqrt,recip=>Recip,log=>Log,log1p=>Log1p,log2=>Log2,log10=>Log10,sin=>Sin,cos=>Cos);
    pub async fn log_gamma(&self) -> Result<Self> {
        self.check()?;
        self.result(self.value.log_gamma().await?)
    }
    pub async fn digamma(&self) -> Result<Self> {
        self.polygamma(0).await
    }
    pub async fn polygamma(&self, order: u32) -> Result<Self> {
        self.check()?;
        self.result(self.value.polygamma(order).await?)
    }
    pub async fn log_gamma_coefficient(&self, order: u32) -> Result<Self> {
        self.check()?;
        self.result(self.value.log_gamma_coefficient(order).await?)
    }
    pub async fn zeta(&self) -> Result<Self> {
        self.zeta_coefficient(0, false).await
    }
    pub async fn deflated_zeta(&self) -> Result<Self> {
        self.zeta_coefficient(0, true).await
    }
    pub async fn zeta_coefficient(&self, order: u32, deflated: bool) -> Result<Self> {
        self.check()?;
        self.result(self.value.zeta_coefficient(order, deflated).await?)
    }
    pub fn detach(&self) -> Result<Self> {
        self.check()?;
        self.result(self.value.detach())
    }
    pub async fn contiguous(&self) -> Result<Self> {
        self.check()?;
        let value = self.front()?.contiguous().await?;
        Self::new(value, self.batch.as_ref().map(|_| 0), self.batch.clone())
    }
    pub async fn to_dtype(&self, dtype: DType) -> Result<Self> {
        self.check()?;
        self.result(self.value.to_dtype(dtype).await?)
    }
    pub async fn ones_like(&self) -> Result<Self> {
        self.check()?;
        self.result(creation::ones_like(&self.value).await?)
    }
    /// Reshape the logical sample. Pack only when the physical batch view is
    /// not contiguous; the existing copy and reshape rules preserve history.
    pub async fn reshape(&self, dims: &[usize]) -> Result<Self> {
        self.check()?;
        let layout = DynLayout::contiguous(dims)?;
        ensure!(
            layout.numel() == self.numel(),
            "vmap logical reshape changes element count"
        );
        if self.layout.dims().eq(dims.iter().copied()) {
            if crate::capture::is_active() {
                // Even a skipped logical reshape contains an unproved literal
                // target. Its observed identity must not erase that boundary.
                let value = self.value.capture_fresh_alias();
                crate::capture::view(
                    "clumsy.identity",
                    || serde_json::json!({}),
                    &self.value,
                    &value,
                    || crate::capture::ShapeRule::Opaque,
                )?;
                return self.result(value);
            }
            return Ok(self.clone());
        }
        let mut physical = Vec::with_capacity(dims.len() + usize::from(self.axis.is_some()));
        if let Some(batch) = &self.batch {
            physical.push(batch.size);
        }
        physical.extend_from_slice(dims);
        let value = self.front()?.contiguous().await?.reshape(&physical)?;
        Self::new(value, self.batch.as_ref().map(|_| 0), self.batch.clone())
    }
    pub fn permute(&self, axes: &[usize]) -> Result<Self> {
        self.check()?;
        self.layout.permute(axes)?;
        let value = if self.axis.is_some() {
            let mut physical = vec![0];
            physical.extend(axes.iter().map(|axis| axis + 1));
            self.front()?.permute(&physical)?
        } else {
            self.value.permute(axes)?
        };
        Self::new(value, self.batch.as_ref().map(|_| 0), self.batch.clone())
    }
    pub fn broadcast_as(&self, dims: &[usize]) -> Result<Self> {
        self.check()?;
        let value = if let Some(batch) = &self.batch {
            let value = self.aligned(dims.len(), batch)?;
            let mut physical = vec![batch.size];
            physical.extend_from_slice(dims);
            value.broadcast_as(&physical)?
        } else {
            self.value.broadcast_as(dims)?
        };
        Self::new(value, self.batch.as_ref().map(|_| 0), self.batch.clone())
    }
    pub fn narrow(&self, dim: usize, start: usize, length: usize) -> Result<Self> {
        self.check()?;
        ensure!(dim < self.layout.rank(), "vmap narrow logical axis out of bounds");
        let physical = dim + usize::from(self.axis.is_some_and(|axis| axis <= dim));
        self.result(self.value.narrow(physical, start, length)?)
    }
    pub async fn cat(inputs: &[&Self], dim: usize) -> Result<Self> {
        let first = *inputs.first().context("vmap cat needs at least one input")?;
        let batch = Self::scope(inputs)?;
        let rank = first.layout.rank();
        ensure!(
            dim < rank && inputs.iter().all(|input| input.layout.rank() == rank),
            "vmap cat logical rank/axis mismatch"
        );
        let values = inputs
            .iter()
            .map(|input| match &batch {
                Some(batch) => input.aligned(rank, batch),
                None => Ok(input.value.clone()),
            })
            .collect::<Result<Vec<_>>>()?;
        let result = shape::cat(&values, dim + usize::from(batch.is_some())).await?;
        Self::new(result, batch.as_ref().map(|_| 0), batch)
    }
    pub async fn where_cond(&self, on_true: &Self, on_false: &Self) -> Result<Self> {
        let inputs = [self, on_true, on_false];
        let batch = Self::scope(&inputs)?;
        let rank = inputs
            .iter()
            .map(|input| input.layout.rank())
            .max()
            .expect("three inputs");
        let values = inputs.map(|input| match &batch {
            Some(batch) => input.aligned(rank, batch),
            None => Ok(input.value.clone()),
        });
        let [mask, yes, no] = values;
        let result = mask?.where_cond(&yes?, &no?).await?;
        Self::new(result, batch.as_ref().map(|_| 0), batch)
    }
    pub async fn matmul(&self, rhs: &Self) -> Result<Self> {
        self.matrix(rhs, None).await
    }
    pub async fn matmul_with(&self, rhs: &Self, operation: Gemm) -> Result<Self> {
        self.matrix(rhs, Some(operation)).await
    }
    async fn matrix(&self, rhs: &Self, operation: Option<Gemm>) -> Result<Self> {
        let batch = Self::scope(&[self, rhs])?;
        if self.layout.rank() < 2 || rhs.layout.rank() < 2 {
            return Err(TensorError::MatmulRank {
                lhs: self.layout.rank(),
                rhs: rhs.layout.rank(),
            }
            .into());
        }
        let rank = self.layout.rank().max(rhs.layout.rank());
        let (lhs, rhs) = if let Some(batch) = &batch {
            (self.aligned(rank, batch)?, rhs.aligned(rank, batch)?)
        } else {
            (self.value.clone(), rhs.value.clone())
        };
        let value = match operation {
            Some(operation) => crate::operation::linalg::gemm(&lhs, &rhs, operation).await?,
            None => lhs.matmul(&rhs, None).await?,
        };
        Self::new(value, batch.as_ref().map(|_| 0), batch)
    }
    pub async fn sum_all(&self) -> Result<Self> {
        self.sum_to_shape(&[]).await
    }
    pub async fn mean_all(&self) -> Result<Self> {
        self.mean_to_shape(&[]).await
    }
    pub async fn sum_to_shape(&self, dims: &[usize]) -> Result<Self> {
        self.reduce(dims, false).await
    }
    pub async fn mean_to_shape(&self, dims: &[usize]) -> Result<Self> {
        self.reduce(dims, true).await
    }
    async fn reduce(&self, dims: &[usize], mean: bool) -> Result<Self> {
        self.check()?;
        ensure!(
            dims.len() <= self.layout.rank(),
            "vmap reduction target rank exceeds logical rank"
        );
        let value = if let Some(batch) = &self.batch {
            let source = self.front()?;
            let mut target = vec![batch.size];
            target.extend(std::iter::repeat_n(1, self.layout.rank() - dims.len()));
            target.extend_from_slice(dims);
            let logical = clumsy_kernels::reduce::PreparedReduce::new(&self.layout, dims)?;
            let sum = crate::reduce::sum_to_shape(&source, &target).await?;
            let reduced = if mean {
                crate::reduce::divide_mean(sum, logical.reduced_len()).await?
            } else {
                sum
            };
            let mut shape = vec![batch.size];
            shape.extend_from_slice(dims);
            reduced.contiguous().await?.reshape(&shape)?
        } else if mean {
            crate::reduce::mean_to_shape(&self.value, dims).await?
        } else {
            crate::reduce::sum_to_shape(&self.value, dims).await?
        };
        Self::new(value, self.batch.as_ref().map(|_| 0), self.batch.clone())
    }
}
