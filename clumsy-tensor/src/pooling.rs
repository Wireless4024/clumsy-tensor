//! Valid-window pooling; checked metadata and the shared convolution family.
use crate::execution::family;
use crate::{
    DType,
    Pool2dConfig,
    Result,
    Storage,
    Tensor,
    TensorElement,
    TensorError,
};
use clumsy_kernels::conv::{
    PreparedPool2d,
    pool::{
        Average,
        Maximum,
        Pool2dArgs,
        PoolValue,
    },
};

impl Tensor {
    /// Average full rectangular NCHW windows. No padding, dilation or ceil mode.
    /// F16/BF16 sum/divide in F32 and narrow once; F32/F64 retain their dtype.
    /// Integers sum in a 32-bit register (64-bit for I64), wrapping there, then divide toward
    /// zero; matching F32/F64 support graph VJP/JVP.
    pub async fn avg_pool2d(&self, config: Pool2dConfig) -> Result<Self> {
        let attempt = self.avg_pool2d_on_owner(config).await;
        crate::execution::or_last_resort(self, attempt, [self], async |[input]| {
            Box::pin(input.avg_pool2d(config)).await
        })
        .await
    }
    async fn avg_pool2d_on_owner(&self, config: Pool2dConfig) -> Result<Self> {
        pool(self, config, false)
    }
    /// Maximum of full NCHW windows. First equal value wins; any NaN wins over
    /// non-NaNs and the last NaN in a window is selected. No index output.
    /// Input strides/origin are read directly; output is independent and dense.
    /// Matching F32/F64 support graph VJP/JVP with fixed forward-winner decisions.
    pub async fn max_pool2d(&self, config: Pool2dConfig) -> Result<Self> {
        let attempt = self.max_pool2d_on_owner(config).await;
        crate::execution::or_last_resort(self, attempt, [self], async |[input]| {
            Box::pin(input.max_pool2d(config)).await
        })
        .await
    }
    async fn max_pool2d_on_owner(&self, config: Pool2dConfig) -> Result<Self> {
        pool(self, config, true)
    }
}
fn pool(source: &Tensor, config: Pool2dConfig, maximum: bool) -> Result<Tensor> {
    let operation = if maximum { "max_pool2d" } else { "avg_pool2d" };
    source.storage().require_dense(operation)?;
    let tracked = crate::autograd::recording() && source.requires_grad();
    if tracked {
        family::check_same_dtype(source, operation)?;
    }
    crate::capture::reject("pooling capture is not implemented")?;
    let prepared = PreparedPool2d::new(source.layout(), config)?;
    macro_rules! types {($($variant:ident=>$ty:ty),+) => {match source.dtype() {
        $(DType::$variant=>typed::<$ty>(source,prepared,maximum,operation),)+
        dtype=>Err(TensorError::UnsupportedOperation {operation,dtype}.into()),
    }};}
    let result = types!(F32=>f32,F64=>f64,F16=>crate::F16,BF16=>crate::BF16,U8=>u8,U16=>u16,U32=>u32,I64=>i64)?;
    let result = if tracked {
        let gradient = family::float_gradient(result.dtype(), operation)?;
        crate::operation::record::record_single(result, [source.clone()], backward::Pool { config, maximum }, gradient)?
    } else {
        result
    };
    Ok(result)
}

fn gradients(
    source: Option<&Tensor>,
    target: &crate::DynLayout,
    grad: &Tensor,
    config: Pool2dConfig,
) -> Result<Tensor> {
    use clumsy_compute::memory::Global;
    use clumsy_kernels::conv::pool_backward::PoolBackwardArgs;
    let maximum = source.is_some();
    if crate::autograd::recording() {
        family::check_same_dtype(grad, "pooling backward")?;
    }
    if let Some(input) = source {
        input.storage().require_dense("pooling backward")?;
        if input.dtype() != grad.dtype() {
            return Err(TensorError::DType {
                expected: input.dtype(),
                actual: grad.dtype(),
            }
            .into());
        }
        if !input.device().same_device(&grad.device()) {
            return Err(TensorError::BackendMismatch.into());
        }
        if !input.layout().dims().eq(target.dims()) {
            return Err(TensorError::ShapeMismatch.into());
        }
    }
    let p = PreparedPool2d::new(target, config)?;
    if !p.output_layout().dims().eq(grad.layout().dims()) {
        return Err(TensorError::ShapeMismatch.into());
    }
    let layout = crate::DynLayout::contiguous(&target.dims().collect::<Vec<_>>())?;
    // Average's kernel never reads source. Supply an existing owner binding;
    // retain only geometry and the actual seed in its differentiable adjoint.
    let input = source.unwrap_or(grad);
    macro_rules! run {
        ($ty:ty) => {{
            crate::execution::conv::launch(
                &[input, grad],
                family::output_bytes(layout.numel(), size_of::<$ty>())?,
                if maximum {
                    <PoolBackwardArgs<$ty> as clumsy_compute::Entry<Maximum>>::KERNEL
                } else {
                    <PoolBackwardArgs<$ty> as clumsy_compute::Entry<Average>>::KERNEL
                },
                "pooling backward",
                |a, out| PoolBackwardArgs {
                    source: Global::new(a[0] as *const $ty),
                    gradient: Global::new(a[1] as *const $ty),
                    output: Global::new_mut(out as *mut $ty),
                    len: layout.numel() as u64,
                    input_size: [target.dim(2) as u64, target.dim(3) as u64],
                    output_size: [grad.layout().dim(2) as u64, grad.layout().dim(3) as u64],
                    channels: target.dim(1) as u64,
                    kernel: config.kernel.map(|n| n as u64),
                    stride: config.stride.map(|n| n as u64),
                    source_strides: core::array::from_fn(|a| {
                        if maximum && input.numel() != 0 {
                            input.layout().stride(a) as u64
                        } else {
                            0
                        }
                    }),
                    gradient_strides: core::array::from_fn(|a| {
                        if grad.numel() == 0 {
                            0
                        } else {
                            grad.layout().stride(a) as u64
                        }
                    }),
                },
            )?
        }};
    }
    let allocation = match grad.dtype() {
        DType::F32 => run!(f32),
        DType::F64 => run!(f64),
        _ => unreachable!("tracked floating pool"),
    };
    // SAFETY: execution::conv::launch returns a fresh allocation of target numel values; the max/average
    // pooling backward entry writes all len outputs (zero when the window grid is empty) inline on CPU
    // or enqueued on the grad owner's stream.
    let output = Tensor::from_storage(unsafe { Storage::initialized(grad.dtype(), allocation) }, layout, 0)?;
    if crate::autograd::recording() && grad.requires_grad() {
        let gradient = family::float_gradient(grad.dtype(), "pooling adjoint")?;
        if let Some(input) = source {
            crate::operation::record::record_single(
                output,
                [grad.clone(), input.detach()],
                backward::MaximumMap {
                    config,
                    transpose: true,
                },
                gradient,
            )
        } else {
            crate::operation::record::record_single(
                output,
                [grad.clone()],
                backward::AverageAdjoint { config },
                gradient,
            )
        }
    } else {
        Ok(output)
    }
}
fn maximum_tangent(source: &Tensor, value: &Tensor, config: Pool2dConfig) -> Result<Tensor> {
    use clumsy_compute::memory::Global;
    use clumsy_kernels::conv::pool_backward::{
        PoolBackwardArgs,
        Tangent,
    };
    let operation = "max pooling tangent";
    source.storage().require_dense(operation)?;
    value.storage().require_dense(operation)?;
    if source.dtype() != value.dtype() {
        return Err(TensorError::DType {
            expected: source.dtype(),
            actual: value.dtype(),
        }
        .into());
    }
    if !source.device().same_device(&value.device()) {
        return Err(TensorError::BackendMismatch.into());
    }
    if !source.layout().dims().eq(value.layout().dims()) {
        return Err(TensorError::ShapeMismatch.into());
    }
    if crate::autograd::recording() {
        family::check_same_dtype(value, operation)?;
    }
    let p = PreparedPool2d::new(source.layout(), config)?;
    let layout = p.output_layout();
    macro_rules! run {
        ($ty:ty) => {{
            crate::execution::conv::launch(
                &[source, value],
                family::output_bytes(layout.numel(), size_of::<$ty>())?,
                <PoolBackwardArgs<$ty> as clumsy_compute::Entry<Tangent>>::KERNEL,
                operation,
                |a, out| PoolBackwardArgs {
                    source: Global::new(a[0] as *const $ty),
                    gradient: Global::new(a[1] as *const $ty),
                    output: Global::new_mut(out as *mut $ty),
                    len: layout.numel() as u64,
                    input_size: [source.layout().dim(2) as u64, source.layout().dim(3) as u64],
                    output_size: [layout.dim(2) as u64, layout.dim(3) as u64],
                    channels: source.layout().dim(1) as u64,
                    kernel: config.kernel.map(|n| n as u64),
                    stride: config.stride.map(|n| n as u64),
                    source_strides: core::array::from_fn(|a| {
                        if source.numel() == 0 {
                            0
                        } else {
                            source.layout().stride(a) as u64
                        }
                    }),
                    gradient_strides: core::array::from_fn(|a| {
                        if value.numel() == 0 {
                            0
                        } else {
                            value.layout().stride(a) as u64
                        }
                    }),
                },
            )?
        }};
    }
    let allocation = match value.dtype() {
        DType::F32 => run!(f32),
        DType::F64 => run!(f64),
        dtype => return Err(TensorError::UnsupportedOperation { operation, dtype }.into()),
    };
    let output = Tensor::from_storage(
        // SAFETY: execution::conv::launch returns a fresh allocation sized to the pooled output; the tangent
        // entry generates all len = output numel values inline on CPU or enqueued on the source owner's
        // stream.
        unsafe { Storage::initialized(value.dtype(), allocation) },
        p.into_output_layout(),
        0,
    )?;
    if crate::autograd::recording() && value.requires_grad() {
        crate::operation::record::record_single(
            output,
            [value.clone(), source.detach()],
            backward::MaximumMap {
                config,
                transpose: false,
            },
            family::float_gradient(value.dtype(), operation)?,
        )
    } else {
        Ok(output)
    }
}
mod backward {
    use super::*;
    use crate::operation::{
        Contribution,
        GradientSink,
        record::SingleRule,
    };
    #[derive(Debug)]
    pub(super) struct Pool {
        pub config: Pool2dConfig,
        pub maximum: bool,
    }
    impl SingleRule<1> for Pool {
        fn key(&self) -> &'static str {
            if self.maximum { "max_pool2d" } else { "avg_pool2d" }
        }
        fn names(&self) -> &'static [&'static str] {
            &["input"]
        }
        fn graph(&self) -> bool {
            true
        }
        fn supports_jvp(&self, _: bool) -> bool {
            true
        }
        async fn tangent(
            &self,
            [input]: &[Tensor; 1],
            _: &Tensor,
            [tangent]: &[Option<&Tensor>; 1],
        ) -> Result<Option<Tensor>> {
            let Some(value) = tangent else {
                return Ok(None);
            };
            Ok(Some(if self.maximum {
                maximum_tangent(input, value, self.config)?
            } else {
                value.avg_pool2d(self.config).await?
            }))
        }
        async fn backward(
            &self,
            [input]: &[Tensor; 1],
            _: &Tensor,
            grad: &Tensor,
            sink: &mut GradientSink<'_>,
        ) -> Result<()> {
            sink.contribute(
                0,
                Contribution::Value(gradients(
                    self.maximum.then_some(input),
                    input.layout(),
                    grad,
                    self.config,
                )?),
            )
            .await
        }
    }
    // Both selected maps are linear in the actual value; source is detached
    // decision data. Reverse swaps P/P^T, while forward reapplies the same map.
    #[derive(Debug)]
    pub(super) struct MaximumMap {
        pub config: Pool2dConfig,
        pub transpose: bool,
    }
    impl SingleRule<2> for MaximumMap {
        fn key(&self) -> &'static str {
            if self.transpose {
                "clumsy.max_pool2d.adjoint"
            } else {
                "clumsy.max_pool2d.tangent"
            }
        }
        fn names(&self) -> &'static [&'static str] {
            &["value", "selection"]
        }
        fn graph(&self) -> bool {
            true
        }
        fn supports_jvp(&self, _: bool) -> bool {
            true
        }
        async fn tangent(
            &self,
            [_, source]: &[Tensor; 2],
            _: &Tensor,
            [tangent, _]: &[Option<&Tensor>; 2],
        ) -> Result<Option<Tensor>> {
            tangent
                .map(|value| {
                    if self.transpose {
                        gradients(Some(source), source.layout(), value, self.config)
                    } else {
                        maximum_tangent(source, value, self.config)
                    }
                })
                .transpose()
        }
        async fn backward(
            &self,
            [_, source]: &[Tensor; 2],
            _: &Tensor,
            grad: &Tensor,
            sink: &mut GradientSink<'_>,
        ) -> Result<()> {
            let value = if self.transpose {
                maximum_tangent(source, grad, self.config)
            } else {
                gradients(Some(source), source.layout(), grad, self.config)
            }?;
            sink.contribute(0, Contribution::Value(value)).await?;
            sink.contribute(1, Contribution::Unrequested).await
        }
    }
    #[derive(Debug)]
    pub(super) struct AverageAdjoint {
        pub config: Pool2dConfig,
    }
    impl SingleRule<1> for AverageAdjoint {
        fn key(&self) -> &'static str {
            "clumsy.avg_pool2d.adjoint"
        }
        fn names(&self) -> &'static [&'static str] {
            &["seed"]
        }
        fn graph(&self) -> bool {
            true
        }
        fn supports_jvp(&self, _: bool) -> bool {
            true
        }
        async fn tangent(
            &self,
            _: &[Tensor; 1],
            output: &Tensor,
            [tangent]: &[Option<&Tensor>; 1],
        ) -> Result<Option<Tensor>> {
            tangent
                .map(|value| gradients(None, output.layout(), value, self.config))
                .transpose()
        }
        async fn backward(
            &self,
            _: &[Tensor; 1],
            _: &Tensor,
            grad: &Tensor,
            sink: &mut GradientSink<'_>,
        ) -> Result<()> {
            if crate::autograd::recording() {
                family::check_same_dtype(grad, self.key())?;
            }
            sink.contribute(0, Contribution::Value(grad.avg_pool2d(self.config).await?))
                .await
        }
    }
}
fn typed<T: TensorElement + PoolValue>(
    source: &Tensor,
    prepared: PreparedPool2d,
    maximum: bool,
    operation: &'static str,
) -> Result<Tensor>
where
    Pool2dArgs<T>: clumsy_compute::Entry<Average> + clumsy_compute::Entry<Maximum>,
{
    let bytes = family::output_bytes(prepared.output_layout().numel(), size_of::<T>())?;
    let kernel = if maximum {
        <Pool2dArgs<T> as clumsy_compute::Entry<Maximum>>::KERNEL
    } else {
        <Pool2dArgs<T> as clumsy_compute::Entry<Average>>::KERNEL
    };
    let allocation = crate::execution::conv::launch(&[source], bytes, kernel, operation, |p, out| {
        prepared.bind(p[0] as *const T, out as *mut T)
    })?;
    Tensor::from_storage(
        // SAFETY: execution::conv::launch returns a fresh allocation sized to the pooled output; the max and
        // average entries generate all len = output numel values inline on CPU or enqueued on the source
        // owner's stream.
        unsafe { Storage::initialized(T::DTYPE, allocation) },
        prepared.into_output_layout(),
        0,
    )
}
