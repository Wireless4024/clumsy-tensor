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
use clumsy_compute::Entry;
use clumsy_kernels::conv::{
    PreparedPool2d,
    pool::{
        Average,
        Maximum,
        Pool2dArgs,
        PoolValue,
        WithWinners,
        byte_winners,
    },
};

/// Average full rectangular NCHW windows. No padding, dilation or ceil mode.
/// F16/BF16 sum/divide in F32 and narrow once; F32/F64 retain their dtype.
/// Integers sum in a 32-bit register (64-bit for I64), wrapping there, then divide toward
/// zero; matching F32/F64 support graph VJP/JVP.
pub async fn avg_pool2d(source: &Tensor, config: Pool2dConfig) -> Result<Tensor> {
    let attempt = pool(source, config, false);
    crate::execution::or_last_resort(source, attempt, [source], async |[input]| pool(&input, config, false)).await
}

/// Maximum of full NCHW windows. First equal value wins; any NaN wins over
/// non-NaNs and the last NaN in a window is selected. No index output.
/// Input strides/origin are read directly; output is independent and dense.
/// Matching F32/F64 support graph VJP/JVP with fixed forward-winner decisions.
/// F16 takes F32 cotangents; BF16 takes BF16 or F32. Both support first-order
/// backward only and sum overlapping windows in F32 before the final conversion.
/// Tracked windows of 2–256 elements retain one winner byte per pooled value for backward.
pub async fn max_pool2d(source: &Tensor, config: Pool2dConfig) -> Result<Tensor> {
    let attempt = pool(source, config, true);
    crate::execution::or_last_resort(source, attempt, [source], async |[input]| pool(&input, config, true)).await
}

fn pool(source: &Tensor, config: Pool2dConfig, maximum: bool) -> Result<Tensor> {
    let operation = if maximum { "max_pool2d" } else { "avg_pool2d" };
    source.storage().require_dense(operation)?;
    let narrow = maximum && matches!(source.dtype(), DType::F16 | DType::BF16);
    let gradient = if crate::autograd::recording() && source.requires_grad() {
        Some(if narrow {
            crate::conv::narrow_gradient(&[source], operation)?
        } else {
            family::check_same_dtype(source, operation)?;
            family::float_gradient(source.dtype(), operation)?
        })
    } else {
        None
    };
    crate::capture::reject("pooling capture is not implemented")?;
    let prepared = PreparedPool2d::new(source.layout(), config)?;
    // A singleton has no selection to remember. Larger offsets that don't fit
    // in a byte use the same replay path as higher derivatives.
    let save =
        gradient.is_some() && maximum && config.kernel != [1, 1] && byte_winners(config.kernel.map(|n| n as u64));
    macro_rules! run {
        ($ty:ty, $saved:expr) => {
            typed::<$ty>(source, prepared, maximum, operation, $saved)
        };
    }
    let (result, winners) = match source.dtype() {
        DType::F32 => run!(f32, save.then_some(<Pool2dArgs<f32> as Entry<WithWinners>>::KERNEL)),
        DType::F64 => run!(f64, save.then_some(<Pool2dArgs<f64> as Entry<WithWinners>>::KERNEL)),
        DType::F16 => run!(
            crate::F16,
            save.then_some(<Pool2dArgs<crate::F16> as Entry<WithWinners>>::KERNEL)
        ),
        DType::BF16 => run!(
            crate::BF16,
            save.then_some(<Pool2dArgs<crate::BF16> as Entry<WithWinners>>::KERNEL)
        ),
        DType::U8 => run!(u8, None),
        DType::U16 => run!(u16, None),
        DType::U32 => run!(u32, None),
        DType::I64 => run!(i64, None),
        dtype => Err(TensorError::UnsupportedOperation { operation, dtype }.into()),
    }?;
    let result = if let Some(gradient) = gradient {
        crate::operation::record::record_single(
            result,
            [source.clone()],
            backward::Pool {
                config,
                maximum,
                narrow,
                winners,
            },
            gradient,
        )?
    } else {
        result
    };
    Ok(result)
}

fn gradients(
    source: Option<&Tensor>,
    winners: Option<&Tensor>,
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
    let layout = crate::DynLayout::contiguous(target)?;
    // Average's kernel never reads source. Supply an existing owner binding;
    // retain only geometry and the actual seed in its differentiable adjoint.
    let input = winners.or(source).unwrap_or(grad);
    macro_rules! run {
        ($ty:ty,$src:ty,$role:ty) => {{
            crate::execution::conv::launch(
                &[input, grad],
                family::output_bytes(layout.numel(), size_of::<$ty>())?,
                <PoolBackwardArgs<$ty, $src> as Entry<$role>>::KERNEL,
                "pooling backward",
                |a, out| PoolBackwardArgs {
                    source: Global::new(a[0] as *const $src),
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
    // Saved offsets need only the cotangent type; replay must read winners
    // in the original value type. Match the buffer actually bound as source.
    let allocation = match (maximum, input.dtype(), grad.dtype()) {
        (true, DType::U8, DType::F32) => run!(f32, u8, Maximum),
        (true, DType::U8, DType::F64) => run!(f64, u8, Maximum),
        (true, DType::U8, DType::BF16) => run!(crate::BF16, u8, Maximum),
        (true, DType::F16, DType::F32) => run!(f32, crate::F16, Maximum),
        (true, DType::BF16, DType::F32) => run!(f32, crate::BF16, Maximum),
        (true, DType::BF16, DType::BF16) => run!(crate::BF16, crate::BF16, Maximum),
        (true, DType::F32, DType::F32) => run!(f32, f32, Maximum),
        (true, DType::F64, DType::F64) => run!(f64, f64, Maximum),
        (false, _, DType::F32) => run!(f32, f32, Average),
        (false, _, DType::F64) => run!(f64, f64, Average),
        _ => {
            return Err(TensorError::DType {
                expected: input.dtype(),
                actual: grad.dtype(),
            }
            .into());
        }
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
                <PoolBackwardArgs<$ty> as Entry<Tangent>>::KERNEL,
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
        pub winners: Option<Tensor>,
        pub narrow: bool,
    }
    impl SingleRule<1> for Pool {
        fn saved_values<'a>(&'a self, visit: &mut dyn FnMut(&'a Tensor)) {
            if let Some(winners) = &self.winners {
                visit(winners);
            }
        }
        fn key(&self) -> &'static str {
            if self.maximum { "max_pool2d" } else { "avg_pool2d" }
        }
        fn names(&self) -> &'static [&'static str] {
            &["input"]
        }
        fn graph(&self) -> bool {
            !self.narrow
        }
        fn supports_jvp(&self, _: bool) -> bool {
            self.graph()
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
                avg_pool2d(value, self.config).await?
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
                    self.winners.as_ref(),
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
                        gradients(Some(source), None, source.layout(), value, self.config)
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
                gradients(Some(source), None, source.layout(), grad, self.config)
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
                .map(|value| gradients(None, None, output.layout(), value, self.config))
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
            sink.contribute(0, Contribution::Value(avg_pool2d(grad, self.config).await?))
                .await
        }
    }
}
fn typed<T: TensorElement + PoolValue>(
    source: &Tensor,
    prepared: PreparedPool2d,
    maximum: bool,
    operation: &'static str,
    saved: Option<clumsy_compute::TypedKernel<Pool2dArgs<T>>>,
) -> Result<(Tensor, Option<Tensor>)>
where
    Pool2dArgs<T>: Entry<Average> + Entry<Maximum>,
{
    let bytes = family::output_bytes(prepared.output_layout().numel(), size_of::<T>())?;
    let count = if saved.is_some() {
        prepared.output_layout().numel()
    } else {
        0
    };
    let kernel = if let Some(kernel) = saved {
        kernel
    } else if maximum {
        <Pool2dArgs<T> as Entry<Maximum>>::KERNEL
    } else {
        <Pool2dArgs<T> as Entry<Average>>::KERNEL
    };
    let (allocation, indices) = family::launch_dispatches_retained(
        family::Family::Conv,
        &[source],
        bytes,
        &[],
        count,
        operation,
        |p, out, _, scratch| {
            let mut args = prepared.bind(p[0] as *const T, out as *mut T);
            args.winners = clumsy_compute::memory::Global::new_mut(scratch as *mut u8);
            Ok([(kernel, args)])
        },
    )?;
    let layout = prepared.into_output_layout();
    let winners = indices
        .map(|a| {
            // SAFETY: Only the paired maximum requests storage; every output writes one byte.
            Tensor::from_storage(unsafe { Storage::initialized(DType::U8, a) }, layout.clone(), 0)
        })
        .transpose()?;
    // SAFETY: Every selected entry writes all pooled values into the fresh allocation.
    let result = Tensor::from_storage(unsafe { Storage::initialized(T::DTYPE, allocation) }, layout, 0)?;
    Ok((result, winners))
}
