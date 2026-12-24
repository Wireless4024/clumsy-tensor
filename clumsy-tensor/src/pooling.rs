//! Valid-window pooling; checked metadata and the shared convolution family.
use crate::execution::family;
use crate::{
    DType,
    DynLayout,
    Pool2dConfig,
    Result,
    Storage,
    Tensor,
    TensorElement,
    TensorError,
};
use clumsy_compute::{
    Entry,
    TypedKernel,
    memory::Global,
};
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
    pool_backward::{
        PoolBackwardArgs,
        Tangent,
    },
};

/// Average full rectangular NCHW windows. No padding, dilation or ceil mode.
/// F16/BF16 sum/divide in F32 and narrow once; F32/F64 retain their dtype.
/// Integers sum in a 32-bit register (64-bit for I64), wrapping there, then divide toward
/// zero; matching F32/F64 support graph VJP/JVP.
pub async fn avg_pool2d(source: &Tensor, config: Pool2dConfig) -> Result<Tensor> {
    crate::execution::on_owner([source], move |[input]: [Tensor; 1]| pool(input, config, false)).await
}

/// Maximum of full NCHW windows. First equal value wins; any NaN wins over
/// non-NaNs and the last NaN in a window is selected. No index output.
/// Input strides/origin are read directly; output is independent and dense.
/// Matching F32/F64 support graph VJP/JVP with fixed forward-winner decisions.
/// F16 takes F32 cotangents; BF16 takes BF16 or F32. Both support first-order
/// backward only and sum overlapping windows in F32 before the final conversion.
/// Tracked windows of 2–256 elements retain one winner byte per pooled value for backward.
pub async fn max_pool2d(source: &Tensor, config: Pool2dConfig) -> Result<Tensor> {
    crate::execution::on_owner([source], move |[input]: [Tensor; 1]| pool(input, config, true)).await
}

async fn pool(source: Tensor, config: Pool2dConfig, maximum: bool) -> Result<Tensor> {
    let operation = if maximum { "max_pool2d" } else { "avg_pool2d" };
    source.storage().require_dense(operation)?;
    let narrow = maximum && matches!(source.dtype(), DType::F16 | DType::BF16);
    let gradient = if crate::autograd::recording() && source.requires_grad() {
        Some(if narrow {
            crate::conv::narrow_gradient(&[&source], operation)?
        } else {
            family::check_same_dtype(&source, operation)?;
            family::float_gradient(source.dtype(), operation)?
        })
    } else {
        None
    };
    crate::capture::reject("pooling capture is not implemented")?;
    let prepared = PreparedPool2d::new(source.layout(), config)?;
    // A singleton has no selection to remember. Larger offsets that don't fit
    // in a byte use the same replay path as higher derivatives.
    let save = gradient.is_some()
        && maximum
        && !prepared.output_layout().is_empty()
        && config.kernel != [1, 1]
        && byte_winners(config.kernel.map(|n| n as u64));
    #[cfg(feature = "dynamic")]
    if let crate::DeviceRef::Dynamic(device) = source.device() {
        // Forward omits the input sizes. Bound the full-window coordinates
        // even on a broadcast axis where a tiny allocation proves nothing.
        let pooled = prepared.output_layout();
        if !pooled.is_empty() && (2..4).any(|a| source.layout().dim(a) > u32::MAX as usize) {
            return Err(crate::execution::dynamic::unsupported(device, "pooling input extent"));
        }
        if let Some(seed) = gradient
            && source.numel() != 0
        {
            // Even an empty window grid needs an entry to write a nonempty zero VJP.
            let (selection, offset) = if save {
                (Some((DType::U8, pooled)), 0)
            } else if maximum {
                (Some((source.dtype(), source.layout())), source.start_offset())
            } else {
                (None, 0)
            };
            PoolMap {
                config,
                input: source.layout(),
                pooled,
                selection,
            }
            .offer_adjoint(device, seed.dtype, offset)?;
        }
    }
    macro_rules! run {
        ($ty:ty, $saved:expr) => {
            typed::<$ty>(&source, prepared, maximum, operation, $saved).await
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
            [source],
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

// Match the actual selection buffer: original values for replay, U8 for
// saved winners, and none for average. Planning and launch must agree.
macro_rules! adjoint_types {
    ($selection:expr, $seed:expr, $run:ident) => {
        match ($selection, $seed) {
            (Some(DType::U8), DType::F32) => $run!(f32, u8, Maximum),
            (Some(DType::U8), DType::F64) => $run!(f64, u8, Maximum),
            (Some(DType::U8), DType::BF16) => $run!(crate::BF16, u8, Maximum),
            (Some(DType::F16), DType::F32) => $run!(f32, crate::F16, Maximum),
            (Some(DType::BF16), DType::F32) => $run!(f32, crate::BF16, Maximum),
            (Some(DType::BF16), DType::BF16) => $run!(crate::BF16, crate::BF16, Maximum),
            (Some(DType::F32), DType::F32) => $run!(f32, f32, Maximum),
            (Some(DType::F64), DType::F64) => $run!(f64, f64, Maximum),
            (None, DType::F32) => $run!(f32, f32, Average),
            (None, DType::F64) => $run!(f64, f64, Average),
            (selection, actual) => {
                return Err(TensorError::DType {
                    expected: selection.unwrap_or(actual),
                    actual,
                }
                .into())
            }
        }
    };
}

struct PoolMap<'a> {
    config: Pool2dConfig,
    input: &'a DynLayout,
    pooled: &'a DynLayout,
    selection: Option<(DType, &'a DynLayout)>,
}

impl PoolMap<'_> {
    fn args<T, S>(&self, value: &DynLayout, len: usize, [source, grad, out]: [usize; 3]) -> PoolBackwardArgs<T, S> {
        let strides = |layout: &DynLayout| {
            if layout.is_empty() {
                [0; 4]
            } else {
                core::array::from_fn(|a| layout.stride(a) as u64)
            }
        };
        PoolBackwardArgs {
            source: Global::new(source as *const S),
            gradient: Global::new(grad as *const T),
            output: Global::new_mut(out as *mut T),
            len: len as u64,
            input_size: [self.input.dim(2) as u64, self.input.dim(3) as u64],
            output_size: [self.pooled.dim(2) as u64, self.pooled.dim(3) as u64],
            channels: self.input.dim(1) as u64,
            kernel: self.config.kernel.map(|n| n as u64),
            stride: self.config.stride.map(|n| n as u64),
            source_strides: self.selection.map_or([0; 4], |(_, layout)| strides(layout)),
            gradient_strides: strides(value),
        }
    }

    #[cfg(feature = "dynamic")]
    fn offer_adjoint(&self, device: &crate::DynamicDevice, seed: DType, offset: usize) -> Result<()> {
        // Plan against a dense seed. Submission rechecks the actual view.
        let len = self.input.numel();
        macro_rules! offer {
            ($ty:ty, $src:ty, $role:ty) => {{
                let origin = core::ptr::null::<$src>().wrapping_add(offset) as usize;
                crate::execution::dynamic::planned_kernel::<$ty, _>(
                    device,
                    &clumsy_kernels::CONV,
                    <PoolBackwardArgs<$ty, $src> as Entry<$role>>::KERNEL,
                    self.args(self.pooled, len, [origin, 0, 0]),
                    &[0, 1, 2],
                    len,
                )
            }};
        }
        adjoint_types!(self.selection.map(|s| s.0), seed, offer)
    }

    async fn launch<T: TensorElement, S: TensorElement>(
        &self,
        source: &Tensor,
        value: &Tensor,
        layout: &DynLayout,
        kernel: TypedKernel<PoolBackwardArgs<T, S>>,
        operation: &'static str,
    ) -> Result<crate::storage::Allocation> {
        let inputs = &[source, value];
        let bind = |p| self.args(value.layout(), layout.numel(), p);
        #[cfg(feature = "dynamic")]
        if let crate::DeviceRef::Dynamic(device) = value.device() {
            // SAFETY: the checked map gathers from the seed and (for max)
            // saved offsets or original values. Each destination is written
            // once, including zero for inputs outside every full window.
            let ([output], _) = unsafe {
                family::launch_dynamic(
                    family::Family::Conv,
                    device,
                    inputs,
                    [(T::DTYPE, layout)],
                    (T::DTYPE, &[]),
                    |i, o, _| {
                        let args = bind([
                            i[0].dense::<S>()? as usize,
                            i[1].dense::<T>()? as usize,
                            o[0].dense::<T>()? as usize,
                        ]);
                        Ok(clumsy_compute::Passes::new((kernel, args), None))
                    },
                )
                .await?
            };
            return Ok(output);
        }
        let bytes = family::output_bytes(layout.numel(), size_of::<T>())?;
        crate::execution::conv::launch(inputs, bytes, kernel, operation, |p, out| bind([p[0], p[1], out]))
    }
}

async fn gradients(
    source: Option<&Tensor>,
    winners: Option<&Tensor>,
    target: &DynLayout,
    grad: &Tensor,
    config: Pool2dConfig,
) -> Result<Tensor> {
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
    let layout = DynLayout::contiguous(target)?;
    // Average's kernel never reads source. Supply an existing owner binding;
    // retain only geometry and the actual seed in its differentiable adjoint.
    let selection = winners.or(source);
    let map = PoolMap {
        config,
        input: target,
        pooled: p.output_layout(),
        selection: selection.map(|s| (s.dtype(), s.layout())),
    };
    macro_rules! run {
        ($ty:ty, $src:ty, $role:ty) => {
            map.launch(
                selection.unwrap_or(grad),
                grad,
                &layout,
                <PoolBackwardArgs<$ty, $src> as Entry<$role>>::KERNEL,
                "pooling backward",
            )
            .await?
        };
    }
    let allocation = adjoint_types!(map.selection.map(|s| s.0), grad.dtype(), run);
    // SAFETY: the adjoint initializes the full input domain in the seed dtype.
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

async fn maximum_tangent(source: &Tensor, value: &Tensor, config: Pool2dConfig) -> Result<Tensor> {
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
    let map = PoolMap {
        config,
        input: source.layout(),
        pooled: layout,
        selection: Some((source.dtype(), source.layout())),
    };
    macro_rules! run {
        ($ty:ty) => {
            map.launch(
                source,
                value,
                layout,
                <PoolBackwardArgs<$ty> as Entry<Tangent>>::KERNEL,
                operation,
            )
            .await?
        };
    }
    let allocation = match value.dtype() {
        DType::F32 => run!(f32),
        DType::F64 => run!(f64),
        dtype => return Err(TensorError::UnsupportedOperation { operation, dtype }.into()),
    };
    let output = Tensor::from_storage(
        // SAFETY: the tangent selects one value per pooled output.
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
                maximum_tangent(input, value, self.config).await?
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
            let value = gradients(
                self.maximum.then_some(input),
                self.winners.as_ref(),
                input.layout(),
                grad,
                self.config,
            )
            .await?;
            sink.contribute(0, Contribution::Value(value)).await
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
            let Some(value) = tangent else {
                return Ok(None);
            };
            Ok(Some(if self.transpose {
                gradients(Some(source), None, source.layout(), value, self.config).await?
            } else {
                maximum_tangent(source, value, self.config).await?
            }))
        }
        async fn backward(
            &self,
            [_, source]: &[Tensor; 2],
            _: &Tensor,
            grad: &Tensor,
            sink: &mut GradientSink<'_>,
        ) -> Result<()> {
            let value = if self.transpose {
                maximum_tangent(source, grad, self.config).await
            } else {
                gradients(Some(source), None, source.layout(), grad, self.config).await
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
            let Some(value) = tangent else {
                return Ok(None);
            };
            Ok(Some(gradients(None, None, output.layout(), value, self.config).await?))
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

async fn typed<T: TensorElement + PoolValue>(
    source: &Tensor,
    prepared: PreparedPool2d,
    maximum: bool,
    operation: &'static str,
    saved: Option<TypedKernel<Pool2dArgs<T>>>,
) -> Result<(Tensor, Option<Tensor>)>
where
    Pool2dArgs<T>: Entry<Average> + Entry<Maximum>,
{
    let bytes = family::output_bytes(prepared.output_layout().numel(), size_of::<T>())?;
    let count = saved.map(|_| prepared.output_layout().numel());
    let kernel = if let Some(kernel) = saved {
        kernel
    } else if maximum {
        <Pool2dArgs<T> as Entry<Maximum>>::KERNEL
    } else {
        <Pool2dArgs<T> as Entry<Average>>::KERNEL
    };
    let bind = |input, output, winners| {
        let mut args = prepared.bind(input, output);
        args.winners = Global::new_mut(winners);
        (kernel, args)
    };
    let (allocation, indices) = match source.device() {
        #[cfg(feature = "dynamic")]
        crate::DeviceRef::Dynamic(device) => {
            // SAFETY: prepared validates each full window. Only WithWinners
            // writes the third binding, one byte per output. Plain shaders
            // leave that slot read-only and unused, so it can name the input.
            let ([output], mut scratch) = unsafe {
                family::launch_dynamic(
                    family::Family::Conv,
                    device,
                    &[source],
                    [(T::DTYPE, prepared.output_layout())],
                    (DType::U8, count.as_slice()),
                    |i, o, s| {
                        let input = i[0].dense::<T>()?;
                        let winners = match s.first() {
                            Some(bytes) => bytes.pointer::<u8>()?,
                            None => input.cast::<u8>().cast_mut(),
                        };
                        let pass = bind(input, o[0].dense::<T>()?, winners);
                        Ok(clumsy_compute::Passes::new(pass, None))
                    },
                )
                .await?
            };
            (output, scratch.pop())
        }
        _ => family::launch_dispatches_retained(
            family::Family::Conv,
            &[source],
            bytes,
            &[],
            count.unwrap_or(0),
            operation,
            |p, out, _, scratch| Ok([bind(p[0] as *const T, out as *mut T, scratch as *mut u8)]),
        )?,
    };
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
