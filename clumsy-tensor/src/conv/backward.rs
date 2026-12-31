//! Bind the original checked geometry to deterministic input/weight adjoints.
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
use clumsy_kernels::conv::backward::{
    ConvBackwardArgs,
    Input,
    Weight,
};

async fn combine(left: Option<Tensor>, right: Option<Tensor>) -> Result<Option<Tensor>> {
    match (left, right) {
        (Some(a), Some(b)) => Ok(Some(a.add(&b).await?)),
        (Some(a), None) | (None, Some(a)) => Ok(Some(a)),
        (None, None) => Ok(None),
    }
}
impl SingleRule<2> for Kind {
    fn key(&self) -> &'static str {
        match self {
            Self::Ordinary1(_) => "conv1d",
            Self::Ordinary2(_) => "conv2d",
            Self::Transposed1(_) => "conv_transpose1d",
            Self::Transposed2(_) => "conv_transpose2d",
        }
    }
    fn names(&self) -> &'static [&'static str] {
        &["input", "weight"]
    }
    fn graph(&self) -> bool {
        true
    }
    fn supports_jvp(&self, _: bool) -> bool {
        true
    }
    async fn tangent(
        &self,
        [input, weight]: &[Tensor; 2],
        _: &Tensor,
        [dx, dw]: &[Option<&Tensor>; 2],
    ) -> Result<Option<Tensor>> {
        let dx = match dx {
            Some(v) => Some(self.apply(v, weight).await?),
            None => None,
        };
        let dw = match dw {
            Some(v) => Some(self.apply(input, v).await?),
            None => None,
        };
        combine(dx, dw).await
    }
    async fn backward(
        &self,
        [input, weight]: &[Tensor; 2],
        _: &Tensor,
        grad: &Tensor,
        sink: &mut GradientSink<'_>,
    ) -> Result<()> {
        if crate::autograd::recording() {
            family::check_same_dtype(grad, self.key())?;
        }
        let [dx, dw] = sink.needed()?;
        sink.contribute(
            0,
            if dx {
                Contribution::Value(adjoint(input, weight, grad, *self, true).await?)
            } else {
                Contribution::Unrequested
            },
        )
        .await?;
        sink.contribute(
            1,
            if dw {
                Contribution::Value(adjoint(input, weight, grad, *self, false).await?)
            } else {
                Contribution::Unrequested
            },
        )
        .await
    }
}
// C(X,W), A(W,G) and B(X,G) form a closed bilinear family. Only the actual
// opposite operand and seed are inputs; the missing target geometry is available
// from this adjoint's output. Its numerical values are never read by that map.
#[derive(Debug)]
struct Adjoint {
    kind: Kind,
    input: bool,
}
impl SingleRule<2> for Adjoint {
    fn key(&self) -> &'static str {
        if self.input {
            "clumsy.convolution.input_adjoint"
        } else {
            "clumsy.convolution.weight_adjoint"
        }
    }
    fn names(&self) -> &'static [&'static str] {
        &["opposite", "seed"]
    }
    fn graph(&self) -> bool {
        true
    }
    fn supports_jvp(&self, _: bool) -> bool {
        true
    }
    async fn tangent(
        &self,
        [opposite, seed]: &[Tensor; 2],
        output: &Tensor,
        [dv, dg]: &[Option<&Tensor>; 2],
    ) -> Result<Option<Tensor>> {
        let apply = async |value: &Tensor, grad: &Tensor| {
            if self.input {
                adjoint(output, value, grad, self.kind, true).await
            } else {
                adjoint(value, output, grad, self.kind, false).await
            }
        };
        let dv = match dv {
            Some(v) => Some(apply(v, seed).await?),
            None => None,
        };
        let dg = match dg {
            Some(g) => Some(apply(opposite, g).await?),
            None => None,
        };
        combine(dv, dg).await
    }
    async fn backward(
        &self,
        [opposite, seed]: &[Tensor; 2],
        _: &Tensor,
        grad: &Tensor,
        sink: &mut GradientSink<'_>,
    ) -> Result<()> {
        if crate::autograd::recording() {
            family::check_same_dtype(grad, self.key())?;
        }
        let [dv, dg] = sink.needed()?;
        let value = if !dv {
            Contribution::Unrequested
        } else {
            Contribution::Value(if self.input {
                adjoint(grad, opposite, seed, self.kind, false).await?
            } else {
                adjoint(opposite, grad, seed, self.kind, true).await?
            })
        };
        sink.contribute(0, value).await?;
        let value = if !dg {
            Contribution::Unrequested
        } else {
            Contribution::Value(if self.input {
                self.kind.apply(grad, opposite).await?
            } else {
                self.kind.apply(opposite, grad).await?
            })
        };
        sink.contribute(1, value).await
    }
}
pub(super) fn record(
    output: Tensor,
    input: &Tensor,
    weight: &Tensor,
    kind: Kind,
    gradient: &'static GradientServices,
) -> Result<Tensor> {
    if matches!(input.dtype(), DType::F16 | DType::BF16) {
        return record_single(output, [input.clone(), weight.clone()], Narrow(kind), gradient);
    }
    record_single(output, [input.clone(), weight.clone()], kind, gradient)
}

/// Narrow adjoints widen loads and accumulate in F32, rounding once per contribution.
/// This adapter is first-order only; the floating rule retains graph VJP/JVP.
#[derive(Debug)]
struct Narrow(Kind);
impl SingleRule<2> for Narrow {
    fn key(&self) -> &'static str {
        self.0.key()
    }
    fn names(&self) -> &'static [&'static str] {
        self.0.names()
    }
    async fn backward(
        &self,
        [input, weight]: &[Tensor; 2],
        _: &Tensor,
        grad: &Tensor,
        sink: &mut GradientSink<'_>,
    ) -> Result<()> {
        for (index, needed) in sink.needed::<2>()?.into_iter().enumerate() {
            let contribution = if needed {
                Contribution::Value(adjoint(input, weight, grad, self.0, index == 0).await?)
            } else {
                Contribution::Unrequested
            };
            sink.contribute(index, contribution).await?;
        }
        Ok(())
    }
}

pub(super) fn gradient(source: &Tensor, weight: &Tensor) -> Result<Option<&'static GradientServices>> {
    if !crate::autograd::recording() || !(source.requires_grad() || weight.requires_grad()) {
        return Ok(None);
    }
    if matches!(source.dtype(), DType::F16 | DType::BF16) {
        return super::narrow_gradient(&[source, weight], "convolution").map(Some);
    }
    family::check_same_dtype(source, "convolution")?;
    family::check_same_dtype(weight, "convolution")?;
    family::float_gradient(source.dtype(), "convolution").map(Some)
}

macro_rules! adjoint_types {
    ($value:expr, $seed:expr, $out:expr, $run:ident) => {
        match ($value, $seed, $out) {
            (DType::F16, DType::F32, DType::F32) => $run!(crate::F16, f32, f32),
            (DType::F32, DType::F32, DType::F32) => $run!(f32, f32, f32),
            (DType::F64, DType::F64, DType::F64) => $run!(f64, f64, f64),
            (DType::DECIMAL128, DType::DECIMAL128, DType::DECIMAL128) => {
                $run!(BigDecimal<3>, BigDecimal<3>, BigDecimal<3>)
            }
            (DType::DECIMAL512, DType::DECIMAL512, DType::DECIMAL512) => {
                $run!(BigDecimal<15>, BigDecimal<15>, BigDecimal<15>)
            }
            (DType::BF16, DType::BF16, DType::BF16) => $run!(crate::BF16, crate::BF16, crate::BF16),
            (DType::BF16, DType::F32, DType::F32) => $run!(crate::BF16, f32, f32),
            (DType::BF16, DType::F32, DType::BF16) => $run!(crate::BF16, f32, crate::BF16),
            (dtype, _, _) => {
                return Err(TensorError::UnsupportedOperation {
                    operation: "convolution backward",
                    dtype,
                }
                .into())
            }
        }
    };
}

fn entry<T, G, O>(input: bool) -> clumsy_compute::TypedKernel<ConvBackwardArgs<T, G, O>>
where
    ConvBackwardArgs<T, G, O>: Entry<Input> + Entry<Weight>,
{
    if input {
        <ConvBackwardArgs<T, G, O> as Entry<Input>>::KERNEL
    } else {
        <ConvBackwardArgs<T, G, O> as Entry<Weight>>::KERNEL
    }
}

impl Window {
    fn args<T, G, O>(
        &self,
        source: &Tensor,
        weight: &Tensor,
        grad: &DynLayout,
        input: bool,
        [x, w, g, out]: [usize; 4],
    ) -> ConvBackwardArgs<T, G, O> {
        ConvBackwardArgs {
            source: Global::new(x as *const T),
            weight: Global::new(w as *const T),
            gradient: Global::new(g as *const G),
            output: Global::new_mut(out as *mut O),
            len: if input { source.numel() } else { weight.numel() } as u64,
            batch: source.layout().dim(0) as u64,
            input_channels: source.layout().dim(1) as u64,
            output_channels: grad.dim(1) as u64,
            groups: self.groups as u64,
            input_size: spatial_size(source.layout()),
            output_size: spatial_size(grad),
            kernel_size: spatial_size(weight.layout()),
            stride: self.stride.map(|n| n as u64),
            dilation: self.dilation.map(|n| n as u64),
            padding_before: self.padding.map(|p| p[0] as u64),
            source_strides: spatial_strides(source.layout()),
            weight_strides: spatial_strides(weight.layout()),
            gradient_strides: spatial_strides(grad),
            transposed: u32::from(self.transposed),
            reserved: 0,
        }
    }

    #[cfg(feature = "dynamic")]
    pub(super) fn offered(
        &self,
        device: &crate::DynamicDevice,
        source: &Tensor,
        weight: &Tensor,
        output: &DynLayout,
        seed: DType,
    ) -> Result<()> {
        // Plan against a dense future seed. Submission rechecks the actual
        // cotangent view. An empty forward may still need nonempty zero VJPs.
        for (input, target) in [(true, source), (false, weight)] {
            let Some(destination) = target.gradient_spec() else {
                continue;
            };
            if target.numel() == 0 {
                continue;
            }
            macro_rules! offer {
                ($ty:ty, $grad:ty, $out:ty) => {{
                    let offset = |t: &Tensor| core::ptr::null::<$ty>().wrapping_add(t.start_offset()) as usize;
                    crate::execution::dynamic::planned_kernel::<$out, _>(
                        device,
                        &clumsy_kernels::CONV,
                        entry::<$ty, $grad, $out>(input),
                        self.args(
                            source,
                            weight,
                            output,
                            input,
                            [offset(source), offset(weight), 0, 0],
                        ),
                        &[0, 1, 2, 3],
                        target.numel(),
                    )?
                }};
            }
            adjoint_types!(source.dtype(), seed, destination.dtype(), offer);
        }
        Ok(())
    }
}

async fn adjoint(source: &Tensor, weight: &Tensor, grad: &Tensor, kind: Kind, input: bool) -> Result<Tensor> {
    let gradient_dtype = match source.dtype() {
        DType::F16 => DType::F32,
        DType::BF16 if grad.dtype() == DType::F32 => DType::F32,
        dtype => dtype,
    };
    for (value, expected) in [
        (source, source.dtype()),
        (weight, source.dtype()),
        (grad, gradient_dtype),
    ] {
        value.storage().require_dense("convolution backward")?;
        if expected != value.dtype() {
            return Err(TensorError::DType {
                expected,
                actual: value.dtype(),
            }
            .into());
        }
        if !source.device().same_device(&value.device()) {
            return Err(TensorError::BackendMismatch.into());
        }
    }
    let opposite = if input { weight } else { source };
    if crate::autograd::recording() {
        family::check_same_dtype(opposite, "convolution adjoint")?;
        family::check_same_dtype(grad, "convolution adjoint")?;
    }
    let tracked = crate::autograd::recording() && (opposite.requires_grad() || grad.requires_grad());
    let (prepared, window) = kind.prepare(source, weight)?;
    if !prepared.output_layout().dims().eq(grad.layout().dims()) {
        return Err(TensorError::ShapeMismatch.into());
    }
    let target = if input { source } else { weight };
    let dtype = if matches!(source.dtype(), DType::F16 | DType::BF16) {
        target
            .gradient_spec()
            .expect("requested narrow convolution gradient")
            .dtype()
    } else {
        source.dtype()
    };
    let layout = crate::DynLayout::contiguous(target.layout())?;
    macro_rules! launch {
        ($ty:ty,$grad:ty,$out:ty) => {{
            window
                .launch::<$ty, $grad, $out>(source, weight, grad, &layout, input)
                .await?
        }};
    }
    let allocation = adjoint_types!(source.dtype(), gradient_dtype, dtype, launch);
    // SAFETY: each launch! arm allocates target numel values of exactly `dtype`; the conv backward entry
    // writes all len outputs (zero for degenerate geometry) inline on CPU or enqueued on the source
    // owner's stream.
    let output = Tensor::from_storage(unsafe { Storage::initialized(dtype, allocation) }, layout, 0)?;
    if tracked {
        record_single(
            output,
            [opposite.clone(), grad.clone()],
            Adjoint { kind, input },
            family::float_gradient(source.dtype(), "convolution adjoint")?,
        )
    } else {
        Ok(output)
    }
}

impl Window {
    async fn launch<T: TensorElement, G: TensorElement, O: TensorElement>(
        &self,
        source: &Tensor,
        weight: &Tensor,
        grad: &Tensor,
        layout: &DynLayout,
        input: bool,
    ) -> Result<crate::storage::Allocation>
    where
        ConvBackwardArgs<T, G, O>: Entry<Input> + Entry<Weight>,
    {
        let kernel = entry::<T, G, O>(input);
        let inputs = &[source, weight, grad];
        let bind = |p| self.args::<T, G, O>(source, weight, grad.layout(), input, p);
        #[cfg(feature = "dynamic")]
        if let crate::DeviceRef::Dynamic(device) = source.device() {
            // SAFETY: the checked geometry binds both saved operands and the
            // actual seed. Each destination gathers once, writing zero for an
            // empty contraction.
            let ([output], _) = unsafe {
                family::launch_dynamic(
                    family::Family::Conv,
                    device,
                    inputs,
                    [(O::DTYPE, layout)],
                    (O::DTYPE, &[]),
                    |i, o, _| {
                        let args = bind([
                            i[0].dense::<T>()? as usize,
                            i[1].dense::<T>()? as usize,
                            i[2].dense::<G>()? as usize,
                            o[0].dense::<O>()? as usize,
                        ]);
                        Ok(clumsy_compute::Passes::new((kernel, args), None))
                    },
                )
                .await?
            };
            return Ok(output);
        }
        let bytes = family::output_bytes(layout.numel(), size_of::<O>())?;
        crate::execution::conv::launch(inputs, bytes, kernel, "convolution backward", |p, out| {
            bind([p[0], p[1], p[2], out])
        })
    }
}

fn spatial_size(t: &DynLayout) -> [u64; 2] {
    if t.rank() == 3 {
        [1, t.dim(2) as u64]
    } else {
        [t.dim(2) as u64, t.dim(3) as u64]
    }
}
fn spatial_strides(t: &DynLayout) -> [u64; 4] {
    if t.numel() == 0 {
        [0; 4]
    } else if t.rank() == 3 {
        [t.stride(0) as u64, t.stride(1) as u64, 0, t.stride(2) as u64]
    } else {
        core::array::from_fn(|a| t.stride(a) as u64)
    }
}
