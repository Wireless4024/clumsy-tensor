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
use clumsy_kernels::conv::backward::ConvBackwardArgs;

#[derive(Clone, Copy, Debug)]
pub(super) enum Kind {
    Ordinary1(Conv1dConfig),
    Ordinary2(Conv2dConfig),
    Transposed1(ConvTranspose1dConfig),
    Transposed2(ConvTranspose2dConfig),
}
impl Kind {
    async fn apply(self, input: &Tensor, weight: &Tensor) -> Result<Tensor> {
        match self {
            Self::Ordinary1(c) => conv1d(input, weight, c).await,
            Self::Ordinary2(c) => conv2d(input, weight, c).await,
            Self::Transposed1(c) => conv_transpose1d(input, weight, c).await,
            Self::Transposed2(c) => conv_transpose2d(input, weight, c).await,
        }
    }
}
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
                Contribution::Value(adjoint(input, weight, grad, *self, true)?)
            } else {
                Contribution::Unrequested
            },
        )
        .await?;
        sink.contribute(
            1,
            if dw {
                Contribution::Value(adjoint(input, weight, grad, *self, false)?)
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
                adjoint(output, value, grad, self.kind, true)
            } else {
                adjoint(value, output, grad, self.kind, false)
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
                adjoint(grad, opposite, seed, self.kind, false)?
            } else {
                adjoint(opposite, grad, seed, self.kind, true)?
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
pub(super) fn record(output: Tensor, input: &Tensor, weight: &Tensor, kind: Kind) -> Result<Tensor> {
    if matches!(input.dtype(), DType::F16 | DType::BF16) {
        let gradient = super::narrow_gradient(&[input, weight], kind.key())?;
        return record_single(output, [input.clone(), weight.clone()], Narrow(kind), gradient);
    }
    let gradient = family::float_gradient(output.dtype(), kind.key())?;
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
                Contribution::Value(adjoint(input, weight, grad, self.0, index == 0)?)
            } else {
                Contribution::Unrequested
            };
            sink.contribute(index, contribution).await?;
        }
        Ok(())
    }
}

pub(super) fn tracked(source: &Tensor, weight: &Tensor) -> Result<bool> {
    let tracked = crate::autograd::recording() && (source.requires_grad() || weight.requires_grad());
    if tracked {
        if matches!(source.dtype(), DType::F16 | DType::BF16) {
            super::narrow_gradient(&[source, weight], "convolution")?;
        } else {
            family::check_same_dtype(source, "convolution")?;
            family::check_same_dtype(weight, "convolution")?;
        }
    }
    Ok(tracked)
}
fn adjoint(source: &Tensor, weight: &Tensor, grad: &Tensor, kind: Kind, input: bool) -> Result<Tensor> {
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
    let (expected, stride, dilation, padding, groups, transposed) = match kind {
        Kind::Ordinary1(c) => {
            let p = PreparedConv1d::new(source.layout(), weight.layout(), c)?;
            let pad = p.padding();
            (
                p.into_output_layout(),
                [1, c.stride],
                [1, c.dilation],
                [0, pad[0]],
                c.groups,
                false,
            )
        }
        Kind::Ordinary2(c) => (
            PreparedConv2d::new(source.layout(), weight.layout(), c)?.into_output_layout(),
            c.stride,
            c.dilation,
            c.padding.map(|p| p[0]),
            c.groups,
            false,
        ),
        Kind::Transposed1(c) => (
            PreparedConvTranspose1d::new(source.layout(), weight.layout(), c)?.into_output_layout(),
            [1, c.stride],
            [1, c.dilation],
            [0, c.padding[0]],
            c.groups,
            true,
        ),
        Kind::Transposed2(c) => (
            PreparedConvTranspose2d::new(source.layout(), weight.layout(), c)?.into_output_layout(),
            c.stride,
            c.dilation,
            c.padding.map(|p| p[0]),
            c.groups,
            true,
        ),
    };
    if !expected.dims().eq(grad.layout().dims()) {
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
            let bytes = family::output_bytes(layout.numel(), size_of::<$out>())?;
            crate::execution::conv::launch(
                &[source, weight, grad],
                bytes,
                if input {
                    <ConvBackwardArgs<$ty, $grad, $out> as clumsy_compute::Entry<
                        clumsy_kernels::conv::backward::Input,
                    >>::KERNEL
                } else {
                    <ConvBackwardArgs<$ty, $grad, $out> as clumsy_compute::Entry<
                        clumsy_kernels::conv::backward::Weight,
                    >>::KERNEL
                },
                "convolution backward",
                |p, out| ConvBackwardArgs {
                    source: Global::new(p[0] as *const $ty),
                    weight: Global::new(p[1] as *const $ty),
                    gradient: Global::new(p[2] as *const $grad),
                    output: Global::new_mut(out as *mut $out),
                    len: layout.numel() as u64,
                    batch: source.layout().dim(0) as u64,
                    input_channels: source.layout().dim(1) as u64,
                    output_channels: grad.layout().dim(1) as u64,
                    groups: groups as u64,
                    input_size: spatial_size(source),
                    output_size: spatial_size(grad),
                    kernel_size: spatial_size(weight),
                    stride: stride.map(|n| n as u64),
                    dilation: dilation.map(|n| n as u64),
                    padding_before: padding.map(|n| n as u64),
                    source_strides: spatial_strides(source),
                    weight_strides: spatial_strides(weight),
                    gradient_strides: spatial_strides(grad),
                    transposed: u32::from(transposed),
                    reserved: 0,
                },
            )?
        }};
    }
    let allocation = match (source.dtype(), gradient_dtype, dtype) {
        (DType::F16, DType::F32, DType::F32) => launch!(crate::F16, f32, f32),
        (DType::F32, DType::F32, DType::F32) => launch!(f32, f32, f32),
        (DType::F64, DType::F64, DType::F64) => launch!(f64, f64, f64),
        (DType::BF16, DType::BF16, DType::BF16) => launch!(crate::BF16, crate::BF16, crate::BF16),
        (DType::BF16, DType::F32, DType::F32) => launch!(crate::BF16, f32, f32),
        (DType::BF16, DType::F32, DType::BF16) => launch!(crate::BF16, f32, crate::BF16),
        _ => unreachable!("tracked floating convolution"),
    };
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
fn spatial_size(t: &Tensor) -> [u64; 2] {
    if t.layout().rank() == 3 {
        [1, t.layout().dim(2) as u64]
    } else {
        [t.layout().dim(2) as u64, t.layout().dim(3) as u64]
    }
}
fn spatial_strides(t: &Tensor) -> [u64; 4] {
    if t.numel() == 0 {
        [0; 4]
    } else if t.layout().rank() == 3 {
        [
            t.layout().stride(0) as u64,
            t.layout().stride(1) as u64,
            0,
            t.layout().stride(2) as u64,
        ]
    } else {
        core::array::from_fn(|a| t.layout().stride(a) as u64)
    }
}
