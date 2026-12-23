//! Explicit-size image resizing on the input's existing owner.
mod bicubic;
use crate::execution::family;
use crate::operation::record::SingleRule;
use crate::{
    DType,
    DynLayout,
    Result,
    Storage,
    Tensor,
    TensorElement,
    TensorError,
};
pub use bicubic::resize_bicubic2d_aa;
use clumsy_compute::{
    Entry,
    TypedKernel,
    memory::Global,
};
use clumsy_kernels::conv::{
    PreparedResize2d,
    Resize2dMode,
    resize::{
        Bilinear,
        Nearest,
        Resize2dArgs,
    },
    resize_backward::ResizeBackwardArgs,
};

/// NCHW nearest samples at floor(output_index * input_size / output_size).
/// Copies exact value bits, supports shrinking and enlarging, and reads
/// strides/origins directly. This is not a center-aligned nearest mode.
pub async fn upsample_nearest2d(source: &Tensor, size: [usize; 2]) -> Result<Tensor> {
    apply(source, size, Resize2dMode::Nearest).await
}

/// NCHW bilinear resizing using explicit corner alignment or half-pixel
/// centers with edge clamping. Coordinates/interpolation use F32 for F32 and
/// F16/BF16 (narrowing once), F64 for F64. U8/U32 use F64 then a saturating,
/// truncating integer conversion. No antialiasing or scale-factor override.
/// Zero-weight floating products are evaluated, including nonfinite values.
pub async fn upsample_bilinear2d(source: &Tensor, size: [usize; 2], align_corners: bool) -> Result<Tensor> {
    apply(source, size, Resize2dMode::Bilinear { align_corners }).await
}

fn apply(source: &Tensor, size: [usize; 2], mode: Resize2dMode) -> impl Future<Output = Result<Tensor>> {
    crate::execution::on_owner([source], move |[input]: [Tensor; 1]| on_owner(input, size, mode))
}

async fn on_owner(source: Tensor, size: [usize; 2], mode: Resize2dMode) -> Result<Tensor> {
    let operation = mode.key();
    source.storage().require_dense(operation)?;
    let tracked = crate::autograd::recording() && source.requires_grad();
    if tracked {
        family::check_same_dtype(&source, operation)?;
    }
    crate::capture::reject("resizing capture is not implemented")?;
    let p = PreparedResize2d::new(source.layout(), size, mode)?;
    #[cfg(feature = "dynamic")]
    if let crate::DeviceRef::Dynamic(device) = source.device() {
        let seed = p.output_layout();
        // The shader computes floor(o * input / output) in 32-bit usize.
        // This can overflow even with a tiny, broadcast source allocation.
        if matches!(mode, Resize2dMode::Nearest)
            && !seed.is_empty()
            && (0..2).any(|i| (size[i] - 1) * source.layout().dim(i + 2) > u32::MAX as usize)
        {
            return Err(crate::execution::dynamic::unsupported(
                device,
                "nearest resize coordinates",
            ));
        }
        if tracked && source.numel() != 0 {
            macro_rules! offer {
                ($ty:ty) => {
                    crate::execution::dynamic::planned_kernel::<$ty, _>(
                        device,
                        &clumsy_kernels::CONV,
                        backward_kernel::<$ty>(mode),
                        backward_args(
                            source.layout(),
                            seed,
                            mode,
                            core::ptr::null(),
                            core::ptr::null_mut(),
                        ),
                        &[0, 1],
                        source.numel(),
                    )?
                };
            }
            match source.dtype() {
                DType::F32 => offer!(f32),
                DType::F64 => offer!(f64),
                dtype => return Err(TensorError::UnsupportedOperation { operation, dtype }.into()),
            }
        }
    }
    macro_rules! types {($role:ty; $($variant:ident=>$ty:ty),+) => {match source.dtype() {
        $(DType::$variant => typed(&source, p, <Resize2dArgs<$ty> as Entry<$role>>::KERNEL, operation).await?,)+
        dtype => return Err(TensorError::UnsupportedOperation { operation, dtype }.into()),
    }};}
    let result = match mode {
        Resize2dMode::Nearest => {
            types!(Nearest; F32=>f32,F64=>f64,F16=>crate::F16,BF16=>crate::BF16,U8=>u8,U16=>u16,U32=>u32,I64=>i64)
        }
        Resize2dMode::Bilinear { .. } => {
            types!(Bilinear; F32=>f32,F64=>f64,F16=>crate::F16,BF16=>crate::BF16,U8=>u8,U32=>u32)
        }
    };
    if tracked {
        let gradient = family::float_gradient(result.dtype(), operation)?;
        crate::operation::record::record_single(result, [source], mode, gradient)
    } else {
        Ok(result)
    }
}

fn backward_kernel<T>(mode: Resize2dMode) -> TypedKernel<ResizeBackwardArgs<T>>
where
    ResizeBackwardArgs<T>: Entry<Nearest> + Entry<Bilinear>,
{
    match mode {
        Resize2dMode::Nearest => <ResizeBackwardArgs<T> as Entry<Nearest>>::KERNEL,
        Resize2dMode::Bilinear { .. } => <ResizeBackwardArgs<T> as Entry<Bilinear>>::KERNEL,
    }
}

fn backward_args<T>(
    target: &DynLayout,
    seed: &DynLayout,
    mode: Resize2dMode,
    gradient: *const T,
    output: *mut T,
) -> ResizeBackwardArgs<T> {
    ResizeBackwardArgs {
        gradient: Global::new(gradient),
        output: Global::new_mut(output),
        len: target.numel() as u64,
        input_size: [target.dim(2) as u64, target.dim(3) as u64],
        output_size: [seed.dim(2) as u64, seed.dim(3) as u64],
        channels: target.dim(1) as u64,
        gradient_strides: core::array::from_fn(|a| if seed.is_empty() { 0 } else { seed.stride(a) as u64 }),
        align_corners: u32::from(matches!(mode, Resize2dMode::Bilinear { align_corners: true })),
        reserved: 0,
    }
}

async fn gradients(target: &DynLayout, grad: &Tensor, mode: Resize2dMode) -> Result<Tensor> {
    if crate::autograd::recording() {
        family::check_same_dtype(grad, "resize backward")?;
    }
    let size = [grad.layout().dim(2), grad.layout().dim(3)];
    let p = PreparedResize2d::new(target, size, mode)?;
    if !p.output_layout().dims().eq(grad.layout().dims()) {
        return Err(TensorError::ShapeMismatch.into());
    }
    let layout = DynLayout::contiguous(target)?;
    macro_rules! run {
        ($ty:ty) => {{
            // SAFETY: the checked forward geometry matches the actual seed.
            // The adjoint gathers one sum per input, zero for an empty seed.
            unsafe {
                family::launch_dense::<$ty, _>(
                    family::Family::Conv,
                    grad,
                    &layout,
                    &[],
                    backward_kernel(mode),
                    "resize backward",
                    |g, out, _| backward_args(target, grad.layout(), mode, g, out),
                )
                .await?
            }
        }};
    }
    let allocation = match grad.dtype() {
        DType::F32 => run!(f32),
        DType::F64 => run!(f64),
        _ => unreachable!("tracked floating resize"),
    };
    // SAFETY: the adjoint initialized the full fresh result in the seed dtype.
    let output = Tensor::from_storage(unsafe { Storage::initialized(grad.dtype(), allocation) }, layout, 0)?;
    if crate::autograd::recording() && grad.requires_grad() {
        crate::operation::record::record_single(
            output,
            [grad.clone()],
            ResizeAdjoint { mode },
            family::float_gradient(grad.dtype(), "resize adjoint")?,
        )
    } else {
        Ok(output)
    }
}
async fn typed<T: TensorElement>(
    source: &Tensor,
    p: PreparedResize2d,
    kernel: TypedKernel<Resize2dArgs<T>>,
    operation: &'static str,
) -> Result<Tensor> {
    // SAFETY: preparation bounds the sampling coordinates. Both entries read
    // the original strides and write one value per contiguous output element.
    let allocation = unsafe {
        family::launch_dense::<T, _>(
            family::Family::Conv,
            source,
            p.output_layout(),
            &[],
            kernel,
            operation,
            |input, output, _| p.bind(input, output),
        )
        .await?
    };
    // SAFETY: the fresh result was fully initialized by the resize entry.
    Tensor::from_storage(
        unsafe { Storage::initialized(T::DTYPE, allocation) },
        p.into_output_layout(),
        0,
    )
}

impl SingleRule<1> for Resize2dMode {
    fn key(&self) -> &'static str {
        if matches!(self, Self::Nearest) {
            "upsample_nearest2d"
        } else {
            "upsample_bilinear2d"
        }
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
        _: &[Tensor; 1],
        output: &Tensor,
        [tangent]: &[Option<&Tensor>; 1],
    ) -> Result<Option<Tensor>> {
        match tangent {
            Some(value) => Ok(Some(
                apply(value, [output.layout().dim(2), output.layout().dim(3)], *self).await?,
            )),
            None => Ok(None),
        }
    }
    async fn backward(
        &self,
        [input]: &[Tensor; 1],
        _: &Tensor,
        grad: &Tensor,
        sink: &mut crate::operation::GradientSink<'_>,
    ) -> Result<()> {
        sink.contribute(
            0,
            crate::operation::Contribution::Value(gradients(input.layout(), grad, *self).await?),
        )
        .await
    }
}
#[derive(Debug)]
struct ResizeAdjoint {
    mode: Resize2dMode,
}
impl crate::operation::record::SingleRule<1> for ResizeAdjoint {
    fn key(&self) -> &'static str {
        "clumsy.resize2d.adjoint"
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
        match tangent {
            Some(value) => Ok(Some(gradients(output.layout(), value, self.mode).await?)),
            None => Ok(None),
        }
    }
    async fn backward(
        &self,
        [seed]: &[Tensor; 1],
        _: &Tensor,
        grad: &Tensor,
        sink: &mut crate::operation::GradientSink<'_>,
    ) -> Result<()> {
        if crate::autograd::recording() {
            family::check_same_dtype(grad, self.key())?;
        }
        // The original forward geometry is target(output) -> seed(input).
        // Resizing in the opposite direction is not the adjoint of resizing.
        sink.contribute(
            0,
            crate::operation::Contribution::Value(
                apply(grad, [seed.layout().dim(2), seed.layout().dim(3)], self.mode).await?,
            ),
        )
        .await
    }
}
