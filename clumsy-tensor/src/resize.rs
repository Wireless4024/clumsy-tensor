//! Explicit-size image resizing on the input's existing owner.
mod bicubic;
use crate::execution::family;
use crate::{
    DType,
    Result,
    Storage,
    Tensor,
    TensorElement,
    TensorError,
};
use clumsy_compute::TypedKernel;
use clumsy_kernels::conv::{
    PreparedResize2d,
    Resize2dMode,
    resize::{
        Bilinear,
        Nearest,
        Resize2dArgs,
    },
};

impl Tensor {
    /// NCHW nearest samples at floor(output_index * input_size / output_size).
    /// Copies exact value bits, supports shrinking and enlarging, and reads
    /// strides/origins directly. This is not a center-aligned nearest mode.
    pub async fn upsample_nearest2d(&self, size: [usize; 2]) -> Result<Self> {
        let attempt = self.upsample_nearest2d_on_owner(size).await;
        crate::execution::or_last_resort(self, attempt, [self], async |[input]| {
            Box::pin(input.upsample_nearest2d(size)).await
        })
        .await
    }
    async fn upsample_nearest2d_on_owner(&self, size: [usize; 2]) -> Result<Self> {
        let operation = "upsample_nearest2d";
        validate(self, operation)?;
        let p = PreparedResize2d::new(self.layout(), size, Resize2dMode::Nearest)?;
        macro_rules! types {($($variant:ident=>$ty:ty),+) => {match self.dtype() {
            $(DType::$variant=>typed::<$ty>(self,p,<Resize2dArgs<$ty> as clumsy_compute::Entry<Nearest>>::KERNEL,operation,Resize2dMode::Nearest),)+
            dtype=>Err(TensorError::UnsupportedOperation {operation,dtype}.into()),
        }};}
        types!(F32=>f32,F64=>f64,F16=>crate::F16,BF16=>crate::BF16,U8=>u8,U16=>u16,U32=>u32,I64=>i64)
    }
    /// NCHW bilinear resizing using explicit corner alignment or half-pixel
    /// centers with edge clamping. Coordinates/interpolation use F32 for F32 and
    /// F16/BF16 (narrowing once), F64 for F64. U8/U32 use F64 then a saturating,
    /// truncating integer conversion. No antialiasing or scale-factor override.
    /// Zero-weight floating products are evaluated, including nonfinite values.
    pub async fn upsample_bilinear2d(&self, size: [usize; 2], align_corners: bool) -> Result<Self> {
        let attempt = self.upsample_bilinear2d_on_owner(size, align_corners).await;
        crate::execution::or_last_resort(self, attempt, [self], async |[input]| {
            Box::pin(input.upsample_bilinear2d(size, align_corners)).await
        })
        .await
    }
    async fn upsample_bilinear2d_on_owner(&self, size: [usize; 2], align_corners: bool) -> Result<Self> {
        let operation = "upsample_bilinear2d";
        validate(self, operation)?;
        let p = PreparedResize2d::new(self.layout(), size, Resize2dMode::Bilinear { align_corners })?;
        macro_rules! types {($($variant:ident=>$ty:ty),+) => {match self.dtype() {
            $(DType::$variant=>typed::<$ty>(self,p,<Resize2dArgs<$ty> as clumsy_compute::Entry<Bilinear>>::KERNEL,operation,Resize2dMode::Bilinear {align_corners}),)+
            dtype=>Err(TensorError::UnsupportedOperation {operation,dtype}.into()),
        }};}
        types!(F32=>f32,F64=>f64,F16=>crate::F16,BF16=>crate::BF16,U8=>u8,U32=>u32)
    }
}
fn validate(source: &Tensor, operation: &'static str) -> Result<()> {
    source.storage().require_dense(operation)?;
    if crate::autograd::recording() && source.requires_grad() {
        family::check_same_dtype(source, operation)?;
    }
    crate::capture::reject("resizing capture is not implemented")?;
    Ok(())
}

fn gradients(target: &crate::DynLayout, grad: &Tensor, mode: Resize2dMode) -> Result<Tensor> {
    use clumsy_compute::memory::Global;
    use clumsy_kernels::conv::resize_backward::ResizeBackwardArgs;
    if crate::autograd::recording() {
        family::check_same_dtype(grad, "resize backward")?;
    }
    let size = [grad.layout().dim(2), grad.layout().dim(3)];
    let p = PreparedResize2d::new(target, size, mode)?;
    if !p.output_layout().dims().eq(grad.layout().dims()) {
        return Err(TensorError::ShapeMismatch.into());
    }
    let layout = crate::DynLayout::contiguous(&target.dims().collect::<Vec<_>>())?;
    macro_rules! run {
        ($ty:ty) => {{
            crate::execution::conv::launch(
                &[grad],
                family::output_bytes(layout.numel(), size_of::<$ty>())?,
                if matches!(mode, Resize2dMode::Nearest) {
                    <ResizeBackwardArgs<$ty> as clumsy_compute::Entry<Nearest>>::KERNEL
                } else {
                    <ResizeBackwardArgs<$ty> as clumsy_compute::Entry<Bilinear>>::KERNEL
                },
                "resize backward",
                |a, out| ResizeBackwardArgs {
                    gradient: Global::new(a[0] as *const $ty),
                    output: Global::new_mut(out as *mut $ty),
                    len: layout.numel() as u64,
                    input_size: [target.dim(2) as u64, target.dim(3) as u64],
                    output_size: size.map(|n| n as u64),
                    channels: target.dim(1) as u64,
                    gradient_strides: core::array::from_fn(|a| {
                        if grad.numel() == 0 {
                            0
                        } else {
                            grad.layout().stride(a) as u64
                        }
                    }),
                    align_corners: u32::from(matches!(mode, Resize2dMode::Bilinear { align_corners: true })),
                    reserved: 0,
                },
            )?
        }};
    }
    let allocation = match grad.dtype() {
        DType::F32 => run!(f32),
        DType::F64 => run!(f64),
        _ => unreachable!("tracked floating resize"),
    };
    // SAFETY: execution::conv::launch returns a fresh allocation of target numel values; the resize
    // backward entry writes all len outputs (zero when the gradient grid is empty) inline on CPU or
    // enqueued on the grad owner's stream.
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
fn typed<T: TensorElement>(
    source: &Tensor,
    p: PreparedResize2d,
    kernel: TypedKernel<Resize2dArgs<T>>,
    operation: &'static str,
    _mode: Resize2dMode,
) -> Result<Tensor> {
    let bytes = family::output_bytes(p.output_layout().numel(), size_of::<T>())?;
    let allocation = crate::execution::conv::launch(&[source], bytes, kernel, operation, |a, out| {
        p.bind(a[0] as *const T, out as *mut T)
    })?;
    let result = Tensor::from_storage(
        // SAFETY: execution::conv::launch returns a fresh allocation sized to the prepared output; the nearest
        // and bilinear entries write all len = output numel samples inline on CPU or enqueued on the source
        // owner's stream.
        unsafe { Storage::initialized(T::DTYPE, allocation) },
        p.into_output_layout(),
        0,
    )?;
    let result = if crate::autograd::recording() && source.requires_grad() {
        let gradient = family::float_gradient(result.dtype(), operation)?;
        crate::operation::record::record_single(result, [source.clone()], _mode, gradient)?
    } else {
        result
    };
    Ok(result)
}
impl crate::operation::record::SingleRule<1> for Resize2dMode {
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
            crate::operation::Contribution::Value(gradients(input.layout(), grad, *self)?),
        )
        .await
    }
}
async fn apply(source: &Tensor, size: [usize; 2], mode: Resize2dMode) -> Result<Tensor> {
    match mode {
        Resize2dMode::Nearest => source.upsample_nearest2d(size).await,
        Resize2dMode::Bilinear { align_corners } => source.upsample_bilinear2d(size, align_corners).await,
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
        tangent
            .map(|value| gradients(output.layout(), value, self.mode))
            .transpose()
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
