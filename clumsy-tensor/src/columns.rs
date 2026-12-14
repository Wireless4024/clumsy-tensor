//! Canonical `[batch, channel*taps, windows]` patch extraction and overlap sums.
use crate::execution::family;
use crate::{
    DType,
    Patch1dConfig,
    Patch2dConfig,
    Result,
    Storage,
    Tensor,
    TensorElement,
    TensorError,
};
use clumsy_kernels::conv::{
    PreparedColumns,
    columns::{
        ColumnValue,
        ColumnsArgs,
        Fold,
        Unfold,
    },
};
#[derive(Clone, Copy, Debug)]
enum Kind {
    Unfold1(Patch1dConfig),
    Unfold2(Patch2dConfig),
    Fold1(Patch1dConfig),
    Fold2(Patch2dConfig),
}
impl Tensor {
    /// NCL input to `[N,C*kernel,windows]` columns. Padding is virtual zero; strides
    /// and origins are read directly. F32/F64 gradients; no capture or encoded input.
    pub async fn im2col1d(&self, config: Patch1dConfig) -> Result<Self> {
        let attempt = self.im2col1d_on_owner(config).await;
        crate::execution::or_last_resort(self, attempt, [self], async |[input]| {
            Box::pin(input.im2col1d(config)).await
        })
        .await
    }
    async fn im2col1d_on_owner(&self, config: Patch1dConfig) -> Result<Self> {
        validate(self, "im2col1d")?;
        let result = execute(
            self,
            PreparedColumns::unfold1d(self.layout(), config)?,
            false,
            "im2col1d",
        )?;
        let result = if crate::autograd::recording() && self.requires_grad() {
            record(result, self, Kind::Unfold1(config))?
        } else {
            result
        };
        Ok(result)
    }
    /// NCHW input to `[N,C*KH*KW,GH*GW]` columns, with channel, kernel-row and
    /// kernel-column in that order on the middle axis. Fresh, dense output.
    pub async fn im2col2d(&self, config: Patch2dConfig) -> Result<Self> {
        let attempt = self.im2col2d_on_owner(config).await;
        crate::execution::or_last_resort(self, attempt, [self], async |[input]| {
            Box::pin(input.im2col2d(config)).await
        })
        .await
    }
    async fn im2col2d_on_owner(&self, config: Patch2dConfig) -> Result<Self> {
        validate(self, "im2col2d")?;
        let result = execute(
            self,
            PreparedColumns::unfold2d(self.layout(), config)?,
            false,
            "im2col2d",
        )?;
        let result = if crate::autograd::recording() && self.requires_grad() {
            record(result, self, Kind::Unfold2(config))?
        } else {
            result
        };
        Ok(result)
    }
    /// Fold canonical columns into NCL, summing overlaps without normalization.
    /// The explicit output length must match the columns' checked window count.
    pub async fn col2im1d(&self, length: usize, config: Patch1dConfig) -> Result<Self> {
        let attempt = self.col2im1d_on_owner(length, config).await;
        crate::execution::or_last_resort(self, attempt, [self], async |[input]| {
            Box::pin(input.col2im1d(length, config)).await
        })
        .await
    }
    async fn col2im1d_on_owner(&self, length: usize, config: Patch1dConfig) -> Result<Self> {
        validate(self, "col2im1d")?;
        let result = execute(
            self,
            PreparedColumns::fold1d(self.layout(), length, config)?,
            true,
            "col2im1d",
        )?;
        let result = if crate::autograd::recording() && self.requires_grad() {
            record(result, self, Kind::Fold1(config))?
        } else {
            result
        };
        Ok(result)
    }
    /// Fold canonical columns into NCHW using explicit output `[height,width]`.
    /// F16/BF16 accumulate in F32; integers wrap. Each output gathers its own
    /// contributions in kernel-row/column order without scatter atomics.
    pub async fn col2im2d(&self, size: [usize; 2], config: Patch2dConfig) -> Result<Self> {
        let attempt = self.col2im2d_on_owner(size, config).await;
        crate::execution::or_last_resort(self, attempt, [self], async |[input]| {
            Box::pin(input.col2im2d(size, config)).await
        })
        .await
    }
    async fn col2im2d_on_owner(&self, size: [usize; 2], config: Patch2dConfig) -> Result<Self> {
        validate(self, "col2im2d")?;
        let result = execute(
            self,
            PreparedColumns::fold2d(self.layout(), size, config)?,
            true,
            "col2im2d",
        )?;
        let result = if crate::autograd::recording() && self.requires_grad() {
            record(result, self, Kind::Fold2(config))?
        } else {
            result
        };
        Ok(result)
    }
}
fn validate(source: &Tensor, operation: &'static str) -> Result<()> {
    source.storage().require_dense(operation)?;
    if crate::autograd::recording() && source.requires_grad() {
        family::check_same_dtype(source, operation)?;
    }
    crate::capture::reject("image-column capture is not implemented")?;
    Ok(())
}

async fn gradients(source: &Tensor, grad: &Tensor, kind: Kind) -> Result<Tensor> {
    // Extraction and unnormalized overlap folding are transposes, not inverses.
    // Reuse their exact checked kernels, including virtual padding and empty work.
    match kind {
        Kind::Unfold1(c) => grad.col2im1d(source.layout().dim(2), c).await,
        Kind::Unfold2(c) => grad.col2im2d([source.layout().dim(2), source.layout().dim(3)], c).await,
        Kind::Fold1(c) => grad.im2col1d(c).await,
        Kind::Fold2(c) => grad.im2col2d(c).await,
    }
}
impl crate::operation::record::SingleRule<1> for Kind {
    fn key(&self) -> &'static str {
        match self {
            Self::Unfold1(_) => "im2col1d",
            Self::Unfold2(_) => "im2col2d",
            Self::Fold1(_) => "col2im1d",
            Self::Fold2(_) => "col2im2d",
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
        let Some(value) = tangent else {
            return Ok(None);
        };
        Ok(Some(match *self {
            Self::Unfold1(c) => value.im2col1d(c).await,
            Self::Unfold2(c) => value.im2col2d(c).await,
            Self::Fold1(c) => value.col2im1d(output.layout().dim(2), c).await,
            Self::Fold2(c) => {
                value
                    .col2im2d([output.layout().dim(2), output.layout().dim(3)], c)
                    .await
            }
        }?))
    }
    async fn backward(
        &self,
        [input]: &[Tensor; 1],
        _: &Tensor,
        grad: &Tensor,
        sink: &mut crate::operation::GradientSink<'_>,
    ) -> Result<()> {
        if crate::autograd::recording() {
            family::check_same_dtype(grad, self.key())?;
        }
        sink.contribute(
            0,
            crate::operation::Contribution::Value(gradients(input, grad, *self).await?),
        )
        .await
    }
}
fn record(output: Tensor, input: &Tensor, kind: Kind) -> Result<Tensor> {
    use crate::operation::record::SingleRule;
    let gradient = family::float_gradient(output.dtype(), kind.key())?;
    crate::operation::record::record_single(output, [input.clone()], kind, gradient)
}
fn execute(source: &Tensor, p: PreparedColumns, fold: bool, operation: &'static str) -> Result<Tensor> {
    macro_rules! types {($($variant:ident=>$ty:ty),+) => {match source.dtype() {
        $(DType::$variant=>typed::<$ty>(source,p,fold,operation),)+
        dtype=>Err(TensorError::UnsupportedOperation {operation,dtype}.into()),
    }};}
    types!(F32=>f32,F64=>f64,F16=>crate::F16,BF16=>crate::BF16,U8=>u8,U16=>u16,U32=>u32,I64=>i64)
}
fn typed<T: TensorElement + ColumnValue>(
    source: &Tensor,
    p: PreparedColumns,
    fold: bool,
    operation: &'static str,
) -> Result<Tensor>
where
    ColumnsArgs<T>: clumsy_compute::Entry<Fold> + clumsy_compute::Entry<Unfold>,
{
    let bytes = family::output_bytes(p.output_layout().numel(), size_of::<T>())?;
    let kernel = if fold {
        <ColumnsArgs<T> as clumsy_compute::Entry<Fold>>::KERNEL
    } else {
        <ColumnsArgs<T> as clumsy_compute::Entry<Unfold>>::KERNEL
    };
    let allocation = crate::execution::conv::launch(&[source], bytes, kernel, operation, |a, out| {
        p.bind(a[0] as *const T, out as *mut T)
    })?;
    Tensor::from_storage(
        // SAFETY: execution::conv::launch returns a fresh allocation sized to the prepared output; both the
        // unfold and fold entries write all len = output numel elements (+0 for padding or empty images)
        // inline on CPU or enqueued on the source owner's stream.
        unsafe { Storage::initialized(T::DTYPE, allocation) },
        p.into_output_layout(),
        0,
    )
}
