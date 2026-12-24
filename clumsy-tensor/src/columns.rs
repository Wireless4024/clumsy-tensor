//! Canonical `[batch, channel*taps, windows]` patch extraction and overlap sums.
use crate::execution::family;
use crate::operation::record::SingleRule;
use crate::{
    DType,
    DynLayout,
    Patch1dConfig,
    Patch2dConfig,
    Result,
    Storage,
    Tensor,
    TensorElement,
    TensorError,
};
use clumsy_compute::Entry;
use clumsy_kernels::conv::{
    PreparedColumns,
    columns::{
        ColumnsArgs,
        Fold,
        Unfold,
    },
};
#[derive(Clone, Copy, Debug)]
enum Kind {
    Unfold1(Patch1dConfig),
    Unfold2(Patch2dConfig),
    Fold1(usize, Patch1dConfig),
    Fold2([usize; 2], Patch2dConfig),
}
/// NCL input to `[N,C*kernel,windows]` columns. Padding is virtual zero; strides
/// and origins are read directly. F32/F64 gradients; no capture or encoded input.
pub async fn unfold1d(source: &Tensor, config: Patch1dConfig) -> Result<Tensor> {
    Kind::Unfold1(config).apply(source).await
}

/// NCHW input to `[N,C*KH*KW,GH*GW]` columns, with channel, kernel-row and
/// kernel-column in that order on the middle axis. Fresh, dense output.
pub async fn unfold2d(source: &Tensor, config: Patch2dConfig) -> Result<Tensor> {
    Kind::Unfold2(config).apply(source).await
}

/// Fold canonical columns into NCL, summing overlaps without normalization.
/// The explicit output length must match the columns' checked window count.
pub async fn fold1d(source: &Tensor, length: usize, config: Patch1dConfig) -> Result<Tensor> {
    Kind::Fold1(length, config).apply(source).await
}

/// Fold canonical columns into NCHW using explicit output `[height,width]`.
/// F16/BF16 accumulate in F32; integers wrap. Each output gathers its own
/// contributions in kernel-row/column order without scatter atomics.
pub async fn fold2d(source: &Tensor, size: [usize; 2], config: Patch2dConfig) -> Result<Tensor> {
    Kind::Fold2(size, config).apply(source).await
}

impl Kind {
    fn prepare(self, source: &DynLayout) -> Result<PreparedColumns> {
        Ok(match self {
            Self::Unfold1(c) => PreparedColumns::unfold1d(source, c)?,
            Self::Unfold2(c) => PreparedColumns::unfold2d(source, c)?,
            Self::Fold1(length, c) => PreparedColumns::fold1d(source, length, c)?,
            Self::Fold2(size, c) => PreparedColumns::fold2d(source, size, c)?,
        })
    }

    // Extraction and unnormalized overlap folding are transposes, not inverses.
    fn transpose(self, input: &DynLayout) -> Self {
        match self {
            Self::Unfold1(c) => Self::Fold1(input.dim(2), c),
            Self::Unfold2(c) => Self::Fold2([input.dim(2), input.dim(3)], c),
            Self::Fold1(_, c) => Self::Unfold1(c),
            Self::Fold2(_, c) => Self::Unfold2(c),
        }
    }

    fn apply(self, source: &Tensor) -> impl Future<Output = Result<Tensor>> {
        crate::execution::on_owner([source], move |[input]: [Tensor; 1]| self.on_owner(input))
    }

    async fn on_owner(self, source: Tensor) -> Result<Tensor> {
        let operation = self.key();
        source.storage().require_dense(operation)?;
        let tracked = crate::autograd::recording() && source.requires_grad();
        if tracked {
            family::check_same_dtype(&source, operation)?;
        }
        crate::capture::reject("image-column capture is not implemented")?;
        let prepared = self.prepare(source.layout())?;
        macro_rules! types {($($variant:ident=>$ty:ty),+) => {match source.dtype() {
            $(DType::$variant => self.typed::<$ty>(&source, prepared, tracked).await?,)+
            dtype => return Err(TensorError::UnsupportedOperation { operation, dtype }.into()),
        }};}
        let output = types!(F32=>f32,F64=>f64,F16=>crate::F16,BF16=>crate::BF16,U8=>u8,U16=>u16,U32=>u32,I64=>i64);
        if tracked {
            let gradient = family::float_gradient(output.dtype(), operation)?;
            crate::operation::record::record_single(output, [source], self, gradient)
        } else {
            Ok(output)
        }
    }

    async fn typed<T: TensorElement>(self, source: &Tensor, p: PreparedColumns, _tracked: bool) -> Result<Tensor>
    where
        ColumnsArgs<T>: Entry<Fold> + Entry<Unfold>,
    {
        let fold = <ColumnsArgs<T> as Entry<Fold>>::KERNEL;
        let unfold = <ColumnsArgs<T> as Entry<Unfold>>::KERNEL;
        let (kernel, _adjoint) = match self {
            Self::Fold1(..) | Self::Fold2(..) => (fold, unfold),
            Self::Unfold1(_) | Self::Unfold2(_) => (unfold, fold),
        };
        #[cfg(feature = "dynamic")]
        if let crate::DeviceRef::Dynamic(device) = source.device() {
            let reverse = _tracked && source.numel() != 0;
            if reverse || !p.output_layout().is_empty() {
                // Packet fields are checked separately. Bound both projections
                // and the flattened column indices, even on broadcast views.
                let a = p.bind::<T>(core::ptr::null(), core::ptr::null_mut());
                let max = u64::from(u32::MAX);
                if a.channels * a.kernel[0] * a.kernel[1] > max
                    || a.grid[0] * a.grid[1] > max
                    || (0..2).any(|i| {
                        let last_tap = (a.kernel[i] - 1) * a.dilation[i];
                        a.grid[i].saturating_sub(1) * a.stride[i] + last_tap > max
                            || a.image_size[i].saturating_sub(1) + a.padding_before[i] > max
                    })
                {
                    return Err(crate::execution::dynamic::unsupported(device, "column coordinates"));
                }
            }
            if reverse {
                let plan = self.transpose(source.layout()).prepare(p.output_layout())?;
                crate::execution::dynamic::planned_kernel::<T, _>(
                    device,
                    &clumsy_kernels::CONV,
                    _adjoint,
                    plan.bind(core::ptr::null(), core::ptr::null_mut()),
                    &[0, 1],
                    source.numel(),
                )?;
            }
        }
        // SAFETY: the checked patch geometry bounds every source read. Both
        // maps write the full output, including virtual padding and zero sums.
        let allocation = unsafe {
            family::launch_dense::<T, _>(
                family::Family::Conv,
                source,
                p.output_layout(),
                &[],
                kernel,
                self.key(),
                |input, output, _| p.bind(input, output),
            )
            .await?
        };
        // SAFETY: the fresh result was fully initialized by the selected map.
        Tensor::from_storage(
            unsafe { Storage::initialized(T::DTYPE, allocation) },
            p.into_output_layout(),
            0,
        )
    }
}

impl SingleRule<1> for Kind {
    fn key(&self) -> &'static str {
        match self {
            Self::Unfold1(_) => "im2col1d",
            Self::Unfold2(_) => "im2col2d",
            Self::Fold1(..) => "col2im1d",
            Self::Fold2(..) => "col2im2d",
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
    async fn tangent(&self, _: &[Tensor; 1], _: &Tensor, [tangent]: &[Option<&Tensor>; 1]) -> Result<Option<Tensor>> {
        let Some(value) = tangent else {
            return Ok(None);
        };
        Ok(Some(self.apply(value).await?))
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
            crate::operation::Contribution::Value(self.transpose(input.layout()).apply(grad).await?),
        )
        .await
    }
}
