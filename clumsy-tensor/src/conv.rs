//! Checked convolution; numerical forward and adjoint work belongs to the conv family.
use crate::ConvTranspose2dConfig;
use crate::execution::family;
use crate::{
    Conv1dConfig,
    Conv2dConfig,
    ConvTranspose1dConfig,
    DType,
    Result,
    Storage,
    Tensor,
    TensorElement,
    TensorError,
};
use clumsy_kernels::conv::{
    PreparedConv1d,
    PreparedConv2d,
    PreparedConvTranspose1d,
    arguments::{
        Conv1dArgs,
        Conv2dArgs,
        ConvTranspose1dArgs,
    },
};
use clumsy_kernels::conv::{
    PreparedConvTranspose2d,
    arguments::ConvTranspose2dArgs,
};
mod backward;
use backward::Kind;

impl Tensor {
    /// Transposed NCHW cross-correlation with IOHW weights. Padding crops
    /// `[[top,bottom],[left,right]]`; output padding extends bottom/right.
    /// Spatial stride/dilation/output-padding are independent. F32/F64 graph VJP/JVP,
    /// direct strided reads, no scatter atomics, zero insertion or scratch.
    pub async fn conv_transpose2d(&self, weight: &Self, config: ConvTranspose2dConfig) -> Result<Self> {
        let attempt = self.conv_transpose2d_on_owner(weight, config).await;
        crate::execution::or_last_resort(self, attempt, [self, weight], async |[input, weight]| {
            Box::pin(input.conv_transpose2d(&weight, config)).await
        })
        .await
    }
    async fn conv_transpose2d_on_owner(&self, weight: &Self, config: ConvTranspose2dConfig) -> Result<Self> {
        for input in [self, weight] {
            input.storage().require_dense("conv_transpose2d")?;
        }
        if self.dtype() != weight.dtype() {
            return Err(TensorError::DType {
                expected: self.dtype(),
                actual: weight.dtype(),
            }
            .into());
        }
        let tracked = backward::tracked(self, weight)?;
        crate::capture::reject("convolution capture is not implemented")?;
        let prepared = PreparedConvTranspose2d::new(self.layout(), weight.layout(), config)?;
        macro_rules! types {($($variant:ident=>$ty:ty),+) => {match self.dtype() {
            $(DType::$variant=>{
                let bytes=family::output_bytes(prepared.output_layout().numel(),size_of::<$ty>())?;
                let moved=family::prepare(family::Family::Conv,self,&[self,weight],bytes,<ConvTranspose2dArgs<$ty> as clumsy_compute::Entry>::KERNEL,"conv_transpose2d").await?;
                let (source,weight)=moved.as_ref().map_or((self,weight),|inputs|(&inputs[0],&inputs[1]));
                let result=typed_transpose2d::<$ty>(source,weight,prepared)?;
                let result=if tracked {backward::record(result,source,weight,Kind::Transposed2(config))?} else {result};
                Ok::<_,crate::Error>(result)
            },)+
            dtype=>Err(TensorError::UnsupportedOperation {operation:"conv_transpose2d",dtype}.into()),
        }};}
        let result = types!(F32=>f32,F64=>f64,F16=>crate::F16,BF16=>crate::BF16,U8=>u8,U16=>u16,U32=>u32,I64=>i64)?;
        Ok(result)
    }
    /// Direct NCL/OIK cross-correlation on the input owner. Supports groups,
    /// stride/dilation and explicit or causal zero padding; no kernel reversal.
    /// Input and weights share dtype, may be strided, and remain unchanged.
    /// A fresh dense output retains the input dtype. F16/BF16 accumulate in F32,
    /// F32/F64 in their own type, and integers wrap. No valid window gives an
    /// empty output; empty contractions initialize nonempty outputs to +0.
    /// Matching F32/F64 graph VJP/JVP; mixed owners require auto-transfer permission.
    /// Execution follows the input owner; no encoded tensors or capture.
    pub async fn conv1d(&self, weight: &Self, config: Conv1dConfig) -> Result<Self> {
        let attempt = self.conv1d_on_owner(weight, config).await;
        crate::execution::or_last_resort(self, attempt, [self, weight], async |[input, weight]| {
            Box::pin(input.conv1d(&weight, config)).await
        })
        .await
    }
    async fn conv1d_on_owner(&self, weight: &Self, config: Conv1dConfig) -> Result<Self> {
        for input in [self, weight] {
            input.storage().require_dense("conv1d")?;
        }
        if self.dtype() != weight.dtype() {
            return Err(TensorError::DType {
                expected: self.dtype(),
                actual: weight.dtype(),
            }
            .into());
        }
        let tracked = backward::tracked(self, weight)?;
        crate::capture::reject("convolution capture is not implemented")?;
        let prepared = PreparedConv1d::new(self.layout(), weight.layout(), config)?;
        macro_rules! types {($($variant:ident=>$ty:ty),+) => {match self.dtype() {
            $(DType::$variant=>{
                let bytes=family::output_bytes(prepared.output_layout().numel(),size_of::<$ty>())?;
                let moved=family::prepare(family::Family::Conv,self,&[self,weight],bytes,<Conv1dArgs<$ty> as clumsy_compute::Entry>::KERNEL,"conv1d").await?;
                let (source,weight)=moved.as_ref().map_or((self,weight),|inputs|(&inputs[0],&inputs[1]));
                let result=typed::<$ty>(source,weight,prepared)?;
                let result=if tracked {backward::record(result,source,weight,Kind::Ordinary1(config))?} else {result};
                Ok::<_,crate::Error>(result)
            },)+
            dtype=>Err(TensorError::UnsupportedOperation {operation:"conv1d",dtype}.into()),
        }};}
        let result = types!(F32=>f32,F64=>f64,F16=>crate::F16,BF16=>crate::BF16,U8=>u8,U16=>u16,U32=>u32,I64=>i64)?;
        Ok(result)
    }
    /// Direct NCHW/OIHW cross-correlation, without reversing kernel taps.
    /// Per-axis strides/dilations and `[[top,bottom],[left,right]]` zero padding;
    /// groups and all extents are checked before output allocation. Arbitrary
    /// supported input strides/origins are read directly. Dot order is kernel
    /// height, kernel width, input channel; arithmetic and empty-work rules match
    /// conv1d. Matching F32/F64 graph VJP/JVP. Mixed CPU/CUDA/HIP weights require
    /// auto-transfer permission and execute on the input owner.
    pub async fn conv2d(&self, weight: &Self, config: Conv2dConfig) -> Result<Self> {
        let attempt = self.conv2d_on_owner(weight, config).await;
        crate::execution::or_last_resort(self, attempt, [self, weight], async |[input, weight]| {
            Box::pin(input.conv2d(&weight, config)).await
        })
        .await
    }
    async fn conv2d_on_owner(&self, weight: &Self, config: Conv2dConfig) -> Result<Self> {
        for input in [self, weight] {
            input.storage().require_dense("conv2d")?;
        }
        if self.dtype() != weight.dtype() {
            return Err(TensorError::DType {
                expected: self.dtype(),
                actual: weight.dtype(),
            }
            .into());
        }
        let tracked = backward::tracked(self, weight)?;
        crate::capture::reject("convolution capture is not implemented")?;
        let prepared = PreparedConv2d::new(self.layout(), weight.layout(), config)?;
        macro_rules! types {($($variant:ident=>$ty:ty),+) => {match self.dtype() {
            $(DType::$variant=>{
                let bytes=family::output_bytes(prepared.output_layout().numel(),size_of::<$ty>())?;
                let moved=family::prepare(family::Family::Conv,self,&[self,weight],bytes,<Conv2dArgs<$ty> as clumsy_compute::Entry>::KERNEL,"conv2d").await?;
                let (source,weight)=moved.as_ref().map_or((self,weight),|inputs|(&inputs[0],&inputs[1]));
                let result=typed2d::<$ty>(source,weight,prepared)?;
                let result=if tracked {backward::record(result,source,weight,Kind::Ordinary2(config))?} else {result};
                Ok::<_,crate::Error>(result)
            },)+
            dtype=>Err(TensorError::UnsupportedOperation {operation:"conv2d",dtype}.into()),
        }};}
        let result = types!(F32=>f32,F64=>f64,F16=>crate::F16,BF16=>crate::BF16,U8=>u8,U16=>u16,U32=>u32,I64=>i64)?;
        Ok(result)
    }
    /// Transposed NCL cross-correlation with IOK weights: the first weight axis
    /// is input channels, the second output channels per group. Padding crops
    /// `[left,right]`; output_padding selects a longer right boundary rather
    /// than forcing extra values to zero. Empty spatial input or full cropping
    /// yields zero length. Dot order and arithmetic follow conv1d; input and
    /// weight strides/origins are read directly; matching F32/F64 graph VJP/JVP.
    pub async fn conv_transpose1d(&self, weight: &Self, config: ConvTranspose1dConfig) -> Result<Self> {
        let attempt = self.conv_transpose1d_on_owner(weight, config).await;
        crate::execution::or_last_resort(self, attempt, [self, weight], async |[input, weight]| {
            Box::pin(input.conv_transpose1d(&weight, config)).await
        })
        .await
    }
    async fn conv_transpose1d_on_owner(&self, weight: &Self, config: ConvTranspose1dConfig) -> Result<Self> {
        for input in [self, weight] {
            input.storage().require_dense("conv_transpose1d")?;
        }
        if self.dtype() != weight.dtype() {
            return Err(TensorError::DType {
                expected: self.dtype(),
                actual: weight.dtype(),
            }
            .into());
        }
        let tracked = backward::tracked(self, weight)?;
        crate::capture::reject("convolution capture is not implemented")?;
        let prepared = PreparedConvTranspose1d::new(self.layout(), weight.layout(), config)?;
        macro_rules! types {($($variant:ident=>$ty:ty),+) => {match self.dtype() {
            $(DType::$variant=>{
                let bytes=family::output_bytes(prepared.output_layout().numel(),size_of::<$ty>())?;
                let moved=family::prepare(family::Family::Conv,self,&[self,weight],bytes,<ConvTranspose1dArgs<$ty> as clumsy_compute::Entry>::KERNEL,"conv_transpose1d").await?;
                let (source,weight)=moved.as_ref().map_or((self,weight),|inputs|(&inputs[0],&inputs[1]));
                let result=typed_transpose1d::<$ty>(source,weight,prepared)?;
                let result=if tracked {backward::record(result,source,weight,Kind::Transposed1(config))?} else {result};
                Ok::<_,crate::Error>(result)
            },)+
            dtype=>Err(TensorError::UnsupportedOperation {operation:"conv_transpose1d",dtype}.into()),
        }};}
        let result = types!(F32=>f32,F64=>f64,F16=>crate::F16,BF16=>crate::BF16,U8=>u8,U16=>u16,U32=>u32,I64=>i64)?;
        Ok(result)
    }
}
fn typed<T: TensorElement + clumsy_kernels::conv::arguments::ConvValue>(
    source: &Tensor,
    weight: &Tensor,
    prepared: PreparedConv1d,
) -> Result<Tensor>
where
    Conv1dArgs<T>: clumsy_compute::Entry,
{
    let bytes = family::output_bytes(prepared.output_layout().numel(), size_of::<T>())?;
    let allocation = crate::execution::conv::launch(
        &[source, weight],
        bytes,
        <Conv1dArgs<T> as clumsy_compute::Entry>::KERNEL,
        "conv1d",
        |p, out| prepared.bind(p[0] as *const T, p[1] as *const T, out as *mut T),
    )?;
    Tensor::from_storage(
        // SAFETY: execution::conv::launch returns a fresh allocation sized to the prepared output; the conv1d entry
        // writes all len = output numel elements (+0 for empty contractions) inline on CPU or enqueued on the
        // input owner's stream.
        unsafe { Storage::initialized(T::DTYPE, allocation) },
        prepared.into_output_layout(),
        0,
    )
}
fn typed2d<T: TensorElement + clumsy_kernels::conv::arguments::ConvValue>(
    source: &Tensor,
    weight: &Tensor,
    prepared: PreparedConv2d,
) -> Result<Tensor>
where
    Conv2dArgs<T>: clumsy_compute::Entry,
{
    let bytes = family::output_bytes(prepared.output_layout().numel(), size_of::<T>())?;
    let allocation = crate::execution::conv::launch(
        &[source, weight],
        bytes,
        <Conv2dArgs<T> as clumsy_compute::Entry>::KERNEL,
        "conv2d",
        |p, out| prepared.bind(p[0] as *const T, p[1] as *const T, out as *mut T),
    )?;
    Tensor::from_storage(
        // SAFETY: execution::conv::launch returns a fresh allocation sized to the prepared output; the conv2d entry
        // writes all len = output numel elements (+0 for empty contractions) inline on CPU or enqueued on the
        // input owner's stream.
        unsafe { Storage::initialized(T::DTYPE, allocation) },
        prepared.into_output_layout(),
        0,
    )
}
fn typed_transpose1d<T: TensorElement + clumsy_kernels::conv::arguments::ConvValue>(
    source: &Tensor,
    weight: &Tensor,
    prepared: PreparedConvTranspose1d,
) -> Result<Tensor>
where
    ConvTranspose1dArgs<T>: clumsy_compute::Entry,
{
    let bytes = family::output_bytes(prepared.output_layout().numel(), size_of::<T>())?;
    let allocation = crate::execution::conv::launch(
        &[source, weight],
        bytes,
        <ConvTranspose1dArgs<T> as clumsy_compute::Entry>::KERNEL,
        "conv_transpose1d",
        |p, out| prepared.bind(p[0] as *const T, p[1] as *const T, out as *mut T),
    )?;
    Tensor::from_storage(
        // SAFETY: execution::conv::launch returns a fresh allocation sized to the prepared output; the transposed
        // conv1d entry writes all len = output numel elements (+0 for empty contractions) inline on CPU or
        // enqueued on the input owner's stream.
        unsafe { Storage::initialized(T::DTYPE, allocation) },
        prepared.into_output_layout(),
        0,
    )
}
fn typed_transpose2d<T: TensorElement + clumsy_kernels::conv::arguments::ConvValue>(
    source: &Tensor,
    weight: &Tensor,
    prepared: PreparedConvTranspose2d,
) -> Result<Tensor>
where
    ConvTranspose2dArgs<T>: clumsy_compute::Entry,
{
    let bytes = family::output_bytes(prepared.output_layout().numel(), size_of::<T>())?;
    let allocation = crate::execution::conv::launch(
        &[source, weight],
        bytes,
        <ConvTranspose2dArgs<T> as clumsy_compute::Entry>::KERNEL,
        "conv_transpose2d",
        |p, out| prepared.bind(p[0] as *const T, p[1] as *const T, out as *mut T),
    )?;
    Tensor::from_storage(
        // SAFETY: execution::conv::launch returns a fresh allocation sized to the prepared output; the transposed
        // conv2d entry writes all len = output numel elements (+0 for empty contractions) inline on CPU or
        // enqueued on the input owner's stream.
        unsafe { Storage::initialized(T::DTYPE, allocation) },
        prepared.into_output_layout(),
        0,
    )
}
