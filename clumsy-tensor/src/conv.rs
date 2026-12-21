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

/// Convolution and max pooling share the same narrow first-order boundary.
pub(crate) fn narrow_gradient(
    inputs: &[&Tensor],
    operation: &'static str,
) -> Result<&'static crate::spec::GradientServices> {
    if inputs[0].dtype() == DType::BF16 {
        return family::bf16_gradient(inputs, operation);
    }
    for input in inputs {
        if let Some(node) = input.backprop()
            && node.gradient.dtype != DType::F32
        {
            return Err(TensorError::UnsupportedGradient {
                operation,
                expected: DType::F32,
                actual: node.gradient.dtype,
            }
            .into());
        }
    }
    Ok(crate::spec::services::<f32>())
}

/// Transposed NCHW cross-correlation with IOHW weights. Padding crops
/// `[[top,bottom],[left,right]]`; output padding extends bottom/right.
/// Spatial stride/dilation/output-padding are independent. F32/F64 graph VJP/JVP,
/// direct strided reads, no scatter atomics, zero insertion or scratch.
/// F16 and BF16 support first-order gradients only, as in [`conv1d`].
pub async fn conv_transpose2d(source: &Tensor, weight: &Tensor, config: ConvTranspose2dConfig) -> Result<Tensor> {
    let attempt = conv_transpose2d_on_owner(source, weight, config).await;
    crate::execution::or_last_resort(source, attempt, [source, weight], async |[input, weight]| {
        conv_transpose2d_on_owner(&input, &weight, config).await
    })
    .await
}

async fn conv_transpose2d_on_owner(source: &Tensor, weight: &Tensor, config: ConvTranspose2dConfig) -> Result<Tensor> {
    for input in [source, weight] {
        input.storage().require_dense("conv_transpose2d")?;
    }
    if source.dtype() != weight.dtype() {
        return Err(TensorError::DType {
            expected: source.dtype(),
            actual: weight.dtype(),
        }
        .into());
    }
    let tracked = backward::tracked(source, weight)?;
    crate::capture::reject("convolution capture is not implemented")?;
    let prepared = PreparedConvTranspose2d::new(source.layout(), weight.layout(), config)?;
    macro_rules! types {($($variant:ident=>$ty:ty),+) => {match source.dtype() {
        $(DType::$variant=>{
            let bytes=family::output_bytes(prepared.output_layout().numel(),size_of::<$ty>())?;
            let moved=family::prepare(family::Family::Conv,source,&[source,weight],bytes,<ConvTranspose2dArgs<$ty> as clumsy_compute::Entry>::KERNEL,"conv_transpose2d").await?;
            let (source,weight)=moved.as_ref().map_or((source,weight),|inputs|(&inputs[0],&inputs[1]));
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
/// First-order F16 gradients require F32 cotangents; BF16 accepts BF16 or F32.
/// Execution follows the input owner; no encoded tensors or capture.
/// Dynamic providers can run untracked BF16 with both operands on that owner
/// and a padded input length and packet geometry that fit 32 bits.
pub async fn conv1d(source: &Tensor, weight: &Tensor, config: Conv1dConfig) -> Result<Tensor> {
    let attempt = conv1d_on_owner(source, weight, config).await;
    crate::execution::or_last_resort(source, attempt, [source, weight], async |[input, weight]| {
        conv1d_on_owner(&input, &weight, config).await
    })
    .await
}

async fn conv1d_on_owner(source: &Tensor, weight: &Tensor, config: Conv1dConfig) -> Result<Tensor> {
    for input in [source, weight] {
        input.storage().require_dense("conv1d")?;
    }
    if source.dtype() != weight.dtype() {
        return Err(TensorError::DType {
            expected: source.dtype(),
            actual: weight.dtype(),
        }
        .into());
    }
    let tracked = backward::tracked(source, weight)?;
    crate::capture::reject("convolution capture is not implemented")?;
    let prepared = PreparedConv1d::new(source.layout(), weight.layout(), config)?;
    #[cfg(feature = "dynamic")]
    if let crate::DeviceRef::Dynamic(device) = source.device()
        && source.dtype() == DType::BF16
        && !tracked
        && source.device().same_device(&weight.device())
    {
        use crate::BF16;
        use crate::operation::kernel::Kernel;
        // The shader decodes individual fields as u32, but the sum of the
        // stride and dilation products must fit too. Preparation checked the
        // padded length in host usize and bounded the last tap by it.
        let [left, right] = prepared.padding();
        if source.layout().dim(2) + left + right > u32::MAX as usize {
            return Err(crate::execution::dynamic::unsupported(device, "conv1d padded length"));
        }
        let owner = source.device().to_owned();
        let entry = <Conv1dArgs<BF16> as clumsy_compute::Entry>::KERNEL;
        let kernel = Kernel::new(&owner, &clumsy_kernels::CONV, &entry);
        let output = crate::ValueSpec {
            layout: prepared.output_layout().clone(),
            offset: 0,
            format: crate::StorageFormat::Dense(DType::BF16),
            dtype: DType::BF16,
            owner: owner.clone(),
        };
        // SAFETY: PreparedConv1d validated both strided operands. Binding
        // applies their logical origins and the entry writes every NCL value.
        let [result] = unsafe {
            kernel
                .allocate(&[source, weight], [output], &[], &(), |i, o, _| {
                    Ok(prepared.bind(i[0].dense::<BF16>()?, i[1].dense::<BF16>()?, o[0].dense::<BF16>()?))
                })
                .await?
        };
        return Ok(result);
    }
    macro_rules! types {($($variant:ident=>$ty:ty),+) => {match source.dtype() {
        $(DType::$variant=>{
            let bytes=family::output_bytes(prepared.output_layout().numel(),size_of::<$ty>())?;
            let moved=family::prepare(family::Family::Conv,source,&[source,weight],bytes,<Conv1dArgs<$ty> as clumsy_compute::Entry>::KERNEL,"conv1d").await?;
            let (source,weight)=moved.as_ref().map_or((source,weight),|inputs|(&inputs[0],&inputs[1]));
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
/// height, kernel width, input channel. Arithmetic, empty work and gradient
/// support match [`conv1d`]. Mixed CPU/CUDA/HIP weights require auto-transfer
/// permission and execute on the input owner.
pub async fn conv2d(source: &Tensor, weight: &Tensor, config: Conv2dConfig) -> Result<Tensor> {
    let attempt = conv2d_on_owner(source, weight, config).await;
    crate::execution::or_last_resort(source, attempt, [source, weight], async |[input, weight]| {
        conv2d_on_owner(&input, &weight, config).await
    })
    .await
}

async fn conv2d_on_owner(source: &Tensor, weight: &Tensor, config: Conv2dConfig) -> Result<Tensor> {
    for input in [source, weight] {
        input.storage().require_dense("conv2d")?;
    }
    if source.dtype() != weight.dtype() {
        return Err(TensorError::DType {
            expected: source.dtype(),
            actual: weight.dtype(),
        }
        .into());
    }
    let tracked = backward::tracked(source, weight)?;
    crate::capture::reject("convolution capture is not implemented")?;
    let prepared = PreparedConv2d::new(source.layout(), weight.layout(), config)?;
    macro_rules! types {($($variant:ident=>$ty:ty),+) => {match source.dtype() {
        $(DType::$variant=>{
            let bytes=family::output_bytes(prepared.output_layout().numel(),size_of::<$ty>())?;
            let moved=family::prepare(family::Family::Conv,source,&[source,weight],bytes,<Conv2dArgs<$ty> as clumsy_compute::Entry>::KERNEL,"conv2d").await?;
            let (source,weight)=moved.as_ref().map_or((source,weight),|inputs|(&inputs[0],&inputs[1]));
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
/// yields zero length. Dot order, arithmetic and gradient support match
/// [`conv1d`]. Input and weight strides/origins are read directly.
pub async fn conv_transpose1d(source: &Tensor, weight: &Tensor, config: ConvTranspose1dConfig) -> Result<Tensor> {
    let attempt = conv_transpose1d_on_owner(source, weight, config).await;
    crate::execution::or_last_resort(source, attempt, [source, weight], async |[input, weight]| {
        conv_transpose1d_on_owner(&input, &weight, config).await
    })
    .await
}

async fn conv_transpose1d_on_owner(source: &Tensor, weight: &Tensor, config: ConvTranspose1dConfig) -> Result<Tensor> {
    for input in [source, weight] {
        input.storage().require_dense("conv_transpose1d")?;
    }
    if source.dtype() != weight.dtype() {
        return Err(TensorError::DType {
            expected: source.dtype(),
            actual: weight.dtype(),
        }
        .into());
    }
    let tracked = backward::tracked(source, weight)?;
    crate::capture::reject("convolution capture is not implemented")?;
    let prepared = PreparedConvTranspose1d::new(source.layout(), weight.layout(), config)?;
    macro_rules! types {($($variant:ident=>$ty:ty),+) => {match source.dtype() {
        $(DType::$variant=>{
            let bytes=family::output_bytes(prepared.output_layout().numel(),size_of::<$ty>())?;
            let moved=family::prepare(family::Family::Conv,source,&[source,weight],bytes,<ConvTranspose1dArgs<$ty> as clumsy_compute::Entry>::KERNEL,"conv_transpose1d").await?;
            let (source,weight)=moved.as_ref().map_or((source,weight),|inputs|(&inputs[0],&inputs[1]));
            let result=typed_transpose1d::<$ty>(source,weight,prepared)?;
            let result=if tracked {backward::record(result,source,weight,Kind::Transposed1(config))?} else {result};
            Ok::<_,crate::Error>(result)
        },)+
        dtype=>Err(TensorError::UnsupportedOperation {operation:"conv_transpose1d",dtype}.into()),
    }};}
    let result = types!(F32=>f32,F64=>f64,F16=>crate::F16,BF16=>crate::BF16,U8=>u8,U16=>u16,U32=>u32,I64=>i64)?;
    Ok(result)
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
