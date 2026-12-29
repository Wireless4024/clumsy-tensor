//! Ownership and launch binding only. Block algorithms remain in compute.
use crate::storage::{
    Allocation,
    CpuAllocation,
};
use crate::{
    DType,
    EncodedBlock,
    QuantizedFormat,
    Result,
    Tensor,
    TensorElement,
    TensorError,
};
use clumsy_compute::encoding::codec::{
    DecodeArgs,
    DecodeAxes,
    DecodeKernel,
    EncodeArgs,
    EncodeKernel,
};
use clumsy_compute::encoding::{
    Block,
    BlockScaledF8E4M3FN,
    ScaledF8E4M3FN,
};
use clumsy_compute::{
    encoding::traversal,
    memory::Global,
};
use clumsy_kernels::data::block_codec::Codecs as Data;
#[cfg(feature = "ggml")]
use clumsy_kernels::ggml::block_codec::Codecs as Ggml;
#[cfg(feature = "dynamic")]
use futures_util::{
    FutureExt,
    future::LocalBoxFuture,
};

#[cfg(feature = "dynamic")]
pub(super) mod shader;

trait CodecFamily {
    #[cfg(any(feature = "cuda", feature = "hip"))]
    const MODULE: &'static clumsy_kernels::Module;
    /// The catalogue module a dynamic device loads the family's entries from.
    #[cfg(feature = "dynamic")]
    const REGISTERED: clumsy_kernels::Module;
}
impl CodecFamily for Data {
    #[cfg(any(feature = "cuda", feature = "hip"))]
    const MODULE: &'static clumsy_kernels::Module = &clumsy_kernels::DATA;
    #[cfg(feature = "dynamic")]
    const REGISTERED: clumsy_kernels::Module = clumsy_kernels::Module::registered("data");
}
#[cfg(feature = "ggml")]
impl CodecFamily for Ggml {
    #[cfg(any(feature = "cuda", feature = "hip"))]
    const MODULE: &'static clumsy_kernels::Module = &clumsy_kernels::GGML;
    #[cfg(feature = "dynamic")]
    const REGISTERED: clumsy_kernels::Module = clumsy_kernels::Module::registered("ggml");
}

macro_rules! dispatch_codec {
    ($format:expr, $mode:ident, $call:ident($($arg:expr),*), $unsupported:expr) => {{
        macro_rules! bind {
            (Fp8, $block:ty) => { $call::<Data, $block>($($arg),*) };
            (Ggml, $block:ty) => {{
                #[cfg(feature = "ggml")]
                { $call::<Ggml, $block>($($arg),*) }
                #[cfg(not(feature = "ggml"))]
                { $unsupported }
            }};
        }
        clumsy_compute::with_quantized_block!($format, $mode, bind, $unsupported)
    }};
}
/// Encode into an already allocated private output. A prepared strategy must
/// initialize the shared header BEFORE invoking this path; the direct strategy
/// has an empty header and incurs no preparation kernel or extra allocation.
pub(super) fn encode_into(source: &Tensor, format: QuantizedFormat, output: &mut Allocation) -> Result<()> {
    dispatch_codec!(
        format,
        direct_encode,
        encode_as(source, output),
        Err(TensorError::UnsupportedOperation {
            operation: "direct quantization format",
            dtype: source.dtype(),
        }
        .into())
    )
}
pub(super) fn dequantize(source: &Tensor, format: QuantizedFormat, dtype: DType) -> Result<Allocation> {
    dispatch_codec!(
        format,
        decode,
        dequantize_as(source, dtype),
        Err(anyhow::anyhow!(
            "no decoder registered for quantized format {:?}",
            format
        ))
    )
}
fn encode_as<F: CodecFamily, B: EncodedBlock>(source: &Tensor, output: &mut Allocation) -> Result<()>
where
    f32: EncodeKernel<B, F>,
    crate::F16: EncodeKernel<B, F>,
    crate::BF16: EncodeKernel<B, F>,
{
    match source.dtype() {
        DType::F32 => encode::<F, f32, B>(source, output),
        DType::F16 => encode::<F, crate::F16, B>(source, output),
        DType::BF16 => encode::<F, crate::BF16, B>(source, output),
        dtype => Err(TensorError::UnsupportedOperation {
            operation: "quantize",
            dtype,
        }
        .into()),
    }
}
/// A decode in flight on a dynamic device.
#[cfg(feature = "dynamic")]
type DynamicDecode<'a> = LocalBoxFuture<'a, Result<Allocation>>;

/// [`dequantize`] on a dynamic device, whose launch is asynchronous: the same
/// entry of the format's family, from the module that device loads.
#[cfg(feature = "dynamic")]
pub(super) fn dequantize_dynamic(source: &Tensor, format: QuantizedFormat, dtype: DType) -> DynamicDecode<'_> {
    dispatch_codec!(
        format,
        decode,
        dequantize_dynamic_as(source, format, dtype),
        async move {
            Err(match source.device() {
                crate::DeviceRef::Dynamic(device) => {
                    crate::execution::dynamic::unsupported(device, crate::execution::dynamic::NO_DECODER)
                }
                _ => anyhow::anyhow!("dynamic decode of a value another device owns"),
            })
        }
        .boxed_local()
    )
}
/// Whether `device` has the entry [`dequantize_dynamic`] launches for this
/// view, asked before the weight moves there.
#[cfg(feature = "dynamic")]
pub(super) fn dequantize_dynamic_offered(
    device: &crate::DynamicDevice,
    source: &Tensor,
    format: QuantizedFormat,
    dtype: DType,
) -> Result<()> {
    dispatch_codec!(
        format,
        decode,
        dequantize_dynamic_offered_as(device, source, format, dtype),
        Err(crate::execution::dynamic::unsupported(
            device,
            crate::execution::dynamic::NO_DECODER
        ))
    )
}
#[cfg(feature = "dynamic")]
fn dequantize_dynamic_offered_as<F: CodecFamily, B: Block>(
    device: &crate::DynamicDevice,
    source: &Tensor,
    format: QuantizedFormat,
    dtype: DType,
) -> Result<()>
where
    f32: DecodeKernel<B, F>,
    crate::F16: DecodeKernel<B, F>,
    crate::BF16: DecodeKernel<B, F>,
{
    match dtype {
        DType::F32 => decode_dynamic_offered::<F, f32, B>(device, source, format),
        DType::F16 => decode_dynamic_offered::<F, crate::F16, B>(device, source, format),
        DType::BF16 => decode_dynamic_offered::<F, crate::BF16, B>(device, source, format),
        dtype => Err(TensorError::UnsupportedOperation {
            operation: "dequantize",
            dtype,
        }
        .into()),
    }
}
#[cfg(feature = "dynamic")]
fn dequantize_dynamic_as<F: CodecFamily + 'static, B: Block + 'static>(
    source: &Tensor,
    format: QuantizedFormat,
    dtype: DType,
) -> DynamicDecode<'_>
where
    f32: DecodeKernel<B, F>,
    crate::F16: DecodeKernel<B, F>,
    crate::BF16: DecodeKernel<B, F>,
{
    match dtype {
        DType::F32 => decode_dynamic::<F, f32, B>(source, format).boxed_local(),
        DType::F16 => decode_dynamic::<F, crate::F16, B>(source, format).boxed_local(),
        DType::BF16 => decode_dynamic::<F, crate::BF16, B>(source, format).boxed_local(),
        dtype => async move {
            Err(TensorError::UnsupportedOperation {
                operation: "dequantize",
                dtype,
            }
            .into())
        }
        .boxed_local(),
    }
}
/// The distance in values from a view's first value to its last, or `None`
/// for an empty view, which reaches no value.
#[cfg(feature = "dynamic")]
fn view_span(layout: &crate::DynLayout) -> Option<usize> {
    (!layout.is_empty()).then(|| {
        layout.dims().zip(layout.strides()).fold(0usize, |span, (dim, stride)| {
            span.saturating_add((dim - 1).saturating_mul(stride))
        })
    })
}
/// Whether a dynamic device's entry can index every value of a view that
/// spans `span` values from `origin`. Its indices are 32 bits wide and stay
/// below 2^31, like the bytes it addresses, so a wider index is refused here
/// and never wraps to another value of the storage.
#[cfg(feature = "dynamic")]
fn addressable(origin: usize, span: Option<usize>) -> bool {
    span.is_none_or(|span| origin.saturating_add(span) <= i32::MAX as usize)
}
/// A decode of a view on a dynamic device: its fresh dense output and the
/// packet fields that do not depend on where the values are bound. A view's
/// axes travel inside the packet, since that device's packet names no table.
#[cfg(feature = "dynamic")]
struct DynamicDecodePlan {
    device: crate::DynamicDevice,
    layout: DecodeAxes,
    span: Option<usize>,
    len: usize,
    destination: crate::ValueSpec,
}
#[cfg(feature = "dynamic")]
impl DynamicDecodePlan {
    fn new<X: TensorElement>(source: &Tensor, device: &crate::DynamicDevice) -> Result<Self> {
        let layout = if source.layout().is_contiguous() {
            DecodeAxes::flat()
        } else {
            inline_axes(source.layout()).ok_or_else(|| {
                crate::execution::dynamic::unsupported(
                    device,
                    "dequantize of a view with more axes or wider strides than a packet holds",
                )
            })?
        };
        let dims: Vec<_> = source.layout().dims().collect();
        Ok(Self {
            device: device.clone(),
            layout,
            span: view_span(source.layout()),
            len: source.numel(),
            destination: crate::ValueSpec {
                layout: crate::DynLayout::contiguous(&dims)?,
                offset: 0,
                format: crate::StorageFormat::Dense(X::DTYPE),
                dtype: X::DTYPE,
                owner: crate::Device::Dynamic(device.clone()),
            },
        })
    }
    /// The packet over the bound source and output.
    fn bind<X: TensorElement, B: Block>(
        &self,
        format: QuantizedFormat,
        source: &crate::operation::kernel::Input<'_>,
        output: &crate::operation::kernel::Output<'_>,
    ) -> Result<DecodeArgs<X, B>> {
        let origin = source.logical_offset();
        if !addressable(origin, self.span) {
            return Err(crate::execution::dynamic::unsupported(
                &self.device,
                "dequantize of a value index of 2^31 or more",
            ));
        }
        Ok(
            DecodeArgs::<X, B>::new(source.encoded_storage(format)?, output.dense::<X>()?, origin, self.len)
                .with_layout(self.layout),
        )
    }
}
/// Whether `device` decodes the view, asked before the weight moves there.
#[cfg(feature = "dynamic")]
fn decode_dynamic_offered<F: CodecFamily, X: TensorElement + DecodeKernel<B, F>, B: Block>(
    device: &crate::DynamicDevice,
    source: &Tensor,
    format: QuantizedFormat,
) -> Result<()> {
    let owner = crate::Device::Dynamic(device.clone());
    let plan = DynamicDecodePlan::new::<X>(source, device)?;
    let entry = X::DECODE;
    crate::operation::kernel::Kernel::new(&owner, &F::REGISTERED, &entry).offered_fresh(
        device,
        &[source],
        core::slice::from_ref(&plan.destination),
        |inputs, outputs, _| plan.bind::<X, B>(format, &inputs[0], &outputs[0]),
    )
}
/// The decode into a fresh allocation on the source's dynamic device.
#[cfg(feature = "dynamic")]
#[allow(clippy::await_holding_refcell_ref)]
async fn decode_dynamic<F: CodecFamily, X: TensorElement + DecodeKernel<B, F>, B: Block>(
    source: &Tensor,
    format: QuantizedFormat,
) -> Result<Allocation> {
    let crate::DeviceRef::Dynamic(device) = source.device() else {
        anyhow::bail!("dynamic decode of a value another device owns");
    };
    let owner = crate::Device::Dynamic(device.clone());
    let plan = DynamicDecodePlan::new::<X>(source, device)?;
    let data = source.storage().read_encoded()?;
    let entry = X::DECODE;
    // SAFETY: `dequantize` dispatched B from this storage's format and the
    // read grant is held here; the packet selects the view's logical values
    // from the start of that storage, and the entry writes each of the fresh
    // output's `numel` values.
    let mut outputs = unsafe {
        crate::operation::kernel::Kernel::new(&owner, &F::REGISTERED, &entry)
            .built_in_fresh(
                device,
                &[source],
                &[&data],
                core::slice::from_ref(&plan.destination),
                |inputs, outputs, _| plan.bind::<X, B>(format, &inputs[0], &outputs[0]),
            )
            .await?
    };
    outputs
        .pop()
        .ok_or_else(|| anyhow::anyhow!("a decode launch returns its one output"))
}
fn dequantize_as<F: CodecFamily, B: Block>(source: &Tensor, dtype: DType) -> Result<Allocation>
where
    f32: DecodeKernel<B, F>,
    crate::F16: DecodeKernel<B, F>,
    crate::BF16: DecodeKernel<B, F>,
{
    match dtype {
        DType::F32 => decode::<F, f32, B>(source),
        DType::F16 => decode::<F, crate::F16, B>(source),
        DType::BF16 => decode::<F, crate::BF16, B>(source),
        dtype => Err(TensorError::UnsupportedOperation {
            operation: "dequantize",
            dtype,
        }
        .into()),
    }
}
fn check_status(status: u32) -> Result<()> {
    match traversal::status_error(clumsy_compute::KernelStatus::from_raw(status)) {
        Some(error) => Err(error.into()),
        None => Ok(()),
    }
}
pub(super) fn encode_fp8_grid(
    source: &Tensor,
    layout: clumsy_compute::encoding::Fp8BlockLayout,
    output: &mut Allocation,
) -> Result<()> {
    match source.dtype() {
        DType::F32 => encode_fp8_grid_as::<f32>(source, layout, output),
        DType::F16 => encode_fp8_grid_as::<crate::F16>(source, layout, output),
        DType::BF16 => encode_fp8_grid_as::<crate::BF16>(source, layout, output),
        _ => anyhow::bail!("unsupported block FP8 source dtype"),
    }
}
fn encode_fp8_grid_as<X: TensorElement + clumsy_kernels::data::block_codec::Fp8BlockEncodeKernel>(
    source: &Tensor,
    layout: clumsy_compute::encoding::Fp8BlockLayout,
    output: &mut Allocation,
) -> Result<()> {
    use clumsy_kernels::data::block_codec::Fp8BlockEncodeArgs;
    anyhow::ensure!(
        source.layout().is_contiguous()
            && source.numel() == layout.values()?
            && output.num_bytes() == layout.byte_len()?,
        "invalid block FP8 encoding extent"
    );
    let groups = layout.scale_count()?;
    if groups == 0 {
        return Ok(());
    }
    let scale_offset = layout.scale_offset()?;
    let data = source.storage().read()?;
    let arguments = |src: *const X, dst: usize, status: *mut u32| Fp8BlockEncodeArgs {
        source: Global::new(src.wrapping_add(source.start_offset())),
        parameters: Global::new(dst as *const clumsy_compute::encoding::Fp8BlockHeader),
        output: Global::new_mut(
            dst.wrapping_add(clumsy_compute::encoding::FP8_GRID_HEADER_BYTES) as *mut BlockScaledF8E4M3FN
        ),
        scales: Global::new_mut(dst.wrapping_add(scale_offset) as *mut f32),
        status: Global::new_mut(status),
        groups: groups as u64,
    };
    #[cfg(any(feature = "cuda", feature = "hip"))]
    macro_rules! native {($a:ident,$b:ident)=>{{
        let device=&$a.device;let stream=device.stream();
        anyhow::ensure!(device.same_device(&$b.device), "block FP8 encoding owner mismatch");
        // SAFETY: `memset_d32` below zeroes the status word before the kernel or any readback uses it; all raw use is
        // enqueued on this `stream`, and the buffer lives until `clone_dtoh` or capture registration.
        let mut status=unsafe {stream.alloc::<u32>(1)?};
        device.context().bind_to_thread()?;
        {
            let (src,_src_guard)=$a.read();let (dst,_dst_guard)=$b.write();
            let (status_ptr,_status_guard)=status.device_ptr_mut(stream)?;
            // SAFETY: `status_ptr` addresses this live, 4-byte-aligned one-word buffer under its guard, with no earlier
            // reader on this stream.
            unsafe {stream.memset_d32(status_ptr,0,1)?;}
            let args=arguments(src as *const X,dst as usize,status_ptr as *mut u32);
            // SAFETY: the checks above fix a contiguous source of `layout.values()` X values and an output of exactly
            // `byte_len` whose header/padding `allocate` enqueued; status is zeroed, `groups` matches the header grid,
            // all addresses are on this device, and guards outlive the enqueue.
            unsafe {device.modules().borrow_mut().launch(&clumsy_kernels::DATA,stream,&X::FP8_BLOCK_ENCODE,&args,&layout)?;}
        }
        if !stream.defer_zero_check(&status,"captured block FP8 quantization rejected invalid values")? {
            check_status(stream.clone_dtoh(&status)?[0])?;
        }
        device.context().check_err()?;Ok(())
    }};}
    match (&*data, output) {
        (Allocation::Cpu(a), Allocation::Cpu(b)) => {
            let mut status = 0u32;
            // SAFETY: the checks above fix a contiguous source of `layout.values()` X values (borrowed by `data`) and
            // an exclusive `byte_len` output whose header/padding `allocate` wrote; `status` is initialized and
            // `groups` matches the header grid.
            unsafe {
                X::FP8_BLOCK_ENCODE.dispatch(arguments(a.as_ptr().cast(), b.as_mut_ptr() as usize, &raw mut status));
            }
            check_status(status)
        }
        #[cfg(feature = "cuda")]
        (Allocation::Cuda(a), Allocation::Cuda(b)) => native!(a, b),
        #[cfg(feature = "hip")]
        (Allocation::Hip(a), Allocation::Hip(b)) => native!(a, b),
        #[cfg(any(feature = "cuda", feature = "hip", feature = "dynamic"))]
        _ => Err(TensorError::UnsupportedBackend {
            operation: "block FP8 encoding",
        }
        .into()),
    }
}
fn encode<F: CodecFamily, X: TensorElement + EncodeKernel<B, F>, B: EncodedBlock>(
    source: &Tensor,
    output: &mut Allocation,
) -> Result<()> {
    let header = B::FORMAT.header_bytes();
    let bytes = output.num_bytes();
    let block_size = size_of::<B>();
    if bytes < header || !(bytes - header).is_multiple_of(block_size) {
        return Err(TensorError::StorageBounds.into());
    }
    let blocks = ((bytes - header) / block_size) as u64;
    if blocks == 0 {
        return Ok(());
    }
    let data = source.storage().read()?;
    #[cfg(any(feature = "cuda", feature = "hip"))]
    macro_rules! native {($a:ident,$b:ident)=>{{
        let device=&$a.device;let stream=device.stream();
        if !$a.device.same_device(&$b.device) {return Err(TensorError::BackendMismatch.into());}
        // SAFETY: `memset_d32` below zeroes the status word before the kernel or any readback uses it; all raw use is
        // enqueued on this `stream`, and the buffer lives until `clone_dtoh` or capture registration.
        let mut status=unsafe {stream.alloc::<u32>(1)?};
        device.context().bind_to_thread()?;
        {
            let (src,_src_guard)=$a.read();let (dst,_dst_guard)=$b.write();
            let (status_ptr,_status_guard)=status.device_ptr_mut(stream)?;
            // A captured memset resets validation on every replay; a static
            // preparation upload would retain an earlier invocation's status.
            // SAFETY: `status_ptr` addresses this live, 4-byte-aligned one-word buffer under its guard, with no earlier
            // reader on this stream.
            unsafe {stream.memset_d32(status_ptr,0,1)?;}
            let args=EncodeArgs {source:Global::new((src+source.start_offset() as u64*size_of::<X>() as u64) as *const X),
                parameters:Global::new(if header==0 {core::ptr::null()}else{dst as *const B::Parameter}),
                output:Global::new_mut((dst+header as u64) as *mut B),
                status:Global::new_mut(status_ptr as *mut u32),blocks};
            // SAFETY: the sole caller `encode_direct` checked a contiguous dense source of exactly `blocks` blocks of
            // values and an initialized header; `blocks` derives from this output's extent, status is zeroed, all
            // addresses are on this device, and guards outlive the enqueue.
            unsafe {device.modules().borrow_mut().launch(F::MODULE,stream,&X::ENCODE,&args,&())?;}
        }
        if !stream.defer_zero_check(&status,"captured quantization rejected invalid source or scale")? {
            check_status(stream.clone_dtoh(&status)?[0])?;
        }
        device.context().check_err()?;Ok(())
    }};}
    match (&*data, output) {
        (Allocation::Cpu(a), Allocation::Cpu(out)) => {
            let mut status = 0u32;
            let base = out.as_mut_ptr();
            let args = EncodeArgs {
                source: Global::new(a.as_ptr().cast::<X>().wrapping_add(source.start_offset())),
                parameters: Global::new(if header == 0 {
                    core::ptr::null()
                } else {
                    base.cast::<B::Parameter>()
                }),
                output: Global::new_mut(base.wrapping_add(header).cast::<B>()),
                status: Global::new_mut(&raw mut status),
                blocks,
            };
            // SAFETY: the sole caller `encode_direct` checked a contiguous dense source of exactly `blocks` blocks of
            // values and an initialized header; `out` is exclusive with `header + blocks * size_of::<B>()` bytes,
            // `data` borrows the source, and `status` is initialized.
            unsafe {
                X::ENCODE.dispatch(args);
            }
            check_status(status)
        }
        #[cfg(feature = "cuda")]
        (Allocation::Cuda(a), Allocation::Cuda(b)) => native!(a, b),
        #[cfg(feature = "hip")]
        (Allocation::Hip(a), Allocation::Hip(b)) => native!(a, b),
        #[cfg(any(feature = "cuda", feature = "hip", feature = "dynamic"))]
        _ => Err(TensorError::BackendMismatch.into()),
    }
}
/// Encode one E5M2 logical view into a private E4M3FN allocation whose header is
/// already prepared. Axes is retained as a normal same-owner input on replay.
pub(super) fn transcode_e5m2(source: &Tensor, axes: &Tensor, output: &mut Allocation) -> Result<()> {
    use clumsy_compute::encoding::{
        E5M2Source,
        Fp8Header,
    };
    use clumsy_kernels::data::block_codec::{
        E5M2TranscodeArgs,
        clumsy_fp8_e5m2_to_e4,
    };
    let header = size_of::<Fp8Header>();
    let rank = if source.layout().is_contiguous() {
        0
    } else {
        source.layout().rank()
    };
    anyhow::ensure!(
        source.quantization() == Some(QuantizedFormat::ScaledF8E5M2)
            && axes.dtype() == DType::U64
            && axes.quantization().is_none()
            && axes.layout().is_contiguous()
            && axes.numel() == 2 * rank
            && axes.start_offset() == 0
            && output.num_bytes() == header.checked_add(source.numel()).ok_or(TensorError::StorageBounds)?,
        "invalid E5M2 transcode binding"
    );
    if source.numel() == 0 {
        return Ok(());
    }
    let data = source.storage().read_encoded()?;
    let metadata = axes.storage().read()?;
    let arguments = |src: usize, meta: *const u64, dst: usize, status: *mut u32| E5M2TranscodeArgs {
        source: E5M2Source {
            payload: Global::new(src.wrapping_add(header) as *const crate::F8E5M2),
            scale: Global::new(src as *const f32),
            axes: Global::new(meta),
            len: source.numel() as u64,
            origin: source.start_offset() as u64,
            rank: rank as u64,
        },
        parameters: Global::new(dst as *const Fp8Header),
        output: Global::new_mut(dst.wrapping_add(header) as *mut ScaledF8E4M3FN),
        status: Global::new_mut(status),
    };
    #[cfg(any(feature = "cuda", feature = "hip"))]
    macro_rules! native {
        ($a:ident,$meta:ident,$b:ident) => {{
            let device = &$a.device;
            let stream = device.stream();
            if !device.same_device(&$b.device) || !device.same_device(&$meta.device) {
                return Err(TensorError::BackendMismatch.into());
            }
            // SAFETY: `memset_d32` below zeroes the status word before the kernel or any readback uses it; all raw use
            // is enqueued on this `stream`, and the buffer lives until `clone_dtoh` or capture registration.
            let mut status = unsafe { stream.alloc::<u32>(1)? };
            device.context().bind_to_thread()?;
            {
                let (src, _src_guard) = $a.read();
                let (dst, _dst_guard) = $b.write();
                let (meta, _meta_guard) = $meta.read();
                let (status_ptr, _status_guard) = status.device_ptr_mut(stream)?;
                // SAFETY: `status_ptr` addresses this live, 4-byte-aligned one-word buffer under its guard, with no
                // earlier reader on this stream.
                unsafe {
                    stream.memset_d32(status_ptr, 0, 1)?;
                }
                let args = arguments(src as usize, meta as *const u64, dst as usize, status_ptr as *mut u32);
                // SAFETY: the binding checks fix `output` to header + numel bytes and `axes` to 2*rank zero-origin
                // U64s; the E5M2 view lies in storage, the sole caller `fp8_to_e4` enqueued the header first, status is
                // zeroed, and guards outlive the enqueue on this device.
                unsafe {
                    device.modules().borrow_mut().launch(
                        &clumsy_kernels::DATA,
                        stream,
                        &clumsy_fp8_e5m2_to_e4::TYPED,
                        &args,
                        &(),
                    )?;
                }
            }
            if !stream.defer_zero_check(&status, "captured FP8 conversion rejected invalid source or scale")? {
                check_status(stream.clone_dtoh(&status)?[0])?;
            }
            device.context().check_err()?;
            Ok(())
        }};
    }
    match (&*data, &*metadata, output) {
        (Allocation::Cpu(a), Allocation::Cpu(meta), Allocation::Cpu(out)) => {
            let mut status = 0u32;
            let args = arguments(
                a.as_ptr() as usize,
                meta.as_ptr().cast::<u64>(),
                out.as_mut_ptr() as usize,
                &raw mut status,
            );
            // SAFETY: the binding checks fix `out` to header + numel bytes and `meta` to 2*rank U64s; the E5M2 view
            // lies in storage, the sole caller `fp8_to_e4` wrote the header, `data`/`metadata` borrow the inputs, and
            // `status` is initialized.
            unsafe { clumsy_fp8_e5m2_to_e4::TYPED.dispatch(args) };
            check_status(status)
        }
        #[cfg(feature = "cuda")]
        (Allocation::Cuda(a), Allocation::Cuda(meta), Allocation::Cuda(out)) => native!(a, meta, out),
        #[cfg(feature = "hip")]
        (Allocation::Hip(a), Allocation::Hip(meta), Allocation::Hip(out)) => native!(a, meta, out),
        #[cfg(any(feature = "cuda", feature = "hip", feature = "dynamic"))]
        _ => Err(TensorError::BackendMismatch.into()),
    }
}
/// A strided view's dimensions and strides in the packet's 32-bit planes, when
/// the packet holds that many axes and each value fits.
fn inline_axes(layout: &crate::DynLayout) -> Option<DecodeAxes> {
    let narrow = |values: &mut dyn Iterator<Item = usize>| {
        values
            .map(|value| u32::try_from(value).ok())
            .collect::<Option<Vec<_>>>()
    };
    let (dims, strides) = (narrow(&mut layout.dims())?, narrow(&mut layout.strides())?);
    (dims.len() <= DecodeAxes::CAPACITY)
        .then(|| DecodeAxes::inline::<1>(&dims, [&strides], clumsy_compute::element::packet::Dividers::None))
}
fn decode<F: CodecFamily, X: TensorElement + DecodeKernel<B, F>, B: Block>(source: &Tensor) -> Result<Allocation> {
    let bytes = source
        .numel()
        .checked_mul(size_of::<X>())
        .filter(|n| *n <= isize::MAX as usize)
        .ok_or(TensorError::StorageBounds)?;
    let data = source.storage().read_encoded()?;
    // A view's dimensions and strides travel inside the packet. One with more
    // axes than the packet holds, or a dimension or stride wider than its
    // 32-bit planes, keeps them in a table on the storage's owner.
    let rank = source.layout().rank();
    let inline = if source.layout().is_contiguous() {
        Some(DecodeAxes::flat())
    } else {
        inline_axes(source.layout())
    };
    let metadata: Vec<u64> = if inline.is_some() {
        Vec::new()
    } else {
        source
            .layout()
            .dims()
            .chain(source.layout().strides())
            .map(|n| n as u64)
            .collect()
    };
    let args = |base: usize, out: *mut X, axes: *const u64| {
        DecodeArgs::<X, B>::new(base as *const u8, out, source.start_offset(), source.numel())
            .with_layout(inline.unwrap_or_else(|| DecodeAxes::external(Global::new(axes), rank)))
    };
    #[cfg(any(feature = "cuda", feature = "hip"))]
    macro_rules! native {
        ($a:ident,$variant:ident,$owner:ty) => {{
            use clumsy_gpu_driver::UseGuard;
            let device = &$a.device;
            let stream = device.stream();
            let mut output = <$owner>::new(bytes, device)?;
            if bytes == 0 {
                return Ok(Allocation::$variant(output));
            }
            let meta = if metadata.is_empty() {
                None
            } else {
                Some(stream.clone_htod(&metadata)?)
            };
            {
                let (src, _src_guard) = $a.read();
                let (dst, _dst_guard) = output.write();
                let (axes, _axes_guard) = match &meta {
                    Some(b) => b.device_ptr(stream)?,
                    None => (0, UseGuard::empty()),
                };
                let args = args(src as usize, dst as *mut X, axes as *const u64);
                // SAFETY: `dequantize` dispatched B from this storage's format and the view lies in storage; `meta`
                // holds rank dims then strides on this device, the fresh output covers `numel` disjoint Xs, and guards
                // outlive the enqueue.
                unsafe {
                    device
                        .modules()
                        .borrow_mut()
                        .launch(F::MODULE, stream, &X::DECODE, &args, &())?;
                }
            }
            device.context().check_err()?;
            Ok(Allocation::$variant(output))
        }};
    }
    match &*data {
        #[cfg(feature = "dynamic")]
        Allocation::Dynamic(_) => Err(TensorError::UnsupportedBackend {
            operation: "dequantize",
        }
        .into()),
        Allocation::Cpu(a) => {
            let mut output = CpuAllocation::new(bytes, 64)?;
            // SAFETY: `dequantize` dispatched B from this storage's format and the view lies in storage (borrowed by
            // `data`); `metadata` holds rank dims then strides (unread when rank is 0), and the fresh output covers
            // `numel` disjoint Xs.
            unsafe {
                X::DECODE.dispatch(args(a.as_ptr() as usize, output.as_mut_ptr().cast(), metadata.as_ptr()));
            }
            Ok(Allocation::Cpu(output))
        }
        #[cfg(feature = "cuda")]
        Allocation::Cuda(a) => native!(a, Cuda, crate::CudaAllocation),
        #[cfg(feature = "hip")]
        Allocation::Hip(a) => native!(a, Hip, crate::HipAllocation),
    }
}

#[cfg(all(test, feature = "dynamic"))]
mod tests {
    use super::{
        addressable,
        view_span,
    };

    #[test]
    fn a_dynamic_decode_refuses_values_its_indices_cannot_reach() -> crate::Result<()> {
        let limit = i32::MAX as usize;
        let rows = crate::DynLayout::strided(&[3, 4], &[1 << 20, 2])?;
        assert_eq!(view_span(&rows), Some((2 << 20) + 6));
        assert_eq!(view_span(&crate::DynLayout::contiguous(&[5, 7])?), Some(34));
        assert_eq!(view_span(&crate::DynLayout::contiguous(&[0, 7])?), None);
        assert!(addressable(limit - 34, Some(34)));
        assert!(!addressable(limit - 33, Some(34)));
        assert!(!addressable(usize::MAX, Some(1)));
        // An empty view reads no value, wherever it starts.
        assert!(addressable(usize::MAX, None));
        Ok(())
    }
}
