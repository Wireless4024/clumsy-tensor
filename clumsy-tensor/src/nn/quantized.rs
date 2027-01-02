//! Representation-aware binding. GPU byte owners are reinterpreted as actual
//! byte buffers, retaining owners and validated block geometry without payload copies.
use crate::storage::{
    Allocation,
    CpuAllocation,
};
use crate::{
    DType,
    Result,
    Storage,
    Tensor,
    TensorElement,
    TensorError,
};
use anyhow::ensure;
use clumsy_compute::nn::quantized::QuantizedMatmulArgs;
#[cfg(feature = "ggml")]
use clumsy_kernels::ggml::{
    MMQ_MIN_ROWS,
    MmqMode,
    PackedProduct,
};
use clumsy_kernels::nn::{
    PreparedMatmul,
    gemm::{
        Fp8Weight,
        Fp8WeightArgs,
        Fp8WeightProduct,
    },
};
use futures_util::{
    FutureExt,
    future::LocalBoxFuture,
};

#[cfg(feature = "ggml")]
mod rms;
#[cfg(all(feature = "dynamic", feature = "ggml"))]
pub(super) mod shader;

/// A dense row and its optional private Q8_1 pack. Consume it within the
/// forward that produced it, before leaving any native recording scope.
pub struct ProjectionInput {
    input: Tensor,
    #[cfg(feature = "ggml")]
    cpu: std::cell::RefCell<Option<CpuAllocation>>,
    #[cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
    native: std::rc::Rc<clumsy_kernels::packed_ggml::VectorPack>,
}

impl From<Tensor> for ProjectionInput {
    fn from(input: Tensor) -> Self {
        Self {
            input,
            #[cfg(feature = "ggml")]
            cpu: Default::default(),
            #[cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
            native: Default::default(),
        }
    }
}

#[cfg(feature = "ggml")]
clumsy_runtime::task_local! { static PROJECTION: ProjectionInput; }

#[cfg(feature = "ggml")]
fn with_projection<T, R>(
    lhs: &Tensor,
    rhs: &Tensor,
    args: &QuantizedMatmulArgs<T>,
    use_pack: impl FnOnce(&ProjectionInput) -> R,
) -> Option<R> {
    // A batched weight broadcasts even a [1, K] input into multiple packed
    // rows. Only a single contiguous row has the group's scratch extent.
    PROJECTION
        .try_with(|group| {
            (group.input.same_handle(lhs)
                && args.batch_rank == 0
                && args.m == 1
                && args.len == args.n
                && args.lhs_strides[1] == 1
                && args.k == lhs.numel() as u64
                && !rhs.requires_grad()
                && !crate::capture::is_recording_session())
            .then(|| use_pack(group))
        })
        .flatten()
}

impl ProjectionInput {
    /// Run each projection on the supplied handle. A single contiguous,
    /// untracked BF16 row can share its Q8 pack across GGML products while
    /// the row is read-locked. Dense products always see the original input.
    #[allow(
        clippy::await_holding_refcell_ref,
        reason = "the read guard keeps the packed row valid across projections"
    )]
    pub async fn project<R>(self, projections: impl AsyncFnOnce(&Tensor) -> Result<R>) -> Result<R> {
        let input = self.input.clone();
        let projections = projections(&input);
        #[cfg(feature = "ggml")]
        if self.input.dtype() == DType::BF16
            && self.input.quantization().is_none()
            && !self.input.requires_grad()
            && self.input.layout().rank() == 2
            && self.input.layout().dim(0) == 1
            && self.input.layout().is_contiguous()
            && !crate::capture::is_recording_session()
        {
            let _read = input.storage().read()?;
            return PROJECTION.scope(self, projections).await;
        }
        projections.await
    }
}

#[cfg(feature = "ggml")]
impl super::Projection<'_> {
    /// Prepare a frozen `[out, in]` weight for this projection. Keep its
    /// logical reconstruction precision unless the packed product can run.
    /// The result shares storage; neither branch materializes dense weights.
    pub fn prepare_weight(input: &Tensor, weight: &Tensor) -> Result<Tensor> {
        Ok(packed_weight(input, weight)?.unwrap_or_else(|| weight.clone()))
    }
}

#[cfg(feature = "ggml")]
fn packed_weight(input: &Tensor, weight: &Tensor) -> Result<Option<Tensor>> {
    if !weight.quantization().is_some_and(crate::QuantizedFormat::is_ggml)
        || weight.dtype() != DType::BF16
        || input.dtype() != DType::BF16
        || input.quantization().is_some()
        || weight.requires_grad()
        || crate::capture::is_active()
        || !input.device().same_device(&weight.device())
        || weight.layout().rank() != 2
        || input.layout().rank() != 2
        || input.layout().dim(1) != weight.layout().dim(1)
    {
        return Ok(None);
    }
    let transposed = weight.layout().permute(&[1, 0])?;
    let prepared = PreparedMatmul::new(input.layout(), &transposed)?;
    let physical = weight.with_dequant_dtype(DType::F32)?;
    #[cfg(feature = "dynamic")]
    if let crate::DeviceRef::Dynamic(device) = input.device() {
        let usable = shader::prepare(device, input, &physical, &prepared)?.is_some();
        return Ok(usable.then_some(physical));
    }
    let args = QuantizedMatmulArgs::new(
        prepared.bind::<crate::BF16>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut()),
        core::ptr::null(),
        weight.start_offset(),
    );
    let Some(product) = packed_product(input, &physical, &prepared, &args)? else {
        return Ok(None);
    };
    let usable = if args.m < MMQ_MIN_ROWS {
        // Do not discard logical BF16 reconstruction on a pre-MMVQ image.
        packed_stages_available(input, &product, &args)?
    } else {
        matches!(
            product.layout,
            clumsy_compute::nn::quantized::ggml::OperandLayout::Matrix(_)
        )
    };
    Ok(usable.then_some(physical))
}

#[cfg(feature = "ggml")]
fn packed_stages_available<T: TensorElement>(
    lhs: &Tensor,
    p: &PackedProduct,
    args: &QuantizedMatmulArgs<T>,
) -> Result<bool> {
    if matches!(lhs.device(), crate::DeviceRef::Cpu) {
        return Ok(true);
    }
    let dev = lhs.device().to_owned();
    for (entry, packet) in p.stages(args, core::ptr::null_mut()) {
        if let Err(e) = dev.plan(&clumsy_kernels::GGML, &entry, &packet, &()) {
            if matches!(
                e.downcast_ref::<clumsy_kernels::SymbolError>(),
                Some(clumsy_kernels::SymbolError::Missing { .. })
            ) {
                return Ok(false);
            }
            return Err(e);
        }
    }
    Ok(true)
}

#[cfg(feature = "ggml")]
fn packed_product<T: TensorElement>(
    lhs: &Tensor,
    rhs: &Tensor,
    prepared: &PreparedMatmul,
    args: &QuantizedMatmulArgs<T>,
) -> Result<Option<PackedProduct>> {
    #[cfg(feature = "hip")]
    let hip_gpu;
    let format = rhs.quantization().expect("encoded RHS");
    if !format.is_ggml() || rhs.dtype() != DType::F32 {
        return Ok(None);
    }
    #[cfg(any(feature = "cuda", feature = "hip"))]
    let candidate = args.m >= MMQ_MIN_ROWS && PackedProduct::supports_matrix(format);
    let (gpu, native_mmq) = match lhs.device() {
        crate::DeviceRef::Cpu => (None, false),
        #[cfg(feature = "cuda")]
        crate::DeviceRef::Cuda(d) => match d.with_module(&clumsy_kernels::GGML, |runtime| {
            runtime
                .image_fact::<clumsy_kernels::packed_ggml::NativeI8Mmq>()
                .copied()
        }) {
            Ok(native) => (Some(d.gpu()), candidate && native),
            Err(e) if e.is::<clumsy_kernels::MissingImage>() => return Ok(None),
            Err(e) => return Err(e),
        },
        #[cfg(feature = "hip")]
        crate::DeviceRef::Hip(d) => {
            hip_gpu = match d.module_gpu(&clumsy_kernels::GGML) {
                Ok(gpu) => gpu,
                Err(e) if e.is::<clumsy_kernels::MissingImage>() => return Ok(None),
                Err(e) => return Err(e),
            };
            (
                Some(&hip_gpu),
                candidate
                    && d.with_module(&clumsy_kernels::GGML, |runtime| {
                        runtime
                            .image_fact::<clumsy_kernels::packed_ggml::NativeI8Mmq>()
                            .copied()
                    })?,
            )
        }
        #[cfg(feature = "dynamic")]
        crate::DeviceRef::Dynamic(_) => return Ok(None),
    };
    let prepare = |native| PackedProduct::prepare(format, rhs.dtype(), args, prepared.metadata(), gpu, native);
    let product = prepare(if native_mmq { MmqMode::Auto } else { MmqMode::Disabled })?;
    // Preflight all stages before touching scratch. An image without the split
    // worker or sum may still have the original whole-K product.
    #[cfg(any(feature = "cuda", feature = "hip"))]
    let product = if let Some(p) = &product
        && p.is_split()
        && !packed_stages_available(lhs, p, args)?
    {
        prepare(MmqMode::Whole)?
    } else {
        product
    };
    #[cfg(any(feature = "cuda", feature = "hip"))]
    let product = if let Some(p) = &product
        && !p.is_split()
        && matches!(p.layout, clumsy_compute::nn::quantized::ggml::OperandLayout::Matrix(_))
        && !packed_stages_available(lhs, p, args)?
    {
        prepare(MmqMode::Disabled)?
    } else {
        product
    };
    #[cfg(feature = "cuda")]
    if let (Some(p), crate::DeviceRef::Cuda(d)) = (&product, lhs.device())
        && p.shared_bytes > d.gpu().shared_bytes_per_workgroup
    {
        d.set_max_dynamic_shared_bytes(&clumsy_kernels::GGML, &p.multiply, p.shared_bytes)?;
    }
    Ok(product)
}

fn validate_operands(lhs: &Tensor, rhs: &Tensor) -> Result<crate::QuantizedFormat> {
    lhs.storage().require_dense("encoded left-hand matmul")?;
    rhs.quantization()
        .ok_or_else(|| anyhow::anyhow!("quantized matmul requires an encoded RHS"))
}

fn validate_recording(lhs: &Tensor, rhs: &Tensor) -> Result<()> {
    if crate::autograd::recording() {
        for input in [lhs, rhs] {
            if let Some(node) = input.backprop()
                && !matches!(node.gradient.dtype, DType::BF16 | DType::F32)
            {
                return Err(TensorError::UnsupportedGradient {
                    operation: "quantized matmul",
                    expected: DType::F32,
                    actual: node.gradient.dtype,
                }
                .into());
            }
        }
    }
    Ok(())
}

/// A semantic provider admits its own codec and value dtype without depending
/// on which native quantized kernel exports were compiled into Tensor.
#[cfg(feature = "dynamic")]
pub(super) fn validate_semantic(lhs: &Tensor, rhs: &Tensor) -> Result<()> {
    validate_operands(lhs, rhs)?;
    validate_recording(lhs, rhs)
}

fn validate(lhs: &Tensor, rhs: &Tensor) -> Result<()> {
    let format = validate_operands(lhs, rhs)?;
    ensure!(
        format.supports_decode(rhs.dtype()),
        "no quantized matmul for {} decoded as {:?}",
        format.name(),
        rhs.dtype()
    );
    validate_recording(lhs, rhs)
}

pub(super) fn preflight(lhs: &Tensor, rhs: &Tensor, prepared: &PreparedMatmul) -> Result<()> {
    validate(lhs, rhs)?;
    fn target<T: TensorElement>(lhs: &Tensor, rhs: &Tensor, prepared: &PreparedMatmul) -> Result<()>
    where
        Fp8WeightArgs<T>: Fp8WeightProduct,
    {
        // Native allocations have at least the 16-byte CUDA selector alignment.
        // Retain the view's low address bits in the planning-only packet; no
        // backing is accessed until execute binds the actual guarded pointers.
        let origin = core::ptr::without_provenance::<T>(lhs.start_offset().wrapping_mul(size_of::<T>()) % 16);
        let dense = prepared.bind::<T>(origin, core::ptr::null(), core::ptr::null_mut());
        if dense.len == 0 || matches!(lhs.device(), crate::DeviceRef::Cpu) {
            return Ok(());
        }
        #[cfg(any(feature = "cuda", feature = "hip"))]
        {
            let args = QuantizedMatmulArgs::new(dense, core::ptr::null(), rhs.start_offset());
            #[cfg(feature = "ggml")]
            if let Some(product) = packed_product(lhs, rhs, prepared, &args)? {
                let dev = lhs.device().to_owned();
                for (entry, packet) in product.stages(&args, core::ptr::null_mut()) {
                    dev.plan(&clumsy_kernels::GGML, &entry, &packet, &())?;
                }
                return Ok(());
            }
            // Without one the weight decodes and the dense product plans itself.
            if let Some((kernel, args)) = weight_product(prepared, rhs, &args)? {
                lhs.device().to_owned().plan(&clumsy_kernels::NN, &kernel, &args, &())?;
            }
            Ok(())
        }
        #[cfg(not(any(feature = "cuda", feature = "hip")))]
        {
            let _ = rhs;
            Err(TensorError::UnsupportedBackend {
                operation: "automatic quantized transfer",
            }
            .into())
        }
    }
    match lhs.dtype() {
        DType::F32 => target::<f32>(lhs, rhs, prepared),
        DType::F16 => target::<crate::F16>(lhs, rhs, prepared),
        DType::BF16 => target::<crate::BF16>(lhs, rhs, prepared),
        dtype => Err(TensorError::UnsupportedOperation {
            operation: "matmul",
            dtype,
        }
        .into()),
    }
}
pub(super) fn matmul(inputs: [Tensor; 2], prepared: PreparedMatmul) -> impl Future<Output = Result<Tensor>> {
    product(inputs, prepared, Operand::Activation)
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Operand {
    Activation,
    Cotangent,
}

/// First-order dX uses the logical weight view and the caller's F32 seed.
/// Even if transposing the weight makes its rows pack-eligible, rounding the
/// cotangent to Q8_1 would change the straight-through rule.
///
/// A native device decodes a contiguous rank-2 GGML weight in row slabs and
/// multiplies them with the dense F32 GEMM. Every other view takes the
/// product an activation would, without the packed forms.
pub(super) async fn activation_adjoint(grad: &Tensor, transposed_weight: &Tensor) -> Result<Tensor> {
    ensure!(
        grad.dtype() == DType::F32 && grad.quantization().is_none(),
        "quantized matmul expects a dense F32 cotangent"
    );
    ensure!(
        grad.device().same_device(&transposed_weight.device()),
        "quantized matmul adjoint owner mismatch"
    );
    let prepared = PreparedMatmul::new(grad.layout(), transposed_weight.layout())?;
    grad.device().cooperate().await;
    #[cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
    if grad.device().options().is_some()
        && transposed_weight
            .quantization()
            .is_some_and(crate::QuantizedFormat::is_ggml)
        && transposed_weight.layout().rank() == 2
        && grad.layout().rank() == 2
        && transposed_weight.layout().is_contiguous()
        && grad.numel() != 0
        && transposed_weight.numel() != 0
    {
        // Decode complete physical rows. Bound both the decoded slab and its
        // F32 widening when the recorded weight specifies narrow reconstruction.
        let cols = transposed_weight.layout().dim(1);
        let bytes_per_value = if transposed_weight.dtype() == DType::F32 { 4 } else { 6 };
        let rows_per_slab = (64 * 1024 * 1024) / bytes_per_value / cols;
        if rows_per_slab != 0 {
            return decoded_adjoint(grad, transposed_weight, rows_per_slab).await;
        }
    }
    product([grad.clone(), transposed_weight.clone()], prepared, Operand::Cotangent).await
}

#[cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip", test)))]
async fn decoded_adjoint(grad: &Tensor, weight: &Tensor, rows_per_slab: usize) -> Result<Tensor> {
    // TODO: add a fused backward kernel for dX = dY(f32) @ W(quantized) that needs no decoded slab.
    let weight = weight.detach();
    let rows = weight.layout().dim(0);
    let mut dx: Option<Tensor> = None;
    for start in (0..rows).step_by(rows_per_slab) {
        let count = rows_per_slab.min(rows - start);
        let slab = weight.narrow(0, start, count)?;
        let dense = match weight.dtype() {
            DType::F32 => crate::quantized::dequantize::<f32>(&slab).await?,
            DType::BF16 => {
                crate::quantized::dequantize::<crate::BF16>(&slab)
                    .await?
                    .to_dtype(DType::F32)
                    .await?
            }
            DType::F16 => {
                crate::quantized::dequantize::<crate::F16>(&slab)
                    .await?
                    .to_dtype(DType::F32)
                    .await?
            }
            _ => unreachable!("validated decoded matmul dtype"),
        };
        // Bypass activation autocast: both GEMM operands and all partial sums are F32.
        let part = super::matmul(&grad.narrow(1, start, count)?, &dense, Default::default()).await?;
        dx = Some(match dx {
            Some(previous) => previous.add(&part).await?,
            None => part,
        });
    }
    Ok(dx.expect("nonempty weight"))
}

#[cfg(all(test, feature = "ggml"))]
#[clumsy_compute_macros::test]
async fn decoded_adjoint_accumulates_slabs_at_the_recorded_precision() -> Result<()> {
    use clumsy_compute::encoding::Q8_0;
    let device = crate::Device::from_env()?;
    let scale = 1. + 1. / 1024.;
    let blocks = [1, 2, -3, 4, 1, -1].map(|code| Q8_0 {
        scale: crate::F16::from_f32(scale),
        codes: [code; 32],
    });
    let weight = crate::quantized::from_blocks(&blocks, &device)
        .await?
        .reshape(&[6, 32])?
        .narrow(0, 1, 5)?;
    let g = Tensor::from_slice_on(&[1f32, 2., 3., 4., 5.], &[1, 5], &device).await?;
    for (dtype, expected) in [(DType::BF16, 7.), (DType::F32, 7. * scale)] {
        let dx = decoded_adjoint(&g, &weight.with_dequant_dtype(dtype)?, 2).await?;
        assert_eq!(
            dx.to_device(&crate::Device::Cpu).await?.as_slice::<f32>()?,
            &[expected; 32]
        );
    }
    Ok(())
}

/// The weight's dense values at its reconstruction dtype.
async fn decoded(weight: &Tensor) -> Result<Tensor> {
    match weight.dtype() {
        DType::F32 => crate::quantized::dequantize::<f32>(weight).await,
        DType::F16 => crate::quantized::dequantize::<crate::F16>(weight).await,
        DType::BF16 => crate::quantized::dequantize::<crate::BF16>(weight).await,
        dtype => Err(TensorError::UnsupportedOperation {
            operation: "quantized decode",
            dtype,
        }
        .into()),
    }
}

/// The transpose of a strided matrix, when that is in storage order: the
/// view [`dense_product`] decodes in its place.
fn storage_order(weight: &Tensor) -> Result<Option<Tensor>> {
    Ok(if weight.layout().rank() == 2 && !weight.layout().is_contiguous() {
        Some(weight.permute(&[1, 0])?).filter(|stored| stored.layout().is_contiguous())
    } else {
        None
    })
}

/// Whether `device` computes what [`dense_product`] would ask of it, asked
/// before the weight moves there: the entry that decodes the weight, with its
/// packet admitted, and the product of the activation and the decoded values
/// in the layouts that product reads. Operands of two dtypes are asked as the
/// F32 product they widen to. Packing and cast entries, and every
/// allocation, are admitted when they are asked for.
#[cfg(feature = "dynamic")]
pub(super) fn dense_product_offered(device: &crate::DynamicDevice, lhs: &Tensor, rhs: &Tensor) -> Result<()> {
    use crate::DynLayout;
    use crate::execution::dynamic::dense_matmul_offered;
    // Widening a mixed product must not turn an arbitrary castable dtype
    // into a supported activation.
    if !matches!(lhs.dtype(), DType::F32 | DType::BF16 | DType::F16) {
        return Err(TensorError::UnsupportedOperation {
            operation: "matmul",
            dtype: lhs.dtype(),
        }
        .into());
    }
    let weight = rhs.detach();
    let stored = storage_order(&weight)?;
    let source = stored.as_ref().unwrap_or(&weight);
    crate::quantized::dequantize_offered(source, device, weight.dtype())?;
    // The decoded values are contiguous in the order they decode.
    let dense = DynLayout::contiguous(source.layout())?;
    let dense = match stored {
        Some(_) => dense.permute(&[1, 0])?,
        None => dense,
    };
    if lhs.dtype() == weight.dtype() {
        return dense_matmul_offered(device, weight.dtype(), lhs.layout(), lhs.start_offset(), &dense);
    }
    // An F32 operand keeps its layout. A cast always produces dense storage.
    let widened;
    let (activation, origin) = if lhs.dtype() == DType::F32 {
        (lhs.layout(), lhs.start_offset())
    } else {
        widened = DynLayout::contiguous(lhs.layout())?;
        (&widened, 0)
    };
    let dense = if weight.dtype() == DType::F32 {
        dense
    } else {
        DynLayout::contiguous(&dense)?
    };
    dense_matmul_offered(device, DType::F32, activation, origin, &dense)
}

/// The product of a dense activation and an encoded weight that no entry
/// multiplies as stored: the weight decodes once, at its reconstruction dtype,
/// and the ordinary dense kernel multiplies the values. Operands of one dtype
/// multiply at that dtype, under the default GEMM policy; otherwise both
/// widen to F32 and the result narrows to the activation's dtype. A
/// matrix whose transpose is in storage order decodes there, as whole blocks,
/// and stays a transposed operand. The dense copy of the weight view lives
/// only for this product.
///
/// Decoding a whole weight dwarfs one allocation, so the future is erased: the
/// decode, both casts and the dense product stay out of every matmul future.
pub(super) fn dense_product<'a>(lhs: &'a Tensor, rhs: &'a Tensor) -> LocalBoxFuture<'a, Result<Tensor>> {
    async move {
        let weight = rhs.detach();
        let dense = match storage_order(&weight)? {
            Some(stored) => decoded(&stored).await?.permute(&[1, 0])?,
            None => decoded(&weight).await?,
        };
        let activation = lhs.detach();
        if activation.dtype() == dense.dtype() && dense.dtype() != DType::F32 {
            return super::dense::matmul(&activation, &dense, Default::default()).await;
        }
        // Operands of two dtypes widen exactly to F32, and the narrow decoded
        // weight is released before the product.
        let activation = activation.to_dtype(DType::F32).await?;
        let dense = {
            let narrow = dense;
            narrow.to_dtype(DType::F32).await?
        };
        let prepared = super::prepare(&activation, &dense)?;
        let result = super::wide_matmul(&activation, &dense, prepared, Default::default()).await?;
        if lhs.dtype() == DType::F32 {
            Ok(result)
        } else {
            result.to_dtype(lhs.dtype()).await
        }
    }
    .boxed_local()
}

async fn product(inputs: [Tensor; 2], prepared: PreparedMatmul, operand: Operand) -> Result<Tensor> {
    let [lhs, rhs] = &inputs;
    if operand == Operand::Activation {
        lhs.device().cooperate().await;
        validate(lhs, rhs)?;
    }
    let allocation = match lhs.dtype() {
        DType::F32 => execute::<f32>(lhs, rhs, &prepared, operand)?,
        DType::F16 => execute::<crate::F16>(lhs, rhs, &prepared, operand)?,
        DType::BF16 => execute::<crate::BF16>(lhs, rhs, &prepared, operand)?,
        dtype => {
            return Err(TensorError::UnsupportedOperation {
                operation: "quantized matmul",
                dtype,
            }
            .into());
        }
    };
    let output = if let Some(allocation) = allocation {
        // SAFETY: `execute` allocates exactly `numel * size_of::<T>()` output bytes and the selected quantized
        // GEMM writes every value, synchronously on CPU or enqueued on the owner's stream.
        let storage = unsafe { Storage::initialized(lhs.dtype(), allocation) };
        Tensor::from_storage(storage, prepared.into_output_layout(), 0)?
    } else {
        dense_product(lhs, rhs).await?
    };
    if operand == Operand::Activation {
        crate::capture::record(
            || crate::capture::builtin::Matmul {}.describe(),
            &[lhs, rhs],
            &[],
            &output,
        )?;
        if crate::autograd::recording() && (lhs.requires_grad() || rhs.requires_grad()) {
            return super::backward::quantized(output, lhs, rhs);
        }
    }
    Ok(output)
}
/// The product through an entry that multiplies the weight as stored, or
/// `None` when no entry does.
fn weight_product<T: TensorElement>(
    prepared: &PreparedMatmul,
    rhs: &Tensor,
    packet: &QuantizedMatmulArgs<T>,
) -> Result<Option<(clumsy_compute::TypedKernel<Fp8WeightArgs<T>>, Fp8WeightArgs<T>)>>
where
    Fp8WeightArgs<T>: Fp8WeightProduct,
{
    use clumsy_compute::memory::Memory;
    let Some(weight) = Fp8Weight::new(
        rhs.quantization().expect("validated encoded RHS"),
        rhs.dtype(),
        packet.rhs_offset,
    ) else {
        return Ok(None);
    };
    let mut gemm = prepared.gemm(
        packet.lhs.as_ptr(),
        packet.rhs.as_ptr(),
        packet.output.as_ptr().cast_mut(),
    )?;
    gemm.axes = packet.axes;
    let args = Fp8WeightArgs { gemm, weight };
    Ok(args.select().map(|entry| (entry, args)))
}

fn execute<T: TensorElement>(
    lhs: &Tensor,
    rhs: &Tensor,
    prepared: &PreparedMatmul,
    _operand: Operand,
) -> Result<Option<Allocation>>
where
    Fp8WeightArgs<T>: Fp8WeightProduct,
{
    let bytes = prepared
        .output_layout()
        .numel()
        .checked_mul(size_of::<T>())
        .filter(|n| *n <= isize::MAX as usize)
        .ok_or(TensorError::StorageBounds)?;
    let left = lhs.storage().read()?;
    let right = rhs.storage().read_encoded()?;
    #[cfg(any(feature = "cuda", feature = "hip"))]
    macro_rules! native {
        ($a:ident,$b:ident,$variant:ident,$allocation:ty) => {{
            use clumsy_gpu_driver::UseGuard;
            let device = &$a.device;
            let stream = device.stream();
            let mut output = <$allocation>::new(bytes, device)?;
            if bytes == 0 {
                return Ok(Some(Allocation::$variant(output)));
            }
            // Encoded import checked format alignment, payload geometry and scales.
            let blocks = $b.data.as_ref();
            let metadata = if prepared.metadata().is_empty() {
                None
            } else {
                Some(stream.clone_htod(prepared.metadata())?)
            };
            {
                let (a, _a_guard) = $a.read();
                let (b, _b_guard) = match blocks {
                    Some(data) => data.device_ptr(stream)?,
                    None => (0, UseGuard::empty()),
                };
                let (out, _out_guard) = output.write();
                let (axes, _axes_guard) = match &metadata {
                    Some(data) => data.device_ptr(stream)?,
                    None => (0, UseGuard::empty()),
                };
                let dense = prepared.bind(
                    (a + lhs.start_offset() as u64 * size_of::<T>() as u64) as *const T,
                    core::ptr::null(),
                    out as *mut T,
                );
                let args = QuantizedMatmulArgs::new(dense, b as *const u8, rhs.start_offset())
                    .with_metadata(axes as *const u64);
                #[cfg_attr(
                    not(feature = "ggml"),
                    expect(unused_labels, reason = "only the packed GGML path skips the ordinary launch")
                )]
                'product: {
                    #[cfg(feature = "ggml")]
                    if _operand == Operand::Activation
                        && rhs.dtype() == DType::F32
                        && let Some(format) = rhs.quantization().filter(|format| format.is_ggml())
                    {
                        let vector = with_projection(lhs, rhs, &args, |group| group.native.clone());
                        // SAFETY: guards cover every stage. A shared vector refers
                        // to this exact read-locked row on its owning stream.
                        let selected = unsafe {
                            device.packed_ggml(format, rhs.dtype(), &args, prepared.metadata(), vector)?
                        };
                        if selected.is_some() {
                            break 'product;
                        }
                    }
                    let Some((kernel,args)) = weight_product(prepared,rhs,&args)? else {
                        return Ok(None);
                    };
                    // SAFETY: the selected entry matches the validated weight format and view;
                    // inputs and fresh output are guarded for this enqueue.
                    unsafe {
                        device.launch(&clumsy_kernels::NN, &kernel, &args, &())?;
                    }
                }
            }
            device.context().check_err()?;
            Ok(Some(Allocation::$variant(output)))
        }};
    }
    match (&*left, &*right) {
        (Allocation::Cpu(a), Allocation::Cpu(b)) => {
            ensure!(
                b.as_ptr()
                    .addr()
                    .is_multiple_of(rhs.quantization().expect("validated encoded RHS").storage_alignment()),
                "unaligned quantized allocation"
            );
            let mut output = CpuAllocation::new(bytes, 64)?;
            let dense = prepared.bind(
                a.as_ptr().cast::<T>().wrapping_add(lhs.start_offset()),
                core::ptr::null(),
                output.as_mut_ptr().cast(),
            );
            let args = QuantizedMatmulArgs::new(dense, b.as_ptr().cast(), rhs.start_offset());
            #[cfg(feature = "ggml")]
            if _operand == Operand::Activation
                && let Some(product) = packed_product(lhs, rhs, prepared, &args)?
            {
                let run = |scratch: &mut Option<CpuAllocation>| -> Result<()> {
                    let skip = usize::from(scratch.is_some());
                    if scratch.is_none() {
                        *scratch = Some(CpuAllocation::new(product.scratch_bytes, 64)?);
                    }
                    let ptr = scratch.as_mut().expect("allocated pack").as_mut_ptr();
                    for (entry, packet) in product.stages(&args, ptr).skip(skip) {
                        // SAFETY: the same guarded row initialized a reused vector;
                        // a fresh pack runs before its multiply on this CPU.
                        unsafe { entry.dispatch(packet) };
                    }
                    Ok(())
                };
                if matches!(
                    product.layout,
                    clumsy_compute::nn::quantized::ggml::OperandLayout::Vector
                ) && let Some(result) = with_projection(lhs, rhs, &args, |group| run(&mut group.cpu.borrow_mut()))
                {
                    result?;
                } else {
                    run(&mut None)?;
                }
                return Ok(Some(Allocation::Cpu(output)));
            }
            let Some((kernel, args)) = weight_product(prepared, rhs, &args)? else {
                return Ok(None);
            };
            // SAFETY: `kernel` matches the RHS format and decode dtype; the RHS block base is aligned (checked above)
            // and its view lies in storage, the dense T LHS view is in bounds, and the fresh output is disjoint.
            unsafe {
                kernel.dispatch(args);
            }
            Ok(Some(Allocation::Cpu(output)))
        }
        #[cfg(feature = "cuda")]
        (Allocation::Cuda(a), Allocation::Cuda(b)) => native!(a, b, Cuda, crate::CudaAllocation),
        #[cfg(feature = "hip")]
        (Allocation::Hip(a), Allocation::Hip(b)) => native!(a, b, Hip, crate::HipAllocation),
        #[cfg(any(feature = "cuda", feature = "hip", feature = "dynamic"))]
        _ => Err(TensorError::UnsupportedBackend {
            operation: "quantized matmul",
        }
        .into()),
    }
}
