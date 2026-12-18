//! Tensor binding for the shared reference matrix family.
use crate::storage::{
    Allocation,
    CpuAllocation,
};
use crate::{
    DType,
    Gemm,
    GemmMode,
    LayoutError,
    Result,
    Storage,
    Tensor,
    TensorElement,
    TensorError,
};
use anyhow::Context;
use clumsy_kernels::nn::{
    PrepareError,
    PreparedMatmul,
    arguments::MatmulKernel,
};
use futures_util::FutureExt;
mod backward;
#[cfg(feature = "dynamic")]
pub(crate) use backward::matmul_gradients_offered;
mod bias;
mod dense;
mod fp8;
pub use fp8::scaled_mm;
mod projection;
pub use projection::Projection;
mod quantized;
pub use quantized::ProjectionInput;
mod rotary;
pub use rotary::rotary_split_half;
mod triangular;
pub use triangular::solve_lower_unit;

impl Tensor {
    /// Matrix multiplication of `[..., M, K]` and `[..., K, N]`, broadcasting
    /// only the leading batch dimensions. Both inputs require rank at least two,
    /// matching dense dtype outside [`crate::amp::autocast_bf16`]. Dense F16/BF16/FP8 use the default configurable
    /// GEMM policy and require the same device. Other mixed owners require
    /// transfer::set_auto_transfer(true); execution then follows lhs.
    /// Under that permission the CPU computes a product a dynamic device
    /// declines, with a logged warning, and the result returns to the device;
    /// a tracked input, a captured forward and dense matmul derivatives keep
    /// the refusal, including for an unsupported seed or direction layout.
    /// WGPU accepts dense F32, BF16, F16, F8E4M3FN and F8E5M2 products with
    /// up to four batch axes after simplification. A dense product can pack
    /// strided views on the device to merge axes. All accumulate in F32.
    /// F32 and BF16 gradients require the casts, transposed F32 products and
    /// batch reductions to fit. Narrow operands or gradients are first-order only.
    /// Encoded right operands decode on the device first, and those products are
    /// forward only on WGPU.
    /// Registered Decimal128/512 use the shared scalar GEMM with 9/33 working
    /// coefficient limbs, I64 working scale and half-even rounding, then round
    /// to the stored precision. Only the CPU image has the decimal entries;
    /// CUDA and HIP images do not export them.
    /// Decimal gradients retain their width and support recorded derivatives.
    /// The result is fresh and contiguous.
    /// On CPU and warp-32 CUDA SM80+, eligible GGML products with F32 weight
    /// reconstruction pack dense F32 or BF16 activations into transient Q8_1
    /// scratch, even during training. Other compressed products decode weights
    /// at the selected reconstruction precision before multiplication.
    /// The activation is not mutated; accumulation is F32 and the result uses
    /// the activation dtype. First-order BF16/F32 backward treats packing as
    /// transparent: it multiplies the original cotangent by decoded weights for
    /// dX and the original activation by the cotangent for dW, not packed codes.
    /// Dense F32/F64 use fused multiply-add accumulation. Parallel and vendor
    /// GEMM schedules may differ in floating-point rounding.
    /// Optional `cublaslt`/`hipblaslt` features prefer the corresponding vendor
    /// library when its storage/accumulator mode and layout qualify. BF16 cuBLASLt
    /// permits BF16-rounded split-K partials, as ATen does by default; the matrix
    /// accumulators remain F32. Full-F32 computation retains F32 accumulators.
    /// Tracked execution uses the same Tensor backward compositions.
    /// Arbitrary readable strides/offsets are supported. When K is zero,
    /// the product is zero before adding any bias.
    ///
    /// `bias`, if supplied, must be a dense vector `[N]` in the output
    /// dtype (or autocast-compatible). For dense BF16 products on CPU, CUDA
    /// and HIP, add it in F32 before the final BF16 conversion. This path
    /// requires one owner, supports first-order backward only and rejects
    /// capture. Other products, including encoded weights, add the vector to
    /// the stored result using the ordinary broadcast and gradient rules.
    ///
    /// ```
    /// use clumsy_tensor::Tensor;
    /// # clumsy_runtime::block_on(async {
    /// let a = Tensor::from_slice(&[1f32, 2., 3., 4., 5., 6.], &[2, 3])?;
    /// let b = Tensor::from_slice(&[7f32, 8., 9., 10., 11., 12.], &[3, 2])?;
    /// assert_eq!(a.matmul(&b, None).await?.as_slice::<f32>()?, [58., 64., 139., 154.]);
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// # })?;
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// ```
    pub fn matmul(&self, rhs: &Self, bias: Option<&Self>) -> impl Future<Output = Result<Self>> {
        product(self, rhs, bias)
    }
}

#[cfg_attr(feature = "fastrace", fastrace::trace(name = "clumsy_tensor::nn::matmul"))]
async fn product(lhs: &Tensor, rhs: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    let work = multiply(lhs, rhs, bias);
    if let Some(bias) = bias
        && let Some(description) = crate::capture::if_capture(|| {
            // A broadcast add alone loses the exact column-width check on replay.
            Ok(crate::capture::Description::new(
                "clumsy.nn.matmul_bias",
                1,
                serde_json::json!({}),
                &["lhs", "rhs", "bias"],
                &["output"],
            )
            .with_shape_rule(crate::capture::ShapeRule::Matmul))
        })?
    {
        // Keep the extra capture state out of ordinary model futures.
        return crate::capture::opaque_prepared(description, &[lhs.clone(), rhs.clone(), bias.clone()], work)
            .boxed_local()
            .await;
    }
    work.await
}

async fn multiply(lhs: &Tensor, rhs: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    let dense = lhs.quantization().is_none() && rhs.quantization().is_none();
    if let Some(bias) = bias {
        bias.storage().require_dense("matmul bias")?;
        anyhow::ensure!(
            bias.layout().dims().eq([rhs.dim(-1)?]),
            "matmul requires bias shape [N]"
        );
    }
    if dense && crate::amp::casts_dense_projection(lhs.dtype(), rhs.dtype(), bias.map(Tensor::dtype)) {
        let lhs = lhs.to_dtype(DType::BF16).await?;
        let rhs = rhs.to_dtype(DType::BF16).await?;
        return match bias {
            Some(b) => bias::bf16_matmul_bias(&lhs, &rhs, &b.to_dtype(DType::BF16).await?).await,
            None => default_matmul(&lhs, &rhs).await,
        };
    }
    if let Some(b) = bias {
        anyhow::ensure!(b.dtype() == lhs.dtype(), "matmul bias must match the output dtype");
        if dense && lhs.dtype() == DType::BF16 {
            return bias::bf16_matmul_bias(lhs, rhs, b).await;
        }
        return default_matmul(lhs, rhs).await?.add(b).await;
    }
    default_matmul(lhs, rhs).await
}

fn default_matmul(lhs: &Tensor, rhs: &Tensor) -> impl Future<Output = Result<Tensor>> {
    crate::tuning::observe(crate::tuning::ProfileFamily::Matmul, move || async move {
        let _span = clumsy_gpu_driver::profiling::Span::start(c"clumsy.tensor.matmul", lhs.numel() as u64);
        if lhs.quantization().is_none()
            && rhs.quantization().is_none()
            && matches!(lhs.dtype(), DType::F16 | DType::BF16 | DType::F8E4M3FN | DType::F8E5M2)
        {
            return dense::matmul(lhs, rhs, Gemm::default()).await;
        }
        matmul(lhs, rhs, Gemm::default()).await
    })
}

/// GEMM with an explicit numerical policy. F32/TF32 selects the native MMA
/// kernel when the NVIDIA target and shape qualify. Unsupported MMA
/// geometry/backend uses full-F32 FMA when available.
/// `reduced_accumulator_precision` does not affect F32/F64/BF16.
/// WGPU has no F16 accumulator for F16 or FP8 inputs.
/// Dense F16/BF16/FP8 prefer the enabled vendor library, otherwise custom
/// kernels selected by `clumsy.gemm.mode=Alu|Mma` (default Mma). Mma uses
/// qualified NVIDIA tiles, otherwise ALU. Inputs/output share storage dtype.
/// These modes require the same device and do not support graph capture.
/// First-order backward uses saved storage values and F32 matrix products
/// and batch reductions (F64 for F64 primals or selected F64 gradients), then
/// converts to each input's BF16/F32/F64 gradient dtype. Narrow output
/// cotangents are F32, unless every tracked input of a BF16 GEMM declares a
/// BF16 cotangent, which keeps the output cotangent BF16. Forward rounding
/// is not separately differentiated.
/// Custom TF32 rounds to nearest (ties away on non-strict SM80 through SM89 images,
/// ties to even otherwise); vendor kernels retain their
/// native conversion. Ordinary matching F32/F64 cotangents
/// retain graph backward; new narrow/configurable signatures are first-order.
/// Registered decimals always retain their wider working context; these
/// primitive binary-precision permissions do not reduce decimal precision.
pub async fn gemm(lhs: &Tensor, rhs: &Tensor, operation: Gemm) -> Result<Tensor> {
    if lhs.quantization().is_some() || rhs.quantization().is_some() {
        anyhow::ensure!(
            operation == Gemm::default(),
            "quantized matmul does not support configurable GEMM precision"
        );
        return default_matmul(lhs, rhs).await;
    }
    anyhow::ensure!(lhs.dtype() == rhs.dtype(), "GEMM inputs must share a dtype");
    if matches!(lhs.dtype(), DType::DECIMAL128 | DType::DECIMAL512) {
        return default_matmul(lhs, rhs).await;
    }
    let mode = operation.mode(lhs.dtype()).ok_or(TensorError::UnsupportedOperation {
        operation: "gemm dtype",
        dtype: lhs.dtype(),
    })?;
    #[cfg(feature = "dynamic")]
    if matches!(lhs.device(), crate::DeviceRef::Dynamic(_)) {
        return match mode {
            GemmMode::F32 | GemmMode::F64 => matmul(lhs, rhs, operation).await,
            _ => dense::matmul(lhs, rhs, operation).await,
        };
    }
    match mode {
        GemmMode::F32 | GemmMode::F64 => default_matmul(lhs, rhs).await,
        GemmMode::Tf32 => {
            let optimized = match lhs.device() {
                #[cfg(feature = "cuda")]
                crate::DeviceRef::Cuda(device) => {
                    device.gpu().compute_capability.0 >= 8
                        && lhs.device().same_device(&rhs.device())
                        && !crate::capture::is_active()
                }
                #[cfg(feature = "hip")]
                crate::DeviceRef::Hip(_) => lhs.device().same_device(&rhs.device()) && !crate::capture::is_active(),
                _ => false,
            };
            if optimized {
                dense::matmul(lhs, rhs, operation).await
            } else {
                matmul(lhs, rhs, operation).await
            }
        }
        GemmMode::F16F32 | GemmMode::BF16F32 | GemmMode::F16F16 | GemmMode::FP8F32 | GemmMode::FP8F16 => {
            dense::matmul(lhs, rhs, operation).await
        }
    }
}

fn prepare(lhs: &Tensor, rhs: &Tensor) -> Result<PreparedMatmul, TensorError> {
    PreparedMatmul::new(lhs.layout(), rhs.layout()).map_err(|error| match error {
        PrepareError::Layout(error) => TensorError::Layout(error),
        PrepareError::Rank { lhs, rhs } => TensorError::MatmulRank { lhs, rhs },
        PrepareError::Inner { lhs, rhs } => TensorError::MatmulInner { lhs, rhs },
        PrepareError::Broadcast { axis, lhs, rhs } => TensorError::Broadcast { axis, lhs, rhs },
    })
}

async fn matmul(lhs: &Tensor, rhs: &Tensor, policy: Gemm) -> Result<Tensor> {
    let capture = crate::capture::Attempt::new();
    let result = async {
        let mixed = !lhs.device().same_device(&rhs.device());
        if mixed {
            crate::transfer::check_implicit("matmul", lhs, rhs)?;
        }
        if lhs.quantization().is_none() && rhs.quantization().is_none() && lhs.dtype() != rhs.dtype() {
            return Err(TensorError::DType {
                expected: lhs.dtype(),
                actual: rhs.dtype(),
            }
            .into());
        }
        let prepared = prepare(lhs, rhs)?;
        if lhs.quantization().is_none() && rhs.quantization().is_none() {
            return wide_matmul(lhs, rhs, prepared, policy).await;
        }
        #[cfg(feature = "dynamic")]
        if let crate::DeviceRef::Dynamic(device) = lhs.device() {
            quantized::validate_semantic(lhs, rhs)?;
            let tracked = crate::autograd::recording() && (lhs.requires_grad() || rhs.requires_grad());
            crate::execution::family::output_bytes(prepared.output_layout().numel(), lhs.dtype().size_in_bytes())?;
            // An encoded weight its provider does not multiply decodes on the
            // device and the dense product takes its values, as on every
            // other device.
            let decoded = !crate::execution::dynamic::provider_multiplies(device, lhs, rhs, &prepared, policy)?;
            // Check the product, any decode and required adjoints before
            // transfer and allocation. A provider accepting the semantic
            // product needs neither a shader module nor a native export.
            let admitted = if decoded {
                if tracked {
                    return Err(crate::execution::dynamic::unsupported(
                        device,
                        "tracked decoded matrix product",
                    ));
                }
                quantized::dense_product_offered(device, lhs, rhs)
            } else {
                crate::execution::dynamic::matmul_preflight(device, lhs, rhs, &prepared, policy)
            };
            // What the device declines, the CPU computes when implicit
            // transfers are permitted.
            if let Err(refusal) = admitted {
                return crate::execution::dynamic::last_resort(device, refusal, [lhs, rhs], |inputs| {
                    quantized::matmul(inputs, prepared)
                })
                .await;
            }
            let moved;
            let rhs = if mixed {
                moved = crate::transfer::prepare_input(rhs, lhs.device()).await?;
                moved.as_ref()
            } else {
                rhs
            };
            lhs.device().cooperate().await;
            if decoded {
                return quantized::dense_product(lhs, rhs).await;
            }
            let allocation = match crate::execution::dynamic::matmul(lhs, rhs, &prepared, policy).await {
                Ok(allocation) => allocation,
                // A provider may still decline when it prepares the launch.
                Err(refusal) => {
                    return crate::execution::dynamic::last_resort(device, refusal, [lhs, rhs], |inputs| {
                        quantized::matmul(inputs, prepared)
                    })
                    .await;
                }
            };
            // SAFETY: the semantic backend contract initializes the complete
            // fresh output before successful submission returns. Input guards
            // span preparation/tuning and execution inside dynamic::matmul.
            let output = Tensor::from_storage(
                unsafe { Storage::initialized(lhs.dtype(), allocation) },
                prepared.into_output_layout(),
                0,
            )?;
            crate::capture::binary("clumsy.nn.matmul", lhs, rhs, &output, || {
                crate::capture::ShapeRule::Matmul
            })?;
            return if tracked {
                backward::quantized(output, lhs, rhs)
            } else {
                Ok(output)
            };
        }
        let rhs = if mixed {
            check_mixed_output(lhs, &prepared)?;
            quantized::preflight(lhs, rhs, &prepared)?;
            crate::transfer::prepare_input(rhs, lhs.device()).await?.into_owned()
        } else {
            rhs.clone()
        };
        quantized::matmul([lhs.clone(), rhs], prepared).await
    }
    .await
    .context("matmul");
    capture.finish(result)
}

fn check_mixed_output(lhs: &Tensor, prepared: &PreparedMatmul) -> Result<(), TensorError> {
    crate::execution::family::output_bytes(prepared.output_layout().numel(), lhs.dtype().size_in_bytes())
        .map(|_| ())
        .map_err(|_| TensorError::StorageBounds)
}

// Ordinary wide products and decoded weights share the dense execution
// owner. A decoded F32 pair cannot need codec selection a second time.
async fn wide_matmul(lhs: &Tensor, rhs: &Tensor, prepared: PreparedMatmul, policy: Gemm) -> Result<Tensor> {
    let tracked = backward::tracked(lhs, rhs)?;
    let mixed = !lhs.device().same_device(&rhs.device());
    #[cfg(feature = "dynamic")]
    if let crate::DeviceRef::Dynamic(device) = lhs.device() {
        use crate::execution::dynamic;
        crate::execution::family::output_bytes(prepared.output_layout().numel(), lhs.dtype().size_in_bytes())?;
        let moved;
        let (rhs, result) = match dynamic::matmul_preflight(device, lhs, rhs, &prepared, policy) {
            Ok(()) => {
                moved = crate::transfer::prepare_input(rhs, lhs.device()).await?;
                lhs.device().cooperate().await;
                (&*moved, dynamic::matmul(lhs, &moved, &prepared, policy).await)
            }
            Err(error) => (rhs, Err(error)),
        };
        return match result {
            Ok(allocation) => finish_dense(lhs, rhs, prepared, allocation, tracked),
            Err(refusal) => {
                dynamic::last_resort(device, refusal, [lhs, rhs], async |[lhs, rhs]| {
                    lhs.device().cooperate().await;
                    native_dense(&lhs, &rhs, prepared, false)
                })
                .await
            }
        };
    }
    #[cfg(not(feature = "dynamic"))]
    let _ = policy;
    if mixed {
        check_mixed_output(lhs, &prepared)?;
        match lhs.dtype() {
            DType::F32 => preflight::<f32>(lhs, &prepared)?,
            DType::F64 => preflight::<f64>(lhs, &prepared)?,
            DType::DECIMAL128 => preflight::<clumsy_compute::BigDecimal<3>>(lhs, &prepared)?,
            DType::DECIMAL512 => preflight::<clumsy_compute::BigDecimal<15>>(lhs, &prepared)?,
            dtype => {
                return Err(TensorError::UnsupportedOperation {
                    operation: "matmul",
                    dtype,
                }
                .into());
            }
        }
    }
    let rhs = crate::transfer::prepare_input(rhs, lhs.device()).await?;
    lhs.device().cooperate().await;
    native_dense(lhs, &rhs, prepared, tracked)
}

fn native_dense(lhs: &Tensor, rhs: &Tensor, prepared: PreparedMatmul, tracked: bool) -> Result<Tensor> {
    let allocation = match lhs.dtype() {
        DType::F32 => execute::<f32>(lhs, rhs, &prepared)?,
        DType::F64 => execute::<f64>(lhs, rhs, &prepared)?,
        DType::DECIMAL128 => execute::<clumsy_compute::BigDecimal<3>>(lhs, rhs, &prepared)?,
        DType::DECIMAL512 => execute::<clumsy_compute::BigDecimal<15>>(lhs, rhs, &prepared)?,
        dtype => {
            return Err(TensorError::UnsupportedOperation {
                operation: "matmul",
                dtype,
            }
            .into());
        }
    };
    finish_dense(lhs, rhs, prepared, allocation, tracked)
}

fn finish_dense(
    lhs: &Tensor,
    rhs: &Tensor,
    prepared: PreparedMatmul,
    allocation: Allocation,
    tracked: bool,
) -> Result<Tensor> {
    // SAFETY: the admitted native, CPU or dynamic product initializes the
    // complete fresh output in lhs.dtype(), including when K is zero.
    let storage = unsafe { Storage::initialized(lhs.dtype(), allocation) };
    let output = Tensor::from_storage(storage, prepared.into_output_layout(), 0)?;
    crate::capture::binary("clumsy.nn.matmul", lhs, rhs, &output, || {
        crate::capture::ShapeRule::Matmul
    })?;
    let output = if tracked {
        backward::record(output, lhs, rhs)?
    } else {
        output
    };
    Ok(output)
}

fn preflight<T: TensorElement + MatmulKernel>(lhs: &Tensor, prepared: &PreparedMatmul) -> Result<()> {
    let args = prepared.bind::<T>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut());
    if args.len == 0 || matches!(lhs.device(), crate::DeviceRef::Cpu) {
        return Ok(());
    }
    #[cfg(feature = "cublaslt")]
    if matches!(T::DTYPE, DType::F32 | DType::F64)
        && let crate::DeviceRef::Cuda(device) = lhs.device()
    {
        return device.prepare_cublaslt();
    }
    #[cfg(feature = "hipblaslt")]
    if T::DTYPE == DType::F32
        && let crate::DeviceRef::Hip(device) = lhs.device()
    {
        return device.prepare_hipblaslt();
    }
    #[cfg(any(feature = "cuda", feature = "hip"))]
    {
        lhs.device()
            .to_owned()
            .plan(&clumsy_kernels::NN, &args.kernel(), &args, &())?;
        Ok(())
    }
    #[cfg(not(any(feature = "cuda", feature = "hip")))]
    {
        let _ = prepared;
        Err(TensorError::UnsupportedBackend {
            operation: "automatic matmul transfer",
        }
        .into())
    }
}
fn execute<T: TensorElement + MatmulKernel>(
    lhs: &Tensor,
    rhs: &Tensor,
    prepared: &PreparedMatmul,
) -> Result<Allocation> {
    let bytes = prepared
        .output_layout()
        .numel()
        .checked_mul(size_of::<T>())
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or(TensorError::Layout(LayoutError::ArithmeticOverflow))?;
    let left = lhs.storage().read()?;
    let right = rhs.storage().read()?;
    match (&*left, &*right) {
        (Allocation::Cpu(a), Allocation::Cpu(b)) => {
            let mut output = CpuAllocation::new(bytes, 64)?;
            let args = prepared.bind(
                a.as_ptr().cast::<T>().wrapping_add(lhs.start_offset()),
                b.as_ptr().cast::<T>().wrapping_add(rhs.start_offset()),
                output.as_mut_ptr().cast::<T>(),
            );
            let kernel = args.kernel();
            // SAFETY: `PreparedMatmul::new` derived the packet from both layouts, whose spans lie in their storages;
            // both inputs are T (dtypes checked in `matmul`) and stay borrowed, and `output` is a fresh disjoint
            // allocation of `len` values.
            unsafe {
                kernel.dispatch(args);
            }
            Ok(Allocation::Cpu(output))
        }
        #[cfg(feature = "cuda")]
        (Allocation::Cuda(a), Allocation::Cuda(b)) => {
            use clumsy_kernels::cuda::UseGuard;
            let device = &a.device;
            let stream = device.stream();
            let mut output = crate::CudaAllocation::new(bytes, device)?;
            if bytes == 0 {
                return Ok(Allocation::Cuda(output));
            }
            device.context().bind_to_thread()?;
            let metadata = if prepared.metadata().is_empty() {
                None
            } else {
                Some(
                    device
                        .layout_axes(prepared.metadata())
                        .context("upload matmul batch metadata")?,
                )
            };
            {
                let (left, _left_guard) = a.read();
                let (right, _right_guard) = b.read();
                let (destination, _output_guard) = output.write();
                let (axes, _axes_guard) = match &metadata {
                    Some(data) => data.device_ptr(stream)?,
                    None => (0, UseGuard::empty()),
                };
                let args = prepared
                    .bind(
                        (left + (lhs.start_offset() * size_of::<T>()) as u64) as *const T,
                        (right + (rhs.start_offset() * size_of::<T>()) as u64) as *const T,
                        destination as *mut T,
                    )
                    .with_metadata(axes as *const u64);
                // Keep all access guards through enqueue; the native allocation orders owners'
                // freeing after use, including this temporary metadata allocation.
                #[cfg(feature = "cublaslt")]
                let vendor = if matches!(T::DTYPE, DType::F32 | DType::F64) {
                    // SAFETY: `args` binds the prepared in-bounds operands under the guards above and a fresh disjoint
                    // output on this device; vendor work is stream-ordered, and `false` leaves the whole output to the
                    // kernels below.
                    unsafe { device.gemm_vendor(&args, prepared.metadata(), Gemm::default())? }
                } else {
                    false
                };
                #[cfg(not(feature = "cublaslt"))]
                let vendor = false;
                if vendor {
                } else if T::DTYPE == DType::F32 && args.batch_rank == 0 {
                    use clumsy_compute::memory::Memory;
                    let float = prepared
                        .bind(
                            args.lhs.as_ptr().cast::<f32>(),
                            args.rhs.as_ptr().cast::<f32>(),
                            destination as *mut f32,
                        )
                        .with_metadata(axes as *const u64);
                    // SAFETY: this branch has F32 operands and batch_rank 0; `float` binds the prepared in-bounds
                    // operands under the guards above and a fresh output disjoint from both read-only inputs on this
                    // device.
                    unsafe {
                        device.gemm_f32(&float)?;
                    }
                } else {
                    let allow_f64_tile = T::DTYPE == DType::F64
                        && args.batch_rank == 0
                        && !crate::capture::is_active()
                        && !stream.has_capture_frame()
                        && !stream.is_capturing()?;
                    // SAFETY: the packet's operands and uploaded metadata are in bounds
                    // under the guards above, and the fresh output is disjoint.
                    device.with_module(&clumsy_kernels::NN, |runtime| unsafe {
                        launch_gpu_fallback(runtime, prepared, &args, allow_f64_tile)
                    })?;
                }
            }
            device.context().check_err()?;
            Ok(Allocation::Cuda(output))
        }
        #[cfg(feature = "hip")]
        (Allocation::Hip(a), Allocation::Hip(b)) => {
            use clumsy_kernels::hip::UseGuard;
            let device = &a.device;
            let stream = device.stream();
            let mut output = crate::HipAllocation::new(bytes, device)?;
            if bytes == 0 {
                return Ok(Allocation::Hip(output));
            }
            device.context().bind_to_thread()?;
            let metadata = if prepared.metadata().is_empty() {
                None
            } else {
                Some(
                    device
                        .upload(prepared.metadata())
                        .context("upload matmul batch metadata")?,
                )
            };
            {
                let (left, _left_guard) = a.read();
                let (right, _right_guard) = b.read();
                let (destination, _output_guard) = output.write();
                let (axes, _axes_guard) = match &metadata {
                    Some(data) => data.device_ptr(stream)?,
                    None => (0, UseGuard::empty()),
                };
                let args = prepared
                    .bind(
                        (left + (lhs.start_offset() * size_of::<T>()) as u64) as *const T,
                        (right + (rhs.start_offset() * size_of::<T>()) as u64) as *const T,
                        destination as *mut T,
                    )
                    .with_metadata(axes as *const u64);
                // Keep all access guards through enqueue; the HIP runtime orders owners'
                // freeing after use, including this temporary metadata allocation.
                #[cfg(feature = "hipblaslt")]
                let vendor = if matches!(T::DTYPE, DType::F32 | DType::F64) {
                    // SAFETY: `args` binds the prepared in-bounds operands under the guards above and a fresh disjoint
                    // output on this device; vendor work is stream-ordered, and `false` leaves the whole output to the
                    // kernels below.
                    unsafe { device.gemm_vendor(&args, prepared.metadata(), Gemm::default())? }
                } else {
                    false
                };
                #[cfg(not(feature = "hipblaslt"))]
                let vendor = false;
                if vendor {
                } else if T::DTYPE == DType::F32 && args.batch_rank == 0 {
                    use clumsy_compute::memory::Memory;
                    let float = prepared
                        .bind(
                            args.lhs.as_ptr().cast::<f32>(),
                            args.rhs.as_ptr().cast::<f32>(),
                            destination as *mut f32,
                        )
                        .with_metadata(axes as *const u64);
                    // SAFETY: this branch has F32 operands and batch_rank 0; `float` binds the prepared in-bounds
                    // operands under the guards above and a fresh output disjoint from both read-only inputs on this
                    // device.
                    unsafe {
                        device.gemm_f32(&float)?;
                    }
                } else {
                    let allow_f64_tile = T::DTYPE == DType::F64
                        && args.batch_rank == 0
                        && !crate::capture::is_active()
                        && !stream.has_capture_frame()
                        && !stream.is_capturing()?;
                    // SAFETY: the packet's operands and uploaded metadata are in bounds
                    // under the guards above, and the fresh output is disjoint.
                    device.with_module(&clumsy_kernels::NN, |runtime| unsafe {
                        launch_gpu_fallback(runtime, prepared, &args, allow_f64_tile)
                    })?;
                }
            }
            device.context().check_err()?;
            Ok(Allocation::Hip(output))
        }
        #[cfg(any(feature = "cuda", feature = "hip", feature = "dynamic"))]
        _ => Err(TensorError::BackendMismatch.into()),
    }
}

/// Launches the prepared native fallback while its operand guards remain live.
///
/// # Safety
/// The packet must describe live, in-bounds operands on the runtime's owner,
/// with writable output disjoint from the inputs and metadata. `prepared`
/// must describe the same shapes and strides as `args`.
#[cfg(any(feature = "cuda", feature = "hip"))]
unsafe fn launch_gpu_fallback<T: TensorElement + MatmulKernel>(
    runtime: &mut clumsy_kernels::ModuleRuntime<'_>,
    prepared: &PreparedMatmul,
    args: &clumsy_kernels::nn::arguments::WideMatmulArgs<T>,
    allow_f64_tile: bool,
) -> Result<()> {
    use clumsy_compute::{
        memory::Memory,
        nn::gemm::alu,
    };
    use clumsy_kernels::{
        Probe,
        nn::matmul::{
            GemmLaunch,
            alu::AluMatmulKernel,
            fallback,
        },
    };

    // Keep at least half the tile's rows useful and half a useful 64x64
    // output tile per compute unit. Small batches do not amortize the padded
    // shared work; a batch count alone is not enough parallel output work.
    if T::DTYPE == DType::F32
        && args.batch_rank != 0
        && args.m >= 32
        && u128::from(args.len) >= u128::from(runtime.gpu().compute_unit_count) * 64 * 32
    {
        // Genuine batches retain their independent origins, including zero
        // broadcast strides. The nonbatched tuner and its cache stay separate.
        let float = prepared
            .bind(
                args.lhs.as_ptr().cast::<f32>(),
                args.rhs.as_ptr().cast::<f32>(),
                args.output.as_ptr().cast_mut().cast::<f32>(),
            )
            .with_metadata(args.axes.as_ptr());
        let kernel = fallback::clumsy_gemm_alu_shared64_fma_f32::TYPED;
        if fallback::eligible(&float)
            && let Probe::Eligible((entry, _)) = runtime.probe(&kernel, &float, &())?
        {
            // SAFETY: F32 rebind preserves the prepared batch domains and
            // owner; the planner requires the worker's 256 participants.
            unsafe {
                runtime.launch_resolved(&entry, &float, &())?;
            }
            return Ok(());
        }
    }
    if allow_f64_tile && T::DTYPE == DType::F64 && (alu::tiled::<false, _>(args) || alu::tiled::<true, _>(args)) {
        // DType and the existing guards justify the rebind. Prepared pointers
        // already include each Tensor's start offset.
        let double = prepared
            .bind(
                args.lhs.as_ptr().cast::<f64>(),
                args.rhs.as_ptr().cast::<f64>(),
                args.output.as_ptr().cast_mut().cast::<f64>(),
            )
            .with_metadata(args.axes.as_ptr());
        let kernel = <f64 as AluMatmulKernel>::FULL;
        let work = GemmLaunch::default();
        if let Probe::Eligible((entry, _)) = runtime.probe(&kernel, &double, &work)? {
            // SAFETY: the admitted entry uses the same guarded packet and owner.
            unsafe {
                runtime.launch_resolved(&entry, &double, &work)?;
            }
            return Ok(());
        }
    }
    // Optional entry/resource rejection preserves the established scalar route.
    // Other probe or launch errors propagate instead of submitting a second job.
    // SAFETY: the original packet still satisfies the caller's guarded bounds,
    // disjoint output and execution-owner contract.
    unsafe {
        runtime.launch(&args.kernel(), args, &())?;
    }
    Ok(())
}
