//! Explicit FP8 operand GEMM with dense activation/output boundaries.
use crate::storage::{
    Allocation,
    CpuAllocation,
};
use crate::{
    DType,
    Fp8Scale,
    QuantizedFormat,
    Result,
    Storage,
    Tensor,
    TensorElement,
    TensorMut,
};
use anyhow::ensure;
use clumsy_compute::Cast;
use clumsy_compute::encoding::{
    ScaledF8E4M3FN,
    ScaledF8E5M2,
};
#[cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_compute::memory::Global;
#[cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_kernels::NN;
use clumsy_kernels::nn::{
    PreparedMatmul,
    gemm::{
        Fp8Scales,
        ScaledFp8,
        ScaledFp8Args,
    },
};

/// Multiply dense F32/F16/BF16 activations by scaled E4M3FN/E5M2 weights
/// using FP8 operands and F32 accumulation. The activation is quantized once
/// at this boundary, using the weight's FP8 format and `activation_scale`.
/// Output retains the activation dtype; the weight allocation stays encoded.
///
/// Both operands use their raw FP8 values, independently of the RHS working
/// decode dtype. The custom kernel starts each K32 product with zero; its F32
/// partial joins an F32 sum. Block operands fold four K32 partials per K128
/// group, apply that group's activation then weight scale, and join the F32
/// total. Tensorwide and full-row operands apply their scales once at the end.
/// Native FP8 instructions may use
/// reduced precision inside that partial; F32 accumulation does not promise
/// equality to a scalar F32 dot product. Scale application evaluates
/// `(sum * activation_decode_scale) * weight_decode_scale`, then narrows
/// once to the output dtype. AMDGPU may combine the last F32 multiply and
/// F16 conversion (see [`crate::F16::from_f32`]). F32 overflow/underflow at either
/// multiplication still applies. This differs from weight-only `matmul`,
/// which preserves dense activations and rounds each decoded weight.
/// Enabled cublaslt/hipblaslt features prefer the vendor library for supported
/// tensorwide layouts and types, using its F32 accumulation/scaling policy. Vendor
/// reduction/rounding need not be bit-identical to the custom kernel. A
/// vendor may combine the scales, so extreme scales can underflow/overflow
/// differently from the ordered custom epilogue.
///
/// Inputs require the same execution owner. Tensorwide logical views, batch
/// broadcast and partial tiles are supported. DynamicRows pairs full-K row
/// activation scales with tensor-scaled E4M3FN weights, using the custom
/// kernel. AbsMax and Value retain the tensorwide E4M3FN/E5M2 policy.
/// Block weights require
/// DynamicGroups activations, W.T physical strides and a K128-aligned origin
/// within each original row; batch offsets preserve physical row boundaries.
/// Dense activation views are encoded contiguously. The same algorithm runs on FP8 matrix
/// instructions where the loaded image has them and through the software matrix adapter elsewhere.
/// First-order backward uses the saved rounded activation and encoded weights
/// reconstructed in F32, with identity STE to the original logical inputs.
/// Scale metadata and forward accumulation/rounding are not differentiated.
/// Output cotangents are F32; input cotangents may be BF16 or F32. Higher-order
/// derivatives and forward-recipe capture are unsupported. `no_grad` avoids
/// retaining the encoded activation for backward.
#[cfg_attr(feature = "fastrace", fastrace::trace(name = "clumsy_tensor::nn::matmul_fp8"))]
pub async fn scaled_mm(lhs: &Tensor, rhs: &Tensor, activation_scale: Fp8Scale) -> Result<Tensor> {
    lhs.storage().require_dense("FP8 matmul activation")?;
    ensure!(
        matches!(lhs.dtype(), DType::F32 | DType::F16 | DType::BF16),
        "FP8 matmul activation/output must be F32, F16 or BF16"
    );
    match rhs.quantization() {
        Some(QuantizedFormat::ScaledF8E4M3FN) => {
            ensure!(
                !matches!(activation_scale, Fp8Scale::DynamicGroups),
                "tensor-scaled E4M3FN weights require AbsMax, Value or DynamicRows activation scaling"
            );
        }
        Some(QuantizedFormat::ScaledF8E5M2) => {
            ensure!(
                matches!(activation_scale, Fp8Scale::AbsMax | Fp8Scale::Value(_)),
                "tensor-scaled E5M2 weights require AbsMax or Value activation scaling"
            );
        }
        Some(QuantizedFormat::BlockScaledF8E4M3FN(layout)) => {
            ensure!(
                layout.grid == clumsy_compute::encoding::Fp8Grid::Cell128
                    && matches!(activation_scale, Fp8Scale::DynamicGroups),
                "block FP8 weights require 128x128 scales and DynamicGroups activations"
            );
            let rank = rhs.layout().rank();
            ensure!(rank >= 2, "block FP8 weights require transposed matrix axes");
            let columns = layout.columns as usize;
            if rhs.numel() != 0 {
                let strides: Vec<_> = rhs.layout().strides().collect();
                let k = rhs.layout().dim(rank - 2);
                ensure!(
                    columns != 0
                        && strides[rank - 2] == 1
                        && strides[rank - 1] == columns
                        && strides[..rank - 2].iter().all(|s| s.is_multiple_of(columns))
                        && (rhs.start_offset() % columns).is_multiple_of(128)
                        && rhs.start_offset() % columns + k <= columns,
                    "block FP8 GEMM requires W.T physical strides and a K128-aligned origin within each original row"
                );
            }
        }
        _ => anyhow::bail!("FP8 matmul requires encoded E4M3FN or E5M2 weights"),
    }
    ensure!(
        lhs.device().same_device(&rhs.device()),
        "FP8 matmul requires the same execution owner"
    );
    if let Fp8Scale::Value(scale) = activation_scale {
        ensure!(
            scale.is_finite() && scale > 0.,
            "FP8 activation decode scale must be positive and finite"
        );
    }
    let tracked = super::backward::fp8_tracked(lhs, rhs)?;
    crate::capture::reject("FP8 matmul forward-recipe capture")?;
    let prepared = PreparedMatmul::new(lhs.layout(), rhs.layout())?;
    let dims = prepared.output_layout().dims().collect::<Vec<_>>();
    let empty = prepared.output_layout().numel() == 0 || lhs.layout().dim(lhs.layout().rank() - 1) == 0;
    let (output, activation) = crate::no_grad(async {
        lhs.device().cooperate().await;
        macro_rules! execute {
            ($ty:ty) => {{
                if empty {
                    let output = TensorMut::full(0f32.conv::<$ty>(), &dims, &lhs.device().to_owned())
                        .await?
                        .into_tensor();
                    Ok::<_, anyhow::Error>((output, None))
                } else {
                    let (output, activation) = match rhs.quantization() {
                        Some(QuantizedFormat::ScaledF8E5M2) => {
                            multiply::<crate::F8E5M2, $ty>(lhs, rhs, activation_scale).await?
                        }
                        _ => multiply::<crate::F8E4M3FN, $ty>(lhs, rhs, activation_scale).await?,
                    };
                    Ok((output, Some(activation)))
                }
            }};
        }
        match lhs.dtype() {
            DType::F32 => execute!(f32),
            DType::F16 => execute!(crate::F16),
            DType::BF16 => execute!(crate::BF16),
            _ => unreachable!("validated FP8 activation"),
        }
    })
    .await?;
    if tracked {
        return super::backward::fp8(output, lhs, rhs, activation);
    }
    drop(activation);
    Ok(output)
}

async fn multiply<A: TensorElement, T: TensorElement>(
    lhs: &Tensor,
    rhs: &Tensor,
    activation_scale: Fp8Scale,
) -> Result<(Tensor, Tensor)>
where
    ScaledFp8Args<A, T>: ScaledFp8,
{
    let activation = match rhs.quantization().expect("validated FP8 RHS") {
        QuantizedFormat::ScaledF8E4M3FN => {
            if matches!(activation_scale, Fp8Scale::DynamicRows) {
                crate::quantized::quantize_fp8_rowwise(lhs).await?
            } else {
                crate::quantized::quantize_with::<ScaledF8E4M3FN>(lhs, activation_scale).await?
            }
        }
        QuantizedFormat::ScaledF8E5M2 => crate::quantized::quantize_with::<ScaledF8E5M2>(lhs, activation_scale).await?,
        QuantizedFormat::BlockScaledF8E4M3FN(_) => crate::quantized::quantize_fp8_groupwise(lhs).await?,
        _ => unreachable!("validated FP8 RHS"),
    };
    // Encoding makes activation storage contiguous; prepare its actual strides.
    let prepared = PreparedMatmul::new(activation.layout(), rhs.layout())?;
    lhs.device().cooperate().await;
    let allocation = execute::<A, T>(&activation, rhs, &prepared)?;
    // SAFETY: empty outputs and k = 0 took the zero-fill branch, so the nonempty FP8 GEMM in `execute` writes all
    // `numel * size_of::<T>()` bytes, synchronously on CPU or enqueued on the owner's stream.
    let output = Tensor::from_storage(
        unsafe { Storage::initialized(T::DTYPE, allocation) },
        prepared.into_output_layout(),
        0,
    )?;
    Ok((output, activation))
}

fn execute<A: TensorElement, T: TensorElement>(
    lhs: &Tensor,
    rhs: &Tensor,
    prepared: &PreparedMatmul,
) -> Result<Allocation>
where
    ScaledFp8Args<A, T>: ScaledFp8,
{
    let format = rhs.quantization().expect("validated FP8 RHS");
    let lhs_format = lhs.quantization().expect("encoded FP8 activation");
    let bind = |left: *const u8, right: *const u8, output: *mut T| -> Result<ScaledFp8Args<A, T>> {
        let (a, lhs) = Fp8Scales::operand(left, lhs_format, lhs.start_offset())?;
        let (b, rhs) = Fp8Scales::operand(right, format, rhs.start_offset())?;
        Ok(ScaledFp8Args {
            gemm: prepared.gemm(a, b, output)?,
            lhs,
            rhs,
        })
    };
    let bytes = prepared
        .output_layout()
        .numel()
        .checked_mul(size_of::<T>())
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or(crate::TensorError::StorageBounds)?;
    let left = lhs.storage().read_encoded()?;
    let right = rhs.storage().read_encoded()?;
    #[cfg(any(feature = "cuda", feature = "hip"))]
    macro_rules! native {
        ($a:ident,$b:ident,$variant:ident,$allocation:ty,$vendor:literal) => {{
            let device = &$a.device;
            let stream = device.stream();
            let mut output = <$allocation>::new(bytes, device)?;
            if bytes == 0 {
                return Ok(Allocation::$variant(output));
            }
            {
                let (a, _a_guard) = $a.read();
                let (b, _b_guard) = $b.read();
                let (out, _out_guard) = output.write();
                let mut args = bind(a as *const u8, b as *const u8, out as *mut T)?;
                let used_vendor = {
                    #[cfg(feature = $vendor)]
                    {
                        // SAFETY: `bind` bound the payload and scale pointers of both encodings under the guards
                        // above and a fresh disjoint output; `false` leaves the whole output to the custom kernel.
                        unsafe { device.gemm_vendor_fp8(&args, prepared.metadata(), format)? }
                    }
                    #[cfg(not(feature = $vendor))]
                    {
                        false
                    }
                };
                if !used_vendor {
                    use clumsy_gpu_driver::UseGuard;
                    let metadata = if prepared.metadata().is_empty() {
                        None
                    } else {
                        Some(stream.clone_htod(prepared.metadata())?)
                    };
                    let (axes, _axes_guard) = match &metadata {
                        Some(data) => data.device_ptr(stream)?,
                        None => (0, UseGuard::empty()),
                    };
                    args.gemm.axes = Global::new(axes as *const u64);
                    let mut modules = device.modules().borrow_mut();
                    let image =
                        modules.image_fact::<clumsy_kernels::nn::gemm::ScaledFp8Image<ScaledFp8Args<A, T>>>(&NN)?;
                    let kernel = args
                        .select(Some(image))
                        .ok_or_else(|| anyhow::anyhow!("no matching scaled FP8 GEMM in the loaded image"))?;
                    // SAFETY: `kernel` matches the RHS format and `multiply` encoded the activation for it;
                    // `scaled_mm` checked K128 block alignment, both views lie in their encoded storages, the output
                    // is fresh, and guards outlive the enqueue.
                    unsafe {
                        modules.launch(&NN, stream, &kernel, &args, &())?;
                    }
                }
            }
            device.context().check_err()?;
            Ok(Allocation::$variant(output))
        }};
    }
    match (&*left, &*right) {
        (Allocation::Cpu(a), Allocation::Cpu(b)) => {
            let mut output = CpuAllocation::new(bytes, 64)?;
            let args = bind(a.as_ptr().cast(), b.as_ptr().cast(), output.as_mut_ptr().cast())?;
            let kernel = args.select(None).expect("registered scaled FP8 output type");
            // SAFETY: `kernel` matches the RHS format and `multiply` encoded the activation for it; `scaled_mm`
            // checked K128 block alignment, both views lie in their borrowed encoded storages, and the output is fresh.
            unsafe {
                kernel.dispatch(args);
            }
            Ok(Allocation::Cpu(output))
        }
        #[cfg(feature = "cuda")]
        (Allocation::Cuda(a), Allocation::Cuda(b)) => native!(a, b, Cuda, crate::CudaAllocation, "cublaslt"),
        #[cfg(feature = "hip")]
        (Allocation::Hip(a), Allocation::Hip(b)) => native!(a, b, Hip, crate::HipAllocation, "hipblaslt"),
        #[cfg(any(feature = "cuda", feature = "hip", feature = "dynamic"))]
        _ => Err(crate::TensorError::UnsupportedBackend {
            operation: "FP8 matmul",
        }
        .into()),
    }
}
