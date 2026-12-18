//! Configurable dense GEMM; the native selector owns MMA/ALU routing.
use crate::storage::{
    Allocation,
    CpuAllocation,
};
use crate::{
    DType,
    Gemm,
    Result,
    Storage,
    Tensor,
    TensorElement,
    TensorError,
};
use anyhow::ensure;
#[cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_kernels::nn::matmul::GemmLaunch;
use clumsy_kernels::nn::matmul::mma::MmaMatmulKernel;
use clumsy_kernels::nn::{
    PrepareError,
    PreparedMatmul,
};
#[cfg(feature = "dynamic")]
use futures_util::FutureExt;

pub(super) async fn matmul(lhs: &Tensor, rhs: &Tensor, operation: Gemm) -> Result<Tensor> {
    ensure!(
        lhs.quantization().is_none() && rhs.quantization().is_none(),
        "configurable GEMM requires dense inputs"
    );
    ensure!(lhs.dtype() == rhs.dtype(), "GEMM inputs must share a dtype");
    ensure!(
        lhs.device().same_device(&rhs.device()),
        "configurable GEMM requires the same device"
    );
    let tracked = super::backward::tracked(lhs, rhs)?;
    crate::capture::reject("configurable GEMM capture")?;
    let prepared = PreparedMatmul::new(lhs.layout(), rhs.layout()).map_err(|e| match e {
        PrepareError::Layout(e) => TensorError::Layout(e),
        PrepareError::Rank { lhs, rhs } => TensorError::MatmulRank { lhs, rhs },
        PrepareError::Inner { lhs, rhs } => TensorError::MatmulInner { lhs, rhs },
        PrepareError::Broadcast { axis, lhs, rhs } => TensorError::Broadcast { axis, lhs, rhs },
    })?;
    lhs.device().cooperate().await;
    let allocation = match execute_on_owner(lhs, rhs, &prepared, operation).await {
        Ok(allocation) => allocation,
        Err(refusal) => return declined(lhs, rhs, operation, refusal).await,
    };
    // SAFETY: `execute` allocates exactly `numel * size_of::<T>()` output bytes and fully writes them with the vendor
    // GEMM or the selected kernel, synchronously on CPU or enqueued on the owner's stream.
    let output = Tensor::from_storage(
        unsafe { Storage::initialized(lhs.dtype(), allocation) },
        prepared.into_output_layout(),
        0,
    )?;
    let output = if tracked {
        super::backward::configured(output, lhs, rhs)?
    } else {
        output
    };
    Ok(output)
}
/// A product its owner did not compute. What a dynamic device declines, the
/// CPU computes when implicit transfers are permitted; any other failure is
/// the caller's.
async fn declined(lhs: &Tensor, rhs: &Tensor, operation: Gemm, refusal: anyhow::Error) -> Result<Tensor> {
    #[cfg(feature = "dynamic")]
    if let crate::DeviceRef::Dynamic(device) = lhs.device() {
        return crate::execution::dynamic::last_resort(device, refusal, [lhs, rhs], async |[lhs, rhs]| {
            matmul(&lhs, &rhs, operation).await
        })
        .await;
    }
    #[cfg(not(feature = "dynamic"))]
    let _ = (lhs, rhs, operation);
    Err(refusal)
}
async fn execute_on_owner(
    lhs: &Tensor,
    rhs: &Tensor,
    prepared: &PreparedMatmul,
    operation: Gemm,
) -> Result<Allocation> {
    #[cfg(feature = "dynamic")]
    if matches!(lhs.device(), crate::DeviceRef::Dynamic(_)) {
        // Boxed, so a native owner's matmul does not carry the provider's launch state.
        return crate::execution::dynamic::matmul(lhs, rhs, prepared, operation)
            .boxed_local()
            .await;
    }
    match lhs.dtype() {
        DType::F32 => execute::<f32>(lhs, rhs, prepared, operation),
        DType::F16 => execute::<crate::F16>(lhs, rhs, prepared, operation),
        DType::BF16 => execute::<crate::BF16>(lhs, rhs, prepared, operation),
        DType::F8E4M3FN => execute::<crate::F8E4M3FN>(lhs, rhs, prepared, operation),
        DType::F8E5M2 => execute::<crate::F8E5M2>(lhs, rhs, prepared, operation),
        dtype => Err(TensorError::UnsupportedOperation {
            operation: "configurable GEMM",
            dtype,
        }
        .into()),
    }
}

fn execute<T: TensorElement + MmaMatmulKernel>(
    lhs: &Tensor,
    rhs: &Tensor,
    prepared: &PreparedMatmul,
    operation: Gemm,
) -> Result<Allocation> {
    let bytes = prepared
        .output_layout()
        .numel()
        .checked_mul(size_of::<T>())
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or(TensorError::StorageBounds)?;
    let left = lhs.storage().read()?;
    let right = rhs.storage().read()?;
    #[cfg(any(feature = "cuda", feature = "hip"))]
    macro_rules! native {
        ($a:ident,$b:ident,$variant:ident,$allocation:ty,$vendor:literal) => {{
            use clumsy_gpu_driver::UseGuard;
            let device = &$a.device;
            let stream = device.stream();
            let mut output = <$allocation>::new(bytes, device)?;
            if bytes == 0 {
                return Ok(Allocation::$variant(output));
            }
            device.context().bind_to_thread()?;
            let metadata = if prepared.metadata().is_empty() {
                None
            } else {
                Some(stream.clone_htod(prepared.metadata())?)
            };
            {
                let (a, _a_guard) = $a.read();
                let (b, _b_guard) = $b.read();
                let (out, _out_guard) = output.write();
                let (axes, _axes_guard) = match &metadata {
                    Some(data) => data.device_ptr(stream)?,
                    None => (0, UseGuard::empty()),
                };
                let args = prepared
                    .bind(
                        (a + lhs.start_offset() as u64 * size_of::<T>() as u64) as *const T,
                        (b + rhs.start_offset() as u64 * size_of::<T>() as u64) as *const T,
                        out as *mut T,
                    )
                    .with_metadata(axes as *const u64);
                let vendor = {
                    #[cfg(feature=$vendor)]
                    {
                        // SAFETY: `args` binds the prepared in-bounds operands under the guards above and a fresh
                        // disjoint output on this device; `false` leaves the whole output to the selected kernel.
                        unsafe { device.gemm_vendor(&args, prepared.metadata(), operation)? }
                    }
                    #[cfg(not(feature=$vendor))]
                    {
                        false
                    }
                };
                if !vendor {
                    device.with_module(&clumsy_kernels::NN, |runtime| {
                        let selected =
                            runtime
                                .dense_kernel(&args, operation)?
                                .ok_or(TensorError::UnsupportedOperation {
                                    operation: "configurable GEMM",
                                    dtype: T::DTYPE,
                                })?;
                        use clumsy_kernels::nn::matmul::MatmulChoice;
                        let work = GemmLaunch::default();
                        // SAFETY: the operands are in bounds under the guards above,
                        // and the selected entry writes to a fresh, disjoint output.
                        unsafe {
                            match selected {
                                MatmulChoice::NarrowMma { kernel, args } => runtime.launch(&kernel, &args, &work)?,
                                MatmulChoice::Mma { kernel, .. } | MatmulChoice::Alu(kernel) => {
                                    runtime.launch(&kernel, &args, &work)?
                                }
                            };
                        }
                        Ok(())
                    })?;
                }
            }
            device.context().check_err()?;
            Ok(Allocation::$variant(output))
        }};
    }
    match (&*left, &*right) {
        (Allocation::Cpu(a), Allocation::Cpu(b)) => {
            let mut output = CpuAllocation::new(bytes, 64)?;
            let args = prepared.bind(
                a.as_ptr().cast::<T>().wrapping_add(lhs.start_offset()),
                b.as_ptr().cast::<T>().wrapping_add(rhs.start_offset()),
                output.as_mut_ptr().cast(),
            );
            let kernel = T::alu_kernel(operation).ok_or(TensorError::UnsupportedOperation {
                operation: "configurable GEMM",
                dtype: T::DTYPE,
            })?;
            // SAFETY: `PreparedMatmul::new` derived the packet from both layouts, whose spans lie in their storages;
            // both inputs are T (dtypes checked in `matmul`) and stay borrowed, and the output is fresh and disjoint.
            unsafe {
                kernel.dispatch(args);
            }
            Ok(Allocation::Cpu(output))
        }
        #[cfg(feature = "cuda")]
        (Allocation::Cuda(a), Allocation::Cuda(b)) => {
            native!(a, b, Cuda, crate::CudaAllocation, "cublaslt")
        }
        #[cfg(feature = "hip")]
        (Allocation::Hip(a), Allocation::Hip(b)) => {
            native!(a, b, Hip, crate::HipAllocation, "hipblaslt")
        }
        #[cfg(any(feature = "cuda", feature = "hip", feature = "dynamic"))]
        _ => Err(TensorError::UnsupportedBackend {
            operation: "configurable GEMM",
        }
        .into()),
    }
}
