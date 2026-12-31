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
use clumsy_compute::memory::Global;
use clumsy_compute::{
    Scalar,
    TypedKernel,
};
use clumsy_kernels::nn::{
    PreparedMatmul,
    gemm::{
        self,
        GemmArgs,
    },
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
    let prepared = super::prepare(lhs, rhs)?;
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
    execute(lhs, rhs, prepared, operation)
}

#[cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_kernels::gemm::Product as Matrix;

#[cfg(any(feature = "cuda", feature = "hip"))]
pub(super) unsafe fn launch<B: clumsy_kernels::NativeLoader>(
    modules: &std::cell::RefCell<clumsy_kernels::Modules<B>>,
    dense: &std::cell::RefCell<clumsy_kernels::gemm::DenseGemm<B>>,
    product: Matrix,
    prepared: &PreparedMatmul,
) -> Result<()> {
    let mut modules = modules.try_borrow_mut()?;
    // SAFETY: callers retain these exact operands, axes and disjoint output
    // through every launch, including warmups, trials and split reductions.
    let outcome = unsafe {
        dense.try_borrow_mut()?.launch(
            &mut modules,
            product,
            prepared.metadata(),
            crate::tuning::requested_policy(),
        )?
    };
    if let Some(provenance) = outcome {
        crate::tuning::dense_outcome(provenance);
    }
    Ok(())
}

// Single-launch products. BF16 shares one execution path with biased
// products, including the optional second launch on the same stream.
trait Product: TensorElement {
    #[cfg(any(feature = "cuda", feature = "hip"))]
    fn native_matrix(_a: GemmArgs<Self>, _op: Gemm) -> Option<Matrix> {
        None
    }

    fn select(
        matrix: &GemmArgs<Self>,
        op: Gemm,
        #[cfg(any(feature = "cuda", feature = "hip"))] runtime: Option<&mut clumsy_kernels::ModuleRuntime<'_>>,
    ) -> Result<TypedKernel<GemmArgs<Self>>>;
}
macro_rules! product {
    ($ty:ty, |$a:ident, $op:ident, $rt:ident| $body:block $(, $matrix:expr)?) => {
        impl Product for $ty {
            $(#[cfg(any(feature = "cuda", feature = "hip"))]
            fn native_matrix($a: GemmArgs<Self>, $op: Gemm) -> Option<Matrix> {
                $matrix
            })?
            fn select(
                $a: &GemmArgs<Self>,
                $op: Gemm,
                #[cfg(any(feature = "cuda", feature = "hip"))] $rt: Option<&mut clumsy_kernels::ModuleRuntime<'_>>,
            ) -> Result<TypedKernel<GemmArgs<Self>>> $body
        }
    };
}
macro_rules! image {
    ($rt:ident,$fact:ty) => {{
        #[cfg(any(feature = "cuda", feature = "hip"))]
        let image = $rt.map(|r| r.image_fact::<$fact>()).transpose()?;
        #[cfg(not(any(feature = "cuda", feature = "hip")))]
        let image = None;
        image
    }};
}
product!(
    f32,
    |a, op, rt| { Ok(gemm::select_f32(a, op, image!(rt, gemm::F32Image))) },
    op.reduced_precision.then_some(Matrix::Tf32(a))
);
product!(f64, |a, _op, rt| {
    #[cfg(any(feature = "cuda", feature = "hip"))]
    let gpu = rt.map(|r| r.module_gpu()).transpose()?;
    #[cfg(not(any(feature = "cuda", feature = "hip")))]
    let gpu = None;
    Ok(gemm::select_f64(a, gpu.as_ref()))
});
product!(
    crate::F16,
    |a, op, _rt| { Ok(gemm::select_f16(a, op, None)) },
    Some(Matrix::F16(a, op))
);
product!(
    crate::F8E4M3FN,
    |a, op, _rt| {
        let entry = gemm::select_f8e4m3fn(a, op, None).ok_or(TensorError::UnsupportedOperation {
            operation: "FP8 GEMM",
            dtype: Self::DTYPE,
        })?;
        Ok(entry)
    },
    Some(Matrix::E4M3(a, op))
);
product!(
    crate::F8E5M2,
    |a, op, _rt| {
        let entry = gemm::select_f8e5m2(a, op, None).ok_or(TensorError::UnsupportedOperation {
            operation: "FP8 GEMM",
            dtype: Self::DTYPE,
        })?;
        Ok(entry)
    },
    Some(Matrix::E5M2(a, op))
);
product!(clumsy_compute::BigDecimal<3>, |_a, _op, rt| {
    #[cfg(any(feature = "cuda", feature = "hip"))]
    ensure!(rt.is_none(), "decimal matrix products require CPU storage");
    Ok(gemm::clumsy_gemm_decimal128::TYPED)
});
product!(clumsy_compute::BigDecimal<15>, |_a, _op, rt| {
    #[cfg(any(feature = "cuda", feature = "hip"))]
    ensure!(rt.is_none(), "decimal matrix products require CPU storage");
    Ok(gemm::clumsy_gemm_decimal512::TYPED)
});

pub(super) fn preflight(lhs: &Tensor, prepared: &PreparedMatmul) -> Result<()> {
    if prepared.output_layout().is_empty() || matches!(lhs.device(), crate::DeviceRef::Cpu) {
        return Ok(());
    }
    #[cfg(any(feature = "cuda", feature = "hip"))]
    fn check<T: Product>(rt: &mut clumsy_kernels::ModuleRuntime<'_>, p: &PreparedMatmul) -> Result<()> {
        let matrix = p.gemm(core::ptr::null(), core::ptr::null(), core::ptr::null_mut())?;
        let entry = T::select(&matrix, Gemm::default(), Some(rt))?;
        rt.plan(&entry, &matrix, &())?;
        Ok(())
    }
    #[cfg(any(feature = "cuda", feature = "hip"))]
    let plan = |rt: &mut clumsy_kernels::ModuleRuntime<'_>| match lhs.dtype() {
        DType::F32 => check::<f32>(rt, prepared),
        DType::F64 => check::<f64>(rt, prepared),
        dtype => Err(TensorError::UnsupportedOperation {
            operation: "matmul",
            dtype,
        }
        .into()),
    };
    match lhs.device() {
        #[cfg(feature = "cublaslt")]
        crate::DeviceRef::Cuda(device) if matches!(lhs.dtype(), DType::F32 | DType::F64) => device.prepare_cublaslt(),
        #[cfg(feature = "hipblaslt")]
        crate::DeviceRef::Hip(device) if lhs.dtype() == DType::F32 => device.prepare_hipblaslt(),
        #[cfg(feature = "cuda")]
        crate::DeviceRef::Cuda(device) => device.with_module(&clumsy_kernels::NN, plan),
        #[cfg(feature = "hip")]
        crate::DeviceRef::Hip(device) => device.with_module(&clumsy_kernels::NN, plan),
        _ => Err(TensorError::UnsupportedBackend {
            operation: "automatic matmul transfer",
        }
        .into()),
    }
}

pub(super) fn execute(lhs: &Tensor, rhs: &Tensor, prepared: &PreparedMatmul, operation: Gemm) -> Result<Allocation> {
    match lhs.dtype() {
        DType::F32 => submit::<f32>(lhs, rhs, prepared, operation),
        DType::F64 => submit::<f64>(lhs, rhs, prepared, operation),
        DType::BF16 => super::bias::execute(lhs, rhs, None, prepared, operation),
        DType::F16 => submit::<crate::F16>(lhs, rhs, prepared, operation),
        DType::F8E4M3FN => submit::<crate::F8E4M3FN>(lhs, rhs, prepared, operation),
        DType::F8E5M2 => submit::<crate::F8E5M2>(lhs, rhs, prepared, operation),
        DType::DECIMAL128 => submit::<clumsy_compute::BigDecimal<3>>(lhs, rhs, prepared, operation),
        DType::DECIMAL512 => submit::<clumsy_compute::BigDecimal<15>>(lhs, rhs, prepared, operation),
        dtype => Err(TensorError::UnsupportedOperation {
            operation: "matmul",
            dtype,
        }
        .into()),
    }
}

fn submit<T: Product>(lhs: &Tensor, rhs: &Tensor, prepared: &PreparedMatmul, operation: Gemm) -> Result<Allocation> {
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
        ($a:ident,$b:ident,$variant:ident,$allocation:ty,$vendor:literal, $upload:ident) => {{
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
                Some(device.$upload(prepared.metadata())?)
            };
            {
                let (a, _a_guard) = $a.read();
                let (b, _b_guard) = $b.read();
                let (out, _out_guard) = output.write();
                let (axes, _axes_guard) = match &metadata {
                    Some(data) => data.device_ptr(stream)?,
                    None => (0, UseGuard::empty()),
                };
                let mut args = prepared.gemm(
                    (a + lhs.start_offset() as u64 * size_of::<T>() as u64) as *const T,
                    (b + rhs.start_offset() as u64 * size_of::<T>() as u64) as *const T,
                    out as *mut T,
                )?;
                args.axes = Global::new(axes as *const u64);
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
                if !vendor && let Some(product) = T::native_matrix(args, operation) {
                    // SAFETY: guards above cover these views for the complete product.
                    let result = unsafe { launch(device.modules(), device.dense_gemm(), product, prepared) };
                    match result {
                        Err(e)
                            if e.is::<clumsy_kernels::autotune::NoApplicableCandidate>()
                                && matches!(T::DTYPE, DType::F8E4M3FN | DType::F8E5M2) =>
                        {
                            return Err(TensorError::UnsupportedOperation {
                                operation: "FP8 GEMM",
                                dtype: T::DTYPE,
                            }
                            .into());
                        }
                        result => result?,
                    }
                } else if !vendor {
                    device.with_module(&clumsy_kernels::NN, |rt| {
                        let entry = T::select(&args, operation, Some(rt))?;
                        // SAFETY: the packet retains these guarded origins,
                        // the device batch mapping and fresh disjoint output.
                        unsafe {
                            rt.launch(&entry, &args, &())?;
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
            let args = prepared.gemm(
                a.as_ptr().cast::<T>().wrapping_add(lhs.start_offset()),
                b.as_ptr().cast::<T>().wrapping_add(rhs.start_offset()),
                output.as_mut_ptr().cast(),
            )?;
            let kernel = T::select(
                &args,
                operation,
                #[cfg(any(feature = "cuda", feature = "hip"))]
                None,
            )?;
            // SAFETY: `PreparedMatmul::new` derived the packet from both layouts, whose spans lie in their storages;
            // both inputs are T (dtypes checked in `matmul`) and stay borrowed, and the output is fresh and disjoint.
            unsafe {
                kernel.dispatch(args);
            }
            Ok(Allocation::Cpu(output))
        }
        #[cfg(feature = "cuda")]
        (Allocation::Cuda(a), Allocation::Cuda(b)) => {
            native!(a, b, Cuda, crate::CudaAllocation, "cublaslt", layout_axes)
        }
        #[cfg(feature = "hip")]
        (Allocation::Hip(a), Allocation::Hip(b)) => {
            native!(a, b, Hip, crate::HipAllocation, "hipblaslt", upload)
        }
        #[cfg(any(feature = "cuda", feature = "hip", feature = "dynamic"))]
        _ => Err(TensorError::UnsupportedBackend {
            operation: "configurable GEMM",
        }
        .into()),
    }
}
