//! BF16 affine boundary, shared across execution owners.
use crate::{
    BF16,
    DType,
    Result,
    Storage,
    Tensor,
    TensorError,
    operation::{
        Contribution,
        GradientSink,
        record::{
            SingleRule,
            record_single,
        },
    },
    storage::{
        Allocation,
        CpuAllocation,
    },
};
use anyhow::ensure;
use clumsy_compute::memory::Global;
use clumsy_kernels::nn::{
    PreparedMatmul,
    matmul::bias::{
        MatmulBiasArgs,
        clumsy_matmul_bias_bf16,
    },
};

pub(super) async fn bf16_matmul_bias(lhs: &Tensor, rhs: &Tensor, bias: &Tensor) -> Result<Tensor> {
    let inputs = [lhs, rhs, bias];
    ensure!(
        inputs
            .iter()
            .all(|value| value.dtype() == DType::BF16 && value.quantization().is_none()),
        "matmul_bias requires dense BF16 inputs"
    );
    ensure!(
        inputs.iter().all(|value| lhs.device().same_device(&value.device())),
        "matmul_bias requires the same execution owner"
    );
    let prepared = super::prepare(lhs, rhs)?;
    let output_layout = prepared.output_layout();
    let columns = output_layout.dim(output_layout.rank() - 1);
    ensure!(
        bias.layout().dims().eq([columns]),
        "matmul_bias requires bias shape [N]"
    );
    let tracked = super::backward::tracked(lhs, rhs)? | super::backward::tracked(lhs, bias)?;
    crate::capture::reject("matmul_bias capture")?;
    lhs.device().cooperate().await;
    let allocation = execute(lhs, rhs, bias, &prepared)?;
    // SAFETY: execute fully initializes each BF16 output, synchronously on
    // CPU or in stream order on the owner, including empty and K=0 products.
    let output = Tensor::from_storage(
        unsafe { Storage::initialized(DType::BF16, allocation) },
        prepared.into_output_layout(),
        0,
    )?;
    if !tracked {
        return Ok(output);
    }
    let narrow = inputs.iter().all(|value| {
        value
            .gradient_spec()
            .is_none_or(|gradient| gradient.dtype() == DType::BF16)
    });
    let gradient = if narrow {
        crate::spec::services::<BF16>()
    } else {
        crate::spec::services::<f32>()
    };
    record_single(output, [lhs.clone(), rhs.clone(), bias.clone()], BiasedMatmul, gradient)
}

fn execute(lhs: &Tensor, rhs: &Tensor, bias: &Tensor, prepared: &PreparedMatmul) -> Result<Allocation> {
    let bytes = prepared
        .output_layout()
        .numel()
        .checked_mul(size_of::<BF16>())
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or(TensorError::StorageBounds)?;
    let left = lhs.storage().read()?;
    let right = rhs.storage().read()?;
    let biases = bias.storage().read()?;
    #[cfg(any(feature = "cuda", feature = "hip"))]
    macro_rules! native {
        ($a:ident, $b:ident, $c:ident, $variant:ident, $allocation:ty) => {{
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
                let (c, _c_guard) = $c.read();
                let (out, _out_guard) = output.write();
                let (axes, _axes_guard) = match &metadata {
                    Some(data) => data.device_ptr(stream)?,
                    None => (0, UseGuard::empty()),
                };
                let args = MatmulBiasArgs {
                    product: prepared
                        .bind(
                            (a + lhs.start_offset() as u64 * 2) as *const BF16,
                            (b + rhs.start_offset() as u64 * 2) as *const BF16,
                            out as *mut BF16,
                        )
                        .with_metadata(axes as *const u64),
                    bias: Global::new((c + bias.start_offset() as u64 * 2) as *const BF16),
                    bias_stride: bias.layout().stride(0) as u64,
                };
                // SAFETY: validated layouts bind same-owner guarded inputs and
                // a fresh disjoint output; the prepared metadata is unchanged.
                if !unsafe { vendor(lhs.device(), &args, prepared.metadata())? } {
                    let mut modules = device.modules().borrow_mut();
                    // SAFETY: each output has one writer; the shared kernel reads
                    // only the validated matrix and bias spans under these guards.
                    unsafe {
                        modules.launch(&clumsy_kernels::NN, stream, &clumsy_matmul_bias_bf16::TYPED, &args, &())?;
                    }
                }
            }
            device.context().check_err()?;
            Ok(Allocation::$variant(output))
        }};
    }
    match (&*left, &*right, &*biases) {
        (Allocation::Cpu(a), Allocation::Cpu(b), Allocation::Cpu(c)) => {
            let mut output = CpuAllocation::new(bytes, 64)?;
            let args = MatmulBiasArgs {
                product: prepared.bind(
                    a.as_ptr().cast::<BF16>().wrapping_add(lhs.start_offset()),
                    b.as_ptr().cast::<BF16>().wrapping_add(rhs.start_offset()),
                    output.as_mut_ptr().cast(),
                ),
                bias: Global::new(c.as_ptr().cast::<BF16>().wrapping_add(bias.start_offset())),
                bias_stride: bias.layout().stride(0) as u64,
            };
            // SAFETY: inputs remain borrowed over validated readable spans and
            // output is a fresh, disjoint allocation of exactly len BF16 values.
            unsafe {
                clumsy_matmul_bias_bf16::TYPED.dispatch(args);
            }
            Ok(Allocation::Cpu(output))
        }
        #[cfg(feature = "cuda")]
        (Allocation::Cuda(a), Allocation::Cuda(b), Allocation::Cuda(c)) => {
            native!(a, b, c, Cuda, crate::CudaAllocation)
        }
        #[cfg(feature = "hip")]
        (Allocation::Hip(a), Allocation::Hip(b), Allocation::Hip(c)) => {
            native!(a, b, c, Hip, crate::HipAllocation)
        }
        #[cfg(any(feature = "cuda", feature = "hip", feature = "dynamic"))]
        _ => Err(TensorError::UnsupportedBackend {
            operation: "matmul_bias",
        }
        .into()),
    }
}

#[cfg(any(feature = "cuda", feature = "hip"))]
unsafe fn vendor(owner: crate::DeviceRef<'_>, args: &MatmulBiasArgs, metadata: &[u64]) -> Result<bool> {
    let _ = (args, metadata);
    match owner {
        #[cfg(feature = "cublaslt")]
        crate::DeviceRef::Cuda(device) if args.bias_stride == 1 => {
            use clumsy_compute::memory::Memory;
            // SAFETY: the caller holds matrix/bias/output guards through enqueue,
            // and this branch supplies the packed bias required by the vendor.
            unsafe { device.gemm_vendor_bias(&args.product, args.bias.as_ptr(), metadata) }
        }
        _ => Ok(false),
    }
}

#[derive(Debug)]
struct BiasedMatmul;
impl SingleRule<3> for BiasedMatmul {
    fn key(&self) -> &'static str {
        "clumsy.nn.matmul_bias"
    }
    fn names(&self) -> &'static [&'static str] {
        &["lhs", "rhs", "bias"]
    }
    async fn backward(
        &self,
        [lhs, rhs, bias]: &[Tensor; 3],
        _: &Tensor,
        grad: &Tensor,
        sink: &mut GradientSink<'_>,
    ) -> Result<()> {
        let needed = sink.needed::<3>()?;
        for (index, input) in [lhs, rhs, bias].into_iter().enumerate() {
            let contribution = if needed[index] {
                let dtype = input.backprop().expect("requested tracked input").gradient.dtype;
                let work = if dtype == DType::F64 { DType::F64 } else { DType::F32 };
                let grad = grad.detach().to_dtype(work).await?;
                let value = match index {
                    0 => {
                        let weight = super::backward::transpose_as(rhs, &grad, false).await?;
                        super::backward::activation_gradient(&grad, &weight).await?
                    }
                    1 => {
                        super::backward::transpose_as(lhs, &grad, true)
                            .await?
                            .matmul(&grad, None)
                            .await?
                    }
                    _ => grad,
                };
                let dims = input.layout().dims().collect::<Vec<_>>();
                Contribution::Value(
                    crate::reduce::sum_to_shape(&value, &dims)
                        .await?
                        .to_dtype(dtype)
                        .await?,
                )
            } else {
                Contribution::Unrequested
            };
            sink.contribute(index, contribution).await?;
        }
        Ok(())
    }
}
