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
    PrepareError,
    PreparedMatmul,
    matmul::bias::{
        MatmulBiasArgs,
        clumsy_matmul_bias_bf16,
    },
};

impl Tensor {
    /// Dense BF16 `[..., M, K] * [..., K, N] + bias[N]` on one execution owner.
    /// In [`crate::amp::autocast_bf16`], dense F32 operands are cast to BF16.
    /// Leading matrix dimensions broadcast; arbitrary readable strides and offsets
    /// are supported, including the bias vector. The fresh output is contiguous.
    /// Products accumulate in F32 and bias is added before the BF16 output
    /// conversion. CUDA follows ordinary BF16 matmul's vendor policy, which may
    /// reduce partial products through BF16 before the final bias epilogue.
    /// K=0 broadcasts bias; empty output reads no elements. Unsupported layouts
    /// and CPU/HIP use the shared ordered F32 fallback with one final conversion.
    /// Different reduction algorithms need not produce bit-identical results.
    ///
    /// First-order backward differentiates the logical affine product at saved
    /// BF16 values using F32 contractions (F64 for an F64 input cotangent), then
    /// converts to each declared BF16/F32/F64 cotangent dtype. Output cotangents
    /// follow configurable BF16 matmul: F32 unless all tracked inputs request
    /// BF16. Graph backward, JVP, Taylor propagation and capture are unsupported.
    pub async fn matmul_bias(&self, rhs: &Self, bias: &Self) -> Result<Self> {
        if [self, rhs, bias].iter().all(|x| !x.is_quantized())
            && crate::amp::casts_dense_projection(self.dtype(), rhs.dtype(), Some(bias.dtype()))
        {
            let lhs = self.to_dtype(DType::BF16).await?;
            let rhs = rhs.to_dtype(DType::BF16).await?;
            let bias = bias.to_dtype(DType::BF16).await?;
            return lhs.bf16_matmul_bias(&rhs, &bias).await;
        }
        self.bf16_matmul_bias(rhs, bias).await
    }

    async fn bf16_matmul_bias(&self, rhs: &Self, bias: &Self) -> Result<Self> {
        let inputs = [self, rhs, bias];
        ensure!(
            inputs
                .iter()
                .all(|value| value.dtype() == DType::BF16 && !value.is_quantized()),
            "matmul_bias requires dense BF16 inputs"
        );
        ensure!(
            inputs.iter().all(|value| self.device().same_device(&value.device())),
            "matmul_bias requires the same execution owner"
        );
        let prepared = PreparedMatmul::new(self.layout(), rhs.layout()).map_err(|error| match error {
            PrepareError::Layout(error) => TensorError::Layout(error),
            PrepareError::Rank { lhs, rhs } => TensorError::MatmulRank { lhs, rhs },
            PrepareError::Inner { lhs, rhs } => TensorError::MatmulInner { lhs, rhs },
            PrepareError::Broadcast { axis, lhs, rhs } => TensorError::Broadcast { axis, lhs, rhs },
        })?;
        let output_layout = prepared.output_layout();
        let columns = output_layout.dim(output_layout.rank() - 1);
        ensure!(
            bias.layout().dims().eq([columns]),
            "matmul_bias requires bias shape [N]"
        );
        let tracked = super::backward::tracked(self, rhs)? | super::backward::tracked(self, bias)?;
        crate::capture::reject("matmul_bias capture")?;
        self.device().cooperate().await;
        let allocation = execute(self, rhs, bias, &prepared)?;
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
        record_single(
            output,
            [self.clone(), rhs.clone(), bias.clone()],
            BiasedMatmul,
            gradient,
        )
    }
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
                            .matmul(&grad)
                            .await?
                    }
                    _ => grad,
                };
                let dims = input.layout().dims().collect::<Vec<_>>();
                Contribution::Value(value.sum_to_shape(&dims).await?.to_dtype(dtype).await?)
            } else {
                Contribution::Unrequested
            };
            sink.contribute(index, contribution).await?;
        }
        Ok(())
    }
}
