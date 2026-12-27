//! Direct BLASLt timing: no Tensor dispatch, buffer allocation or plan search in the samples.
use super::{
    Case,
    DType,
    Device,
    HostTensor,
    HostValues,
    Result,
    Tensor,
    Timing,
    compare,
    gpu_samples,
};
use anyhow::{
    Context,
    bail,
    ensure,
};
use clumsy_gpu_driver::{
    GpuBackend,
    Stream,
    blaslt::Matmul,
};
use clumsy_kernels::nn::PreparedMatmul;
use clumsy_tensor::{
    BF16,
    Cast,
    CastImpl,
    F16,
    TensorElement,
};
use std::{
    collections::BTreeMap,
    rc::Rc,
};

struct Product<'a> {
    device: &'a Device,
    case: &'a Case,
    expected: &'a HostTensor,
    timing: &'a Timing,
    lhs: &'a Tensor,
    rhs: &'a Tensor,
}

pub(super) async fn measure(
    device: &Device,
    case: &Case,
    values: &BTreeMap<String, Tensor>,
    expected: &HostTensor,
    timing: &Timing,
) -> Result<Option<(Vec<f64>, Vec<f64>, u64, u64)>> {
    let product = Product {
        device,
        case,
        expected,
        timing,
        lhs: values.get("input").context("missing input")?,
        rhs: values.get("rhs").context("missing rhs")?,
    };
    // SAFETY: run supplies guarded, initialized, disjoint buffers on the handle's own stream.
    let (times, stats) = match device {
        #[cfg(feature = "cublaslt")]
        Device::Cuda(d) => {
            let mut handle = clumsy_gpu_driver::cublaslt::Handle::new(d.stream().clone())?;
            let times = product.run(d.stream(), |args| unsafe { handle.matmul(args) }).await?;
            (times, handle.stats())
        }
        #[cfg(feature = "hipblaslt")]
        Device::Hip(d) => {
            let mut handle = clumsy_gpu_driver::hipblaslt::Handle::new(d.stream().clone())?;
            let times = product.run(d.stream(), |args| unsafe { handle.matmul(args) }).await?;
            (times, handle.stats())
        }
        _ => bail!("no BLASLt adapter for this device"),
    };
    let Some((wall, gpu)) = times else { return Ok(None) };
    ensure!(
        stats.cache_hits == (timing.warmup + timing.samples * timing.iterations) as u64,
        "prepared BLASLt plan was not reused: {stats:?}"
    );
    Ok(Some((wall, gpu, stats.executions, stats.matrices)))
}

impl Product<'_> {
    async fn run<B: GpuBackend>(
        &self,
        stream: &Rc<Stream<B>>,
        enqueue: impl FnMut(&Matmul) -> clumsy_gpu_driver::Result<bool>,
    ) -> Result<Option<(Vec<f64>, Vec<f64>)>> {
        match self.lhs.dtype() {
            DType::F16 => self.run_typed::<B, F16>(stream, enqueue).await,
            DType::BF16 => self.run_typed::<B, BF16>(stream, enqueue).await,
            DType::F32 => self.run_typed::<B, f32>(stream, enqueue).await,
            dtype => bail!("unsupported prepared BLASLt dtype: {dtype:?}"),
        }
    }

    async fn run_typed<B: GpuBackend, T: TensorElement + Default + CastImpl<f32>>(
        &self,
        stream: &Rc<Stream<B>>,
        mut enqueue: impl FnMut(&Matmul) -> clumsy_gpu_driver::Result<bool>,
    ) -> Result<Option<(Vec<f64>, Vec<f64>)>>
    where
        f32: CastImpl<T>,
    {
        let product = PreparedMatmul::new(self.lhs.layout(), self.rhs.layout())?;
        let layout = product.output_layout();
        let t = product.traversal();
        ensure!(t.len != 0 && t.k != 0, "prepared BLASLt requires nonempty matrices");
        ensure!(
            layout.dims().eq(self.expected.shape.iter().copied()),
            "GEMM shape mismatch"
        );
        let (batch_count, batch_strides) = match t.batch_dims {
            [] => (1, [0; 2]),
            &[count] => (count, [t.lhs_batch_strides[0], t.rhs_batch_strides[0]]),
            _ => bail!("prepared BLASLt supports one batch axis"),
        };
        // Upload the contiguous backing matrices, not a packed copy of the view.
        // The descriptor keeps the original strides, including zero for broadcast.
        let rhs = if self.rhs.layout().is_contiguous() {
            self.rhs.clone()
        } else {
            self.rhs.transpose(-2, -1)?
        };
        let a = stream.clone_htod::<T>(&self.lhs.as_slice::<T>()?)?;
        let b = stream.clone_htod::<T>(&rhs.as_slice::<T>()?)?;
        let mut out = stream.clone_htod(&vec![f32::NAN.conv::<T>(); layout.numel()])?;
        let (lhs, _a) = a.device_ptr(stream)?;
        let (rhs, _b) = b.device_ptr(stream)?;
        let descriptor = |output: u64| Matmul {
            lhs: lhs as _,
            rhs: rhs as _,
            output: output as _,
            dtype: T::DTYPE,
            operation: clumsy_compute::nn::Gemm::default(),
            shape: [t.m, t.n, t.k],
            lhs_strides: t.lhs_strides,
            rhs_strides: t.rhs_strides,
            batch_count,
            batch_strides,
        };
        let check = |values: Vec<T>| {
            let actual = HostTensor {
                shape: layout.dims().collect(),
                values: HostValues::floats(&values),
            };
            ensure!(
                compare(self.case, "prepared BLASLt/reference", &actual, self.expected),
                "prepared BLASLt correctness failed"
            );
            Ok::<_, anyhow::Error>(())
        };
        {
            let (dst, _guard) = out.device_ptr_mut(stream)?;
            if !enqueue(&descriptor(dst))? {
                return Ok(None);
            }
        }
        check(stream.clone_dtoh(&out)?)?;
        let times = {
            let (dst, _guard) = out.device_ptr_mut(stream)?;
            let args = descriptor(dst);
            let mut batch = |count| {
                for _ in 0..count {
                    ensure!(enqueue(&args)?, "lost prepared BLASLt route");
                }
                Ok::<_, anyhow::Error>(())
            };
            batch(self.timing.warmup)?;
            self.device.synchronize().await?;
            gpu_samples(stream, self.device, &self.case.name, self.timing.samples, async || {
                batch(self.timing.iterations)
            })
            .await?
        };
        check(stream.clone_dtoh(&out)?)?;
        Ok(Some(times))
    }
}
