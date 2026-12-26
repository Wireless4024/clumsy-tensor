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
) -> Result<Option<(Vec<f64>, Vec<f64>, u64)>> {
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
    Ok(Some((wall, gpu, stats.executions)))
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
        let [m, k] = matrix(self.lhs)?;
        let [inner, n] = matrix(self.rhs)?;
        ensure!(k == inner && self.expected.shape == [m, n], "GEMM shape mismatch");
        let strides: Vec<_> = self.rhs.layout().strides().collect();
        let (rhs, rhs_strides) = if strides == [1, k] {
            (self.rhs.permute([1, 0])?, [1, k as u64])
        } else {
            ensure!(strides == [n, 1], "unsupported weight layout");
            (self.rhs.clone(), [n as u64, 1])
        };
        ensure!(self.lhs.layout().strides().eq([k, 1]), "expected row-major input");
        let a = stream.clone_htod::<T>(&self.lhs.as_slice::<T>()?)?;
        let b = stream.clone_htod::<T>(&rhs.as_slice::<T>()?)?;
        let elements = m.checked_mul(n).context("output size overflow")?;
        let mut out = stream.clone_htod(&vec![f32::NAN.conv::<T>(); elements])?;
        let (lhs, _a) = a.device_ptr(stream)?;
        let (rhs, _b) = b.device_ptr(stream)?;
        let descriptor = |output: u64| Matmul {
            lhs: lhs as _,
            rhs: rhs as _,
            output: output as _,
            dtype: T::DTYPE,
            operation: clumsy_compute::nn::Gemm::default(),
            shape: [m as u64, n as u64, k as u64],
            lhs_strides: [k as u64, 1],
            rhs_strides,
            batch_count: 1,
            batch_strides: [0; 2],
        };
        let check = |values: Vec<T>| {
            let actual = HostTensor {
                shape: vec![m, n],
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

fn matrix(tensor: &Tensor) -> Result<[usize; 2]> {
    let mut dims = tensor.layout().dims();
    match (dims.next(), dims.next(), dims.next()) {
        (Some(m), Some(n), None) if m > 0 && n > 0 => Ok([m, n]),
        _ => bail!("prepared BLASLt requires nonempty matrices"),
    }
}
