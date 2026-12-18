//! Bind the dense row and the activation pack to the same projection scope.
use super::{
    Allocation,
    CpuAllocation,
    ProjectionInput,
};
use crate::{
    BF16,
    DType,
    Result,
    Storage,
    StorageFormat,
    Tensor,
    TensorError,
};
use clumsy_compute::{
    memory::Global,
    nn::quantized::ggml::OperandLayout,
};
use clumsy_kernels::reduce::rms_vector::{
    RmsVectorArgs,
    clumsy_rmsnorm_bf16_q8_1,
};

impl ProjectionInput {
    /// Normalize in F32 with a final cast to the input dtype. Eligible BF16
    /// decode rows prepare the shared Q8 activation in the same pass; all
    /// other inputs use ordinary differentiable RMS normalization.
    pub async fn rms_norm(input: &Tensor, weight: &Tensor, epsilon: f32) -> Result<Self> {
        if let Some(prepared) = packed_rms(input, weight, epsilon).await? {
            return Ok(prepared);
        }
        let row = crate::operation::normalization::rms_norm(
            &input.to_dtype(DType::F32).await?,
            &weight.to_dtype(DType::F32).await?,
            f64::from(epsilon),
        )
        .await?;
        Ok(row.to_dtype(input.dtype()).await?.into())
    }
}

async fn packed_rms(source: &Tensor, weight: &Tensor, epsilon: f32) -> Result<Option<ProjectionInput>> {
    let n = source.numel();
    let Ok(cols) = u32::try_from(n) else { return Ok(None) };
    // Match the ordinary contiguous F32 RMS workgroup and its four-wide loads.
    if n < 128
        || !n.is_multiple_of(4)
        || !source.layout().dims().eq([1, n])
        || !weight.layout().dims().eq([n])
        || source.format() != StorageFormat::Dense(DType::BF16)
        || weight.format() != StorageFormat::Dense(DType::F32)
        || !source.device().same_device(&weight.device())
        || [source, weight]
            .iter()
            .any(|t| !t.layout().is_contiguous() || t.requires_grad())
        || crate::capture::if_capture(|| Ok(()))?.is_some()
    {
        return Ok(None);
    }
    #[cfg(feature = "dynamic")]
    if matches!(source.device(), crate::DeviceRef::Dynamic(_)) {
        return Ok(None);
    }
    let device = source.device().to_owned();
    device.cooperate().await;
    let input = source.storage().read()?;
    let affine = weight.storage().read()?;
    let mut output = Allocation::new(
        n.checked_mul(size_of::<BF16>()).ok_or(TensorError::StorageBounds)?,
        source.device(),
    )?;
    let args = |x: *const BF16, w: *const f32, y: *mut BF16| RmsVectorArgs {
        input: Global::new(x.wrapping_add(source.start_offset())),
        weight: Global::new(w.wrapping_add(weight.start_offset())),
        output: Global::new_mut(y),
        packed: Global::new_mut(core::ptr::null_mut()),
        cols,
        epsilon,
    };
    #[cfg(any(feature = "cuda", feature = "hip"))]
    let mut native = Default::default();
    #[cfg(any(feature = "cuda", feature = "hip"))]
    macro_rules! launch {
        ($x:ident,$w:ident,$y:ident) => {{
            let (x_ptr, _x) = $x.read();
            let (w_ptr, _w) = $w.read();
            let (y_ptr, _y) = $y.write();
            let packet = args(x_ptr as *const BF16, w_ptr as *const f32, y_ptr as *mut BF16);
            // SAFETY: the guarded input views include their origins and
            // cover the checked row. Output is fresh, on the same stream.
            let pack = $x.device.with_module(&clumsy_kernels::REDUCE, |rt| unsafe {
                clumsy_kernels::packed_ggml::VectorPack::from_rms(rt, packet)
            });
            match pack {
                Ok(Some(pack)) => native = std::rc::Rc::new(pack),
                Ok(None) => return Ok(None),
                Err(e) if matches!(e.downcast_ref::<clumsy_kernels::MissingImage>(),
                    Some(m) if m.0 == clumsy_kernels::REDUCE.name()) => return Ok(None),
                Err(e) => return Err(e),
            }
            $x.device.context().check_err()?;
            None
        }};
    }
    let cpu = match (&*input, &*affine, &mut output) {
        (Allocation::Cpu(x), Allocation::Cpu(w), Allocation::Cpu(y)) => {
            let mut packed = CpuAllocation::new(
                OperandLayout::Vector.bytes(1, n, 1).ok_or(TensorError::StorageBounds)?,
                64,
            )?;
            let mut packet = args(x.as_ptr().cast(), w.as_ptr().cast(), y.as_mut_ptr().cast());
            packet.packed = Global::new_mut(packed.as_mut_ptr());
            // SAFETY: both fresh outputs cover the full row including Q8 padding.
            unsafe { clumsy_rmsnorm_bf16_q8_1::TYPED.dispatch(packet) };
            Some(packed)
        }
        #[cfg(feature = "cuda")]
        (Allocation::Cuda(x), Allocation::Cuda(w), Allocation::Cuda(y)) => launch!(x, w, y),
        #[cfg(feature = "hip")]
        (Allocation::Hip(x), Allocation::Hip(w), Allocation::Hip(y)) => launch!(x, w, y),
        #[cfg(any(feature = "cuda", feature = "hip", feature = "dynamic"))]
        _ => return Ok(None),
    };
    // SAFETY: a successful dispatch initializes every BF16 on this owner.
    let storage = unsafe { Storage::initialized(DType::BF16, output) };
    Ok(Some(ProjectionInput {
        input: Tensor::from_storage(storage, source.layout().clone(), 0)?,
        cpu: cpu.into(),
        #[cfg(any(feature = "cuda", feature = "hip"))]
        native,
    }))
}
