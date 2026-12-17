//! Staged codecs publish the same bytes as the built-in strategy, without sharing its workspace.
use clumsy_compute::encoding::ScaledF8E4M3FN;
use clumsy_tensor::{
    Device,
    Direct,
    Fp8Scale,
    QuantizationStrategy,
    QuantizeBuffers,
    QuantizePlan,
    Result,
    Tensor,
    TensorError,
    TensorMut,
};

// Interleave an aliased write exactly between fitting and encoding, without
// depending on which provider operations happen to suspend.
struct CheckedAbsMax<'a>(&'a std::cell::Cell<Option<TensorMut>>);
impl QuantizationStrategy<ScaledF8E4M3FN> for CheckedAbsMax<'_> {
    type Prepared = ();
    fn plan(&self, source: &Tensor) -> Result<QuantizePlan> {
        QuantizePlan::new::<ScaledF8E4M3FN>(source, 0)
    }
    async fn prepare(&self, source: &Tensor, buffers: &mut QuantizeBuffers<ScaledF8E4M3FN>) -> Result<()> {
        Fp8Scale::AbsMax.prepare(source, buffers).await
    }
    async fn encode(&self, source: &Tensor, _: &(), buffers: &mut QuantizeBuffers<ScaledF8E4M3FN>) -> Result<()> {
        let mut writer = self.0.take().unwrap();
        let error = writer.set_slice(&[0f32; 2]).await.unwrap_err();
        assert_eq!(error.downcast_ref::<TensorError>(), Some(&TensorError::StorageBorrow));
        self.0.set(Some(writer));
        buffers.encode_direct(source).await
    }
}

async fn consistent_fit(device: &Device) -> Result<()> {
    let writer = TensorMut::from_slice_on(&[896f32, 0.], &[2], device).await?;
    let source = writer.to_tensor();
    let writer = std::cell::Cell::new(Some(writer));
    let encoded = source.quantize_with::<ScaledF8E4M3FN>(CheckedAbsMax(&writer)).await?;
    writer.take().unwrap().set_slice(&[0f32; 2]).await?;
    let bytes = encoded.encoded_bytes().await?;
    assert_eq!(&bytes[..4], &2f32.to_le_bytes());
    assert_eq!(&bytes[16..], &[0x7e, 0]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_fp8_consistent_fit() -> Result<()> {
    consistent_fit(&Device::Cpu).await
}

#[cfg(feature = "wgpu")]
#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_fp8_consistent_fit() -> Result<()> {
    let owner = Device::from_env()?;
    assert!(matches!(&owner, Device::Dynamic(device) if device.erased().backend().name() == "wgpu"));
    let _scope = clumsy_tensor::transfer::auto_transfer_scope(false);
    consistent_fit(&owner).await
}

struct StagedDirect;
impl QuantizationStrategy<ScaledF8E4M3FN> for StagedDirect {
    type Prepared = ();
    fn plan(&self, source: &Tensor) -> Result<QuantizePlan> {
        QuantizePlan::new::<ScaledF8E4M3FN>(source, 64)
    }
    async fn prepare(&self, _: &Tensor, buffers: &mut QuantizeBuffers<ScaledF8E4M3FN>) -> Result<()> {
        assert_eq!(buffers.plan().workspace_bytes(), 64);
        let workspace = buffers.workspace_mut().unwrap();
        assert_eq!(workspace.numel(), 64);
        workspace.fill(0xa5u8).await?;
        let mut header = [0; 16];
        header[..4].copy_from_slice(&1f32.to_le_bytes());
        buffers.write_header_bytes(&header).await
    }
    async fn encode(&self, source: &Tensor, _: &(), buffers: &mut QuantizeBuffers<ScaledF8E4M3FN>) -> Result<()> {
        assert_eq!(buffers.workspace().unwrap().numel(), 64);
        buffers.encode_direct(source).await
    }
}
struct CopyPrepared;
impl QuantizationStrategy<ScaledF8E4M3FN> for CopyPrepared {
    type Prepared = Tensor;
    fn plan(&self, source: &Tensor) -> Result<QuantizePlan> {
        QuantizePlan::new::<ScaledF8E4M3FN>(source, 16)
    }
    async fn prepare(&self, source: &Tensor, buffers: &mut QuantizeBuffers<ScaledF8E4M3FN>) -> Result<Tensor> {
        buffers.workspace_mut().unwrap().fill(0x33u8).await?;
        let original = source
            .quantize_with::<ScaledF8E4M3FN>(Fp8Scale::Value(1.))
            .await?
            .encoded_bytes()
            .await?;
        let (header, payload) = original.split_at(buffers.plan().header_bytes());
        buffers.write_header_bytes(header).await?;
        Tensor::from_slice_on(payload, &[payload.len()], &source.device().to_owned()).await
    }
    async fn encode(&self, _: &Tensor, prepared: &Tensor, buffers: &mut QuantizeBuffers<ScaledF8E4M3FN>) -> Result<()> {
        buffers.write_payload_validated(prepared).await
    }
}
struct Incomplete;
impl QuantizationStrategy<ScaledF8E4M3FN> for Incomplete {
    type Prepared = ();
    fn plan(&self, source: &Tensor) -> Result<QuantizePlan> {
        QuantizePlan::new::<ScaledF8E4M3FN>(source, 0)
    }
    async fn prepare(&self, _: &Tensor, _: &mut QuantizeBuffers<ScaledF8E4M3FN>) -> Result<()> {
        Ok(())
    }
    async fn encode(&self, _: &Tensor, _: &(), _: &mut QuantizeBuffers<ScaledF8E4M3FN>) -> Result<()> {
        Ok(())
    }
}
async fn run(device: &Device) -> Result<()> {
    let values = (0..128)
        .map(|i| ((i * 29 % 173) as f32 - 86.) / 29.)
        .collect::<Vec<_>>();
    let source = Tensor::from_slice_on(&values, &[2, 64], device).await?;
    let expected = source.quantize_with::<ScaledF8E4M3FN>(Fp8Scale::Value(1.)).await?;
    let bytes = expected.encoded_bytes().await?;
    let staged = source.quantize_with::<ScaledF8E4M3FN>(StagedDirect).await?;
    assert_eq!(staged.encoded_bytes().await?, bytes);
    assert_eq!(
        source
            .quantize_with::<ScaledF8E4M3FN>(CopyPrepared)
            .await?
            .encoded_bytes()
            .await?,
        bytes
    );
    assert!(source.quantize_with::<ScaledF8E4M3FN>(Incomplete).await.is_err());
    assert!(
        source.quantize_with::<ScaledF8E4M3FN>(Direct).await.is_err(),
        "header not initialized"
    );
    let plan = QuantizePlan::new::<ScaledF8E4M3FN>(&source, 0)?;
    assert_eq!(
        (
            plan.header_bytes(),
            plan.payload_bytes(),
            plan.output_bytes(),
            plan.alignment()
        ),
        (16, 128, 144, 16)
    );
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_pipeline_retains_existing_bytes() -> Result<()> {
    run(&Device::Cpu).await
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
async fn headerless_direct_preserves_block_bytes() -> Result<()> {
    use clumsy_compute::encoding::Q8_0;
    use clumsy_tensor::{
        BF16,
        F16,
    };
    for input in [
        Tensor::from_slice(&[1f32; 32], &[1, 32])?,
        Tensor::from_slice(&[F16::ONE; 32], &[1, 32])?,
        Tensor::from_slice(&[BF16::ONE; 32], &[1, 32])?,
        Tensor::from_slice::<f32>(&[], &[0, 32])?,
    ] {
        let packed = input.quantize::<Q8_0>().await?;
        let direct = input.quantize_with::<Q8_0>(Direct).await?;
        assert_eq!(packed.encoded_bytes().await?, direct.encoded_bytes().await?);
        assert_eq!(packed.storage().num_bytes(), input.numel() / 32 * 34);
        assert!(packed.quantize::<Q8_0>().await?.shares_storage(&packed));
    }
    assert!(QuantizePlan::new::<Q8_0>(&Tensor::from_slice(&[1f32; 31], &[1, 31])?, 0).is_err());
    Ok(())
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and DATA family artifact"]
async fn cuda_pipeline_retains_existing_bytes() -> Result<()> {
    run(&Device::cuda(0)?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP and DATA family artifact"]
async fn hip_pipeline_retains_existing_bytes() -> Result<()> {
    run(&Device::hip(0)?).await
}
