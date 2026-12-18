//! Explicit native allocation/copy observation fixture; not a timing benchmark.
use clumsy_compute::ops::Policy;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::{
    self,
    fma::Fma,
};
use clumsy_tensor::{
    DType,
    Device,
    Result,
    Tensor,
};

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn clumsy_precision_phase(phase: u32) {
    std::hint::black_box(phase);
}
#[clumsy_compute_macros::test]
#[ignore = "bounded native driver observation; choose CLUMSY_PRECISION_DEVICE explicitly"]
async fn precision_payload_routes() -> Result<()> {
    let device = match std::env::var("CLUMSY_PRECISION_DEVICE").as_deref() {
        Ok("cpu") => Device::Cpu,
        #[cfg(feature = "cuda")]
        Ok("cuda") => Device::cuda(0)?,
        #[cfg(feature = "hip")]
        Ok("hip") => Device::hip(0)?,
        _ => anyhow::bail!("select cpu/cuda/hip through CLUMSY_PRECISION_DEVICE"),
    };
    let x = Tensor::from_slice_on(&[1f32; 17 * 64], &[17, 64], &device)
        .await?
        .with_grad()?;
    let q = clumsy_tensor::quantized::with_fp8_scale(
        &Tensor::from_slice_on(&[clumsy_tensor::F8E4M3FN::ONE; 5 * 64], &[5, 64], &device).await?,
        142.875,
    )
    .await?
    .with_dequant_dtype(DType::BF16)?
    .permute(&[1, 0])?;
    let seed = Tensor::from_slice_on(&[1f32; 17 * 5], &[17, 5], &device).await?;
    // FP8 FMA is host-only; native F32 FMA exercises the same broadcast and gradient routes.
    let fma_dtype = if matches!(device, Device::Cpu) {
        DType::F8E4M3FN
    } else {
        DType::F32
    };
    let operand = async |values: &[f32], dims: &[usize]| {
        Tensor::from_slice_on(values, dims, &device)
            .await?
            .to_dtype(fma_dtype)
            .await?
            .with_grad()
    };
    let fma = [
        operand(&[1.; 17 * 13], &[17, 13]).await?,
        operand(&[0.5; 13], &[13]).await?,
        operand(&[0.25], &[]).await?,
    ];
    let fma_seed = Tensor::from_slice_on(&[1f32; 17 * 13], &[17, 13], &device).await?;
    let invalid_x = x.detach().with_grad_dtype(DType::F64)?;
    let invalid_fma = [
        fma[0].detach().with_grad_dtype(DType::F64)?,
        fma[1].clone(),
        fma[2].clone(),
    ];
    clumsy_precision_phase(1);
    let y = x.matmul(&q, None).await?;
    clumsy_precision_phase(2);
    let mut qg = backward(&y, Some(&seed), BackwardMode::Detached).await?;
    clumsy_precision_phase(3);
    qg.reset();
    qg.accumulate(&y, Some(&seed)).await?;
    clumsy_precision_phase(4);
    let out = operation::invoke(Fma(Policy::Full), &fma).await?;
    clumsy_precision_phase(5);
    let mut fg = backward(&out, Some(&fma_seed), BackwardMode::Detached).await?;
    clumsy_precision_phase(6);
    fg.reset();
    fg.accumulate(&out, Some(&fma_seed)).await?;
    clumsy_precision_phase(7);
    assert!(invalid_x.matmul(&q, None).await.is_err());
    clumsy_precision_phase(8);
    assert!(operation::invoke(Fma(Policy::Full), &invalid_fma).await.is_err());
    clumsy_precision_phase(0);
    let host = async |t: &Tensor| -> Result<Vec<f32>> {
        Ok(t.detach()
            .to_device(&Device::Cpu)
            .await?
            .to_dtype(DType::F32)
            .await?
            .contiguous()
            .await?
            .as_slice::<f32>()?
            .to_vec())
    };
    assert_eq!(host(&y).await?, vec![9152.; 17 * 5]);
    assert_eq!(host(qg.get(&x)?.unwrap()).await?, vec![715.; 17 * 64]);
    assert_eq!(out.dtype(), fma_dtype);
    assert_eq!(host(&out).await?, vec![0.75; 17 * 13]);
    for (i, want) in [vec![0.5; 17 * 13], vec![17.; 13], vec![221.]].into_iter().enumerate() {
        assert_eq!(host(fg.get(&fma[i])?.unwrap()).await?, want);
    }
    println!("PRECISION_PAYLOAD_PASS: exact frozen-FP8 and {fma_dtype:?} FMA forward/backward; cold and warm windows");
    Ok(())
}
