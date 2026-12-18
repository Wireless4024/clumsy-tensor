use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::reduction::{
    Extremum,
    extreme_index,
};
use clumsy_tensor::{
    BF16,
    DType,
    Device,
    Result,
    Tensor,
    operation::normalization::rms_norm,
};

#[clumsy_compute_macros::test]
async fn rmsnorm_rounds_before_affine_and_keeps_bf16_logits() -> Result<()> {
    let device = Device::from_env()?;
    // PyTorch 2.13.0+cu130 CUDA: (x.float()*rsqrt(mean(x.float()**2)+1e-6)).bfloat16()*w.
    // One final cast instead gives 16263 and 49152 at columns 1 and 3.
    let expected = [16221, 16264, 49026, 49153];
    for cols in [32, 128, 256, 512, 2048] {
        let input = (0..3 * cols)
            .map(|i| BF16::from_f32([1.0, 1.5, -1.0, -1.5][i % 4]))
            .collect::<Vec<_>>();
        let weights = (0..cols)
            .map(|i| BF16::from_bits([16269, 16230, 16294, 16346][i % 4]))
            .collect::<Vec<_>>();
        let input = Tensor::from_slice_on(&input, &[3, cols], &device).await?;
        let weight = Tensor::from_slice_on(&weights, &[cols], &device).await?;
        let output = rms_norm(&input, &weight, 1e-6).await?;
        assert_eq!(output.dtype(), DType::BF16);
        let cpu = output.to_device(&Device::Cpu).await?;
        for (i, value) in cpu.as_slice::<BF16>()?.iter().enumerate() {
            assert_eq!(value.to_bits(), expected[i % 4], "{device:?} cols={cols} index={i}");
        }
        let indices = extreme_index(&output, 1, Extremum::Max, true)?
            .to_device(&Device::Cpu)
            .await?;
        assert_eq!(indices.as_slice::<u32>()?, [1, 1, 1]);
        {
            let tracked = input.with_grad()?;
            let result = rms_norm(&tracked, &weight, 1e-6).await?;
            assert_eq!(
                backward(&result, None, BackwardMode::Detached)
                    .await?
                    .get(&tracked)?
                    .unwrap()
                    .dtype(),
                DType::F32
            );
            assert!(backward(&result, None, BackwardMode::Recorded).await.is_err());
        }
    }
    let input = Tensor::from_slice_on(
        &[BF16::from_f32(2.0), BF16::NAN, BF16::NAN, BF16::from_f32(2.0)],
        &[1, 4],
        &device,
    )
    .await?;
    assert_eq!(
        extreme_index(&input, 1, Extremum::Max, true)?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<u32>()?,
        [1]
    );
    Ok(())
}
