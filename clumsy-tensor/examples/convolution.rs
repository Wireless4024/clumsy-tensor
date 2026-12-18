//! Grouped forward and transposed convolutions; choose CLUMSY_DEVICE.
use clumsy_tensor::operation::spatial;
use clumsy_tensor::{
    Conv1dConfig,
    Conv1dPadding,
    Conv2dConfig,
    ConvTranspose1dConfig,
    Device,
    Result,
    Tensor,
};

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let device = Device::from_env()?;
    let input = Tensor::from_slice_on(&[1f32, 2., 3., 4., 10., 20., 30., 40.], &[1, 2, 4], &device).await?;
    let weight = Tensor::from_slice_on(&[1f32, 2., 3., 4.], &[2, 1, 2], &device).await?;
    let config = Conv1dConfig {
        groups: 2,
        padding: Conv1dPadding::Causal,
        ..Default::default()
    };
    let output = spatial::conv1d(&input, &weight, config).await?;
    assert_eq!(
        output.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        [2., 5., 8., 11., 40., 110., 180., 250.]
    );
    let bias = Tensor::from_slice_on(&[0.5f32, -1.], &[1, 2, 1], &device).await?;
    let biased = output.add(&bias).await?;
    assert_eq!(
        biased.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        [2.5, 5.5, 8.5, 11.5, 39., 109., 179., 249.]
    );
    println!(
        "Grouped causal output: {:?}; with separate bias: {:?}",
        &*output.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        &*biased.to_device(&Device::Cpu).await?.as_slice::<f32>()?
    );
    let image = Tensor::from_slice_on(
        &[
            1f32, 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 10., 20., 30., 40., 50., 60., 70., 80., 90., 100.,
            110., 120.,
        ],
        &[1, 2, 3, 4],
        &device,
    )
    .await?;
    let filter = Tensor::from_slice_on(
        &[1f32, 0., -1., 1., 0., -1., 1., 0., 1., 1., 0., 1.],
        &[2, 1, 2, 3],
        &device,
    )
    .await?;
    let output = spatial::conv2d(
        &image,
        &filter,
        Conv2dConfig {
            groups: 2,
            ..Default::default()
        },
    )
    .await?;
    assert!(output.layout().dims().eq([1, 2, 2, 2]));
    assert_eq!(
        output.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        [-4., -4., -4., -4., 160., 200., 320., 360.]
    );
    let biased = output.add(&bias.reshape(&[1, 2, 1, 1])?).await?;
    assert_eq!(
        biased.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        [-3.5, -3.5, -3.5, -3.5, 159., 199., 319., 359.]
    );
    println!(
        "Grouped Conv2D output: {:?}",
        &*output.to_device(&Device::Cpu).await?.as_slice::<f32>()?
    );
    let input = Tensor::from_slice_on(&[1f32, 2., 3., 10., 20., 30.], &[1, 2, 3], &device).await?;
    let weight = Tensor::from_slice_on(&[1f32, 10., 100., 1., 2., 3.], &[2, 1, 3], &device).await?;
    let output = spatial::conv_transpose1d(
        &input,
        &weight,
        ConvTranspose1dConfig {
            groups: 2,
            stride: 2,
            padding: [1, 1],
            output_padding: 1,
            ..Default::default()
        },
    )
    .await?;
    assert!(output.layout().dims().eq([1, 2, 6]));
    assert_eq!(
        output.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        [10., 102., 20., 203., 30., 300., 20., 50., 40., 90., 60., 90.]
    );
    let biased = output.add(&bias).await?;
    assert_eq!(
        biased.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        [10.5, 102.5, 20.5, 203.5, 30.5, 300.5, 19., 49., 39., 89., 59., 89.]
    );
    println!(
        "Grouped ConvTranspose1D output: {:?}",
        &*output.to_device(&Device::Cpu).await?.as_slice::<f32>()?
    );
    Ok(())
}
