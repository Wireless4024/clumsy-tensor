//! Grouped transposed convolution with independently selected output boundaries.
use clumsy_tensor::operation::spatial;
use clumsy_tensor::{
    ConvTranspose2dConfig,
    Device,
    Result,
    Tensor,
};
#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let d = Device::from_env()?;
    let x = Tensor::from_slice_on(&[2f32, 10.], &[1, 2, 1, 1], &d).await?;
    let w = Tensor::from_slice_on(&[1f32, 2., 3., 4., -1., 0., 1., 2.], &[2, 1, 2, 2], &d).await?;
    let c = ConvTranspose2dConfig {
        groups: 2,
        stride: [2; 2],
        padding: [[0, 1]; 2],
        output_padding: [1; 2],
        ..Default::default()
    };
    let y = spatial::conv_transpose2d(&x, &w, c).await?;
    assert!(y.layout().dims().eq([1, 2, 2, 2]));
    assert_eq!(
        y.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        [2., 4., 6., 8., -10., 0., 10., 20.]
    );
    println!(
        "Grouped transposed image: {:?}",
        &*y.to_device(&Device::Cpu).await?.as_slice::<f32>()?
    );
    Ok(())
}
