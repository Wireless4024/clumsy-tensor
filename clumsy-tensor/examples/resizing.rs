use clumsy_tensor::operation::spatial;
use clumsy_tensor::{
    Device,
    Result,
    Tensor,
};
#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let d = Device::from_env()?;
    let x = Tensor::from_slice_on(&[1f32, 3., 5., 7.], &[1, 1, 2, 2], &d).await?;
    let nearest = spatial::upsample_nearest2d(&x, [3, 3]).await?;
    let linear = spatial::upsample_bilinear2d(&x, [3, 3], true).await?;
    assert_eq!(
        nearest.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        [1., 1., 3., 1., 1., 3., 5., 5., 7.]
    );
    assert_eq!(
        linear.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        [1., 2., 3., 3., 4., 5., 5., 6., 7.]
    );
    assert_eq!(
        spatial::upsample_bilinear2d(&x, [1, 1], false)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [4.]
    );
    println!(
        "Nearest: {:?}; aligned bilinear: {:?}",
        &*nearest.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        &*linear.to_device(&Device::Cpu).await?.as_slice::<f32>()?
    );
    Ok(())
}
