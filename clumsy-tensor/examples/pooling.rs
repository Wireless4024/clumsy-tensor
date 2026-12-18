use clumsy_tensor::operation::spatial;
use clumsy_tensor::{
    Device,
    Pool2dConfig,
    Result,
    Tensor,
};
#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let device = Device::from_env()?;
    let input = Tensor::from_slice_on(&(1..=16).map(|x| x as f32).collect::<Vec<_>>(), &[1, 1, 4, 4], &device).await?;
    let config = Pool2dConfig::new([2, 2]);
    let avg = spatial::avg_pool2d(&input, config).await?;
    let max = spatial::max_pool2d(&input, config).await?;
    assert_eq!(
        avg.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        [3.5, 5.5, 11.5, 13.5]
    );
    assert_eq!(
        max.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        [6., 8., 14., 16.]
    );
    println!(
        "Average: {:?}; maximum: {:?}",
        &*avg.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        &*max.to_device(&Device::Cpu).await?.as_slice::<f32>()?
    );
    Ok(())
}
