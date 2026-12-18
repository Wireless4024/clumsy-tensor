//! Patch extraction and overlap reconstruction; select CLUMSY_DEVICE normally.
use clumsy_tensor::operation::creation;
use clumsy_tensor::operation::spatial;
use clumsy_tensor::{
    Device,
    Patch1dConfig,
    Patch2dConfig,
    Result,
    Tensor,
};
#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let device = Device::from_env()?;
    let input = Tensor::from_slice_on(&[1f32, 2., 3., 4.], &[1, 1, 4], &device).await?;
    let config = Patch1dConfig::new(3);
    let columns = spatial::unfold1d(&input, config).await?;
    assert_eq!(
        columns.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        [1., 2., 2., 3., 3., 4.]
    );
    let sums = spatial::fold1d(&columns, 4, config).await?;
    assert_eq!(sums.to_device(&Device::Cpu).await?.as_slice::<f32>()?, [1., 4., 6., 4.]);
    let coverage = spatial::fold1d(
        &spatial::unfold1d(&creation::ones_like(&input).await?, config).await?,
        4,
        config,
    )
    .await?;
    assert_eq!(
        sums.div(&coverage)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [1., 2., 3., 4.]
    );
    let image = Tensor::from_slice_on(&[1f32, 2., 3., 4., 5., 6., 7., 8., 9.], &[1, 1, 3, 3], &device).await?;
    let config = Patch2dConfig::new([2, 2]);
    let columns = spatial::unfold2d(&image, config).await?;
    assert!(columns.layout().dims().eq([1, 4, 4]));
    let sums = spatial::fold2d(&columns, [3, 3], config).await?;
    assert_eq!(
        sums.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        [1., 4., 3., 8., 20., 12., 7., 16., 9.]
    );
    println!("Patch extraction and overlap sums match on the selected device.");
    Ok(())
}
