//! Explicit last-axis sorting; choose an owner through CLUMSY_DEVICE.
use clumsy_tensor::operation::sorting;
use clumsy_tensor::{
    Device,
    Result,
    Sort,
    SortOrder,
    SortStability,
    Tensor,
};

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let device = Device::from_env()?;
    let input = Tensor::from_slice_on(&[3f32, 1., 3., 2., 5., 4.], &[2, 3], &device).await?;
    let ascending = Sort::default();
    let (values, indices) = sorting::sort(&input, -1, ascending).await?;
    assert_eq!(
        values.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        [1., 3., 3., 2., 4., 5.]
    );
    assert_eq!(
        indices.to_device(&Device::Cpu).await?.as_slice::<u32>()?,
        [1, 0, 2, 0, 2, 1]
    );
    let descending = Sort {
        order: SortOrder::Desc,
        stability: SortStability::Stable,
    };
    let keys = sorting::sort_values(&input, -1, descending).await?;
    assert_eq!(
        keys.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        [3., 3., 1., 5., 4., 2.]
    );
    println!(
        "Ascending values: {:?}; indices: {:?}; descending keys: {:?}",
        &*values.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        &*indices.to_device(&Device::Cpu).await?.as_slice::<u32>()?,
        &*keys.to_device(&Device::Cpu).await?.as_slice::<f32>()?
    );
    Ok(())
}
