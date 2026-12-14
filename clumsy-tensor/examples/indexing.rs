//! Axis selection and deterministic duplicate updates, on one caller-selected owner.
use clumsy_tensor::{
    Device,
    Result,
    Tensor,
};
#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let device = Device::from_env()?;
    let x = Tensor::from_slice_on(&[10f32, 20., 30.], &[3], &device).await?;
    let ids = Tensor::from_slice_on(&[2u32, 0, 2], &[3], &device).await?;
    let source = Tensor::from_slice_on(&[1f32, 2., 3.], &[3], &device).await?;
    let selected = x.index_select(&ids, 0).await?.to_device(&Device::Cpu).await?;
    let scattered = x.scatter(&ids, &source, 0).await?.to_device(&Device::Cpu).await?;
    let added = x.index_add(&ids, &source, 0).await?.to_device(&Device::Cpu).await?;
    assert_eq!(selected.as_slice::<f32>()?, [30., 10., 30.]);
    assert_eq!(scattered.as_slice::<f32>()?, [2., 20., 3.]);
    assert_eq!(added.as_slice::<f32>()?, [12., 20., 34.]);
    println!(
        "Selected: {:?}; scattered: {:?}; added: {:?}",
        &*selected.as_slice::<f32>()?,
        &*scattered.as_slice::<f32>()?,
        &*added.as_slice::<f32>()?
    );
    Ok(())
}
