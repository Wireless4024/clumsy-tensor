//! CLUMSY_DEVICE='cuda(0)' cargo run -p clumsy-tensor --features cuda --example device
//! CLUMSY_DEVICE_LIST=1 lists enabled backends and exits before tensor creation.
use clumsy_tensor::{
    Device,
    Result,
    Tensor,
};
#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let device = Device::from_env()?;
    println!("Selected {device:?}");
    let input = Tensor::from_slice_on(&[1f32, 2., 3., 4.], &[4], &device).await?;
    println!("input + input = {}", (&input + &input).await?);
    Ok(())
}
