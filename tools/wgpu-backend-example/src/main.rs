//! A separately linked provider used only through the generic Tensor interface.
extern crate clumsy_wgpu_backend as _;

use clumsy_tensor::{
    Device,
    Result,
    Tensor,
};

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let owner = Device::from_env()?;
    if !matches!(&owner, Device::Dynamic(value) if value.erased().backend().name() == "wgpu") {
        return Err(clumsy_tensor::Error::msg(
            "select the linked provider with CLUMSY_DEVICE=wgpu",
        ));
    }
    let lhs = Tensor::from_slice_on(&[1f32, 2., 3., 4.], &[4], &owner).await?;
    let rhs = Tensor::from_slice_on(&[10f32, 20., 30., 40.], &[4], &owner).await?;
    let sum = lhs.add(&rhs).await?.to_device(&Device::Cpu).await?;
    assert_eq!(sum.as_slice::<f32>()?, [11., 22., 33., 44.]);
    let doubled = lhs.add(&lhs).await?.to_device(&Device::Cpu).await?;
    assert_eq!(doubled.as_slice::<f32>()?, [2., 4., 6., 8.]);
    owner.synchronize().await?;
    println!(
        "WGPU_BACKEND_EXAMPLE_PASS owner={owner} sum={:?}",
        &*sum.as_slice::<f32>()?
    );
    Ok(())
}
