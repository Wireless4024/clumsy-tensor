//! CPU by default; CLUMSY_DEVICE='cuda(0)' / 'hip(0)' selects an existing backend.
use clumsy_tensor::{
    Device,
    Result,
    Tensor,
    TensorMut,
    transfer::{
        self,
        set_auto_transfer,
    },
};
#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let device = Device::from_env()?;
    let left = Tensor::from_slice_on(&[10f32, 20.], &[2], &device).await?;
    let source = Tensor::from_slice(&[1f32, 2.], &[2])?;
    if !device.same_device(&Device::Cpu) {
        // CLUMSY_AUTO_TRANSFER may have armed this thread at startup; the refusal
        // belongs to the switch being off.
        let _unarmed = transfer::auto_transfer_scope(false);
        assert!(left.sub(&source).await.is_err());
    }
    // Explicit preparation does not depend on the permission switch.
    let prepared = transfer::prepare_inputs(std::slice::from_ref(&source), &device).await?;
    println!("explicit backing bytes={}", prepared.transferred_bytes());
    set_auto_transfer(true);
    let difference = left.sub(&source).await?;
    assert!(difference.device().same_device(&device.as_ref()));
    assert_eq!(difference.to_device(&Device::Cpu).await?.as_slice::<f32>()?, [9., 18.]);
    let mut destination = TensorMut::from_slice_on(&[7f32, 8.], &[2], &device).await?;
    let alias = destination.to_tensor();
    destination.set(&source).await?;
    destination.add_assign(&source).await?;
    assert!(destination.shares_storage(&alias));
    assert_eq!(alias.to_device(&Device::Cpu).await?.as_slice::<f32>()?, [2., 4.]);
    assert_eq!(source.as_slice::<f32>()?, [1., 2.]);
    set_auto_transfer(false);
    println!("AUTO_TRANSFER_EXAMPLE_PASS device={device:?} difference=[9,18] destination=[2,4] source=[1,2]");
    Ok(())
}
