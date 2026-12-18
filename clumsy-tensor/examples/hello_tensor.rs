//! A first look at tensors: construction, shapes, views, operators and reductions.
//! Run with: CLUMSY_DEVICE=cpu cargo run --locked -p clumsy-tensor --no-default-features --example hello_tensor
use clumsy_tensor::operation::{
    creation,
    shape,
};
use clumsy_tensor::{
    DType,
    Device,
    Result,
    Rng,
};

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    // CLUMSY_DEVICE selects the execution owner; unset means the CPU.
    let device = Device::from_env()?;

    // The Rust element type selects the dtype. Views share storage; nothing is copied.
    let x = creation::arange(0.0f32, 6.0, 1.0, &device).await?.reshape(&[2, 3])?;
    let ones = creation::full(1f32, &[3, 2], &device).await?;
    assert_eq!(x.shape(), [2, 3]);
    let transposed = x.transpose(-2, -1)?;
    assert_eq!(transposed.shape(), [3, 2]);
    assert!(x.shares_storage(&transposed));

    // Numerical operations are async: operators and named methods are awaited the same way.
    let y = (&x * 2.0f32 + 1.0f32).await?;
    let product = x.matmul(&ones, None).await?;
    let total = y.sum(.., false).await?;
    let stacked = shape::stack(&[&x, &y], 0).await?;
    let noise = Rng::thread_default()
        .normal(&[2, 3], DType::F32, &device, 0., 1.)
        .await?
        .into_tensor();
    let noisy = (&x + &noise).await?;
    assert_eq!(stacked.shape(), [2, 2, 3]);
    assert_eq!(noisy.shape(), [2, 3]);

    // Values are read on the CPU; a GPU tensor is transferred explicitly first.
    let product = product.to_device(&Device::Cpu).await?;
    let total = total.to_device(&Device::Cpu).await?.get::<f32>(&[])?;
    assert_eq!(product.as_slice::<f32>()?, [3., 3., 12., 12.]);
    assert_eq!(total, 36.);
    println!("x =\n{}", x.to_device(&Device::Cpu).await?);
    println!(
        "HELLO_TENSOR_PASS shape={:?} total={total} product={:?}",
        x.shape(),
        &*product.as_slice::<f32>()?
    );
    Ok(())
}
