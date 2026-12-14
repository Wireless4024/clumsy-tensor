//! Sqrt's policy word must not be mistaken for its backward write mode.
use clumsy_compute::ops::{
    Policy,
    Sqrt,
    UMul,
};
use clumsy_tensor::{
    Device,
    DynLayout,
    GradStore,
    Result,
    Tensor,
    TensorElement,
};

async fn values<T: TensorElement>(value: &Tensor) -> Result<Vec<T>> {
    Ok(value
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .contiguous()
        .await?
        .as_slice::<T>()?
        .to_vec())
}
macro_rules! cases {
    ($name:ident,$ty:ty) => {
        async fn $name(device: &Device) -> Result<()> {
            let x = Tensor::from_slice_on(&[4 as $ty; 516], &[516], device)
                .await?
                .view(DynLayout::strided(&[257], &[2])?, 1)?
                .with_grad()?;
            let seed = Tensor::from_slice_on(&[1 as $ty; 773], &[773], device)
                .await?
                .view(DynLayout::strided(&[257], &[3])?, 1)?;
            for policy in [Policy::Full, Policy::Approx] {
                let y = x.apply(Sqrt(policy)).await?;
                assert_eq!(values::<$ty>(&y).await?, [2 as $ty; 257]);
                for add in [false, true] {
                    let mut store = GradStore::new();
                    x.apply(UMul(7 as $ty))
                        .await?
                        .backward_into(None, &mut store)
                        .await?;
                    let destination = store.get(&x)?.unwrap().clone();
                    assert_eq!(values::<$ty>(&destination).await?, [7 as $ty; 257]);
                    // Reset retains the allocation and its nonzero contents, but
                    // requires the next producer to overwrite rather than add.
                    if !add {
                        store.reset();
                    }
                    y.backward_into(Some(&seed), &mut store).await?;
                    assert!(destination.shares_storage(store.get(&x)?.unwrap()));
                    let expected = if add { 7.25 as $ty } else { 0.25 as $ty };
                    assert_eq!(
                        values::<$ty>(&destination).await?,
                        [expected; 257],
                        "{policy:?} add={add}"
                    );
                    println!(
                        "SQRT_WRITE_MODE {} {policy:?} add={add}: initialized=7 result={expected}",
                        stringify!($ty)
                    );
                }
            }
            Ok(())
        }
    };
}
cases!(f32_cases, f32);
cases!(f64_cases, f64);

#[clumsy_compute_macros::test]
async fn cpu_sqrt_policy_write_modes() -> Result<()> {
    f32_cases(&Device::Cpu).await?;
    f64_cases(&Device::Cpu).await
}
