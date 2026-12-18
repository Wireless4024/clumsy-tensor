//! Shape conveniences, allocating constructors and operator syntax on CPU.
use clumsy_tensor::{
    D,
    DType,
    Device,
    Result,
    Rng,
    Tensor,
    TensorError,
};

#[clumsy_tensor::test]
async fn errors_keep_their_typed_cause_and_print_their_context() -> Result<()> {
    let a = Tensor::from_slice(&[1.0f32, 2.0, 3.0], &[3])?;
    let b = Tensor::from_slice(&[1.0f32, 2.0], &[2])?;
    let error = a.add(&b).await.unwrap_err();
    assert!(matches!(
        error.downcast_ref::<TensorError>(),
        Some(TensorError::Broadcast { .. })
    ));
    assert!(format!("{error:?}").contains("broadcast"), "{error:?}");
    Ok(())
}

#[clumsy_tensor::test]
async fn shape_rank_and_dim_follow_the_layout() -> Result<()> {
    let x = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])?;
    assert_eq!(x.shape(), [2, 3]);
    assert_eq!(x.rank(), 2);
    assert_eq!(x.dim(0)?, 2);
    assert_eq!(x.dim(-1)?, 3);
    assert_eq!(x.dim(D::Minus2)?, 2);
    assert!(x.dim(2).is_err());
    let scalar = Tensor::from_slice(&[1.0f32], &[])?;
    assert!(scalar.shape().is_empty());
    assert_eq!(scalar.rank(), 0);
    assert!(scalar.dim(0).is_err());
    Ok(())
}

#[clumsy_tensor::test]
async fn constructors_fill_values_and_shapes() -> Result<()> {
    let device = Device::Cpu;
    let zeros = Tensor::zeros::<f32>(&[2, 3], &device).await?;
    assert_eq!(zeros.as_slice::<f32>()?, &[0.0; 6]);
    let ones = Tensor::ones::<f64>(&[3], &device).await?;
    assert_eq!(ones.as_slice::<f64>()?, &[1.0; 3]);
    let full = Tensor::full(7u32, &[2, 2], &device).await?;
    assert_eq!(full.as_slice::<u32>()?, &[7; 4]);
    assert_eq!(full.dtype(), DType::U32);
    let eye = Tensor::eye::<f32>(3, &device).await?;
    assert_eq!(eye.as_slice::<f32>()?, &[1., 0., 0., 0., 1., 0., 0., 0., 1.]);
    assert_eq!(Tensor::eye::<f32>(0, &device).await?.shape(), [0, 0]);
    let empty = Tensor::zeros::<f32>(&[0, 4], &device).await?;
    assert_eq!(empty.shape(), [0, 4]);
    Ok(())
}

#[clumsy_tensor::test]
async fn arange_counts_in_f64_and_rejects_bad_steps() -> Result<()> {
    let x = Tensor::arange(0.0f32, 1.0, 0.25, &Device::Cpu).await?;
    assert_eq!(x.as_slice::<f32>()?, &[0.0, 0.25, 0.5, 0.75]);
    let down = Tensor::arange(5.0f64, 0.0, -2.0, &Device::Cpu).await?;
    assert_eq!(down.as_slice::<f64>()?, &[5.0, 3.0, 1.0]);
    let ints = Tensor::arange(2u32, 7, 2, &Device::Cpu).await?;
    assert_eq!(ints.as_slice::<u32>()?, &[2, 4, 6]);
    let empty = Tensor::arange(1.0f32, 0.0, 1.0, &Device::Cpu).await?;
    assert_eq!(empty.shape(), [0]);
    assert!(Tensor::arange(0.0f32, 1.0, 0.0, &Device::Cpu).await.is_err());
    assert!(Tensor::arange(0.0f32, f32::INFINITY, 1.0, &Device::Cpu).await.is_err());
    Ok(())
}

#[clumsy_tensor::test]
async fn random_constructors_use_the_thread_default_generator() -> Result<()> {
    Rng::seed_thread_default(3);
    let a = Tensor::randn(&[2, 5], DType::F32, &Device::Cpu).await?;
    let b = Tensor::randn(&[2, 5], DType::F32, &Device::Cpu).await?;
    assert_eq!(a.shape(), [2, 5]);
    assert_ne!(a.as_slice::<f32>()?.to_vec(), b.as_slice::<f32>()?.to_vec());
    assert!(a.as_slice::<f32>()?.iter().all(|v| v.is_finite()));
    Rng::seed_thread_default(3);
    let again = Tensor::randn(&[2, 5], DType::F32, &Device::Cpu).await?;
    assert_eq!(a.as_slice::<f32>()?.to_vec(), again.as_slice::<f32>()?.to_vec());
    // A handle shares the default's counter, so explicit and implicit draws interleave in one sequence.
    let handle = Rng::thread_default();
    assert_eq!(handle.position(), 1);
    let explicit = handle.normal(&[2, 5], DType::F32, &Device::Cpu, 0., 1.).await?;
    assert_eq!(explicit.as_slice::<f32>()?.to_vec(), b.as_slice::<f32>()?.to_vec());
    assert_eq!(Rng::thread_default().position(), 2);
    let uniform = Tensor::rand(&[64], DType::F64, &Device::Cpu).await?;
    assert!(uniform.as_slice::<f64>()?.iter().all(|v| (0.0..1.0).contains(v)));
    Ok(())
}

#[clumsy_tensor::test]
async fn transpose_and_t_share_storage() -> Result<()> {
    let x = Tensor::from_slice(&[1u32, 2, 3, 4, 5, 6], &[2, 3])?;
    let t = x.t()?;
    assert_eq!(t.shape(), [3, 2]);
    assert!(x.shares_storage(&t));
    assert_eq!(t.contiguous().await?.as_slice::<u32>()?, &[1, 4, 2, 5, 3, 6]);
    assert_eq!(x.transpose(0, 1)?.shape(), [3, 2]);
    assert_eq!(
        x.transpose(-1, -2)?.contiguous().await?.as_slice::<u32>()?,
        &[1, 4, 2, 5, 3, 6]
    );
    assert_eq!(x.transpose(0, 0)?.shape(), [2, 3]);
    assert!(x.transpose(0, 2).is_err());
    assert!(Tensor::from_slice(&[1u32], &[1])?.t().is_err());
    let cube = Tensor::from_slice(&[0u32; 24], &[2, 3, 4])?;
    assert_eq!(cube.t()?.shape(), [2, 4, 3]);
    Ok(())
}

#[clumsy_tensor::test]
async fn unsqueeze_squeeze_and_flatten_on_contiguous_and_strided_views() -> Result<()> {
    let x = Tensor::from_slice(&[1u32, 2, 3, 4, 5, 6], &[2, 3])?;
    assert_eq!(x.unsqueeze(0)?.shape(), [1, 2, 3]);
    assert_eq!(x.unsqueeze(1)?.shape(), [2, 1, 3]);
    assert_eq!(x.unsqueeze(2)?.shape(), [2, 3, 1]);
    assert_eq!(x.unsqueeze(-1)?.shape(), [2, 3, 1]);
    assert_eq!(x.unsqueeze(-3)?.shape(), [1, 2, 3]);
    assert!(x.unsqueeze(3).is_err());
    assert!(x.unsqueeze(-4).is_err());
    let row = x.unsqueeze(1)?;
    assert_eq!(row.squeeze(1)?.shape(), [2, 3]);
    assert_eq!(row.squeeze(0)?.shape(), [2, 1, 3]);
    assert_eq!(x.unsqueeze(0)?.unsqueeze(-1)?.squeeze_all()?.shape(), [2, 3]);
    assert_eq!(x.squeeze_all()?.shape(), [2, 3]);
    assert_eq!(x.flatten_all()?.as_slice::<u32>()?, &[1, 2, 3, 4, 5, 6]);
    assert_eq!(Tensor::from_slice(&[9u32], &[])?.flatten_all()?.shape(), [1]);

    let transposed = x.t()?;
    let lifted = transposed.unsqueeze(1)?;
    assert_eq!(lifted.shape(), [3, 1, 2]);
    assert!(x.shares_storage(&lifted));
    assert_eq!(lifted.contiguous().await?.as_slice::<u32>()?, &[1, 4, 2, 5, 3, 6]);
    assert_eq!(lifted.get::<u32>(&[2, 0, 1])?, 6);
    assert_eq!(
        lifted.squeeze(1)?.contiguous().await?.as_slice::<u32>()?,
        &[1, 4, 2, 5, 3, 6]
    );
    assert_eq!(transposed.unsqueeze(-1)?.shape(), [3, 2, 1]);

    let cube = Tensor::from_slice(&(0..24).collect::<Vec<u32>>(), &[2, 3, 4])?;
    assert_eq!(cube.flatten(1, 2)?.shape(), [2, 12]);
    assert_eq!(cube.flatten(-2, -1)?.get::<u32>(&[1, 5])?, 17);
    assert!(cube.flatten(2, 1).is_err());
    assert_eq!(cube.flatten(1, 1)?.shape(), [2, 3, 4]);
    let sliced = cube.narrow(2, 0, 2)?;
    let merged = sliced.flatten(0, 1)?;
    assert_eq!(merged.shape(), [6, 2]);
    assert_eq!(merged.get::<u32>(&[4, 1])?, cube.get::<u32>(&[1, 1, 1])?);
    assert!(sliced.flatten(1, 2).is_err());
    assert!(cube.permute(&[2, 1, 0])?.flatten(0, 1).is_err());
    Ok(())
}

#[clumsy_tensor::test]
async fn stack_chunk_and_split_compose_cat_and_narrow() -> Result<()> {
    let a = Tensor::from_slice(&[1.0f32, 2.0], &[2])?;
    let b = Tensor::from_slice(&[3.0f32, 4.0], &[2])?;
    let rows = Tensor::stack(&[&a, &b], 0).await?;
    assert_eq!(rows.shape(), [2, 2]);
    assert_eq!(rows.as_slice::<f32>()?, &[1., 2., 3., 4.]);
    let columns = Tensor::stack(&[&a, &b], -1).await?;
    assert_eq!(columns.as_slice::<f32>()?, &[1., 3., 2., 4.]);
    assert!(Tensor::stack(&[], 0).await.is_err());
    let longer = Tensor::from_slice(&[1.0f32, 2.0, 3.0], &[3])?;
    assert!(Tensor::stack(&[&a, &longer], 0).await.is_err());
    assert!(Tensor::stack(&[&a, &b], 2).await.is_err());

    let x = Tensor::from_slice(&[1u32, 2, 3, 4, 5], &[5])?;
    let parts = x.chunk(2, 0)?;
    assert_eq!(parts.iter().map(|part| part.shape()[0]).collect::<Vec<_>>(), [3, 2]);
    assert_eq!(parts[1].as_slice::<u32>()?, &[4, 5]);
    assert!(x.shares_storage(&parts[0]));
    assert_eq!(x.chunk(10, 0)?.len(), 5);
    let pieces = x.split(2, 0)?;
    assert_eq!(pieces.len(), 3);
    assert_eq!(pieces[2].as_slice::<u32>()?, &[5]);
    assert!(x.split(0, 0).is_err());
    assert!(x.chunk(0, 0).is_err());
    let empty = Tensor::zeros::<u32>(&[0], &Device::Cpu).await?;
    assert_eq!(empty.split(3, 0)?.len(), 1);
    assert_eq!(empty.chunk(3, 0)?.len(), 1);
    Ok(())
}

#[clumsy_tensor::test]
async fn operators_match_named_methods() -> Result<()> {
    let a = Tensor::from_slice(&[1.0f32, 2.0, 3.0], &[3])?;
    let b = Tensor::from_slice(&[10.0f32, 20.0, 30.0], &[3])?;
    assert_eq!((&a + &b).await?.as_slice::<f32>()?, &[11., 22., 33.]);
    assert_eq!((&b - &a).await?.as_slice::<f32>()?, &[9., 18., 27.]);
    assert_eq!((&a * &b).await?.as_slice::<f32>()?, &[10., 40., 90.]);
    assert_eq!((&b / &a).await?.as_slice::<f32>()?, &[10., 10., 10.]);
    assert_eq!((a.clone() + b.clone()).await?.as_slice::<f32>()?, &[11., 22., 33.]);
    assert_eq!((&a + b.clone()).await?.as_slice::<f32>()?, &[11., 22., 33.]);
    assert_eq!((a.clone() + &b).await?.as_slice::<f32>()?, &[11., 22., 33.]);
    assert_eq!((&a + 1.0f32).await?.as_slice::<f32>()?, &[2., 3., 4.]);
    assert_eq!((&a - 1.0f32).await?.as_slice::<f32>()?, &[0., 1., 2.]);
    assert_eq!((&a * 2.0f32).await?.as_slice::<f32>()?, &[2., 4., 6.]);
    assert_eq!((&a / 2.0f32).await?.as_slice::<f32>()?, &[0.5, 1., 1.5]);
    assert_eq!((a.clone() * 2.0f32).await?.as_slice::<f32>()?, &[2., 4., 6.]);
    assert_eq!((1.0f32 + &a).await?.as_slice::<f32>()?, &[2., 3., 4.]);
    assert_eq!((2.0f32 * &a).await?.as_slice::<f32>()?, &[2., 4., 6.]);
    assert_eq!((10.0f32 - &a).await?.as_slice::<f32>()?, &[9., 8., 7.]);
    assert_eq!((6.0f32 / &a).await?.as_slice::<f32>()?, &[6., 3., 2.]);
    assert_eq!((6.0f32 / a.clone()).await?.as_slice::<f32>()?, &[6., 3., 2.]);
    assert_eq!((-&a).await?.as_slice::<f32>()?, &[-1., -2., -3.]);
    assert_eq!((-a.clone()).await?.as_slice::<f32>()?, &[-1., -2., -3.]);
    let column = Tensor::from_slice(&[1.0f32, 2.0], &[2, 1])?;
    let row = Tensor::from_slice(&[10.0f32, 20.0, 30.0], &[1, 3])?;
    assert_eq!((&column + &row).await?.shape(), [2, 3]);
    let ints = Tensor::from_slice(&[1u32, 2, 3], &[3])?;
    assert!((&a + &ints).await.is_err());
    assert!((&a + 1u32).await.is_err());
    assert_eq!((&ints * 2u32).await?.as_slice::<u32>()?, &[2, 4, 6]);
    assert_eq!((2.0f32 * &a - &b).await?.as_slice::<f32>()?, &[-8., -16., -24.]);
    assert_eq!((&a + &b + &a).await?.as_slice::<f32>()?, &[12., 24., 36.]);
    assert_eq!((&a * 2.0f32 + 1.0f32).await?.as_slice::<f32>()?, &[3., 5., 7.]);
    assert_eq!((1.0f32 - (&a + &b)).await?.as_slice::<f32>()?, &[-10., -21., -32.]);
    assert_eq!(
        ((&a + &b) / (&a * &b)).await?.as_slice::<f32>()?,
        &[1.1, 0.55, 0.36666667]
    );
    assert_eq!((-(&a + &b)).await?.as_slice::<f32>()?, &[-11., -22., -33.]);
    assert_eq!(((&a + 1.0f32) * a.clone()).await?.as_slice::<f32>()?, &[2., 6., 12.]);
    let doubles = Tensor::from_slice(&[1.0f64, 2.0], &[2])?;
    assert_eq!((3.0f64 - &doubles).await?.as_slice::<f64>()?, &[2., 1.]);
    Ok(())
}

#[clumsy_tensor::test]
async fn gradients_flow_through_shape_conveniences_and_operators() -> Result<()> {
    use clumsy_tensor::TensorMut;
    let w = TensorMut::from_slice(&[1.0f64, 2.0, 3.0, 4.0], &[2, 2])?.with_grad()?;
    let lifted = w.t()?.unsqueeze(0)?;
    let stacked = Tensor::stack(&[&lifted, &lifted], 0).await?;
    assert_eq!(stacked.shape(), [2, 1, 2, 2]);
    let scaled = (&stacked * 3.0f64).await?;
    let loss = scaled.flatten_all()?.sum(.., false).await?;
    let grads = loss.backward().await?;
    let gradient = grads.get(&w)?.expect("tracked leaf receives a gradient");
    assert_eq!(gradient.contiguous().await?.as_slice::<f64>()?, &[6.0; 4]);
    let halves = (&w.to_tensor() * 0.5f64).await?.chunk(2, 0)?;
    let partial = halves[1].sum(.., false).await?.backward().await?;
    let gradient = partial.get(&w)?.expect("tracked leaf receives a gradient");
    assert_eq!(gradient.contiguous().await?.as_slice::<f64>()?, &[0.0, 0.0, 0.5, 0.5]);
    Ok(())
}
