//! Shape conveniences, allocating constructors and operator syntax on CPU.
use clumsy_compute::{
    BigDecimal,
    BigInteger,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::{
    creation,
    shape,
};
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
    let zeros = creation::full(0f32, &[2, 3], &device).await?;
    assert_eq!(zeros.as_slice::<f32>()?, &[0.0; 6]);
    let ones = creation::full(1f64, &[3], &device).await?;
    assert_eq!(ones.as_slice::<f64>()?, &[1.0; 3]);
    let full = creation::full(7u32, &[2, 2], &device).await?;
    assert_eq!(full.as_slice::<u32>()?, &[7; 4]);
    assert_eq!(full.dtype(), DType::U32);
    let eye = creation::eye::<f32>(3, &device).await?;
    assert_eq!(eye.as_slice::<f32>()?, &[1., 0., 0., 0., 1., 0., 0., 0., 1.]);
    assert_eq!(creation::eye::<f32>(0, &device).await?.shape(), [0, 0]);
    // The element count fits but the byte size does not.
    let side = 1usize << (usize::BITS / 2 - 1);
    let error = creation::eye::<f64>(side, &device).await.unwrap_err();
    assert!(matches!(
        error.downcast_ref::<TensorError>(),
        Some(TensorError::StorageBounds)
    ));
    let empty = creation::full(0f32, &[0, 4], &device).await?;
    assert_eq!(empty.shape(), [0, 4]);
    Ok(())
}

#[clumsy_tensor::test]
async fn arange_counts_in_f64_and_rejects_bad_steps() -> Result<()> {
    let x = creation::arange(0.0f32, 1.0, 0.25, &Device::Cpu).await?;
    assert_eq!(x.as_slice::<f32>()?, &[0.0, 0.25, 0.5, 0.75]);
    let down = creation::arange(5.0f64, 0.0, -2.0, &Device::Cpu).await?;
    assert_eq!(down.as_slice::<f64>()?, &[5.0, 3.0, 1.0]);
    let ints = creation::arange(2u32, 7, 2, &Device::Cpu).await?;
    assert_eq!(ints.as_slice::<u32>()?, &[2, 4, 6]);
    let empty = creation::arange(1.0f32, 0.0, 1.0, &Device::Cpu).await?;
    assert_eq!(empty.shape(), [0]);
    assert!(creation::arange(0.0f32, 1.0, 0.0, &Device::Cpu).await.is_err());
    assert!(
        creation::arange(0.0f32, f32::INFINITY, 1.0, &Device::Cpu)
            .await
            .is_err()
    );
    Ok(())
}

#[clumsy_tensor::test]
async fn decimal_constants_and_grids_preserve_exact_inputs() -> Result<()> {
    async fn check<const N: usize>() -> Result<()>
    where
        BigDecimal<N>: creation::ConstantElement + creation::RangeElement + creation::ScalarValue,
    {
        let zero = BigDecimal::<N>::ZERO;
        let one = BigDecimal::<N>::ONE;
        let eye = creation::eye::<BigDecimal<N>>(2, &Device::Cpu).await?.with_grad()?;
        assert_eq!(eye.as_slice::<BigDecimal<N>>()?, &[one, zero, zero, one]);
        let tenth = "0.1".parse::<BigDecimal<N>>()?;
        let scalar = creation::scalar_like(&eye, tenth).await?;
        assert_eq!(scalar.get::<BigDecimal<N>>(&[])?, tenth);
        assert!(!scalar.requires_grad());
        let imported = creation::scalar_like(&eye, 0.1f64).await?;
        assert_ne!(imported.get::<BigDecimal<N>>(&[])?, tenth);
        let exact = creation::full_like(&eye, u64::MAX).await?;
        assert_eq!(exact.storage().len(), 1);
        assert_eq!(exact.get::<BigDecimal<N>>(&[1, 1])?, "18446744073709551615".parse()?);

        let start = "9007199254740993.00000000001".parse::<BigDecimal<N>>()?;
        let end = "9007199254740993.00000000004".parse::<BigDecimal<N>>()?;
        let step = "0.00000000001".parse::<BigDecimal<N>>()?;
        let grid = creation::arange(start, end, step, &Device::Cpu).await?;
        assert_eq!(
            grid.as_slice::<BigDecimal<N>>()?,
            &[
                start,
                "9007199254740993.00000000002".parse()?,
                "9007199254740993.00000000003".parse()?,
            ]
        );
        let down = creation::arange(one, zero, "-0.4".parse()?, &Device::Cpu).await?;
        assert_eq!(
            down.as_slice::<BigDecimal<N>>()?,
            &[one, "0.6".parse()?, "0.2".parse()?]
        );
        assert!(creation::arange(one, zero, step, &Device::Cpu).await?.is_empty());
        assert!(creation::arange(zero, one, zero, &Device::Cpu).await.is_err());

        let tiny = BigDecimal::from_parts(BigInteger::from(1), i32::MAX);
        assert!(creation::arange(zero, one, tiny, &Device::Cpu).await.is_err());
        // Exact span is just over one, even though 1 - tiny rounds to 1.
        let remote = creation::arange(-tiny, one, one, &Device::Cpu).await?;
        assert_eq!(remote.as_slice::<BigDecimal<N>>()?, &[-tiny, one]);
        Ok(())
    }
    check::<3>().await?;
    check::<15>().await
}

#[clumsy_tensor::test]
async fn decimal_grid_rounds_each_position_not_the_running_sum() -> Result<()> {
    type Decimal = BigDecimal<3>;
    // One half of the last significant place: adding it repeatedly to 1
    // in the destination context would leave every element at 1.
    let step = Decimal::from_parts(BigInteger::from(5), 28);
    let next = "1.000000000000000000000000001".parse::<Decimal>()?;
    let end = "1.000000000000000000000000002".parse::<Decimal>()?;
    let grid = creation::arange(Decimal::ONE, end, step, &Device::Cpu).await?;
    assert_eq!(grid.as_slice::<Decimal>()?, &[Decimal::ONE, Decimal::ONE, next, end]);
    let midpoint = "1.0000000000000000000000000015".parse::<BigDecimal<15>>()?;
    let rounded = creation::scalar_like(&grid, midpoint).await?;
    assert_eq!(rounded.get::<Decimal>(&[])?, end);
    Ok(())
}

#[clumsy_tensor::test]
async fn thread_default_draws_share_a_reproducible_sequence() -> Result<()> {
    Rng::seed_thread_default(3);
    let a = Rng::thread_default()
        .normal(&[2, 5], DType::F32, &Device::Cpu, 0., 1.)
        .await?
        .into_tensor();
    let b = Rng::thread_default()
        .normal(&[2, 5], DType::F32, &Device::Cpu, 0., 1.)
        .await?
        .into_tensor();
    assert_eq!(a.shape(), [2, 5]);
    assert_ne!(a.as_slice::<f32>()?.to_vec(), b.as_slice::<f32>()?.to_vec());
    assert!(a.as_slice::<f32>()?.iter().all(|v| v.is_finite()));
    Rng::seed_thread_default(3);
    let again = Rng::thread_default()
        .normal(&[2, 5], DType::F32, &Device::Cpu, 0., 1.)
        .await?
        .into_tensor();
    assert_eq!(a.as_slice::<f32>()?.to_vec(), again.as_slice::<f32>()?.to_vec());
    // A handle shares the default's counter, so draws through either handle interleave in one sequence.
    let handle = Rng::thread_default();
    assert_eq!(handle.position(), 1);
    let explicit = handle.normal(&[2, 5], DType::F32, &Device::Cpu, 0., 1.).await?;
    assert_eq!(explicit.as_slice::<f32>()?.to_vec(), b.as_slice::<f32>()?.to_vec());
    assert_eq!(Rng::thread_default().position(), 2);
    let uniform = Rng::thread_default()
        .uniform(&[64], DType::F64, &Device::Cpu, 0., 1.)
        .await?
        .into_tensor();
    assert!(uniform.as_slice::<f64>()?.iter().all(|v| (0.0..1.0).contains(v)));
    Ok(())
}

#[clumsy_tensor::test]
async fn transpose_shares_storage() -> Result<()> {
    let x = Tensor::from_slice(&[1u32, 2, 3, 4, 5, 6], &[2, 3])?;
    let t = x.transpose(-2, -1)?;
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
    assert!(Tensor::from_slice(&[1u32], &[1])?.transpose(-2, -1).is_err());
    let cube = Tensor::from_slice(&[0u32; 24], &[2, 3, 4])?;
    assert_eq!(cube.transpose(-2, -1)?.shape(), [2, 4, 3]);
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
    assert_eq!(x.flatten(0, -1)?.as_slice::<u32>()?, &[1, 2, 3, 4, 5, 6]);
    let scalar = Tensor::from_slice(&[9u32], &[])?;
    let vector = scalar.flatten(0, -1)?;
    assert_eq!(vector.shape(), [1]);
    assert!(scalar.shares_storage(&vector));
    assert!(scalar.flatten(0, 1).is_err());
    assert!(scalar.flatten(-2, -1).is_err());
    assert_eq!(vector.flatten(0, -1)?.shape(), [1]);

    let transposed = x.transpose(-2, -1)?;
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
    let rows = shape::stack(&[&a, &b], 0).await?;
    assert_eq!(rows.shape(), [2, 2]);
    assert_eq!(rows.as_slice::<f32>()?, &[1., 2., 3., 4.]);
    let owned = vec![a.clone(), b.clone()];
    let columns = shape::stack(&owned, -1).await?;
    assert_eq!(columns.as_slice::<f32>()?, &[1., 3., 2., 4.]);
    assert!(shape::stack(&owned[..0], 0).await.is_err());
    let longer = Tensor::from_slice(&[1.0f32, 2.0, 3.0], &[3])?;
    assert!(shape::stack(&[&a, &longer], 0).await.is_err());
    assert!(shape::stack(&[&a, &b], 2).await.is_err());

    let x = Tensor::from_slice(&[1u32, 2, 3, 4, 5], &[5])?;
    let parts = shape::chunk(&x, 2, 0)?;
    assert_eq!(shape::cat(&parts, 0).await?.as_slice::<u32>()?, &[1, 2, 3, 4, 5]);
    assert_eq!(parts.iter().map(|part| part.shape()[0]).collect::<Vec<_>>(), [3, 2]);
    assert_eq!(parts[1].as_slice::<u32>()?, &[4, 5]);
    assert!(x.shares_storage(&parts[0]));
    assert_eq!(shape::chunk(&x, 10, 0)?.len(), 5);
    let pieces = shape::split(&x, 2, 0)?;
    fn check_slice(parts: impl shape::TensorSlice) {
        assert_eq!(parts.len(), 3);
        assert!(!parts.is_empty());
        assert_eq!(parts.get(2).unwrap().shape(), [1]);
        assert!(parts.get(parts.len()).is_none());
    }
    check_slice(&*pieces);
    assert_eq!(pieces.len(), 3);
    assert_eq!(pieces[2].as_slice::<u32>()?, &[5]);
    assert!(shape::split(&x, 0, 0).is_err());
    assert!(shape::chunk(&x, 0, 0).is_err());
    let empty = creation::full(0u32, &[0], &Device::Cpu).await?;
    for views in [shape::split(&empty, 3, -1)?, shape::chunk(&empty, 3, 0)?] {
        assert_eq!(views.len(), 1);
        assert_eq!(views[0].shape(), [0]);
        assert!(views[0].shares_storage(&empty));
    }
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
    let lifted = w.transpose(-2, -1)?.unsqueeze(0)?;
    let stacked = shape::stack(&[&lifted, &lifted], 0).await?;
    assert_eq!(stacked.shape(), [2, 1, 2, 2]);
    let scaled = (&stacked * 3.0f64).await?;
    let loss = scaled.flatten(0, -1)?.sum(.., false).await?;
    let grads = backward(&loss, None, BackwardMode::Detached).await?;
    let gradient = grads.get(&w)?.expect("tracked leaf receives a gradient");
    assert_eq!(gradient.contiguous().await?.as_slice::<f64>()?, &[6.0; 4]);
    let halves = shape::chunk(&(&w.to_tensor() * 0.5f64).await?, 2, 0)?;
    let partial = backward(&halves[1].sum(.., false).await?, None, BackwardMode::Detached).await?;
    let gradient = partial.get(&w)?.expect("tracked leaf receives a gradient");
    assert_eq!(gradient.contiguous().await?.as_slice::<f64>()?, &[0.0, 0.0, 0.5, 0.5]);
    Ok(())
}
