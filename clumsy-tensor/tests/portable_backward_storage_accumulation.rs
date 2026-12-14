use clumsy_tensor::{
    BF16,
    DType,
    Device,
    DynLayout,
    GradStore,
    Result,
    Tensor,
    TensorError,
    TensorMut,
};

async fn tensor(values: &[f64], dims: &[usize], dtype: DType, device: &Device) -> Result<Tensor> {
    match dtype {
        DType::BF16 => {
            Tensor::from_slice_on(
                &values.iter().map(|&v| BF16::from_f32(v as f32)).collect::<Vec<_>>(),
                dims,
                device,
            )
            .await
        }
        DType::F32 => Tensor::from_slice_on(&values.iter().map(|&v| v as f32).collect::<Vec<_>>(), dims, device).await,
        DType::F64 => Tensor::from_slice_on(values, dims, device).await,
        _ => unreachable!(),
    }
}

async fn values(tensor: &Tensor) -> Result<Vec<f64>> {
    let cpu = tensor.to_device(&Device::Cpu).await?.to_dtype(DType::F64).await?;
    Ok(cpu.as_slice::<f64>()?.to_vec())
}

#[clumsy_compute_macros::test]
async fn numerical_tails_self_add_and_retained_storage() -> Result<()> {
    let device = Device::from_env()?;
    for dtype in [DType::BF16, DType::F32, DType::F64] {
        for count in [0, 1, 17, 257] {
            let initial = (0..count)
                .map(|i| [0.25, -0., f64::INFINITY, f64::NAN][i % 4])
                .collect::<Vec<_>>();
            let contributions = (0..count)
                .map(|i| [0.5, -0., f64::NEG_INFINITY, 1.][i % 4])
                .collect::<Vec<_>>();
            let original = tensor(&initial, &[count], dtype, &device).await?;
            let source = tensor(&contributions, &[count], dtype, &device).await?;
            let mut target = TensorMut::copy(&original).await?;
            let alias = target.to_tensor();
            target.add_assign(&source).await?;
            for (i, actual) in values(&alias).await?.into_iter().enumerate() {
                let expected = initial[i] + contributions[i];
                assert!(
                    actual.is_nan() && expected.is_nan() || actual.to_bits() == expected.to_bits(),
                    "{dtype:?} {count} {i}: {actual} != {expected}"
                );
            }
            assert!(target.shares_storage(&alias));
            target.add_assign(&alias).await?;
            for (i, actual) in values(&alias).await?.into_iter().enumerate() {
                let expected = (initial[i] + contributions[i]) * 2.;
                assert!(actual.is_nan() && expected.is_nan() || actual.to_bits() == expected.to_bits());
            }
            assert_eq!(values(&original).await?.first().copied(), initial.first().copied());
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn sources_keep_origins_strides_broadcasts_and_overlap_checks() -> Result<()> {
    let device = Device::from_env()?;
    for (dims, strides) in [(vec![3, 5], vec![1, 4]), (vec![2; 7], vec![1, 3, 7, 19, 47, 109, 257])] {
        let layout = DynLayout::strided(&dims, &strides)?;
        let backing = (0..layout.span_elements() + 1)
            .map(|i| i as f32 / 8.)
            .collect::<Vec<_>>();
        let source = Tensor::from_slice_on(&backing, &[backing.len()], &device)
            .await?
            .view(layout, 1)?;
        let count = dims.iter().product::<usize>();
        let mut target = TensorMut::from_slice_on(&vec![0.25f32; count], &dims, &device).await?;
        target.add_assign(&source).await?;
        let actual = values(&target).await?;
        for (index, &actual) in actual.iter().enumerate() {
            let mut logical = index;
            let mut offset = 1;
            for axis in (0..dims.len()).rev() {
                offset += logical % dims[axis] * strides[axis];
                logical /= dims[axis];
            }
            assert_eq!(actual, 0.25 + f64::from(backing[offset]));
        }
        let scalar = Tensor::from_slice_on(&[0.5f32], &[], &device).await?;
        let broadcast = scalar.view(DynLayout::strided(&dims, &vec![0; dims.len()])?, 0)?;
        target.add_assign(&broadcast).await?;
        assert_eq!(
            values(&target).await?,
            actual.iter().map(|x| x + 0.5).collect::<Vec<_>>()
        );
    }
    let mut target = TensorMut::from_slice_on(&[1f32, 2., 3., 4.], &[2, 2], &device).await?;
    let transposed = target.to_tensor().permute(&[1, 0])?;
    let error = target.add_assign(&transposed).await.unwrap_err();
    assert_eq!(error.downcast_ref::<TensorError>(), Some(&TensorError::AliasedMutation));
    let wrong_shape = Tensor::from_slice_on(&[1f32; 4], &[4], &device).await?;
    assert!(target.add_assign(&wrong_shape).await.is_err());
    let wrong_dtype = Tensor::from_slice_on(&[1f64; 4], &[2, 2], &device).await?;
    assert!(target.add_assign(&wrong_dtype).await.is_err());
    assert_eq!(values(&target).await?, [1., 2., 3., 4.]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn bf16_updates_round_each_contribution() -> Result<()> {
    let device = Device::from_env()?;
    let mut target = TensorMut::from_slice_on(&[BF16::ONE; 17], &[17], &device).await?;
    let source = Tensor::from_slice_on(&[BF16::from_f32(1. / 512.); 17], &[17], &device).await?;
    for _ in 0..3 {
        target.add_assign(&source).await?;
        assert_eq!(values(&target).await?, [1.; 17]);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn transposed_tiles_keep_origins_tails_and_dtype_rounding() -> Result<()> {
    let device = Device::from_env()?;
    for dtype in [DType::BF16, DType::F32, DType::F64] {
        for (rows, cols) in [(31, 65), (32, 32), (33, 65), (65, 33)] {
            let pitch = rows + 3;
            let backing = (0..pitch * (cols + 1))
                .map(|i| ((i % 13) as f64 - 6.) / 16.)
                .collect::<Vec<_>>();
            let source = tensor(&backing, &[backing.len()], dtype, &device)
                .await?
                .view(DynLayout::strided(&[rows, cols], &[1, pitch])?, pitch + 1)?;
            let initial = tensor(&vec![0.25; rows * cols], &[rows, cols], dtype, &device).await?;
            let mut target = TensorMut::copy(&initial).await?;
            for count in 1..=2 {
                target.add_assign(&source).await?;
                let actual = values(&target).await?;
                for row in 0..rows {
                    for col in 0..cols {
                        assert_eq!(
                            actual[row * cols + col],
                            0.25 + f64::from(count) * backing[pitch + 1 + row + col * pitch]
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn explicit_mutation_keeps_leaf_role_and_source_transfer_policy() -> Result<()> {
    let device = Device::from_env()?;
    let mut target = TensorMut::from_slice_on(&[1f32; 17], &[17], &device)
        .await?
        .with_grad()?;
    let alias = target.to_tensor();
    let source = Tensor::from_slice_on(&[2f32; 17], &[17], &device).await?.with_grad()?;
    target.add_assign(&source).await?;
    assert!(target.requires_grad());
    assert_eq!(values(&alias).await?, [3.; 17]);
    let seed = Tensor::from_slice_on(&[1f32; 17], &[17], &device).await?;
    let mut store = GradStore::new();
    target.backward_into(Some(&seed), &mut store).await?;
    assert!(store.get(&alias)?.is_some());
    assert!(store.get(&source)?.is_none());
    if !matches!(device, Device::Cpu) {
        let cpu_source = Tensor::from_slice(&[0.5f32; 17], &[17])?;
        {
            let _policy = clumsy_tensor::transfer::auto_transfer_scope(false);
            assert!(target.add_assign(&cpu_source).await.is_err());
        }
        assert_eq!(values(&alias).await?, [3.; 17]);
        {
            let _policy = clumsy_tensor::transfer::auto_transfer_scope(true);
            target.add_assign(&cpu_source).await?;
        }
        assert_eq!(values(&alias).await?, [3.5; 17]);
        assert!(target.shares_storage(&alias));
    }
    Ok(())
}
