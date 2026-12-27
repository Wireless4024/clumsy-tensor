use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::{
    BF16,
    Device,
    DynLayout,
    F16,
    Result,
    Tensor,
    U24,
};

async fn host(t: &Tensor) -> Result<Vec<f32>> {
    Ok(t.to_device(&Device::Cpu).await?.as_slice::<f32>()?.to_vec())
}
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn clumsy_indexing_phase(phase: u32) {
    std::hint::black_box(phase);
}
async fn operations(device: &Device) -> Result<()> {
    let base = Tensor::from_slice_on(&[10f32, 11., 12., 20., 21., 22.], &[2, 3], device).await?;
    let ids = Tensor::from_slice_on(&[2u32, 0, 2, u32::MAX], &[4], device).await?;
    let per_element = Tensor::from_slice_on(&[1u32, 1, u32::MAX, 0, 2, 0, 2, u32::MAX], &[2, 4], device).await?;
    let source = Tensor::from_slice_on(&[1f32, 2., 3., 4., 5., 6., 7., 8.], &[2, 4], device).await?;
    let before = [
        to_le_bytes(&base).await?,
        to_le_bytes(&ids).await?,
        to_le_bytes(&per_element).await?,
        to_le_bytes(&source).await?,
    ];
    clumsy_indexing_phase(1);
    let selected = base.index_select(&ids, 1).await?;
    let gathered = base.gather(&per_element, 1).await?;
    let scattered = base.scatter(&per_element, &source, 1).await?;
    let added = base.scatter_add(&per_element, &source, 1).await?;
    let indexed = base.index_add(&ids, &source, 1).await?;
    clumsy_indexing_phase(2);
    assert_eq!(host(&selected).await?, [12., 10., 12., 0., 22., 20., 22., 0.]);
    assert_eq!(host(&gathered).await?, [11., 11., 0., 10., 22., 20., 22., 0.]);
    assert_eq!(host(&scattered).await?, [4., 2., 12., 6., 21., 7.]);
    assert_eq!(host(&added).await?, [14., 14., 12., 26., 21., 34.]);
    assert_eq!(host(&indexed).await?, [12., 11., 16., 26., 21., 34.]);
    assert!(!selected.shares_storage(&base) && !scattered.shares_storage(&base));
    assert!(selected.device().same_device(&device.as_ref()));
    assert_eq!(
        [
            to_le_bytes(&base).await?,
            to_le_bytes(&ids).await?,
            to_le_bytes(&per_element).await?,
            to_le_bytes(&source).await?
        ],
        before
    );

    // Independent strided source/index and a gather shape smaller off-axis.
    let data = Tensor::from_slice_on(&(0..20).map(|n| n as f32).collect::<Vec<_>>(), &[20], device).await?;
    let x = data.view(DynLayout::strided(&[2, 3], &[1, 4])?, 2)?;
    let i = Tensor::from_slice_on(&[99i64, 2, 99, 0, 99], &[5], device)
        .await?
        .view(DynLayout::strided(&[1, 2], &[4, 2])?, 1)?;
    assert_eq!(host(&x.gather(&i, 1).await?).await?, [10., 2.]);
    let vector = i.view(DynLayout::strided(&[2], &[2])?, i.start_offset())?;
    assert_eq!(host(&x.index_select(&vector, 1).await?).await?, [10., 2., 11., 3.]);
    let fill = Tensor::from_slice_on(&[3f32], &[1], device)
        .await?
        .view(DynLayout::strided(&[2, 2], &[0, 0])?, 0)?;
    assert_eq!(
        host(&x.index_add(&vector, &fill, 1).await?).await?,
        [5., 6., 13., 6., 7., 14.]
    );

    // The base and update source may alias: the result is independently owned.
    let reverse = Tensor::from_slice_on(&[2u8, 1, 0], &[3], device).await?;
    assert_eq!(
        host(&base.index_add(&reverse, &base, 1).await?).await?,
        [22., 22., 22., 42., 42., 42.]
    );
    let nan = Tensor::from_slice_on(&[f32::from_bits(0x7fc12345), -0.], &[2], device).await?;
    let reverse = Tensor::from_slice_on(&[1u16, 0, u16::MAX], &[3], device).await?;
    assert_eq!(
        to_le_bytes(&nan.index_select(&reverse, 0).await?).await?,
        [
            (-0f32).to_le_bytes(),
            f32::from_bits(0x7fc12345).to_le_bytes(),
            0f32.to_le_bytes()
        ]
        .as_flattened()
    );

    // Empty updates still copy a nonempty base. Empty source axes can produce
    // sentinel zeros, but must never treat real out-of-range values as zeros.
    let empty = Tensor::from_slice_on::<f32>(&[], &[2, 0], device).await?;
    let empty_ids = Tensor::from_slice_on::<u32>(&[], &[2, 0], device).await?;
    assert_eq!(
        to_le_bytes(&base.scatter_add(&empty_ids, &empty, 1).await?).await?,
        to_le_bytes(&base).await?
    );
    let masked = Tensor::from_slice_on(&[u32::MAX], &[1], device).await?;
    assert_eq!(host(&empty.index_select(&masked, 1).await?).await?, [0., 0.]);
    for bad in [vec![-1i64], vec![3], vec![i64::MAX - 1]] {
        let bad = Tensor::from_slice_on(&bad, &[1], device).await?;
        assert!(base.index_select(&bad, 1).await.is_err());
        let rows = bad.broadcast_as(&[2, 1])?;
        let update = Tensor::from_slice_on(&[1f32, 2.], &[2, 1], device).await?;
        assert!(base.gather(&rows, 1).await.is_err());
        assert!(base.scatter(&rows, &update, 1).await.is_err());
        assert!(base.scatter_add(&rows, &update, 1).await.is_err());
        assert!(base.index_add(&bad, &update, 1).await.is_err());
    }
    let bad = Tensor::from_slice_on(&[0u32, 0], &[2, 1], device).await?;
    let src = Tensor::from_slice_on(&[1f32, 2.], &[2, 1], device).await?;
    assert!(empty.scatter(&bad, &src, 1).await.is_err());
    assert_eq!(before[0], to_le_bytes(&base).await?);
    // A bad index must not leave the GPU context faulted.
    assert_eq!(host(&base.index_select(&ids, 1).await?).await?, host(&selected).await?);
    // Empty layouts have no addressable elements, and may legally carry strides
    // whose unused products would overflow. Neither selection nor base copies
    // may evaluate those products when the source/index operands are empty.
    let empty = Tensor::from_slice_on::<f32>(&[], &[3, 0], device)
        .await?
        .view(DynLayout::strided(&[3, 0], &[usize::MAX, 1])?, 0)?;
    let mask = Tensor::from_slice_on(&[u32::MAX], &[1], device).await?;
    assert_eq!(host(&empty.index_select(&mask, 1).await?).await?, [0.; 3]);
    assert_eq!(
        host(&empty.gather(&mask.broadcast_as(&[3, 1])?, 1).await?).await?,
        [0.; 3]
    );
    let base = Tensor::from_slice_on(&[10f32, 20., 30.], &[3, 1], device).await?;
    let ids = Tensor::from_slice_on::<u32>(&[], &[3, 0], device)
        .await?
        .view(DynLayout::strided(&[3, 0], &[usize::MAX, 1])?, 0)?;
    assert_eq!(
        to_le_bytes(&base.scatter(&ids, &empty, 1).await?).await?,
        to_le_bytes(&base).await?
    );
    assert_eq!(
        to_le_bytes(&base.scatter_add(&ids, &empty, 1).await?).await?,
        to_le_bytes(&base).await?
    );
    assert_eq!(
        to_le_bytes(
            &base
                .index_add(&Tensor::from_slice_on::<u32>(&[], &[0], device).await?, &empty, 1)
                .await?
        )
        .await?,
        to_le_bytes(&base).await?
    );
    // Three-byte IDs stay packed across transfer, strided copy and native reads.
    let table = Tensor::from_slice_on(
        &(0..300_000).map(|id| id as f32).collect::<Vec<_>>(),
        &[300_000, 1],
        device,
    )
    .await?;
    let ids = Tensor::from_slice_on(
        &[0, 99, 65_536, 99, 299_999, 99, U24::MAX, 99, 65_536, 99].map(U24::new),
        &[10],
        device,
    )
    .await?
    .view(DynLayout::strided(&[5], &[2])?, 0)?;
    let packed = ids.contiguous().await?;
    assert_eq!(to_le_bytes(&packed).await?.len(), 15);
    assert_eq!(
        packed.to_device(&Device::Cpu).await?.as_slice::<U24>()?,
        [0, 65_536, 299_999, U24::MAX, 65_536].map(U24::new)
    );
    assert_eq!(
        host(&table.index_select(&ids, 0).await?).await?,
        [0., 65_536., 299_999., 0., 65_536.]
    );
    assert_eq!(
        to_le_bytes(&table.index_select(&packed, 0).await?).await?,
        to_le_bytes(&table.index_select(&ids, 0).await?).await?
    );
    assert!(
        table
            .index_select(&Tensor::from_slice_on(&[U24::new(300_000)], &[1], device).await?, 0)
            .await
            .is_err()
    );
    {
        let table = Tensor::from_slice_on(&[2f32, 3., 5.], &[3, 1], device)
            .await?
            .with_grad()?;
        let ids = Tensor::from_slice_on(&[2, 0, 2, U24::MAX].map(U24::new), &[4], device).await?;
        let gradients = backward(&table.index_select(&ids, 0).await?, None, BackwardMode::Detached).await?;
        assert_eq!(host(gradients.get(&table)?.unwrap()).await?, [1., 0., 2.]);
    }
    device.synchronize().await?;
    Ok(())
}
async fn arithmetic(device: &Device) -> Result<()> {
    let ids = Tensor::from_slice_on(&[0u32, 0, 0], &[3], device).await?;
    let base = Tensor::from_slice_on(&[0f32], &[1], device).await?;
    let source = Tensor::from_slice_on(&[16_777_216f32, 1., -16_777_216.], &[3], device).await?;
    assert_eq!(host(&base.index_add(&ids, &source, 0).await?).await?, [0.]);
    let base = Tensor::from_slice_on(&[0f64], &[1], device).await?;
    let source = Tensor::from_slice_on(&[9_007_199_254_740_992f64, 1., -9_007_199_254_740_992.], &[3], device).await?;
    assert_eq!(
        to_le_bytes(&base.index_add(&ids, &source, 0).await?).await?,
        0f64.to_le_bytes()
    );
    let one = Tensor::from_slice_on(&[0u32], &[1], device).await?;
    let base = Tensor::from_slice_on(&[i64::MAX], &[1], device).await?;
    assert_eq!(
        base.index_add(&one, &Tensor::from_slice_on(&[1i64], &[1], device).await?, 0)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<i64>()?,
        [i64::MIN]
    );
    let base = Tensor::from_slice_on(&[u32::MAX], &[1], device).await?;
    assert_eq!(
        base.index_add(&one, &Tensor::from_slice_on(&[1u32], &[1], device).await?, 0)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<u32>()?,
        [0]
    );
    let ids = Tensor::from_slice_on(&[0u8, 0], &[2], device).await?;
    let half = Tensor::from_slice_on(&[F16::from_f32(2048.)], &[1], device).await?;
    let half_source = Tensor::from_slice_on(&[F16::from_f32(1.); 2], &[2], device).await?;
    assert_eq!(
        to_le_bytes(&half.index_add(&ids, &half_source, 0).await?).await?,
        to_le_bytes(&half).await?
    );
    let bf = Tensor::from_slice_on(&[BF16::from_f32(256.)], &[1], device).await?;
    let bf_source = Tensor::from_slice_on(&[BF16::from_f32(1.); 2], &[2], device).await?;
    assert_eq!(
        to_le_bytes(&bf.index_add(&ids, &bf_source, 0).await?).await?,
        to_le_bytes(&bf).await?
    );
    Ok(())
}
async fn read_layouts(device: &Device) -> Result<()> {
    // A leading singleton and two coalescible trailing dimensions move the
    // selected axis internally, without changing the public shape/order.
    for (len, start, stride) in [
        (16, 0, 1),
        (19, 0, 1),
        (1031, 0, 1),
        (1031, 1, 1),
        (16, 1, 2),
        (1031, 1, 2),
    ] {
        let row = 2 * len;
        let data = (0..start + 6 * row * stride)
            .map(|i| match i % 3 {
                0 => f32::from_bits(0x7fc12345),
                1 => -0.,
                _ => i as f32,
            })
            .collect::<Vec<_>>();
        let storage = Tensor::from_slice_on(&data, &[data.len()], device).await?;
        let source = storage.view(
            DynLayout::strided(
                &[1, 2, 3, 2, len],
                &[6 * row * stride, 3 * row * stride, row * stride, len * stride, stride],
            )?,
            start,
        )?;
        let ids = [2u32, 0, 2, u32::MAX];
        let vector = Tensor::from_slice_on(&ids, &[4], device).await?;
        let broadcast = vector.view(DynLayout::strided(&[1, 2, 4, 2, len], &[0, 0, 1, 0, 0])?, 0)?;
        let mut expected = Vec::new();
        for outer in 0..2 {
            for id in ids {
                for inner in 0..row {
                    let value = if id == u32::MAX {
                        0.
                    } else {
                        data[start + ((outer * 3 + id as usize) * row + inner) * stride]
                    };
                    expected.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
        let selected = source.index_select(&vector, 2).await?;
        assert_eq!(selected.layout().dims().collect::<Vec<_>>(), [1, 2, 4, 2, len]);
        assert_eq!(to_le_bytes(&selected).await?, expected);
        assert_eq!(to_le_bytes(&source.gather(&broadcast, 2).await?).await?, expected);
        let rows = source.view(DynLayout::strided(&[3, row], &[row * stride, stride])?, start)?;
        let row_ids = vector.view(DynLayout::strided(&[4, row], &[1, 0])?, 0)?;
        assert_eq!(
            to_le_bytes(&rows.index_select(&vector, 0).await?).await?,
            expected[..4 * row * 4]
        );
        assert_eq!(
            to_le_bytes(&rows.gather(&row_ids, 0).await?).await?,
            expected[..4 * row * 4]
        );

        // Dense, varying indices must not be mistaken for a slice copy.
        let indices = (0..8 * row)
            .map(|i| if i % 11 == 0 { u32::MAX } else { (i % 3) as u32 })
            .collect::<Vec<_>>();
        let dense = Tensor::from_slice_on(&indices, &[1, 2, 4, 2, len], device).await?;
        expected.clear();
        for (i, &id) in indices.iter().enumerate() {
            let value = if id == u32::MAX {
                0.
            } else {
                data[start + ((i / (4 * row) * 3 + id as usize) * row + i % row) * stride]
            };
            expected.extend_from_slice(&value.to_le_bytes());
        }
        assert_eq!(to_le_bytes(&source.gather(&dense, 2).await?).await?, expected);
        let dense_rows = dense.view(DynLayout::contiguous(&[4, row])?, 0)?;
        assert_eq!(
            to_le_bytes(&rows.gather(&dense_rows, 0).await?).await?,
            expected[..4 * row * 4]
        );
    }
    device.synchronize().await?;
    Ok(())
}
async fn scatter_layouts(device: &Device) -> Result<()> {
    // Partial lane groups/tiles, independent strided views, duplicates across
    // worker iterations and a large axis beyond the cooperative tile limit.
    for count in [17usize, 4097, 8193] {
        for axis in [0, 1] {
            let source_count = if count == 17 { 37 } else { 4099 };
            let shape = if axis == 0 { [count, 5] } else { [5, count] };
            let source_shape = if axis == 0 {
                [source_count, 5]
            } else {
                [5, source_count]
            };
            let base_data = (0..1 + 2 * count * 5).map(|i| 1000. + i as f32).collect::<Vec<_>>();
            let source_data = (0..1 + source_count * 5)
                .map(|i| {
                    if i % 13 == 0 {
                        f32::from_bits(0x7fc12345)
                    } else if i % 7 == 0 {
                        -0.
                    } else {
                        -(i as f32)
                    }
                })
                .collect::<Vec<_>>();
            let mut indices = vec![i64::MAX; 1 + 2 * source_count * 5];
            let mut expected = (0..count * 5).map(|i| base_data[1 + 2 * i]).collect::<Vec<_>>();
            for row in 0..source_shape[0] {
                for column in 0..source_shape[1] {
                    let (j, lane) = if axis == 0 { (row, column) } else { (column, row) };
                    if j % 19 == 0 {
                        continue;
                    }
                    let id = ((j % 127) * 31 + lane * 3) % count;
                    indices[1 + 2 * (row * source_shape[1] + column)] = id as i64;
                    let target = if axis == 0 {
                        id * shape[1] + column
                    } else {
                        row * shape[1] + id
                    };
                    expected[target] = source_data[1 + row + column * source_shape[0]];
                }
            }
            let base = Tensor::from_slice_on(&base_data, &[base_data.len()], device)
                .await?
                .view(DynLayout::strided(&shape, &[2 * shape[1], 2])?, 1)?;
            let source = Tensor::from_slice_on(&source_data, &[source_data.len()], device)
                .await?
                .view(DynLayout::strided(&source_shape, &[1, source_shape[0]])?, 1)?;
            let ids = Tensor::from_slice_on(&indices, &[indices.len()], device)
                .await?
                .view(DynLayout::strided(&source_shape, &[2 * source_shape[1], 2])?, 1)?;
            let before = [
                to_le_bytes(&base).await?,
                to_le_bytes(&source).await?,
                to_le_bytes(&ids).await?,
            ];
            let output = base.scatter(&ids, &source, axis).await?;
            assert_eq!(
                to_le_bytes(&output).await?,
                expected.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>()
            );
            assert!(!output.shares_storage(&base));
            assert_eq!(
                [
                    to_le_bytes(&base).await?,
                    to_le_bytes(&source).await?,
                    to_le_bytes(&ids).await?
                ],
                before
            );
            let mut vector_data = vec![i64::MAX; 1 + 2 * source_count];
            for j in 0..source_count {
                if j % 19 != 0 {
                    vector_data[1 + 2 * j] = ((j % 127) * 31 % count) as i64;
                }
            }
            let vector_ids = Tensor::from_slice_on(&vector_data, &[vector_data.len()], device)
                .await?
                .view(DynLayout::strided(&[source_count], &[2])?, 1)?;
            for vector in [false, true] {
                // Scatter-add checks exact, order-independent sums; index-add
                // retains the cancellation-sensitive source-order contract.
                let add_data = (0..1 + source_count * 5)
                    .map(|i| {
                        if vector {
                            match i % 3 {
                                0 => 16_777_216f32,
                                1 => 1.,
                                _ => -16_777_216.,
                            }
                        } else {
                            (i % 19) as f32 - 9.
                        }
                    })
                    .collect::<Vec<_>>();
                let add_strides = if vector {
                    [1, source_shape[0]]
                } else {
                    [source_shape[1], 1]
                };
                let add_source = Tensor::from_slice_on(&add_data, &[add_data.len()], device)
                    .await?
                    .view(DynLayout::strided(&source_shape, &add_strides)?, 1)?;
                let add_before = [to_le_bytes(&add_source).await?, to_le_bytes(&vector_ids).await?];
                let mut expected = (0..count * 5).map(|i| base_data[1 + 2 * i]).collect::<Vec<_>>();
                for row in 0..source_shape[0] {
                    for column in 0..source_shape[1] {
                        let j = if axis == 0 { row } else { column };
                        let id = if vector {
                            vector_data[1 + 2 * j]
                        } else {
                            indices[1 + 2 * (row * source_shape[1] + column)]
                        };
                        if id == i64::MAX {
                            continue;
                        }
                        let target = if axis == 0 {
                            id as usize * shape[1] + column
                        } else {
                            row * shape[1] + id as usize
                        };
                        expected[target] += add_data[1 + row * add_strides[0] + column * add_strides[1]];
                    }
                }
                let output = if vector {
                    base.index_add(&vector_ids, &add_source, axis).await?
                } else {
                    base.scatter_add(&ids, &add_source, axis).await?
                };
                assert_eq!(
                    to_le_bytes(&output).await?,
                    expected.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()
                );
                assert!(!output.shares_storage(&base));
                if !vector {
                    let output = base
                        .to_dtype(clumsy_tensor::DType::F64)
                        .await?
                        .scatter_add(&ids, &add_source.to_dtype(clumsy_tensor::DType::F64).await?, axis)
                        .await?;
                    assert_eq!(
                        to_le_bytes(&output).await?,
                        expected
                            .iter()
                            .flat_map(|&v| (v as f64).to_le_bytes())
                            .collect::<Vec<_>>()
                    );
                }
                assert_eq!(
                    [to_le_bytes(&add_source).await?, to_le_bytes(&vector_ids).await?],
                    add_before
                );
            }
            assert_eq!(to_le_bytes(&base).await?, before[0]);
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_indexing() -> Result<()> {
    operations(&Device::Cpu).await?;
    arithmetic(&Device::Cpu).await?;
    read_layouts(&Device::Cpu).await?;
    scatter_layouts(&Device::Cpu).await
}

#[cfg(feature = "wgpu")]
#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_indexing() -> Result<()> {
    use sha2::{
        Digest,
        Sha256,
    };
    let owner = Device::from_env()?;
    clumsy_tensor::transfer::set_auto_transfer(false);
    let Device::Dynamic(device) = &owner else {
        anyhow::bail!("select a WGPU device")
    };
    eprintln!("WGPU {:?}", clumsy_wgpu_backend::adapter_info(device.erased()).unwrap());
    let shaders =
        clumsy_kernels::catalogue::with_variant(&clumsy_kernels::INDEXING, device.erased().backend(), |_, v| {
            v.and_then(clumsy_kernels::Variant::shaders)
        })
        .expect("embedded indexing shaders");
    for (format, bytes) in shaders.archives() {
        eprintln!("WGPU indexing {format}_sha256={:02x?}", &Sha256::digest(bytes)[..]);
    }
    operations(&owner).await?;
    chunked_validation_and_grouped_adjoint(&owner).await?;
    // Crop both off-axis dimensions. The untouched rows must not read
    // outside either the indices or the supplied cotangent.
    let table = Tensor::from_slice_on(&[BF16::from_f32(3.); 12], &[2, 3, 2], &owner)
        .await?
        .with_grad()?;
    let cropped = Tensor::from_slice_on(&[2u16, 0, 2], &[1, 3, 1], &owner).await?;
    let seed = Tensor::from_slice_on(&[2f32, 4., 6.], &[1, 3, 1], &owner).await?;
    let gradients = backward(&table.gather(&cropped, 1).await?, Some(&seed), BackwardMode::Detached).await?;
    assert_eq!(
        host(gradients.get(&table)?.unwrap()).await?,
        [4., 0., 0., 0., 8., 0., 0., 0., 0., 0., 0., 0.]
    );
    let base = Tensor::from_slice_on(&[1f32, 2., 3.], &[3], &owner)
        .await?
        .with_grad()?;
    let src = Tensor::from_slice_on(&[4f32, 5., 6., 7.], &[4], &owner)
        .await?
        .with_grad()?;
    let ids = Tensor::from_slice_on(&[2u32, 0, 2, u32::MAX], &[4], &owner).await?;
    let seed = Tensor::from_slice_on(&[8f32, 9., 10.], &[3], &owner).await?;
    for (value, ds, db) in [
        (base.scatter(&ids, &src, 0).await?, [0., 8., 10., 0.], [0., 9., 0.]),
        (
            base.scatter_add(&ids, &src, 0).await?,
            [10., 8., 10., 0.],
            [8., 9., 10.],
        ),
        (base.index_add(&ids, &src, 0).await?, [10., 8., 10., 0.], [8., 9., 10.]),
    ] {
        let gradients = backward(&value, Some(&seed), BackwardMode::Detached).await?;
        assert_eq!(host(gradients.get(&src)?.unwrap()).await?, ds);
        assert_eq!(host(gradients.get(&base)?.unwrap()).await?, db);
    }
    Ok(())
}

async fn chunked_validation_and_grouped_adjoint(device: &Device) -> Result<()> {
    let base = Tensor::from_slice_on(&[10f32, 11., 12., 20., 21., 22.], &[2, 3], device)
        .await?
        .with_grad()?;
    let mut values = vec![0u32; 1105];
    values[17] = u32::MAX;
    values[1024] = 3;
    values[1104] = 3;
    for (earlier, position) in [(false, 1024), (true, 31)] {
        if earlier {
            values[31] = 3;
        }
        let ids = Tensor::from_slice_on(&values, &[values.len()], device).await?;
        let error = base.index_select(&ids, 1).await.unwrap_err();
        assert!(error.to_string().contains(&format!("logical position {position}")));
    }
    for position in [31, 1024, 1104] {
        values[position] = 0;
    }
    let ids = Tensor::from_slice_on(&values, &[values.len()], device).await?;
    let mut expected = vec![10.; values.len()];
    expected.extend(vec![20.; values.len()]);
    expected[17] = 0.;
    expected[values.len() + 17] = 0.;
    assert_eq!(host(&base.index_select(&ids, 1).await?).await?, expected);

    let vector = Tensor::from_slice_on(&[2u32, 0, 2, u32::MAX], &[4], device).await?;
    let matrix = Tensor::from_slice_on(&[2u32, 0, 2, u32::MAX, 1, 1, u32::MAX, 0], &[2, 4], device).await?;
    let seed = Tensor::from_slice_on(&[1f32, 2., 3., 4., 5., 6., 7., 8.], &[2, 4], device).await?;
    for (selected, expected) in [
        (base.index_select(&vector, 1).await?, [2., 0., 4., 6., 0., 12.]),
        (base.gather(&matrix, 1).await?, [2., 0., 4., 8., 11., 0.]),
    ] {
        let gradients = backward(&selected, Some(&seed), BackwardMode::Detached).await?;
        assert_eq!(host(gradients.get(&base)?.unwrap()).await?, expected);
    }
    Ok(())
}

async fn ordered_update_batches(device: &Device) -> Result<()> {
    let width = 8193;
    let count = 1025;
    let indices: Vec<u32> = (0..count)
        .map(|j| if j % 11 == 0 { u32::MAX } else { [0, 4096, 8192][j % 3] })
        .collect();
    let ids = Tensor::from_slice_on(&indices, &[count], device).await?;
    for dtype in [clumsy_tensor::DType::F32, clumsy_tensor::DType::BF16] {
        let round = |v: f32| {
            if dtype == clumsy_tensor::DType::BF16 {
                BF16::from_f32(v).to_f32()
            } else {
                v
            }
        };
        let large = if dtype == clumsy_tensor::DType::BF16 {
            256.
        } else {
            1e20
        };
        let source: Vec<f32> = (0..2 * count)
            .map(|j| {
                if indices[j % count] == u32::MAX {
                    f32::NAN
                } else {
                    [large, 1., -large, 3.][j % 4]
                }
            })
            .collect();
        let mut expected = vec![1f32; 2 * width];
        for row in 0..2 {
            for (j, &id) in indices.iter().enumerate() {
                if id != u32::MAX {
                    let at = row * width + id as usize;
                    expected[at] = round(expected[at] + round(source[row * count + j]));
                }
            }
        }
        let base = Tensor::from_slice_on(&vec![1f32; 2 * width], &[2, width], device)
            .await?
            .to_dtype(dtype)
            .await?;
        let source = Tensor::from_slice_on(&source, &[2, count], device)
            .await?
            .to_dtype(dtype)
            .await?;
        let output = base
            .index_add(&ids, &source, 1)
            .await?
            .to_dtype(clumsy_tensor::DType::F32)
            .await?;
        assert_eq!(
            host(&output).await?.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_grouped_indexing_boundaries() -> Result<()> {
    chunked_validation_and_grouped_adjoint(&Device::Cpu).await?;
    ordered_update_batches(&Device::Cpu).await
}

/// A CUDA device on the images a caller exported, or on the kernels embedded with the `cuda` feature.
#[cfg(feature = "cuda")]
fn cuda() -> Result<Device> {
    match std::env::var("CLUMSY_TEST_KERNEL_IMAGES") {
        Ok(directory) => Device::cuda_with_images(
            0,
            clumsy_kernels::Image::from_directory(std::path::Path::new(&directory))?,
        ),
        Err(_) => Device::cuda(0),
    }
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires current CUDA images, embedded or in CLUMSY_TEST_KERNEL_IMAGES"]
async fn cuda_grouped_indexing_boundaries() -> Result<()> {
    let device = cuda()?;
    chunked_validation_and_grouped_adjoint(&device).await?;
    ordered_update_batches(&device).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires current HIP images in CLUMSY_TEST_KERNEL_IMAGES"]
async fn hip_grouped_indexing_boundaries() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    let device = Device::hip_with_images(0, images)?;
    chunked_validation_and_grouped_adjoint(&device).await?;
    ordered_update_batches(&device).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires current CUDA images, embedded or in CLUMSY_TEST_KERNEL_IMAGES"]
async fn cuda_indexing() -> Result<()> {
    let device = cuda()?;
    operations(&device).await?;
    arithmetic(&device).await?;
    read_layouts(&device).await?;
    scatter_layouts(&device).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires current HIP images in CLUMSY_TEST_KERNEL_IMAGES"]
async fn hip_indexing() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    let device = Device::hip_with_images(0, images)?;
    operations(&device).await?;
    arithmetic(&device).await?;
    read_layouts(&device).await?;
    scatter_layouts(&device).await
}

#[clumsy_compute_macros::test]
async fn invalid_shapes_dtypes_and_training_guards() -> Result<()> {
    let x = Tensor::from_slice(&[1f32, 2.], &[1, 2])?;
    let ids = Tensor::from_slice(&[0u32], &[1])?;
    assert!(x.index_select(&ids, 2).await.is_err());
    assert!(x.index_select(&ids.reshape(&[1, 1])?, 1).await.is_err());
    assert!(x.gather(&ids, 1).await.is_err());
    assert!(x.gather(&Tensor::from_slice(&[0u32; 4], &[2, 2])?, 1).await.is_err());
    assert!(x.index_select(&x, 1).await.is_err());
    assert!(x.index_select(&Tensor::from_slice(&[0i32], &[1])?, 1).await.is_err());
    assert!(
        Tensor::from_slice(&[1u64, 2], &[2])?
            .index_select(&ids, 0)
            .await
            .is_err()
    );
    assert!(x.index_add(&ids, &x, 1).await.is_err());
    assert!(x.scatter(&ids, &x, 1).await.is_err());
    let int = Tensor::from_slice(&[1i64, 2], &[1, 2])?;
    assert!(
        x.index_add(&Tensor::from_slice(&[0u32, 1], &[2])?, &int, 1)
            .await
            .is_err()
    );
    {
        let tracked = x.clone().with_grad()?;
        let indices = Tensor::from_slice(&[0u32, 1], &[1, 2])?;
        assert!(
            backward(&tracked.index_select(&ids, 1).await?, None, BackwardMode::Detached)
                .await?
                .get(&tracked)
                .unwrap()
                .is_some()
        );
        assert!(
            backward(&tracked.gather(&indices, 1).await?, None, BackwardMode::Detached)
                .await?
                .get(&tracked)
                .unwrap()
                .is_some()
        );
        assert!(
            backward(&x.scatter(&indices, &tracked, 1).await?, None, BackwardMode::Detached)
                .await?
                .get(&tracked)
                .unwrap()
                .is_some()
        );
        assert!(
            backward(
                &tracked.scatter_add(&indices, &x, 1).await?,
                None,
                BackwardMode::Detached
            )
            .await?
            .get(&tracked)
            .unwrap()
            .is_some()
        );
        assert!(
            backward(
                &tracked
                    .index_add(&ids, &x.view(DynLayout::contiguous(&[1, 1])?, 0)?, 1)
                    .await?,
                None,
                BackwardMode::Detached
            )
            .await?
            .get(&tracked)
            .unwrap()
            .is_some()
        );
    }
    assert!(
        clumsy_tensor::capture::with_capture(async { x.index_select(&ids, 1).await })
            .await
            .is_err()
    );
    let encoded =
        clumsy_tensor::quantized::with_fp8_scale(&Tensor::from_slice(&[clumsy_tensor::F8E4M3FN::ONE; 32], &[32])?, 1.)
            .await?;
    assert!(encoded.index_select(&ids, 0).await.is_err());
    Ok(())
}
#[cfg(all(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA/HIP owners, deliberately with no kernel images"]
async fn empty_indices_need_no_images_and_mixed_owners_reject() -> Result<()> {
    for device in [
        Device::cuda_with_images(0, Vec::new())?,
        Device::hip_with_images(0, Vec::new())?,
    ] {
        let x = Tensor::from_slice_on::<f32>(&[], &[0, 2], &device).await?;
        let ids = Tensor::from_slice_on(&[99u32], &[1], &device).await?;
        assert_eq!(
            x.index_select(&ids, 1).await?.layout().dims().collect::<Vec<_>>(),
            [0, 1]
        );
        let ids = Tensor::from_slice_on::<u32>(&[], &[0, 2], &device).await?;
        assert_eq!(x.gather(&ids, 1).await?.numel(), 0);
        assert_eq!(x.scatter(&ids, &x, 1).await?.numel(), 0);
        assert_eq!(x.scatter_add(&ids, &x, 1).await?.numel(), 0);
        let vector = Tensor::from_slice_on(&[0u32, 1], &[2], &device).await?;
        assert_eq!(x.index_add(&vector, &x, 1).await?.numel(), 0);
        assert!(x.index_select(&Tensor::from_slice::<u32>(&[], &[0])?, 1).await.is_err());
    }
    Ok(())
}
