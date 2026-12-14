use clumsy_tensor::{
    DynLayout,
    Tensor,
    TensorError,
    TensorMut,
};

#[clumsy_compute_macros::test]
async fn cast_import_retains_writable_ownership_without_changing_source_bytes() -> clumsy_tensor::Result<()> {
    use clumsy_tensor::{
        DType,
        Device,
    };
    let bytes = [0x3f80u16, 0xc000].map(u16::to_le_bytes);
    let mut value =
        TensorMut::from_le_bytes_cast(bytes.as_flattened(), DType::BF16, DType::F32, &[2], &Device::Cpu).await?;
    assert_eq!(value.as_slice::<f32>()?, [1., -2.]);
    let alias = value.to_tensor();
    value.fill(3f32).await?;
    assert_eq!(alias.as_slice::<f32>()?, [3., 3.]);
    assert_eq!(bytes, [[0x80, 0x3f], [0, 0xc0]]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn shared_handles_observe_writes_and_copy_is_independent() {
    let mut value = TensorMut::from_slice(&[1f32, 2., 3., 4.], &[2, 2]).unwrap();
    let alias = value.to_tensor();
    let view = alias.permute(&[1, 0]).unwrap();
    let snapshot = alias.copy().await.unwrap();
    let mut other_writer = value.clone();
    let address = alias.as_slice::<f32>().unwrap().as_ptr();
    value.fill(5f32).await.unwrap();
    assert_eq!(alias.as_slice::<f32>().unwrap(), &[5.; 4]);
    other_writer.add_assign(&snapshot).await.unwrap();
    assert_eq!(alias.as_slice::<f32>().unwrap(), &[6., 7., 8., 9.]);
    assert_eq!(view.get::<f32>(&[1, 0]).unwrap(), 7.);
    assert_eq!(snapshot.as_slice::<f32>().unwrap(), &[1., 2., 3., 4.]);
    assert_eq!(alias.as_slice::<f32>().unwrap().as_ptr(), address);
    assert!(value.shares_storage(&alias));
    assert!(!value.shares_storage(&snapshot));
}

#[clumsy_compute_macros::test]
async fn only_an_active_slice_borrow_blocks_writes() {
    let mut value = TensorMut::from_slice(&[2f64, 3.], &[2]).unwrap();
    let alias = value.to_tensor();
    let read = alias.as_slice::<f64>().unwrap();
    let error = value.fill(0f64).await.unwrap_err();
    assert_eq!(error.downcast_ref::<TensorError>(), Some(&TensorError::StorageBorrow));
    assert_eq!(read, &[2., 3.]);
    drop(read);
    value.fill(0f64).await.unwrap();
    assert_eq!(alias.as_slice::<f64>().unwrap(), &[0., 0.]);
}

#[clumsy_compute_macros::test]
async fn dense_destination_accepts_strided_and_broadcast_reads() {
    let source = Tensor::from_slice(&[1f32, 2., 3., 4., 5., 6.], &[2, 3])
        .unwrap()
        .permute(&[1, 0])
        .unwrap();
    let mut target = TensorMut::from_slice(&[0f32; 6], &[3, 2]).unwrap();
    let address = target.as_slice::<f32>().unwrap().as_ptr();
    target.set(&source).await.unwrap();
    assert_eq!(target.as_slice::<f32>().unwrap(), &[1., 4., 2., 5., 3., 6.]);
    let scalar = Tensor::from_slice(&[10f32], &[]).unwrap();
    let broadcast = scalar.view(DynLayout::strided(&[3, 2], &[0, 0]).unwrap(), 0).unwrap();
    target.add_assign(&broadcast).await.unwrap();
    assert_eq!(target.as_slice::<f32>().unwrap(), &[11., 14., 12., 15., 13., 16.]);
    assert_eq!(target.as_slice::<f32>().unwrap().as_ptr(), address);
    assert!(target.layout().is_contiguous());
}

#[clumsy_compute_macros::test]
async fn set_region_writes_partial_trailing_regions_block_by_block() {
    let mut target = TensorMut::from_slice(&[0f32; 24], &[2, 3, 4]).unwrap();
    let block = Tensor::from_slice(&[1f32, 2., 3., 4., 5., 6., 7., 8.], &[2, 2, 2]).unwrap();
    target.set_region(&[0, 1, 1], &block).await.unwrap();
    let mut expected = [0f32; 24];
    for (index, value) in [
        (5, 1.),
        (6, 2.),
        (9, 3.),
        (10, 4.),
        (17, 5.),
        (18, 6.),
        (21, 7.),
        (22, 8.),
    ] {
        expected[index] = value;
    }
    assert_eq!(target.as_slice::<f32>().unwrap(), &expected);

    // A strided source into a strided region, then a full-width region (one copy).
    let source = Tensor::from_slice(&[10f32, 20., 30., 40.], &[2, 2])
        .unwrap()
        .permute(&[1, 0])
        .unwrap()
        .unsqueeze(0)
        .unwrap();
    target.set_region(&[1, 1, 2], &source).await.unwrap();
    expected[18] = 10.;
    expected[19] = 30.;
    expected[22] = 20.;
    expected[23] = 40.;
    assert_eq!(target.as_slice::<f32>().unwrap(), &expected);
    let row = Tensor::from_slice(&[9f32; 4], &[1, 1, 4]).unwrap();
    target.set_region(&[1, 0, 0], &row).await.unwrap();
    expected[12..16].fill(9.);
    assert_eq!(target.as_slice::<f32>().unwrap(), &expected);
    // A broadcast (stride-0) source: every block re-reads the same element.
    let scalar = Tensor::from_slice(&[7f32], &[]).unwrap();
    let broadcast = scalar
        .view(DynLayout::strided(&[2, 1, 2], &[0, 0, 0]).unwrap(), 0)
        .unwrap();
    target.set_region(&[0, 0, 1], &broadcast).await.unwrap();
    for index in [1, 2, 13, 14] {
        expected[index] = 7.;
    }
    assert_eq!(target.as_slice::<f32>().unwrap(), &expected);
    assert!(target.set_region(&[0, 2, 3], &block).await.is_err());
    assert!(target.set_region(&[0, 0], &block).await.is_err());
    assert_eq!(target.as_slice::<f32>().unwrap(), &expected);
}

#[clumsy_compute_macros::test]
async fn exact_self_updates_are_defined_and_other_overlap_is_rejected() {
    let mut target = TensorMut::from_slice(&[1f32, 2., 3., 4.], &[2, 2]).unwrap();
    let alias = target.to_tensor();
    target.set(&alias).await.unwrap();
    target.add_assign(&alias).await.unwrap();
    assert_eq!(alias.as_slice::<f32>().unwrap(), &[2., 4., 6., 8.]);
    let transpose = alias.permute(&[1, 0]).unwrap();
    assert_eq!(
        target.set(&transpose).await.unwrap_err().downcast_ref::<TensorError>(),
        Some(&TensorError::AliasedMutation)
    );
    assert_eq!(
        target
            .add_assign(&transpose)
            .await
            .unwrap_err()
            .downcast_ref::<TensorError>(),
        Some(&TensorError::AliasedMutation)
    );
    assert_eq!(alias.as_slice::<f32>().unwrap(), &[2., 4., 6., 8.]);
    target.set(&transpose.copy().await.unwrap()).await.unwrap();
    assert_eq!(alias.as_slice::<f32>().unwrap(), &[2., 6., 4., 8.]);
}

#[clumsy_compute_macros::test]
async fn validation_precedes_writes_and_empty_buffers_work() {
    let mut target = TensorMut::from_slice(&[1f32, 2.], &[2]).unwrap();
    assert!(target.fill(3u32).await.is_err());
    assert!(target.set(&Tensor::from_slice(&[3f32], &[1]).unwrap()).await.is_err());
    assert!(
        target
            .add_assign(&Tensor::from_slice(&[3f64, 4.], &[2]).unwrap())
            .await
            .is_err()
    );
    assert_eq!(target.as_slice::<f32>().unwrap(), &[1., 2.]);
    let mut empty = TensorMut::from_slice::<f32>(&[], &[0, 2]).unwrap();
    empty.fill(7f32).await.unwrap();
    empty.add_assign(&empty.to_tensor()).await.unwrap();
    assert!(empty.as_slice::<f32>().unwrap().is_empty());
    let mut bits = TensorMut::from_slice(&[1u64, 2], &[2]).unwrap();
    bits.fill(u64::MAX).await.unwrap();
    assert_eq!(bits.as_slice::<u64>().unwrap(), &[u64::MAX; 2]);
}

#[clumsy_compute_macros::test]
async fn unwind_releases_the_cpu_read_guard() {
    let mut target = TensorMut::from_slice(&[1f32], &[]).unwrap();
    let alias = target.to_tensor();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _read = alias.as_slice::<f32>().unwrap();
        panic!("intentional read-guard unwind");
    }));
    assert!(result.is_err());
    target.fill(9f32).await.unwrap();
    assert_eq!(alias.as_slice::<f32>().unwrap(), &[9.]);
}

#[clumsy_compute_macros::test]
async fn forward_traversal_holds_read_access_through_custom_scalar_calls() {
    use clumsy_compute::ops::BinaryOp;
    use std::cell::RefCell;
    struct AttemptsWrite(RefCell<TensorMut>);
    impl BinaryOp<f32> for AttemptsWrite {
        type Output = f32;
        fn scalar(&self, a: f32, b: f32) -> f32 {
            assert_eq!(
                clumsy_runtime::block_on(self.0.borrow_mut().fill(99f32))
                    .unwrap_err()
                    .downcast_ref::<TensorError>(),
                Some(&TensorError::StorageBorrow)
            );
            a + b
        }
    }
    let value = TensorMut::from_slice(&[2f32; 17], &[17]).unwrap();
    let alias = value.to_tensor();
    let op = AttemptsWrite(RefCell::new(value));
    let output = alias.map_binary(&alias, &op).await.unwrap();
    assert_eq!(output.as_slice::<f32>().unwrap(), &[4.; 17]);
    assert_eq!(alias.as_slice::<f32>().unwrap(), &[2.; 17]);
    op.0.into_inner().fill(3f32).await.unwrap();
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA device"]
async fn cuda_fill_set_and_strided_copy_use_the_data_family() {
    fill_set_and_strided_copy(clumsy_tensor::Device::cuda(0).unwrap()).await;
}

#[cfg(any(feature = "cuda", feature = "hip"))]
async fn fill_set_and_strided_copy(device: clumsy_tensor::Device) {
    use clumsy_tensor::{
        Device,
        DynLayout,
    };
    let mut value = TensorMut::from_slice_on(&[2f32; 17], &[17], &device).await.unwrap();
    let source = Tensor::from_slice_on(&[3f32; 17], &[17], &device).await.unwrap();
    let output = value.add(&source).await.unwrap().to_device(&Device::Cpu).await.unwrap();
    assert_eq!(output.as_slice::<f32>().unwrap(), &[5.; 17]);

    value.fill(7f32).await.unwrap();
    assert_eq!(
        value.to_device(&Device::Cpu).await.unwrap().as_slice::<f32>().unwrap(),
        &[7.; 17]
    );
    value.set(&source).await.unwrap();
    assert_eq!(
        value.to_device(&Device::Cpu).await.unwrap().as_slice::<f32>().unwrap(),
        &[3.; 17]
    );

    let backing: Vec<f32> = (0..24).map(|v| v as f32).collect();
    let backing = Tensor::from_slice_on(&backing, &[24], &device).await.unwrap();
    let strided = backing.view(DynLayout::strided(&[2, 3], &[6, 2]).unwrap(), 1).unwrap();
    let mut target = TensorMut::from_slice_on(&[0f32; 6], &[2, 3], &device).await.unwrap();
    target.set(&strided).await.unwrap();
    assert_eq!(
        target.to_device(&Device::Cpu).await.unwrap().as_slice::<f32>().unwrap(),
        &[1., 3., 5., 7., 9., 11.]
    );
    let copied = strided.copy().await.unwrap().to_device(&Device::Cpu).await.unwrap();
    assert_eq!(copied.as_slice::<f32>().unwrap(), &[1., 3., 5., 7., 9., 11.]);

    let row = Tensor::from_slice_on(&[4f32, 5., 6.], &[3], &device).await.unwrap();
    let broadcast = row.view(DynLayout::strided(&[2, 3], &[0, 1]).unwrap(), 0).unwrap();
    target.set(&broadcast).await.unwrap();
    assert_eq!(
        target.to_device(&Device::Cpu).await.unwrap().as_slice::<f32>().unwrap(),
        &[4., 5., 6., 4., 5., 6.]
    );
    let mut grid = TensorMut::from_slice_on(&[0f32; 12], &[3, 4], &device).await.unwrap();
    let block = Tensor::from_slice_on(&[1f32, 2., 3., 4.], &[2, 2], &device)
        .await
        .unwrap();
    grid.set_region(&[1, 1], &block).await.unwrap();
    assert_eq!(
        grid.to_device(&Device::Cpu).await.unwrap().as_slice::<f32>().unwrap(),
        &[0., 0., 0., 0., 0., 1., 2., 0., 0., 3., 4., 0.]
    );

    let alias = value.to_tensor();
    value.add_assign(&source).await.unwrap();
    assert_eq!(
        alias.to_device(&Device::Cpu).await.unwrap().as_slice::<f32>().unwrap(),
        [6.; 17]
    );
    value.add_assign(&alias).await.unwrap();
    assert_eq!(
        alias.to_device(&Device::Cpu).await.unwrap().as_slice::<f32>().unwrap(),
        [12.; 17]
    );
    let layout = DynLayout::strided(&[2; 7], &[257, 109, 47, 19, 7, 3, 1]).unwrap();
    let values: Vec<_> = (0..layout.span_elements() + 3).map(|i| i as f32).collect();
    let expected = Tensor::from_slice(&values, &[values.len()])
        .unwrap()
        .view(layout, 1)
        .unwrap();
    assert_eq!(
        expected
            .to_device(&device)
            .await
            .unwrap()
            .copy()
            .await
            .unwrap()
            .to_le_bytes()
            .await
            .unwrap(),
        expected.to_le_bytes().await.unwrap()
    );
    assert!(value.with_grad().unwrap().requires_grad());
    device.synchronize().await.unwrap();
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA device"]
async fn cuda_data_fill_and_copy_cover_every_storage_dtype() {
    data_all_dtypes(clumsy_tensor::Device::cuda(0).unwrap()).await;
}

#[clumsy_compute_macros::test]
async fn data_fill_and_copy_cover_every_storage_dtype() {
    data_all_dtypes(clumsy_tensor::Device::Cpu).await;
}

/// Every dense scalar through the fill and copy entries of the word that
/// moves it. U24 has no word of its width: its bytes are the innermost axis of
/// a byte copy, and its fill is a copy of one broadcast value.
async fn data_all_dtypes(device: clumsy_tensor::Device) {
    use clumsy_compute::memory::MemoryValue;
    use clumsy_tensor::{
        BF16,
        Device,
        F4E2M1FN,
        F8E4M3FN,
        F8E5M2,
        F8E8M0FNU,
        F16,
        U24,
    };
    fn bytes<T: MemoryValue>(values: &[T]) -> &[u8] {
        unsafe { core::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
    }
    macro_rules! case {
        ($ty:ty, $initial:expr, $fill:expr) => {{
            let initial: [$ty; 3] = [$initial; 3];
            let fill: $ty = $fill;
            let expected: [$ty; 3] = [fill; 3];
            let mut value = TensorMut::from_slice_on(&initial, &[3], &device).await.unwrap();
            value.fill(fill).await.unwrap();
            let host = value.copy().await.unwrap().to_device(&Device::Cpu).await.unwrap();
            let host = host.as_slice::<$ty>().unwrap();
            assert_eq!(bytes(&host), bytes(&expected), "{}", stringify!($ty));
        }};
    }
    case!(u8, 1, 0xa5);
    case!(i8, -3, 7);
    case!(u16, 1, 0xa55a);
    case!(i16, -3, 1234);
    case!(u32, 1, 0xa55a_1234);
    case!(i32, -3, 1234567);
    case!(u64, 1, 0xa55a_1234_5678_9abc);
    case!(i64, -3, 123456789);
    case!(f32, 1.25, -0.0);
    case!(f64, 1.25, -0.0);
    case!(F16, F16::from_bits(0x3c00), F16::from_bits(0x8000));
    case!(BF16, BF16::from_bits(0x3f80), BF16::from_bits(0x8000));
    case!(F8E4M3FN, F8E4M3FN::from_bits(0x38), F8E4M3FN::from_bits(0x80));
    case!(F8E5M2, F8E5M2::from_bits(0x3c), F8E5M2::from_bits(0x80));
    case!(F8E8M0FNU, F8E8M0FNU::from_bits(0x7f), F8E8M0FNU::from_bits(0x81));
    case!(F4E2M1FN, F4E2M1FN::from_bits(0x2), F4E2M1FN::from_bits(0x9));
    case!(U24, U24::new(1), U24::new(0x12_3456));
    let filled = TensorMut::full(U24::new(0xfe_dcba), &[2, 5], &device).await.unwrap();
    let host = filled.as_tensor().to_device(&Device::Cpu).await.unwrap();
    assert_eq!(host.layout().dims().collect::<Vec<_>>(), [2, 5]);
    assert_eq!(
        bytes(&host.as_slice::<U24>().unwrap()),
        bytes(&[U24::new(0xfe_dcba); 10])
    );
    let ids: Vec<U24> = (0..6).map(|at| U24::new(at * 0x01_0203 + 7)).collect();
    let source = Tensor::from_slice_on(&ids, &[2, 3], &device).await.unwrap();
    let swapped = source.permute(&[1, 0]).unwrap().copy().await.unwrap();
    let host = swapped.to_device(&Device::Cpu).await.unwrap();
    assert_eq!(
        bytes(&host.as_slice::<U24>().unwrap()),
        bytes(&[0, 3, 1, 4, 2, 5].map(|at| ids[at]))
    );
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP data and arity families"]
async fn hip_fill_copy_and_accumulation() {
    let device = clumsy_tensor::Device::hip(0).unwrap();
    fill_set_and_strided_copy(device.clone()).await;
    data_all_dtypes(device).await;
}
