use clumsy_tensor::bytes::{
    from_le_bytes,
    read_le_bytes,
    to_le_bytes,
};
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    Result,
    Storage,
    Tensor,
    TensorMut,
};

#[clumsy_compute_macros::test]
async fn little_endian_bytes_preserve_native_encodings_and_expansion_components() -> Result<()> {
    for dtype in DType::ALL {
        let bytes: Vec<_> = (0..dtype.size_in_bytes() * 6)
            .map(|i| {
                if dtype == DType::F4E2M1FN {
                    (i % 16) as u8
                } else {
                    [0, 0xff, 0x80, 0x7f, 0x55, 0xaa][i % 6]
                }
            })
            .collect();
        let tensor = from_le_bytes(&bytes, dtype, &[2, 3], &Device::Cpu).await;
        if matches!(dtype, DType::BigInteger { .. } | DType::UBigInteger { .. }) {
            assert!(tensor.is_err());
            continue;
        }
        let tensor = tensor?;
        assert_eq!(tensor.dtype(), dtype);
        assert_eq!(to_le_bytes(&tensor).await?, bytes);
        assert_eq!(tensor.storage().num_bytes(), bytes.len());
    }
    let bits = 0x7ff8_0000_0000_0042u64;
    let tensor = from_le_bytes(&bits.to_le_bytes(), DType::F64, &[], &Device::Cpu).await?;
    assert_eq!(tensor.as_slice::<f64>()?[0].to_bits(), bits);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn decimal_bytes_preserve_coefficient_words_and_signed_scale() -> Result<()> {
    use clumsy_compute::{
        BigDecimal,
        BigInteger,
    };
    let words = [0xffff_ff85u32, u32::MAX, u32::MAX, (-2i32) as u32];
    let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let value = from_le_bytes(&bytes, DType::DECIMAL128, &[], &Device::Cpu).await?;
    assert_eq!(
        value.as_slice::<BigDecimal<3>>()?[0],
        BigDecimal::from_parts(BigInteger::from(-123i32), -2)
    );
    assert_eq!(to_le_bytes(&value).await?, bytes);
    let scaled_zero = BigDecimal::<15>::from_parts(BigInteger::ZERO, i32::MIN);
    let zero = Tensor::from_slice(&[scaled_zero], &[1])?;
    let encoded = to_le_bytes(&zero).await?;
    assert_eq!(&encoded[..60], &[0; 60]);
    assert_eq!(&encoded[60..], &i32::MIN.to_le_bytes());
    assert!(
        from_le_bytes(&bytes[..15], DType::DECIMAL128, &[], &Device::Cpu)
            .await
            .is_err()
    );
    Ok(())
}
#[clumsy_compute_macros::test]
async fn byte_export_handles_offsets_strides_and_empty_shapes() -> Result<()> {
    let values = Tensor::from_vec((0u32..12).collect(), &[3, 4])?;
    let view = values.view(DynLayout::strided(&[2, 2], &[4, 1])?, 5)?;
    let expected: Vec<_> = [5u32, 6, 9, 10].into_iter().flat_map(u32::to_le_bytes).collect();
    assert_eq!(to_le_bytes(&view).await?, expected);
    let empty = from_le_bytes(&[], DType::F64, &[0, 7], &Device::Cpu).await?;
    assert!(to_le_bytes(&empty).await?.is_empty());
    Ok(())
}
/// On a card the value is longer than the staging one transfer registers, twice
/// over, and each view begins and ends inside it.
#[clumsy_compute_macros::test]
async fn bytes_of_a_long_value_and_of_views_inside_it_cross_a_device_whole() -> Result<()> {
    let device = Device::from_env()?;
    let bytes: Vec<_> = (0..(40usize << 20) + 4100).map(|i| (i % 251) as u8).collect();
    let value = from_le_bytes(&bytes, DType::U32, &[bytes.len() / 4], &device).await?;
    let mut room = to_le_bytes(&value).await?;
    assert!(room == bytes);
    // Each view is read into the room of the read before it, which is longer
    // than a view and held other bytes.
    for (start, count) in [(3, 5), (1, (33 << 20) / 4 + 1), ((8 << 20) / 4 - 1, (8 << 20) / 4 + 7)] {
        let view = value.view(DynLayout::contiguous(&[count])?, start)?;
        assert!(to_le_bytes(&view).await? == bytes[start * 4..(start + count) * 4]);
        room = read_le_bytes(&view, room).await?;
        assert!(room == bytes[start * 4..(start + count) * 4]);
    }
    assert!(read_le_bytes(&value, room).await? == bytes);
    assert!(
        read_le_bytes(&value, vec![1; 7]).await? == bytes,
        "a room that is too short grows"
    );
    let rows = value.view(DynLayout::strided(&[3, 2], &[5, 2])?, 7)?;
    let expected: Vec<_> = [7usize, 9, 12, 14, 17, 19]
        .into_iter()
        .flat_map(|at| bytes[at * 4..at * 4 + 4].to_vec())
        .collect();
    assert_eq!(to_le_bytes(&rows).await?, expected);
    assert_eq!(read_le_bytes(&rows, vec![9; 64]).await?, expected);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn logical_bytes_follow_the_tracked_view_without_exporting_its_graph() -> Result<()> {
    let bits = [0x8000_0000u32, 0x7fc0_0042];
    let view = Tensor::from_slice(&bits, &[2])?
        .reinterpret(DType::F32)?
        .with_grad()?
        .broadcast_as(&[2, 2])?;
    let bytes = to_le_bytes(&view).await?;
    assert_eq!(
        bytes,
        bits.repeat(2)
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>()
    );
    let imported = from_le_bytes(&bytes, DType::F32, &[2, 2], &Device::Cpu).await?;
    assert!(view.requires_grad());
    assert!(!imported.requires_grad());
    assert!(!imported.shares_storage(&view));
    assert!(
        clumsy_tensor::capture::with_capture(async {
            to_le_bytes(&imported).await?;
            Ok(imported.clone())
        })
        .await
        .is_err()
    );
    Ok(())
}
#[clumsy_compute_macros::test]
async fn malformed_extent_overflow_and_noncanonical_fp4_are_rejected() {
    assert!(from_le_bytes(&[0; 3], DType::U32, &[1], &Device::Cpu).await.is_err());
    assert!(
        from_le_bytes(&[], DType::F64, &[usize::MAX], &Device::Cpu)
            .await
            .is_err()
    );
    assert!(
        from_le_bytes(&[0xff], DType::F4E2M1FN, &[1], &Device::Cpu)
            .await
            .is_err()
    );
    assert!(TensorMut::from_storage(Storage::from_slice(&[0u32; 4]).unwrap(), &[3]).is_err());
}
#[clumsy_compute_macros::test]
async fn direct_fill_and_owned_mutable_adoption_do_not_copy_storage() -> Result<()> {
    let values = vec![3u64; 9].into_boxed_slice();
    let address = values.as_ptr();
    let mut value = TensorMut::from_storage(Storage::from_boxed_slice(values), &[3, 3])?;
    assert_eq!(value.as_slice::<u64>()?.as_ptr(), address);
    let alias = value.to_tensor();
    value.fill(7u64).await?;
    assert_eq!(alias.as_slice::<u64>()?, [7; 9]);
    let value = TensorMut::full(-0.0f64, &[17], &Device::Cpu).await?;
    assert!(
        value
            .as_slice::<f64>()?
            .iter()
            .all(|v| v.to_bits() == (-0f64).to_bits())
    );
    assert_eq!(value.storage().num_bytes(), 17 * 8);
    Ok(())
}
