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
        let tensor = Tensor::from_le_bytes(&bytes, dtype, &[2, 3], &Device::Cpu).await;
        if matches!(dtype, DType::BigInteger { .. } | DType::UBigInteger { .. }) {
            assert!(tensor.is_err());
            continue;
        }
        let tensor = tensor?;
        assert_eq!(tensor.dtype(), dtype);
        assert_eq!(tensor.to_le_bytes().await?, bytes);
        assert_eq!(tensor.storage().num_bytes(), bytes.len());
    }
    let bits = 0x7ff8_0000_0000_0042u64;
    let tensor = Tensor::from_le_bytes(&bits.to_le_bytes(), DType::F64, &[], &Device::Cpu).await?;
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
    let value = Tensor::from_le_bytes(&bytes, DType::DECIMAL128, &[], &Device::Cpu).await?;
    assert_eq!(
        value.as_slice::<BigDecimal<3>>()?[0],
        BigDecimal::from_parts(BigInteger::from(-123i32), -2)
    );
    assert_eq!(value.to_le_bytes().await?, bytes);
    let scaled_zero = BigDecimal::<15>::from_parts(BigInteger::ZERO, i32::MIN);
    let zero = Tensor::from_slice(&[scaled_zero], &[1])?;
    let encoded = zero.to_le_bytes().await?;
    assert_eq!(&encoded[..60], &[0; 60]);
    assert_eq!(&encoded[60..], &i32::MIN.to_le_bytes());
    assert!(
        Tensor::from_le_bytes(&bytes[..15], DType::DECIMAL128, &[], &Device::Cpu)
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
    assert_eq!(view.to_le_bytes().await?, expected);
    let empty = Tensor::from_le_bytes(&[], DType::F64, &[0, 7], &Device::Cpu).await?;
    assert!(empty.to_le_bytes().await?.is_empty());
    Ok(())
}
#[clumsy_compute_macros::test]
async fn malformed_extent_overflow_and_noncanonical_fp4_are_rejected() {
    assert!(
        Tensor::from_le_bytes(&[0; 3], DType::U32, &[1], &Device::Cpu)
            .await
            .is_err()
    );
    assert!(
        Tensor::from_le_bytes(&[], DType::F64, &[usize::MAX], &Device::Cpu)
            .await
            .is_err()
    );
    assert!(
        Tensor::from_le_bytes(&[0xff], DType::F4E2M1FN, &[1], &Device::Cpu)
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
