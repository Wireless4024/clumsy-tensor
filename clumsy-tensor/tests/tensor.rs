use clumsy_compute::BigDecimal;
use clumsy_tensor::bytes::{
    from_le_bytes,
    to_le_bytes,
};
use clumsy_tensor::operation::creation;
use clumsy_tensor::{
    DType,
    DynLayout,
    Storage,
    Tensor,
    TensorElement,
    TensorError,
};
use core::num::NonZeroU32;

#[test]
fn parse_uses_the_destination_scalar_and_preserves_order_on_reshape() {
    fn check<T: TensorElement + std::str::FromStr + PartialEq + std::fmt::Debug>(input: [&str; 4])
    where
        T::Err: std::fmt::Debug,
    {
        let expected = input.map(|text| text.parse::<T>().unwrap());
        let flat = Tensor::parse(input, T::DTYPE).unwrap();
        let matrix = flat.reshape([2, 2]).unwrap();
        assert_eq!(flat.shape(), [4]);
        assert_eq!(matrix.shape(), [2, 2]);
        assert!(flat.shares_storage(&matrix));
        for tensor in [&flat, &matrix] {
            assert_eq!(tensor.dtype(), T::DTYPE);
            assert_eq!(tensor.as_slice::<T>().unwrap(), expected);
        }
    }

    let whole = ["1", "2", "3", "4"];
    check::<u8>(whole);
    check::<i8>(whole);
    check::<u16>(whole);
    check::<i16>(whole);
    check::<u32>(whole);
    check::<i32>(whole);
    check::<u64>(["0", "1", "9007199254740993", "18446744073709551615"]);
    check::<i64>(whole);
    check::<f64>(whole);
    for input in [whole, ["0.1", "0.2", "0.3", "0.4"]] {
        check::<f32>(input);
        check::<BigDecimal<3>>(input);
        check::<BigDecimal<15>>(input);
    }
}

#[test]
fn parse_keeps_digits_that_an_f64_intermediate_would_lose() -> clumsy_tensor::Result<()> {
    let pair = ["1", "1.00000000000000000001"];
    assert_eq!(pair[1].parse::<f64>()?, 1.0);
    let short = Tensor::parse(pair.as_slice(), DType::DECIMAL128)?;
    let wide = Tensor::parse(Vec::from(pair.map(str::to_owned)), DType::DECIMAL512)?;
    let short = short.as_slice::<BigDecimal<3>>()?;
    let wide = wide.as_slice::<BigDecimal<15>>()?;
    assert_ne!(short[0], short[1]);
    assert_ne!(wide[0], wide[1]);
    assert_eq!(short[1], pair[1].parse()?);
    assert_eq!(wide[1], pair[1].parse()?);

    // Just above the F32 midpoint; parsing as F64 first would tie and round down.
    let above = "1.00000005960464477539062501";
    assert_eq!(Tensor::parse([above], DType::F32)?.get::<f32>(&[0])?, 1.0f32.next_up());
    Ok(())
}

#[test]
fn parse_reports_the_first_invalid_element_or_unsupported_dtype() {
    for (dtype, invalid) in [
        (DType::U8, "0.1"),
        (DType::U8, "-1"),
        (DType::U8, "256"),
        (DType::F32, " 1"),
        (DType::DECIMAL128, "39614081257132168796771975168"),
        (DType::DECIMAL512, "1e2"),
    ] {
        let error = Tensor::parse(["1", invalid, "bad"], dtype).unwrap_err();
        assert_eq!(
            error.downcast_ref::<TensorError>(),
            Some(&TensorError::Parse { index: 1, dtype })
        );
    }
    let empty: [&str; 0] = [];
    assert_eq!(Tensor::parse(empty, DType::F64).unwrap().shape(), [0]);
    let error = Tensor::parse(empty, DType::C64).unwrap_err();
    assert!(matches!(
        error.downcast_ref::<TensorError>(),
        Some(TensorError::UnsupportedOperation {
            operation: "parse",
            dtype: DType::C64
        })
    ));
}

fn storage_roundtrip<T: TensorElement + PartialEq + std::fmt::Debug>(values: Vec<T>) {
    let values = values.into_boxed_slice();
    let pointer = values.as_ptr();
    let expected = values.clone();
    let t = Tensor::from_boxed_slice(values, &[2, 2]).unwrap();
    assert_eq!(t.dtype(), T::DTYPE);
    assert_eq!(t.as_slice::<T>().unwrap().as_ptr(), pointer);
    assert_eq!(t.as_slice::<T>().unwrap(), expected.as_ref());
    let alias = t.clone();
    let transpose = t.permute(&[1, 0]).unwrap();
    assert!(alias.shares_storage(&transpose));
    drop(t);
    assert_eq!(transpose.get::<T>(&[0, 1]).unwrap(), expected[2]);
}

#[clumsy_compute_macros::test]
async fn array_backed_scalars_keep_components_and_use_only_supported_conversions() {
    use clumsy_compute::{
        BigInteger,
        FloatExpansion32,
        FloatExpansion64,
        Scalar,
        UBigInteger,
    };
    let integers = vec![
        BigInteger { limbs: [u32::MAX; 3] },
        BigInteger { limbs: [0, 0, 1 << 31] },
    ]
    .into_boxed_slice();
    let pointer = integers.as_ptr();
    let tensor = Tensor::from_boxed_slice(integers, &[2]).unwrap();
    assert_eq!(tensor.dtype(), BigInteger::<3>::DTYPE);
    assert_eq!(tensor.storage().num_bytes(), 24);
    assert_eq!(tensor.as_slice::<BigInteger<3>>().unwrap().as_ptr(), pointer);
    assert_eq!(tensor.as_slice::<BigInteger<3>>().unwrap()[0].limbs, [u32::MAX; 3]);
    assert_eq!(tensor.as_slice::<BigInteger<3>>().unwrap()[1].limbs, [0, 0, 1 << 31]);
    assert!(tensor.as_slice::<u32>().is_err());
    assert!(tensor.to_dtype(DType::U32).await.is_err());
    assert!(to_le_bytes(&tensor).await.is_err());
    let integers = [0, 1, 1 << 31, u32::MAX]
        .map(|v| UBigInteger { limbs: [v, 2, 3] })
        .to_vec()
        .into_boxed_slice();
    let pointer = integers.as_ptr();
    let tensor = Tensor::from_boxed_slice(integers, &[2, 2]).unwrap();
    assert_eq!(tensor.dtype(), UBigInteger::<3>::DTYPE);
    assert_eq!(tensor.storage().num_bytes(), 48);
    assert_eq!(tensor.as_slice::<UBigInteger<3>>().unwrap().as_ptr(), pointer);
    assert_eq!(tensor.as_slice::<UBigInteger<3>>().unwrap()[3].limbs, [u32::MAX, 2, 3]);
    let transpose = tensor.permute(&[1, 0]).unwrap();
    assert!(tensor.shares_storage(&transpose));
    assert_eq!(transpose.get::<UBigInteger<3>>(&[0, 1]).unwrap().limbs, [1 << 31, 2, 3]);
    assert!(tensor.as_slice::<BigInteger<3>>().is_err());
    assert!(tensor.as_slice::<u32>().is_err());
    assert!(tensor.to_dtype(DType::U32).await.is_err());
    assert!(to_le_bytes(&tensor).await.is_err());
    let bits = [0x7ff8_0000_0000_0042, (-0.0f64).to_bits(), 1.0f64.to_bits(), 0];
    let expansion = FloatExpansion64 {
        limbs: bits.map(f64::from_bits),
    };
    let tensor = Tensor::from_slice(&[expansion], &[1]).unwrap();
    assert_eq!(tensor.dtype(), FloatExpansion64::<4>::DTYPE);
    assert_eq!(tensor.storage().num_bytes(), 32);
    assert_eq!(
        tensor.as_slice::<FloatExpansion64<4>>().unwrap()[0]
            .limbs
            .map(f64::to_bits),
        bits
    );
    assert!(tensor.to_dtype(DType::F64).await.unwrap().as_slice::<f64>().unwrap()[0].is_nan());
    assert_eq!(
        to_le_bytes(&tensor).await.unwrap(),
        bits.into_iter().flat_map(u64::to_le_bytes).collect::<Vec<_>>()
    );
    let bits = [0x7fc0_0042, (-0.0f32).to_bits(), 1.0f32.to_bits()];
    let expansion = FloatExpansion32 {
        limbs: bits.map(f32::from_bits),
    };
    let tensor = Tensor::from_slice(&[expansion], &[1]).unwrap();
    assert_eq!(tensor.dtype(), FloatExpansion32::<3>::DTYPE);
    assert_eq!(tensor.storage().num_bytes(), 12);
    assert_eq!(
        tensor.as_slice::<FloatExpansion32<3>>().unwrap()[0]
            .limbs
            .map(f32::to_bits),
        bits
    );
    assert!(tensor.as_slice::<FloatExpansion64<3>>().is_err());
    assert!(tensor.to_dtype(DType::F32).await.is_err());
    assert_eq!(
        to_le_bytes(&tensor).await.unwrap(),
        bits.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>()
    );
}

#[clumsy_compute_macros::test]
async fn decimals_preserve_coefficient_and_i32_scale_in_typed_storage() {
    use clumsy_compute::BigInteger;
    type Decimal = BigDecimal<2>;
    let values = vec![
        Decimal::from_parts(BigInteger::from(120u8), 2),
        Decimal::NEG_ONE,
        Decimal::from_parts(BigInteger::ZERO, i32::MIN),
        Decimal::from_parts(BigInteger::MIN, i32::MAX),
    ];
    storage_roundtrip(values.clone());
    let tensor = Tensor::from_slice(&values, &[2, 2]).unwrap();
    assert_eq!(
        tensor.dtype(),
        DType::BigDecimal {
            limbs: NonZeroU32::new(2).unwrap()
        }
    );
    assert_eq!(tensor.storage().num_bytes(), 48);
    for (stored, value) in tensor.as_slice::<Decimal>().unwrap().iter().zip(&values) {
        assert_eq!(stored.coefficient().limbs, value.coefficient().limbs);
        assert_eq!(stored.scale(), value.scale());
    }
    assert!(tensor.as_slice::<BigInteger<3>>().is_err());
    assert!(
        tensor
            .to_dtype(DType::BigInteger {
                limbs: NonZeroU32::new(3).unwrap()
            })
            .await
            .is_err()
    );
    let bytes = to_le_bytes(&tensor).await.unwrap();
    let restored = from_le_bytes(&bytes, tensor.dtype(), &[2, 2], &clumsy_tensor::Device::Cpu)
        .await
        .unwrap();
    for (stored, value) in restored.as_slice::<Decimal>().unwrap().iter().zip(&values) {
        assert_eq!(stored.coefficient().limbs, value.coefficient().limbs);
        assert_eq!(stored.scale(), value.scale());
    }
}

#[test]
fn all_bootstrap_storage_types_move_without_numerical_copies() {
    storage_roundtrip(vec![0u8, 1, 128, 255]);
    storage_roundtrip(vec![0i8, 1, -128, 127]);
    storage_roundtrip(vec![0u16, 1, 32768, 65535]);
    storage_roundtrip(vec![0i16, 1, -32768, 32767]);
    storage_roundtrip(vec![0u32, 1, 1 << 31, u32::MAX]);
    storage_roundtrip(vec![0i32, 1, i32::MIN, i32::MAX]);
    storage_roundtrip(vec![0u64, 1, 1 << 63, u64::MAX]);
    storage_roundtrip(vec![0i64, 1, i64::MIN, i64::MAX]);
    storage_roundtrip(vec![0.0f32, -0.0, 1.25, f32::INFINITY]);
    storage_roundtrip(vec![0.0f64, -0.0, 1.25, f64::INFINITY]);
}

#[test]
fn pitches_offsets_broadcasts_and_guard_regions_remain_correct() {
    let values: Vec<i32> = (0..20).collect();
    let t = Tensor::from_storage(
        Storage::from_boxed_slice(values.into_boxed_slice()),
        DynLayout::strided(&[2, 3], &[5, 1]).unwrap(),
        2,
    )
    .unwrap();
    assert_eq!(t.get::<i32>(&[1, 2]).unwrap(), 9);
    assert_eq!(
        t.as_slice::<i32>().unwrap_err().downcast::<TensorError>().unwrap(),
        TensorError::NonContiguous
    );
    let flat = t.view(DynLayout::contiguous(&[3]).unwrap(), 7).unwrap();
    assert_eq!(flat.as_slice::<i32>().unwrap(), [7, 8, 9]);
    let broadcast = t.view(DynLayout::strided(&[100, 2], &[0, 1]).unwrap(), 18).unwrap();
    assert_eq!(broadcast.get::<i32>(&[99, 1]).unwrap(), 19);
    assert!(t.view(DynLayout::contiguous(&[2]).unwrap(), 19).is_err());
    assert!(t.view(DynLayout::contiguous(&[]).unwrap(), usize::MAX).is_err());
}

#[clumsy_compute_macros::test]
async fn broadcast_is_a_checked_view_without_an_autograd_requirement() {
    let owner = Tensor::from_vec((0u32..16).collect(), &[16]).unwrap();
    let source = owner.view(DynLayout::strided(&[1, 3], &[9, 2]).unwrap(), 3).unwrap();
    let expanded = source.broadcast_as(&[2, 4, 3]).unwrap();
    assert!(expanded.shares_storage(&source));
    assert_eq!(expanded.start_offset(), 3);
    assert_eq!(expanded.layout().strides().collect::<Vec<_>>(), [0, 0, 2]);
    assert_eq!(expanded.get::<u32>(&[1, 3, 2]).unwrap(), 7);
    assert_eq!(
        expanded.copy().await.unwrap().as_slice::<u32>().unwrap(),
        [3, 5, 7].repeat(8)
    );
    assert!(!expanded.requires_grad());
    for shape in [&[3][..], &[2, 4][..]] {
        assert_eq!(
            source.broadcast_as(shape).unwrap_err().downcast_ref::<TensorError>(),
            Some(&TensorError::ShapeMismatch)
        );
    }
    let scalar = Tensor::from_slice(&[13u16], &[]).unwrap();
    assert_eq!(scalar.broadcast_as(&[2, 3]).unwrap().get::<u16>(&[1, 2]).unwrap(), 13);
    assert!(scalar.broadcast_as(&[2, 0, 3]).unwrap().is_empty());
    let empty = Tensor::from_slice::<u32>(&[], &[0, 3]).unwrap();
    assert!(empty.broadcast_as(&[2, 0, 3]).unwrap().copy().await.unwrap().is_empty());
    assert!(empty.broadcast_as(&[2, 1, 3]).is_err());
}

#[test]
fn empty_scalar_dtypes_reshape_and_bit_storage() {
    assert!(
        Tensor::from_vec(Vec::<f32>::new(), &[0, usize::MAX])
            .unwrap()
            .is_empty()
    );
    assert!(Tensor::from_vec(Vec::<f32>::new(), &[]).is_err());
    let scalar = Tensor::from_vec(vec![7u32], &[]).unwrap();
    assert_eq!(scalar.get::<u32>(&[]).unwrap(), 7);
    assert_eq!(
        scalar.as_slice::<f32>().unwrap_err().downcast::<TensorError>().unwrap(),
        TensorError::DType {
            expected: DType::F32,
            actual: DType::U32
        }
    );
    let empty = scalar.view(DynLayout::contiguous(&[0]).unwrap(), 1).unwrap();
    assert!(empty.as_slice::<u32>().unwrap().is_empty());
    assert!(scalar.reshape(&[2]).is_err());
    let bits = [0x7fc12345, 0x80000000, 0x7f800000, 1];
    let t = Tensor::from_vec(bits.map(f32::from_bits).to_vec(), &[2, 2]).unwrap();
    assert_eq!(
        t.reshape(&[4])
            .unwrap()
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        bits
    );
}

#[clumsy_compute_macros::test]
async fn ones_like_is_an_independent_scalar_view_without_an_autograd_requirement() {
    let source = Tensor::from_slice(&[f32::NAN, f32::INFINITY, -0., -3.], &[2, 2]).unwrap();
    let source = source.with_grad().unwrap();
    let ones = creation::ones_like(&source).await.unwrap();
    assert!(!ones.shares_storage(&source));
    assert!(!ones.requires_grad());
    assert_eq!(ones.storage().len(), 1);
    assert_eq!(ones.layout().strides().collect::<Vec<_>>(), [0, 0]);
    assert_eq!(ones.copy().await.unwrap().as_slice::<f32>().unwrap(), [1.; 4]);
    let zero = creation::full_like(&source, 0.).await.unwrap();
    assert!(!zero.requires_grad());
    assert_eq!(zero.storage().len(), 1);
    assert_eq!(zero.copy().await.unwrap().as_slice::<f32>().unwrap(), [0.; 4]);
    let empty = creation::ones_like(&Tensor::from_slice::<f64>(&[], &[2, 0, 3]).unwrap())
        .await
        .unwrap();
    assert!(empty.is_empty());
    assert_eq!(empty.dtype(), DType::F64);
    assert_eq!(empty.storage().len(), 1);
    let short = Tensor::from_slice(&[BigDecimal::<3>::ZERO; 2], &[2]).unwrap();
    let wide = Tensor::from_slice(&[BigDecimal::<15>::ZERO; 2], &[2]).unwrap();
    let one = creation::ones_like(&short).await.unwrap();
    assert_eq!(one.get::<BigDecimal<3>>(&[1]).unwrap(), BigDecimal::<3>::ONE);
    let one = creation::ones_like(&wide).await.unwrap();
    assert_eq!(one.get::<BigDecimal<15>>(&[1]).unwrap(), BigDecimal::<15>::ONE);
    assert!(matches!(
        creation::ones_like(&Tensor::from_slice(&[1u32], &[]).unwrap())
            .await
            .unwrap_err()
            .downcast_ref::<TensorError>(),
        Some(TensorError::UnsupportedOperation { dtype: DType::U32, .. })
    ));
}

#[test]
fn erased_storage_owns_boxed_data_without_an_extra_allocation_layer() {
    let values: Box<[u16]> = Box::new([10, 20, 30, 40, 50, 60]);
    let pointer = values.as_ptr();
    let storage = Storage::from_boxed_slice(values);
    assert_eq!(storage.dtype(), DType::U16);
    assert_eq!(storage.len(), 6);
    assert!(!storage.is_empty());
    let t = Tensor::from_storage(storage, DynLayout::contiguous(&[2, 2]).unwrap(), 1).unwrap();
    assert_eq!(t.storage().alignment(), align_of::<u16>());
    assert_eq!(t.as_slice::<u16>().unwrap().as_ptr(), pointer.wrapping_add(1));
    assert_eq!(t.as_slice::<u16>().unwrap(), [20, 30, 40, 50]);
    let view = t.permute(&[1, 0]).unwrap();
    assert!(t.shares_storage(&view));
    drop(t);
    assert_eq!(view.get::<u16>(&[0, 1]).unwrap(), 40);

    let empty_storage = Storage::from_boxed_slice::<u8>(Box::new([]));
    assert!(empty_storage.is_empty());
    let empty = Tensor::from_storage(empty_storage, DynLayout::contiguous(&[0]).unwrap(), 0).unwrap();
    assert!(empty.as_slice::<u8>().unwrap().is_empty());
    assert!(matches!(
        Tensor::from_storage(
            Storage::from_boxed_slice::<u8>(Box::new([1])),
            DynLayout::contiguous(&[1]).unwrap(),
            1
        )
        .unwrap_err()
        .downcast::<TensorError>()
        .unwrap(),
        TensorError::StorageBounds
    ));
}

#[test]
fn vec_conversion_handles_exact_and_spare_capacity() {
    let exact = Box::<[u32]>::from([2, 3, 5, 7]).into_vec();
    assert_eq!(exact.capacity(), exact.len());
    let pointer = exact.as_ptr();
    let tensor = Tensor::from_vec(exact, &[4]).unwrap();
    assert_eq!(tensor.as_slice::<u32>().unwrap().as_ptr(), pointer);

    let mut spare = Vec::with_capacity(128);
    spare.extend_from_slice(&[11u32, 13, 17]);
    assert!(spare.capacity() > spare.len());
    let old_address = spare.as_ptr().addr();
    let tensor = Tensor::from_vec(spare, &[3]).unwrap();
    assert_eq!(tensor.as_slice::<u32>().unwrap(), [11, 13, 17]);
    assert_ne!(tensor.as_slice::<u32>().unwrap().as_ptr().addr(), old_address);
    assert_eq!(tensor.storage().len(), 3);
    assert_eq!(tensor.storage().num_bytes(), 12);
    assert_eq!(tensor.storage().alignment(), 64);

    assert!(matches!(
        Tensor::from_boxed_slice(Box::<[u8]>::from([1, 2]), &[3])
            .unwrap_err()
            .downcast::<TensorError>()
            .unwrap(),
        TensorError::ElementCount { expected: 3, actual: 2 }
    ));
    let empty = Tensor::from_boxed_slice(Box::<[u8]>::default(), &[0]).unwrap();
    assert!(empty.is_empty());
    assert_eq!(
        Tensor::from_boxed_slice(Box::<[u8]>::from([9]), &[])
            .unwrap()
            .get::<u8>(&[])
            .unwrap(),
        9
    );
}
