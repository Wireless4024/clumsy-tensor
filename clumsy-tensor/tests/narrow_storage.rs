use clumsy_tensor::{
    BF16,
    DType,
    DynLayout,
    F4E2M1FN,
    F8E4M3FN,
    F8E5M2,
    F8E8M0FNU,
    F16,
    Scalar,
    Tensor,
    TensorElement,
    TensorError,
};

macro_rules! storage_codes {
    ($name:ident, $ty:ty, $bits:ty) => {
        #[test]
        fn $name() {
            let data: Box<[$ty]> = (0..=<$bits>::MAX).map(<$ty>::from_bits).collect();
            let address = data.as_ptr();
            let count = data.len();
            let tensor = Tensor::from_boxed_slice(data, &[count / 2, 2]).unwrap();
            assert_eq!(tensor.dtype(), <$ty as Scalar>::DTYPE);
            assert_eq!(tensor.storage().num_bytes(), count * size_of::<$ty>());
            assert_eq!(tensor.as_slice::<$ty>().unwrap().as_ptr(), address);
            for (code, value) in tensor.as_slice::<$ty>().unwrap().iter().enumerate() {
                assert_eq!(value.to_bits() as usize, code);
            }
            let transposed = tensor.permute(&[1, 0]).unwrap();
            drop(tensor);
            for index in 0..count {
                assert_eq!(
                    transposed.get::<$ty>(&[index % 2, index / 2]).unwrap().to_bits() as usize,
                    index
                );
            }
        }
    };
}
storage_codes!(f16_keeps_every_storage_bit, F16, u16);
storage_codes!(bf16_keeps_every_storage_bit, BF16, u16);
storage_codes!(e4m3fn_keeps_every_storage_bit, F8E4M3FN, u8);
storage_codes!(e5m2_keeps_every_storage_bit, F8E5M2, u8);
storage_codes!(e8m0_keeps_every_storage_bit, F8E8M0FNU, u8);

#[test]
fn fp4_is_one_byte_per_scalar_with_no_repacking() {
    for n in 0..=67 {
        let values: Box<[_]> = (0..n).map(|i| F4E2M1FN::from_bits(i as u8)).collect();
        let address = values.as_ptr();
        let tensor = Tensor::from_boxed_slice(values, &[n]).unwrap();
        assert_eq!(tensor.dtype(), DType::F4E2M1FN);
        assert_eq!(tensor.numel(), n);
        assert_eq!(tensor.storage().num_bytes(), n);
        assert_eq!(tensor.storage().len(), n);
        assert_eq!(tensor.as_slice::<F4E2M1FN>().unwrap().as_ptr(), address);
        for i in 0..n {
            assert_eq!(tensor.get::<F4E2M1FN>(&[i]).unwrap().to_bits(), i as u8 & 15);
        }
        assert!(tensor.get::<F4E2M1FN>(&[n]).is_err());
        if n >= 4 {
            let view = tensor.view(DynLayout::strided(&[2], &[2]).unwrap(), 1).unwrap();
            assert_eq!(view.get::<F4E2M1FN>(&[0]).unwrap().to_bits(), 1);
            assert_eq!(view.get::<F4E2M1FN>(&[1]).unwrap().to_bits(), 3);
        }
        let bytes = tensor.as_slice::<F4E2M1FN>().unwrap();
        assert_eq!(bytes.len(), n);
        assert!(bytes.iter().all(|x| x.to_bits() < 16));
    }
}

#[test]
fn equal_width_narrow_formats_are_never_interchangeable() {
    let tensor = Tensor::from_vec(vec![F8E4M3FN::ONE], &[]).unwrap();
    assert!(matches!(
        tensor
            .get::<F8E5M2>(&[])
            .unwrap_err()
            .downcast::<TensorError>()
            .unwrap(),
        TensorError::DType { .. }
    ));
    assert!(matches!(
        tensor.as_slice::<u8>().unwrap_err().downcast::<TensorError>().unwrap(),
        TensorError::DType { .. }
    ));
    let values: Box<[F4E2M1FN]> = Box::new([F4E2M1FN::NEG_ZERO; 3]);
    let t = Tensor::from_boxed_slice(values, &[3]).unwrap();
    assert_eq!(t.storage().num_bytes(), 3);
    assert_eq!(t.get::<F4E2M1FN>(&[2]).unwrap().to_bits(), 8);
    assert!(matches!(
        t.get::<u8>(&[0]).unwrap_err().downcast::<TensorError>().unwrap(),
        TensorError::DType { .. }
    ));
    assert_eq!(t.storage().alignment(), align_of::<F4E2M1FN>());
    fn supported<T: TensorElement>() {}
    supported::<F4E2M1FN>();
}
