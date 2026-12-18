use clumsy_compute::{
    Cast,
    ops::{
        Add,
        BinaryOp,
        BitAnd,
        BitOr,
        BitXor,
        Div,
        Mul,
        Shl,
        Shr,
        Sub,
    },
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::{
    BF16,
    Device,
    F8E4M3FN,
    F8E5M2,
    F16,
    Tensor,
    TensorError,
};

#[clumsy_compute_macros::test]
async fn u8_mask_composition_preserves_all_bits_on_device() -> clumsy_tensor::Result<()> {
    let d = Device::from_env()?;
    let a = Tensor::from_slice_on(&[0u8, 0x55, 0xaa, 0xff], &[2, 2], &d)
        .await?
        .permute(&[1, 0])?;
    let b = Tensor::from_slice_on(&[0xf0u8, 0x0f], &[2], &d).await?;
    assert_eq!(to_le_bytes(&a.bitand(&b).await?).await?, [0, 0x0a, 0x50, 0x0f]);
    assert_eq!(to_le_bytes(&a.bitor(&b).await?).await?, [0xf0, 0xaf, 0xf5, 0xff]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn ordered_mixed_add_rounds_once_for_dense_and_strided_inputs() -> clumsy_tensor::Result<()> {
    use clumsy_tensor::DType;
    let device = Device::from_env()?;
    let lhs = Tensor::from_slice_on(&[1., -1., 8., -2.].map(BF16::from_f32), &[2, 2], &device).await?;
    let rhs = Tensor::from_slice_on(&[0.00392f32, 1.001, -8.01, 0.0313], &[2, 2], &device).await?;
    for update in [&rhs, &rhs.permute(&[1, 0])?] {
        let expected = lhs
            .to_dtype(DType::F32)
            .await?
            .add(update)
            .await?
            .to_dtype(DType::BF16)
            .await?;
        let actual = lhs.add_same_shape(update).await?;
        assert_eq!(actual.dtype(), DType::BF16);
        assert_eq!(to_le_bytes(&actual).await?, to_le_bytes(&expected).await?);
        assert!(update.add(&lhs).await.is_err());
        assert!(lhs.mul(update).await.is_err());
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn every_named_method_uses_the_existing_scalar_policy_and_broadcasting() {
    macro_rules! check { ($ty:ty; $($method:ident => $op:ident),+) => {{
        let a: Vec<$ty> = [3u32,4,5,6,5,4].into_iter().map(|v|v.conv()).collect();
        let b: Vec<$ty> = [1u32,2,3].into_iter().map(|v|v.conv()).collect();
        let lhs = Tensor::from_vec(a.clone(), &[2,3]).unwrap();
        let rhs = Tensor::from_vec(b.clone(), &[3]).unwrap();
        $(let output = lhs.$method(&rhs).await.unwrap();
          let expected: Vec<$ty> = (0..6).map(|i|<$op>::default().scalar(a[i],b[i%3])).collect();
          assert_eq!(output.as_slice::<$ty>().unwrap(),expected);
          assert!(!output.shares_storage(&lhs));)+
        assert_eq!(lhs.as_slice::<$ty>().unwrap(),a);
    }}; }
    macro_rules! integer { ($($ty:ty),+) => {$(
        check!($ty; add=>Add,sub=>Sub,mul=>Mul,div=>Div,bitand=>BitAnd,bitor=>BitOr,bitxor=>BitXor,shl=>Shl,shr=>Shr);
    )+}; }
    integer!(u8, i8, u16, i16, u32, i32, u64, i64);
    check!(f32; add=>Add,sub=>Sub,mul=>Mul,div=>Div);
    check!(f64; add=>Add,sub=>Sub,mul=>Mul,div=>Div);
    check!(F16; add=>Add,sub=>Sub,mul=>Mul,div=>Div);
    check!(BF16; add=>Add,sub=>Sub,mul=>Mul,div=>Div);
    check!(F8E4M3FN; add=>Add,sub=>Sub,mul=>Mul,div=>Div);
    check!(F8E5M2; add=>Add,sub=>Sub,mul=>Mul,div=>Div);
}

#[clumsy_compute_macros::test]
async fn named_methods_preserve_noncommutative_order_on_strided_views() {
    let a = Tensor::from_vec(vec![10i32, 20, 30, 40, 50, 60], &[2, 3])
        .unwrap()
        .permute(&[1, 0])
        .unwrap();
    let b = Tensor::from_vec(vec![2i32, 5], &[2]).unwrap();
    assert_eq!(
        a.sub(&b).await.unwrap().as_slice::<i32>().unwrap(),
        [8, 35, 18, 45, 28, 55]
    );
    assert_eq!(
        a.div(&b).await.unwrap().as_slice::<i32>().unwrap(),
        [5, 8, 10, 10, 15, 12]
    );
    let f = Tensor::from_vec(vec![1f32], &[]).unwrap();
    let error = f.bitxor(&f).await.unwrap_err();
    assert!(matches!(
        error.downcast_ref::<TensorError>(),
        Some(TensorError::UnsupportedOperation {
            operation: "bitxor",
            ..
        })
    ));
    assert_eq!(error.to_string(), "bitxor");
}

#[clumsy_compute_macros::test]
async fn same_shape_methods_reject_broadcasting_but_accept_different_strides() {
    let lhs = Tensor::from_slice(&[2f32, 4., 6., 8., 10., 12.], &[2, 3]).unwrap();
    let rhs = Tensor::from_slice(&[1f32, 4., 2., 5., 3., 6.], &[3, 2])
        .unwrap()
        .permute(&[1, 0])
        .unwrap();
    assert_eq!(
        lhs.add_same_shape(&rhs).await.unwrap().as_slice::<f32>().unwrap(),
        [3., 6., 9., 12., 15., 18.]
    );
    assert_eq!(
        lhs.sub_same_shape(&rhs).await.unwrap().as_slice::<f32>().unwrap(),
        [1., 2., 3., 4., 5., 6.]
    );
    assert_eq!(
        lhs.mul_same_shape(&rhs).await.unwrap().as_slice::<f32>().unwrap(),
        [2., 8., 18., 32., 50., 72.]
    );
    assert_eq!(
        lhs.div_same_shape(&rhs).await.unwrap().as_slice::<f32>().unwrap(),
        [2.; 6]
    );
    for dims in [&[3][..], &[1, 3], &[3, 2], &[1, 2, 3]] {
        let rhs = Tensor::from_vec(vec![1f32; dims.iter().product()], dims).unwrap();
        for result in [
            lhs.add_same_shape(&rhs).await,
            lhs.sub_same_shape(&rhs).await,
            lhs.mul_same_shape(&rhs).await,
            lhs.div_same_shape(&rhs).await,
        ] {
            assert_eq!(
                result.unwrap_err().downcast_ref::<TensorError>(),
                Some(&TensorError::ShapeMismatch)
            );
        }
    }
    let vector = Tensor::from_slice(&[1f32; 3], &[3]).unwrap();
    assert!(
        lhs.add(&vector).await.is_ok(),
        "ordinary arithmetic must keep broadcasting"
    );
    let scalar = Tensor::from_slice(&[2f32], &[]).unwrap();
    assert!(scalar.add_same_shape(&scalar).await.is_ok());
    assert!(scalar.add_same_shape(&scalar.reshape(&[1]).unwrap()).await.is_err());
    let empty = Tensor::from_slice::<f32>(&[], &[0, 3]).unwrap();
    assert_eq!(empty.add_same_shape(&empty).await.unwrap().numel(), 0);
    let wrong_dtype = Tensor::from_slice(&[1f64; 6], &[2, 3]).unwrap();
    assert!(matches!(
        lhs.add_same_shape(&wrong_dtype)
            .await
            .unwrap_err()
            .downcast_ref::<TensorError>(),
        Some(TensorError::DType { .. })
    ));
}

#[clumsy_compute_macros::test]
async fn same_shape_wrappers_keep_the_existing_gradient_graph() {
    let x = Tensor::from_slice(&[2f32, 3.], &[2]).unwrap().with_grad().unwrap();
    let y = x.mul_same_shape(&x).await.unwrap().add_same_shape(&x).await.unwrap();
    assert_eq!(
        backward(&y, None, BackwardMode::Detached)
            .await
            .unwrap()
            .get(&x)
            .unwrap()
            .unwrap()
            .as_slice::<f32>()
            .unwrap(),
        [5., 7.]
    );
}
