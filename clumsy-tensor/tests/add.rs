use clumsy_tensor::{
    DType,
    DynLayout,
    LayoutError,
    Storage,
    Tensor,
    TensorError,
};

fn same(got: f32, want: f32) {
    assert!(
        got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan(),
        "{got:?} != {want:?}"
    );
}
#[clumsy_compute_macros::test]
async fn flat_lengths_offsets_tails_and_aliases() {
    for len in (0..130).chain([255, 256, 257, 1025]) {
        let values: Vec<f32> = (0..len + 12).map(|i| i as f32 * 0.25 - 17.0).collect();
        let base = Tensor::from_vec(values.clone(), &[len + 12]).unwrap();
        for start in 0..8 {
            let a = base.view(DynLayout::contiguous(&[len]).unwrap(), start).unwrap();
            let b = base.view(DynLayout::contiguous(&[len]).unwrap(), start + 1).unwrap();
            let out = a.add(&b).await.unwrap();
            assert_eq!(out.dtype(), DType::F32);
            assert_eq!(out.start_offset(), 0);
            assert!(!out.shares_storage(&a));
            assert_eq!(out.storage().len(), len);
            for (i, &v) in out.as_slice::<f32>().unwrap().iter().enumerate() {
                same(v, values[start + i] + values[start + 1 + i]);
            }
        }
        assert_eq!(base.as_slice::<f32>().unwrap(), &values);
        let out = base.add(&base).await.unwrap();
        for (got, &v) in out.as_slice::<f32>().unwrap().iter().zip(&values) {
            same(*got, v + v);
        }
    }
}
#[clumsy_compute_macros::test]
async fn broadcasting_transpose_pitch_and_scalar() {
    let a = Tensor::from_vec(vec![1.0f32, 2., 3., 4., 5., 6.], &[2, 3]).unwrap();
    let row = Tensor::from_vec(vec![10.0f32, 20., 30.], &[3]).unwrap();
    assert_eq!(
        a.add(&row).await.unwrap().as_slice::<f32>().unwrap(),
        &[11., 22., 33., 14., 25., 36.]
    );
    let transposed = a.permute(&[1, 0]).unwrap();
    let b = Tensor::from_vec(vec![10.0f32, 20.], &[1, 2]).unwrap();
    assert_eq!(
        transposed.add(&b).await.unwrap().as_slice::<f32>().unwrap(),
        &[11., 24., 12., 25., 13., 26.]
    );
    let scalar = Tensor::from_vec(vec![3.0f32], &[]).unwrap();
    assert_eq!(scalar.add(&scalar).await.unwrap().as_slice::<f32>().unwrap(), &[6.]);
    assert_eq!(
        scalar.add(&a).await.unwrap().as_slice::<f32>().unwrap(),
        &[4., 5., 6., 7., 8., 9.]
    );
    let data: Vec<f32> = (0..20).map(|i| i as f32).collect();
    let pitched = Tensor::from_storage(
        Storage::from_boxed_slice::<f32>(data.into_boxed_slice()),
        DynLayout::strided(&[2, 3], &[8, 2]).unwrap(),
        3,
    )
    .unwrap();
    assert_eq!(
        pitched.add(&row).await.unwrap().as_slice::<f32>().unwrap(),
        &[13., 25., 37., 21., 33., 45.]
    );
}
#[clumsy_compute_macros::test]
async fn high_rank_metadata_has_no_semantic_rank_limit() {
    let mut dims = vec![1; 129];
    dims[0] = 2;
    dims[128] = 3;
    let values = vec![1.0f32, 2., 3., 4., 5., 6.];
    let a = Tensor::from_vec(values, &dims).unwrap();
    let b = Tensor::from_vec(vec![10.0f32, 20., 30.], &[3]).unwrap();
    let result = a.add(&b).await.unwrap();
    assert_eq!(result.layout().rank(), 129);
    assert_eq!(result.as_slice::<f32>().unwrap(), &[11., 22., 33., 14., 25., 36.]);
}
#[clumsy_compute_macros::test]
async fn empty_broadcast_is_not_max_of_extents() {
    let empty = Tensor::from_vec(Vec::<f32>::new(), &[0, 3]).unwrap();
    let row = Tensor::from_vec(vec![1.0f32, 2., 3.], &[1, 3]).unwrap();
    let output = empty.add(&row).await.unwrap();
    assert!(output.is_empty());
    assert_eq!(output.layout().dims().collect::<Vec<_>>(), [0, 3]);
    assert!(row.add(&empty).await.unwrap().is_empty());
    let bad = Tensor::from_vec(vec![1.0f32; 6], &[2, 3]).unwrap();
    assert!(matches!(
        empty.add(&bad).await.unwrap_err().downcast::<TensorError>().unwrap(),
        TensorError::Broadcast {
            axis: 0,
            lhs: 0,
            rhs: 2
        }
    ));
}
#[clumsy_compute_macros::test]
async fn invalid_shapes_and_unsupported_types_are_explicit() {
    let a = Tensor::from_vec(vec![1.0f32; 6], &[2, 3]).unwrap();
    let bad = Tensor::from_vec(vec![1.0f32; 4], &[4]).unwrap();
    assert!(matches!(
        a.add(&bad).await.unwrap_err().downcast::<TensorError>().unwrap(),
        TensorError::Broadcast { .. }
    ));
    let u = Tensor::from_vec(vec![1u32; 6], &[2, 3]).unwrap();
    assert!(matches!(
        a.add(&u).await.unwrap_err().downcast::<TensorError>().unwrap(),
        TensorError::DType { .. }
    ));
    assert_eq!(u.add(&u).await.unwrap().as_slice::<u32>().unwrap(), &[2; 6]);
    let scale = Tensor::from_vec(vec![clumsy_tensor::F8E8M0FNU::from_bits(127)], &[1]).unwrap();
    assert!(matches!(
        scale.add(&scale).await.unwrap_err().downcast::<TensorError>().unwrap(),
        TensorError::UnsupportedOperation { operation: "add", .. }
    ));
    let enormous = DynLayout::strided(&[isize::MAX as usize / 4 + 1], &[0]).unwrap();
    let one = Tensor::from_storage(Storage::from_boxed_slice::<f32>(Box::new([1.0f32])), enormous, 0).unwrap();
    assert!(matches!(
        one.add(&one).await.unwrap_err().downcast::<TensorError>().unwrap(),
        TensorError::Layout(LayoutError::ArithmeticOverflow)
    ));
}
#[clumsy_compute_macros::test]
async fn exceptional_values_keep_f32_add_rules() {
    let values = [
        0u32, 0x80000000, 1, 0x80000001, 0x007fffff, 0x00800000, 0x3f800000, 0xbf800000, 0x7f7fffff, 0xff7fffff,
        0x7f800000, 0xff800000, 0x7fc00001, 0x7f800001,
    ];
    let a = Tensor::from_vec(values.map(f32::from_bits).to_vec(), &[values.len(), 1]).unwrap();
    let b = Tensor::from_vec(values.map(f32::from_bits).to_vec(), &[values.len()]).unwrap();
    let output = a.add(&b).await.unwrap();
    for (i, &x) in values.iter().enumerate() {
        for (j, &y) in values.iter().enumerate() {
            same(
                output.as_slice::<f32>().unwrap()[i * values.len() + j],
                f32::from_bits(x) + f32::from_bits(y),
            );
        }
    }
}
