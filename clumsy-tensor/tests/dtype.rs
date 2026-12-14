use clumsy_compute::{
    DType,
    Scalar,
};
use clumsy_tensor::{
    Tensor,
    TensorElement,
};

fn round_trip<T: TensorElement + PartialEq + std::fmt::Debug>(values: Box<[T]>) {
    let pointer = values.as_ptr();
    let length = values.len();
    let expected = values.to_vec();
    let tensor = Tensor::from_boxed_slice(values, &[length]).unwrap();
    let common_tag: DType = <T as Scalar>::DTYPE;
    let core_tag: clumsy_tensor::DType = common_tag;
    assert_eq!(tensor.dtype(), core_tag);
    assert_eq!(tensor.as_slice::<T>().unwrap().as_ptr(), pointer);
    assert_eq!(tensor.as_slice::<T>().unwrap(), expected);
    let storage = tensor.storage();
    assert_eq!(storage.dtype(), common_tag);
    assert_eq!(storage.len(), length);
}

#[test]
fn boxed_storage_and_tensor_use_common_datatype_identity() {
    round_trip::<u8>(Box::new([0, u8::MAX]));
    round_trip::<i8>(Box::new([i8::MIN, i8::MAX]));
    round_trip::<u16>(Box::new([0, u16::MAX]));
    round_trip::<i16>(Box::new([i16::MIN, i16::MAX]));
    round_trip::<u32>(Box::new([0, u32::MAX]));
    round_trip::<i32>(Box::new([i32::MIN, i32::MAX]));
    round_trip::<u64>(Box::new([0, u64::MAX]));
    round_trip::<i64>(Box::new([i64::MIN, i64::MAX]));
    round_trip::<f32>(Box::new([-0.0, f32::INFINITY]));
    round_trip::<f64>(Box::new([-0.0, f64::INFINITY]));
}
