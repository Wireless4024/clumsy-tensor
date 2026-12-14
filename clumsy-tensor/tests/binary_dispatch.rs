//! Public, cross-crate tests of runtime dtype dispatch through BinaryOp only.
use clumsy_compute::{
    Simd128,
    ops::{
        Add,
        BinaryOp,
        BitXor,
        Div,
        Mul,
        Sub,
    },
};
use clumsy_tensor::{
    BF16,
    DType,
    DynLayout,
    F4E2M1FN,
    F8E4M3FN,
    F8E5M2,
    F8E8M0FNU,
    F16,
    Storage,
    Tensor,
    TensorError,
};

#[clumsy_compute_macros::test]
async fn matching_numeric_storage_uses_existing_arithmetic() {
    macro_rules! integer {
        ($($ty:ty),+) => {$(
            let a=Tensor::from_vec(vec![6 as $ty, 9, 12, 15, 18, 21, 24, 27, 30], &[3,3]).unwrap();
            let b=Tensor::from_vec(vec![3 as $ty;3], &[3]).unwrap();
            assert!(!a.shares_storage(&b));
            let sum=a.add(&b).await.unwrap();
            assert_eq!(sum.dtype(),a.dtype());
            for (op, expected) in [
                (a.map_binary(&b,&Sub).await.unwrap(), vec![3 as $ty,6,9,12,15,18,21,24,27]),
                (a.map_binary(&b,&Mul).await.unwrap(), vec![18 as $ty,27,36,45,54,63,72,81,90]),
                (a.map_binary(&b,&Div::default()).await.unwrap(), vec![2 as $ty,3,4,5,6,7,8,9,10]),
                (sum, vec![9 as $ty,12,15,18,21,24,27,30,33]),
            ] { assert_eq!(op.as_slice::<$ty>().unwrap(),expected); }
        )+};
    }
    integer!(u8, i8, u16, i16, u32, i32, u64, i64);
    macro_rules! float {
        ($ty:ty, $value:expr, $twice:expr) => {{
            let a = Tensor::from_vec(vec![$value; 37], &[37]).unwrap();
            let result = a.add(&a).await.unwrap();
            assert_eq!(result.dtype(), a.dtype());
            assert_eq!(result.as_slice::<$ty>().unwrap(), &[$twice; 37]);
        }};
    }
    float!(f32, 1.25f32, 2.5f32);
    float!(f64, 1.25f64, 2.5f64);
    float!(F16, F16::ONE, Add.scalar(F16::ONE, F16::ONE));
    float!(BF16, BF16::ONE, Add.scalar(BF16::ONE, BF16::ONE));
    float!(F8E4M3FN, F8E4M3FN::ONE, Add.scalar(F8E4M3FN::ONE, F8E4M3FN::ONE));
    float!(F8E5M2, F8E5M2::ONE, Add.scalar(F8E5M2::ONE, F8E5M2::ONE));
}

struct Widen;
impl BinaryOp<u32> for Widen {
    type Output = u64;
    fn scalar(&self, a: u32, b: u32) -> u64 {
        u64::from(a) * u64::from(b)
    }
}
struct Less;
impl BinaryOp<u32> for Less {
    type Output = u8;
    fn scalar(&self, a: u32, b: u32) -> u8 {
        u8::from(a < b)
    }
}
struct BoolOutput;
impl BinaryOp<u32> for BoolOutput {
    type Output = bool;
    fn scalar(&self, a: u32, b: u32) -> bool {
        a < b
    }
}
struct Difference {
    bias: i32,
}
impl BinaryOp<i32> for Difference {
    type Output = i32;
    fn scalar(&self, a: i32, b: i32) -> i32 {
        a - b + self.bias
    }
}

#[clumsy_compute_macros::test]
async fn output_dtype_and_sparse_custom_capabilities_are_selected_from_binary_op() {
    let a = Tensor::from_vec(vec![u32::MAX; 35], &[35]).unwrap();
    let b = Tensor::from_vec((1u32..=35).collect(), &[35]).unwrap();
    let result = a.map_binary(&b, &Widen).await.unwrap();
    assert_eq!(result.dtype(), DType::U64);
    for (i, &value) in result.as_slice::<u64>().unwrap().iter().enumerate() {
        assert_eq!(value, u64::from(u32::MAX) * (i as u64 + 1));
    }
    let result = b.map_binary(&a, &Less).await.unwrap();
    assert_eq!(result.dtype(), DType::U8);
    assert_eq!(result.as_slice::<u8>().unwrap(), &[1; 35]);
    assert!(matches!(
        a.map_binary(&b, &BoolOutput)
            .await
            .unwrap_err()
            .downcast::<TensorError>()
            .unwrap(),
        TensorError::UnsupportedOperation { .. }
    ));
    let f = Tensor::from_vec(vec![1f32; 35], &[35]).unwrap();
    assert!(matches!(
        f.map_binary(&f, &Widen)
            .await
            .unwrap_err()
            .downcast::<TensorError>()
            .unwrap(),
        TensorError::UnsupportedOperation { .. }
    ));
    assert!(matches!(
        f.map_binary(&f, &BitXor)
            .await
            .unwrap_err()
            .downcast::<TensorError>()
            .unwrap(),
        TensorError::UnsupportedOperation { .. }
    ));
    assert!(matches!(
        a.map_binary(&f, &Widen)
            .await
            .unwrap_err()
            .downcast::<TensorError>()
            .unwrap(),
        TensorError::DType { .. }
    ));
    assert!(matches!(
        a.map_binary(&a, &())
            .await
            .unwrap_err()
            .downcast::<TensorError>()
            .unwrap(),
        TensorError::UnsupportedOperation { .. }
    ));
    assert_eq!(
        b.map_binary(&b, &BitXor).await.unwrap().as_slice::<u32>().unwrap(),
        &[0; 35]
    );
}

#[clumsy_compute_macros::test]
async fn stateful_op_preserves_broadcast_order_and_non_last_axis_packets() {
    let data: Vec<i32> = (0..200).collect();
    let a = Tensor::from_storage(
        Storage::from_boxed_slice::<i32>(data.clone().into_boxed_slice()),
        DynLayout::strided(&[17, 3], &[1, 24]).unwrap(),
        3,
    )
    .unwrap();
    let b = Tensor::from_vec(vec![2i32, 4, 6], &[3]).unwrap();
    let op = Difference { bias: 7 };
    let output = a.map_binary(&b, &op).await.unwrap();
    for r in 0..17 {
        for c in 0..3 {
            assert_eq!(
                output.as_slice::<i32>().unwrap()[r * 3 + c],
                data[3 + r + c * 24] - (2 + 2 * c as i32) + 7
            );
        }
    }
}

struct ScalarRole(std::cell::Cell<usize>);
impl BinaryOp<u32> for ScalarRole {
    type Output = u32;
    fn scalar(&self, a: u32, b: u32) -> u32 {
        self.0.set(self.0.get() + 1);
        a + b
    }
    fn vector128(&self, _: Simd128<u32>, _: Simd128<u32>) -> [u32; 4] {
        panic!("explicit scalar role acquired vector arithmetic")
    }
}
#[clumsy_compute_macros::test]
async fn tensor_dispatch_keeps_the_explicit_scalar_role() {
    // Tensor execution selects the explicit scalar role once per element, even
    // on aligned, packet-sized contiguous storage; a packet override is never
    // substituted for it.
    let a = Tensor::from_slice(&[3u32; 32], &[32]).unwrap();
    let op = ScalarRole(std::cell::Cell::new(0));
    assert_eq!(
        a.map_binary(&a, &op).await.unwrap().as_slice::<u32>().unwrap(),
        &[6; 32]
    );
    assert_eq!(op.0.get(), 32);
}

#[clumsy_compute_macros::test]
async fn scales_and_fp4_do_not_acquire_arithmetic_and_empty_work_is_well_defined() {
    let scale = Tensor::from_vec(vec![F8E8M0FNU::from_bits(127)], &[1]).unwrap();
    let fp4 = Tensor::from_vec(vec![F4E2M1FN::ONE], &[1]).unwrap();
    for value in [scale, fp4] {
        assert!(matches!(
            value.add(&value).await.unwrap_err().downcast::<TensorError>().unwrap(),
            TensorError::UnsupportedOperation { .. }
        ));
    }
    let empty = Tensor::from_vec(Vec::<u32>::new(), &[0, 3]).unwrap();
    let b = Tensor::from_vec(vec![2u32; 3], &[3]).unwrap();
    let out = empty.map_binary(&b, &Widen).await.unwrap();
    assert_eq!(out.dtype(), DType::U64);
    assert_eq!(out.numel(), 0);
    assert_eq!(out.layout().dims().collect::<Vec<_>>(), vec![0, 3]);
}

struct Fail;
impl BinaryOp<u32> for Fail {
    type Output = u64;
    fn scalar(&self, _: u32, _: u32) -> u64 {
        panic!("intentional partial-output failure")
    }
}
#[clumsy_compute_macros::test]
fn unwinding_does_not_publish_uninitialized_output_or_change_inputs() {
    let a = Tensor::from_vec(vec![7u32; 19], &[19]).unwrap();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        clumsy_runtime::block_on(async { a.map_binary(&a, &Fail).await })
    }));
    assert!(result.is_err());
    assert_eq!(a.as_slice::<u32>().unwrap(), &[7; 19]);
}
