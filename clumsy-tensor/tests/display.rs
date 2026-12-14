use clumsy_compute::{
    BigDecimal,
    BigInteger,
};
use clumsy_tensor::{
    BF16,
    DynLayout,
    F4E2M1FN,
    F8E4M3FN,
    F8E5M2,
    F8E8M0FNU,
    F16,
    Storage,
    Tensor,
};

#[test]
fn decimal_tensors_display_exact_digits() {
    let scalar = Tensor::from_vec(vec![BigDecimal::<3>::from_parts(BigInteger::from(12345i32), 2)], &[]).unwrap();
    assert_eq!(format!("{scalar:?}"), "Tensor[123.45; decimal128]");
    assert_eq!(format!("{scalar}"), "[123.45]\nTensor[[], decimal128]");
    let value = BigDecimal::<15>::from_parts(BigInteger::from(123456789012345678901234567890123456789i128), 38);
    let wide = Tensor::from_vec(vec![value], &[]).unwrap();
    assert_eq!(
        format!("{wide:?}"),
        "Tensor[1.23456789012345678901234567890123456789; decimal512]"
    );
    assert_eq!(
        format!("{wide:.2}"),
        "[1.23456789012345678901234567890123456789]\nTensor[[], decimal512]"
    );
}

#[test]
fn decimal_tensor_notation_is_exact_and_bounded_at_scale_endpoints() {
    macro_rules! check {
        ($n:literal, $name:literal) => {{
            let d = |value: i32, scale| BigDecimal::<$n>::from_parts(BigInteger::from(value), scale);
            for (value, expected) in [
                (d(1, i32::MIN), "1e2147483648"),
                (d(-1, i32::MAX), "-1e-2147483647"),
                (d(0, i32::MIN), "0"),
                (d(0, i32::MAX), "0"),
                (d(1, 4), "0.0001"),
                (d(1, 5), "1e-5"),
                (d(1, -8), "100000000"),
                (d(1, -9), "1e9"),
                (d(-12300, 4), "-1.2300"),
                (d(12300, 9), "1.2300e-5"),
            ] {
                let scalar = Tensor::from_vec(vec![value], &[]).unwrap();
                assert_eq!(format!("{scalar:?}"), format!("Tensor[{expected}; {}]", $name));
                assert_eq!(format!("{scalar}"), format!("[{expected}]\nTensor[[], {}]", $name));
            }
            let vector = Tensor::from_vec(vec![d(1, i32::MIN), d(-1, i32::MAX)], &[2]).unwrap();
            assert_eq!(
                format!("{vector:?}"),
                concat!("Tensor[1e2147483648, -1e-2147483647; ", $name, "]")
            );
            assert!(format!("{vector}").len() < 100);
        }};
    }
    check!(3, "decimal128");
    check!(15, "decimal512");
}

#[test]
fn decimal_tensor_formatting_preserves_full_stored_coefficient() {
    let narrow = Tensor::from_vec(vec![BigDecimal::<3>::from_parts(BigInteger::MIN, 28)], &[]).unwrap();
    assert_eq!(
        format!("{narrow:?}"),
        "Tensor[-3.9614081257132168796771975168; decimal128]"
    );
    let wide = Tensor::from_vec(vec![BigDecimal::<15>::from_parts(BigInteger::MIN, 144)], &[]).unwrap();
    assert_eq!(
        format!("{wide:?}"),
        "Tensor[-1.560874275157996115690798614896583152874299071332485575429578479812685869409882810060153051531745985579913465560703311447723987839644142653145088; decimal512]"
    );
    assert_eq!(
        format!("{wide}"),
        "[-1.560874275157996115690798614896583152874299071332485575429578479812685869409882810060153051531745985579913465560703311447723987839644142653145088]\nTensor[[], decimal512]"
    );
}

#[test]
fn decimal_tensor_formatting_uses_logical_views_and_alignment() {
    let d = |value: i32| BigDecimal::<15>::from_parts(BigInteger::from(value), 1);
    let tensor = Tensor::from_storage(
        Storage::from_boxed_slice(Box::new([d(99), d(10), d(-25), d(99), d(30), d(45), d(99)])),
        DynLayout::strided(&[2, 2], &[3, 1]).unwrap(),
        1,
    )
    .unwrap();
    assert_eq!(
        format!("{tensor}"),
        "[[ 1.0, -2.5],\n [ 3.0,  4.5]]\nTensor[[2, 2], decimal512]"
    );
    let transpose = tensor.permute(&[1, 0]).unwrap();
    assert_eq!(
        format!("{transpose}"),
        "[[ 1.0,  3.0],\n [-2.5,  4.5]]\nTensor[[2, 2], decimal512]"
    );
    let row = tensor.view(DynLayout::strided(&[2], &[3]).unwrap(), 1).unwrap();
    assert_eq!(format!("{row:?}"), "Tensor[1.0, 3.0; decimal512]");
    let broadcast = tensor.view(DynLayout::strided(&[2, 3], &[0, 0]).unwrap(), 1).unwrap();
    assert_eq!(
        format!("{broadcast}"),
        "[[1.0, 1.0, 1.0],\n [1.0, 1.0, 1.0]]\nTensor[[2, 3], decimal512]"
    );
}

#[test]
fn decimal_tensor_summaries_and_empty_shapes_remain_bounded() {
    let vector = Tensor::from_vec(vec![BigDecimal::<3>::ONE; 1001], &[1001]).unwrap();
    assert_eq!(
        format!("{vector}"),
        "[1, 1, 1, ..., 1, 1, 1]\nTensor[[1001], decimal128]"
    );
    let empty = Tensor::from_vec(Vec::<BigDecimal<15>>::new(), &[usize::MAX, 0]).unwrap();
    assert_eq!(
        format!("{empty}"),
        format!("[]\nTensor[[{}, 0], decimal512]", usize::MAX)
    );
    let huge = Tensor::from_storage(
        Storage::from_boxed_slice(Box::new([BigDecimal::<15>::ONE])),
        DynLayout::strided(&[2; 50], &[0; 50]).unwrap(),
        0,
    )
    .unwrap();
    let text = format!("{huge}");
    assert!(text.contains("..."));
    assert!(text.len() < 100000);
}

#[test]
fn candle_style_debug_and_display() {
    let scalar = Tensor::from_vec(vec![1.5f32], &[]).unwrap();
    assert_eq!(format!("{scalar:?}"), "Tensor[1.5; f32]");
    assert_eq!(format!("{scalar}"), "[1.5000]\nTensor[[], f32]");
    let vector = Tensor::from_vec(vec![0.1f32, 2.0], &[2]).unwrap();
    assert_eq!(format!("{vector:?}"), "Tensor[0.1, 2; f32]");
    let matrix = Tensor::from_vec(vec![1.0f32, 2., 3., 4.], &[2, 2]).unwrap();
    assert_eq!(format!("{matrix:?}"), "Tensor[dims 2, 2; f32]");
    assert_eq!(format!("{matrix}"), "[[1., 2.],\n [3., 4.]]\nTensor[[2, 2], f32]");
    let float = Tensor::from_vec(vec![0.125f64, -2.5], &[2]).unwrap();
    assert_eq!(format!("{float:.2}"), "[ 0.12, -2.50]\nTensor[[2], f64]");
}

#[test]
fn reads_logical_views_not_padding_or_storage_order() {
    let tensor = Tensor::from_storage(
        Storage::from_boxed_slice::<i32>(Box::new([99, 10, 11, 99, 20, 21, 99])),
        DynLayout::strided(&[2, 2], &[3, 1]).unwrap(),
        1,
    )
    .unwrap();
    assert_eq!(format!("{tensor}"), "[[10, 11],\n [20, 21]]\nTensor[[2, 2], i32]");
    let transpose = tensor.permute(&[1, 0]).unwrap();
    assert_eq!(format!("{transpose}"), "[[10, 20],\n [11, 21]]\nTensor[[2, 2], i32]");
    let row = tensor.view(DynLayout::strided(&[2], &[3]).unwrap(), 1).unwrap();
    assert_eq!(format!("{row:?}"), "Tensor[10, 20; i32]");
    let broadcast = tensor.view(DynLayout::strided(&[2, 3], &[0, 0]).unwrap(), 1).unwrap();
    assert_eq!(
        format!("{broadcast}"),
        "[[10, 10, 10],\n [10, 10, 10]]\nTensor[[2, 3], i32]"
    );
    assert!(tensor.shares_storage(&transpose));
}

#[test]
fn all_storage_formats_are_printable_without_lossy_integer_conversion() {
    macro_rules! narrow {
        ($ty:ty, $value:expr, $name:literal) => {{
            let tensor = Tensor::from_vec(vec![$value; 3], &[3]).unwrap();
            assert_eq!(format!("{tensor:?}"), concat!("Tensor[1, 1, 1; ", $name, "]"));
            assert_eq!(format!("{tensor}"), concat!("[1., 1., 1.]\nTensor[[3], ", $name, "]"));
        }};
    }
    narrow!(F16, F16::ONE, "f16");
    narrow!(BF16, BF16::ONE, "bf16");
    narrow!(F8E4M3FN, F8E4M3FN::ONE, "f8e4m3fn");
    narrow!(F8E5M2, F8E5M2::ONE, "f8e5m2");
    narrow!(F8E8M0FNU, F8E8M0FNU::from_bits(127), "f8e8m0fnu");
    narrow!(F4E2M1FN, F4E2M1FN::ONE, "f4e2m1fn");
    macro_rules! integer {
        ($ty:ty) => {{
            let tensor = Tensor::from_vec(vec![<$ty>::MIN, <$ty>::MAX], &[2]).unwrap();
            let text = format!("{tensor}");
            assert!(text.contains(&<$ty>::MIN.to_string()));
            assert!(text.contains(&<$ty>::MAX.to_string()));
        }};
    }
    integer!(u8);
    integer!(i8);
    integer!(u16);
    integer!(i16);
    integer!(u32);
    integer!(i32);
    integer!(u64);
    integer!(i64);
}

#[test]
fn exceptional_values_summary_and_empty_shapes() {
    let tensor = Tensor::from_vec(vec![-0.0f64, 0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN], &[5]).unwrap();
    let text = format!("{tensor}");
    for expected in ["-0.", "0.", "inf", "-inf", "NaN"] {
        assert!(text.contains(expected), "{text}");
    }
    let tiny = Tensor::from_vec(vec![1e-8f64, 1.0], &[2]).unwrap();
    assert!(format!("{tiny}").contains("1.0000e-8"));
    let large = Tensor::from_vec((0..1001u32).collect(), &[1001]).unwrap();
    assert_eq!(
        format!("{large}"),
        "[   0,    1,    2, ...,  998,  999, 1000]\nTensor[[1001], u32]"
    );
    let empty = Tensor::from_vec(Vec::<u8>::new(), &[usize::MAX, 0]).unwrap();
    assert_eq!(format!("{empty}"), format!("[]\nTensor[[{}, 0], u8]", usize::MAX));
}

#[test]
fn high_rank_singletons_do_not_recurse_and_summary_has_a_total_budget() {
    let singletons = Tensor::from_vec(vec![7u8], &vec![1; 10000]).unwrap();
    let text = format!("{singletons}");
    assert!(text.starts_with("[[[["));
    assert!(text.len() < 60000);
    let huge = Tensor::from_storage(
        Storage::from_boxed_slice::<u8>(Box::new([7])),
        DynLayout::strided(&[2; 50], &[0; 50]).unwrap(),
        0,
    )
    .unwrap();
    let text = format!("{huge}");
    assert!(text.contains("..."));
    assert!(text.len() < 100000);
}
