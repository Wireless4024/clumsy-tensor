use clumsy_compute::{
    BF16,
    F8E4M3FN,
    F16,
    F16x2,
    Simd128,
    ops::{
        Add,
        BinaryOp,
        BitXor,
        Div,
        Mul,
        Sub,
    },
    swar::I2x16,
};
use clumsy_kernels_binary::{
    self as binary,
    arguments::BinaryArgs,
};

struct Wide;
impl BinaryOp<u32> for Wide {
    type Output = u64;
    fn scalar(&self, a: u32, b: u32) -> u64 {
        u64::from(a) * u64::from(b)
    }
}
struct Narrow;
impl BinaryOp<u32> for Narrow {
    type Output = u8;
    fn scalar(&self, a: u32, b: u32) -> u8 {
        u8::from(a < b)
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

#[test]
fn typed_operations_share_the_mapper_without_dtype_selection() {
    let a: Vec<u32> = (0..160).map(|i| i % 17 + 20).collect();
    let b: Vec<u32> = (0..160).map(|i| i % 7 + 1).collect();
    for len in 0..130 {
        for skew in 0..4 {
            macro_rules! check {
                ($op:expr) => {{
                    let mut out = vec![999u32; len + 8];
                    let args = BinaryArgs::new(
                        a.as_ptr().wrapping_add(skew),
                        b.as_ptr().wrapping_add(3 - skew),
                        out.as_mut_ptr().wrapping_add(3),
                        len,
                    );
                    unsafe {
                        binary::map(&$op, &args);
                    }
                    assert_eq!(&out[..3], &[999; 3]);
                    assert_eq!(&out[3 + len..], &[999; 5]);
                    for i in 0..len {
                        assert_eq!(out[3 + i], $op.scalar(a[skew + i], b[3 - skew + i]));
                    }
                }};
            }
            check!(Add);
            check!(Sub);
            check!(Mul);
            check!(Div::default());
            check!(BitXor);
        }
    }
    let a = [2.0f64; 19];
    let b = [0.5f64; 19];
    let mut out = [0.0f64; 19];
    unsafe {
        binary::map(
            &Div::default(),
            &BinaryArgs::new(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), 19),
        );
    }
    assert_eq!(out, [4.0; 19]);
}

#[test]
fn mapped_output_width_preserves_count_and_guards() {
    let a = [u32::MAX; 140];
    let b: [u32; 140] = core::array::from_fn(|i| i as u32 + 1);
    for len in 0..130 {
        let mut wide = vec![77u64; len + 2];
        let mut narrow = vec![77u8; len + 2];
        unsafe {
            binary::map(
                &Wide,
                &BinaryArgs::new(a.as_ptr(), b.as_ptr(), wide.as_mut_ptr().add(1), len),
            );
            binary::map(
                &Narrow,
                &BinaryArgs::new(b.as_ptr(), a.as_ptr(), narrow.as_mut_ptr().add(1), len),
            );
        }
        for i in 0..len {
            assert_eq!(wide[i + 1], u64::from(a[i]) * u64::from(b[i]));
            assert_eq!(narrow[i + 1], 1);
        }
        assert_eq!((wide[0], wide[len + 1], narrow[0], narrow[len + 1]), (77, 77, 77, 77));
    }
    let a = [I2x16::splat(-2); 19];
    let mut out = [Mul.scalar(a[0], a[0]); 19];
    unsafe {
        binary::map(&Mul, &BinaryArgs::new(a.as_ptr(), a.as_ptr(), out.as_mut_ptr(), 19));
    }
    assert!(out.iter().all(|v| v.lanes() == [4; 16]));
}

#[test]
fn stateful_noncommutative_op_preserves_broadcast_order_and_scatter() {
    let a: Vec<i32> = (0..320).collect();
    let b: Vec<i32> = (0..320).map(|i| i * 3).collect();
    // Contiguous first axis, noncontiguous outer axis; then pitched rows.
    for (dims, sa, sb) in [([17u32, 3], [1, 24], [1, 0]), ([3, 17], [24, 1], [0, 1])] {
        let words: Vec<u64> = dims.into_iter().chain(sa).chain(sb).map(u64::from).collect();
        let len = (dims[0] * dims[1]) as usize;
        let mut out = vec![-999; len + 2];
        let args = BinaryArgs::new(a.as_ptr(), b.as_ptr(), out.as_mut_ptr().wrapping_add(1), len)
            .with_strides(words.as_ptr(), 2);
        unsafe {
            binary::map(&Difference { bias: 7 }, &args);
        }
        for i in 0..len {
            let (r, c) = (i / dims[1] as usize, i % dims[1] as usize);
            let x = a[r * sa[0] as usize + c * sa[1] as usize];
            let y = b[r * sb[0] as usize + c * sb[1] as usize];
            assert_eq!(out[i + 1], x - y + 7);
        }
        assert_eq!((out[0], out[len + 1]), (-999, -999));
    }
}

#[test]
fn narrow_and_packed_arithmetic_reuse_existing_value_contracts() {
    macro_rules! check {
        ($ty:ty, $one:expr) => {{
            let a = [$one; 67];
            let mut out = a;
            unsafe {
                binary::map(
                    &Add,
                    &BinaryArgs::new(a.as_ptr(), a.as_ptr(), out.as_mut_ptr(), a.len()),
                );
            }
            let expected = Add.scalar(a[0], a[0]);
            assert!(out.iter().all(|v| v.to_bits() == expected.to_bits()));
        }};
    }
    check!(F16, F16::ONE);
    check!(BF16, BF16::ONE);
    check!(F8E4M3FN, F8E4M3FN::ONE);
    check!(F16x2, F16x2::from_lanes([F16::ONE; 2]));
}

struct VectorOnly;
impl BinaryOp<u32> for VectorOnly {
    type Output = u32;
    fn scalar(&self, _: u32, _: u32) -> u32 {
        panic!("scalar fallback on complete packet")
    }
    fn vector128(&self, a: Simd128<u32>, b: Simd128<u32>) -> [u32; 4] {
        (a + b).into_buffer()
    }
}
#[test]
fn vector_override_is_not_replaced_by_scalar_mapping() {
    let a = [3u32; 32];
    let b = [4u32; 32];
    let mut out = [0u32; 32];
    unsafe {
        binary::map(
            &VectorOnly,
            &BinaryArgs::new(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), 32),
        );
    }
    assert_eq!(out, [7; 32]);
}

#[test]
fn empty_typed_work_never_loads_null_memory() {
    let args = BinaryArgs::new(
        core::ptr::null::<u32>(),
        core::ptr::null::<u32>(),
        core::ptr::null_mut::<u64>(),
        0,
    );
    unsafe {
        binary::map(&Wide, &args);
    }
    // Borrowing/rebinding a handle changes no data and does not require alloc.
    let handle = core::ptr::null::<u32>();
    assert!(handle.wrapping_add(0).is_null());
}
