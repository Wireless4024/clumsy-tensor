use clumsy_compute::{
    BF16,
    BF16x2,
    F8E4M3FN,
    F8E4M3FNx2,
    F8E5M2,
    F8E5M2x2,
    F16,
    F16x2,
    Simd128,
    Simd256,
    Simd512,
    VectorElement,
    ops::{
        Add,
        Binary,
        BinaryOp,
        Div,
        Mul,
        Sub,
    },
};
use std::cell::Cell;

#[test]
fn custom_operations_and_closures_keep_their_own_packet_defaults() {
    struct Op {
        scalar: Cell<usize>,
        packed: Cell<usize>,
    }
    impl BinaryOp<F16> for Op {
        type Output = F16;
        fn scalar(&self, a: F16, b: F16) -> F16 {
            self.scalar.set(self.scalar.get() + 1);
            a + b
        }
    }
    impl BinaryOp<F16x2> for Op {
        type Output = F16x2;
        fn scalar(&self, a: F16x2, b: F16x2) -> F16x2 {
            self.packed.set(self.packed.get() + 1);
            a + b
        }
    }
    let op = Op {
        scalar: Cell::new(0),
        packed: Cell::new(0),
    };
    let result = op.vector128(Simd128::splat(F16::from_f32(2.)), Simd128::splat(F16::from_f32(3.)));
    assert_eq!((op.scalar.get(), op.packed.get()), (8, 0));
    assert!(result.iter().all(|v| v.to_f32() == 5.));
    let closure = |a, b| op.scalar(a, b);
    let result = closure.vector256(Simd256::splat(F16::ONE), Simd256::splat(F16::ONE));
    assert!(result.iter().all(|v| v.to_f32() == 2.));
    assert_eq!((op.scalar.get(), op.packed.get()), (24, 0));
}

#[test]
fn existing_packed_value_rules_preserve_scalar_lane_order_and_special_values() {
    macro_rules! dtype {
        ($ty:ty,$pack:ty,$encodings:expr) => {{
            for base in (0u32..$encodings).step_by(Simd128::<$ty>::VALUES) {
                let a = Simd128::<$ty>::from_buffer(core::array::from_fn(|i| <$ty>::from_bits((base + i as u32) as _)));
                let b = Simd128::<$ty>::from_buffer(core::array::from_fn(|i| {
                    <$ty>::from_bits(((base + i as u32).wrapping_mul(357).wrapping_add(123)) as _)
                }));
                macro_rules! check {
                    ($op:expr) => {{
                        let result = BinaryOp::<$ty, $ty>::vector128(&$op, a, b);
                        let packed = a
                            .reinterpret::<$pack>()
                            .map2(b.reinterpret::<$pack>(), |x, y| $op.scalar(x, y))
                            .reinterpret::<$ty>()
                            .into_buffer();
                        for (&got, &want) in result.iter().zip(packed.iter()) {
                            assert!(got.to_bits() == want.to_bits() || got.to_f32().is_nan() && want.to_f32().is_nan());
                        }
                        for ((&x, &y), got) in a
                            .into_buffer()
                            .iter()
                            .zip(b.into_buffer().iter())
                            .zip(result)
                        {
                            let want = $op.scalar(x, y);
                            assert!(
                                got.to_bits() == want.to_bits() || got.to_f32().is_nan() && want.to_f32().is_nan(),
                                "{} base={base} {:?} != {:?}",
                                stringify!($ty),
                                got,
                                want
                            );
                        }
                    }};
                }
                check!(Add);
                check!(Sub);
                check!(Mul);
                check!(Div::default());
            }
        }};
    }
    dtype!(F16, F16x2, 65536);
    dtype!(BF16, BF16x2, 65536);
    dtype!(F8E4M3FN, F8E4M3FNx2, 256);
    dtype!(F8E5M2, F8E5M2x2, 256);
}

// Exercise the real built-ins through a downstream generic caller, not a local
// stand-in trait. The codegen fixtures separately distinguish packed from scalar.
fn generic128<T: VectorElement<16>, Op: BinaryOp<T>>(
    op: &Op,
    a: Simd128<T>,
    b: Simd128<T>,
) -> <T as VectorElement<16>>::Mapped<Op::Output> {
    op.vector128(a, b)
}

#[test]
fn concrete_packet_overrides_keep_identity_and_inherit_cpu_widths() {
    macro_rules! dtype {
        ($ty:ty) => {{
            macro_rules! operation {
                ($op:ident) => {{
                    assert_eq!(<$op as BinaryOp<$ty>>::OP, Some(Binary::$op));
                    let a = Simd512::<$ty>::from_buffer(core::array::from_fn(|i| {
                        <$ty>::from_f32((i % 7 + 1) as f32 * 0.5)
                    }));
                    let b = Simd512::<$ty>::from_buffer(core::array::from_fn(|i| {
                        <$ty>::from_f32((i % 3 + 1) as f32 * 0.25)
                    }));
                    let av = a.into_buffer();
                    let bv = b.into_buffer();
                    let a128 = Simd128::<$ty>::from_buffer(core::array::from_fn(|i| av[i]));
                    let b128 = Simd128::<$ty>::from_buffer(core::array::from_fn(|i| bv[i]));
                    let a256 = Simd256::<$ty>::from_buffer(core::array::from_fn(|i| av[i]));
                    let b256 = Simd256::<$ty>::from_buffer(core::array::from_fn(|i| bv[i]));
                    let low = generic128(&<$op>::default(), a128, b128);
                    let middle = <$op as BinaryOp<$ty>>::vector256(&<$op>::default(), a256, b256);
                    let full = <$op as BinaryOp<$ty>>::vector512(&<$op>::default(), a, b);
                    for (i, got) in full.iter().enumerate() {
                        let want = <$op>::default().scalar(av[i], bv[i]);
                        assert_eq!(got.to_bits(), want.to_bits());
                        if i < low.len() {
                            assert_eq!(low[i].to_bits(), want.to_bits());
                        }
                        if i < middle.len() {
                            assert_eq!(middle[i].to_bits(), want.to_bits());
                        }
                    }
                }};
            }
            operation!(Add);
            operation!(Sub);
            operation!(Mul);
            operation!(Div);
        }};
    }
    dtype!(F16);
    dtype!(BF16);
    dtype!(F8E4M3FN);
    dtype!(F8E5M2);
}

#[test]
fn blanket_scalar_and_packet_impls_keep_generic_output_types() {
    #[derive(Clone, Copy)]
    struct Custom(u32);
    impl core::ops::Add for Custom {
        type Output = u64;
        fn add(self, rhs: Self) -> u64 {
            u64::from(self.0) + u64::from(rhs.0)
        }
    }
    fn scalar<T: Copy + core::ops::Add>(a: T, b: T) -> T::Output
    where
        T::Output: Copy,
    {
        Add.scalar(a, b)
    }
    let output: u64 = scalar(Custom(u32::MAX), Custom(1));
    assert_eq!(output, u64::from(u32::MAX) + 1);
    assert_eq!(generic128(&Add, Simd128::splat(2u32), Simd128::splat(3u32)), [5; 4]);
    use clumsy_compute::swar::{
        I2x16,
        I4x16,
    };
    let input = Simd128::splat(I2x16::splat(-2));
    let output: [I4x16; 4] = generic128(&Mul, input, input);
    assert!(output.iter().all(|x| x.lanes() == [4; 16]));
}
