//! Scalar/default/override contracts and actual contiguous memory traversal.
use clumsy_compute::{
    ACTIVE_SIMD_BYTES,
    Contiguous,
    FusedMulAdd,
    RawTensor,
    Simd128,
    Simd256,
    Simd512,
    memory::Global,
    ops::*,
    swar::{
        I2x16,
        I4x16,
    },
};
use std::{
    cell::Cell,
    hint::black_box,
    panic::{
        AssertUnwindSafe,
        catch_unwind,
    },
};

#[test]
fn numerical_policy_preferences_include_fast_fallback() {
    const PREFERENCES: [bool; 3] = [
        NumericalPolicy::Pytorch.prefer_torch(),
        NumericalPolicy::Accuracy.prefer_torch(),
        NumericalPolicy::Fast.prefer_torch(),
    ];
    assert_eq!(PREFERENCES, [true, false, true]);
}

#[test]
fn complex_flags_default_off_and_follow_working_state_and_adapters() {
    use clumsy_compute::{
        BF16,
        F8E4M3FN,
        F8E5M2,
        F16,
    };
    const {
        assert!(!<Identity as UnaryOp<f32>>::COMPLEX);
        assert!(!<Add as BinaryOp<f32>>::COMPLEX);
        assert!(!<Fma as TernaryOp<f32>>::COMPLEX);
        assert!(!<UAdd<f32> as UnaryOp<f32>>::COMPLEX);
        assert!(!<UPowi as UnaryOp<f32>>::COMPLEX);
        macro_rules! unary {($($ty:ty),+) => {$(
            assert!(<Gelu as UnaryOp<$ty>>::COMPLEX);
            assert!(<Sigmoid as UnaryOp<$ty>>::COMPLEX);
            assert!(<Silu as UnaryOp<$ty>>::COMPLEX);
            assert!(<Tanh as UnaryOp<$ty>>::COMPLEX);
        )+};}
        unary!(f32, f64, F16, BF16, F8E4M3FN, F8E5M2);
        macro_rules! erf {($($ty:ty),+) => {$(
            assert!(<Erf as UnaryOp<$ty>>::COMPLEX);
            assert!(<NormCdf as UnaryOp<$ty>>::COMPLEX);
        )+};}
        erf!(f32, f64, F16, BF16);
        assert!(<Powf as BinaryOp<f32>>::COMPLEX);
        assert!(<Powf as BinaryOp<f64>>::COMPLEX);
        assert!(<Powf as BinaryOp<F16, f32>>::COMPLEX);
        assert!(<UPowf<f32> as UnaryOp<f32>>::COMPLEX);
        assert!(<UPowf<f32> as UnaryOp<F16>>::COMPLEX);
        assert!(<backward::recipe::DerivativeExp as UnaryOp<f32>>::COMPLEX);
        assert!(<backward::recipe::DerivativeExp as UnaryOp<f64>>::COMPLEX);
    }
}

#[test]
fn complex_packet_defaults_preserve_lanes_and_output_types() {
    struct Looped;
    macro_rules! operation {($trait:ident,$input:ty,$output:ty;$($arg:ident),+ => $value:expr) => {
        impl $trait<$input> for Looped {
            type Output=$output;
            const COMPLEX:bool=true;
            fn scalar(&self,$($arg:$input),+)->$output {$value}
        }
    };}
    operation!(UnaryOp,u8,u64;x=>u64::from(x)*1_000_000_001);
    operation!(BinaryOp,u32,u8;x,y=>(x-y) as u8);
    operation!(TernaryOp,f64,f64;x,y,z=>x*y+z);
    macro_rules! width {
        ($packet:ident,$method:ident,$bytes:literal) => {{
            let a: [u8; $bytes] = core::array::from_fn(|i| i as u8 + 1);
            assert_eq!(
                UnaryOp::$method(&Looped, $packet::from_buffer(a)),
                a.map(|x| UnaryOp::scalar(&Looped, x))
            );
            let a: [u32; $bytes / 4] = core::array::from_fn(|i| 1000 + i as u32 * 7);
            let b: [u32; $bytes / 4] = core::array::from_fn(|i| i as u32 * 3 + 2);
            assert_eq!(
                BinaryOp::$method(&Looped, $packet::from_buffer(a), $packet::from_buffer(b)),
                core::array::from_fn::<_, { $bytes / 4 }, _>(|i| BinaryOp::scalar(&Looped, a[i], b[i]))
            );
            let a: [f64; $bytes / 8] = core::array::from_fn(|i| i as f64 + 0.25);
            let b: [f64; $bytes / 8] = core::array::from_fn(|i| i as f64 - 3.5);
            let c: [f64; $bytes / 8] = core::array::from_fn(|i| i as f64 * 2.0 + 1.0);
            assert_eq!(
                TernaryOp::$method(
                    &Looped,
                    $packet::from_buffer(a),
                    $packet::from_buffer(b),
                    $packet::from_buffer(c)
                ),
                core::array::from_fn::<_, { $bytes / 8 }, _>(|i| TernaryOp::scalar(&Looped, a[i], b[i], c[i]))
            );
        }};
    }
    width!(Simd128, vector128, 16);
    width!(Simd256, vector256, 32);
    width!(Simd512, vector512, 64);
}

#[test]
fn integer_operations_forward_scalar_at_each_width() {
    macro_rules! check { ($p:ident, $t:ty, $n:expr) => {{
        let a:[$t;$n]=core::array::from_fn(|i| (12+i%4) as $t);
        let b:[$t;$n]=core::array::from_fn(|i| (1+i%3) as $t);
        let x=$p::<$t>::from_buffer(a);let y=$p::<$t>::from_buffer(b);
        assert_eq!(Add.vector128(Simd128::<$t>::splat(3),Simd128::<$t>::splat(4)).as_ref(),&[7;16/size_of::<$t>()]);
        macro_rules! op { ($name:ident, $method:ident, $token:tt) => {assert_eq!(<$name>::default().$method(x,y),core::array::from_fn::<_, {$n}, _>(|i|a[i] $token b[i]));}; }
        macro_rules! all { ($method:ident) => {
            op!(Add,$method,+);op!(Sub,$method,-);op!(Mul,$method,*);op!(Div,$method,/);
            op!(BitAnd,$method,&);op!(BitOr,$method,|);op!(BitXor,$method,^);
            op!(Shl,$method,<<);op!(Shr,$method,>>);
            assert_eq!(Not.$method(x),a.map(|v|!v));
        }; }
        // Select method by the fixture width, not a runtime vector dispatch.
        check!(@method $p,all);
    }};
    (@method Simd128,$m:ident)=>{$m!(vector128)};
    (@method Simd256,$m:ident)=>{$m!(vector256)};
    (@method Simd512,$m:ident)=>{$m!(vector512)}; }
    macro_rules! types { ($($t:ty),+) => {$(
        check!(Simd128,$t,16/size_of::<$t>());check!(Simd256,$t,32/size_of::<$t>());check!(Simd512,$t,64/size_of::<$t>());
    )+}; }
    types!(u8, i8, u16, i16, u32, i32, u64, i64);
    assert!(!Not.scalar(true));
    assert_eq!(Neg.vector128(Simd128::splat(-7i32)), [7; 4]);
}

fn same32(a: f32, b: f32) {
    assert!(a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan(), "{a:?} != {b:?}");
}
fn same64(a: f64, b: f64) {
    assert!(a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan(), "{a:?} != {b:?}");
}
#[test]
fn floating_scalar_defaults_and_fused_results_match_independent_std_math() {
    macro_rules! run {
        ($t:ty, $bits:ty, $same:ident, $values:expr) => {{
            let values: [$t; 12] = $values;
            macro_rules! width {
                ($p:ident,$m:ident,$n:expr) => {{
                    for i in 0..values.len() * values.len() {
                        let a = values[i % 12];
                        let b = values[i / 12];
                        let c = values[(i * 7 + 3) % 12];
                        let x = $p::splat(a);
                        let y = $p::splat(b);
                        let z = $p::splat(c);
                        for (got, want) in [
                            (BinaryOp::<$t, $t>::$m(&Add, x, y), a + b),
                            (BinaryOp::<$t, $t>::$m(&Sub, x, y), a - b),
                            (BinaryOp::<$t, $t>::$m(&Mul, x, y), a * b),
                        ] {
                            for g in got {
                                if !cfg!(feature = "strict-math") && g == 0. && want == 0. {
                                    continue;
                                }
                                $same(g, want);
                            }
                        }
                        for (got, want) in [
                            (BinaryOp::<$t, $t>::$m(&Div::default(), x, y), a / b),
                            (Fma::default().$m(x, y, z), a.mul_add(b, c)),
                            (Neg.$m(x), -a),
                        ] {
                            for g in got {
                                $same(g, want);
                            }
                        }
                        for g in x.mul_add(y, z).into_buffer() {
                            $same(g, a.mul_add(b, c));
                        }
                    }
                }};
            }
            width!(Simd128, vector128, 16 / size_of::<$t>());
            width!(Simd256, vector256, 32 / size_of::<$t>());
            width!(Simd512, vector512, 64 / size_of::<$t>());
            let (a, b, c) = (
                black_box(1.0 as $t + <$t>::EPSILON),
                black_box(1.0 as $t - <$t>::EPSILON),
                black_box(-1.0 as $t),
            );
            assert_eq!(FusedMulAdd::mul_add(a, b, c), -<$t>::EPSILON * <$t>::EPSILON);
            assert_eq!(a * b + c, 0.0);
            assert_eq!(Fma::default().scalar(<$t>::MAX, 2.0, -<$t>::MAX), <$t>::MAX);
        }};
    }
    run!(
        f32,
        u32,
        same32,
        [
            0.0,
            -0.0,
            1.0,
            -1.0,
            1.5,
            -3.0,
            f32::from_bits(1),
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7f800001)
        ]
    );
    run!(
        f64,
        u64,
        same64,
        [
            0.0,
            -0.0,
            1.0,
            -1.0,
            1.5,
            -3.0,
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(0x7ff0000000000001)
        ]
    );
    let mut state = 0x123456789abcdef0u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for _ in 0..20_000 {
        let (a, b, c) = (next(), next(), next());
        let (a32, b32, c32) = (
            f32::from_bits(a as u32),
            f32::from_bits(b as u32),
            f32::from_bits(c as u32),
        );
        same32(Fma::default().scalar(a32, b32, c32), a32.mul_add(b32, c32));
        let (a64, b64, c64) = (f64::from_bits(a), f64::from_bits(b), f64::from_bits(c));
        same64(Fma::default().scalar(a64, b64, c64), a64.mul_add(b64, c64));
    }
}

#[test]
fn smaller_vector_override_is_inherited_and_outputs_keep_input_count() {
    struct Custom {
        calls: Cell<usize>,
    }
    impl BinaryOp<u32> for Custom {
        type Output = u8;
        fn scalar(&self, a: u32, b: u32) -> u8 {
            (a + b) as u8
        }
        fn vector128(&self, a: Simd128<u32>, b: Simd128<u32>) -> [u8; 4] {
            self.calls.set(self.calls.get() + 1);
            let a = a.into_buffer();
            let b = b.into_buffer();
            core::array::from_fn(|i| (a[i] + b[i]) as u8)
        }
    }
    let op = Custom { calls: Cell::new(0) };
    assert_eq!(op.vector512(Simd512::splat(120), Simd512::splat(10)), [130; 16]);
    assert_eq!(op.calls.get(), 4);
    op.calls.set(0);
    assert_eq!(op.vector256(Simd256::splat(2), Simd256::splat(3)), [5; 8]);
    assert_eq!(op.calls.get(), 2);
    let x = Simd512::splat(I2x16::splat(-2));
    let product: [I4x16; 16] = Mul.vector512(x, x);
    assert!(product.iter().all(|v| v.lanes() == [4; 16]));
    struct Scale(f32);
    impl UnaryOp<f32> for Scale {
        type Output = f32;
        fn scalar(&self, v: f32) -> f32 {
            v * self.0
        }
    }
    assert_eq!(Scale(3.0).vector256(Simd256::splat(2.0)), [6.0; 8]);
}

#[test]
fn integer_panics_and_overflow_policy_are_not_replaced_by_vector_defaults() {
    macro_rules! compare { ($name:ident,$a:expr,$b:expr,$token:tt) => {{
        let a=black_box($a);let b=black_box($b);
        let scalar=catch_unwind(AssertUnwindSafe(||a $token b));
        let vector=catch_unwind(AssertUnwindSafe(||<$name>::default().vector512(Simd512::splat(a),Simd512::splat(b))));
        assert_eq!(scalar.is_err(),vector.is_err());
        if let (Ok(want),Ok(got))=(scalar,vector){assert!(got.iter().all(|&x|x==want));}
    }}; }
    compare!(Add,u32::MAX,1u32,+);
    compare!(Sub,0u32,1u32,-);
    compare!(Mul,i32::MAX,2i32,*);
    compare!(Div,1u32,0u32,/);
    compare!(Div,i32::MIN,-1i32,/);
    compare!(Shl,1u32,32u32,<<);
    compare!(Shr,1u32,32u32,>>);
}

#[test]
fn contiguous_cascade_tails_and_independent_addresses_match_scalar() {
    let guard = -98765.0f32;
    let mut cases = 0;
    for n in 0..130 {
        for ao in [0, 1, 3, 8, 15] {
            for bo in [0, 2, 7, 15] {
                for od in [0, 1, 4, 15] {
                    let a: Vec<_> = (0..n + ao).map(|i| (i % 23) as f32 - 11.0).collect();
                    let b: Vec<_> = (0..n + bo).map(|i| (i % 7) as f32 - 3.0).collect();
                    let mut out = vec![guard; od + n + 9];
                    let aa = Global::from(&a[ao..]);
                    let bb = Global::from(&b[bo..]);
                    // One handle is written across direct reads of the vector, so it descends
                    // from the allocation through the vector's own pointer, not from a reborrow.
                    let dd = Global::new_mut(out.as_mut_ptr().wrapping_add(od));
                    unsafe {
                        let layout = Contiguous::new(n);
                        RawTensor::new(aa, layout).map2(&RawTensor::new(bb, layout), &RawTensor::new(dd, layout), &Add);
                    }
                    for i in 0..n {
                        same32(out[od + i], a[ao + i] + b[bo + i]);
                    }
                    assert!(out[..od].iter().chain(&out[od + n..]).all(|&x| x == guard));
                    unsafe {
                        let layout = Contiguous::new(n);
                        RawTensor::new(aa, layout).map3(
                            &RawTensor::new(bb, layout),
                            &RawTensor::new(aa, layout),
                            &RawTensor::new(dd, layout),
                            &Fma::default(),
                        );
                    }
                    for i in 0..n {
                        same32(out[od + i], a[ao + i].mul_add(b[bo + i], a[ao + i]));
                    }
                    unsafe {
                        let layout = Contiguous::new(n);
                        RawTensor::new(aa, layout).map(&RawTensor::new(dd, layout), &Neg);
                    }
                    for i in 0..n {
                        same32(out[od + i], -a[ao + i]);
                    }
                    assert!(out[..od].iter().chain(&out[od + n..]).all(|&x| x == guard));
                    cases += 1;
                }
            }
        }
    }
    unsafe {
        let layout = Contiguous::new(0);
        RawTensor::new(Global::from(core::ptr::null::<f32>()), layout).map2(
            &RawTensor::new(Global::from(core::ptr::null::<f32>()), layout),
            &RawTensor::new(Global::from(core::ptr::null_mut::<f32>()), layout),
            &Add,
        );
    }
    println!("CONTIGUOUS_OP_CASES_PASS cases={cases} active_bytes={ACTIVE_SIMD_BYTES}");
}

#[test]
fn contiguous_type_changes_preserve_widened_output_and_narrowing_guards() {
    struct Less;
    impl BinaryOp<f32> for Less {
        type Output = u8;
        fn scalar(&self, a: f32, b: f32) -> u8 {
            u8::from(a < b)
        }
    }
    for n in 0..130 {
        let a: Vec<_> = (0..n).map(|i| i as f32 - 3.0).collect();
        let b = vec![7.0; n];
        let mut out = vec![0xa5; n + 2];
        unsafe {
            let layout = Contiguous::new(n);
            RawTensor::new(Global::from(&a[..]), layout).map2(
                &RawTensor::new(Global::from(&b[..]), layout),
                &RawTensor::new(Global::from(&mut out[1..]), layout),
                &Less,
            );
        }
        assert_eq!(out[0], 0xa5);
        assert_eq!(out[n + 1], 0xa5);
        for i in 0..n {
            assert_eq!(out[i + 1], u8::from(a[i] < b[i]));
        }
        let x = vec![I2x16::splat(-2); n];
        let y = vec![I2x16::splat(-1); n];
        let mut z = vec![I4x16::splat(7); n + 2];
        unsafe {
            let layout = Contiguous::new(n);
            RawTensor::new(Global::from(&x[..]), layout).map2(
                &RawTensor::new(Global::from(&y[..]), layout),
                &RawTensor::new(Global::from(&mut z[1..]), layout),
                &Mul,
            );
        }
        assert_eq!(z[0].lanes(), [7; 16]);
        assert_eq!(z[n + 1].lanes(), [7; 16]);
        assert!(z[1..n + 1].iter().all(|v| v.lanes() == [2; 16]));
    }
}

#[test]
fn traversal_starts_at_selected_width_and_descends_once() {
    struct Trace {
        counts: [Cell<usize>; 4],
    }
    impl BinaryOp<f32> for Trace {
        type Output = f32;
        fn scalar(&self, a: f32, b: f32) -> f32 {
            self.counts[0].set(self.counts[0].get() + 1);
            a + b
        }
        fn vector128(&self, a: Simd128<f32>, b: Simd128<f32>) -> [f32; 4] {
            self.counts[1].set(self.counts[1].get() + 1);
            (a + b).into_buffer()
        }
        fn vector256(&self, a: Simd256<f32>, b: Simd256<f32>) -> [f32; 8] {
            self.counts[2].set(self.counts[2].get() + 1);
            (a + b).into_buffer()
        }
        fn vector512(&self, a: Simd512<f32>, b: Simd512<f32>) -> [f32; 16] {
            self.counts[3].set(self.counts[3].get() + 1);
            (a + b).into_buffer()
        }
    }
    for n in 0..130 {
        let op = Trace {
            counts: core::array::from_fn(|_| Cell::new(0)),
        };
        let a = vec![1.0; n];
        let mut d = vec![0.0; n];
        unsafe {
            let layout = Contiguous::new(n);
            RawTensor::new(Global::from(&a[..]), layout).map2(
                &RawTensor::new(Global::from(&a[..]), layout),
                &RawTensor::new(Global::from(&mut d[..]), layout),
                &op,
            );
        }
        let mut remaining = n;
        let mut want = [0; 4];
        for (slot, bytes) in [(3, 64), (2, 32), (1, 16)] {
            if ACTIVE_SIMD_BYTES >= bytes {
                want[slot] = remaining / (bytes / 4);
                remaining %= bytes / 4;
            }
        }
        want[0] = remaining;
        assert_eq!(op.counts.map(|n| n.get()), want);
        assert_eq!(d, vec![2.0; n]);
    }
}
