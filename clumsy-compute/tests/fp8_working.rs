//! Working-type regression: do not confuse a chosen FP8 arithmetic precision
//! with an explicit request to convert stored values to F16.
use clumsy_compute::{
    Cast,
    Division,
    F8E4M3FN,
    F8E4M3FNx2,
    F8E5M2,
    F8E5M2x2,
    F16,
    ops::*,
};

#[test]
fn fp8_unaries_and_powers_round_from_the_selected_working_type() {
    macro_rules! unary {($compare:expr,$x:expr,$input:expr;$($op:expr),+)=>{$({let op=$op;$compare(op.scalar($x),op.scalar($input),clumsy_compute::FP16_NATIVE,false);})+};}
    macro_rules! check {($ty:ty)=>{
        for bits in 0..=u8::MAX {
            let x=<$ty>::from_bits(bits);let input=x.to_f32();
            // Special mathematical infinities have dedicated existing tests.
            if !input.is_finite() || input==0.0 {continue;}
            let compare=|got:$ty,value:f32,half:bool,positive:bool| {
                let mut want:$ty=if half {F16::from_f32(value).conv()} else {value.conv()};
                if positive && want.to_bits()==0 && input>0.0 {want=<$ty>::from_bits(1);}
                assert!(got.to_bits()==want.to_bits() || got.is_nan()&&want.is_nan(),
                    "{} input={bits:02x} got={:?} expected={:?}",stringify!($ty),got,want);
            };
            unary!(compare,x,input;Ceil,Floor,Rsqrt(Policy::Full),Rsqrt(Policy::Approx),Exp,Log,Recip::default());
            for mode in [RoundMode::NearestEven,RoundMode::NearestAway,RoundMode::TowardZero,RoundMode::Up,RoundMode::Down] {unary!(compare,x,input;Round(mode));}
            for exponent in [-2.0f32,-0.5,0.0,0.5,1.0,3.0] {unary!(compare,x,input;UPowf(exponent));}
            for exponent in [0u32,1,2,3,17,u32::MAX] {unary!(compare,x,input;UPowi(exponent));}
            let op=Sigmoid::new(SigmoidVariant::Accurate);compare(op.scalar(x),op.scalar(input),clumsy_compute::FP16_NATIVE,false);
            let op=Silu::new(SiluVariant::Accurate);compare(op.scalar(x),op.scalar(input),clumsy_compute::FP16_NATIVE,true);
            let op=Tanh::new(TanhVariant::Accurate);compare(op.scalar(x),op.scalar(input),clumsy_compute::FP16_NATIVE,false);
            // Already-F32 evaluators must not acquire a new half round-trip.
            let op=Sigmoid::new(SigmoidVariant::Native);compare(op.scalar(x),op.scalar(input),false,false);
            let op=Silu::new(SiluVariant::Native);compare(op.scalar(x),op.scalar(input),false,false);
            let op=Tanh::new(TanhVariant::Native);compare(op.scalar(x),op.scalar(input),false,false);
            let op=Gelu::new(GeluVariant::Tanh);compare(op.scalar(x),op.scalar(input),false,false);
        }
    };}
    check!(F8E4M3FN);
    check!(F8E5M2);
}

#[test]
fn fp8_division_and_packed_widening_keep_the_selected_precision() {
    macro_rules! check {
        ($ty:ty,$pair:ty) => {
            for a in 0..=u8::MAX {
                for b in 0..=u8::MAX {
                    let (a, b) = (<$ty>::from_bits(a), <$ty>::from_bits(b));
                    let want: $ty = if clumsy_compute::FP16_NATIVE {
                        (a.conv::<F16>() / b.conv::<F16>()).conv()
                    } else {
                        (a.to_f32() / b.to_f32()).conv()
                    };
                    let got = a.div_full(b);
                    assert!(got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan());
                    let aa = <$pair>::from_lanes([a, b]);
                    let bb = <$pair>::from_lanes([b, a]);
                    for (got, want) in aa
                        .div_full(bb)
                        .lanes()
                        .into_iter()
                        .zip([a.div_full(b), b.div_full(a)])
                    {
                        assert!(got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan());
                    }
                    let widened = aa.conv::<[f32; 2]>();
                    for (got, want) in widened.into_iter().zip([a.to_f32(), b.to_f32()]) {
                        assert!(got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan());
                    }
                }
            }
        };
    }
    check!(F8E4M3FN, F8E4M3FNx2);
    check!(F8E5M2, F8E5M2x2);
}
