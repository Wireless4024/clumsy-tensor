//! Tensor entry, metadata and device coverage for the imported value operations.
use clumsy_compute::{
    Cast,
    ops::*,
};
use clumsy_tensor::TensorMut;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::{
    BF16,
    Device,
    F8E4M3FN,
    F8E5M2,
    F16,
    Result,
    Tensor,
};

fn close(a: f64, b: f64, exact: bool, epsilon: f64) {
    if a.is_nan() || b.is_nan() {
        assert!(a.is_nan() && b.is_nan());
        return;
    }
    if a == 0. && b == 0. {
        assert_eq!(a.is_sign_negative(), b.is_sign_negative());
        return;
    }
    if exact || !a.is_finite() || !b.is_finite() {
        assert_eq!(a, b);
    } else {
        assert!((a - b).abs() <= epsilon * b.abs().max(1e-30), "{a:e} != {b:e}");
    }
}
async fn check(device: &Device) -> Result<()> {
    macro_rules! op {($ty:ty,$eps:expr,$source:ident,$input:ident;$($op:expr),+)=>{$({
        let op=$op;
        let output=$input.apply(op).await?.to_device(&Device::Cpu).await?;
        let actual=output.as_slice::<$ty>()?;
        for (&x,&y) in $source.iter().zip(actual.iter()) {
            let expected:$ty=op.scalar(x);
            close(y.conv::<f64>(),expected.conv::<f64>(),false,$eps);
        }
        assert_eq!(output.dtype(),$input.dtype());
    })+};}
    macro_rules! dtype {($ty:ty,$eps:expr)=>{{
        let source:Vec<$ty>=(0..1027).map(|i|(0.125f32+(i%61) as f32*0.125).conv()).collect();
        let cpu=Tensor::from_slice(&source,&[1027])?;
        let input=cpu.to_device(device).await?;
        op!($ty,$eps,source,input;Identity,Neg,Abs,Sqr,Relu,Sign,Ceil,Floor,Round::default(),Sqrt(Policy::Full),Rsqrt(Policy::Full),Recip::default(),Exp,Log,
            Sigmoid::new(SigmoidVariant::Accurate),Silu::new(SiluVariant::Accurate),Tanh::new(TanhVariant::Accurate));
        // Both pointer misalignment and a genuine strided source.
        let view=input.view(clumsy_tensor::DynLayout::strided(&[17],&[3])?,1)?;
        let got=view.apply(Exp).await?.to_device(&Device::Cpu).await?;
        for (i,&y) in got.as_slice::<$ty>()?.iter().enumerate() {
            close(y.conv::<f64>(),Exp.scalar(source[1+3*i]).conv::<f64>(),false,$eps);
        }
    }};}
    dtype!(f32, 2e-6);
    dtype!(f64, 3e-14);
    dtype!(F16, 0.002);
    dtype!(BF16, 0.016);
    // Native FP8 unary exports are limited to polynomials and uniform powers.
    if matches!(device, Device::Cpu) {
        dtype!(F8E4M3FN, 0.25);
        dtype!(F8E5M2, 0.5);
    }
    // The optional vendor backend also feeds these FP64 leaves and their compositions.
    let source = [
        -12f64,
        -3.,
        -0.1,
        -0.,
        0.,
        0.1,
        0.75,
        1.,
        2.,
        8.,
        26.,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    let input = Tensor::from_slice(&source, &[source.len()])?.to_device(device).await?;
    op!(f64,3e-14,source,input;Sin,Cos,Erf,NormCdf,Elu(1.25f64),UPowf(1.25f64));
    // Selected F32 vendor leaves also supply F16/BF16 working-precision evaluation.
    macro_rules! selected_math {($ty:ty,$eps:expr)=>{{
        let source:Vec<$ty>=[-12f32,-3.,-0.1,-0.,0.,0.1,0.75,1.,2.,8.,26.,
            f32::from_bits(1),-f32::from_bits(1),f32::INFINITY,f32::NEG_INFINITY,f32::NAN]
            .into_iter().map(|x|x.conv()).collect();
        let input=Tensor::from_slice(&source,&[source.len()])?.to_device(device).await?;
        op!($ty,$eps,source,input;Exp,Erf,NormCdf,Log,Elu(1.25f32),UPowf(1.75f32),UPowf(3.0f32));
    }};}
    selected_math!(f32, 2e-6);
    selected_math!(F16, 0.002);
    selected_math!(BF16, 0.016);
    let x = Tensor::from_slice(&[-1f32, -0., 0., 1., f32::INFINITY, f32::NAN], &[6])?
        .to_device(device)
        .await?;
    let sine = x.apply(Sin).await?.to_device(&Device::Cpu).await?;
    let cosine = x.apply(Cos).await?.to_device(&Device::Cpu).await?;
    assert_eq!(sine.as_slice::<f32>()?[1].to_bits(), (-0f32).to_bits());
    assert_eq!(cosine.as_slice::<f32>()?[2], 1.);
    assert!(sine.as_slice::<f32>()?[4].is_nan());
    let nan = Tensor::from_slice(&[f32::from_bits(0x7fa1_2345), -0.], &[2])?
        .to_device(device)
        .await?;
    let neg = nan.apply(Neg).await?.to_device(&Device::Cpu).await?;
    assert_eq!(neg.as_slice::<f32>()?[0].to_bits(), 0xffa1_2345);
    assert_eq!(neg.as_slice::<f32>()?[1].to_bits(), 0);
    assert!(
        Tensor::from_slice(&[1u32], &[1])?
            .to_device(device)
            .await?
            .apply(Exp)
            .await
            .is_err()
    );
    // Policy must cross the same contiguous/strided kernel ABI as the values.
    macro_rules! roots {
        ($ty:ty,$eps:expr) => {{
            let source = vec![
                0. as $ty,
                -0.,
                -1.,
                1.,
                2.,
                3.,
                5.,
                7.,
                11.,
                <$ty>::from_bits(1),
                <$ty>::MIN_POSITIVE,
                <$ty>::MAX,
                <$ty>::INFINITY,
                <$ty>::NEG_INFINITY,
                <$ty>::NAN,
            ];
            for stride in [1, 3] {
                let backing: Vec<_> = source.iter().flat_map(|&x| core::iter::repeat_n(x, stride)).collect();
                let base = Tensor::from_slice(&backing, &[backing.len()])?
                    .to_device(device)
                    .await?;
                let input = base.view(clumsy_tensor::DynLayout::strided(&[source.len()], &[stride])?, 0)?;
                let full = input.apply(Rsqrt(Policy::Full)).await?.to_device(&Device::Cpu).await?;
                let approx = input
                    .apply(Rsqrt(Policy::Approx))
                    .await?
                    .to_device(&Device::Cpu)
                    .await?;
                for (output, eps) in [(&full, $eps), (&approx, 2e-6)] {
                    for (&x, &y) in source.iter().zip(output.as_slice::<$ty>()?.iter()) {
                        let expected = Rsqrt(Policy::Full).scalar(x);
                        close(y as f64, expected as f64, false, eps);
                    }
                }
                #[cfg(feature = "cuda")]
                if size_of::<$ty>() == 8 && matches!(device, Device::Cuda(_)) {
                    assert!(
                        full.as_slice::<$ty>()?[4..9]
                            .iter()
                            .zip(&approx.as_slice::<$ty>()?[4..9])
                            .any(|(a, b)| a.to_bits() != b.to_bits()),
                        "F64 Approx must select the distinct hardware seed"
                    );
                }
            }
        }};
    }
    roots!(f32, 2e-6);
    roots!(f64, 3e-14);
    device.synchronize().await?;
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_unary_catalogue_and_strides() -> Result<()> {
    check(&Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA; run explicitly with --ignored"]
async fn cuda_unary_catalogue_and_strides() -> Result<()> {
    check(&Device::cuda(0)?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP and a native pointwise artifacts; run explicitly with --ignored"]
async fn hip_unary_catalogue_and_strides() -> Result<()> {
    check(&Device::hip(0)?).await
}
#[cfg(all(feature = "cuda", not(feature = "vendor-math")))]
#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA device"]
async fn cuda_sin_cos_keep_one_ulp_and_special_values_on_dense_and_strided_inputs() {
    use clumsy_tensor::DynLayout;
    let device = Device::cuda(0).unwrap();
    let mut values = vec![
        0.0f32,
        -0.0,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        125.0,
        -125.0,
        f32::MAX,
        -f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    values.extend((0..=131072).map(|i| -125.0 + 250.0 * (i as f32 / 131072.0)));
    for i in -160..=160 {
        let center = (i as f64 * core::f64::consts::FRAC_PI_4) as f32;
        for delta in -4i32..=4 {
            values.push(f32::from_bits(center.to_bits().wrapping_add_signed(delta)));
        }
    }
    let mut state = 44u32;
    for _ in 0..65536 {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        values.push(f32::from_bits(state));
    }
    for stride in [1, 2] {
        let backing: Vec<_> = values
            .iter()
            .flat_map(|&x| core::iter::once(x).chain(core::iter::repeat_n(777.0, stride - 1)))
            .collect();
        let base = Tensor::from_slice_on(&backing, &[backing.len()], &device)
            .await
            .unwrap();
        let input = base
            .view(DynLayout::strided(&[values.len()], &[stride]).unwrap(), 0)
            .unwrap();
        for cosine in [false, true] {
            let output = if cosine {
                input.apply(Cos).await.unwrap()
            } else {
                input.apply(Sin).await.unwrap()
            };
            let output = output.to_device(&Device::Cpu).await.unwrap();
            for (&x, &got) in values.iter().zip(output.as_slice::<f32>().unwrap().iter()) {
                let want = if cosine {
                    (x as f64).cos() as f32
                } else {
                    (x as f64).sin() as f32
                };
                if want.is_nan() {
                    assert!(got.is_nan());
                    continue;
                }
                assert!(
                    got.is_finite()
                        && got.is_sign_negative() == want.is_sign_negative()
                        && got.to_bits().abs_diff(want.to_bits()) <= 1,
                    "cosine={cosine} stride={stride} x={x:?} got={got:?} want={want:?}"
                );
                if want == 0.0 {
                    assert_eq!(got.to_bits(), want.to_bits());
                }
            }
        }
    }
}

#[cfg(all(feature = "cuda", not(feature = "vendor-math")))]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA; run explicitly with --ignored"]
async fn cuda_exp_keeps_bounded_polynomial_bits_and_rounding_boundaries() -> Result<()> {
    let device = Device::cuda(0)?;
    let mut values = vec![-0.0f32, 0.0, f32::from_bits(1), -f32::from_bits(1)];
    values.extend((0..=131072).map(|i| -87.0 + 175.0 * (i as f32 / 131072.0)));
    for exponent in -126..=127 {
        let center = ((exponent as f64 + 0.5) / core::f32::consts::LOG2_E as f64) as f32;
        for delta in -2..=2 {
            let x = f32::from_bits(center.to_bits().wrapping_add_signed(delta));
            if (-87.0..=88.0).contains(&x) {
                values.push(x);
            }
        }
    }
    for stride in [1, 2] {
        let backing: Vec<_> = values
            .iter()
            .flat_map(|&x| core::iter::once(x).chain(core::iter::repeat_n(777.0, stride - 1)))
            .collect();
        let input = Tensor::from_slice_on(&backing, &[backing.len()], &device)
            .await?
            .view(clumsy_tensor::DynLayout::strided(&[values.len()], &[stride])?, 0)?;
        let output = input.apply(Exp).await?.to_device(&Device::Cpu).await?;
        for (&x, &actual) in values.iter().zip(output.as_slice::<f32>()?.iter()) {
            let expected = clumsy_compute::math::exp_f32_bounded(x);
            assert_eq!(actual.to_bits(), expected.to_bits(), "stride={stride} x={x:?}");
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA; run explicitly with --ignored"]
async fn cuda_narrow_encodings_and_wide_special_values() -> Result<()> {
    let device = Device::cuda(0)?;
    macro_rules! operations {($ty:ty,$input:ident,$source:ident,$budget:expr;$($op:expr),+)=>{$({
        let op=$op;
        let output=$input.apply(op).await?.to_device(&Device::Cpu).await?;
        let output=output.as_slice::<$ty>()?;
        for (&x,&actual) in $source.iter().zip(output.iter()) {
            let expected:$ty=op.scalar(x);
            let a=actual.conv::<f64>();let b=expected.conv::<f64>();
            let exact=matches!(stringify!($op),"Identity"|"Neg"|"Abs");
            if exact {assert_eq!(actual.to_bits(),expected.to_bits(),"{} {}",stringify!($ty),stringify!($op));}
            else if b.is_nan() {assert!(a.is_nan());}
            else if !b.is_finite()||b==0. {assert_eq!(actual.to_bits(),expected.to_bits(),"{} {} input={:?}",stringify!($ty),stringify!($op),x);}
            else {assert!(a.is_finite()&&a!=0.&&actual.to_bits().abs_diff(expected.to_bits()) as u64<=$budget,
                "{} {} input={:?} GPU={:?} CPU={:?}",stringify!($ty),stringify!($op),x,actual,expected);}
        }
    })+};}
    macro_rules! narrow {($ty:ty,$bits:ty,$count:expr)=>{{
        let source:Vec<$ty>=(0..$count).map(|x|<$ty>::from_bits(x as $bits)).collect();
        let input=Tensor::from_slice(&source,&[source.len()])?.to_device(&device).await?;
        operations!($ty,input,source,1;Identity,Neg,Abs,Sqr,Relu,Sign,Ceil,Floor,Round::default(),Sqrt(Policy::Full),Rsqrt(Policy::Full),Recip::default(),Exp,Log,
            Sigmoid::new(SigmoidVariant::Accurate),Silu::new(SiluVariant::Accurate),Tanh::new(TanhVariant::Accurate));
    }};}
    narrow!(F16, u16, 65536);
    narrow!(BF16, u16, 65536);
    macro_rules! wide {($ty:ty,$bits:ty,$sign:expr)=>{{
        let mut source=vec![0. as $ty,-0.,1.,-1.,2.5,-2.5,3.5,-3.5,<$ty>::INFINITY,<$ty>::NEG_INFINITY,<$ty>::NAN,32.,-32.,88.,-103.,700.,-745.];
        for bits in [1,2,3,$sign|1,$sign|2,$sign|3] {source.push(<$ty>::from_bits(bits as $bits));}
        // Full-domain CUDA dispatch must remain valid on both sides of each
        // bounded-core cutoff; direct bounded calls have no such fallback.
        for x in [-125. as $ty,-88.,-87.,-8.,8.,87.,88.,125.] {
            for bits in [x.to_bits()-1,x.to_bits(),x.to_bits()+1] {source.push(<$ty>::from_bits(bits));}
        }
        // Full exponent range, including the large-angle reduction fallback.
        for i in 0..4096 {
            let words=clumsy_compute::rng::block(991,5,i);
            let bits=if size_of::<$ty>()==4 {words[0] as u64} else {clumsy_compute::rng::join(words[0],words[1])};
            source.push(<$ty>::from_bits(bits as $bits));
        }
        let input=Tensor::from_slice(&source,&[source.len()])?.to_device(&device).await?;
        operations!($ty,input,source,8;Identity,Neg,Abs,Sqr,Relu,Sign,Ceil,Floor,Round::default(),Sqrt(Policy::Full),Rsqrt(Policy::Full),Recip::default(),Exp,Log,
            Sigmoid::new(SigmoidVariant::Accurate),Silu::new(SiluVariant::Accurate),Tanh::new(TanhVariant::Accurate),Sin,Cos);
    }};}
    wide!(f32, u32, 0x8000_0000u64);
    wide!(f64, u64, 0x8000_0000_0000_0000u64);
    device.synchronize().await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn exp_f32_backward_uses_the_actual_output() -> Result<()> {
    let variable = TensorMut::from_slice(&[0f32, 1., -1.], &[3])?
        .into_tensor()
        .with_grad()?;
    let output = variable.apply(Exp).await?;
    let mut gradients = clumsy_tensor::GradStore::new();
    gradients.accumulate(&output.sum(.., false).await?, None).await?;
    assert_eq!(
        gradients.get(&variable).unwrap().unwrap().as_slice::<f32>()?,
        output.as_slice::<f32>()?
    );
    assert!(
        backward(&variable.silu().await?, None, BackwardMode::Detached)
            .await?
            .get(&variable)
            .unwrap()
            .is_some()
    );
    Ok(())
}
