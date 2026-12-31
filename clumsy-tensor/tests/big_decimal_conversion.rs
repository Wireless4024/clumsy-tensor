use clumsy_compute::{
    BigDecimal,
    BigInteger,
    Cast,
    DecimalCastError,
};
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
    TensorError,
    operation::creation,
};
#[path = "../../clumsy-compute/tests/support/big_decimal_conversion_fixtures.rs"]
mod fixtures;
macro_rules! width {($module:ident,$limbs:literal)=>{mod $module {
use super::*;
type Decimal=BigDecimal<$limbs>;
async fn check(device:Device)->Result<()> {
    let f32_cases=fixtures::imports32::<$limbs>();let f64_cases=fixtures::imports64::<$limbs>();let export_cases=fixtures::exports::<$limbs>();
    let f32_values:Vec<_>=f32_cases.iter().map(|(bits,_)|f32::from_bits(*bits)).collect();
    let f64_values:Vec<_>=f64_cases.iter().map(|(bits,_)|f64::from_bits(*bits)).collect();
    for (shape,strides,offset) in [(vec![128],vec![1],0),(vec![2,3,4],vec![17,5,1],1),(vec![2,3],vec![0,0],7)] {
        let layout=DynLayout::strided(&shape,&strides)?;
        let source32=Tensor::from_slice_on(&f32_values,&[128],&device).await?.view(layout.clone(),offset)?;
        let source64=Tensor::from_slice_on(&f64_values,&[128],&device).await?.view(layout.clone(),offset)?;
        let expected=|i:usize| {let mut index=i;let mut at=offset;for axis in (0..shape.len()).rev() {at+=(index%shape[axis])*strides[axis];index/=shape[axis];}at};
        for (source,cases) in [(&source32,f32_cases.iter().map(|(_,v)|*v).collect::<Vec<_>>()),(&source64,f64_cases.iter().map(|(_,v)|*v).collect::<Vec<_>>())] {
            let output=source.to_dtype(<Decimal as clumsy_compute::Scalar>::DTYPE).await?.to_device(&Device::Cpu).await?;
            for (i,value) in output.as_slice::<Decimal>()?.iter().enumerate() {
                assert_eq!(value.coefficient(),cases[expected(i)].coefficient());assert_eq!(value.scale(),cases[expected(i)].scale());
            }
        }
    }
    let decimals:Vec<_>=export_cases.iter().map(|(value,_,_)|*value).collect();
    let source=Tensor::from_slice_on(&decimals,&[decimals.len()],&device).await?;
    for (shape,strides,offset) in [(vec![decimals.len()],vec![1],0),(vec![2,3,4],vec![17,5,1],1),(vec![2,3],vec![0,0],7)] {
        let view=source.view(DynLayout::strided(&shape,&strides)?,offset)?;
        let output32=view.to_dtype(DType::F32).await?.to_device(&Device::Cpu).await?;
        let output64=view.to_dtype(DType::F64).await?.to_device(&Device::Cpu).await?;
        for i in 0..view.numel() {
            let mut index=i;let mut at=offset;
            for axis in (0..shape.len()).rev() {at+=(index%shape[axis])*strides[axis];index/=shape[axis];}
            let (_,bits32,bits64)=export_cases[at];
            assert_eq!(output32.as_slice::<f32>()?[i].to_bits(),bits32);
            assert_eq!(output64.as_slice::<f64>()?[i].to_bits(),bits64);
        }
    }
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let view = Tensor::from_slice_on(&[bad, 1., bad, bad], &[4], &device).await?
            .view(DynLayout::strided(&[2, 2], &[0, 2])?, 1)?;
        let error = view.to_dtype(<Decimal as clumsy_compute::Scalar>::DTYPE).await.unwrap_err();
        assert!(matches!(error.downcast_ref::<TensorError>(),
            Some(TensorError::DecimalCast {index: 1, reason: DecimalCastError::NonFinite, ..})));
    }
    // A checked failure must leave the device usable.
    let source=Tensor::from_slice_on(&[1.25f64],&[],&device).await?;
    let decimal=source.to_dtype(<Decimal as clumsy_compute::Scalar>::DTYPE).await?;
    assert_eq!(decimal.to_device(&Device::Cpu).await?.as_slice::<Decimal>()?[0],1.25f64.try_conv::<Decimal>()?);
    {
        use clumsy_tensor::autograd::{self,ConstantOutputs};
        let source=source.with_grad()?;
        let decimal=source.to_dtype(<Decimal as clumsy_compute::Scalar>::DTYPE).await?;
        let loss=decimal.sqr().await?;
        let grad=autograd::grad_graph(&loss,&[&source]).await?;
        assert_eq!(grad[0].to_device(&Device::Cpu).await?.as_slice::<f64>()?[0],2.5);
        let second=autograd::grad(&grad[0],&[&source]).await?;
        assert_eq!(second[0].to_device(&Device::Cpu).await?.as_slice::<f64>()?[0],2.);
        let direction=Tensor::from_slice_on(&[0.75f64],&[],&device).await?;
        let tangent=autograd::jvp(&[&loss],&[&source],&[&direction],ConstantOutputs::Reject).await?;
        assert_eq!(tangent[0].to_device(&Device::Cpu).await?.as_slice::<Decimal>()?[0],1.875f64.try_conv::<Decimal>()?);
        let x=Tensor::from_slice_on(&[1.25f64.try_conv::<Decimal>()?],&[],&device).await?.with_grad()?;
        let y=x.to_dtype(DType::F64).await?.sqr().await?;
        assert_eq!(autograd::grad(&y,&[&x]).await?[0].to_device(&Device::Cpu).await?.as_slice::<Decimal>()?[0],2.5f64.try_conv::<Decimal>()?);
        let direction=direction.to_dtype(<Decimal as clumsy_compute::Scalar>::DTYPE).await?;
        let tangent=autograd::jvp(&[&y],&[&x],&[&direction],ConstantOutputs::Reject).await?;
        assert_eq!(tangent[0].to_device(&Device::Cpu).await?.as_slice::<f64>()?[0],1.875);
    }
    let empty=Tensor::from_slice_on(&[] as &[f64],&[0],&device).await?.to_dtype(<Decimal as clumsy_compute::Scalar>::DTYPE).await?;
    assert_eq!(empty.to_dtype(DType::F32).await?.numel(),0);
    println!("DECIMAL{}_CONVERSION_PASS device={device:?} imports=128+128 exports={} checked_failure_recovered=true",32*($limbs+1),export_cases.len()*2);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_conversions()->Result<()> {check(Device::Cpu).await}
}};}
width!(decimal128, 3);
width!(decimal512, 15);

type Short = BigDecimal<3>;
type Wide = BigDecimal<15>;

#[clumsy_tensor::test]
async fn direct_width_and_integer_casts_follow_logical_order() -> Result<()> {
    let values = Tensor::from_slice(&[0u64, u64::MAX, 9007199254740993], &[3])?
        .view(DynLayout::strided(&[2, 2], &[0, 1])?, 1)?;
    let short = values.to_dtype(DType::DECIMAL128).await?;
    let wide = short.transpose(0, 1)?.to_dtype(DType::DECIMAL512).await?;
    assert_eq!(wide.get::<Wide>(&[1, 0])?, "9007199254740993".parse()?);
    let ints = wide.to_dtype(DType::U64).await?;
    assert_eq!(
        ints.as_slice::<u64>()?,
        &[u64::MAX, u64::MAX, 9007199254740993, 9007199254740993]
    );

    let tie = "1.0000000000000000000000000015".parse::<Wide>()?;
    let overflow = Wide::from_parts(BigInteger::from(10i128.pow(30)), i32::MIN);
    let data = Tensor::from_slice(&[tie, overflow, Wide::ONE, Wide::ZERO], &[2, 2])?.transpose(0, 1)?;
    let error = data.to_dtype(DType::DECIMAL128).await.unwrap_err();
    assert_eq!(
        error.downcast_ref::<TensorError>(),
        Some(&TensorError::DecimalCast {
            from: DType::DECIMAL512,
            to: DType::DECIMAL128,
            index: 2,
            reason: DecimalCastError::Overflow,
        })
    );
    let rounded = data.narrow(0, 0, 1)?.to_dtype(DType::DECIMAL128).await?;
    assert_eq!(
        rounded.as_slice::<Short>()?,
        &["1.000000000000000000000000002".parse()?, Short::ONE]
    );
    let fractional = rounded.transpose(0, 1)?.to_dtype(DType::I64).await.unwrap_err();
    assert_eq!(
        fractional.downcast_ref::<TensorError>(),
        Some(&TensorError::DecimalCast {
            from: DType::DECIMAL128,
            to: DType::I64,
            index: 0,
            reason: DecimalCastError::Fractional,
        })
    );
    let negative = Tensor::from_slice(&[0i64, i64::MIN], &[2])?
        .to_dtype(DType::DECIMAL512)
        .await?;
    let error = negative.to_dtype(DType::U8).await.unwrap_err();
    assert!(matches!(
        error.downcast_ref::<TensorError>(),
        Some(TensorError::DecimalCast {
            index: 1,
            reason: DecimalCastError::Overflow,
            ..
        })
    ));
    assert_eq!(negative.to_dtype(DType::I64).await?.as_slice::<i64>()?, &[0, i64::MIN]);
    let empty = Tensor::from_slice::<Wide>(&[], &[0, 2])?
        .to_dtype(DType::DECIMAL128)
        .await?;
    assert_eq!(empty.to_dtype(DType::I8).await?.shape(), [0, 2]);
    Ok(())
}

#[clumsy_tensor::test]
async fn width_casts_convert_real_derivatives_but_not_integer_outputs() -> Result<()> {
    use clumsy_tensor::autograd::{
        self,
        ConstantOutputs,
    };
    let x = Tensor::from_slice(&["1.00000000000000000001".parse::<Short>()?], &[])?.with_grad()?;
    let y = x.to_dtype(DType::DECIMAL512).await?.sqr().await?;
    let gradient = autograd::grad_graph(&y, &[&x]).await?;
    assert_eq!(gradient[0].get::<Short>(&[])?, "2.00000000000000000002".parse()?);
    assert_eq!(
        autograd::grad(&gradient[0], &[&x]).await?[0].get::<Short>(&[])?,
        2u8.conv()
    );
    let direction = Tensor::from_slice(&[Short::ONE], &[])?;
    let tangent = autograd::jvp(&[&y], &[&x], &[&direction], ConstantOutputs::Reject).await?;
    assert_eq!(tangent[0].get::<Wide>(&[])?, "2.00000000000000000002".parse()?);
    let series = autograd::taylor(
        &[&y],
        &[&x],
        &[&[&direction, &creation::scalar_like(&x, 0).await?]],
        ConstantOutputs::Reject,
    )
    .await?;
    assert_eq!(series[2][0].get::<Wide>(&[])?, Wide::ONE);
    let error = x.to_dtype(DType::I32).await.unwrap_err();
    assert!(matches!(
        error.downcast_ref::<TensorError>(),
        Some(TensorError::BackwardNotSupported { .. })
    ));
    Ok(())
}

#[clumsy_tensor::test]
async fn the_same_routine_keeps_a_decimal_unit_past_f64_precision() -> Result<()> {
    async fn unit(x: &Tensor) -> Result<Tensor> {
        let one = creation::scalar_like(x, 1).await?;
        x.add(&one).await?.sub(x).await
    }
    let binary = Tensor::from_slice(&[1e16f64], &[])?;
    assert_eq!(unit(&binary).await?.get::<f64>(&[])?, 0.);
    let short = binary.to_dtype(DType::DECIMAL128).await?;
    let wide = binary.to_dtype(DType::DECIMAL512).await?;
    assert_eq!(unit(&short).await?.get::<Short>(&[])?, Short::ONE);
    assert_eq!(unit(&wide).await?.get::<Wide>(&[])?, Wide::ONE);
    Ok(())
}
