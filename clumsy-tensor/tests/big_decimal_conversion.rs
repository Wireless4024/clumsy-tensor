use clumsy_compute::{
    BigDecimal,
    Cast,
};
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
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
    let bad=Tensor::from_slice_on(&[f64::NAN,1.,2.,f64::INFINITY],&[4],&device).await?
        .view(DynLayout::strided(&[2],&[2])?,1)?;
    let error=bad.to_dtype(<Decimal as clumsy_compute::Scalar>::DTYPE).await.expect_err("nonfinite input must fail");
    assert!(matches!(error.downcast_ref::<clumsy_tensor::TensorError>(),
        Some(clumsy_tensor::TensorError::DecimalCast {index:1,..})));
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
