//! Bounded reference and cost probe for the scalar work behind special-function jets.
//! Timings include the Tensor call and synchronized result read; they are not throughput benchmarks.
use clumsy_compute::BigDecimal;
use clumsy_tensor::{
    DType,
    Device,
    Result,
    Tensor,
};
#[path = "common/decimal_fixture.rs"]
mod decimal_fixture;
use decimal_fixture::value;
macro_rules! width {($module:ident,$n:literal,$fixture:literal) => {mod $module {
use super::*;
type Decimal=BigDecimal<$n>;
pub async fn run(device:&Device)->Result<()> {
    let fixture:serde_json::Value=serde_json::from_str(include_str!($fixture))?;
    assert_eq!(fixture["precision"],Decimal::max_precision());
    let selected=std::env::var("CLUMSY_SPECIAL_COST_CASE").ok();
    assert!(selected.as_deref().is_none_or(|name|["gamma","zeta2","zeta3","zeta64"].contains(&name)),"unknown special cost case");
    let mut visited=0;
    let half="0.5".parse::<Decimal>()?;
    for (name,function,order,input) in [
        ("gamma","affine_gamma",0,"1.25".parse::<Decimal>()?),
        ("zeta2","deflated_zeta",2,half),
        ("zeta3","deflated_zeta",3,half),
        ("zeta64","deflated_zeta",64,half),
    ] {
        if selected.as_deref().map_or(name=="zeta64",|selected|selected!=name) {continue;}
        let case=fixture["cases"].as_array().unwrap().iter().find(|case|case["function"]==function).unwrap();
        let expected=value::<$n>(&case["local_coefficients"][order]);
        let x=Tensor::from_slice_on(&[input],&[],device).await?;
        let start=std::time::Instant::now();
        let y=if name=="gamma" {x.gamma().await?}else{x.zeta_coefficient(order as u32,true).await?};
        assert_eq!(y.dtype(),if $n==3 {DType::DECIMAL128}else{DType::DECIMAL512});
        assert!(y.device().same_device(&device.as_ref()));assert_eq!(y.layout().rank(),0);assert_eq!(y.numel(),1);
        let actual=y.to_device(&Device::Cpu).await?.as_slice::<Decimal>()?[0];
        let seconds=start.elapsed().as_secs_f64();
        assert_eq!(actual,expected,"{name}: {actual:e} != {expected:e}");
        println!("SPECIAL_COST_PASS {}",serde_json::json!({"width":32*($n+1),"case":name,"order":order,"seconds":seconds,"actual":[actual.coefficient().to_string(),actual.scale()],"expected":[expected.coefficient().to_string(),expected.scale()]}));
        visited+=1;
    }
    assert!(visited>0,"special cost selector matched no cases");Ok(())
}
}};}
width!(decimal128, 3, "fixtures/big_decimal_whole_taylor_128.json");
width!(decimal512, 15, "fixtures/big_decimal_whole_taylor_512.json");
#[clumsy_compute_macros::test]
async fn cpu128() -> Result<()> {
    decimal128::run(&Device::Cpu).await
}
#[clumsy_compute_macros::test]
async fn cpu512() -> Result<()> {
    decimal512::run(&Device::Cpu).await
}
