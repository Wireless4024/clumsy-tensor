use clumsy_compute::{
    BigDecimal,
    BigInteger,
};
use clumsy_tensor::autograd::{
    self,
    ConstantOutputs,
};
use clumsy_tensor::{
    DType,
    Device,
    Result,
    Tensor,
};
const REJECT: ConstantOutputs = ConstantOutputs::Reject;
const ORDERS: [usize; 4] = [16, 32, 64, 100];
struct Selection {
    order: usize,
    function: Option<String>,
    stage: String,
}
impl Selection {
    fn read() -> Self {
        let order =
            std::env::var("CLUMSY_WHOLE_TAYLOR_ORDER").map_or(16, |value| value.parse().expect("invalid Taylor order"));
        assert!(ORDERS.contains(&order), "unsupported whole-Taylor test order");
        let function = std::env::var("CLUMSY_WHOLE_TAYLOR_FUNCTION").ok();
        assert!(
            function
                .as_deref()
                .is_none_or(|name| ["exp", "affine_gamma", "deflated_zeta"].contains(&name)),
            "unknown whole-Taylor function"
        );
        let stage = std::env::var("CLUMSY_WHOLE_TAYLOR_STAGE").unwrap_or_else(|_| "all".into());
        assert!(
            ["all", "graph", "detached"].contains(&stage.as_str()),
            "unknown whole-Taylor stage"
        );
        Self { order, function, stage }
    }
}
#[path = "common/decimal_fixture.rs"]
mod decimal_fixture;
use decimal_fixture::value;
macro_rules! width {($module:ident,$n:literal,$fixture:literal) => {mod $module {
use super::*;
type Decimal=BigDecimal<$n>;
fn integer(n:i64)->Decimal {Decimal::from(BigInteger::from(n))}
fn parts(value:Decimal)->serde_json::Value {serde_json::json!([value.coefficient().to_string(),value.scale()])}
async fn host(x:&Tensor,device:&Device)->Result<Decimal> {
    assert_eq!(x.dtype(),if $n==3 {DType::DECIMAL128}else{DType::DECIMAL512});
    assert!(x.device().same_device(&device.as_ref()));assert_eq!(x.layout().rank(),0);assert_eq!(x.numel(),1);
    Ok(x.detach().contiguous().await?.to_device(&Device::Cpu).await?.as_slice::<Decimal>()?[0])
}
async fn scalar(value:Decimal,device:&Device,tracked:bool)->Result<Tensor> {
    let tensor=Tensor::from_slice_on(&[value],&[],device).await?;
    if tracked {tensor.with_grad()}else{Ok(tensor)}
}
async fn apply(x:&Tensor,function:&str,device:&Device)->Result<Tensor> {
    match function {
        "exp"=>x.exp().await,
        "affine_gamma"=>x.div_scalar(integer(2)).await?.add(&scalar(Decimal::ONE,device,false).await?).await?.gamma().await,
        "deflated_zeta"=>x.deflated_zeta().await,
        _=>unreachable!(),
    }
}
async fn observe(x:&Tensor,expected:&serde_json::Value,phase:&str,degree:usize,device:&Device,records:&mut Vec<serde_json::Value>)->Result<Decimal> {
    let actual=host(x,device).await?;let expected=value::<$n>(expected);
    let tolerance=Decimal::from_parts(BigInteger::ONE,Decimal::max_precision() as i32-5);
    if expected==Decimal::ZERO {assert_eq!(actual,expected,"{phase} degree={degree}");}
    else {
        assert_ne!(actual,Decimal::ZERO,"{phase} degree={degree}");
        assert!((actual-expected).abs()<=tolerance*expected.abs(),"{phase} degree={degree}: {actual:e} != {expected:e}");
    }
    records.push(serde_json::json!({"phase":phase,"degree":degree,"actual":parts(actual),"expected":parts(expected)}));
    Ok(actual)
}
pub async fn run(device:&Device,selection:&Selection)->Result<()> {
    let fixture:serde_json::Value=serde_json::from_str(include_str!($fixture))?;
    assert_eq!(fixture["precision"],Decimal::max_precision());
    let order=selection.order;let mut visited=0;
    for case in fixture["cases"].as_array().unwrap() {
        let function=case["function"].as_str().unwrap();
        if selection.function.as_deref().is_some_and(|selected|selected!=function) {continue;}
        let start=std::time::Instant::now();
        let s_value=value::<$n>(&fixture["input"]);let a_value=value::<$n>(&fixture["parameters"][0]);let b_value=value::<$n>(&fixture["parameters"][1]);
        let s=scalar(s_value,device,true).await?;let a=scalar(a_value,device,true).await?;let b=scalar(b_value,device,true).await?;
        assert_eq!(b_value,Decimal::ZERO);assert!(b.requires_grad());
        let zero=scalar(Decimal::ZERO,device,false).await?;
        let mut coefficients=vec![a.sqr().await?,b.clone()];coefficients.resize(order,zero);
        let references=coefficients.iter().collect::<Vec<_>>();
        let output=apply(&s,function,device).await?;
        let mut records=Vec::new();
        if selection.stage!="detached" {
            let phase_start=std::time::Instant::now();
            let series=autograd::taylor_graph(&[&output],&[&s],&[references.as_slice()],REJECT).await?;
            assert_eq!(series.len(),order+1);
            let mut saved=Vec::with_capacity(order+1);
            for k in 0..=order {
                assert_eq!(series[k].len(),1);assert!(series[k][0].requires_grad(),"degree {k} lost history");
                saved.push(observe(&series[k][0],&case["path_coefficients"][k],"graph",k,device,&mut records).await?);
            }
            println!("WHOLE_TAYLOR_STAGE width={} function={function} order={order} phase=graph_values seconds={:.3}",32*($n+1),phase_start.elapsed().as_secs_f64());
            let phase_start=std::time::Instant::now();
            let history=case["history"].as_array().unwrap().iter().find(|row|row["order"]==order).unwrap();
            let gradients=autograd::grad(&series[order][0],&[&s,&a,&b]).await?;
            assert_eq!(gradients.len(),3);
            for (gradient,name) in gradients.iter().zip(["s","a","b"]) {
                assert_ne!(value::<$n>(&history[name]),Decimal::ZERO,"history reference must be nonzero");
                observe(gradient,&history[name],name,order,device,&mut records).await?;
            }
            for k in 0..=order {assert_eq!(host(&series[k][0],device).await?,saved[k],"backward changed retained degree {k}");}
            println!("WHOLE_TAYLOR_STAGE width={} function={function} order={order} phase=history seconds={:.3}",32*($n+1),phase_start.elapsed().as_secs_f64());
        }
        if selection.stage!="graph" {
            let phase_start=std::time::Instant::now();
            let series=autograd::taylor(&[&output],&[&s],&[references.as_slice()],REJECT).await?;
            assert_eq!(series.len(),order+1);
            for k in 0..=order {
                assert_eq!(series[k].len(),1);assert!(!series[k][0].requires_grad());
                observe(&series[k][0],&case["path_coefficients"][k],"detached",k,device,&mut records).await?;
            }
            println!("WHOLE_TAYLOR_STAGE width={} function={function} order={order} phase=detached_values seconds={:.3}",32*($n+1),phase_start.elapsed().as_secs_f64());
        }
        for (input,expected) in [(&s,s_value),(&a,a_value),(&b,b_value)] {assert_eq!(host(input,device).await?,expected,"Taylor changed an input");}
        println!("WHOLE_TAYLOR_VALUES {}",serde_json::json!({"width":32*($n+1),"function":function,"order":order,"stage":selection.stage,"records":records}));
        println!("WHOLE_TAYLOR_PASS width={} function={function} order={order} stage={} seconds={:.3}",32*($n+1),selection.stage,start.elapsed().as_secs_f64());
        visited+=1;
    }
    assert!(visited>0,"whole-Taylor selector matched no cases");Ok(())
}
}};}
width!(decimal128, 3, "fixtures/big_decimal_whole_taylor_128.json");
width!(decimal512, 15, "fixtures/big_decimal_whole_taylor_512.json");
#[clumsy_compute_macros::test]
async fn cpu128() -> Result<()> {
    decimal128::run(&Device::Cpu, &Selection::read()).await
}
// Manual-only expensive CPU reference; --include-ignored must not select it.
// #[clumsy_compute_macros::test]
#[allow(dead_code)]
async fn cpu512() -> Result<()> {
    decimal512::run(&Device::Cpu, &Selection::read()).await
}
