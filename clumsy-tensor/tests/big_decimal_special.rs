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
    DynLayout,
    Result,
    Tensor,
    vmap,
};
const REJECT: ConstantOutputs = ConstantOutputs::Reject;
#[path = "common/decimal_fixture.rs"]
mod decimal_fixture;
use decimal_fixture::value;
async fn apply(x: &Tensor, function: &str, order: u32) -> Result<Tensor> {
    match function {
        "gamma" => x.gamma().await,
        "log_gamma" => x.log_gamma().await,
        "log_gamma_coefficient" => x.log_gamma_coefficient(order).await,
        "polygamma" => x.polygamma(order).await,
        "zeta" => x.zeta_coefficient(order, false).await,
        "deflated_zeta" => x.zeta_coefficient(order, true).await,
        _ => panic!("fixture operation"),
    }
}
macro_rules! width {($module:ident,$n:literal,$fixture:literal) => {mod $module {
use super::*;
type Decimal=BigDecimal<$n>;
async fn host(x:&Tensor)->Result<Vec<Decimal>> {Ok(x.detach().contiguous().await?.to_device(&Device::Cpu).await?.as_slice::<Decimal>()?.to_vec())}
async fn scalar(x:Decimal,device:&Device)->Result<Tensor> {Tensor::from_slice_on(&[x],&[],device).await?.with_grad()}
fn fixture()->serde_json::Value {serde_json::from_str(include_str!($fixture)).unwrap()}
fn selected(function:&str)->bool {std::env::var("CLUMSY_SPECIAL_FUNCTION").map_or(true,|f|f==function || (f=="log_gamma" && function=="log_gamma_coefficient"))}
async fn observe(x:&Tensor,expected:Decimal,name:&str,case:&str,device:&Device)->Result<()> {
    assert_eq!(x.dtype(),if $n==3 {DType::DECIMAL128}else{DType::DECIMAL512});
    assert!(x.device().same_device(&device.as_ref()));assert_eq!(x.numel(),1);
    let actual=host(x).await?[0];
    let tolerance=Decimal::from_parts(BigInteger::ONE,Decimal::max_precision() as i32-5);
    if expected==Decimal::ZERO {assert_eq!(actual,Decimal::ZERO,"{case} {name}");}
    else {assert_ne!(actual,Decimal::ZERO,"{case} {name}");assert!((actual-expected).abs()<=tolerance*expected.abs(),"{case} {name}: {actual:e} != {expected:e}");}
    Ok(())
}
async fn forward(device:&Device)->Result<()> {
    let fixture=fixture();
    let mut visited=0;
    for function in ["gamma","log_gamma","polygamma","zeta","deflated_zeta"] {
        if !selected(function) {continue;}
        let cases=fixture["cases"].as_array().unwrap().iter().filter(|c|c["function"]==function && c["order"]==0 &&
            c["rounding"]=="HalfEven" && c["precision"]==Decimal::max_precision()).take(3).collect::<Vec<_>>();
        let inputs=cases.iter().map(|c|value::<$n>(&c["input"])).collect::<Vec<_>>();
        let expected=cases.iter().map(|c|value::<$n>(&c["expected"])).collect::<Vec<_>>();
        for strided in [false,true] {
            let input=if strided {
                let mut backing=vec![Decimal::ONE;2*inputs.len()+1];
                for (i,&x) in inputs.iter().enumerate() {backing[1+2*i]=x;}
                Tensor::from_slice_on(&backing,&[backing.len()],device).await?.view(DynLayout::strided(&[inputs.len()],&[2])?,1)?
            }else{Tensor::from_slice_on(&inputs,&[inputs.len()],device).await?};
            assert_eq!(host(&apply(&input,function,0).await?).await?,expected);
            visited+=inputs.len();
            println!("SPECIAL_FORWARD_LAYOUT width={} function={function} strided={strided} count={}",32*($n+1),inputs.len());
        }
        let empty=Tensor::from_slice_on(&[] as &[Decimal],&[0],device).await?;
        assert_eq!(apply(&empty,function,0).await?.numel(),0);
    }
    // Runtime derivative order crosses the same configured native entry.
    for (index,case) in fixture["cases"].as_array().unwrap().iter().enumerate() {
        let function=case["function"].as_str().unwrap();if !selected(function) {continue;}
        if case["rounding"]!="HalfEven" || case["precision"]!=Decimal::max_precision() {continue;}
        let order=case["order"].as_u64().unwrap() as u32;let xvalue=value::<$n>(&case["input"]);
        let boundary=order>=127 || ((order==0 || order==3) &&
            (xvalue.scale()>=20 || xvalue>=Decimal::from(BigInteger::from(1000)) ||
             (function=="gamma" && [101,106,107].iter().any(|&n|xvalue==Decimal::from(BigInteger::from(n))))));
        if order!=16 && order!=100 && !boundary {continue;}
        let input=scalar(xvalue,device).await?;
        let output=apply(&input,function,order).await?;
        assert_eq!(host(&output).await?,[value::<$n>(&case["expected"])]);
        visited+=1;
        println!("SPECIAL_FORWARD_CASE width={} index={index} function={function} order={order}",32*($n+1));
    }
    assert!(visited>0,"special-function selector matched no forward cases");
    println!("SPECIAL_FORWARD_PASS width={} checks={visited} device={device:?}",32*($n+1));Ok(())
}
async fn derivatives(device:&Device)->Result<()> {
    let fixture=fixture();
    let stage=std::env::var("CLUMSY_SPECIAL_AD_STAGE").ok();
    let selected_order=std::env::var("CLUMSY_SPECIAL_AD_ORDER").ok().map(|value|value.parse::<u32>().expect("invalid CLUMSY_SPECIAL_AD_ORDER"));
    let enabled=|name:&str|stage.as_deref().is_none_or(|s|s==name);
    let mut visited=0;
    for case in fixture["ad"].as_array().unwrap() {
        let function=case["function"].as_str().unwrap();if !selected(function) {continue;}
        let order=case["order"].as_u64().unwrap() as u32;
        if selected_order.is_some_and(|selected|selected!=order) {continue;}
        let start=std::time::Instant::now();
        let x=scalar(value::<$n>(&case["input"]),device).await?;
        let a=scalar(value::<$n>(&case["parameters"][0]),device).await?;
        let b=scalar(value::<$n>(&case["parameters"][1]),device).await?;
        let c=scalar(value::<$n>(&case["parameters"][2]),device).await?;
        let direction=a.sqr().await?;let third=c.sqr().await?;
        let output=apply(&x,function,order).await?;
        macro_rules! check {($tensor:expr,$name:expr) => {observe($tensor,value::<$n>(&case["expected"][$name]),$name,function,device).await?};}
        check!(&output,"forward");
        if enabled("derivatives") {
            let mut derivative=output.clone();
            for name in ["d1","d2","d3","d4"] {derivative=autograd::grad_graph(&derivative,&[&x]).await?.remove(0);check!(&derivative,name);}
        }
        if enabled("vjp") {
            let vjp=autograd::vjp_graph(&[(&output,&direction)],&[&x],REJECT).await?;
            check!(&vjp[0],"vjp");check!(&autograd::vjp(&[(&output,&direction)],&[&x],REJECT).await?[0],"vjp");
            check!(&autograd::grad(&vjp[0],&[&a]).await?[0],"seed_history");
        }
        if enabled("jvp") {
            let jvp=autograd::jvp_graph(&[&output],&[&x],&[&direction],REJECT).await?;
            check!(&jvp[0],"jvp");check!(&autograd::grad(&jvp[0],&[&a]).await?[0],"direction_history");
        }
        if enabled("hvp") {
            let hvp=autograd::hvp_graph(&output,&[&x],&[&direction]).await?;
            check!(&hvp[0],"hvp");check!(&autograd::grad(&hvp[0],&[&a]).await?[0],"hvp_history");
        }
        if enabled("taylor") {
            let coefficients=[&direction,&b,&third];
            let series=autograd::taylor_graph(&[&output],&[&x],&[&coefficients],REJECT).await?;
            for (k,name) in ["t1","t2","t3"].into_iter().enumerate() {check!(&series[k+1][0],name);}
            let retained=autograd::grad(&series[3][0],&[&a,&b,&c,&x]).await?;
            for (i,name) in ["t3_a","t3_b","t3_c","t3_x"].into_iter().enumerate() {check!(&retained[i],name);}
            let detached=autograd::taylor(&[&output],&[&x],&[&coefficients],REJECT).await?;
            for k in 0..=3 {assert!(!detached[k][0].requires_grad());assert_eq!(host(&detached[k][0]).await?,host(&series[k][0]).await?);}
        }
        println!("SPECIAL_AD_PASS width={} function={function} order={order} stage={} device={device:?} seconds={:.3}",32*($n+1),stage.as_deref().unwrap_or("all"),start.elapsed().as_secs_f64());
        visited+=1;
    }assert!(visited>0,"special-function selector matched no derivative cases");Ok(())
}
async fn mapped(device:&Device)->Result<()> {
    if !selected("zeta") {return Ok(());}
    let fixture=fixture();let case=fixture["ad"].as_array().unwrap().iter().find(|c|c["function"]=="zeta").unwrap();
    let x=Tensor::from_slice_on(&[value::<$n>(&case["input"]);2],&[1,2],device).await?.with_grad()?;
    let calls=std::cell::Cell::new(0);
    let [output]=vmap([&x],[Some(1)],[Some(0)],async |[x]| {calls.set(calls.get()+1);Ok([x.zeta().await?.sum_all().await?])}).await?;
    assert_eq!(calls.get(),1);assert!(output.layout().dims().eq([2]));
    let first=autograd::grad_graph(&output.sum(.., false).await?,&[&x]).await?.remove(0);
    let second=autograd::grad(&first.sum(.., false).await?,&[&x]).await?.remove(0);
    for (tensor,name) in [(&first,"d1"),(&second,"d2")] {
        for i in 0..2 {observe(&tensor.reshape(&[2])?.narrow(0,i,1)?,value::<$n>(&case["expected"][name]),name,"mapped zeta",device).await?;}
    }
    println!("SPECIAL_VMAP_PASS width={} device={device:?}",32*($n+1));Ok(())
}
async fn configuration_limits(device:&Device)->Result<()> {
    use clumsy_compute::ops::{LogGammaCoefficient,Polygamma,ZetaCoefficient};
    fn order_error<T>(result:Result<T>) {
        let error=result.err().expect("expected an order error");let message=format!("{error:#}");
        assert!(message.contains("order exceeds"),"{message}");
    }
    let x=scalar("0.5".parse::<Decimal>()?,device).await?;
    for order in [129,u32::MAX] {
        order_error(x.apply(LogGammaCoefficient(order)).await);
        order_error(x.apply(ZetaCoefficient {order,deflated:true}).await);
    }
    for order in [128,u32::MAX] {order_error(x.apply(Polygamma(order)).await);}
    for (function,order) in [("log_gamma_coefficient",128),("polygamma",127),("deflated_zeta",128)] {
        let output=apply(&x,function,order).await?;
        order_error(autograd::grad(&output,&[&x]).await);
        order_error(autograd::grad_graph(&output,&[&x]).await);
    }
    assert_eq!(host(&x.add(&x).await?).await?,[Decimal::ONE]);
    println!("SPECIAL_CONFIG_PASS width={} device={device:?}",32*($n+1));Ok(())
}
pub async fn run(device:&Device)->Result<()> {
    for (name,choices) in [
        ("CLUMSY_SPECIAL_FUNCTION",&["gamma","log_gamma","polygamma","zeta","deflated_zeta"][..]),
        ("CLUMSY_SPECIAL_PHASE",&["forward","derivatives","mapped","configuration"][..]),
        ("CLUMSY_SPECIAL_AD_STAGE",&["derivatives","vjp","jvp","hvp","taylor"][..]),
    ] {if let Ok(value)=std::env::var(name) {assert!(choices.contains(&value.as_str()),"invalid {name}: {value}");}}
    let phase=std::env::var("CLUMSY_SPECIAL_PHASE").ok();
    if std::env::var_os("CLUMSY_SPECIAL_AD_STAGE").is_some() {assert!(phase.as_deref().is_none_or(|p|p=="derivatives"),"AD stage requires derivative phase");}
    if std::env::var_os("CLUMSY_SPECIAL_AD_ORDER").is_some() {assert!(phase.as_deref().is_none_or(|p|p=="derivatives"),"AD order requires derivative phase");}
    if phase.as_deref()==Some("mapped") {assert!(selected("zeta"),"mapped phase requires zeta");}
    if phase.as_deref()==Some("configuration") {assert!(std::env::var_os("CLUMSY_SPECIAL_FUNCTION").is_none(),"configuration phase covers all functions");}
    if phase.as_deref().is_none_or(|p|p=="configuration") {configuration_limits(device).await?;}
    if phase.as_deref().is_none_or(|p|p=="forward") {forward(device).await?;}
    if phase.as_deref().is_none_or(|p|p=="derivatives") {derivatives(device).await?;}
    if phase.as_deref().is_none_or(|p|p=="mapped") {mapped(device).await?;}
    Ok(())
}
}};}
width!(decimal128, 3, "fixtures/big_decimal_special_128.json");
width!(decimal512, 15, "fixtures/big_decimal_special_512.json");
#[clumsy_compute_macros::test]
async fn cpu128() -> Result<()> {
    decimal128::run(&Device::Cpu).await
}
// Manual-only expensive CPU reference; --include-ignored must not select it.
// #[clumsy_compute_macros::test]
#[allow(dead_code)]
async fn cpu512() -> Result<()> {
    decimal512::run(&Device::Cpu).await
}
