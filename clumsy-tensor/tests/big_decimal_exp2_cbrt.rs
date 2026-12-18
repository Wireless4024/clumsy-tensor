use clumsy_compute::{
    BigDecimal,
    BigInteger,
    DecimalElementary,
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
macro_rules! width {($module:ident,$n:literal,$forward:literal,$ad:literal) => {mod $module {
use super::*;
type Decimal=BigDecimal<$n>;
fn integer(n:i64)->Decimal {Decimal::from(BigInteger::from(n))}
async fn apply(input:&Tensor,operation:&str)->Result<Tensor> {
    match operation {"exp2"=>input.exp2().await,"cbrt"=>input.cbrt().await,_=>panic!("fixture operation")}
}
async fn host(x:&Tensor)->Result<Vec<Decimal>> {
    Ok(x.detach().contiguous().await?.to_device(&Device::Cpu).await?.as_slice::<Decimal>()?.to_vec())
}
async fn scalar(x:Decimal,device:&Device)->Result<Tensor> {Tensor::from_slice_on(&[x],&[],device).await?.with_grad()}
async fn forward(device:&Device)->Result<()> {
    let fixture:serde_json::Value=serde_json::from_str(include_str!($forward))?;
    for operation in ["exp2","cbrt"] {
        let cases=fixture["cases"].as_array().unwrap().iter().filter(|c|c["function"]==operation &&
            c["rounding"]=="HalfEven" && c["precision"]==Decimal::max_precision() && c["expected"].is_array()).collect::<Vec<_>>();
        let inputs=cases.iter().map(|c|value::<$n>(&c["input"])).collect::<Vec<_>>();
        let expected=cases.iter().map(|c|value::<$n>(&c["expected"])).collect::<Vec<_>>();
        for strided in [false,true] {
            let input=if strided {
                let mut backing=vec![integer(99);2*inputs.len()+1];
                for (i,&x) in inputs.iter().enumerate() {backing[1+2*i]=x;}
                Tensor::from_slice_on(&backing,&[backing.len()],device).await?.view(DynLayout::strided(&[inputs.len()],&[2])?,1)?
            }else{Tensor::from_slice_on(&inputs,&[inputs.len()],device).await?};
            let output=apply(&input,operation).await?;
            assert_eq!(output.dtype(),if $n==3 {DType::DECIMAL128}else{DType::DECIMAL512});
            assert!(output.device().same_device(&device.as_ref()));
            assert_eq!(host(&output).await?,expected);
        }
    }
    let empty=Tensor::from_slice_on(&[] as &[Decimal],&[0],device).await?;
    for operation in ["exp2","cbrt"] {assert_eq!(apply(&empty,operation).await?.numel(),0);}
    Ok(())
}
async fn observe(x:&Tensor,expected:Decimal,name:&str,case:&str,device:&Device,records:&mut Vec<serde_json::Value>)->Result<()> {
    assert_eq!(x.dtype(),if $n==3 {DType::DECIMAL128}else{DType::DECIMAL512});
    assert!(x.device().same_device(&device.as_ref()));assert_eq!(x.numel(),1);
    let actual=host(x).await?[0];
    let tolerance=Decimal::from_parts(BigInteger::ONE,Decimal::max_precision() as i32-5);
    if expected==Decimal::ZERO {assert_eq!(actual,Decimal::ZERO,"{case} {name}");}
    else {assert_ne!(actual,Decimal::ZERO,"{case} {name}");assert!((actual-expected).abs()<=tolerance*expected.abs(),"{case} {name}: {actual:e} != {expected:e}");}
    records.push(serde_json::json!({"case":case,"name":name,"actual":[actual.coefficient().to_string(),actual.scale()],
        "expected":[expected.coefficient().to_string(),expected.scale()]}));
    Ok(())
}
async fn derivatives(device:&Device)->Result<()> {
    let fixture:serde_json::Value=serde_json::from_str(include_str!($ad))?;
    let mut records=Vec::new();
    for case in fixture["cases"].as_array().unwrap() {
        let label=case["label"].as_str().unwrap();
        let x=scalar(value::<$n>(&case["input"]),device).await?;
        let a=scalar(value::<$n>(&case["parameters"][0]),device).await?;
        let b=scalar(value::<$n>(&case["parameters"][1]),device).await?;
        let c=scalar(value::<$n>(&case["parameters"][2]),device).await?;
        let direction=a.sqr().await?;let third=c.sqr().await?;
        let operation=case["function"].as_str().unwrap();let output=apply(&x,operation).await?;
        macro_rules! check {($tensor:expr,$name:expr) => {
            observe($tensor,value::<$n>(&case["expected"][$name]),$name,label,device,&mut records).await?
        };}
        check!(&output,"forward");
        let mut derivative=output.clone();
        for name in ["d1","d2","d3","d4"] {
            derivative=autograd::grad_graph(&derivative,&[&x]).await?.remove(0);
            check!(&derivative,name);
        }
        let vjp=autograd::vjp_graph(&[(&output,&direction)],&[&x],REJECT).await?;
        check!(&vjp[0],"vjp");
        check!(&autograd::vjp(&[(&output,&direction)],&[&x],REJECT).await?[0],"vjp");
        check!(&autograd::grad(&vjp[0],&[&a]).await?[0],"seed_history");
        let jvp=autograd::jvp_graph(&[&output],&[&x],&[&direction],REJECT).await?;
        check!(&jvp[0],"jvp");
        check!(&autograd::grad(&jvp[0],&[&a]).await?[0],"direction_history");
        let hvp=autograd::hvp_graph(&output,&[&x],&[&direction]).await?;
        check!(&hvp[0],"hvp");
        check!(&autograd::grad(&hvp[0],&[&a]).await?[0],"hvp_history");
        let coefficients=[&direction,&b,&third];
        let series=autograd::taylor_graph(&[&output],&[&x],&[&coefficients],REJECT).await?;
        for (k,name) in ["t1","t2","t3"].into_iter().enumerate() {check!(&series[k+1][0],name);}
        let retained=autograd::grad(&series[3][0],&[&a,&b,&c,&x]).await?;
        for (i,name) in ["t3_a","t3_b","t3_c","t3_x"].into_iter().enumerate() {check!(&retained[i],name);}
    }
    println!("DECIMAL_EXP2_CBRT_VALUES {}",serde_json::json!({"storage_bits":32*($n+1),"device":format!("{device:?}"),"records":records}));
    Ok(())
}
async fn mapped(device:&Device)->Result<()> {
    let fixture:serde_json::Value=serde_json::from_str(include_str!($ad))?;
    let cases=fixture["mapped"].as_array().unwrap();
    let inputs=cases.iter().map(|case|value::<$n>(&case["input"])).collect::<Vec<_>>();
    let x=Tensor::from_slice_on(&inputs,&[2,3],device).await?.with_grad()?;
    let calls=std::cell::Cell::new(0);
    let [output]=vmap([&x],[Some(1)],[Some(0)],async |[x]| {
        calls.set(calls.get()+1);Ok([x.exp2().await?.add(&x.cbrt().await?).await?.mean_all().await?])
    }).await?;
    assert_eq!(calls.get(),1);assert!(output.layout().dims().eq([3]));
    let gradient=autograd::grad_graph(&output.sum(.., false).await?,&[&x]).await?;
    let second=autograd::grad(&gradient[0].sum(.., false).await?,&[&x]).await?;
    for value in [&gradient[0],&second[0]] {
        assert!(value.device().same_device(&device.as_ref()));
        assert_eq!(value.dtype(),if $n==3 {DType::DECIMAL128}else{DType::DECIMAL512});
    }
    let tolerance=Decimal::from_parts(BigInteger::ONE,Decimal::max_precision() as i32-5);
    let mut records=Vec::new();
    for (i,(g,h)) in host(&gradient[0]).await?.into_iter().zip(host(&second[0]).await?).enumerate() {
        for (name,actual) in [("gradient",g),("second",h)] {
            let expected=value::<$n>(&cases[i]["expected"][name]);assert_ne!(actual,Decimal::ZERO);
            assert!((actual-expected).abs()<=tolerance*expected.abs(),"{i} {name}: {actual:e} != {expected:e}");
            records.push(serde_json::json!({"index":i,"name":name,"actual":[actual.coefficient().to_string(),actual.scale()],
                "expected":[expected.coefficient().to_string(),expected.scale()]}));
        }
    }
    println!("DECIMAL_EXP2_CBRT_MAPPED_VALUES {}",serde_json::json!({"storage_bits":32*($n+1),"device":format!("{device:?}"),"records":records}));
    Ok(())
}
async fn broadcast_tail(device:&Device)->Result<()> {
    // Three columns and 257 rows cover the merged inline-strided binary ABI,
    // its final partial tile, and reduction back to a broadcast operand.
    let values=(0..257).map(|i|integer(i%7-3)).collect::<Vec<_>>();
    let x=Tensor::from_slice_on(&values,&[257,1],device).await?.with_grad()?;
    let offsets=Tensor::from_slice_on(&[integer(0),integer(1),integer(2)],&[1,3],device).await?;
    let y=x.add(&offsets).await?.exp2().await?;
    let expected=values.iter().flat_map(|&x|(0..3).map(move |j|(x+integer(j)).exp2())).collect::<Vec<_>>();
    let actual=host(&y).await?;
    for (actual,expected) in actual.iter().zip(&expected) {
        assert_eq!(actual.coefficient(),expected.coefficient());assert_eq!(actual.scale(),expected.scale());
    }
    let g=autograd::grad(&y.sum(.., false).await?,&[&x]).await?.remove(0);
    let constant=Decimal::ln_2(&Decimal::default_context())?;
    let tolerance=Decimal::from_parts(BigInteger::ONE,Decimal::max_precision() as i32-5);
    for (i,actual) in host(&g).await?.into_iter().enumerate() {
        let expected=(0..3).map(|j|(values[i]+integer(j)).exp2()*constant).fold(Decimal::ZERO,|a,b|a+b);
        assert!((actual-expected).abs()<=tolerance*expected.abs(),"broadcast tail {i}");
    }
    Ok(())
}
pub async fn run(device:&Device)->Result<()> {
    forward(device).await?;derivatives(device).await?;mapped(device).await?;broadcast_tail(device).await?;
    println!("DECIMAL_EXP2_CBRT_PASS width={} device={device:?}",32*($n+1));Ok(())
}
}};}
width!(
    decimal128,
    3,
    "../../clumsy-compute/tests/fixtures/big_decimal_exp2_cbrt_128.json",
    "fixtures/big_decimal_exp2_cbrt_ad_128.json"
);
width!(
    decimal512,
    15,
    "../../clumsy-compute/tests/fixtures/big_decimal_exp2_cbrt_512.json",
    "fixtures/big_decimal_exp2_cbrt_ad_512.json"
);
#[clumsy_compute_macros::test]
async fn cpu() -> Result<()> {
    decimal128::run(&Device::Cpu).await?;
    decimal512::run(&Device::Cpu).await
}
