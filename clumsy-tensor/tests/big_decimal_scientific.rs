use clumsy_compute::{
    BigDecimal,
    BigInteger,
    ops::{
        Abs,
        Cube,
        Identity,
        Neg,
        Sqr,
    },
};
use clumsy_tensor::operation::reduction;
use clumsy_tensor::{
    Device,
    DynLayout,
    Result,
    Tensor,
    TensorMut,
    autograd::{
        self,
        ConstantOutputs,
        TaylorSeries,
    },
};

macro_rules! width {($module:ident,$limbs:literal,$tail:literal,$gap:literal,$bound:literal,$degree:literal)=>{mod $module {
use super::*;
type Decimal=BigDecimal<$limbs>;
fn integer(value:i64)->Decimal {Decimal::from(BigInteger::from(value))}
fn base()->BigInteger<$limbs> {let mut value=BigInteger::ONE;for _ in 0..$tail {value=value*BigInteger::TEN;}value}
fn near(value:i64,tail:i64)->Decimal {Decimal::from_parts(base()*BigInteger::from(value)+BigInteger::from(tail),$tail)}
async fn scalar(value:Decimal,device:&Device)->Result<Tensor> {Tensor::from_slice_on(&[value],&[],device).await}
async fn values(tensor:&Tensor,expected:&[Decimal])->Result<()> {
    assert_eq!(tensor.dtype(),<Decimal as clumsy_compute::Scalar>::DTYPE);
    let cpu=tensor.contiguous().await?.to_device(&Device::Cpu).await?;
    assert_eq!(&*cpu.as_slice::<Decimal>()?,expected);Ok(())
}
async fn close(tensor:&Tensor,expected:Decimal)->Result<()> {
    let cpu=tensor.to_device(&Device::Cpu).await?;
    let actual=cpu.as_slice::<Decimal>()?[0];
    let error=(actual-expected).abs();
    assert!(error<=Decimal::from_parts(BigInteger::ONE,$bound),"decimal error {error} for {actual}, expected {expected}");
    Ok(())
}
async fn polynomial(x:&Tensor)->Result<Tensor> {x.apply(Cube).await?.add(&x.apply(Sqr).await?.mul_scalar(Decimal::TWO).await?).await}
async fn check(device:Device)->Result<()> {
    let huge=Decimal::from_parts(BigInteger::ONE,-$gap);
    let input=Tensor::from_slice_on(&[integer(91),huge,Decimal::ONE,-huge,huge,Decimal::NEG_ONE,-huge],&[7],&device).await?
        .view(DynLayout::strided(&[2,3],&[3,1])?,1)?;
    values(&reduction::sum_to_shape(&input, &[2,1]).await?,&[Decimal::ONE,Decimal::NEG_ONE]).await?;
    values(&reduction::sum_to_shape(&input.permute(&[1,0])?, &[2]).await?,&[Decimal::ONE,Decimal::NEG_ONE]).await?;
    values(&input.sum(.., false).await?,&[Decimal::ZERO]).await?;
    let scale_edge=Tensor::from_slice_on(&[Decimal::from_parts(BigInteger::ONE,i32::MIN);10],&[10],&device).await?;
    values(&scale_edge.sum(.., false).await?,&[Decimal::from_parts(BigInteger::from(10),i32::MIN)]).await?;
    let empty=TensorMut::full(Decimal::ZERO,&[0,3],&device).await?;
    values(&empty.sum(.., false).await?,&[Decimal::ZERO]).await?;
    values(&reduction::sum_to_shape(&empty, &[1,3]).await?,&[Decimal::ZERO;3]).await?;
    assert!(empty.mean(.., false).await.is_err());
    let thirds=TensorMut::full(Decimal::ONE,&[3],&device).await?;
    values(&thirds.mean(.., false).await?,&[Decimal::ONE]).await?;

    let x=scalar(near(1,1),&device).await?.with_grad()?;
    let unused=scalar(integer(19),&device).await?.with_grad()?;
    let loss=polynomial(&x).await?;
    values(&loss,&[near(3,7)]).await?;
    let gradient=autograd::grad(&loss,&[&x,&unused]).await?;
    values(&gradient[0],&[near(7,10)]).await?;values(&gradient[1],&[Decimal::ZERO]).await?;
    let first=autograd::grad_graph(&loss,&[&x]).await?;
    let second=autograd::grad_graph(&first[0],&[&x]).await?;
    let third=autograd::grad(&second[0],&[&x]).await?;
    values(&second[0],&[near(10,6)]).await?;values(&third[0],&[integer(6)]).await?;
    values(&autograd::grad(&x.apply(Neg).await?,&[&x]).await?[0],&[Decimal::NEG_ONE]).await?;
    let repeated=x.mul(&x).await?.add(&x.apply(Sqr).await?).await?.add(&x.apply(Identity).await?).await?;
    values(&autograd::grad(&repeated,&[&x]).await?[0],&[near(5,4)]).await?;
    let broadcast=x.broadcast_as(&[3,4])?.apply(Sqr).await?.mean(.., false).await?;
    close(&autograd::grad(&broadcast,&[&x]).await?[0],near(2,2)).await?;
    let direction=scalar(near(1,2),&device).await?.with_grad()?;
    let tangent=autograd::jvp(&[&loss],&[&x],&[&direction],ConstantOutputs::Reject).await?;
    values(&tangent[0],&[near(7,24)]).await?;
    let zero=scalar(Decimal::ZERO,&device).await?;
    let coefficients=[&direction,&zero,&zero];
    let expected=[near(3,7),near(7,24),near(5,23),near(1,6)];
    let taylor=autograd::taylor(&[&loss],&[&x],&[&coefficients],ConstantOutputs::Reject).await?;
    let jet=autograd::jet(&[&x],&[&coefficients],ConstantOutputs::Reject,async |inputs|Ok(vec![polynomial(&inputs[0]).await?])).await?;
    for k in 0..4 {values(&taylor[k][0],&[expected[k]]).await?;values(&jet[k][0],&[expected[k]]).await?;}
    let retained=autograd::taylor_graph(&[&loss],&[&x],&[&coefficients],ConstantOutputs::Reject).await?;
    let retained_gradient=autograd::grad(&retained[1][0],&[&x,&direction]).await?;
    values(&retained_gradient[0],&[near(10,26)]).await?;values(&retained_gradient[1],&[near(7,10)]).await?;
    values(&autograd::grad(&retained[3][0],&[&direction]).await?[0],&[near(3,12)]).await?;
    let bound=x.add_scalar(integer(7)).await?.sub_scalar(integer(7)).await?.mul_scalar(integer(3)).await?.div_scalar(integer(3)).await?;
    // Reverse division by three rounds before multiplication restores its scale.
    close(&autograd::grad(&bound,&[&x]).await?[0],Decimal::ONE).await?;
    let bound_taylor=autograd::taylor(&[&bound],&[&x],&[&coefficients],ConstantOutputs::Reject).await?;
    values(&bound_taylor[1][0],&[near(1,2)]).await?;values(&bound_taylor[2][0],&[Decimal::ZERO]).await?;
    let signs=Tensor::from_slice_on(&[integer(-2),Decimal::ZERO,integer(3)],&[3],&device).await?.with_grad()?;
    let absolute=signs.apply(Abs).await?.sum(.., false).await?;
    values(&autograd::grad(&absolute,&[&signs]).await?[0],&[Decimal::NEG_ONE,Decimal::ZERO,Decimal::ONE]).await?;
    values(&autograd::grad_graph(&absolute,&[&signs]).await?[0],&[Decimal::NEG_ONE,Decimal::ZERO,Decimal::ONE]).await?;
    values(&autograd::grad(&signs.maximum(&signs).await?.sum(.., false).await?,&[&signs]).await?[0],&[Decimal::ONE;3]).await?;
    let mut coefficient=BigInteger::<$limbs>::ONE;
    for _ in 0..Decimal::max_precision()-2 {coefficient=coefficient*BigInteger::TEN;}
    let factor=Decimal::from(coefficient+BigInteger::ONE);
    values(&autograd::grad(&x.mul_scalar(factor).await?,&[&x]).await?[0],&[factor]).await?;
    assert!(x.clone().with_grad_dtype(clumsy_tensor::DType::F32).is_err());

    // y'=a*y^2, a=h=1/10. Choose a degree and tail whose exact
    // finite polynomial fits this width; reverse divisions round at its context.
    let a=scalar(Decimal::from_parts(BigInteger::ONE,1),&device).await?.with_grad()?;
    let h=scalar(Decimal::from_parts(BigInteger::ONE,1),&device).await?;
    let mut series=TaylorSeries::constant(x.clone())?;
    for k in 0..$degree {
        let next=series.mul_coefficient(&series,k).await?.mul(&a).await?.div_scalar(integer((k+1) as i64)).await?;
        series.push(next)?;
    }
    for k in 0..=$degree {
        values(&series.coefficients()[k],&[Decimal::from_parts(base()+BigInteger::from((k+1) as u64),$tail+k as i32)]).await?;
    }
    let step=series.evaluate_through(&h,$degree).await?;
    let mut expected=[BigInteger::<$limbs>::ZERO;4];
    for k in 0..=$degree as u32 {
        let weight=BigInteger::from(10u128.pow(2*($degree as u32-k)));
        expected[0]=expected[0]+weight*(base()+BigInteger::from(k+1));
        expected[1]=expected[1]+weight*(base()*BigInteger::from(k+1)+BigInteger::from(k*(k+1)));
        expected[2]=expected[2]+weight*BigInteger::from(10*k)*(base()+BigInteger::from(k+1));
        if k!=0 {expected[3]=expected[3]+weight*BigInteger::from(k*(k+1))*(base()+BigInteger::from(k-1));}
    }
    let scale=$tail+2*$degree as i32;
    values(&step,&[Decimal::from_parts(expected[0],scale)]).await?;
    let gradients=autograd::grad_graph(&step,&[&x,&a]).await?;
    close(&gradients[0],Decimal::from_parts(expected[1],scale)).await?;
    close(&gradients[1],Decimal::from_parts(expected[2],scale)).await?;
    close(&autograd::grad(&gradients[0],&[&x]).await?[0],Decimal::from_parts(expected[3],scale)).await?;
    println!("DECIMAL{}_SCIENTIFIC_PASS device={device:?} polynomial_order=3 riccati_order={} gradient_error_bound=1e-{}",32*($limbs+1),$degree,$bound);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_scientific()->Result<()> {check(Device::Cpu).await}
}};}
width!(decimal128, 3, 18, 40, 23, 4);
width!(decimal512, 15, 100, 200, 139, 6);
