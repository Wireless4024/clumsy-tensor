//! Shared F64/DECIMAL512 pointwise fields, physical-coordinate jets and residuals.
use anyhow::ensure;
use clumsy_compute::{
    BigDecimal,
    BigInteger,
};
use clumsy_tensor::autograd::{
    ConstantOutputs,
    jet_graph,
};
use clumsy_tensor::operation::shape;
use clumsy_tensor::{
    DType,
    Result,
    Tensor,
};

pub struct FieldJet {
    pub value: Tensor,
    pub dt: Tensor,
    pub dx: Tensor,
    pub dy: Tensor,
    pub dxx: Tensor,
    pub dyy: Tensor,
}
pub fn column(x: &Tensor, k: usize) -> Result<Tensor> {
    x.narrow(1, k, 1)
}
// These application factors are exact decimal rationals (2, -2, -0.25, 1.5).
// Keep the F64 bound-scalar operation sequence; decimal factors never pass through F64.
async fn factor(x: &Tensor, coefficient: i64, scale: i32) -> Result<Tensor> {
    match x.dtype() {
        DType::F64 => x.mul_scalar(coefficient as f64 / 10f64.powi(scale)).await,
        DType::DECIMAL512 => {
            x.mul_scalar(BigDecimal::<15>::from_parts(BigInteger::from(coefficient), scale))
                .await
        }
        dtype => anyhow::bail!("scientific fields require F64 or DECIMAL512, got {dtype:?}"),
    }
}
async fn direction(x: &Tensor, axis: Option<usize>) -> Result<Tensor> {
    let row = [0, 1, 2].map(|i| i64::from(axis == Some(i)));
    let device = x.device().to_owned();
    let row = match x.dtype() {
        DType::F64 => Tensor::from_slice_on(&row.map(|v| v as f64), &[1, 3], &device).await?,
        DType::DECIMAL512 => {
            Tensor::from_slice_on(
                &row.map(|v| BigDecimal::<15>::from(BigInteger::from(v))),
                &[1, 3],
                &device,
            )
            .await?
        }
        dtype => anyhow::bail!("scientific jets require F64 or DECIMAL512, got {dtype:?}"),
    };
    row.broadcast_as(&[x.numel() / 3, 3])
}
pub async fn jets(x: &Tensor, field: impl AsyncFn(&Tensor) -> Result<Tensor>) -> Result<FieldJet> {
    ensure!(x.layout().dims().eq([x.numel() / 3, 3]), "coordinates must be [N,3]");
    let zero = direction(x, None).await?;
    let mut series = Vec::new();
    for axis in 0..3 {
        let direction = direction(x, Some(axis)).await?;
        let coefficients = if axis == 0 {
            vec![&direction]
        } else {
            vec![&direction, &zero]
        };
        series.push(
            jet_graph(&[x], &[&coefficients], ConstantOutputs::Allow, async |q| {
                Ok(vec![field(&q[0]).await?])
            })
            .await?,
        );
    }
    Ok(FieldJet {
        value: series[0][0][0].clone(),
        dt: series[0][1][0].clone(),
        dx: series[1][1][0].clone(),
        dy: series[2][1][0].clone(),
        dxx: factor(&series[1][2][0], 2, 0).await?,
        dyy: factor(&series[2][2][0], 2, 0).await?,
    })
}
pub async fn residual(j: &FieldJet, nu: &Tensor) -> Result<Tensor> {
    let u = column(&j.value, 0)?;
    let v = column(&j.value, 1)?;
    let momentum = async |k| {
        column(&j.dt, k)?
            .add(&u.mul(&column(&j.dx, k)?).await?)
            .await?
            .add(&v.mul(&column(&j.dy, k)?).await?)
            .await?
            .add(&column(if k == 0 { &j.dx } else { &j.dy }, 2)?)
            .await?
            .sub(&nu.mul(&column(&j.dxx, k)?.add(&column(&j.dyy, k)?).await?).await?)
            .await
    };
    shape::cat(
        &[
            &momentum(0).await?,
            &momentum(1).await?,
            &column(&j.dx, 0)?.add(&column(&j.dy, 1)?).await?,
        ],
        1,
    )
    .await
}
pub async fn residual_loss(r: &Tensor) -> Result<Tensor> {
    factor(&r.sqr().await?.mean(.., false).await?, 15, 1).await
}
pub async fn taylor_green_with_decay(x: &Tensor, decay: &Tensor) -> Result<Tensor> {
    let x1 = column(x, 1)?;
    let y = column(x, 2)?;
    let u = x1
        .cos()
        .await?
        .mul(&y.sin().await?)
        .await?
        .mul(decay)
        .await?
        .neg()
        .await?;
    let v = x1.sin().await?.mul(&y.cos().await?).await?.mul(decay).await?;
    let p = factor(
        &factor(&x1, 2, 0)
            .await?
            .cos()
            .await?
            .add(&factor(&y, 2, 0).await?.cos().await?)
            .await?
            .mul(&decay.sqr().await?)
            .await?,
        -25,
        2,
    )
    .await?;
    shape::cat(&[&u, &v, &p], 1).await
}
/// A tensor viscosity retains its producer history through the field and all jets.
pub async fn taylor_green(x: &Tensor, nu: &Tensor) -> Result<Tensor> {
    ensure!(nu.numel() == 1, "Taylor-Green viscosity must be scalar");
    let decay = column(x, 0)?.mul(&factor(nu, -2, 0).await?).await?.exp().await?;
    taylor_green_with_decay(x, &decay).await
}
