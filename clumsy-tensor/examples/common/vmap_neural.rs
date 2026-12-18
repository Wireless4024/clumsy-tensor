//! One batched DECIMAL512 neural graph, shared parameters and retained derivatives.
use clumsy_compute::{
    BigDecimal,
    BigInteger,
    ops::{
        Tanh,
        TanhVariant,
    },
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
    vmap,
};
use std::collections::BTreeMap;
pub type Decimal = BigDecimal<15>;
pub const BATCH: usize = 3;
pub fn integer(n: i64) -> Decimal {
    Decimal::from(BigInteger::from(n))
}
pub fn fraction(n: i64, d: i64) -> Decimal {
    integer(n) / integer(d)
}
// Physical input [row,batch,feature]; each logical sample is a 2 x 2 matrix.
pub fn input() -> [Decimal; 12] {
    let mut x = [-2, 1, 3, -1, 2, 4, 1, -3, -2, 2, 5, -4].map(|v| fraction(v, 8));
    x[0] += Decimal::from_parts(BigInteger::ONE, 100);
    x
}
pub fn parameters() -> ([Decimal; 4], [Decimal; 2], [Decimal; 4], [Decimal; 2]) {
    (
        [fraction(1, 4), fraction(-1, 8), fraction(3, 8), fraction(1, 4)],
        [fraction(1, 16), fraction(-1, 32)],
        [fraction(1, 2), fraction(-1, 4), fraction(1, 8), fraction(3, 8)],
        [fraction(1, 32), fraction(-1, 16)],
    )
}
pub fn directions() -> [[Decimal; 12]; 3] {
    [
        [1, -2, 2, 1, -1, 3, 2, -1, 1, 2, -3, 1].map(|v| fraction(v, 16)),
        [-1, 1, 2, -2, 3, 1, -1, 2, 1, -1, 2, -3].map(|v| fraction(v, 32)),
        [2, -1, 1, 3, -2, 1, 1, -2, 2, 1, -1, 2].map(|v| fraction(v, 64)),
    ]
}
pub fn seed() -> [Decimal; 12] {
    [1, -2, 3, -1, 2, 1, -3, 1, 2, 2, -1, 3].map(|v| fraction(v, 8))
}
pub fn probe() -> [Decimal; 4] {
    [fraction(1, 8), fraction(-1, 4), fraction(3, 8), fraction(1, 2)]
}
async fn tracked(values: &[Decimal], shape: &[usize], device: &Device) -> Result<Tensor> {
    Tensor::from_slice_on(values, shape, device).await?.with_grad()
}
async fn read(value: &Tensor, device: &Device) -> Result<Vec<Decimal>> {
    anyhow::ensure!(value.dtype() == DType::DECIMAL512, "vmap neural dtype");
    anyhow::ensure!(value.device().same_device(&device.as_ref()), "vmap neural owner");
    let host = value.detach().contiguous().await?.to_device(&Device::Cpu).await?;
    Ok(host.as_slice::<Decimal>()?.to_vec())
}
pub struct Outcome {
    pub values: BTreeMap<&'static str, Vec<Decimal>>,
    pub callbacks: usize,
}
pub async fn run(device: &Device) -> Result<Outcome> {
    let (wv, bv, vv, cv) = parameters();
    let x = tracked(&input(), &[2, BATCH, 2], device).await?;
    let w = tracked(&wv, &[2, 2], device).await?;
    let b = tracked(&bv, &[2], device).await?;
    let v = tracked(&vv, &[2, 2], device).await?;
    let c = tracked(&cv, &[2], device).await?;
    let half = Tensor::from_slice_on(&[fraction(1, 2)], &[], device).await?;
    let calls = std::cell::Cell::new(0);
    let [y, losses] = vmap(
        [&x, &w, &b, &v, &c],
        [Some(1), None, None, None, None],
        [Some(2), Some(0)],
        async |[x, w, b, v, c]| {
            calls.set(calls.get() + 1);
            let hidden = x
                .matmul(&w)
                .await?
                .add(&b)
                .await?
                .apply(Tanh::new(TanhVariant::Accurate))
                .await?;
            let y = hidden.matmul(&v).await?.add(&c).await?;
            let losses = y
                .sqr()
                .await?
                .sum_all()
                .await?
                .mul(&clumsy_tensor::BatchedTensor::unmapped(half.clone()))
                .await?;
            Ok([y, losses])
        },
    )
    .await?;
    anyhow::ensure!(calls.get() == 1, "vmap callback count");
    anyhow::ensure!(
        y.layout().dims().eq([2, 2, BATCH]) && losses.layout().dims().eq([BATCH]),
        "vmap output placement"
    );
    let objective = losses.sum(.., false).await?;
    let gradients = autograd::grad_graph(&objective, &[&x, &w, &b, &v, &c]).await?;
    let directions = directions();
    let a = tracked(&directions[0], &[2, BATCH, 2], device).await?;
    let bc = tracked(&directions[1], &[2, BATCH, 2], device).await?;
    let dc = tracked(&directions[2], &[2, BATCH, 2], device).await?;
    let hvp = autograd::hvp_graph(&objective, &[&x], &[&a]).await?;
    let series = autograd::taylor_graph(&[&y, &losses], &[&x], &[&[&a, &bc, &dc]], ConstantOutputs::Reject).await?;
    let coefficient_gradient = autograd::grad(&series[3][0].sum(.., false).await?, &[&dc]).await?;
    let q = tracked(&seed(), &[2, 2, BATCH], device).await?;
    let cotangent = q.sqr().await?;
    let seeded = autograd::vjp_graph(&[(&y, &cotangent)], &[&v], ConstantOutputs::Reject).await?;
    let probe = Tensor::from_slice_on(&probe(), &[2, 2], device).await?;
    let seed_gradient = autograd::grad(&seeded[0].mul(&probe).await?.sum(.., false).await?, &[&q]).await?;
    let mut values = BTreeMap::new();
    for (name, value) in [
        ("predictions", &y),
        ("losses", &losses),
        ("x_gradient", &gradients[0]),
        ("w_gradient", &gradients[1]),
        ("b_gradient", &gradients[2]),
        ("v_gradient", &gradients[3]),
        ("c_gradient", &gradients[4]),
        ("x_hvp", &hvp[0]),
        ("seed_gradient", &seed_gradient[0]),
        ("coefficient_gradient", &coefficient_gradient[0]),
    ] {
        values.insert(name, read(value, device).await?);
    }
    for (k, (yn, ln)) in [
        ("taylor_y_1", "taylor_loss_1"),
        ("taylor_y_2", "taylor_loss_2"),
        ("taylor_y_3", "taylor_loss_3"),
    ]
    .into_iter()
    .enumerate()
    {
        values.insert(yn, read(&series[k + 1][0], device).await?);
        values.insert(ln, read(&series[k + 1][1], device).await?);
    }
    Ok(Outcome {
        values,
        callbacks: calls.get(),
    })
}
pub fn exact_report(outcome: &Outcome) -> serde_json::Value {
    serde_json::Value::Object(
        outcome
            .values
            .iter()
            .map(|(&name, values)| {
                (
                    name.into(),
                    serde_json::Value::Array(
                        values
                            .iter()
                            .map(|x| serde_json::json!([x.coefficient().to_string(), x.scale()]))
                            .collect(),
                    ),
                )
            })
            .collect(),
    )
}
