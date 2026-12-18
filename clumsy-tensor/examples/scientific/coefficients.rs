//! Scientific field adapter for the reusable ordinary coefficient API.
use super::ode::Cost;
use super::*;
use clumsy_tensor::autograd::{
    TanhSeries,
    TaylorSeries,
    hvp,
};
use clumsy_tensor::operation::creation;

#[derive(Clone, Copy)]
pub(super) enum Field<'a> {
    Riccati(&'a Tensor),
    Matrix(&'a Tensor),
    Neural(&'a [Tensor]),
    Timed(&'a Tensor),
    Constant(&'a Tensor),
}
impl Field<'_> {
    async fn value(self, time: &Tensor, state: &Tensor) -> Result<Tensor> {
        match self {
            Self::Riccati(a) => a.mul(&state.sqr().await?).await,
            Self::Matrix(a) => a.matmul(state, None).await,
            Self::Neural(p) => ode::neural_rhs(p, time, state).await,
            Self::Timed(a) => a.mul(time).await?.mul(state).await,
            Self::Constant(a) => Ok(a.clone()),
        }
    }
}
#[derive(Default)]
pub(super) struct Work {
    pub coefficient_steps: usize,
    pub product_terms: usize,
    pub matmul_terms: usize,
    pub tanh_primals: usize,
}
impl Work {
    pub fn report(&self) -> Value {
        json!({"coefficient_steps":self.coefficient_steps,"product_terms":self.product_terms,
        "matmul_terms":self.matmul_terms,"tanh_primals":self.tanh_primals})
    }
}
// These are algebraic term counts for the shared calls below, not measured allocations.
fn append(series: &mut Option<TaylorSeries>, value: Tensor) -> Result<()> {
    match series {
        Some(series) => series.push(value),
        None => {
            *series = Some(TaylorSeries::constant(value)?);
            Ok(())
        }
    }
}
// Rebuild after each optimizer update. Only parameter series are reusable across
// steps; state, time, activation and input prefixes belong to one expansion point.
pub(super) struct PreparedField<'a> {
    field: Field<'a>,
    parameters: Option<Vec<TaylorSeries>>,
}
impl<'a> PreparedField<'a> {
    pub fn new(field: Field<'a>, cost: &mut Cost) -> Result<Self> {
        let parameters = if matches!(cost.engine, CoefficientEngine::GraphJvp) {
            None
        } else {
            let values = match field {
                Field::Neural(p) => {
                    ensure!(p.len() == 4, "neural coefficient parameters");
                    p.to_vec()
                }
                Field::Riccati(p) | Field::Matrix(p) | Field::Timed(p) | Field::Constant(p) => {
                    vec![p.clone()]
                }
            };
            let parameters = values
                .into_iter()
                .map(TaylorSeries::constant)
                .collect::<Result<Vec<_>>>()?;
            cost.parameter_series += parameters.len();
            Some(parameters)
        };
        Ok(Self { field, parameters })
    }
    pub async fn coefficients(
        &self,
        time: &Tensor,
        state: &Tensor,
        order: usize,
        cost: &mut Cost,
    ) -> Result<TaylorSeries> {
        ensure!(
            self.parameters.is_none() == matches!(cost.engine, CoefficientEngine::GraphJvp),
            "prepared coefficient engine changed"
        );
        if matches!(cost.engine, CoefficientEngine::GraphJvp) {
            return TaylorSeries::new(
                ode::coefficients(time, state, order, &async |t, z| self.field.value(t, z).await, cost).await?,
            );
        }
        let field = self.field;
        let parameters = self.parameters.as_ref().unwrap();
        ensure!(
            (1..=8).contains(&order),
            "scientific coefficient solver supports order 1..8"
        );
        let mut a = TaylorSeries::constant(state.clone())?;
        let mut inputs = None;
        let mut hidden = None;
        let mut activation = TanhSeries::new(order - 1)?;
        let time_series = TaylorSeries::new(vec![time.clone(), creation::ones_like(time).await?])?;
        let time_column = if matches!(field, Field::Neural(_)) {
            ensure!(state.numel().is_multiple_of(2), "neural coefficient field");
            Some(time_series.broadcast_as(&[state.numel() / 2, 1])?)
        } else {
            None
        };
        for k in 0..order {
            if cost.profile {
                state.device().synchronize().await?;
            }
            let now = cost.profile.then(Instant::now);
            let rhs = match field {
                Field::Riccati(p) => {
                    let square = a.mul_coefficient(&a, k).await?;
                    cost.work.product_terms += k + 2;
                    p.mul(&square).await?
                }
                Field::Matrix(_) => {
                    cost.work.matmul_terms += 1;
                    parameters[0].matmul_coefficient(&a, k).await?
                }
                Field::Timed(p) => {
                    let product = time_series.mul_coefficient(&a, k).await?;
                    cost.work.product_terms += (k + 1).min(2) + 1;
                    p.mul(&product).await?
                }
                Field::Constant(_) => parameters[0].coefficient(k).await?,
                Field::Neural(_) => {
                    append(
                        &mut inputs,
                        TaylorSeries::cat_coefficient(&[time_column.as_ref().unwrap(), &a], 1, k).await?,
                    )?;
                    let u = inputs
                        .as_ref()
                        .unwrap()
                        .affine_coefficient(&parameters[0], &parameters[1], k)
                        .await?;
                    append(&mut hidden, activation.push(u).await?)?;
                    cost.work.matmul_terms += 2;
                    cost.work.tanh_primals += usize::from(k == 0);
                    cost.work.product_terms += k + if k + 1 < order { k + 1 } else { 0 };
                    hidden
                        .as_ref()
                        .unwrap()
                        .affine_coefficient(&parameters[2], &parameters[3], k)
                        .await?
                }
            };
            cost.work.coefficient_steps += 1;
            a.push(execution::div_integer(&rhs, k + 1).await?)?;
            if let Some(now) = now {
                state.device().synchronize().await?;
                let stage =
                    json!({"coefficient":k+1,"rhs_callbacks":0,"jvp_sweeps":0,"seconds":now.elapsed().as_secs_f64()});
                println!("DYNAMICS_COEFFICIENT {stage}");
                cost.stages.push(stage);
            }
        }
        Ok(a)
    }
}
pub(super) async fn solve(
    time: &Tensor,
    state: &Tensor,
    order: usize,
    field: Field<'_>,
    cost: &mut Cost,
) -> Result<Vec<Tensor>> {
    if matches!(cost.engine, CoefficientEngine::GraphJvp) {
        return ode::coefficients(time, state, order, &async |t, z| field.value(t, z).await, cost).await;
    }
    Ok(PreparedField::new(field, cost)?
        .coefficients(time, state, order, cost)
        .await?
        .into_coefficients())
}
async fn compare(actual: &[Tensor], expected: &[Tensor]) -> Result<f64> {
    ensure!(actual.len() == expected.len(), "coefficient comparison arity");
    let mut error = 0f64;
    for (a, b) in actual.iter().zip(expected) {
        ensure!(
            a.layout().dims().collect::<Vec<_>>() == b.layout().dims().collect::<Vec<_>>(),
            "coefficient comparison shape"
        );
        for (a, b) in values(a).await?.into_iter().zip(values(b).await?) {
            close(a, b, 3e-10)?;
            error = error.max((a - b).abs());
        }
    }
    Ok(error)
}
async fn objective(series: &[Vec<Tensor>]) -> Result<Tensor> {
    let ctx = &Execution::from_tensor(series.iter().flatten().next().context("missing coefficient values")?);
    let mut result = ctx.scalar(0.).await?;
    for (k, row) in series.iter().enumerate() {
        for value in row {
            result = result
                .add(
                    &value
                        .sqr()
                        .await?
                        .sum(.., false)
                        .await?
                        .mul_scalar((k + 1) as f64 / series.len() as f64)
                        .await?,
                )
                .await?;
        }
    }
    Ok(result)
}
pub async fn verify(ctx: &Execution) -> Result<Value> {
    let mut checks = Vec::new();
    for order in [0, 1, 2, 3, 4, 6, 8] {
        let mut leaves = Vec::new();
        let mut paths = Vec::new();
        for block in 0..3 {
            let shape = if block == 2 { vec![2] } else { vec![2, 2] };
            let mut path = Vec::new();
            for k in 0..=order {
                let values = (0..shape.iter().product())
                    .map(|i| {
                        (if block == 0 && k == 1 {
                            0.
                        } else {
                            ((i * 3 + block * 5 + k * 2) % 11) as f64 * 0.031 - 0.12
                        }) / (k + 1) as f64
                    })
                    .collect::<Vec<_>>();
                let leaf = ctx.tensor(&values, &shape).await?.with_grad()?;
                // Nonleaf input coefficients retain caller history, including a tracked numerical zero.
                path.push(leaf.mul_scalar(1. + k as f64 * 0.05).await?);
                leaves.push(leaf);
            }
            paths.push(path);
        }
        let inputs = paths.iter().map(|v| &v[0]).collect::<Vec<_>>();
        let rows = paths
            .iter()
            .map(|v| v[1..].iter().collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let rows = rows.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let expected = jet_graph(&inputs, &rows, ConstantOutputs::Allow, async |p| {
            Ok(vec![
                p[0].mul(&p[1]).await?,
                p[0].matmul(&p[1], None).await?.add(&p[2]).await?,
                p[0].apply(Tanh::new(TanhVariant::Accurate)).await?,
            ])
        })
        .await?;
        let paths = paths.into_iter().map(TaylorSeries::new).collect::<Result<Vec<_>>>()?;
        let mut work = Work::default();
        let mut tanh = TanhSeries::new(order)?;
        let mut actual = Vec::new();
        let mut value_error = 0f64;
        for (k, expected_row) in expected[..=order].iter().enumerate() {
            let row = vec![
                paths[0].mul_coefficient(&paths[1], k).await?,
                paths[0].affine_coefficient(&paths[1], &paths[2], k).await?,
                tanh.push(paths[0].coefficients()[k].clone()).await?,
            ];
            work.matmul_terms += k + 1;
            work.product_terms += k + 1 + k + if k < order { k + 1 } else { 0 };
            work.tanh_primals += usize::from(k == 0);
            value_error = value_error.max(compare(&row, expected_row).await?);
            actual.push(row);
        }
        let direct = objective(&actual).await?;
        let reference = objective(&expected).await?;
        let refs = leaves.iter().collect::<Vec<_>>();
        let g = grad(&direct, &refs).await?;
        let rg = grad(&reference, &refs).await?;
        let gradient_error = compare(&g, &rg).await?;
        let second_order = if order == 4 {
            let mut direction = Vec::new();
            for v in &leaves {
                direction.push(creation::ones_like(v).await?.mul_scalar(0.03).await?);
            }
            let dr = direction.iter().collect::<Vec<_>>();
            let second = hvp(&direct, &refs, &dr).await?;
            let reference_second = hvp(&reference, &refs, &dr).await?;
            json!({"maximum_error":compare(&second,&reference_second).await?,"gradient_of_coefficient_gradient":"passed"})
        } else {
            Value::Null
        };
        if order > 0 {
            ensure!(
                values(&g[1]).await?.iter().any(|v| v.abs() > 1e-7),
                "tracked zero coefficient witness"
            );
        }
        checks.push(
            json!({"order":order,"families":["product","varying-matrix-affine","tanh"],
            "maximum_value_error":value_error,"maximum_gradient_error":gradient_error,"second_order":second_order,
            "independent_leaf_components":leaves.iter().map(Tensor::numel).sum::<usize>(),"work":work.report()}),
        );
    }
    println!("COEFFICIENT_RULES_OK");
    Ok(
        json!({"status":"verified","checks":checks,"scope":"shared explicit coefficient API; ordinary coefficients; live nonleaf and numerical-zero input histories"}),
    )
}
