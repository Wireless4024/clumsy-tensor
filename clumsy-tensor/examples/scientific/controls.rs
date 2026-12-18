//! Joint sensitivities of finite Taylor maps; independent scalar polynomial references.
use super::*;
use clumsy_tensor::autograd::{
    TaylorSeries,
    hvp_forward_many,
    hvp_many,
    jvp,
};
use clumsy_tensor::operation::creation;

// Ordinary f64 product/chain rules. No Tensor, TaylorSeries or AD-engine calls
// enter the reference arithmetic. Full tiny Hessians provide componentwise H v.
#[derive(Clone, Copy)]
pub(super) struct Reference<const N: usize> {
    pub value: f64,
    pub g: [f64; N],
    pub h: [[f64; N]; N],
}
impl<const N: usize> Reference<N> {
    pub(super) fn constant(value: f64) -> Self {
        Self {
            value,
            g: [0.; N],
            h: [[0.; N]; N],
        }
    }
    pub(super) fn leaf(value: f64, index: usize) -> Self {
        let mut x = Self::constant(value);
        x.g[index] = 1.;
        x
    }
    pub(super) fn add(self, b: Self) -> Self {
        let mut x = Self::constant(self.value + b.value);
        for i in 0..N {
            x.g[i] = self.g[i] + b.g[i];
            for j in 0..N {
                x.h[i][j] = self.h[i][j] + b.h[i][j];
            }
        }
        x
    }
    pub(super) fn scale(self, b: f64) -> Self {
        let mut x = self;
        x.value *= b;
        for i in 0..N {
            x.g[i] *= b;
            for value in &mut x.h[i] {
                *value *= b;
            }
        }
        x
    }
    pub(super) fn mul(self, b: Self) -> Self {
        let mut x = Self::constant(self.value * b.value);
        for i in 0..N {
            x.g[i] = self.g[i] * b.value + self.value * b.g[i];
            for j in 0..N {
                x.h[i][j] = self.h[i][j] * b.value + self.g[i] * b.g[j] + self.g[j] * b.g[i] + self.value * b.h[i][j];
            }
        }
        x
    }
    pub(super) fn pow(self, n: usize) -> Self {
        (0..n).fold(Self::constant(1.), |a, _| a.mul(self))
    }
    pub(super) fn reciprocal(self) -> Self {
        let mut x = Self::constant(1. / self.value);
        let d = -1. / self.value.powi(2);
        let dd = 2. / self.value.powi(3);
        for i in 0..N {
            x.g[i] = d * self.g[i];
            for j in 0..N {
                x.h[i][j] = dd * self.g[i] * self.g[j] + d * self.h[i][j];
            }
        }
        x
    }
    fn action(self, v: &[f64]) -> Vec<f64> {
        (0..N).map(|i| (0..N).map(|j| self.h[i][j] * v[j]).sum()).collect()
    }
}
pub(super) fn reference_coefficients<const N: usize>(
    a: Reference<N>,
    y: Reference<N>,
    t: Reference<N>,
    timed: bool,
) -> Vec<Reference<N>> {
    if !timed {
        return (0..=4).map(|k| a.pow(k).mul(y.pow(k + 1))).collect();
    }
    let r = [
        Reference::constant(1.),
        a.mul(t),
        a.scale(0.5).add(a.pow(2).mul(t.pow(2)).scale(0.5)),
        a.pow(2).mul(t).scale(0.5).add(a.pow(3).mul(t.pow(3)).scale(1. / 6.)),
        a.pow(2)
            .scale(1. / 8.)
            .add(a.pow(3).mul(t.pow(2)).scale(1. / 4.))
            .add(a.pow(4).mul(t.pow(4)).scale(1. / 24.)),
    ];
    r.into_iter().map(|r| r.mul(y)).collect()
}
fn scalar_reference(raw: [f64; 4], timed: bool, p: usize, k: usize) -> (Reference<4>, Vec<Vec<f64>>, f64) {
    let x = std::array::from_fn::<_, 4, _>(|i| Reference::leaf(raw[i], i));
    let a = x[0].scale(1.1);
    let mut y = x[1].scale(0.9);
    let start = x[2].add(a.scale(0.2));
    let h = x[3].pow(2).add(Reference::constant(0.01));
    let mut penalty = Reference::constant(0.);
    let mut states = vec![vec![y.value]];
    for n in 0..3 {
        let c = reference_coefficients(a, y, start.add(h.scale(n as f64)), timed);
        if k > 0 {
            penalty = penalty.add(c[k].scale(factorial(k)).pow(2).mul(h));
        }
        y = (0..=p).fold(Reference::constant(0.), |s, i| s.add(c[i].mul(h.pow(i))));
        states.push(vec![y.value]);
    }
    (y.pow(2).add(penalty.scale(0.001)), states, penalty.value)
}
fn matrix_reference(raw: [f64; 8], p: usize, k: usize) -> (Reference<8>, Vec<Vec<f64>>, f64) {
    let x = std::array::from_fn::<_, 8, _>(|i| Reference::leaf(raw[i], i));
    let a = [[x[0], x[1]], [x[2], x[3]]];
    let mut y = [x[4].scale(0.9), x[5].scale(0.9)];
    let h = x[7].pow(2).add(Reference::constant(0.01));
    let mut penalty = Reference::constant(0.);
    let mut states = vec![y.iter().map(|v| v.value).collect()];
    for _ in 0..3 {
        // Ordered multiplication retains every parameter insertion in A^k y.
        let mut powers = vec![y];
        for j in 1..=p.max(k) {
            let z = powers[j - 1];
            powers.push(std::array::from_fn(|i| a[i][0].mul(z[0]).add(a[i][1].mul(z[1]))));
        }
        if k > 0 {
            penalty = penalty.add(powers[k][0].pow(2).add(powers[k][1].pow(2)).mul(h));
        }
        y = std::array::from_fn(|i| {
            (0..=p).fold(Reference::constant(0.), |s, j| {
                s.add(powers[j][i].mul(h.pow(j)).scale(1. / factorial(j)))
            })
        });
        states.push(y.iter().map(|v| v.value).collect());
    }
    (
        y[0].scale(0.7).add(y[1].scale(-0.2)).add(penalty.scale(0.001)),
        states,
        penalty.value,
    )
}
pub(super) async fn flatten(t: &[Tensor]) -> Result<Vec<f64>> {
    Ok(values_many(t).await?.concat())
}
pub(super) fn compare(actual: &[f64], expected: &[f64], tolerance: f64) -> Result<f64> {
    ensure!(actual.len() == expected.len(), "control comparison arity");
    let mut error = 0f64;
    for (&a, &b) in actual.iter().zip(expected) {
        close(a, b, tolerance)?;
        error = error.max((a - b).abs());
    }
    Ok(error)
}
pub(super) struct Sample {
    pub value: f64,
    pub gradient: Vec<f64>,
    pub actions: Vec<Vec<f64>>,
    pub jvps: Vec<f64>,
}
pub(super) async fn sample(loss: &Tensor, raw: &[Tensor], directions: &[Vec<Tensor>]) -> Result<Sample> {
    let inputs = raw.iter().collect::<Vec<_>>();
    let direction_refs = directions
        .iter()
        .map(|v| v.iter().collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let refs = direction_refs.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let gradient = flatten(&grad(loss, &inputs).await?).await?;
    let reverse = hvp_many(loss, &inputs, &refs).await?;
    let forward = hvp_forward_many(loss, &inputs, &refs).await?;
    let mut actions = Vec::new();
    let mut jvps = Vec::new();
    for (i, (reverse, forward)) in reverse.iter().zip(&forward).enumerate() {
        let reverse = flatten(reverse).await?;
        compare(&flatten(forward).await?, &reverse, 3e-10)?;
        let tangent = number(&jvp(&[loss], &inputs, &direction_refs[i], ConstantOutputs::Allow).await?[0]).await?;
        let v = flatten(&directions[i]).await?;
        close(tangent, gradient.iter().zip(v).map(|(g, v)| g * v).sum(), 3e-10)?;
        jvps.push(tangent);
        actions.push(reverse);
    }
    Ok(Sample {
        value: number(loss).await?,
        gradient,
        actions,
        jvps,
    })
}
pub(super) async fn reference_check<const N: usize>(
    sample: &Sample,
    reference: Reference<N>,
    directions: &[Vec<Tensor>],
) -> Result<Value> {
    close(sample.value, reference.value, 3e-10)?;
    let gradient_error = compare(&sample.gradient, &reference.g, 3e-10)?;
    let mut action_errors = Vec::new();
    for (action, v) in sample.actions.iter().zip(directions) {
        action_errors.push(compare(action, &reference.action(&flatten(v).await?), 3e-10)?);
    }
    Ok(
        json!({"value":sample.value,"gradient":sample.gradient,"hessian_actions":sample.actions,"jvps":sample.jvps,
        "maximum_gradient_error":gradient_error,"maximum_action_errors":action_errors}),
    )
}
async fn field_rollout(
    initial: &Tensor,
    time: &Tensor,
    h: &Tensor,
    p: usize,
    k: usize,
    field: Field<'_>,
    cost: &mut Cost,
) -> Result<Rollout> {
    let ctx = &Execution::from_tensor(initial);
    if k > 0 {
        return regularized_with_controls(
            initial,
            time,
            h,
            3,
            p,
            Regularizer {
                order: k,
                weight: 0.001,
                batch: 1,
            },
            field,
            cost,
        )
        .await;
    }
    let prepared = coefficients::PreparedField::new(field, cost)?;
    let states = ode::rollout_with_controls(
        initial,
        time,
        h,
        3,
        p,
        p,
        async |t, z, q, c| prepared.coefficients(t, z, q, c).await,
        async |_| Ok(()),
        cost,
    )
    .await?;
    Ok(Rollout {
        states,
        derivatives: Vec::new(),
        penalty: ctx.scalar(0.).await?,
    })
}
async fn references(ctx: &Execution) -> Result<Vec<Value>> {
    let mut reports = Vec::new();
    for engine in [CoefficientEngine::GraphJvp, CoefficientEngine::Recurrence] {
        for timed in [false, true] {
            for (p, k) in [(2, 0), (4, 0), (2, 4)] {
                for time in [0., 0.4] {
                    let raw_values = [0.3, 0.7, time - 0.3 * 1.1 * 0.2, 0.3];
                    let raw = ctx
                        .scalars(&raw_values)
                        .await?
                        .into_iter()
                        .map(|value| value.with_grad())
                        .collect::<Result<Vec<_>>>()?;
                    let a = raw[0].mul_scalar(1.1).await?;
                    let y = raw[1].mul_scalar(0.9).await?;
                    let start = raw[2].add(&a.mul_scalar(0.2).await?).await?;
                    let h = raw[3].sqr().await?.add_scalar(0.01).await?;
                    let field = if timed { Field::Timed(&a) } else { Field::Riccati(&a) };
                    let mut cost = Cost::for_engine(engine);
                    let rollout = field_rollout(&y, &start, &h, p, k, field, &mut cost).await?;
                    let loss = rollout
                        .states
                        .last()
                        .unwrap()
                        .sqr()
                        .await?
                        .add(&rollout.penalty.mul_scalar(0.001).await?)
                        .await?;
                    let mut directions = Vec::new();
                    for row in [[0.2, -0.1, 0.07, 0.03], [0., 0., 0., 1.], [0., 0., 1., 0.]] {
                        directions.push(ctx.scalars(&row).await?);
                    }
                    let actual = sample(&loss, &raw, &directions).await?;
                    let (reference, states, penalty) = scalar_reference(raw_values, timed, p, k);
                    for (a, b) in rollout.states.iter().zip(states) {
                        compare(&values(a).await?, &b, 3e-10)?;
                    }
                    close(number(&rollout.penalty).await?, penalty, 3e-10)?;
                    if timed {
                        ensure!(
                            actual.gradient[2].abs() > 1e-5 && actual.actions[1][2].abs() > 1e-5,
                            "vacuous time/step mixed sensitivity"
                        );
                    } else {
                        close(actual.gradient[2], 0., 0.)?;
                        for action in &actual.actions {
                            close(action[2], 0., 0.)?;
                        }
                    }
                    reports.push(json!({"field":if timed {"timed-a-t-y"}else{"riccati"},"engine":format!("{engine:?}"),"P":p,"K":k,
                "start_time":number(&start).await?,"nonleaf_controls":"start shares parameter leaf; h=r_h^2+0.01","work":cost.report(),
                "reference":reference_check(&actual,reference,&directions).await?}));
                }
            }
        }
        for p in [2, 4] {
            for k in [0, 4] {
                let raw_values = [0., -1., 1., 0., 1., 0.3, 0.4, 0.3];
                let raw = vec![
                    ctx.tensor(&raw_values[..4], &[2, 2]).await?.with_grad()?,
                    ctx.tensor(&raw_values[4..6], &[2, 1]).await?.with_grad()?,
                    ctx.scalar(raw_values[6]).await?.with_grad()?,
                    ctx.scalar(raw_values[7]).await?.with_grad()?,
                ];
                let y = raw[1].mul_scalar(0.9).await?;
                let h = raw[3].sqr().await?.add_scalar(0.01).await?;
                let mut cost = Cost::for_engine(engine);
                let rollout = field_rollout(&y, &raw[2], &h, p, k, Field::Matrix(&raw[0]), &mut cost).await?;
                let loss = rollout
                    .states
                    .last()
                    .unwrap()
                    .mul(&ctx.tensor(&[0.7, -0.2], &[2, 1]).await?)
                    .await?
                    .sum(.., false)
                    .await?
                    .add(&rollout.penalty.mul_scalar(0.001).await?)
                    .await?;
                let directions = vec![
                    vec![
                        ctx.tensor(&[0.3, 0.2, 0.1, -0.4], &[2, 2]).await?,
                        ctx.tensor(&[0.2, -0.1], &[2, 1]).await?,
                        ctx.scalar(0.07).await?,
                        ctx.scalar(0.03).await?,
                    ],
                    vec![
                        zeros(&raw[0]).await?,
                        zeros(&raw[1]).await?,
                        ctx.scalar(0.).await?,
                        ctx.scalar(1.).await?,
                    ],
                    vec![
                        zeros(&raw[0]).await?,
                        zeros(&raw[1]).await?,
                        ctx.scalar(1.).await?,
                        ctx.scalar(0.).await?,
                    ],
                ];
                // At the fixture A E - E A = [[-.3,.7],[.7,.3]], so insertions do not commute.
                let actual = sample(&loss, &raw, &directions).await?;
                let (reference, states, penalty) = matrix_reference(raw_values, p, k);
                for (a, b) in rollout.states.iter().zip(states) {
                    compare(&values(a).await?, &b, 3e-10)?;
                }
                close(number(&rollout.penalty).await?, penalty, 3e-10)?;
                close(actual.gradient[6], 0., 0.)?;
                ensure!(
                    actual.actions[1][..4].iter().any(|v| v.abs() > 1e-5),
                    "vacuous matrix/step mixed sensitivity"
                );
                reports.push(json!({"field":"noncommuting-matrix","engine":format!("{engine:?}"),"P":p,"K":k,"work":cost.report(),
                "reference":reference_check(&actual,reference,&directions).await?}));
            }
        }
    }
    Ok(reports)
}
async fn quadrature(ctx: &Execution) -> Result<Vec<Value>> {
    let mut reports = Vec::new();
    for engine in [CoefficientEngine::GraphJvp, CoefficientEngine::Recurrence] {
        let a = ctx.tensor(&[0., -1., 1., 0.], &[2, 2]).await?;
        let y = ctx.tensor(&[1., 0.3], &[2, 1]).await?;
        let h = ctx.scalar(0.1).await?.with_grad()?;
        let rollout = field_rollout(
            &y,
            &ctx.scalar(0.).await?,
            &h,
            2,
            4,
            Field::Matrix(&a),
            &mut Cost::for_engine(engine),
        )
        .await?;
        let rho = 1. + 0.1f64.powi(4) / 4.;
        let expected = 1.09 * 0.1 * (1. + rho + rho * rho);
        let dh = 1.09 * (1. + rho + rho * rho) + 1.09 * 0.1 * 0.1f64.powi(3) * (1. + 2. * rho);
        close(number(&rollout.penalty).await?, expected, 3e-10)?;
        let actual = number(&grad(&rollout.penalty, &[&h]).await?[0]).await?;
        close(actual, dh, 3e-10)?;
        let mut detached_factor = ctx.scalar(0.).await?;
        for d in &rollout.derivatives {
            detached_factor = detached_factor
                .add(&d.sqr().await?.sum(.., false).await?.mul(&h.detach()).await?)
                .await?;
        }
        let missing = actual - number(&grad(&detached_factor, &[&h]).await?[0]).await?;
        close(missing, expected / 0.1, 3e-10)?;
        ensure!(missing > 3., "vacuous quadrature witness");
        let expanded = field_rollout(
            &y,
            &ctx.scalar(0.).await?,
            &h,
            4,
            4,
            Field::Matrix(&a),
            &mut Cost::for_engine(engine),
        )
        .await?;
        let gap = values(rollout.states.last().unwrap())
            .await?
            .iter()
            .zip(values(expanded.states.last().unwrap()).await?)
            .map(|(a, b)| (a - b).abs())
            .fold(0f64, f64::max);
        ensure!(gap > 1e-5, "vacuous P versus Q witness");
        reports.push(json!({"engine":format!("{engine:?}"),"P":2,"K":4,"penalty":expected,"dh":actual,"detached_quadrature_derivative_gap":missing,"P2_versus_P4_state_gap":gap}));
    }
    Ok(reports)
}
async fn neural_loss(raw: &[Tensor], targets: &[Tensor], p: usize, k: usize, cost: &mut Cost) -> Result<Tensor> {
    let mut parameters = Vec::new();
    for (i, v) in raw[..4].iter().enumerate() {
        parameters.push(v.mul_scalar(1. + 0.05 * i as f64).await?);
    }
    let initial = raw[4].mul_scalar(0.9).await?;
    let start = raw[5].add(&raw[6].mul_scalar(0.1).await?).await?;
    let h = raw[6].sqr().await?.add_scalar(0.01).await?;
    if k == 0 {
        ode::neural_loss_with_controls(&parameters, &initial, targets, &start, &h, p, cost).await
    } else {
        Ok(objective_with_controls(
            &parameters,
            &initial,
            targets,
            &start,
            &h,
            p,
            Regularizer {
                order: k,
                weight: 0.001,
                batch: 2,
            },
            cost,
        )
        .await?
        .total)
    }
}
async fn neural(ctx: &Execution) -> Result<Vec<Value>> {
    let mut reports = Vec::new();
    for (p, k, time) in [(4, 0, 0.), (2, 4, 0.4)] {
        let mut base = parameters(ctx, 3, 2, 2, 43).await?;
        base.push(ode::initial_states(ctx, 2, 61).await?);
        base.push(ctx.scalar(time - 0.2 * 0.1).await?);
        base.push(ctx.scalar(0.2).await?);
        let original = flatten(&base).await?;
        let targets = ode::observations(&base[4].mul_scalar(0.9).await?, 0.05, 3).await?;
        let mut rng = Random(97);
        let mut random = Vec::new();
        for x in &base {
            random.push(
                ctx.tensor(
                    &(0..x.numel()).map(|_| (2. * rng.unit() - 1.) * 0.1).collect::<Vec<_>>(),
                    &x.layout().dims().collect::<Vec<_>>(),
                )
                .await?,
            );
        }
        let mut directions = vec![random];
        for index in [6, 5] {
            let mut direction = Vec::new();
            for (i, x) in base.iter().enumerate() {
                direction.push(if i == index {
                    creation::ones_like(x).await?
                } else {
                    zeros(x).await?
                });
            }
            directions.push(direction);
        }
        let mut previous: Option<Sample> = None;
        for engine in [CoefficientEngine::GraphJvp, CoefficientEngine::Recurrence] {
            let raw = leaves(&base)?;
            let mut cost = Cost::for_engine(engine);
            let loss = neural_loss(&raw, &targets, p, k, &mut cost).await?;
            let actual = sample(&loss, &raw, &directions).await?;
            ensure!(
                actual.gradient[18].abs() > 1e-8 && actual.gradient[19].abs() > 1e-8,
                "vacuous neural control gradient"
            );
            for action in &actual.actions[1..] {
                ensure!(
                    action[..14].iter().any(|x| x.abs() > 1e-7),
                    "vacuous neural parameter/control mixed block"
                );
            }
            let q = p.max(k);
            ensure!(
                match engine {
                    CoefficientEngine::GraphJvp =>
                        cost.rhs == 3 * q && cost.jvp == 3 * q * (q - 1) / 2 && cost.parameter_series == 0,
                    CoefficientEngine::Recurrence =>
                        cost.rhs == 0
                            && cost.jvp == 0
                            && cost.work.coefficient_steps == 3 * q
                            && cost.work.matmul_terms == 6 * q
                            && cost.work.product_terms == 3 * q * (q - 1)
                            && cost.work.tanh_primals == 3
                            && cost.parameter_series == 4,
                },
                "control rollout changed coefficient work"
            );
            let mut cross_engine_error = 0f64;
            if let Some(previous) = &previous {
                close(actual.value, previous.value, 3e-10)?;
                cross_engine_error = compare(&actual.gradient, &previous.gradient, 3e-10)?;
                for (a, b) in actual.actions.iter().zip(&previous.actions) {
                    cross_engine_error = cross_engine_error.max(compare(a, b, 3e-10)?);
                }
            }
            let mut differences = Vec::new();
            for (index, v) in directions.iter().enumerate() {
                for epsilon in [1e-4, 1e-5] {
                    let plus = leaves(&update(&base, v, -epsilon).await?)?;
                    let minus = leaves(&update(&base, v, epsilon).await?)?;
                    let lp = neural_loss(&plus, &targets, p, k, &mut Cost::for_engine(engine)).await?;
                    let lm = neural_loss(&minus, &targets, p, k, &mut Cost::for_engine(engine)).await?;
                    let gp = flatten(&grad(&lp, &plus.iter().collect::<Vec<_>>()).await?).await?;
                    let gm = flatten(&grad(&lm, &minus.iter().collect::<Vec<_>>()).await?).await?;
                    let numeric = gp
                        .iter()
                        .zip(gm)
                        .map(|(a, b)| (a - b) / (2. * epsilon))
                        .collect::<Vec<_>>();
                    let error = compare(&actual.actions[index], &numeric, 3e-6)?;
                    let fd = (number(&lp).await? - number(&lm).await?) / (2. * epsilon);
                    close(actual.jvps[index], fd, 3e-6)?;
                    differences.push(json!({"direction":index,"epsilon":epsilon,"maximum_hvp_error":error,"jvp_error":(actual.jvps[index]-fd).abs()}));
                }
            }
            let v = flatten(&directions[0]).await?;
            let lhs: f64 = v.iter().zip(&actual.actions[1]).map(|(a, b)| a * b).sum();
            let rhs = actual.actions[0][19];
            close(lhs, rhs, 3e-10)?;
            ensure!(
                flatten(&base).await? == original,
                "controls verification mutated inputs"
            );
            reports.push(json!({"P":p,"K":k,"start_time":time,"engine":format!("{engine:?}"),"differentiated_scalars":original.len(),"work":cost.report(),
                "loss":actual.value,"gradient":actual.gradient,"hessian_actions":actual.actions,"directions":"joint, raw-step-only, raw-time-only",
                "cross_engine_maximum_error":cross_engine_error,"hessian_symmetry_error":(lhs-rhs).abs(),"finite_differences":differences}));
            previous = Some(actual);
        }
    }
    Ok(reports)
}
async fn boundaries(ctx: &Execution) -> Result<Value> {
    let y = ctx.scalar(0.7).await?.with_grad()?;
    let good_t = ctx.scalar(0.).await?;
    let good_h = ctx.scalar(0.1).await?;
    let mut rejected = 0;
    let bad = vec![
        (ctx.tensor(&[0f64], &[1]).await?, good_h.clone()),
        (good_t.clone(), ctx.tensor(&[0.1f64], &[1]).await?),
        (ctx.tensor(&[0f32], &[]).await?, good_h.clone()),
        (good_t.clone(), ctx.tensor(&[0.1f32], &[]).await?),
        (good_t.with_grad_dtype(clumsy_tensor::DType::F32)?, good_h.clone()),
        (good_t.clone(), good_h.with_grad_dtype(clumsy_tensor::DType::F32)?),
        (ctx.scalar(f64::NAN).await?, good_h.clone()),
        (ctx.scalar(f64::INFINITY).await?, good_h.clone()),
        (good_t.clone(), ctx.scalar(f64::NAN).await?),
        (good_t.clone(), ctx.scalar(f64::INFINITY).await?),
        (good_t.clone(), ctx.scalar(0.).await?),
        (good_t.clone(), ctx.scalar(-0.1).await?),
        (ctx.scalar(1e308).await?, ctx.scalar(1e308).await?),
    ];
    for (time, h) in bad {
        let mut called = false;
        let result = ode::rollout_with_controls(
            &y,
            &time,
            &h,
            3,
            2,
            2,
            async |_, z, _, _| {
                called = true;
                TaylorSeries::constant(z.clone())
            },
            async |_| Ok(()),
            &mut Cost::default(),
        )
        .await;
        ensure!(
            result.is_err() && !called,
            "invalid controls reached coefficient callback"
        );
        rejected += 1;
    }
    let zero = ode::trajectory(
        &y,
        0.,
        0.,
        0,
        0,
        &async |_, _| anyhow::bail!("zero-step callback"),
        &mut Cost::default(),
    )
    .await?;
    ensure!(zero.len() == 1 && zero[0].id() == y.id(), "zero-step identity changed");
    let zero = ode::rollout_with_controls(
        &y,
        &good_t,
        &ctx.scalar(0.).await?,
        0,
        0,
        0,
        async |_, _, _, _| anyhow::bail!("zero-step callback"),
        async |_| anyhow::bail!("zero-step observer"),
        &mut Cost::default(),
    )
    .await?;
    ensure!(
        zero.len() == 1 && zero[0].id() == y.id(),
        "Tensor zero-step identity changed"
    );
    ensure!(
        regularized_with_controls(
            &y,
            &good_t,
            &good_h,
            0,
            2,
            Regularizer {
                order: 4,
                weight: 0.001,
                batch: 1
            },
            Field::Constant(&y),
            &mut Cost::default()
        )
        .await
        .is_err(),
        "regularized zero-step accepted"
    );
    Ok(
        json!({"rejected_controls_before_callback":rejected,"zero_step_identity_and_no_callback":"passed","regularized_zero_steps":"rejected",
        "device_scope":"F64 on the selected execution owner only; exact owner guard inspected, native device rejection not executed","recording_scope":"normal recording mode; no whole-solver no_grad guarantee"}),
    )
}
pub(super) async fn verify(ctx: &Execution) -> Result<Value> {
    let references = references(ctx).await?;
    println!("SOLVER_CONTROLS_ANALYTIC_OK cases={}", references.len());
    let quadrature = quadrature(ctx).await?;
    let neural = neural(ctx).await?;
    println!("SOLVER_CONTROLS_NEURAL_OK cases={}", neural.len());
    let boundaries = boundaries(ctx).await?;
    Ok(
        json!({"status":"verified","contract":"fixed step count and frozen targets; derivatives of truncated discrete maps; normal recording",
        "references":references,"quadrature":quadrature,"neural":neural,"boundaries":boundaries,"accuracy_tuning":"deferred"}),
    )
}
