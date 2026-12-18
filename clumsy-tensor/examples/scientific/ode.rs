//! Fixed-step Taylor solution recurrence with live cross-step sensitivities.
use super::*;
use clumsy_compute::DecimalElementary;
use clumsy_tensor::autograd::TaylorSeries;
use clumsy_tensor::operation::{
    creation,
    shape,
};
#[derive(Default)]
pub(super) struct Cost {
    pub rhs: usize,
    pub jvp: usize,
    pub profile: bool,
    pub stages: Vec<Value>,
    pub engine: CoefficientEngine,
    pub work: coefficients::Work,
    pub parameter_series: usize,
}
impl Cost {
    pub fn for_engine(engine: CoefficientEngine) -> Self {
        Self {
            engine,
            ..Self::default()
        }
    }
    pub fn report(&self) -> Value {
        json!({"rhs_evaluations":self.rhs,"jvp_sweeps":self.jvp,
        "parameter_series":self.parameter_series,"coefficient_work":self.work.report()})
    }
}
pub(super) async fn coefficients<F>(
    time: &Tensor,
    state: &Tensor,
    order: usize,
    rhs: &F,
    cost: &mut Cost,
) -> Result<Vec<Tensor>>
where
    F: AsyncFn(&Tensor, &Tensor) -> Result<Tensor>,
{
    ensure!(order > 0, "ODE order must be positive");
    let mut a = vec![state.clone()];
    for k in 0..order {
        if cost.profile {
            state.device().synchronize().await?;
        }
        let now = cost.profile.then(Instant::now);
        let mut tc = Vec::new();
        for _ in 0..k {
            tc.push(zeros(time).await?);
        }
        if k > 0 {
            tc[0] = creation::ones_like(time).await?;
        }
        let tr = tc.iter().collect::<Vec<_>>();
        let sr = a[1..].iter().collect::<Vec<_>>();
        let series = jet_graph(&[time, state], &[&tr, &sr], ConstantOutputs::Allow, async |path| {
            cost.rhs += 1;
            Ok(vec![rhs(&path[0], &path[1]).await?])
        })
        .await?;
        cost.jvp += k;
        a.push(execution::div_integer(&series[k][0], k + 1).await?);
        if let Some(now) = now {
            state.device().synchronize().await?;
            let stage =
                json!({"coefficient":k+1,"rhs_callbacks":1,"jvp_sweeps":k,"seconds":now.elapsed().as_secs_f64()});
            println!("DYNAMICS_COEFFICIENT {stage}");
            cost.stages.push(stage);
        }
    }
    Ok(a)
}
// These application helpers require normal recording mode. They preserve existing
// nonleaf histories, but do not establish a whole-solver no_grad recording scope.
pub(super) async fn validate_scalar_controls(initial: &Tensor, controls: &[&Tensor]) -> Result<()> {
    ensure!(
        matches!(
            initial.dtype(),
            clumsy_tensor::DType::F64 | clumsy_tensor::DType::DECIMAL512
        ),
        "scientific controls require F64 or DECIMAL512 state"
    );
    for value in std::iter::once(initial).chain(controls.iter().copied()) {
        ensure!(
            value.dtype() == initial.dtype() && value.device().same_device(&initial.device()),
            "solver control dtype/owner mismatch"
        );
        ensure!(
            value.gradient_spec().is_none_or(|g| g.dtype() == value.dtype()),
            "solver control cotangent dtype mismatch"
        );
    }
    for control in controls {
        ensure!(control.layout().rank() == 0, "solver controls require scalar rank");
        if initial.dtype() == clumsy_tensor::DType::F64 {
            number(control).await?;
        } else {
            execution::decimal_number(control).await?;
        }
    }
    Ok(())
}
pub(super) async fn validate_controls(initial: &Tensor, start: &Tensor, h: &Tensor, steps: usize) -> Result<()> {
    validate_scalar_controls(initial, &[start, h]).await?;
    if initial.dtype() == clumsy_tensor::DType::F64 {
        let t = number(start).await?;
        let step = number(h).await?;
        ensure!(
            step > 0. && (t + steps as f64 * step).is_finite(),
            "invalid solver time grid"
        );
    } else {
        let t = execution::decimal_number(start).await?;
        let step = execution::decimal_number(h).await?;
        ensure!(step > execution::Decimal::ZERO, "invalid solver time grid");
        let context = execution::Decimal::default_context();
        t.add_with_context(step.mul_with_context(execution::integer(steps), &context)?, &context)?;
    }
    Ok(())
}
// Coefficients and observation remain separate from the solver-order prefix.
#[allow(clippy::too_many_arguments)] // Keep controls, coefficient production and observation explicit at this solver seam.
pub(super) async fn rollout<C, V>(
    initial: &Tensor,
    start: f64,
    h: f64,
    steps: usize,
    order: usize,
    coefficient_order: usize,
    make: C,
    observe: V,
    cost: &mut Cost,
) -> Result<Vec<Tensor>>
where
    C: AsyncFnMut(&Tensor, &Tensor, usize, &mut Cost) -> Result<TaylorSeries>,
    V: AsyncFnMut(&TaylorSeries) -> Result<()>,
{
    let ctx = &Execution::from_tensor(initial);
    rollout_with_controls(
        initial,
        &ctx.scalar(start).await?,
        &ctx.scalar(h).await?,
        steps,
        order,
        coefficient_order,
        make,
        observe,
        cost,
    )
    .await
}
#[allow(clippy::too_many_arguments)] // Keep controls, coefficient production and observation explicit at this solver seam.
pub(super) async fn rollout_with_controls<C, V>(
    initial: &Tensor,
    start: &Tensor,
    h: &Tensor,
    steps: usize,
    order: usize,
    coefficient_order: usize,
    make: C,
    mut observe: V,
    cost: &mut Cost,
) -> Result<Vec<Tensor>>
where
    C: AsyncFnMut(&Tensor, &Tensor, usize, &mut Cost) -> Result<TaylorSeries>,
    V: AsyncFnMut(&TaylorSeries) -> Result<()>,
{
    let grid = TimeGrid::uniform(start, h, steps).await?;
    rollout_on_grid(
        initial,
        &grid,
        order,
        coefficient_order,
        make,
        async |a, _| observe(a).await,
        cost,
    )
    .await
}
pub(super) async fn rollout_on_grid<C, V>(
    initial: &Tensor,
    grid: &TimeGrid,
    order: usize,
    coefficient_order: usize,
    mut make: C,
    mut observe: V,
    cost: &mut Cost,
) -> Result<Vec<Tensor>>
where
    C: AsyncFnMut(&Tensor, &Tensor, usize, &mut Cost) -> Result<TaylorSeries>,
    V: AsyncFnMut(&TaylorSeries, &Tensor) -> Result<()>,
{
    let mut states = vec![initial.clone()];
    // No active step means controls/orders are unused and the original identity survives.
    if grid.len() == 0 {
        return Ok(states);
    }
    ensure!(
        (1..=8).contains(&order) && coefficient_order >= order && coefficient_order <= 8,
        "invalid rollout coefficient prefix"
    );
    grid.validate_for(initial).await?;
    for step in 0..grid.len() {
        let a = make(grid.time(step), states.last().unwrap(), coefficient_order, cost).await?;
        observe(&a, grid.interval(step)).await?;
        states.push(a.evaluate_through(grid.interval(step), order).await?);
    }
    Ok(states)
}
pub(super) async fn trajectory<F>(
    initial: &Tensor,
    start: f64,
    h: f64,
    steps: usize,
    order: usize,
    rhs: &F,
    cost: &mut Cost,
) -> Result<Vec<Tensor>>
where
    F: AsyncFn(&Tensor, &Tensor) -> Result<Tensor>,
{
    rollout(
        initial,
        start,
        h,
        steps,
        order,
        order,
        async |t, z, q, c| TaylorSeries::new(coefficients(t, z, q, rhs, c).await?),
        async |_| Ok(()),
        cost,
    )
    .await
}
pub(super) async fn neural_trajectory(
    p: &[Tensor],
    initial: &Tensor,
    h: f64,
    steps: usize,
    order: usize,
    cost: &mut Cost,
) -> Result<Vec<Tensor>> {
    let ctx = &Execution::from_tensor(initial);
    neural_trajectory_with_controls(
        p,
        initial,
        &ctx.scalar(0.).await?,
        &ctx.scalar(h).await?,
        steps,
        order,
        cost,
    )
    .await
}
pub(super) async fn neural_trajectory_with_controls(
    p: &[Tensor],
    initial: &Tensor,
    start: &Tensor,
    h: &Tensor,
    steps: usize,
    order: usize,
    cost: &mut Cost,
) -> Result<Vec<Tensor>> {
    neural_trajectory_on_grid(p, initial, &TimeGrid::uniform(start, h, steps).await?, order, cost).await
}
pub(super) async fn neural_trajectory_on_grid(
    p: &[Tensor],
    initial: &Tensor,
    grid: &TimeGrid,
    order: usize,
    cost: &mut Cost,
) -> Result<Vec<Tensor>> {
    validate_neural_trajectory(p, initial, grid, order).await?;
    let prepared = coefficients::PreparedField::new(coefficients::Field::Neural(p), cost)?;
    rollout_on_grid(
        initial,
        grid,
        order,
        order,
        async |t, z, q, c| prepared.coefficients(t, z, q, c).await,
        async |_, _| Ok(()),
        cost,
    )
    .await
}
pub(super) async fn validate_neural_trajectory(
    p: &[Tensor],
    initial: &Tensor,
    grid: &TimeGrid,
    order: usize,
) -> Result<()> {
    grid.validate_for(initial).await?;
    if grid.len() > 0 {
        ensure!((1..=8).contains(&order), "invalid neural rollout order");
        validate_scalar_controls(initial, &[]).await?;
        ensure!(
            initial.layout().rank() == 2 && initial.layout().dims().nth(1) == Some(2) && initial.numel() > 0,
            "neural state requires nonempty [batch,2]"
        );
        ensure!(p.len() == 4 && p[0].layout().rank() == 2, "neural parameter blocks");
        let width = p[0].layout().dims().nth(1).unwrap();
        ensure!(width > 0, "neural width must be positive");
        for (parameter, shape) in p.iter().zip([vec![3, width], vec![width], vec![width, 2], vec![2]]) {
            ensure!(
                parameter.layout().dims().eq(shape)
                    && parameter.dtype() == initial.dtype()
                    && parameter.device().same_device(&initial.device())
                    && parameter.gradient_spec().is_none_or(|g| g.dtype() == parameter.dtype()),
                "neural parameter shape/dtype/owner/cotangent mismatch"
            );
        }
    }
    Ok(())
}
fn riccati_reference(mut y: f64, a: f64, h: f64, steps: usize, order: usize) -> [f64; 3] {
    let mut da = 0.;
    let mut dy = 1.;
    for _ in 0..steps {
        let mut next = 0.;
        let mut fy = 0.;
        let mut fa = 0.;
        for k in 0..=order {
            next += a.powi(k as i32) * y.powi(k as i32 + 1) * h.powi(k as i32);
            fy += (k + 1) as f64 * a.powi(k as i32) * y.powi(k as i32) * h.powi(k as i32);
            if k > 0 {
                fa += k as f64 * a.powi(k as i32 - 1) * y.powi(k as i32 + 1) * h.powi(k as i32);
            }
        }
        da = fy * da + fa;
        dy *= fy;
        y = next;
    }
    [y, da, dy]
}
fn timed_reference(mut y: f64, a: f64, start: f64, h: f64, steps: usize, order: usize) -> [f64; 3] {
    let mut da = 0.;
    let mut dy = 1.;
    for n in 0..steps {
        let t = start + n as f64 * h;
        let r = [
            1.,
            a * t,
            a / 2. + a * a * t * t / 2.,
            a * a * t / 2. + a.powi(3) * t.powi(3) / 6.,
            a * a / 8. + a.powi(3) * t * t / 4. + a.powi(4) * t.powi(4) / 24.,
        ];
        let dr = [
            0.,
            t,
            0.5 + a * t * t,
            a * t + a * a * t.powi(3) / 2.,
            a / 4. + 3. * a * a * t * t / 4. + a.powi(3) * t.powi(4) / 6.,
        ];
        let scale = (0..=order).map(|k| r[k] * h.powi(k as i32)).sum::<f64>();
        let partial = (0..=order).map(|k| dr[k] * h.powi(k as i32)).sum::<f64>();
        da = scale * da + y * partial;
        dy *= scale;
        y *= scale;
    }
    [y, da, dy]
}
type Matrix = [[f64; 2]; 2];
fn mm(a: Matrix, b: Matrix) -> Matrix {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ],
    ]
}
fn mv(a: Matrix, y: [f64; 2]) -> [f64; 2] {
    [a[0][0] * y[0] + a[0][1] * y[1], a[1][0] * y[0] + a[1][1] * y[1]]
}
pub(super) fn matrix_reference(
    a: Matrix,
    e: Matrix,
    mut y: [f64; 2],
    mut d: [f64; 2],
    h: f64,
    steps: usize,
    order: usize,
) -> ([f64; 2], [f64; 2]) {
    let mut power = [[1., 0.], [0., 1.]];
    let mut derivative = [[0.; 2]; 2];
    let mut r = power;
    let mut dr = derivative;
    let mut factor = 1.;
    for k in 1..=order {
        let left = mm(e, power);
        let right = mm(a, derivative);
        power = mm(a, power);
        factor *= h / k as f64;
        for i in 0..2 {
            for j in 0..2 {
                derivative[i][j] = left[i][j] + right[i][j];
                r[i][j] += factor * power[i][j];
                dr[i][j] += factor * derivative[i][j];
            }
        }
    }
    for _ in 0..steps {
        let rd = mv(r, d);
        let extra = mv(dr, y);
        d = [rd[0] + extra[0], rd[1] + extra[1]];
        y = mv(r, y);
    }
    (y, d)
}
pub(super) async fn neural_rhs(p: &[Tensor], time: &Tensor, z: &Tensor) -> Result<Tensor> {
    let n = z.numel() / 2;
    let input = shape::cat(&[&time.broadcast_as(&[n, 1])?, z], 1).await?;
    mlp(p, &input).await
}
pub(super) async fn initial_states(ctx: &Execution, n: usize, seed: u64) -> Result<Tensor> {
    let mut rng = Random(seed);
    ctx.tensor(&(0..n * 2).map(|_| 2. * rng.unit() - 1.).collect::<Vec<_>>(), &[n, 2])
        .await
}
pub(super) async fn observations(initial: &Tensor, h: f64, steps: usize) -> Result<Vec<Tensor>> {
    observations_at(initial, &(1..=steps).map(|k| k as f64 * h).collect::<Vec<_>>()).await
}
pub(super) async fn observations_at(initial: &Tensor, elapsed: &[f64]) -> Result<Vec<Tensor>> {
    let ctx = &Execution::from_tensor(initial);
    let z = values(initial).await?;
    let n = z.len() / 2;
    let mut targets = Vec::new();
    for &t in elapsed {
        let decay = (-0.1 * t).exp();
        let (s, c) = t.sin_cos();
        let mut out = Vec::new();
        for row in z.as_chunks::<2>().0 {
            out.extend([decay * (c * row[0] - s * row[1]), decay * (s * row[0] + c * row[1])]);
        }
        targets.push(ctx.tensor(&out, &[n, 2]).await?);
    }
    Ok(targets)
}
// Fixed analytic observations are snapshots, independent of inferred parameters
// and live solver controls. Keep their exact decimal inputs out of binary floats.
pub(super) async fn observations_at_decimal(initial: &Tensor, elapsed: &[execution::Decimal]) -> Result<Vec<Tensor>> {
    use execution::{
        Decimal,
        decimal_values,
    };
    ensure!(
        initial.dtype() == clumsy_tensor::DType::DECIMAL512
            && initial.layout().rank() == 2
            && initial.layout().dims().nth(1) == Some(2),
        "decimal observations require [batch,2] DECIMAL512 state"
    );
    let ctx = Execution::from_tensor(initial);
    let input = decimal_values(initial).await?;
    let context = Decimal::default_context();
    let damping = Decimal::from_parts(-clumsy_compute::BigInteger::ONE, 1);
    let mut decoded = Vec::new();
    for &time in elapsed {
        let decay = damping.mul_with_context(time, &context)?.exp_with_context(&context)?;
        let sine = time.sin_with_context(&context)?;
        let cosine = time.cos_with_context(&context)?;
        let mut values = Vec::new();
        for row in input.as_chunks::<2>().0 {
            let x = cosine
                .mul_with_context(row[0], &context)?
                .sub_with_context(sine.mul_with_context(row[1], &context)?, &context)?;
            let y = sine
                .mul_with_context(row[0], &context)?
                .add_with_context(cosine.mul_with_context(row[1], &context)?, &context)?;
            values.extend([
                decay.mul_with_context(x, &context)?,
                decay.mul_with_context(y, &context)?,
            ]);
        }
        decoded.push(values);
    }
    // Validate all host arithmetic before uploading any observation in the set.
    let mut targets = Vec::new();
    for values in decoded {
        targets.push(ctx.tensor(&values, &[input.len() / 2, 2]).await?);
    }
    Ok(targets)
}
pub(super) async fn observations_on_grid(initial: &Tensor, grid: &TimeGrid) -> Result<Vec<Tensor>> {
    grid.validate_for(initial).await?;
    match initial.dtype() {
        clumsy_tensor::DType::F64 => observations_at(initial, grid.elapsed()?).await,
        clumsy_tensor::DType::DECIMAL512 => observations_at_decimal(initial, grid.decimal_elapsed()?).await,
        _ => anyhow::bail!("observations require F64 or DECIMAL512 state"),
    }
}
pub(super) async fn observation_loss(states: &[Tensor], targets: &[Tensor]) -> Result<Tensor> {
    let initial = states.first().context("observation loss needs an initial state")?;
    let ctx = Execution::from_tensor(initial);
    ensure!(
        states.len() == targets.len() + 1,
        "observation state/target count mismatch"
    );
    validate_scalar_controls(initial, &[]).await?;
    ensure!(
        initial.numel() > 0 || targets.is_empty(),
        "observation loss needs a nonempty batch"
    );
    for tensor in states.iter().chain(targets) {
        ensure!(
            tensor.dtype() == initial.dtype()
                && tensor.device().same_device(&initial.device())
                && tensor.layout().dims().eq(initial.layout().dims()),
            "observation dtype/owner/shape mismatch"
        );
    }
    let decimal = initial.dtype() == clumsy_tensor::DType::DECIMAL512;
    let mut loss = if decimal {
        ctx.scalar(execution::Decimal::ZERO).await?
    } else {
        ctx.scalar(0.).await?
    };
    for (state, target) in states[1..].iter().zip(targets) {
        let mean = state.sub(target).await?.sqr().await?.mean(.., false).await?;
        let term = if decimal {
            mean.div_scalar(execution::integer(2 * targets.len())).await?
        } else {
            mean.mul_scalar(0.5 / targets.len() as f64).await?
        };
        loss = loss.add(&term).await?;
    }
    Ok(loss)
}
pub(super) async fn neural_loss(
    p: &[Tensor],
    initial: &Tensor,
    targets: &[Tensor],
    h: f64,
    order: usize,
    cost: &mut Cost,
) -> Result<Tensor> {
    let ctx = &Execution::from_tensor(initial);
    neural_loss_with_controls(
        p,
        initial,
        targets,
        &ctx.scalar(0.).await?,
        &ctx.scalar(h).await?,
        order,
        cost,
    )
    .await
}
pub(super) async fn neural_loss_with_controls(
    p: &[Tensor],
    initial: &Tensor,
    targets: &[Tensor],
    start: &Tensor,
    h: &Tensor,
    order: usize,
    cost: &mut Cost,
) -> Result<Tensor> {
    neural_loss_on_grid(
        p,
        initial,
        targets,
        &TimeGrid::uniform(start, h, targets.len()).await?,
        order,
        cost,
    )
    .await
}
pub(super) async fn neural_loss_on_grid(
    p: &[Tensor],
    initial: &Tensor,
    targets: &[Tensor],
    grid: &TimeGrid,
    order: usize,
    cost: &mut Cost,
) -> Result<Tensor> {
    validate_neural_targets(initial, targets, grid)?;
    let states = neural_trajectory_on_grid(p, initial, grid, order, cost).await?;
    observation_loss(&states, targets).await
}
pub(super) fn validate_neural_targets(initial: &Tensor, targets: &[Tensor], grid: &TimeGrid) -> Result<()> {
    ensure!(targets.len() == grid.len(), "time grid and observation lengths differ");
    for target in targets {
        ensure!(
            target.layout().dims().eq(initial.layout().dims())
                && target.dtype() == initial.dtype()
                && target.device().same_device(&initial.device())
                && target.gradient_spec().is_none_or(|g| g.dtype() == target.dtype()),
            "neural observation shape/dtype/owner/cotangent mismatch"
        );
    }
    Ok(())
}
pub async fn verify(ctx: &Execution) -> Result<Value> {
    let start = Instant::now();
    let mut cases = Vec::new();
    for order in [2, 4] {
        let a = ctx.scalar(0.4).await?.with_grad()?;
        let initial = ctx.scalar(0.8).await?.with_grad()?;
        let mut cost = Cost::default();
        let rhs = async |_: &Tensor, y: &Tensor| a.mul(&y.sqr().await?).await;
        let series = coefficients(&ctx.scalar(0.).await?, &initial, order, &rhs, &mut cost).await?;
        for (k, value) in series.iter().enumerate() {
            close(
                number(value).await?,
                0.4f64.powi(k as i32) * 0.8f64.powi(k as i32 + 1),
                2e-11,
            )?;
        }
        let states = trajectory(&initial, 0., 0.1, 3, order, &rhs, &mut cost).await?;
        let last = states.last().unwrap();
        let g = grad(last, &[&a, &initial]).await?;
        let reference = riccati_reference(0.8, 0.4, 0.1, 3, order);
        for (actual, expected) in [number(last).await?, number(&g[0]).await?, number(&g[1]).await?]
            .into_iter()
            .zip(reference)
        {
            close(actual, expected, 3e-10)?;
        }
        cases.push(json!({"case":"riccati","order":order,"steps":3,"value_da_dinitial":reference}));
        let a = ctx.scalar(0.3).await?.with_grad()?;
        let initial = ctx.scalar(0.7).await?.with_grad()?;
        let states = trajectory(
            &initial,
            0.4,
            0.1,
            3,
            order,
            &async |t, y| a.mul(t).await?.mul(y).await,
            &mut Cost::default(),
        )
        .await?;
        let last = states.last().unwrap();
        let g = grad(last, &[&a, &initial]).await?;
        let reference = timed_reference(0.7, 0.3, 0.4, 0.1, 3, order);
        for (actual, expected) in [number(last).await?, number(&g[0]).await?, number(&g[1]).await?]
            .into_iter()
            .zip(reference)
        {
            close(actual, expected, 3e-10)?;
        }
        cases.push(json!({"case":"nonautonomous-a-t-y","order":order,"steps":3,"value_da_dinitial":reference}));
        let a_values = [[0., -1.], [1., 0.]];
        let e = [[0.3, 0.2], [0.1, -0.4]];
        let dz = [0.2, -0.1];
        let z = [1., 0.3];
        let w = [0.7, -0.2];
        let a = ctx.tensor(&a_values.concat(), &[2, 2]).await?.with_grad()?;
        let initial = ctx.tensor(&z, &[2, 1]).await?.with_grad()?;
        let states = trajectory(
            &initial,
            0.,
            0.1,
            3,
            order,
            &async |_, y| a.matmul(y, None).await,
            &mut Cost::default(),
        )
        .await?;
        let last = states.last().unwrap();
        let objective = last.mul(&ctx.tensor(&w, &[2, 1]).await?).await?.sum(.., false).await?;
        let g = grad(&objective, &[&a, &initial]).await?;
        let (reference, da) = matrix_reference(a_values, e, z, [0.; 2], 0.1, 3, order);
        let (_, dy) = matrix_reference(a_values, [[0.; 2]; 2], z, dz, 0.1, 3, order);
        for (actual, expected) in values(last).await?.into_iter().zip(reference) {
            close(actual, expected, 3e-10)?;
        }
        let ga = values(&g[0])
            .await?
            .iter()
            .zip(e.concat())
            .map(|(a, b)| a * b)
            .sum::<f64>();
        let gy = values(&g[1]).await?.iter().zip(dz).map(|(a, b)| a * b).sum::<f64>();
        close(ga, da[0] * w[0] + da[1] * w[1], 3e-10)?;
        close(gy, dy[0] * w[0] + dy[1] * w[1], 3e-10)?;
        cases.push(json!({"case":"matrix-noncommuting-direction","order":order,"steps":3,"parameter_direction":ga,"initial_direction":gy}));
    }
    let a = ctx.scalar(0.3).await?.with_grad()?;
    let y = ctx.scalar(0.8).await?.with_grad()?;
    let exponential = coefficients(
        &ctx.scalar(0.).await?,
        &y,
        4,
        &async |_, z| a.mul(z).await,
        &mut Cost::default(),
    )
    .await?;
    let mut expected = 0.8;
    for (k, c) in exponential.iter().enumerate() {
        if k > 0 {
            expected *= 0.3 / k as f64;
        }
        close(number(c).await?, expected, 2e-11)?;
    }
    let mut convergence = Vec::new();
    for order in [2, 4] {
        let exact = 0.8 * (0.3f64 * 0.4).exp();
        let mut errors = Vec::new();
        for steps in [2, 4] {
            let z = trajectory(
                &y,
                0.,
                0.4 / steps as f64,
                steps,
                order,
                &async |_, z| a.mul(z).await,
                &mut Cost::default(),
            )
            .await?;
            errors.push((number(z.last().unwrap()).await? - exact).abs());
        }
        ensure!(
            errors[1] < errors[0],
            "step halving did not reduce continuous-solution error"
        );
        convergence
            .push(json!({"case":"exponential","order":order,"final_time":0.4,"steps":[2,4],"absolute_errors":errors}));
    }
    let p = parameters(ctx, 3, 2, 2, 43).await?;
    let initial = initial_states(ctx, 2, 61).await?;
    let targets = observations(&initial, 0.05, 2).await?;
    let parameter_fd = directional_check("neural-ODE-whole-rollout-parameters", &p, async |p| {
        neural_loss(p, &initial, &targets, 0.05, 4, &mut Cost::default()).await
    })
    .await?;
    let initial_fd = directional_check("neural-ODE-whole-rollout-initial-state", &[initial], async |z| {
        neural_loss(&p, &z[0], &targets, 0.05, 4, &mut Cost::default()).await
    })
    .await?;
    Ok(
        json!({"references":cases,"exponential_coefficients":"passed","continuous_convergence":convergence,
        "parameter_finite_difference":parameter_fd,"initial_state_finite_difference":initial_fd,
        "cost_per_step":{"order2":{"rhs":2,"jvp":1},"order4":{"rhs":4,"jvp":6}},
        "seconds":start.elapsed().as_secs_f64()}),
    )
}
pub async fn train(ctx: &Execution, args: &Args, producer: &Value) -> Result<Value> {
    let grid = TimeGrid::from_args(ctx, args).await?;
    let initial = initial_states(ctx, args.batch, args.seed ^ 0x747261696e).await?;
    let targets = observations_on_grid(&initial, &grid).await?;
    let validation = initial_states(ctx, args.batch, args.seed ^ 0x76616c).await?;
    let vt = observations_on_grid(&validation, &grid).await?;
    let test = initial_states(ctx, args.batch, args.seed ^ 0x74657374).await?;
    let tt = observations_on_grid(&test, &grid).await?;
    let fixed = experiment::tensor_digest(
        &[
            vec![&initial, &validation, &test],
            targets.iter().chain(&vt).chain(&tt).collect(),
        ]
        .concat(),
    )
    .await?;
    let (mut session,mut p,_)=experiment::Session::begin(&args.experiment,args.iterations,
        protocol(args,json!({"generator":"damped-rotation-v1","samples_targets_sha256":fixed,"time_grid":grid.identity(args).await?})),
        &parameters(ctx,3,args.width,2,args.seed).await?,None,producer).await?;
    let initial_parameters = report_parameters(&p).await?;
    let mut first_gradient = Value::Null;
    let mut before_cost = Cost::for_engine(args.coefficient_engine);
    let before = number(&neural_loss_on_grid(&p, &validation, &vt, &grid, args.order, &mut before_cost).await?).await?;
    let mut trace = Vec::new();
    let mut cost = Cost::for_engine(args.coefficient_engine);
    let start = Instant::now();
    let mut construction_seconds = 0.;
    let mut backward_seconds = 0.;
    let config = newton_config(args);
    let mut optimizer_seconds = 0.;
    let mut accepted_updates = 0;
    let mut cg_iterations = 0;
    let mut optimizer_termination = if args.experiment.evaluate_only {
        "evaluation_only"
    } else if session.start == session.end {
        "no_updates_requested"
    } else {
        "iteration_limit"
    };
    for iteration in session.start..session.end {
        let (point, stop) = match args.optimizer {
            OptimizerChoice::GaussNewton => anyhow::bail!("Gauss-Newton requires hamiltonian-fit"),
            OptimizerChoice::Sgd => {
                p = leaves(&p)?;
                let now = Instant::now();
                let loss = neural_loss_on_grid(&p, &initial, &targets, &grid, args.order, &mut cost).await?;
                let value = number(&loss).await?;
                construction_seconds += now.elapsed().as_secs_f64();
                let now = Instant::now();
                let gradient = grad(&loss, &p.iter().collect::<Vec<_>>()).await?;
                finite(&gradient).await?;
                backward_seconds += now.elapsed().as_secs_f64();
                if iteration == session.start {
                    first_gradient = report_parameters(&gradient).await?;
                }
                let gradient_sha256 = experiment::tensor_digest(&gradient.iter().collect::<Vec<_>>()).await?;
                p = update(&p, &gradient, args.learning_rate).await?;
                finite(&p).await?;
                (
                    json!({"iteration":iteration+1,"loss":value,"gradient_sha256":gradient_sha256}),
                    false,
                )
            }
            OptimizerChoice::NewtonCg => {
                let now = Instant::now();
                let step = newton_cg_step(&p, &config, async |trial: &[Tensor]| {
                    let now = Instant::now();
                    let result = neural_loss_on_grid(trial, &initial, &targets, &grid, args.order, &mut cost).await;
                    construction_seconds += now.elapsed().as_secs_f64();
                    result
                })
                .await?;
                optimizer_seconds += now.elapsed().as_secs_f64();
                finite(&step.gradients).await?;
                if iteration == session.start {
                    first_gradient = report_parameters(&step.gradients).await?;
                }
                let r = &step.report;
                let accepted = matches!(r.status, NewtonCgStatus::Accepted);
                let stop = !accepted;
                if accepted {
                    ensure!(
                        r.loss_after <= r.loss_before,
                        "accepted Newton-CG step increased training loss"
                    );
                    accepted_updates += 1;
                    p = step.parameters;
                    finite(&p).await?;
                } else {
                    // A rejected trial or converged gradient does not complete an update.
                    // Session::finish must record the actual accepted-update boundary.
                    session.end = iteration;
                    optimizer_termination = match r.status {
                        NewtonCgStatus::GradientConverged => "gradient_converged",
                        NewtonCgStatus::LineSearchFailed => "line_search_failed",
                        NewtonCgStatus::Accepted => unreachable!(),
                    };
                }
                let cg = r.cg.as_ref().map(|cg| {
                    cg_iterations += cg.iterations;
                    json!({"iterations":cg.iterations,"initial_residual_norm":cg.initial_residual_norm,
                        "residual_norm":cg.residual_norm,"termination":format!("{:?}",cg.termination)})
                });
                (
                    json!({"request":iteration+1,"completed_updates":iteration+usize::from(accepted),
                    "status":format!("{:?}",r.status),"loss_before":r.loss_before,"loss_after":r.loss_after,
                    "gradient_norm":r.gradient_norm,"cg":cg,"step_size":r.step_size,"backtracks":r.backtracks,
                    "used_gradient_fallback":r.used_gradient_fallback,"objective_evaluations":r.objective_evaluations}),
                    stop,
                )
            }
        };
        if iteration == 0 || (iteration + 1) % 10 == 0 || stop {
            println!("{point}");
        }
        trace.push(point);
        if stop {
            break;
        }
    }
    ctx.device.synchronize().await?;
    let training_seconds = start.elapsed().as_secs_f64();
    let mut after_cost = Cost::for_engine(args.coefficient_engine);
    let mut test_cost = Cost::for_engine(args.coefficient_engine);
    let mut prediction_cost = Cost::for_engine(args.coefficient_engine);
    let after = number(&neural_loss_on_grid(&p, &validation, &vt, &grid, args.order, &mut after_cost).await?).await?;
    let test_loss = number(&neural_loss_on_grid(&p, &test, &tt, &grid, args.order, &mut test_cost).await?).await?;
    let predictions = neural_trajectory_on_grid(&p, &test, &grid, args.order, &mut prediction_cost).await?;
    let final_parameters = report_parameters(&p).await?;
    ensure!(
        session.start == session.end || initial_parameters != final_parameters,
        "neural parameters unchanged"
    );
    ensure!(
        session.end > 0 || args.experiment.checkpoint.is_none(),
        "no update was accepted; a resumable checkpoint requires at least one completed update"
    );
    let mut segment = session.finish(&p, None).await?;
    if matches!(args.optimizer, OptimizerChoice::NewtonCg) {
        segment["checkpoint_boundary"] =
            json!("completed accepted Newton-CG updates; no live graphs or partial trial updates");
        segment["trace_scope"] =
            json!("this invocation only; absolute step requests; a stopped request does not advance completed_updates");
    }
    let training_before = trace
        .first()
        .map(|point| point["loss_before"].clone())
        .unwrap_or(Value::Null);
    let training_after = trace
        .last()
        .map(|point| point["loss_after"].clone())
        .unwrap_or(Value::Null);
    let mut report = json!({"status":"completed","workload":"neural vector field fitted through a Taylor rollout",
        "time_grid":grid.report(args).await?,
        "target":"two-dimensional damped rotation, damping 0.1 and angular speed 1; analytic observations",
        "validation_initial_half_mse":before,"validation_final_half_mse":after,"test_final_half_mse":test_loss,
        "training_seconds":training_seconds,"construction_seconds":construction_seconds,"backward_seconds":backward_seconds,
        "training_rhs_evaluations":cost.rhs,"training_jvp_sweeps":cost.jvp,"coefficient_work":cost.work.report(),
        "training_parameter_series":cost.parameter_series,"trace":trace,
        "phase_work":{"validation_initial":before_cost.report(),"training":cost.report(),
            "validation_final":after_cost.report(),"test":test_cost.report(),"predictions":prediction_cost.report()},
        "training_samples":values(&initial).await?,"validation_samples":values(&validation).await?,"test_samples":values(&test).await?,
        "observations":values_many(&targets).await?,
        "test_predictions":values_many(&predictions).await?,
        "initial_parameters":initial_parameters,"parameters":final_parameters,"segment":segment,"first_update_gradient":first_gradient,
        "derivative_contract":"same truncated fixed-step map; history retained across every step",
        "acceptance":"finite end-to-end updates; accuracy tuning deferred"});
    if matches!(args.optimizer, OptimizerChoice::NewtonCg) {
        report.as_object_mut().unwrap().remove("backward_seconds");
        report["optimizer"] = json!("newton-cg");
        report["newton_cg"] = newton_configuration(args);
        report["optimizer_termination"] = json!(optimizer_termination);
        report["accepted_updates"] = json!(accepted_updates);
        report["cg_iterations"] = json!(cg_iterations);
        report["optimizer_seconds"] = json!(optimizer_seconds);
        report["timing_scope"] = json!(
            "optimizer_seconds includes the original objective, gradient graph, CG and trial evaluations; construction_seconds is its objective-callback subset"
        );
        report["training_initial_half_mse"] = training_before;
        report["training_final_half_mse"] = training_after;
        report["acceptance"] = json!(
            "finite execution; accepted Newton-CG updates satisfy the configured Armijo decrease; termination and held-out quality are reported separately"
        );
    }
    Ok(report)
}
