//! Fixed-observation inverse dynamics with live constrained parameters and initial states.
use super::*;
use clumsy_tensor::operation::shape;
#[path = "decimal_inverse.rs"]
mod decimal_verification;
#[path = "inverse_verify.rs"]
mod verification;
pub(super) async fn qualify_decimal(ctx: &Execution, producer: &Value) -> Result<Value> {
    decimal_verification::verify(ctx, producer).await
}
const DAMPING_FLOOR: f64 = 0.01;
const TRUE_DAMPING: f64 = 0.1;
const TRUE_ROTATION: f64 = 1.;

async fn validate_state(initial: &Tensor) -> Result<usize> {
    let shape = initial.layout().dims().collect::<Vec<_>>();
    ensure!(
        shape.len() == 2 && shape[0] == 2 && shape[1] > 0,
        "inverse state requires [2,batch]"
    );
    ode::validate_scalar_controls(initial, &[]).await?;
    if initial.dtype() == clumsy_tensor::DType::F64 {
        finite(std::slice::from_ref(initial)).await?;
    } else {
        execution::decimal_values(initial).await?;
    }
    Ok(shape[1])
}
fn intervals(times: &[f64], start: f64) -> Result<Vec<f64>> {
    ensure!(
        !times.is_empty() && times.len() <= 64,
        "inverse observations require 1..64 timestamps"
    );
    ensure!(start.is_finite() && start >= 0., "invalid inverse initial time");
    let mut previous = start;
    let mut h = Vec::new();
    for &time in times {
        ensure!(
            time.is_finite() && time > previous,
            "observation times must be finite and strictly increasing after the initial time"
        );
        let step = time - previous;
        ensure!(step.is_finite() && step > 0., "invalid observation interval");
        h.push(step);
        previous = time;
    }
    Ok(h)
}
// Targets depend only on fixed data and requested times, never the inferred state,
// current parameters, or the solver's accumulated floating-point clock.
async fn analytic_targets(initial: &Tensor, times: &[f64]) -> Result<Vec<Tensor>> {
    let ctx = &Execution::from_tensor(initial);
    let batch = validate_state(initial).await?;
    let z = values(initial).await?;
    let mut targets = Vec::new();
    for &t in times {
        ensure!(t.is_finite() && t > 0., "invalid observation time");
        let decay = (-TRUE_DAMPING * t).exp();
        let (s, c) = (TRUE_ROTATION * t).sin_cos();
        let mut target = vec![0.; 2 * batch];
        for b in 0..batch {
            target[b] = decay * (c * z[b] - s * z[batch + b]);
            target[batch + b] = decay * (s * z[b] + c * z[batch + b]);
        }
        targets.push(ctx.tensor(&target, &[2, batch]).await?);
    }
    Ok(targets)
}
struct Observations<T = f64> {
    times: Vec<T>,
    grid: TimeGrid,
    targets: Vec<Tensor>,
    substeps: usize,
}
impl Observations {
    async fn new(initial: &Tensor, times: Vec<f64>, start: f64, repeated: Option<&[f64]>) -> Result<Self> {
        let ctx = &Execution::from_tensor(initial);
        let requested = intervals(&times, start)?;
        let h = repeated.unwrap_or(&requested);
        ensure!(h.len() == times.len(), "inverse interval/observation lengths differ");
        let grid = TimeGrid::from_intervals(&ctx.scalar(start).await?, &ctx.scalars(h).await?).await?;
        let targets = analytic_targets(initial, &times).await?;
        Ok(Self {
            times,
            grid,
            targets,
            substeps: 1,
        })
    }
    async fn identity(&self) -> Result<Value> {
        let mut interval_bits = Vec::new();
        let mut point_bits = Vec::new();
        for i in 0..self.grid.len() {
            interval_bits.push(number(self.grid.interval(i)).await?.to_bits());
        }
        for i in 0..=self.grid.len() {
            point_bits.push(number(self.grid.time(i)).await?.to_bits());
        }
        Ok(
            json!({"mode":"fixed-observation-times-v1","requested_time_bits":self.times.iter().map(|v|v.to_bits()).collect::<Vec<_>>(),
            "interval_bits":interval_bits,"point_bits":point_bits}),
        )
    }
    async fn report(&self) -> Result<Value> {
        let mut points = Vec::new();
        let mut intervals = Vec::new();
        for i in 0..=self.grid.len() {
            points.push(number(self.grid.time(i)).await?);
        }
        for i in 0..self.grid.len() {
            intervals.push(number(self.grid.interval(i)).await?);
        }
        let mut report = json!({"requested_times":self.times,"realized_points":points,
            "intervals":intervals,
            "clock_residuals":points[1..].iter().zip(&self.times).map(|(a,b)|a-b).collect::<Vec<_>>(),
            "targets":values_many(&self.targets).await?});
        if self.substeps > 1 {
            let grid = self.integration_grid().await?;
            let mut observed = Vec::new();
            let mut intervals = Vec::new();
            for i in 0..=self.times.len() {
                observed.push(number(grid.time(i * self.substeps)).await?);
            }
            for i in 0..grid.len() {
                intervals.push(number(grid.interval(i)).await?);
            }
            report["integration"] = json!({"substeps_per_observation":self.substeps,
                "intervals":intervals,
                "observation_indices":(0..=self.times.len()).map(|i|i*self.substeps).collect::<Vec<_>>(),
                "observation_points":observed,"clock_residuals":observed[1..].iter().zip(&self.times).map(|(a,b)|a-b).collect::<Vec<_>>()});
        }
        Ok(report)
    }
}
impl<T> Observations<T> {
    async fn integration_grid(&self) -> Result<TimeGrid> {
        ensure!(
            (1..=16).contains(&self.substeps) && self.grid.len() * self.substeps <= 64,
            "invalid inverse integration refinement"
        );
        let mut intervals = Vec::new();
        for i in 0..self.grid.len() {
            let h = if self.grid.interval(i).dtype() == clumsy_tensor::DType::DECIMAL512 {
                self.grid
                    .interval(i)
                    .div_scalar(execution::integer(self.substeps))
                    .await?
            } else {
                self.grid.interval(i).div_scalar(self.substeps as f64).await?
            };
            for _ in 0..self.substeps {
                intervals.push(h.clone());
            }
        }
        TimeGrid::from_intervals(self.grid.time(0), &intervals).await
    }
}
impl Observations<execution::Decimal> {
    async fn new_decimal(
        initial: &Tensor,
        times: Vec<execution::Decimal>,
        start: execution::Decimal,
        repeated: Option<&[execution::Decimal]>,
    ) -> Result<Self> {
        use execution::Decimal;
        ensure!(
            initial.dtype() == clumsy_tensor::DType::DECIMAL512,
            "decimal inverse observations require DECIMAL512 state"
        );
        validate_state(initial).await?;
        ensure!(
            !times.is_empty() && times.len() <= 64,
            "inverse observations require 1..64 timestamps"
        );
        ensure!(start >= Decimal::ZERO, "invalid inverse initial time");
        let context = Decimal::default_context();
        let mut previous = start;
        let mut requested = Vec::new();
        for &time in &times {
            ensure!(
                time > previous,
                "observation times must be strictly increasing after the initial time"
            );
            let step = time.sub_with_context(previous, &context)?;
            ensure!(step > Decimal::ZERO, "invalid observation interval");
            requested.push(step);
            previous = time;
        }
        let ctx = Execution::from_tensor(initial);
        let h = repeated.unwrap_or(&requested);
        ensure!(h.len() == times.len(), "inverse interval/observation lengths differ");
        let grid = TimeGrid::from_intervals(&ctx.scalar(start).await?, &ctx.scalars(h).await?).await?;
        // Requested times remain relative to the known generator's origin, including forecasts.
        let targets = ode::observations_at_decimal(&initial.permute(&[1, 0])?, &times)
            .await?
            .into_iter()
            .map(|target| target.permute(&[1, 0]))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            times,
            grid,
            targets,
            substeps: 1,
        })
    }
}
struct Data {
    known: Tensor,
    train: Observations,
    validation: Observations,
    forecast: Observations,
}
impl Data {
    async fn refine(mut self, substeps: usize) -> Result<Self> {
        for observations in [&mut self.train, &mut self.validation, &mut self.forecast] {
            observations.substeps = substeps;
            if substeps != 1 {
                observations.integration_grid().await?;
            }
        }
        Ok(self)
    }
    async fn new(known: Tensor, times: Vec<f64>) -> Result<Self> {
        validate_state(&known).await?;
        let h = intervals(&times, 0.)?;
        let terminal = *times.last().unwrap();
        let mut previous = 0.;
        let midpoints = times
            .iter()
            .map(|&t| {
                let midpoint = previous + (t - previous) * 0.5;
                previous = t;
                midpoint
            })
            .collect();
        let future = times.iter().map(|t| terminal + t).collect();
        let validation = Observations::new(&known, midpoints, 0., None).await?;
        // Continue the fitted prefix over exactly the same intervals, without a detach.
        let forecast = Observations::new(&known, future, terminal, Some(&h)).await?;
        let train = Observations::new(&known, times, 0., None).await?;
        Ok(Self {
            known,
            train,
            validation,
            forecast,
        })
    }
    async fn digest(&self) -> Result<String> {
        experiment::tensor_digest(
            &[
                vec![&self.known],
                self.train
                    .targets
                    .iter()
                    .chain(&self.validation.targets)
                    .chain(&self.forecast.targets)
                    .collect(),
            ]
            .concat(),
        )
        .await
    }
    async fn grids(&self) -> Result<Value> {
        Ok(
            json!({"train":self.train.identity().await?,"validation":self.validation.identity().await?,"forecast":self.forecast.identity().await?}),
        )
    }
}
async fn initial<'a>(p: &'a [Tensor], known: &'a Tensor, learn: bool) -> Result<&'a Tensor> {
    ensure!(p.len() == if learn { 3 } else { 2 }, "inverse parameter block count");
    let batch = validate_state(known).await?;
    let z = if learn { &p[2] } else { known };
    ensure!(
        validate_state(z).await? == batch,
        "inverse initial-state batch mismatch"
    );
    Ok(z)
}
async fn matrix(p: &[Tensor], initial: &Tensor) -> Result<Tensor> {
    ensure!(p.len() >= 2, "inverse physical parameter blocks");
    ode::validate_scalar_controls(initial, &[&p[0], &p[1]]).await?;
    if initial.dtype() == clumsy_tensor::DType::DECIMAL512 {
        use execution::{
            Decimal,
            decimal_number,
        };
        let floor = Decimal::from_parts(clumsy_compute::BigInteger::ONE, 2);
        let raw = decimal_number(&p[0]).await?;
        let context = Decimal::default_context();
        // Reject unrepresentable transforms, including minimum-value negation,
        // before live operators can panic. Repeat the accepted computation below
        // with the original tensors so admission does not replace their history.
        raw.mul_with_context(raw, &context)?.add_with_context(floor, &context)?;
        decimal_number(&p[1]).await?.neg_with_context(&context)?;
        let ctx = Execution::from_tensor(initial);
        let damping = p[0].sqr().await?.add(&ctx.scalar(floor).await?).await?;
        let negative = damping.neg().await?.reshape(&[1])?;
        let rotation = p[1].reshape(&[1])?;
        let clockwise = rotation.neg().await?;
        return shape::cat(&[&negative, &clockwise, &rotation, &negative], 0)
            .await?
            .reshape(&[2, 2]);
    }
    let damping = p[0].sqr().await?.add_scalar(DAMPING_FLOOR).await?;
    ensure!(values(&damping).await?[0].is_finite(), "nonfinite transformed damping");
    let negative = damping.mul_scalar(-1.).await?.reshape(&[1])?;
    let rotation = p[1].reshape(&[1])?;
    let clockwise = rotation.mul_scalar(-1.).await?;
    shape::cat(&[&negative, &clockwise, &rotation, &negative], 0)
        .await?
        .reshape(&[2, 2])
}
struct Fit {
    loss: Tensor,
    states: Vec<Tensor>,
}
async fn fit<T>(
    p: &[Tensor],
    initial: &Tensor,
    observations: &Observations<T>,
    order: usize,
    cost: &mut Cost,
) -> Result<Fit> {
    let batch = validate_state(initial).await?;
    ensure!(
        observations.grid.len() > 0 && observations.targets.len() == observations.grid.len(),
        "inverse target/grid length mismatch"
    );
    ensure!((1..=8).contains(&order), "inverse Taylor order must be 1..8");
    observations.grid.validate_for(initial).await?;
    for target in &observations.targets {
        ensure!(validate_state(target).await? == batch, "inverse target shape mismatch");
        ensure!(
            target.dtype() == initial.dtype() && target.device().same_device(&initial.device()),
            "inverse target dtype/owner mismatch"
        );
    }
    let refined;
    let grid = if observations.substeps == 1 {
        &observations.grid
    } else {
        refined = observations.integration_grid().await?;
        &refined
    };
    let a = matrix(p, initial).await?;
    let prepared = coefficients::PreparedField::new(Field::Matrix(&a), cost)?;
    let states = ode::rollout_on_grid(
        initial,
        grid,
        order,
        order,
        async |t, z, q, c| prepared.coefficients(t, z, q, c).await,
        async |_, _| Ok(()),
        cost,
    )
    .await?
    .into_iter()
    .step_by(observations.substeps)
    .collect::<Vec<_>>();
    let loss = ode::observation_loss(&states, &observations.targets).await?;
    Ok(Fit { loss, states })
}
async fn objective(p: &[Tensor], data: &Data, learn: bool, order: usize, cost: &mut Cost) -> Result<Fit> {
    fit(p, initial(p, &data.known, learn).await?, &data.train, order, cost).await
}
fn roles(learn: bool) -> Vec<&'static str> {
    if learn {
        vec!["raw_damping", "rotation_rate", "initial_state"]
    } else {
        vec!["raw_damping", "rotation_rate"]
    }
}
async fn inverse_protocol(args: &Args, data: &Data, templates: &[Tensor]) -> Result<Value> {
    let mut protocol = json!({"task":"InverseDynamics","model":"constrained-damped-rotation-v1","parameter_roles":roles(args.learn_initial_state),
        "parameter_shapes":templates.iter().map(|p|p.layout().dims().collect::<Vec<_>>()).collect::<Vec<_>>(),
        "constraint":{"damping":"raw_damping^2+floor","floor_bits":DAMPING_FLOOR.to_bits(),"rotation":"signed unconstrained scalar"},
        "initial_state":{"learned":args.learn_initial_state,"initializer":if args.learn_initial_state {"first training observation"}else{"known generator initial state"}},
        "initialization":{"raw_damping_bits":number(&templates[0]).await?.to_bits(),"rotation_rate_bits":number(&templates[1]).await?.to_bits(),
            "templates_sha256":experiment::tensor_digest(&templates.iter().collect::<Vec<_>>()).await?},
        "batch":args.batch,"seed":args.seed,"optimizer":"fixed-sgd-v1","learning_rate_bits":args.learning_rate.to_bits(),
        "solver":{"order":args.order,"coefficient_engine":format!("{:?}",args.coefficient_engine)},
        "fixed":{"generator":"column-major-trajectories-splitmix64-damped-rotation-v1","state_layout":"[coordinate,batch]",
            "true_damping_bits":TRUE_DAMPING.to_bits(),"true_rotation_bits":TRUE_ROTATION.to_bits(),
            "samples_targets_sha256":data.digest().await?,"observation_grids":data.grids().await?},
        "loss":"half mean over 2*batch coordinates, equal mean over fixed observation indices",
        "validation":"held-out interval midpoints on same trajectories; independent finite Taylor composition from inferred initial state",
        "forecast":"held-out T+t_i on same trajectories; continue fitted training terminal state over original intervals"});
    if args.integration_substeps != 1 {
        protocol["solver"]["integration_substeps"] = json!(args.integration_substeps);
    }
    Ok(protocol)
}
pub(super) async fn train(ctx: &Execution, args: &Args, producer: &Value) -> Result<Value> {
    let times = if args.observation_times.is_empty() {
        (1..=args.steps).map(|i| i as f64 * args.step_size).collect()
    } else {
        args.observation_times.clone()
    };
    let mut rng = Random(args.seed ^ 0x696e7665727365);
    let known = ctx
        .tensor(
            &(0..2 * args.batch).map(|_| 2. * rng.unit() - 1.).collect::<Vec<_>>(),
            &[2, args.batch],
        )
        .await?;
    let data = Data::new(known, times).await?.refine(args.integration_substeps).await?;
    let mut templates = vec![
        ctx.scalar(args.damping_raw.unwrap_or(0.6)).await?,
        ctx.scalar(args.rotation_rate.unwrap_or(0.7)).await?,
    ];
    if args.learn_initial_state {
        templates.push(data.train.targets[0].clone());
    }
    matrix(
        &templates,
        initial(&templates, &data.known, args.learn_initial_state).await?,
    )
    .await?;
    let protocol = inverse_protocol(args, &data, &templates).await?;
    let (session, mut p, _) =
        experiment::Session::begin(&args.experiment, args.iterations, protocol, &templates, None, producer).await?;
    let initial_parameters = report_parameters(&p).await?;
    let mut first_gradient = Value::Null;
    let before = number(
        &fit(
            &p,
            initial(&p, &data.known, args.learn_initial_state).await?,
            &data.validation,
            args.order,
            &mut Cost::for_engine(args.coefficient_engine),
        )
        .await?
        .loss,
    )
    .await?;
    let mut trace = Vec::new();
    let mut cost = Cost::for_engine(args.coefficient_engine);
    let start = Instant::now();
    let mut construction_seconds = 0.;
    let mut backward_seconds = 0.;
    for iteration in session.start..session.end {
        p = leaves(&p)?;
        let now = Instant::now();
        let result = objective(&p, &data, args.learn_initial_state, args.order, &mut cost).await?;
        ctx.device.synchronize().await?;
        construction_seconds += now.elapsed().as_secs_f64();
        let now = Instant::now();
        let gradient = grad(&result.loss, &p.iter().collect::<Vec<_>>()).await?;
        finite(&gradient).await?;
        backward_seconds += now.elapsed().as_secs_f64();
        if iteration == session.start {
            first_gradient = report_parameters(&gradient).await?;
        }
        let point = json!({"iteration":iteration+1,"data_half_mse":number(&result.loss).await?,"gradient_l2":gradient_l2(&gradient).await?,
            "gradient":report_parameters(&gradient).await?,"gradient_sha256":experiment::tensor_digest(&gradient.iter().collect::<Vec<_>>()).await?});
        p = update(&p, &gradient, args.learning_rate).await?;
        finite(&p).await?;
        if iteration == 0 || (iteration + 1) % 10 == 0 {
            println!(
                "INVERSE_UPDATE iteration={} loss={}",
                iteration + 1,
                point["data_half_mse"]
            );
        }
        trace.push(point);
    }
    ctx.device.synchronize().await?;
    let training_seconds = start.elapsed().as_secs_f64();
    let z = initial(&p, &data.known, args.learn_initial_state).await?;
    let trained = fit(
        &p,
        z,
        &data.train,
        args.order,
        &mut Cost::for_engine(args.coefficient_engine),
    )
    .await?;
    let validation = fit(
        &p,
        z,
        &data.validation,
        args.order,
        &mut Cost::for_engine(args.coefficient_engine),
    )
    .await?;
    let forecast = fit(
        &p,
        trained.states.last().unwrap(),
        &data.forecast,
        args.order,
        &mut Cost::for_engine(args.coefficient_engine),
    )
    .await?;
    finite(&trained.states).await?;
    finite(&validation.states).await?;
    finite(&forecast.states).await?;
    let final_parameters = report_parameters(&p).await?;
    ensure!(
        session.start == session.end || initial_parameters != final_parameters,
        "inverse parameters unchanged"
    );
    // Validate all metrics before publishing a checkpoint.
    let losses = [
        number(&trained.loss).await?,
        number(&validation.loss).await?,
        number(&forecast.loss).await?,
    ];
    let segment = session.finish(&p, None).await?;
    Ok(
        json!({"status":"completed","workload":"constrained damped-rotation inverse dynamics","parameter_roles":roles(args.learn_initial_state),
        "state_shape":[2,args.batch],"known_initial_state":values(&data.known).await?,"inferred_initial_state":values(z).await?,
        "physical_parameters":{"raw_damping":number(&p[0]).await?,"damping":number(&p[0]).await?.powi(2)+DAMPING_FLOOR,"rotation_rate":number(&p[1]).await?},
        "fixed_data_sha256":data.digest().await?,"observations":{"train":data.train.report().await?,"validation":data.validation.report().await?,"forecast":data.forecast.report().await?},
        "predictions":{"train":values_many(&trained.states).await?,
            "validation":values_many(&validation.states).await?,"forecast":values_many(&forecast.states).await?},
        "validation_initial_half_mse":before,"training_final_half_mse":losses[0],"validation_final_half_mse":losses[1],"forecast_final_half_mse":losses[2],
        "initial_parameters":initial_parameters,"parameters":final_parameters,"segment":segment,"first_update_gradient":first_gradient,"trace":trace,
        "training_seconds":training_seconds,"construction_seconds":construction_seconds,"backward_seconds":backward_seconds,"training_work":cost.report(),
        "derivative_contract":"raw physical parameters and optional initial states; fixed observations; all finite Taylor-step histories retained",
        "evaluation_contract":"same trajectories; validation starts at inferred initial state on midpoint grid; forecast continues fitted prefix",
        "acceptance":"finite short updates and exact replay; recovery, identifiability and continuous-solution accuracy deferred"}),
    )
}
pub(super) async fn qualify(ctx: &Execution) -> Result<Value> {
    verification::run(ctx).await
}
