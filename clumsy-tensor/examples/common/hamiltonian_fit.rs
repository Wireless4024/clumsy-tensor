//! Fit a replaceable scalar potential through the public Verlet/autograd APIs.
//! The host RK4 observations are independent of the differentiated integrator.
use super::hamiltonian::{
    Number,
    number,
    numbers,
    read,
    scalar,
    scaled,
    tensor,
};
use anyhow::ensure;
use clumsy_compute::{
    BigDecimal,
    TryCastImpl,
};
use clumsy_tensor::autograd::{
    self,
    ConstantOutputs,
};
use clumsy_tensor::dynamics::{
    energy_gradient_graph,
    verlet_step,
};
use clumsy_tensor::optim::newton_cg::{
    CgConfig,
    NewtonCgConfig,
    NewtonCgStatus,
    gauss_newton_step,
    least_squares_loss,
};
use clumsy_tensor::optim::{
    OptimizerElement,
    SgdConfig,
    SgdUpdate,
    zero_state,
};
use clumsy_tensor::{
    DType,
    Device,
    Result,
    Tensor,
    TensorMut,
    no_grad,
};
use serde_json::{
    Value,
    json,
};

pub const DEFAULT_ITERATIONS: usize = 200;
const STEPS: usize = 8;
const INTERVAL: f64 = 0.05;
const TRUTH: [f64; 2] = [1.2, 0.4];
const TRAIN_Q: [(i32, i32); 4] = [(-14, 1), (-6, 1), (8, 1), (13, 1)];
const TRAIN_P: [(i32, i32); 4] = [(2, 1), (-1, 1), (3, 1), (-2, 1)];
const HELD_Q: [(i32, i32); 3] = [(-11, 1), (5, 1), (16, 1)];
const HELD_P: [(i32, i32); 3] = [(-25, 2), (15, 2), (1, 1)];

trait FitNumber: Number + OptimizerElement {
    // Only the frozen reference observations originate in F64. Parameters,
    // controls and optimizer coefficients use the selected scalar domain.
    fn observation(value: f64) -> Result<Self>;
}
impl FitNumber for f32 {
    fn observation(value: f64) -> Result<Self> {
        Ok(value as f32)
    }
}
impl FitNumber for f64 {
    fn observation(value: f64) -> Result<Self> {
        Ok(value)
    }
}
impl FitNumber for BigDecimal<3> {
    fn observation(value: f64) -> Result<Self> {
        Ok(value.try_cast_into()?)
    }
}
impl FitNumber for BigDecimal<15> {
    fn observation(value: f64) -> Result<Self> {
        Ok(value.try_cast_into()?)
    }
}
#[derive(Clone)]
struct Phase {
    q: Vec<f64>,
    p: Vec<f64>,
}
fn reference(q0: &[(i32, i32)], p0: &[(i32, i32)], parameters: [f64; 2], substeps: usize) -> Vec<Phase> {
    let mut q = q0.iter().map(|&(c, s)| f64::decimal(c, s)).collect::<Vec<_>>();
    let mut p = p0.iter().map(|&(c, s)| f64::decimal(c, s)).collect::<Vec<_>>();
    let force = |q: f64| -parameters[0] * q - parameters[1] * q * q * q;
    let dt = INTERVAL / substeps as f64;
    let mut observations = Vec::new();
    for _ in 0..STEPS {
        for _ in 0..substeps {
            for i in 0..q.len() {
                let (a, b) = (q[i], p[i]);
                let (q1, p1) = (b, force(a));
                let (q2, p2) = (b + dt * p1 / 2., force(a + dt * q1 / 2.));
                let (q3, p3) = (b + dt * p2 / 2., force(a + dt * q2 / 2.));
                let (q4, p4) = (b + dt * p3, force(a + dt * q3));
                q[i] = a + dt * (q1 + 2. * q2 + 2. * q3 + q4) / 6.;
                p[i] = b + dt * (p1 + 2. * p2 + 2. * p3 + p4) / 6.;
            }
        }
        observations.push(Phase {
            q: q.clone(),
            p: p.clone(),
        });
    }
    observations
}
fn reference_difference(a: &[Phase], b: &[Phase]) -> Result<f64> {
    let mut maximum = 0f64;
    for (a, b) in a.iter().zip(b) {
        for (&x, &y) in a.q.iter().chain(&a.p).zip(b.q.iter().chain(&b.p)) {
            ensure!(x.is_finite() && y.is_finite(), "nonfinite reference trajectory");
            maximum = maximum.max((x - y).abs());
        }
    }
    Ok(maximum)
}
struct ReferenceTrajectory {
    q0: Tensor,
    p0: Tensor,
    states: Vec<(Tensor, Tensor)>,
}
struct Observations {
    targets: Vec<Vec<Tensor>>,
    residual_scale: Tensor,
}
enum InitialMomentum {
    Known(Tensor),
    Parameter(usize),
}
// Built-in initial-state binding. Custom applications can supply any async
// initial(parameters) callback, including differentiable Tensor expressions.
fn initial_state(q0: Tensor, momentum: InitialMomentum) -> impl AsyncFn(&[Tensor]) -> Result<(Tensor, Tensor)> {
    async move |parameters: &[Tensor]| {
        let p0 = match &momentum {
            InitialMomentum::Known(p) => p.clone(),
            InitialMomentum::Parameter(block) => parameters
                .get(*block)
                .ok_or_else(|| anyhow::anyhow!("missing initial momentum parameter block {block}"))?
                .clone(),
        };
        Ok((q0.clone(), p0))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Observation {
    FullState,
    Position,
}
impl Observation {
    fn name(self) -> &'static str {
        match self {
            Self::FullState => "full-state",
            Self::Position => "position",
        }
    }
    async fn project(self, q: &Tensor, p: &Tensor) -> Result<Vec<Tensor>> {
        Ok(match self {
            Self::FullState => vec![q.clone(), p.clone()],
            Self::Position => vec![q.clone()],
        })
    }
}
async fn reference_tensors<T: FitNumber>(
    device: &Device,
    q0: &[(i32, i32)],
    p0: &[(i32, i32)],
    host: &[Phase],
) -> Result<ReferenceTrajectory> {
    ensure!(
        !host.is_empty() && !q0.is_empty() && q0.len() == p0.len(),
        "invalid observation dimensions"
    );
    let mut states = Vec::new();
    for phase in host {
        ensure!(
            phase.q.len() == q0.len() && phase.p.len() == p0.len(),
            "invalid reference observation dimensions"
        );
        let q = phase.q.iter().map(|&v| T::observation(v)).collect::<Result<Vec<_>>>()?;
        let p = phase.p.iter().map(|&v| T::observation(v)).collect::<Result<Vec<_>>>()?;
        states.push((
            Tensor::from_slice_on(&q, &[q.len()], device).await?,
            Tensor::from_slice_on(&p, &[p.len()], device).await?,
        ));
    }
    Ok(ReferenceTrajectory {
        q0: tensor::<T>(device, q0, &[q0.len()]).await?,
        p0: tensor::<T>(device, p0, &[p0.len()]).await?,
        states,
    })
}
// Only projected targets enter training. Future reference momentum stays in the
// separate validation trajectory when the observation callback selects q alone.
async fn observations<T: FitNumber, O>(reference: &ReferenceTrajectory, observe: &O) -> Result<Observations>
where
    O: AsyncFn(&Tensor, &Tensor) -> Result<Vec<Tensor>>,
{
    no_grad(async {
        let mut targets = Vec::new();
        let mut elements = 0usize;
        for (q, p) in &reference.states {
            let values = observe(q, p).await?;
            for value in &values {
                elements = elements
                    .checked_add(value.numel())
                    .ok_or_else(|| anyhow::anyhow!("observation element count overflow"))?;
            }
            targets.push(values.iter().map(Tensor::detach).collect::<Vec<_>>());
        }
        ensure!(elements > 0, "observation projection selected no scalar values");
        // 0.5*sum(r^2) becomes MSE over selected entries. For full state,
        // elements/2 is exactly the previous N*B normalization count.
        let count = T::from_u64(u64::try_from(elements)?)?.try_div(T::from_u64(2)?)?;
        let scale = T::ONE.try_div(count.try_sqrt()?)?;
        let residual_scale = Tensor::from_slice_on(&[scale], &[], &reference.q0.device().to_owned()).await?;
        Ok(Observations {
            targets,
            residual_scale,
        })
    })
    .await
}
// Replace this callback and the initial parameter blocks to fit another
// potential. Sum independent system energies; averaging would alter the force.
async fn potential(parameters: &[Tensor], q: &Tensor) -> Result<Tensor> {
    ensure!(
        parameters.len() == 2,
        "Duffing potential needs two scalar parameter blocks"
    );
    let square = q.sqr().await?;
    scaled(&square.mul(&parameters[0]).await?, 0.5)
        .await?
        .add(&scaled(&square.sqr().await?.mul(&parameters[1]).await?, 0.25).await?)
        .await?
        .sum(.., false)
        .await
}

#[derive(Clone, Copy, Debug)]
pub enum Model {
    Duffing,
    Neural,
}
impl Model {
    pub fn default_iterations(self) -> usize {
        match self {
            Self::Duffing => DEFAULT_ITERATIONS,
            Self::Neural => 2000,
        }
    }
}
async fn initial_parameters<T: FitNumber>(device: &Device, model: Model) -> Result<Vec<TensorMut>> {
    let blocks = match model {
        Model::Duffing => vec![(vec![], vec![(4, 1)]), (vec![], vec![(1, 1)])],
        Model::Neural => vec![
            (vec![4], vec![(5, 1), (75, 2), (1, 0), (125, 2)]),
            (vec![4], vec![(-1, 0), (-5, 1), (0, 0), (5, 1)]),
            (vec![4], vec![(5, 1); 4]),
        ],
    };
    let mut parameters = Vec::new();
    for (shape, values) in blocks {
        let values = values.into_iter().map(|(c, s)| T::decimal(c, s)).collect::<Vec<_>>();
        parameters.push(TensorMut::from_slice_on(&values, &shape, device).await?.with_grad()?);
    }
    Ok(parameters)
}
// A one-hidden-layer network on the even feature z=q^2/4. All frequencies,
// phases and output weights are trainable; subtracting the origin fixes V(0).
async fn neural_potential(parameters: &[Tensor], q: &Tensor) -> Result<Tensor> {
    ensure!(
        parameters.len() == 3,
        "neural potential needs frequency, bias and output-weight blocks"
    );
    let z = scaled(&q.sqr().await?, 0.25).await?.reshape(&[q.numel(), 1])?;
    z.mul(&parameters[0])
        .await?
        .add(&parameters[1])
        .await?
        .sin()
        .await?
        .sub(&parameters[1].sin().await?)
        .await?
        .mul(&parameters[2])
        .await?
        .sum(.., false)
        .await
}
async fn rollout<F, I>(
    parameters: &[Tensor],
    data: &Observations,
    h: &Tensor,
    substeps: usize,
    energy: &F,
    initial: &I,
) -> Result<Vec<(Tensor, Tensor)>>
where
    F: AsyncFn(&[Tensor], &Tensor) -> Result<Tensor>,
    I: AsyncFn(&[Tensor]) -> Result<(Tensor, Tensor)>,
{
    let (mut q, mut p) = initial(parameters).await?;
    let mut states = Vec::new();
    ensure!(
        q.layout().dims().eq(p.layout().dims()),
        "initial position and momentum shapes differ"
    );
    for _ in &data.targets {
        for _ in 0..substeps {
            (q, p) = verlet_step(
                &q,
                &p,
                h,
                async |p: &Tensor| Ok(p.clone()),
                async |q: &Tensor| {
                    energy_gradient_graph(q, ConstantOutputs::Reject, async |x: &Tensor| {
                        energy(parameters, x).await
                    })
                    .await
                },
            )
            .await?;
        }
        states.push((q.clone(), p.clone()));
    }
    Ok(states)
}
async fn observation_residuals<O>(states: &[(Tensor, Tensor)], data: &Observations, observe: &O) -> Result<Vec<Tensor>>
where
    O: AsyncFn(&Tensor, &Tensor) -> Result<Vec<Tensor>>,
{
    ensure!(
        !states.is_empty() && states.len() == data.targets.len(),
        "observation count differs from rollout"
    );
    let mut residuals = Vec::new();
    for ((q, p), targets) in states.iter().zip(&data.targets) {
        let values = observe(q, p).await?;
        ensure!(
            values.len() == targets.len(),
            "observation block count differs from targets"
        );
        for (value, target) in values.iter().zip(targets) {
            ensure!(
                value.layout().dims().eq(target.layout().dims()),
                "observation shape differs from rollout"
            );
            residuals.push(value.sub(target).await?.mul(&data.residual_scale).await?);
        }
    }
    Ok(residuals)
}
async fn observation_loss<T: FitNumber, O>(
    states: &[(Tensor, Tensor)],
    data: &Observations,
    observe: &O,
) -> Result<Tensor>
where
    O: AsyncFn(&Tensor, &Tensor) -> Result<Vec<Tensor>>,
{
    least_squares_loss::<T>(&observation_residuals(states, data, observe).await?).await
}
async fn residuals<F, I, O>(
    parameters: &[Tensor],
    data: &Observations,
    h: &Tensor,
    energy: &F,
    observe: &O,
    initial: &I,
) -> Result<Vec<Tensor>>
where
    F: AsyncFn(&[Tensor], &Tensor) -> Result<Tensor>,
    I: AsyncFn(&[Tensor]) -> Result<(Tensor, Tensor)>,
    O: AsyncFn(&Tensor, &Tensor) -> Result<Vec<Tensor>>,
{
    observation_residuals(&rollout(parameters, data, h, 1, energy, initial).await?, data, observe).await
}
async fn objective<T: FitNumber, F, I, O>(
    parameters: &[Tensor],
    data: &Observations,
    h: &Tensor,
    energy: &F,
    observe: &O,
    initial: &I,
) -> Result<Tensor>
where
    F: AsyncFn(&[Tensor], &Tensor) -> Result<Tensor>,
    I: AsyncFn(&[Tensor]) -> Result<(Tensor, Tensor)>,
    O: AsyncFn(&Tensor, &Tensor) -> Result<Vec<Tensor>>,
{
    least_squares_loss::<T>(&residuals(parameters, data, h, energy, observe, initial).await?).await
}
async fn parameter_values<T: Number>(parameters: &[Tensor], device: &Device) -> Result<Vec<f64>> {
    let mut values = Vec::new();
    for parameter in parameters {
        values.extend(numbers::<T>(parameter, device).await?);
    }
    Ok(values)
}
async fn gradient_check<T: FitNumber, F, I, O>(
    parameters: &[Tensor],
    data: &Observations,
    h: &Tensor,
    energy: &F,
    device: &Device,
    observe: &O,
    initial: &I,
) -> Result<Value>
where
    F: AsyncFn(&[Tensor], &Tensor) -> Result<Tensor>,
    I: AsyncFn(&[Tensor]) -> Result<(Tensor, Tensor)>,
    O: AsyncFn(&Tensor, &Tensor) -> Result<Vec<Tensor>>,
{
    let mut original = Vec::new();
    for parameter in parameters {
        original.push(read::<T>(parameter, device).await?);
    }
    let loss = objective::<T, _, _, _>(parameters, data, h, energy, observe, initial).await?;
    let gradient = autograd::grad(&loss, &parameters.iter().collect::<Vec<_>>()).await?;
    let derivatives = parameter_values::<T>(&gradient, device).await?;
    let pattern = [(1, 0), (-5, 1), (25, 2), (-75, 2)];
    let mut directions = Vec::new();
    let mut directional = Vec::new();
    for (block, parameter) in parameters.iter().enumerate() {
        let values = (0..parameter.numel())
            .map(|element| {
                let (c, s) = if parameter.numel() == 1 {
                    (1, 0)
                } else {
                    pattern[(element + block) % pattern.len()]
                };
                T::decimal(c, s)
            })
            .collect::<Vec<_>>();
        let direction = Tensor::from_slice_on(&values, &parameter.layout().dims().collect::<Vec<_>>(), device).await?;
        directional.push(number::<T>(&gradient[block].mul(&direction).await?.sum(.., false).await?, device).await?);
        directions.push(direction);
    }
    ensure!(
        directional.iter().all(|v| v.abs() > 1e-5),
        "vacuous fitting parameter-block sensitivity"
    );
    let f32 = T::DTYPE == DType::F32;
    let epsilons = if f32 { [(1, 2), (5, 3)] } else { [(1, 4), (1, 5)] };
    let mut checks = Vec::new();
    for (c, s) in epsilons {
        let epsilon = scalar::<T>(device, c, s).await?;
        let e = number::<T>(&epsilon, device).await?;
        for block in 0..parameters.len() {
            let (a, b) = no_grad(async {
                let mut plus = parameters.iter().map(Tensor::detach).collect::<Vec<_>>();
                let mut minus = plus.clone();
                let delta = directions[block].mul(&epsilon).await?;
                plus[block] = plus[block].add(&delta).await?;
                minus[block] = minus[block].sub(&delta).await?;
                Ok::<_, anyhow::Error>((
                    objective::<T, _, _, _>(&plus, data, h, energy, observe, initial).await?,
                    objective::<T, _, _, _>(&minus, data, h, energy, observe, initial).await?,
                ))
            })
            .await?;
            let finite_difference = (number::<T>(&a, device).await? - number::<T>(&b, device).await?) / (2. * e);
            let error = (finite_difference - directional[block]).abs();
            let tolerance = if f32 {
                2e-5 + 2e-3 * directional[block].abs()
            } else {
                2e-8 + 2e-6 * directional[block].abs()
            };
            ensure!(
                finite_difference.is_finite() && error <= tolerance,
                "fitting derivative block {block} mismatch: {error} > {tolerance}"
            );
            checks.push(
                json!({"parameter":block,"direction":numbers::<T>(&directions[block],device).await?,
                "epsilon":e,"finite_difference":finite_difference,"absolute_error":error,"tolerance":tolerance}),
            );
        }
    }
    for (parameter, before) in parameters.iter().zip(original) {
        ensure!(
            read::<T>(parameter, device).await? == before,
            "gradient check mutated a parameter"
        );
    }
    Ok(json!({"derivatives":derivatives,"directional_derivatives":directional,"checks":checks,"inputs_unchanged":true}))
}
struct Metrics {
    loss: f64,
    full_state_mse: f64,
    q_rmse: f64,
    p_rmse: f64,
    maximum: f64,
}
impl Metrics {
    fn report(&self) -> Value {
        json!({"loss":self.loss,"full_state_mse":self.full_state_mse,
        "position_rmse":self.q_rmse,"momentum_rmse":self.p_rmse,"maximum_state_error":self.maximum})
    }
}
async fn evaluate<T: FitNumber, F, I, O>(
    parameters: &[Tensor],
    data: &Observations,
    h: &Tensor,
    substeps: usize,
    energy: &F,
    device: &Device,
    reference: &ReferenceTrajectory,
    observe: &O,
    initial: &I,
) -> Result<Metrics>
where
    F: AsyncFn(&[Tensor], &Tensor) -> Result<Tensor>,
    I: AsyncFn(&[Tensor]) -> Result<(Tensor, Tensor)>,
    O: AsyncFn(&Tensor, &Tensor) -> Result<Vec<Tensor>>,
{
    no_grad(async {
        let states = rollout(parameters, data, h, substeps, energy, initial).await?;
        let loss = number::<T>(&observation_loss::<T, _>(&states, data, observe).await?, device).await?;
        ensure!(
            states.len() == reference.states.len(),
            "validation trajectory length differs from rollout"
        );
        let (mut q_square, mut p_square, mut maximum, mut count) = (0f64, 0f64, 0f64, 0usize);
        for ((q, p), (target_q, target_p)) in states.iter().zip(&reference.states) {
            ensure!(
                q.layout().dims().eq(target_q.layout().dims()) && p.layout().dims().eq(target_p.layout().dims()),
                "validation state shape differs from rollout"
            );
            for (actual, target) in numbers::<T>(q, device)
                .await?
                .into_iter()
                .zip(numbers::<T>(target_q, device).await?)
            {
                let error = actual - target;
                q_square += error * error;
                maximum = maximum.max(error.abs());
                count += 1;
            }
            for (actual, target) in numbers::<T>(p, device)
                .await?
                .into_iter()
                .zip(numbers::<T>(target_p, device).await?)
            {
                let error = actual - target;
                p_square += error * error;
                maximum = maximum.max(error.abs());
            }
        }
        let (mut observed_square, mut observed_count) = (0f64, 0usize);
        for ((q, p), targets) in states.iter().zip(&data.targets) {
            let values = observe(q, p).await?;
            ensure!(
                values.len() == targets.len(),
                "validation observation block count differs from targets"
            );
            for (value, target) in values.iter().zip(targets) {
                ensure!(
                    value.layout().dims().eq(target.layout().dims()),
                    "validation observation shape differs from targets"
                );
                for (actual, target) in numbers::<T>(value, device)
                    .await?
                    .into_iter()
                    .zip(numbers::<T>(target, device).await?)
                {
                    let error = actual - target;
                    observed_square += error * error;
                    observed_count += 1;
                }
            }
        }
        let host_loss = observed_square / observed_count as f64;
        let full_state_mse = (q_square + p_square) / (2 * count) as f64;
        ensure!(
            host_loss.is_finite()
                && full_state_mse.is_finite()
                && (host_loss - loss).abs() <= if T::DTYPE == DType::F32 { 2e-7 } else { 1e-12 },
            "reported loss disagrees with selected observation residuals"
        );
        Ok(Metrics {
            loss,
            full_state_mse,
            q_rmse: (q_square / count as f64).sqrt(),
            p_rmse: (p_square / count as f64).sqrt(),
            maximum,
        })
    })
    .await
}
// The fitting loop accepts arbitrary parameter block shapes and an energy
// callback; the reference generator and recovery checks belong to this fixture.
async fn train<T: FitNumber, F, I, O>(
    parameters: &mut [TensorMut],
    data: &Observations,
    h: &Tensor,
    energy: &F,
    config: &SgdConfig<T>,
    iterations: usize,
    device: &Device,
    observe: &O,
    initial: &I,
) -> Result<Vec<Value>>
where
    F: AsyncFn(&[Tensor], &Tensor) -> Result<Tensor>,
    I: AsyncFn(&[Tensor]) -> Result<(Tensor, Tensor)>,
    O: AsyncFn(&Tensor, &Tensor) -> Result<Vec<Tensor>>,
{
    let update = SgdUpdate::<T>::new(config)?;
    let mut velocities = Vec::new();
    for parameter in parameters.iter() {
        velocities.push(zero_state(T::DTYPE, &parameter.layout().dims().collect::<Vec<_>>(), device).await?);
    }
    let mut trace = Vec::new();
    for iteration in 0..iterations {
        // Tensor handles share storage. Release every graph reading the old
        // parameter values before mutating them; trace entries are host numbers.
        let gradients = {
            let roots = parameters.iter().map(TensorMut::to_tensor).collect::<Vec<_>>();
            let loss = objective::<T, _, _, _>(&roots, data, h, energy, observe, initial).await?;
            let value = number::<T>(&loss, device).await?;
            let gradients = autograd::grad(&loss, &roots.iter().collect::<Vec<_>>()).await?;
            let gradient_values = parameter_values::<T>(&gradients, device).await?;
            if iteration % 20 == 0 {
                trace.push(json!({"updates":iteration,"loss":value,
                "parameters":parameter_values::<T>(&roots,device).await?,"gradients":gradient_values}));
            }
            gradients
        };
        for ((parameter, velocity), gradient) in parameters.iter_mut().zip(&mut velocities).zip(&gradients) {
            update.apply(parameter, velocity, gradient).await?;
        }
    }
    Ok(trace)
}

#[derive(Clone, Copy, Debug)]
pub enum Optimizer {
    Sgd,
    GaussNewton,
}
impl Optimizer {
    pub fn default_iterations(self, model: Model) -> usize {
        match self {
            Self::Sgd => model.default_iterations(),
            Self::GaussNewton => 20,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct FitOptions {
    pub model: Model,
    pub optimizer: Optimizer,
    pub observation: Observation,
    pub learn_initial_momentum: bool,
}
impl FitOptions {
    // The scientific example builds the struct directly; the Hamiltonian test uses this constructor.
    #[allow(dead_code)]
    pub fn new(model: Model, optimizer: Optimizer, observation: Observation) -> Self {
        Self {
            model,
            optimizer,
            observation,
            learn_initial_momentum: false,
        }
    }
}
struct Training {
    parameters: Vec<Tensor>,
    trace: Vec<Value>,
    updates: usize,
    report: Value,
}
async fn train_gauss_newton<T: FitNumber, F, I, O>(
    mut parameters: Vec<Tensor>,
    data: &Observations,
    h: &Tensor,
    energy: &F,
    iterations: usize,
    device: &Device,
    observe: &O,
    initial: &I,
) -> Result<Training>
where
    F: AsyncFn(&[Tensor], &Tensor) -> Result<Tensor>,
    I: AsyncFn(&[Tensor]) -> Result<(Tensor, Tensor)>,
    O: AsyncFn(&Tensor, &Tensor) -> Result<Vec<Tensor>>,
{
    let config = NewtonCgConfig::<T> {
        cg: CgConfig {
            max_iterations: 16,
            ..Default::default()
        },
        ..Default::default()
    };
    let (mut updates, mut evaluations, mut products) = (0, 0, 0);
    let mut trace = Vec::new();
    let mut termination = "IterationLimit";
    for iteration in 0..iterations {
        let step = gauss_newton_step(&parameters, &config, async |p: &[Tensor]| {
            residuals(p, data, h, energy, observe, initial).await
        })
        .await?;
        let report = step.report;
        let cg = report.cg;
        evaluations += report.objective_evaluations;
        products += cg.map_or(0, |value| value.iterations);
        if report.status == NewtonCgStatus::Accepted {
            updates += 1;
        }
        parameters = step.parameters;
        trace.push(json!({"iteration":iteration+1,"updates":updates,"status":format!("{:?}",report.status),
            "loss_before":report.loss_before.diagnostic()?,"loss":report.loss_after.diagnostic()?,
            "gradient_norm":report.gradient_norm.diagnostic()?,"step_size":report.step_size.diagnostic()?,
            "backtracks":report.backtracks,"used_gradient_fallback":report.used_gradient_fallback,
            "residual_evaluations":report.objective_evaluations,"parameters":parameter_values::<T>(&parameters,device).await?,
            "cg":match cg {Some(cg)=>json!({"products":cg.iterations,"termination":format!("{:?}",cg.termination),
                "initial_residual_norm":cg.initial_residual_norm.diagnostic()?,"residual_norm":cg.residual_norm.diagnostic()?}),None=>Value::Null}}));
        match report.status {
            NewtonCgStatus::Accepted => {}
            NewtonCgStatus::GradientConverged => {
                termination = "GradientConverged";
                break;
            }
            NewtonCgStatus::LineSearchFailed => {
                termination = "LineSearchFailed";
                break;
            }
        }
    }
    let report = json!({"termination":termination,"attempted_steps":trace.len(),"accepted_updates":updates,
        "residual_evaluations":evaluations,"cg_products":products,"extra_preparation_evaluations":0,
        "configuration":{"cg_iterations":config.cg.max_iterations,"cg_relative_tolerance":config.cg.relative_tolerance.to_string(),
            "cg_absolute_tolerance":config.cg.absolute_tolerance.to_string(),"damping":config.damping.to_string(),
            "gradient_tolerance":config.gradient_tolerance.to_string(),"initial_step":config.initial_step.to_string(),
            "armijo":config.armijo.to_string(),"backtrack_factor":config.backtrack_factor.to_string(),"max_backtracks":config.max_backtracks}});
    Ok(Training {
        parameters,
        trace,
        updates,
        report,
    })
}
async fn force_shape<T: FitNumber, F>(parameters: &[Tensor], energy: &F, device: &Device) -> Result<Value>
where
    F: AsyncFn(&[Tensor], &Tensor) -> Result<Tensor>,
{
    let q = tensor::<T>(device, &[(6, 1), (1, 0), (14, 1), (16, 1)], &[4]).await?;
    let gradient = energy_gradient_graph(&q, ConstantOutputs::Reject, async |x: &Tensor| {
        energy(parameters, x).await
    })
    .await?;
    let mut rows = Vec::new();
    for (q, g) in numbers::<T>(&q, device)
        .await?
        .into_iter()
        .zip(numbers::<T>(&gradient, device).await?)
    {
        rows.push(json!({"q":q,"potential_gradient":g,"effective_stiffness":g/q,
            "true_effective_stiffness":TRUTH[0]+TRUTH[1]*q*q}));
    }
    Ok(json!(rows))
}
async fn state_difference<T: FitNumber>(
    a: &[(Tensor, Tensor)],
    b: &[(Tensor, Tensor)],
    device: &Device,
) -> Result<f64> {
    ensure!(!a.is_empty() && a.len() == b.len(), "refinement state count");
    let mut squared = 0f64;
    let mut count = 0usize;
    for ((qa, pa), (qb, pb)) in a.iter().zip(b) {
        for (a, b) in [(qa, qb), (pa, pb)] {
            ensure!(a.layout().dims().eq(b.layout().dims()), "refinement state shape");
            for (a, b) in numbers::<T>(a, device)
                .await?
                .into_iter()
                .zip(numbers::<T>(b, device).await?)
            {
                squared += (a - b) * (a - b);
                count += 1;
            }
        }
    }
    let rmse = (squared / count as f64).sqrt();
    ensure!(rmse.is_finite(), "nonfinite refinement difference");
    Ok(rmse)
}
async fn learned_refinement<T: FitNumber, F, I, O>(
    parameters: &[Tensor],
    data: &Observations,
    energy: &F,
    device: &Device,
    observe: &O,
    initial: &I,
) -> Result<Value>
where
    F: AsyncFn(&[Tensor], &Tensor) -> Result<Tensor>,
    I: AsyncFn(&[Tensor]) -> Result<(Tensor, Tensor)>,
    O: AsyncFn(&Tensor, &Tensor) -> Result<Vec<Tensor>>,
{
    no_grad(async {
        let mut trajectories = Vec::new();
        let mut losses = Vec::new();
        for (c, s, substeps) in [(5, 2, 1), (25, 3, 2), (125, 4, 4)] {
            let h = scalar::<T>(device, c, s).await?;
            let states = rollout(parameters, data, &h, substeps, energy, initial).await?;
            losses.push(number::<T>(&observation_loss::<T, _>(&states, data, observe).await?, device).await?);
            trajectories.push(states);
        }
        let coarse = state_difference::<T>(&trajectories[0], &trajectories[1], device).await?;
        let fine = state_difference::<T>(&trajectories[1], &trajectories[2], device).await?;
        let ratio = coarse / fine;
        ensure!(ratio.is_finite(), "vacuous learned-model refinement");
        Ok(json!({"step_sizes":[0.05,0.025,0.0125],"observation_mse":losses,
            "successive_trajectory_rmse":[coarse,fine],"difference_ratio":ratio,
            "accepted_ratio":[3.,5.],"passed":(3.0..=5.0).contains(&ratio)}))
    })
    .await
}
async fn fit<T: FitNumber>(device: &Device, iterations: usize, options: FitOptions) -> Result<Value> {
    let FitOptions {
        model,
        optimizer,
        observation,
        learn_initial_momentum,
    } = options;
    ensure!(
        matches!(optimizer, Optimizer::Sgd) || matches!(device, Device::Cpu),
        "Hamiltonian Gauss-Newton currently requires CPU"
    );
    ensure!(iterations > 0, "Hamiltonian fitting needs at least one update");
    let mut parameters = initial_parameters::<T>(device, model).await?;
    let potential_blocks = parameters.len();
    let potential_values = parameters.iter().map(|p| p.to_tensor().numel()).sum::<usize>();
    let energy = async |parameters: &[Tensor], q: &Tensor| {
        let parameters = parameters
            .get(..potential_blocks)
            .ok_or_else(|| anyhow::anyhow!("missing potential parameter blocks"))?;
        match model {
            Model::Duffing => potential(parameters, q).await,
            Model::Neural => neural_potential(parameters, q).await,
        }
    };
    let observe = async |q: &Tensor, p: &Tensor| observation.project(q, p).await;
    let training_reference = reference(&TRAIN_Q, &TRAIN_P, TRUTH, 16);
    let held_reference = reference(&HELD_Q, &HELD_P, TRUTH, 16);
    let refinement = reference_difference(&training_reference, &reference(&TRAIN_Q, &TRAIN_P, TRUTH, 8))?.max(
        reference_difference(&held_reference, &reference(&HELD_Q, &HELD_P, TRUTH, 8))?,
    );
    ensure!(refinement <= 1e-9, "RK4 observation refinement error {refinement}");
    let training_reference = reference_tensors::<T>(device, &TRAIN_Q, &TRAIN_P, &training_reference).await?;
    let held_reference = reference_tensors::<T>(device, &HELD_Q, &HELD_P, &held_reference).await?;
    let training = observations::<T, _>(&training_reference, &observe).await?;
    let held = observations::<T, _>(&held_reference, &observe).await?;
    let momentum = if learn_initial_momentum {
        let zeros = vec![T::decimal(0, 0); TRAIN_Q.len()];
        parameters.push(
            TensorMut::from_slice_on(&zeros, &[TRAIN_Q.len()], device)
                .await?
                .with_grad()?,
        );
        InitialMomentum::Parameter(potential_blocks)
    } else {
        InitialMomentum::Known(training_reference.p0.clone())
    };
    let training_initial = initial_state(training_reference.q0.clone(), momentum);
    let held_initial = initial_state(
        held_reference.q0.clone(),
        InitialMomentum::Known(held_reference.p0.clone()),
    );
    let h = scalar::<T>(device, 5, 2).await?;
    let half_h = scalar::<T>(device, 25, 3).await?;
    let (initial_values, initial_training, initial_held, derivatives, initial_force) = {
        let roots = parameters.iter().map(TensorMut::to_tensor).collect::<Vec<_>>();
        (
            parameter_values::<T>(&roots, device).await?,
            evaluate::<T, _, _, _>(
                &roots,
                &training,
                &h,
                1,
                &energy,
                device,
                &training_reference,
                &observe,
                &training_initial,
            )
            .await?,
            evaluate::<T, _, _, _>(
                &roots,
                &held,
                &h,
                1,
                &energy,
                device,
                &held_reference,
                &observe,
                &held_initial,
            )
            .await?,
            gradient_check::<T, _, _, _>(&roots, &training, &h, &energy, device, &observe, &training_initial).await?,
            if matches!(model, Model::Neural) {
                force_shape::<T, _>(&roots, &energy, device).await?
            } else {
                Value::Null
            },
        )
    };
    let rate_scale = if matches!(model, Model::Neural) { 1 } else { 0 };
    let config = SgdConfig {
        learning_rate: T::decimal(1, rate_scale),
        momentum: T::decimal(8, 1),
        weight_decay: T::decimal(0, 0),
    };
    let fitted = match optimizer {
        Optimizer::Sgd => {
            let trace = train::<T, _, _, _>(
                &mut parameters,
                &training,
                &h,
                &energy,
                &config,
                iterations,
                device,
                &observe,
                &training_initial,
            )
            .await?;
            Training {
                parameters: parameters.iter().map(TensorMut::to_tensor).collect(),
                trace,
                updates: iterations,
                report: Value::Null,
            }
        }
        Optimizer::GaussNewton => {
            train_gauss_newton::<T, _, _, _>(
                parameters.iter().map(TensorMut::to_tensor).collect(),
                &training,
                &h,
                &energy,
                iterations,
                device,
                &observe,
                &training_initial,
            )
            .await?
        }
    };
    let roots = fitted.parameters;
    let mut trace = fitted.trace;
    let updates = fitted.updates;
    let final_values = parameter_values::<T>(&roots, device).await?;
    let final_training = evaluate::<T, _, _, _>(
        &roots,
        &training,
        &h,
        1,
        &energy,
        device,
        &training_reference,
        &observe,
        &training_initial,
    )
    .await?;
    let final_held = evaluate::<T, _, _, _>(
        &roots,
        &held,
        &h,
        1,
        &energy,
        device,
        &held_reference,
        &observe,
        &held_initial,
    )
    .await?;
    trace.push(json!({"updates":updates,"loss":final_training.loss,"parameters":final_values}));
    let truth = vec![scalar::<T>(device, 12, 1).await?, scalar::<T>(device, 4, 1).await?];
    // This diagnostic uses both true potential and true initial momentum. It is
    // separate from the learned initial-state callback passed to optimization.
    let true_initial = initial_state(
        training_reference.q0.clone(),
        InitialMomentum::Known(training_reference.p0.clone()),
    );
    let true_training = evaluate::<T, _, _, _>(
        &truth,
        &training,
        &h,
        1,
        &potential,
        device,
        &training_reference,
        &observe,
        &true_initial,
    )
    .await?;
    let true_held = evaluate::<T, _, _, _>(
        &truth,
        &held,
        &h,
        1,
        &potential,
        device,
        &held_reference,
        &observe,
        &held_initial,
    )
    .await?;
    let true_refined = evaluate::<T, _, _, _>(
        &truth,
        &held,
        &half_h,
        2,
        &potential,
        device,
        &held_reference,
        &observe,
        &held_initial,
    )
    .await?;
    ensure!(
        true_refined.full_state_mse < 0.2 * true_held.full_state_mse,
        "true-parameter Verlet refinement did not reduce observation error"
    );
    let training_ratio = final_training.loss / initial_training.loss;
    let held_ratio = final_held.loss / initial_held.loss;
    let full_training_ratio = final_training.full_state_mse / initial_training.full_state_mse;
    let full_held_ratio = final_held.full_state_mse / initial_held.full_state_mse;
    let observed_fit = training_ratio <= 0.1 && held_ratio <= 0.1;
    let state_ratios_pass = full_training_ratio <= 0.1 && full_held_ratio <= 0.1;
    let mut roles = match model {
        Model::Duffing => vec!["a", "b"],
        Model::Neural => vec!["frequency", "bias", "output_weight"],
    };
    if learn_initial_momentum {
        roles.push("training_initial_momentum");
    }
    let mut report = json!({"status":"completed","device":device.to_string(),"dtype":format!("{:?}",T::DTYPE),"updates":updates,"requested_updates":iterations,
        "configuration":{"task":"HamiltonianFit","model":format!("{model:?}"),"potential":"a*q^2/2 + b*q^4/4","kinetic_energy":"p^2/2",
            "parameter_shapes":roots.iter().map(|p|p.layout().dims().collect::<Vec<_>>()).collect::<Vec<_>>(),
            "parameter_roles":roles,"potential_parameter_blocks":potential_blocks,"optimization_parameter_count":final_values.len(),
            "learn_initial_momentum":learn_initial_momentum,
            "steps":STEPS,"observation_interval":INTERVAL,"training_systems":TRAIN_Q.len(),"held_out_systems":HELD_Q.len(),
            "optimizer":"typed momentum SGD","learning_rate":if rate_scale==0 {"1"}else{"0.1"},"momentum":"0.8","weight_decay":"0",
            "loss":"mean squared residual over selected scalar observations","observations":observation.name(),
            "initial_conditions":if learn_initial_momentum {"known training position; training momentum learned from zero; held-out position and momentum known"}
                else {"known fixed position and momentum; only future observations are projected"},
            "held_out_scope":"independent potential generalization with known initial position and momentum",
            "reference":"independent host F64 RK4, 16 substeps per observation; compared with 8",
            "decimal_scope":"same typed training algorithm; frozen observations contain F64 information"},
        "reference":{"maximum_refinement_difference":refinement,"tolerance":1e-9},
        "gradient_check":derivatives,"initial_parameters":initial_values,"parameters":final_values,"true_parameters":TRUTH,
        "training":{"initial":initial_training.report(),"final":final_training.report(),"true_parameters":true_training.report(),"loss_ratio":training_ratio,"full_state_loss_ratio":full_training_ratio},
        "held_out":{"initial":initial_held.report(),"final":final_held.report(),"true_parameters":true_held.report(),
            "true_parameters_half_step":true_refined.report(),"loss_ratio":held_ratio,"full_state_loss_ratio":full_held_ratio},"trace":trace});
    if matches!(optimizer, Optimizer::GaussNewton) {
        let configuration = report["configuration"].as_object_mut().unwrap();
        for key in ["learning_rate", "momentum", "weight_decay"] {
            configuration.remove(key);
        }
        configuration.insert("optimizer".into(), json!("typed damped Gauss-Newton"));
        report["optimization"] = fitted.report;
    }
    match model {
        Model::Duffing => {
            let error = final_values[..potential_values]
                .iter()
                .zip(TRUTH)
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0f64, f64::max);
            report["acceptance"] = json!({"passed":observed_fit && state_ratios_pass && error<=0.05,
                "observed_fit_passed":observed_fit,"full_state_recovery_passed":state_ratios_pass && error<=0.05,
                "maximum_loss_ratio":0.1,"maximum_parameter_error":error,"parameter_error_tolerance":0.05});
        }
        Model::Neural => {
            let refinement =
                learned_refinement::<T, _, _, _>(&roots, &held, &energy, device, &observe, &held_initial).await?;
            let mut changes = Vec::new();
            let mut offset = 0;
            for parameter in roots.iter().take(potential_blocks) {
                let end = offset + parameter.numel();
                changes.push(
                    final_values[offset..end]
                        .iter()
                        .zip(&initial_values[offset..end])
                        .map(|(a, b)| (a - b).abs())
                        .fold(0f64, f64::max),
                );
                offset = end;
            }
            report["configuration"]["potential"] = json!("sum_j v_j * (sin(w_j*q^2/4+b_j) - sin(b_j))");
            report["configuration"]["architecture"] = json!({"hidden_width":4,"parameter_blocks":["frequency","bias","output_weight"],
                "symmetry":"even potential through q^2 input","origin":"V(0)=0","trainable_parameters":12});
            report["force_shape"] =
                json!({"initial":initial_force,"final":force_shape::<T,_>(&roots,&energy,device).await?});
            report["acceptance"] = json!({"passed":observed_fit && state_ratios_pass && final_held.full_state_mse<=1e-3
                && refinement["passed"]==true && changes.iter().all(|v|*v>0.),
                "observed_fit_passed":observed_fit,"full_state_recovery_passed":state_ratios_pass && final_held.full_state_mse<=1e-3
                    && refinement["passed"]==true && changes.iter().all(|v|*v>0.),
                "maximum_loss_ratio":0.1,"maximum_held_out_mse":1e-3,"held_out_mse_scope":"full_state",
                "parameter_block_maximum_changes":changes});
            report["learned_model_refinement"] = refinement;
            report.as_object_mut().unwrap().remove("true_parameters");
            report["reference_coefficients_a_b"] = json!(TRUTH);
        }
    }
    if learn_initial_momentum {
        let reference = numbers::<T>(&training_reference.p0, device).await?;
        let learned = &final_values[potential_values..];
        let initial = &initial_values[potential_values..];
        ensure!(
            learned.len() == reference.len(),
            "initial momentum report shape mismatch"
        );
        let errors = learned.iter().zip(&reference).map(|(a, b)| a - b).collect::<Vec<_>>();
        let maximum = errors.iter().map(|e| e.abs()).fold(0f64, f64::max);
        let rmse = (errors.iter().map(|e| e * e).sum::<f64>() / errors.len() as f64).sqrt();
        let passed = maximum <= 0.02 && rmse.is_finite();
        report["initial_momentum"] = json!({"scope":"training trajectories","initial":initial,"learned":learned,"reference":reference,
            "rmse":rmse,"maximum_error":maximum,"maximum_error_tolerance":0.02,"passed":passed});
        report["potential_parameters"] = json!(&final_values[..potential_values]);
        report["acceptance"]["initial_momentum_recovery_passed"] = json!(passed);
        report["acceptance"]["passed"] = json!(report["acceptance"]["passed"] == true && passed);
    }
    Ok(report)
}
pub async fn run(device: &Device, dtype: DType, iterations: usize, options: FitOptions) -> Result<Value> {
    match dtype {
        DType::F32 => fit::<f32>(device, iterations, options).await,
        DType::F64 => fit::<f64>(device, iterations, options).await,
        DType::DECIMAL128 => fit::<BigDecimal<3>>(device, iterations, options).await,
        DType::DECIMAL512 => fit::<BigDecimal<15>>(device, iterations, options).await,
        _ => anyhow::bail!("Hamiltonian fitting requires F32/F64/DECIMAL128/DECIMAL512"),
    }
}

#[cfg(test)]
#[test]
fn independent_reference_matches_linear_oscillator() {
    let trajectory = reference(&[(8, 1)], &[(2, 1)], [1.2, 0.], 8);
    let frequency = 1.2f64.sqrt();
    for (index, state) in trajectory.iter().enumerate() {
        let time = (index + 1) as f64 * INTERVAL;
        let q = 0.8 * (frequency * time).cos() + 0.2 / frequency * (frequency * time).sin();
        let p = 0.2 * (frequency * time).cos() - 0.8 * frequency * (frequency * time).sin();
        assert!((state.q[0] - q).abs() < 2e-10 && (state.p[0] - p).abs() < 2e-10);
    }
}

#[cfg(test)]
#[clumsy_tensor::test]
async fn fitting_accepts_another_energy_and_vector_parameter_block() -> Result<()> {
    let device = Device::Cpu;
    let q0 = [(8, 1), (-6, 1)];
    let p0 = [(2, 1), (-1, 1)];
    let reference = reference_tensors::<f64>(&device, &q0, &p0, &reference(&q0, &p0, [1.2, 0.], 16)).await?;
    let observe = async |q: &Tensor, p: &Tensor| Observation::FullState.project(q, p).await;
    let data = observations::<f64, _>(&reference, &observe).await?;
    let initial = initial_state(reference.q0.clone(), InitialMomentum::Known(reference.p0.clone()));
    let h = scalar::<f64>(&device, 5, 2).await?;
    let energy = async |parameters: &[Tensor], q: &Tensor| {
        scaled(&q.sqr().await?.mul(&parameters[0]).await?, 0.5)
            .await?
            .sum(.., false)
            .await
    };
    let mut parameters = vec![
        TensorMut::from_slice_on(&[0.4f64, 0.7], &[2], &device)
            .await?
            .with_grad()?,
    ];
    let before = number::<f64>(
        &objective::<f64, _, _, _>(&[parameters[0].to_tensor()], &data, &h, &energy, &observe, &initial).await?,
        &device,
    )
    .await?;
    let config = SgdConfig {
        learning_rate: 1f64,
        momentum: 0.8,
        weight_decay: 0.,
    };
    train::<f64, _, _, _>(
        &mut parameters,
        &data,
        &h,
        &energy,
        &config,
        2,
        &device,
        &observe,
        &initial,
    )
    .await?;
    let after = number::<f64>(
        &objective::<f64, _, _, _>(&[parameters[0].to_tensor()], &data, &h, &energy, &observe, &initial).await?,
        &device,
    )
    .await?;
    assert!(after < before);
    let values = parameter_values::<f64>(&[parameters[0].to_tensor()], &device).await?;
    assert!(values[0] > 0.4 && values[1] > 0.7);
    assert_eq!(parameters[0].layout().dims().collect::<Vec<_>>(), [2]);
    Ok(())
}

#[cfg(test)]
#[clumsy_tensor::test]
async fn neural_energy_force_and_center_curvature() -> Result<()> {
    let device = Device::Cpu;
    let parameters = initial_parameters::<f64>(&device, Model::Neural).await?;
    let roots = parameters.iter().map(TensorMut::to_tensor).collect::<Vec<_>>();
    let values = parameter_values::<f64>(&roots, &device).await?;
    let q = tensor::<f64>(&device, &[(6, 1), (-6, 1), (14, 1)], &[3]).await?;
    let derivative = energy_gradient_graph(&q, ConstantOutputs::Reject, async |x: &Tensor| {
        neural_potential(&roots, x).await
    })
    .await?;
    for (q, actual) in numbers::<f64>(&q, &device)
        .await?
        .into_iter()
        .zip(numbers::<f64>(&derivative, &device).await?)
    {
        let expected = q / 2.
            * (0..4)
                .map(|j| values[j + 8] * values[j] * (values[j] * q * q / 4. + values[j + 4]).cos())
                .sum::<f64>();
        assert!(
            (actual - expected).abs() < 2e-12,
            "batched neural force differs from its analytic derivative"
        );
    }
    let zero = tensor::<f64>(&device, &[(0, 0)], &[1]).await?.with_grad()?;
    assert_eq!(
        number::<f64>(&neural_potential(&roots, &zero).await?, &device).await?,
        0.
    );
    let force = energy_gradient_graph(&zero, ConstantOutputs::Reject, async |x: &Tensor| {
        neural_potential(&roots, x).await
    })
    .await?;
    assert_eq!(numbers::<f64>(&force, &device).await?, [0.]);
    let curvature = autograd::grad(&force.sum(.., false).await?, &[&zero]).await?;
    let expected = 0.5
        * (0..4)
            .map(|j| values[j + 8] * values[j] * values[j + 4].cos())
            .sum::<f64>();
    assert!(
        (numbers::<f64>(&curvature[0], &device).await?[0] - expected).abs() < 2e-12,
        "zero force lost its nonzero retained curvature"
    );
    Ok(())
}

#[cfg(test)]
async fn normalized_residual_check<T: FitNumber>() -> Result<()> {
    let device = Device::Cpu;
    for batch in [3, 4] {
        let initial = vec![(0, 0); batch];
        let host = vec![
            Phase {
                q: vec![0.; batch],
                p: vec![0.; batch]
            };
            2
        ];
        let reference = reference_tensors::<T>(&device, &initial, &initial, &host).await?;
        let mut states = Vec::new();
        for time in 0..2 {
            let q = (0..batch).map(|i| ((i + time + 1) as i32, 1)).collect::<Vec<_>>();
            let p = (0..batch)
                .map(|i| (-((2 * i + time + 1) as i32), 1))
                .collect::<Vec<_>>();
            states.push((
                tensor::<T>(&device, &q, &[batch]).await?.with_grad()?,
                tensor::<T>(&device, &p, &[batch]).await?.with_grad()?,
            ));
        }
        for observation in [Observation::FullState, Observation::Position] {
            let observe = async |q: &Tensor, p: &Tensor| observation.project(q, p).await;
            let data = observations::<T, _>(&reference, &observe).await?;
            let residuals = observation_residuals(&states, &data, &observe).await?;
            assert_eq!(
                residuals.len(),
                if observation == Observation::FullState { 4 } else { 2 }
            );
            assert!(residuals.iter().all(|r| r.layout().dims().eq([batch])));
            let actual = least_squares_loss::<T>(&residuals).await?;
            // Independent MSE formula: average the selected q/p components.
            let mut expected = scalar::<T>(&device, 0, 0).await?;
            for ((q, p), (target_q, target_p)) in states.iter().zip(&reference.states) {
                expected = expected
                    .add(&q.sub(target_q).await?.sqr().await?.mean(.., false).await?)
                    .await?;
                if observation == Observation::FullState {
                    expected = expected
                        .add(&p.sub(target_p).await?.sqr().await?.mean(.., false).await?)
                        .await?;
                }
            }
            let expected = scaled(
                &expected,
                if observation == Observation::FullState {
                    0.25
                } else {
                    0.5
                },
            )
            .await?;
            let inputs = states.iter().flat_map(|(q, p)| [q, p]).collect::<Vec<_>>();
            let actual_gradient = autograd::grad(&actual, &inputs).await?;
            let expected_gradient = autograd::grad(&expected, &inputs).await?;
            let tolerance = if T::DTYPE == DType::F32 { 2e-6 } else { 1e-12 };
            assert!(number::<T>(&actual.sub(&expected).await?, &device).await?.abs() <= tolerance);
            for (a, b) in actual_gradient.iter().zip(expected_gradient) {
                assert!(
                    numbers::<T>(&a.sub(&b).await?, &device)
                        .await?
                        .iter()
                        .all(|error| error.abs() <= tolerance)
                );
            }
            if observation == Observation::Position {
                for p in actual_gradient.iter().skip(1).step_by(2) {
                    assert!(
                        read::<T>(p, &device).await?.iter().all(|v| *v == T::decimal(0, 0)),
                        "independent unobserved momentum must have zero direct cotangent"
                    );
                }
            }
            let mut malformed = states.clone();
            malformed[0].0 = malformed[0].0.reshape(&[1, batch])?;
            assert!(
                observation_residuals(&malformed, &data, &observe).await.is_err(),
                "broadcasting must not change observation meaning"
            );
        }
    }
    Ok(())
}
#[cfg(test)]
#[clumsy_tensor::test]
async fn residual_normalization_preserves_loss_and_gradient() -> Result<()> {
    normalized_residual_check::<f32>().await?;
    normalized_residual_check::<f64>().await?;
    normalized_residual_check::<BigDecimal<3>>().await?;
    normalized_residual_check::<BigDecimal<15>>().await
}

#[cfg(test)]
#[clumsy_tensor::test]
async fn position_targets_exclude_future_momentum() -> Result<()> {
    let device = Device::Cpu;
    let mut reference =
        reference_tensors::<f64>(&device, &TRAIN_Q, &TRAIN_P, &reference(&TRAIN_Q, &TRAIN_P, TRUTH, 16)).await?;
    let observe = async |q: &Tensor, p: &Tensor| Observation::Position.project(q, p).await;
    let data = observations::<f64, _>(&reference, &observe).await?;
    let initial = initial_state(reference.q0.clone(), InitialMomentum::Known(reference.p0.clone()));
    assert!(
        data.targets
            .iter()
            .all(|blocks| blocks.len() == 1 && !blocks[0].requires_grad())
    );
    let root = scalar::<f64>(&device, 1, 0).await?.with_grad()?;
    let parameters = vec![
        root.mul_scalar(0.4f64).await?,
        scalar::<f64>(&device, 1, 1).await?.with_grad()?,
    ];
    let ids = parameters.iter().map(Tensor::id).collect::<Vec<_>>();
    let retained = parameters[0].cube().await?;
    let h = scalar::<f64>(&device, 5, 2).await?;
    let config = NewtonCgConfig::<f64>::default();
    let loss = objective::<f64, _, _, _>(&parameters, &data, &h, &potential, &observe, &initial).await?;
    let gradients = autograd::grad(&loss, &parameters.iter().collect::<Vec<_>>()).await?;
    let step = gauss_newton_step(&parameters, &config, async |p: &[Tensor]| {
        residuals(p, &data, &h, &potential, &observe, &initial).await
    })
    .await?;
    let before = evaluate::<f64, _, _, _>(
        &parameters,
        &data,
        &h,
        1,
        &potential,
        &device,
        &reference,
        &observe,
        &initial,
    )
    .await?;
    for (_, p) in &mut reference.states {
        *p = p.add_scalar(100f64).await?;
    }
    let altered = observations::<f64, _>(&reference, &observe).await?;
    let altered_loss = objective::<f64, _, _, _>(&parameters, &altered, &h, &potential, &observe, &initial).await?;
    let altered_gradients = autograd::grad(&altered_loss, &parameters.iter().collect::<Vec<_>>()).await?;
    let altered_step = gauss_newton_step(&parameters, &config, async |p: &[Tensor]| {
        residuals(p, &altered, &h, &potential, &observe, &initial).await
    })
    .await?;
    assert_eq!(
        read::<f64>(&loss, &device).await?,
        read::<f64>(&altered_loss, &device).await?
    );
    for (a, b) in gradients
        .iter()
        .chain(&step.parameters)
        .zip(altered_gradients.iter().chain(&altered_step.parameters))
    {
        assert_eq!(read::<f64>(a, &device).await?, read::<f64>(b, &device).await?);
    }
    assert_eq!(step.report.status, NewtonCgStatus::Accepted);
    assert_eq!(
        step.report.objective_evaluations,
        altered_step.report.objective_evaluations
    );
    let after = evaluate::<f64, _, _, _>(
        &parameters,
        &altered,
        &h,
        1,
        &potential,
        &device,
        &reference,
        &observe,
        &initial,
    )
    .await?;
    assert_eq!(before.loss, after.loss);
    assert_eq!(before.q_rmse, after.q_rmse);
    assert!(after.p_rmse > before.p_rmse + 90. && after.full_state_mse > before.full_state_mse + 1000.);
    // Missing or poisoned future momentum cannot be evaluated by a zero mask.
    for missing in [true, false] {
        for (_, p) in &mut reference.states {
            *p = if missing {
                Tensor::from_slice(&[] as &[f64], &[0])?
            } else {
                Tensor::from_slice(&[f64::NAN; 4], &[4])?
            };
        }
        let hidden = observations::<f64, _>(&reference, &observe).await?;
        let hidden_loss = objective::<f64, _, _, _>(&parameters, &hidden, &h, &potential, &observe, &initial).await?;
        assert_eq!(
            read::<f64>(&loss, &device).await?,
            read::<f64>(&hidden_loss, &device).await?
        );
    }
    assert_eq!(parameters.iter().map(Tensor::id).collect::<Vec<_>>(), ids);
    assert!((number::<f64>(&autograd::grad(&retained, &[&root]).await?[0], &device).await? - 0.192).abs() < 1e-12);
    assert_eq!(parameter_values::<f64>(&parameters, &device).await?, [0.4, 0.1]);
    Ok(())
}

#[cfg(test)]
#[clumsy_tensor::test]
async fn position_loss_retains_initial_momentum_history() -> Result<()> {
    let device = Device::Cpu;
    let reference = reference_tensors::<f64>(
        &device,
        &[(1, 0)],
        &[(0, 0)],
        &[Phase {
            q: vec![0.],
            p: vec![99.],
        }],
    )
    .await?;
    let observe = async |q: &Tensor, p: &Tensor| Observation::Position.project(q, p).await;
    let data = observations::<f64, _>(&reference, &observe).await?;
    let root = tensor::<f64>(&device, &[(5, 1)], &[1]).await?.with_grad()?;
    let initial = initial_state(reference.q0.clone(), InitialMomentum::Known(root.sqr().await?));
    let parameters = vec![scalar::<f64>(&device, 2, 0).await?, scalar::<f64>(&device, 0, 0).await?];
    let h = scalar::<f64>(&device, 1, 1).await?;
    let loss = objective::<f64, _, _, _>(&parameters, &data, &h, &potential, &observe, &initial).await?;
    // One Verlet step gives q=0.99+0.1*root^2; L=q^2 for the single q target.
    let first = autograd::grad_graph(&loss, &[&root]).await?;
    let second = autograd::grad(&first[0].sum(.., false).await?, &[&root]).await?;
    assert!((number::<f64>(&loss, &device).await? - 1.030225).abs() < 1e-12);
    assert!((numbers::<f64>(&first[0], &device).await?[0] - 0.203).abs() < 1e-12);
    assert!((numbers::<f64>(&second[0], &device).await?[0] - 0.426).abs() < 1e-12);
    assert_eq!(read::<f64>(&root, &device).await?, [0.5]);
    Ok(())
}

#[cfg(test)]
#[clumsy_tensor::test]
async fn custom_observation_projects_multiple_block_shapes() -> Result<()> {
    let device = Device::Cpu;
    let reference = reference_tensors::<f64>(
        &device,
        &[(0, 0); 2],
        &[(0, 0); 2],
        &[Phase {
            q: vec![0.; 2],
            p: vec![0.; 2],
        }],
    )
    .await?;
    let observe = async |q: &Tensor, p: &Tensor| {
        Ok(vec![
            q.add(&p.mul_scalar(0.5f64).await?).await?,
            q.sum(.., false).await?,
        ])
    };
    let data = observations::<f64, _>(&reference, &observe).await?;
    assert_eq!(data.targets[0][0].layout().dims().collect::<Vec<_>>(), [2]);
    assert_eq!(data.targets[0][1].layout().rank(), 0);
    let q = Tensor::from_slice(&[1f64, 2.], &[2])?.with_grad()?;
    let p = Tensor::from_slice(&[3f64, 4.], &[2])?.with_grad()?;
    let states = vec![(q.clone(), p.clone())];
    let loss = observation_loss::<f64, _>(&states, &data, &observe).await?;
    let gradient = autograd::grad(&loss, &[&q, &p]).await?;
    assert!((number::<f64>(&loss, &device).await? - 31.25 / 3.).abs() < 1e-12);
    for (actual, expected) in numbers::<f64>(&gradient[0], &device)
        .await?
        .into_iter()
        .zip([11. / 3., 14. / 3.])
    {
        assert!((actual - expected).abs() < 1e-12);
    }
    for (actual, expected) in numbers::<f64>(&gradient[1], &device)
        .await?
        .into_iter()
        .zip([2.5 / 3., 4. / 3.])
    {
        assert!((actual - expected).abs() < 1e-12);
    }
    let wrong_blocks = async |q: &Tensor, _: &Tensor| Ok(vec![q.clone()]);
    assert!(observation_residuals(&states, &data, &wrong_blocks).await.is_err());
    let empty = async |_: &Tensor, _: &Tensor| Ok(Vec::<Tensor>::new());
    assert!(observations::<f64, _>(&reference, &empty).await.is_err());
    Ok(())
}

#[cfg(test)]
async fn learned_initial_check<T: FitNumber>() -> Result<()> {
    let device = Device::Cpu;
    let reference = reference_tensors::<T>(
        &device,
        &[(1, 0)],
        &[(99, 0)],
        &[Phase {
            q: vec![0.],
            p: vec![99.],
        }],
    )
    .await?;
    let observe = async |q: &Tensor, p: &Tensor| Observation::Position.project(q, p).await;
    let data = observations::<T, _>(&reference, &observe).await?;
    let initial = initial_state(reference.q0.clone(), InitialMomentum::Parameter(1));
    let root = tensor::<T>(&device, &[(5, 1)], &[1]).await?.with_grad()?;
    let parameters = vec![scalar::<T>(&device, 2, 0).await?.with_grad()?, root.sqr().await?];
    let energy = async |parameters: &[Tensor], q: &Tensor| {
        scaled(&q.sqr().await?.mul(&parameters[0]).await?, 0.5)
            .await?
            .sum(.., false)
            .await
    };
    let h = scalar::<T>(&device, 1, 1).await?;
    let loss = objective::<T, _, _, _>(&parameters, &data, &h, &energy, &observe, &initial).await?;
    // q=1+0.1*p0-0.005*a; p0=root^2. These are independent one-step derivatives.
    let first = autograd::grad_graph(&loss, &[&parameters[0], &root]).await?;
    let second = autograd::grad(&first[1].sum(.., false).await?, &[&root]).await?;
    let mixed = autograd::grad(&first[0], &[&root]).await?;
    let tolerance = if T::DTYPE == DType::F32 { 2e-6 } else { 1e-12 };
    for (actual, expected) in [
        (number::<T>(&loss, &device).await?, 1.030225),
        (number::<T>(&first[0], &device).await?, -0.01015),
        (numbers::<T>(&first[1], &device).await?[0], 0.203),
        (numbers::<T>(&second[0], &device).await?[0], 0.426),
        (numbers::<T>(&mixed[0], &device).await?[0], -0.001),
    ] {
        assert!((actual - expected).abs() < tolerance, "{actual} != {expected}");
    }
    let config = NewtonCgConfig::<T>::default();
    let step = gauss_newton_step(&parameters, &config, async |p: &[Tensor]| {
        residuals(p, &data, &h, &energy, &observe, &initial).await
    })
    .await?;
    assert_eq!(step.report.status, NewtonCgStatus::Accepted);
    // For d=(-0.005,0.1), (2*d*d^T+0.001*I)*delta=-2*q*d.
    let expected = [2. + 0.01015 / 0.02105, 0.25 - 0.203 / 0.02105];
    for (actual, expected) in parameter_values::<T>(&step.parameters, &device)
        .await?
        .into_iter()
        .zip(expected)
    {
        assert!((actual - expected).abs() < if T::DTYPE == DType::F32 { 3e-5 } else { 1e-9 });
    }
    let mut changed = parameters.clone();
    changed[1] = tensor::<T>(&device, &[(5, 1)], &[1]).await?;
    let changed_loss = objective::<T, _, _, _>(&changed, &data, &h, &energy, &observe, &initial).await?;
    assert!(
        (number::<T>(&changed_loss, &device).await? - 1.0816).abs() < tolerance,
        "initial callback must use the current parameter argument"
    );
    assert_eq!(read::<T>(&root, &device).await?, [T::decimal(5, 1)]);
    assert_eq!(read::<T>(&parameters[1], &device).await?, [T::decimal(25, 2)]);
    let retained = autograd::grad(&root.cube().await?.sum(.., false).await?, &[&root]).await?;
    assert!((numbers::<T>(&retained[0], &device).await?[0] - 0.75).abs() < tolerance);
    assert!(
        rollout(&parameters[..1], &data, &h, 1, &energy, &initial)
            .await
            .is_err(),
        "missing momentum must not fall back to truth"
    );
    changed[1] = tensor::<T>(&device, &[(0, 0); 2], &[2]).await?;
    assert!(
        rollout(&changed, &data, &h, 1, &energy, &initial).await.is_err(),
        "initial momentum must not broadcast"
    );
    Ok(())
}
#[cfg(test)]
#[clumsy_tensor::test]
async fn learned_initial_state_history_and_binding() -> Result<()> {
    learned_initial_check::<f32>().await?;
    learned_initial_check::<f64>().await?;
    learned_initial_check::<BigDecimal<3>>().await?;
    learned_initial_check::<BigDecimal<15>>().await
}

#[cfg(test)]
#[clumsy_tensor::test]
async fn learned_initial_state_excludes_reference_momentum() -> Result<()> {
    let device = Device::Cpu;
    let mut reference =
        reference_tensors::<f64>(&device, &TRAIN_Q, &TRAIN_P, &reference(&TRAIN_Q, &TRAIN_P, TRUTH, 16)).await?;
    let observe = async |q: &Tensor, p: &Tensor| Observation::Position.project(q, p).await;
    let data = observations::<f64, _>(&reference, &observe).await?;
    let initial = initial_state(reference.q0.clone(), InitialMomentum::Parameter(2));
    let energy = async |parameters: &[Tensor], q: &Tensor| potential(&parameters[..2], q).await;
    let parameters = vec![
        scalar::<f64>(&device, 4, 1).await?.with_grad()?,
        scalar::<f64>(&device, 1, 1).await?.with_grad()?,
        tensor::<f64>(&device, &[(0, 0); 4], &[4]).await?.with_grad()?,
    ];
    let h = scalar::<f64>(&device, 5, 2).await?;
    let config = NewtonCgConfig::<f64>::default();
    let loss = objective::<f64, _, _, _>(&parameters, &data, &h, &energy, &observe, &initial).await?;
    let gradient = autograd::grad(&loss, &parameters.iter().collect::<Vec<_>>()).await?;
    let step = gauss_newton_step(&parameters, &config, async |p: &[Tensor]| {
        residuals(p, &data, &h, &energy, &observe, &initial).await
    })
    .await?;
    let before = evaluate::<f64, _, _, _>(
        &parameters,
        &data,
        &h,
        1,
        &energy,
        &device,
        &reference,
        &observe,
        &initial,
    )
    .await?;
    reference.p0 = reference.p0.add_scalar(100f64).await?;
    for (_, p) in &mut reference.states {
        *p = p.add_scalar(100f64).await?;
    }
    // Keep observed q fixed while altering separately stored hidden truth.
    let altered = observations::<f64, _>(&reference, &observe).await?;
    let altered_loss = objective::<f64, _, _, _>(&parameters, &altered, &h, &energy, &observe, &initial).await?;
    let altered_gradient = autograd::grad(&altered_loss, &parameters.iter().collect::<Vec<_>>()).await?;
    let altered_step = gauss_newton_step(&parameters, &config, async |p: &[Tensor]| {
        residuals(p, &altered, &h, &energy, &observe, &initial).await
    })
    .await?;
    assert_eq!(
        read::<f64>(&loss, &device).await?,
        read::<f64>(&altered_loss, &device).await?
    );
    for (a, b) in gradient
        .iter()
        .chain(&step.parameters)
        .zip(altered_gradient.iter().chain(&altered_step.parameters))
    {
        assert_eq!(read::<f64>(a, &device).await?, read::<f64>(b, &device).await?);
    }
    assert_eq!(step.report.status, NewtonCgStatus::Accepted);
    assert_eq!(
        step.report.objective_evaluations,
        altered_step.report.objective_evaluations
    );
    let after = evaluate::<f64, _, _, _>(
        &parameters,
        &altered,
        &h,
        1,
        &energy,
        &device,
        &reference,
        &observe,
        &initial,
    )
    .await?;
    assert_eq!(before.loss, after.loss);
    assert_eq!(before.q_rmse, after.q_rmse);
    assert!(after.p_rmse > before.p_rmse + 90. && after.full_state_mse > before.full_state_mse + 1000.);
    reference.p0 = Tensor::from_slice(&[f64::NAN; 4], &[4])?;
    for (_, p) in &mut reference.states {
        *p = Tensor::from_slice(&[f64::NAN; 4], &[4])?;
    }
    let poisoned = observations::<f64, _>(&reference, &observe).await?;
    let poisoned_loss = objective::<f64, _, _, _>(&parameters, &poisoned, &h, &energy, &observe, &initial).await?;
    assert_eq!(
        read::<f64>(&loss, &device).await?,
        read::<f64>(&poisoned_loss, &device).await?
    );

    let held =
        reference_tensors::<f64>(&device, &HELD_Q, &HELD_P, &self::reference(&HELD_Q, &HELD_P, TRUTH, 16)).await?;
    let held_data = observations::<f64, _>(&held, &observe).await?;
    let held_initial = initial_state(held.q0.clone(), InitialMomentum::Known(held.p0.clone()));
    let before = rollout(&parameters, &held_data, &h, 1, &energy, &held_initial).await?;
    let mut changed = parameters.clone();
    changed[2] = changed[2].add_scalar(10f64).await?;
    let after = rollout(&changed, &held_data, &h, 1, &energy, &held_initial).await?;
    assert_eq!(
        state_difference::<f64>(&before, &after, &device).await?,
        0.,
        "training momentum must not enter independent held-out trajectories"
    );
    Ok(())
}
