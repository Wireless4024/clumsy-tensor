//! Exact fixed-SGD MAML on CPU F64, with independent references and real episodes.
use anyhow::{
    Context,
    ensure,
};
use clap::{
    Parser,
    ValueEnum,
};
use clumsy_compute::ops::{
    Tanh,
    TanhVariant,
};
use clumsy_tensor::autograd::{
    ConstantOutputs,
    grad,
    grad_graph,
    vjp,
};
use clumsy_tensor::operation::loss::{
    Reduction,
    cross_entropy,
};
use clumsy_tensor::operation::spatial;
use clumsy_tensor::{
    Conv2dConfig,
    Pool2dConfig,
    Result,
    Tensor,
    no_grad,
};
use serde_json::{
    Value,
    json,
};
use std::{
    path::PathBuf,
    time::Instant,
};
#[path = "maml/data.rs"]
mod data;
#[path = "common/experiment.rs"]
mod experiment;
#[path = "common/higher_order_verify.rs"]
mod higher_order_verify;
#[path = "maml/verify.rs"]
mod verify;

type Parameters = Vec<Tensor>;
#[derive(Clone, Copy, Debug, ValueEnum)]
enum Task {
    Verify,
    Sinusoid,
    Omniglot,
}
#[derive(Parser, Debug)]
#[command(about = "Exact fixed-SGD MAML; CPU F64 application qualification, not a Conv4 reproduction")]
struct Args {
    #[arg(value_enum,default_value_t=Task::Verify)]
    task: Task,
    #[arg(long, default_value = "data/higher-order/omniglot")]
    data: PathBuf,
    #[arg(long, default_value_t = 100)]
    iterations: usize,
    #[arg(long, default_value_t = 2)]
    meta_batch: usize,
    #[arg(long, default_value_t = 3)]
    inner_steps: usize,
    #[arg(long, default_value_t = 0.1)]
    inner_lr: f64,
    #[arg(long, default_value_t = 0.01)]
    outer_lr: f64,
    #[arg(long, default_value_t = 1)]
    shots: usize,
    #[arg(long, default_value_t = 15)]
    queries: usize,
    #[arg(long, default_value_t = 4)]
    channels: usize,
    #[arg(long, default_value_t = 20)]
    eval_episodes: usize,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long)]
    first_order: bool,
    #[arg(long)]
    output: Option<PathBuf>,
    #[command(flatten)]
    experiment: experiment::Options,
}

// SplitMix64, with rejection sampling for bounded indices. Separate streams
// make evaluation independent of the number of training calls.
struct Random(u64);
impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn index(&mut self, n: usize) -> usize {
        assert!(n > 0);
        let bound = n as u64;
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let value = self.next();
            if value >= threshold {
                return (value % bound) as usize;
            }
        }
    }
    fn shuffle<T>(&mut self, values: &mut [T]) {
        for i in (1..values.len()).rev() {
            let j = self.index(i + 1);
            values.swap(i, j);
        }
    }
}
async fn values(value: &Tensor) -> Result<Vec<f64>> {
    Ok(value.contiguous().await?.as_slice::<f64>()?.to_vec())
}
async fn number(value: &Tensor) -> Result<f64> {
    ensure!(value.numel() == 1, "expected one loss value");
    let value = values(value).await?[0];
    ensure!(value.is_finite(), "nonfinite loss");
    Ok(value)
}
fn leaves(parameters: &[Tensor]) -> Result<Parameters> {
    parameters.iter().map(|p| p.detach().with_grad()).collect()
}
async fn update(parameters: &[Tensor], gradient: &[Tensor], rate: f64) -> Result<Parameters> {
    ensure!(parameters.len() == gradient.len(), "parameter/gradient count mismatch");
    no_grad(async {
        let mut result = Vec::new();
        for (p, g) in parameters.iter().zip(gradient) {
            result.push(p.sub(&g.mul_scalar(rate).await?).await?);
        }
        Ok(result)
    })
    .await
}
async fn finite(parameters: &[Tensor]) -> Result<()> {
    for p in parameters {
        ensure!(
            values(p).await?.iter().all(|v| v.is_finite()),
            "nonfinite parameter/gradient"
        );
    }
    Ok(())
}
struct SavedStep {
    parameters: Parameters,
    gradient: Parameters,
}
struct MetaGradient {
    gradient: Parameters,
    first_order: Parameters,
    loss: f64,
    adapt_seconds: f64,
    reverse_seconds: f64,
}
async fn adapt<F>(
    initial: &[Tensor],
    steps: usize,
    rate: f64,
    support: &F,
    save: bool,
) -> Result<(Parameters, Vec<SavedStep>)>
where
    F: AsyncFn(&[Tensor], usize) -> Result<Tensor>,
{
    let mut p = leaves(initial)?;
    let mut saved = Vec::new();
    for k in 0..steps {
        let loss = support(&p, k).await?;
        let refs = p.iter().collect::<Vec<_>>();
        let g = if save {
            grad_graph(&loss, &refs).await?
        } else {
            grad(&loss, &refs).await?
        };
        let next = update(&p, &g, rate).await?;
        if save {
            saved.push(SavedStep {
                parameters: p,
                gradient: g,
            });
        }
        p = leaves(&next)?;
    }
    Ok((p, saved))
}
async fn meta_gradient<F, G>(
    initial: &[Tensor],
    steps: usize,
    rate: f64,
    support: &F,
    query: &G,
    exact: bool,
) -> Result<MetaGradient>
where
    F: AsyncFn(&[Tensor], usize) -> Result<Tensor>,
    G: AsyncFn(&[Tensor]) -> Result<Tensor>,
{
    let start = Instant::now();
    let (p, saved) = adapt(initial, steps, rate, support, exact).await?;
    let loss = query(&p).await?;
    let loss_value = number(&loss).await?;
    let mut q = grad(&loss, &p.iter().collect::<Vec<_>>()).await?;
    let first_order = q.clone();
    let adapt_seconds = start.elapsed().as_secs_f64();
    let start = Instant::now();
    for step in saved.into_iter().rev() {
        // One joint seeded VJP retains cross-parameter Hessian blocks. q is a
        // fixed cotangent here, not an expression differentiated in this sweep.
        let roots = step.gradient.iter().zip(&q).collect::<Vec<_>>();
        let h = vjp(
            &roots,
            &step.parameters.iter().collect::<Vec<_>>(),
            ConstantOutputs::Allow,
        )
        .await?;
        q = update(&q, &h, rate).await?;
    }
    finite(&q).await?;
    Ok(MetaGradient {
        gradient: q,
        first_order,
        loss: loss_value,
        adapt_seconds,
        reverse_seconds: start.elapsed().as_secs_f64(),
    })
}
async fn objective<F, G>(initial: &[Tensor], steps: usize, rate: f64, support: &F, query: &G) -> Result<f64>
where
    F: AsyncFn(&[Tensor], usize) -> Result<Tensor>,
    G: AsyncFn(&[Tensor]) -> Result<Tensor>,
{
    let (p, _) = adapt(initial, steps, rate, support, false).await?;
    no_grad(async { number(&query(&p).await?).await }).await
}
async fn shifted(parameters: &[Tensor], direction: &[Tensor], amount: f64) -> Result<Parameters> {
    update(parameters, direction, -amount).await
}
async fn dot(a: &[Tensor], b: &[Tensor]) -> Result<f64> {
    ensure!(a.len() == b.len(), "dot tuple length");
    let mut result = 0.;
    for (a, b) in a.iter().zip(b) {
        let a = values(a).await?;
        let b = values(b).await?;
        ensure!(a.len() == b.len(), "dot shape");
        result += a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    }
    Ok(result)
}

struct Episode {
    support_x: Tensor,
    support_y: Tensor,
    query_x: Tensor,
    query_y: Tensor,
    identity: Value,
}
#[derive(Clone, Copy)]
enum Model {
    Sinusoid { width: usize },
    Conv { channels: usize },
}
impl Model {
    fn parameters(self, rng: &mut Random) -> Result<Parameters> {
        let specs = match self {
            Self::Sinusoid { width } => vec![
                (vec![1, width], 1),
                (vec![width], 0),
                (vec![width, 1], width),
                (vec![1], 0),
            ],
            Self::Conv { channels } => vec![
                (vec![channels, 1, 3, 3], 9),
                (vec![1, channels, 1, 1], 0),
                (vec![49 * channels, 5], 49 * channels),
                (vec![5], 0),
            ],
        };
        specs
            .into_iter()
            .map(|(shape, fan_in)| {
                let count = shape.iter().product::<usize>();
                let scale = if fan_in == 0 { 0. } else { (3. / fan_in as f64).sqrt() };
                let data = (0..count).map(|_| (2. * rng.unit() - 1.) * scale).collect::<Vec<_>>();
                Tensor::from_slice(&data, &shape)
            })
            .collect()
    }
    async fn predict(self, p: &[Tensor], x: &Tensor) -> Result<Tensor> {
        ensure!(p.len() == 4, "model needs four parameter blocks");
        match self {
            Self::Sinusoid { .. } => {
                x.matmul(&p[0], None)
                    .await?
                    .add(&p[1])
                    .await?
                    .apply(Tanh::new(TanhVariant::Accurate))
                    .await?
                    .matmul(&p[2], None)
                    .await?
                    .add(&p[3])
                    .await
            }
            Self::Conv { channels } => {
                let n = x.layout().dims().next().context("missing batch dimension")?;
                spatial::avg_pool2d(
                    &spatial::conv2d(
                        x,
                        &p[0],
                        Conv2dConfig {
                            padding: [[1, 1], [1, 1]],
                            stride: [2, 2],
                            ..Default::default()
                        },
                    )
                    .await?
                    .add(&p[1])
                    .await?
                    .apply(Tanh::new(TanhVariant::Accurate))
                    .await?,
                    Pool2dConfig::new([2, 2]),
                )
                .await?
                .reshape(&[n, 49 * channels])?
                .matmul(&p[2], None)
                .await?
                .add(&p[3])
                .await
            }
        }
    }
    async fn loss(self, p: &[Tensor], x: &Tensor, y: &Tensor) -> Result<Tensor> {
        let prediction = self.predict(p, x).await?;
        match self {
            Self::Sinusoid { .. } => {
                prediction
                    .sub(y)
                    .await?
                    .sqr()
                    .await?
                    .mean(.., false)
                    .await?
                    .mul_scalar(0.5f64)
                    .await
            }
            Self::Conv { .. } => cross_entropy(&prediction, y, -1, Reduction::Mean).await,
        }
    }
    async fn accuracy(self, p: &[Tensor], x: &Tensor, y: &Tensor) -> Result<Option<f64>> {
        if matches!(self, Self::Sinusoid { .. }) {
            return Ok(None);
        }
        let scores = values(&self.predict(p, x).await?).await?;
        let labels = y.as_slice::<u32>()?;
        ensure!(scores.iter().all(|v| v.is_finite()), "nonfinite logits");
        let count = scores
            .as_chunks::<5>()
            .0
            .iter()
            .zip(labels.iter())
            .filter(|(row, label)| {
                let prediction = (0..5).max_by(|&i, &j| row[i].total_cmp(&row[j])).unwrap();
                prediction == **label as usize
            })
            .count();
        Ok(Some(count as f64 / labels.len() as f64))
    }
}
async fn sinusoid(rng: &mut Random, shots: usize, queries: usize) -> Result<Episode> {
    let amplitude = 0.1 + 4.9 * rng.unit();
    let phase = std::f64::consts::PI * rng.unit();
    let mut draw = |n| -> Result<(Tensor, Tensor)> {
        let x = (0..n).map(|_| 10. * rng.unit() - 5.).collect::<Vec<_>>();
        let y = x.iter().map(|x| amplitude * (x - phase).sin()).collect::<Vec<_>>();
        Ok((Tensor::from_slice(&x, &[n, 1])?, Tensor::from_slice(&y, &[n, 1])?))
    };
    let (support_x, support_y) = draw(shots)?;
    let (query_x, query_y) = draw(queries)?;
    Ok(Episode {
        identity: json!({"amplitude":amplitude,"phase":phase,"support_x":values(&support_x).await?,"query_x":values(&query_x).await?}),
        support_x,
        support_y,
        query_x,
        query_y,
    })
}
fn statistics(values: &[f64]) -> Value {
    let n = values.len();
    let mean = values.iter().sum::<f64>() / n as f64;
    let stderr = if n > 1 {
        Some((values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / ((n - 1) * n) as f64).sqrt())
    } else {
        None
    };
    json!({"mean":mean,"standard_error":stderr,"episodes":n})
}
async fn evaluate(model: Model, p: &[Tensor], episodes: &[Episode], args: &Args) -> Result<Value> {
    let mut before = Vec::new();
    let mut after = Vec::new();
    let mut before_accuracy = Vec::new();
    let mut after_accuracy = Vec::new();
    let mut prediction_witness = Value::Null;
    for (index, episode) in episodes.iter().enumerate() {
        let support = async |p: &[Tensor], _| model.loss(p, &episode.support_x, &episode.support_y).await;
        before.push(no_grad(async { number(&model.loss(p, &episode.query_x, &episode.query_y).await?).await }).await?);
        if let Some(value) = no_grad(async { model.accuracy(p, &episode.query_x, &episode.query_y).await }).await? {
            before_accuracy.push(value);
        }
        let (adapted, _) = adapt(p, args.inner_steps, args.inner_lr, &support, false).await?;
        after.push(
            no_grad(async { number(&model.loss(&adapted, &episode.query_x, &episode.query_y).await?).await }).await?,
        );
        if index == 0 {
            prediction_witness = json!({"episode":episode.identity,
            "before":no_grad(async {values(&model.predict(p,&episode.query_x).await?).await}).await?,
            "after":no_grad(async {values(&model.predict(&adapted,&episode.query_x).await?).await}).await?});
        }
        if let Some(value) =
            no_grad(async { model.accuracy(&adapted, &episode.query_x, &episode.query_y).await }).await?
        {
            after_accuracy.push(value);
        }
    }
    Ok(
        json!({"prediction_witness":prediction_witness,"episode_losses":{"before":before,"after":after},
        "episode_accuracies":{"before":before_accuracy,"after":after_accuracy},
        "before_adaptation_loss":statistics(&before),"after_adaptation_loss":statistics(&after),
        "before_adaptation_accuracy":if before_accuracy.is_empty(){Value::Null}else{statistics(&before_accuracy)},
        "after_adaptation_accuracy":if after_accuracy.is_empty(){Value::Null}else{statistics(&after_accuracy)}}),
    )
}
async fn report_parameters(p: &[Tensor]) -> Result<Value> {
    let mut result = Vec::new();
    for p in p {
        result.push(json!({"shape":p.layout().dims().collect::<Vec<_>>(),"values":values(p).await?}));
    }
    Ok(json!(result))
}
async fn train(args: &Args, producer: &Value) -> Result<Value> {
    let dataset = if matches!(args.task, Task::Omniglot) {
        Some(data::Omniglot::load(&args.data)?)
    } else {
        None
    };
    let model = if dataset.is_some() {
        Model::Conv {
            channels: args.channels,
        }
    } else {
        Model::Sinusoid { width: 16 }
    };
    let make_episode = async |split: &str, rng: &mut Random| -> Result<Episode> {
        match &dataset {
            Some(data) => data.episode(split, args.shots, args.queries, rng),
            None => sinusoid(rng, args.shots, args.queries).await,
        }
    };
    let mut initial_rng = Random(args.seed);
    let initial = model.parameters(&mut initial_rng)?;
    let mut training_rng = Random(args.seed ^ 0x747261696e);
    let mut validation_rng = Random(args.seed ^ 0x76616c);
    let mut test_rng = Random(args.seed ^ 0x74657374);
    let mut validation = Vec::new();
    let mut test = Vec::new();
    for _ in 0..args.eval_episodes {
        validation.push(make_episode("validation", &mut validation_rng).await?);
    }
    for _ in 0..args.eval_episodes {
        test.push(make_episode("test", &mut test_rng).await?);
    }
    let evaluation = experiment::digest(
        &json!({"validation":validation.iter().map(|e|&e.identity).collect::<Vec<_>>(),
        "test":test.iter().map(|e|&e.identity).collect::<Vec<_>>()}),
    )?;
    let protocol = json!({"task":format!("{:?}",args.task),"model":if dataset.is_some(){"conv-pool-linear-v1"}else{"sinusoid-mlp16-v1"},
        "seed":args.seed,"meta_batch":args.meta_batch,"inner_steps":args.inner_steps,"inner_lr_bits":args.inner_lr.to_bits(),
        "outer_lr_bits":args.outer_lr.to_bits(),"shots":args.shots,"queries":args.queries,"channels":if dataset.is_some(){Some(args.channels)}else{None},
        "first_order":args.first_order,"eval_episodes":args.eval_episodes,"evaluation_sha256":evaluation,
        "dataset_manifest_sha256":dataset.as_ref().map(|d|&d.manifest_sha256),"optimizer":"fixed-sgd-v1"});
    let (session, mut p, rng) = experiment::Session::begin(
        &args.experiment,
        args.iterations,
        protocol,
        &initial,
        Some(training_rng.0),
        producer,
    )
    .await?;
    training_rng.0 = rng.context("missing training sampler")?;
    let initial_parameters = report_parameters(&p).await?;
    let mut first_gradient = Value::Null;
    let before = evaluate(model, &p, &validation, args).await?;
    let start = Instant::now();
    let mut trace = Vec::new();
    let mut episodes = Vec::new();
    let mut adapt_seconds = 0.;
    let mut reverse_seconds = 0.;
    for iteration in session.start..session.end {
        let mut total: Option<Parameters> = None;
        let mut loss = 0.;
        for _ in 0..args.meta_batch {
            let episode = make_episode("train", &mut training_rng).await?;
            let support = async |p: &[Tensor], _| model.loss(p, &episode.support_x, &episode.support_y).await;
            let query = async |p: &[Tensor]| model.loss(p, &episode.query_x, &episode.query_y).await;
            let result =
                meta_gradient(&p, args.inner_steps, args.inner_lr, &support, &query, !args.first_order).await?;
            loss += result.loss;
            adapt_seconds += result.adapt_seconds;
            reverse_seconds += result.reverse_seconds;
            total = Some(match total {
                None => result.gradient,
                Some(old) => {
                    no_grad(async {
                        let mut sum = Vec::new();
                        for (a, b) in old.iter().zip(&result.gradient) {
                            sum.push(a.add(b).await?);
                        }
                        Ok::<_, clumsy_tensor::Error>(sum)
                    })
                    .await?
                }
            });
            episodes.push(episode.identity);
        }
        let gradient = total.context("empty meta batch")?;
        finite(&gradient).await?;
        if iteration == session.start {
            first_gradient = report_parameters(&gradient).await?;
        }
        let gradient_sha256 = experiment::tensor_digest(&gradient.iter().collect::<Vec<_>>()).await?;
        p = update(&p, &gradient, args.outer_lr / args.meta_batch as f64).await?;
        finite(&p).await?;
        let point = json!({"iteration":iteration+1,"query_loss":loss/args.meta_batch as f64,
            "gradient_sha256":gradient_sha256,"elapsed_seconds":start.elapsed().as_secs_f64()});
        if iteration == 0 || (iteration + 1) % 10 == 0 || iteration + 1 == args.iterations {
            println!("{point}");
        }
        trace.push(point);
    }
    let train_seconds = start.elapsed().as_secs_f64();
    let after = evaluate(model, &p, &validation, args).await?;
    let held_out = evaluate(model, &p, &test, args).await?;
    let parameters = report_parameters(&p).await?;
    let segment = session.finish(&p, Some(training_rng.0)).await?;
    Ok(
        json!({"status":"completed","task":format!("{:?}",args.task),"method":if args.first_order{"FOMAML"}else{"exact MAML"},
        "backend":"CPU","dtype":"F64","seed":args.seed,"iterations":session.end,"meta_batch":args.meta_batch,
        "segment":segment,"eval_episodes":args.eval_episodes,"initial_parameters":initial_parameters,
        "first_update_gradient_sum":first_gradient,"gradient_scope":"sum across meta-batch, update rate outer_lr/meta_batch",
        "inner_steps":args.inner_steps,"inner_lr":args.inner_lr,"outer_lr":args.outer_lr,"shots":args.shots,"queries":args.queries,
        "channels":if dataset.is_some(){Some(args.channels)}else{None},"parameter_count":p.iter().map(Tensor::numel).sum::<usize>(),
        "dataset_manifest_sha256":dataset.as_ref().map(|d|&d.manifest_sha256),
        "validation_initial":before,"validation_final":after,"test_final":held_out,
        "training_seconds":train_seconds,"adapt_and_query_gradient_seconds":adapt_seconds,"reverse_hessian_seconds":reverse_seconds,
        "trace":trace,"training_episodes":episodes,"validation_episodes":validation.iter().map(|e|&e.identity).collect::<Vec<_>>(),
        "test_episodes":test.iter().map(|e|&e.identity).collect::<Vec<_>>(),"parameters":parameters}),
    )
}
#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    if higher_order_verify::enabled()? {
        ensure!(
            matches!(args.task, Task::Verify),
            "CLUMSY_HIGHER_ORDER_VERIFY requires the verify task"
        );
        args.experiment.validate(false, &args.output)?;
        ensure!(
            args.output.is_none(),
            "reference verification writes under target/higher-order-verify"
        );
        let mut export = higher_order_verify::Export::new("maml")?;
        let cases = verify::external(&mut export).await?;
        return export.finish(cases);
    }
    ensure!(
        args.iterations > 0 && args.meta_batch > 0 && args.inner_steps > 0 && args.eval_episodes > 0,
        "counts must be positive"
    );
    ensure!(
        args.shots > 0 && args.queries > 0 && args.channels > 0 && args.channels <= 64,
        "invalid episode/model size"
    );
    ensure!(
        args.inner_lr.is_finite() && args.inner_lr > 0. && args.outer_lr.is_finite() && args.outer_lr > 0.,
        "learning rates must be finite and positive"
    );
    args.experiment
        .validate(!matches!(args.task, Task::Verify), &args.output)?;
    let producer = experiment::producer(&[
        ("examples/maml.rs", include_bytes!("maml.rs")),
        ("examples/maml/data.rs", include_bytes!("maml/data.rs")),
        ("examples/maml/verify.rs", include_bytes!("maml/verify.rs")),
        ("examples/common/experiment.rs", include_bytes!("common/experiment.rs")),
        ("package/Cargo.toml", include_bytes!("../Cargo.toml")),
        (
            "examples/common/decimal_codec.rs",
            include_bytes!("common/decimal_codec.rs"),
        ),
        ("workspace/Cargo.toml", include_bytes!("../../Cargo.toml")),
        ("Cargo.lock", include_bytes!("../../Cargo.lock")),
    ])?;
    let mut report = match args.task {
        Task::Verify => verify::run(&args.data).await?,
        _ => train(&args, &producer).await?,
    };
    report["schema"] = json!("maml-workload-v2");
    report["producer"] = producer;
    if let Some(path) = &args.output {
        experiment::publish(path, &serde_json::to_vec(&report)?)?;
    }
    let mut summary = report.clone();
    if let Some(object) = summary.as_object_mut() {
        for field in [
            "trace",
            "training_episodes",
            "validation_episodes",
            "test_episodes",
            "parameters",
        ] {
            object.remove(field);
        }
    }
    println!("{}", serde_json::to_string_pretty(&summary)?);
    println!("MAML_APPLICATION_OK CPU F64");
    Ok(())
}
