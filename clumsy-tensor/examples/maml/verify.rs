//! Numerical references for the whole adapted objective, independent of AD recipes.
use super::*;

async fn quadratic(p: &[Tensor], h: [[f64; 2]; 2], b: [f64; 2]) -> Result<Tensor> {
    p[0].sqr()
        .await?
        .mul_scalar(0.5 * h[0][0])
        .await?
        .add(&p[0].mul(&p[1]).await?.mul_scalar(h[0][1]).await?)
        .await?
        .add(&p[1].sqr().await?.mul_scalar(0.5 * h[1][1]).await?)
        .await?
        .add(&p[0].mul_scalar(b[0]).await?)
        .await?
        .add(&p[1].mul_scalar(b[1]).await?)
        .await
}
const H: [[[f64; 2]; 2]; 2] = [[[2., 1.], [1., 3.]], [[4., -0.5], [-0.5, 1.]]];
const B: [[f64; 2]; 2] = [[-0.4, 0.7], [0.2, -0.3]];
const HQ: [[f64; 2]; 2] = [[1.5, 0.2], [0.2, 0.7]];
const BQ: [f64; 2] = [-0.3, 0.4];
fn matrix_vector(h: [[f64; 2]; 2], p: [f64; 2]) -> [f64; 2] {
    [h[0][0] * p[0] + h[0][1] * p[1], h[1][0] * p[0] + h[1][1] * p[1]]
}
fn reference(mut p: [f64; 2], steps: usize) -> (f64, [f64; 2]) {
    for k in 0..steps {
        let g = matrix_vector(H[k % 2], p);
        p = [p[0] - 0.1 * (g[0] + B[k % 2][0]), p[1] - 0.1 * (g[1] + B[k % 2][1])];
    }
    let hp = matrix_vector(HQ, p);
    let loss = 0.5 * (p[0] * hp[0] + p[1] * hp[1]) + BQ[0] * p[0] + BQ[1] * p[1];
    let mut q = [hp[0] + BQ[0], hp[1] + BQ[1]];
    for k in (0..steps).rev() {
        let hq = matrix_vector(H[k % 2], q);
        q = [q[0] - 0.1 * hq[0], q[1] - 0.1 * hq[1]];
    }
    (loss, q)
}
fn close(actual: f64, expected: f64, tolerance: f64) -> Result<()> {
    ensure!(
        actual.is_finite() && expected.is_finite() && (actual - expected).abs() <= tolerance * expected.abs().max(1.),
        "reference mismatch: {actual} != {expected}, tolerance {tolerance}"
    );
    Ok(())
}
fn direction(parameters: &[Tensor], seed: u64) -> Result<Parameters> {
    let mut rng = Random(seed);
    parameters
        .iter()
        .map(|p| {
            Tensor::from_slice(
                &(0..p.numel()).map(|_| (2. * rng.unit() - 1.) * 0.1).collect::<Vec<_>>(),
                &p.layout().dims().collect::<Vec<_>>(),
            )
        })
        .collect()
}
async fn finite_difference<F, G>(
    name: &str,
    p: &[Tensor],
    steps: usize,
    rate: f64,
    support: &F,
    query: &G,
) -> Result<Value>
where
    F: AsyncFn(&[Tensor], usize) -> Result<Tensor>,
    G: AsyncFn(&[Tensor]) -> Result<Tensor>,
{
    let started = Instant::now();
    let result = meta_gradient(p, steps, rate, support, query, true).await?;
    let d = direction(p, 97)?;
    let exact = dot(&result.gradient, &d).await?;
    let mut checks = Vec::new();
    for epsilon in [1e-3, 1e-4] {
        let plus = objective(&shifted(p, &d, epsilon).await?, steps, rate, support, query).await?;
        let minus = objective(&shifted(p, &d, -epsilon).await?, steps, rate, support, query).await?;
        let numeric = (plus - minus) / (2. * epsilon);
        close(exact, numeric, 2e-6)?;
        checks.push(json!({"epsilon":epsilon,"finite_difference":numeric,"absolute_error":(exact-numeric).abs()}));
    }
    let correction = update(&result.gradient, &result.first_order, 1.).await?;
    let gap = dot(&correction, &correction).await?.sqrt();
    ensure!(gap > 1e-8, "{name}: exact/FOMAML discriminator is vacuous");
    let record = json!({"case":name,"steps":steps,"directional_meta_gradient":exact,"finite_differences":checks,
        "exact_vs_fomaml_l2":gap,"seconds":started.elapsed().as_secs_f64(),
        "adapt_and_query_gradient_seconds":result.adapt_seconds,"reverse_hessian_seconds":result.reverse_seconds});
    println!("{record}");
    Ok(record)
}
async fn scalar_and_quadratic() -> Result<Value> {
    let p = vec![Tensor::from_slice(&[0.3f64], &[])?];
    let support = async |p: &[Tensor], _| p[0].sub_scalar(2f64).await?.sqr().await?.mul_scalar(0.5f64).await;
    let query = async |p: &[Tensor]| p[0].add_scalar(1f64).await?.sqr().await?.mul_scalar(0.5f64).await;
    let scalar = meta_gradient(&p, 1, 0.2, &support, &query, true).await?;
    close(number(&scalar.gradient[0]).await?, 1.312, 1e-12)?;
    close(number(&scalar.first_order[0]).await?, 1.64, 1e-12)?;
    let mut cases = Vec::new();
    for steps in [1, 2, 3, 5] {
        let p = vec![
            Tensor::from_slice(&[0.3f64], &[])?,
            Tensor::from_slice(&[-0.2f64], &[])?,
        ];
        let support = async |p: &[Tensor], k| quadratic(p, H[k % 2], B[k % 2]).await;
        let query = async |p: &[Tensor]| quadratic(p, HQ, BQ).await;
        let result = meta_gradient(&p, steps, 0.1, &support, &query, true).await?;
        let (expected_loss, expected) = reference([0.3, -0.2], steps);
        close(result.loss, expected_loss, 1e-12)?;
        for (actual, expected) in result.gradient.iter().zip(expected) {
            close(number(actual).await?, expected, 1e-12)?;
        }
        // Different Hessians do not commute. This catches reverse-order mistakes
        // that a scalar or repeated-constant-Hessian example would miss.
        for coordinate in 0..2 {
            let mut plus = [0.3, -0.2];
            let mut minus = plus;
            plus[coordinate] += 1e-5;
            minus[coordinate] -= 1e-5;
            close(
                expected[coordinate],
                (reference(plus, steps).0 - reference(minus, steps).0) / 2e-5,
                1e-9,
            )?;
        }
        if steps == 1 {
            let original = leaves(&p)?;
            let g = grad_graph(&support(&original, 0).await?, &original.iter().collect::<Vec<_>>()).await?;
            let mut fast = Vec::new();
            for (p, g) in original.iter().zip(g) {
                fast.push(p.sub(&g.mul_scalar(0.1f64).await?).await?);
            }
            let direct = grad(&query(&fast).await?, &original.iter().collect::<Vec<_>>()).await?;
            for (actual, expected) in direct.iter().zip(expected) {
                close(number(actual).await?, expected, 1e-12)?;
            }
        }
        cases.push(json!({"steps":steps,"loss":expected_loss,"meta_gradient":expected}));
    }
    Ok(
        json!({"scalar_exact":1.312,"scalar_fomaml":1.64,"noncommuting_quadratics":cases,"direct_one_step_graph":"passed"}),
    )
}
pub async fn run(path: &std::path::Path) -> Result<Value> {
    let start = Instant::now();
    let references = scalar_and_quadratic().await?;
    println!("Scalar and noncommuting quadratic references passed");
    let model = Model::Sinusoid { width: 8 };
    let p = model.parameters(&mut Random(19))?;
    let episode = sinusoid(&mut Random(23), 10, 15).await?;
    let support = async |p: &[Tensor], _| model.loss(p, &episode.support_x, &episode.support_y).await;
    let query = async |p: &[Tensor]| model.loss(p, &episode.query_x, &episode.query_y).await;
    let mut numeric = Vec::new();
    for steps in [1, 3, 5] {
        numeric.push(finite_difference("sinusoid", &p, steps, 0.01, &support, &query).await?);
    }
    let data = data::Omniglot::load(path)?;
    let contracts = data.check_contracts()?;
    let model = Model::Conv { channels: 2 };
    let p = model.parameters(&mut Random(29))?;
    let mut original = Vec::new();
    for p in &p {
        original.push(values(p).await?);
    }
    for shots in [1, 5] {
        let episode = data.episode("train", shots, 2, &mut Random(31))?;
        let support = async |p: &[Tensor], _| model.loss(p, &episode.support_x, &episode.support_y).await;
        let query = async |p: &[Tensor]| model.loss(p, &episode.query_x, &episode.query_y).await;
        numeric.push(finite_difference(&format!("omniglot-conv-{shots}-shot"), &p, 2, 0.1, &support, &query).await?);
        let mut actual = Vec::new();
        for p in &p {
            actual.push(values(p).await?);
        }
        ensure!(actual == original, "adaptation mutated initialization");
    }
    Ok(
        json!({"status":"verified","backend":"CPU","dtype":"F64","references":references,"numerical_checks":numeric,
        "dataset":contracts,"elapsed_seconds":start.elapsed().as_secs_f64()}),
    )
}

async fn export_case<F, G>(
    out: &mut higher_order_verify::Export,
    id: &str,
    p: &[Tensor],
    steps: usize,
    rate: f64,
    support: &F,
    query: &G,
) -> Result<Value>
where
    F: AsyncFn(&[Tensor], usize) -> Result<Tensor>,
    G: AsyncFn(&[Tensor]) -> Result<Tensor>,
{
    // Use the real adaptation and reverse-step implementation, not an exporter copy.
    let (adapted, saved) = adapt(p, steps, rate, support, true).await?;
    let result = meta_gradient(p, steps, rate, support, query, true).await?;
    let mut trace = Vec::new();
    for (k, step) in saved.iter().enumerate() {
        let prefix = format!("{id}-step-{k}");
        trace.push(
            json!({"parameters":out.tensors(&format!("{prefix}-p"),&step.parameters).await?,
            "gradient":out.tensors(&format!("{prefix}-g"),&step.gradient).await?,
            "support_loss":out.tensor(&format!("{prefix}-loss"),&support(&step.parameters,k).await?).await?}),
        );
    }
    let outer = update(p, &result.gradient, 0.01).await?;
    Ok(
        json!({"id":id,"kind":"maml","steps":steps,"inner_rate":rate,"outer_rate":0.01,
        "initial":out.tensors(&format!("{id}-initial"),p).await?,"trace":trace,
        "adapted":out.tensors(&format!("{id}-adapted"),&adapted).await?,
        "query_loss":out.array(&format!("{id}-query-loss"),&[result.loss],&[])?,
        "meta_gradient":out.tensors(&format!("{id}-meta-gradient"),&result.gradient).await?,
        "first_order":out.tensors(&format!("{id}-first-order"),&result.first_order).await?,
        "outer":out.tensors(&format!("{id}-outer"),&outer).await?}),
    )
}
pub(super) async fn external(out: &mut higher_order_verify::Export) -> Result<Value> {
    let mut cases = Vec::new();
    let p = vec![
        Tensor::from_slice(&[0.3f64], &[])?,
        Tensor::from_slice(&[-0.2f64], &[])?,
    ];
    let support = async |p: &[Tensor], k| quadratic(p, H[k % 2], B[k % 2]).await;
    let query = async |p: &[Tensor]| quadratic(p, HQ, BQ).await;
    for steps in [1, 3] {
        let id = format!("quadratic-{steps}");
        let mut case = export_case(out, &id, &p, steps, 0.1, &support, &query).await?;
        case["model"] = json!("quadratic");
        case["support_h"] = json!(out.array(
            &format!("{id}-support-h"),
            &H.into_iter().flatten().flatten().collect::<Vec<_>>(),
            &[2, 2, 2]
        )?);
        case["support_b"] = json!(out.array(&format!("{id}-support-b"), &B.concat(), &[2, 2])?);
        case["query_h"] = json!(out.array(&format!("{id}-query-h"), &HQ.concat(), &[2, 2])?);
        case["query_b"] = json!(out.array(&format!("{id}-query-b"), &BQ, &[2])?);
        cases.push(case);
    }
    let model = Model::Sinusoid { width: 4 };
    let p = model.parameters(&mut Random(19))?;
    let episode = sinusoid(&mut Random(23), 4, 5).await?;
    let support = async |p: &[Tensor], _| model.loss(p, &episode.support_x, &episode.support_y).await;
    let query = async |p: &[Tensor]| model.loss(p, &episode.query_x, &episode.query_y).await;
    for steps in [1, 3] {
        let id = format!("sinusoid-{steps}");
        let mut case = export_case(out, &id, &p, steps, 0.01, &support, &query).await?;
        case["model"] = json!("sinusoid");
        for (name, value) in [
            ("support_x", &episode.support_x),
            ("support_y", &episode.support_y),
            ("query_x", &episode.query_x),
            ("query_y", &episode.query_y),
        ] {
            case[name] = json!(out.tensor(&format!("{id}-{name}"), value).await?);
        }
        let (adapted, _) = adapt(&p, steps, 0.01, &support, false).await?;
        case["prediction"] = json!(
            out.tensor(
                &format!("{id}-prediction"),
                &model.predict(&adapted, &episode.query_x).await?
            )
            .await?
        );
        cases.push(case);
    }
    Ok(json!(cases))
}
