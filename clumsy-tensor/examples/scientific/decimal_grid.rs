//! Exact DECIMAL512 consumer of the shared grids and both ODE coefficient engines.
use super::*;
use clumsy_compute::BigInteger;
use clumsy_tensor::{
    DType,
    autograd::{
        TaylorSeries,
        grad_graph,
    },
};
use coefficients::{
    Field,
    PreparedField,
};
use execution::{
    Decimal,
    decimal_number,
    integer,
};
use ode::Cost;

pub(super) use experiment::decimal_codec::value;
fn parts(value: Decimal) -> Value {
    json!([value.coefficient().to_string(), value.scale()])
}
pub(super) fn close_decimal(
    actual: Decimal,
    expected: Decimal,
    tolerance: Decimal,
    strict_zero: bool,
    name: &str,
) -> Result<()> {
    if expected == Decimal::ZERO {
        ensure!(
            if strict_zero {
                actual == Decimal::ZERO
            } else {
                actual.abs() <= tolerance
            },
            "{name}: expected zero, got {actual:e}"
        );
    } else {
        ensure!(
            actual != Decimal::ZERO && (actual - expected).abs() <= tolerance * expected.abs(),
            "{name}: {actual:e} != {expected:e}"
        );
    }
    Ok(())
}
async fn observe(
    ctx: &Execution,
    tensor: &Tensor,
    expected: &Value,
    label: &str,
    name: &str,
    records: &mut Vec<Value>,
    tolerance: Decimal,
) -> Result<()> {
    ensure!(
        tensor.dtype() == DType::DECIMAL512 && tensor.device().same_device(&ctx.device.as_ref()),
        "{label} {name}: dtype/owner"
    );
    ensure!(
        tensor.layout().rank() == 0 && tensor.gradient_spec().is_none_or(|g| g.dtype() == DType::DECIMAL512),
        "{label} {name}: scalar/cotangent"
    );
    let actual = decimal_number(tensor).await?;
    let expected = value(expected)?;
    close_decimal(
        actual,
        expected,
        tolerance,
        !name.starts_with("endpoint_gradient_"),
        name,
    )?;
    records.push(json!({"case":label,"name":name,"actual":parts(actual),"expected":parts(expected)}));
    Ok(())
}
async fn grid(ctx: &Execution, raw: &[Tensor], mode: &str) -> Result<(Tensor, Tensor, TimeGrid)> {
    let a = raw[0].sqr().await?;
    let initial = raw[1].sqr().await?;
    let start = raw[2].sqr().await?.add(&a.div_scalar(integer(5)).await?).await?;
    let mut controls = Vec::new();
    let minimum = ctx.scalar(Decimal::from_parts(BigInteger::ONE, 2)).await?;
    for raw in &raw[3..if mode == "uniform" { 4 } else { 6 }] {
        controls.push(raw.sqr().await?.add(&minimum).await?);
    }
    let grid = match mode {
        "uniform" => TimeGrid::uniform(&start, &controls[0], 3).await?,
        "explicit" => TimeGrid::from_intervals(&start, &controls).await?,
        "normalized" => {
            let terminal = start
                .add(&raw[6].sqr().await?)
                .await?
                .add(&ctx.scalar(Decimal::from_parts(BigInteger::from(2), 1)).await?)
                .await?;
            TimeGrid::normalized(&start, &terminal, &controls).await?
        }
        _ => anyhow::bail!("unknown decimal grid mode"),
    };
    Ok((a, initial, grid))
}
async fn case(
    ctx: &Execution,
    case: &Value,
    engine: CoefficientEngine,
    records: &mut Vec<Value>,
    tolerance: Decimal,
) -> Result<(Value, Tensor, Tensor)> {
    let label = format!("{:?}/{}", engine, case["label"].as_str().unwrap());
    let mode = case["mode"].as_str().unwrap();
    let inputs = case["inputs"]
        .as_array()
        .unwrap()
        .iter()
        .map(value)
        .collect::<Result<Vec<_>>>()?;
    let raw = leaves(&ctx.scalars(&inputs).await?)?;
    let refs = raw.iter().collect::<Vec<_>>();
    for (tensor, expected) in raw.iter().zip(&inputs) {
        ensure!(
            parts(decimal_number(tensor).await?) == parts(*expected),
            "exact scalar construction changed"
        );
    }
    let (a, initial, grid) = grid(ctx, &raw, mode).await?;
    ensure!(grid.elapsed().is_err(), "decimal grid entered F64 observation path");
    let metadata = grid.decimal_record().await?;
    for name in ["points", "intervals", "elapsed", "weights"] {
        let actual = metadata[name].as_array().unwrap();
        let expected = case["grid"][name].as_array().unwrap();
        ensure!(actual.len() == expected.len(), "{label}: metadata count");
        for (actual, expected) in actual.iter().zip(expected) {
            close_decimal(value(actual)?, value(expected)?, tolerance, true, name)?;
        }
    }
    if !metadata["requested_terminal"].is_null() {
        close_decimal(
            value(&metadata["requested_terminal"])?,
            value(&case["grid"]["requested_terminal"])?,
            tolerance,
            true,
            "requested terminal",
        )?;
    }
    let mut cost = Cost::for_engine(engine);
    let prepared = PreparedField::new(Field::Timed(&a), &mut cost)?;
    let mut local = Vec::new();
    let states = ode::rollout_on_grid(
        &initial,
        &grid,
        3,
        3,
        async |t, y, n, cost| prepared.coefficients(t, y, n, cost).await,
        async |series, _| {
            local.push(series.coefficients().to_vec());
            Ok(())
        },
        &mut cost,
    )
    .await?;
    let loss = states.last().unwrap().sqr().await?;
    let gradients = grad_graph(&loss, &refs).await?;
    let seed = ctx.scalar(value(&case["seed"])?).await?.with_grad()?;
    let direction = seed.sqr().await?;
    let mut contraction = zeros(&loss).await?;
    for (i, gradient) in gradients.iter().enumerate() {
        contraction = contraction
            .add(&gradient.mul(&execution::mul_integer(&direction, i + 1).await?).await?)
            .await?;
    }
    let mut retained = refs.clone();
    retained.push(&seed);
    let hvp = grad(&contraction, &retained).await?;
    let early = case["early"].as_u64().unwrap() as usize;
    let late = case["late"].as_u64().unwrap() as usize;
    let mixed = grad_graph(&gradients[early], &[&raw[late]]).await?.remove(0);
    let third = grad(&mixed, &[&raw[0]]).await?.remove(0);
    let endpoint = grad(grid.terminal(), &refs).await?;
    macro_rules! check {
        ($tensor:expr,$name:expr) => {{
            let name = $name;
            observe(
                ctx,
                $tensor,
                &case["expected"][&name],
                &label,
                &name,
                records,
                tolerance,
            )
            .await?;
        }};
    }
    for (i, state) in states.iter().enumerate() {
        check!(state, format!("state_{i}"));
    }
    for (i, row) in local.iter().enumerate() {
        for (k, coefficient) in row.iter().enumerate() {
            check!(coefficient, format!("coefficient_{i}_{k}"));
        }
    }
    for (name, tensor) in [
        ("loss", &loss),
        ("mixed", &mixed),
        ("third", &third),
        ("seed_history", hvp.last().unwrap()),
    ] {
        check!(tensor, name.to_owned());
    }
    for i in 0..raw.len() {
        check!(&gradients[i], format!("gradient_{i}"));
        check!(&hvp[i], format!("hvp_{i}"));
        check!(&endpoint[i], format!("endpoint_gradient_{i}"));
    }
    if mode == "explicit" {
        let future = grad(&states[1], &[&raw[4], &raw[5]]).await?;
        check!(&future[0], "future_interval_1".to_owned());
        check!(&future[1], "future_interval_2".to_owned());
    }
    let recurrence = matches!(engine, CoefficientEngine::Recurrence);
    ensure!(
        (
            cost.rhs,
            cost.jvp,
            cost.parameter_series,
            cost.work.coefficient_steps,
            cost.work.product_terms
        ) == if recurrence { (0, 0, 1, 9, 24) } else { (9, 9, 0, 0, 0) },
        "{label}: coefficient work changed"
    );
    Ok((
        json!({"case":label,"grid":metadata,"work":cost.report()}),
        loss,
        gradients[0].clone(),
    ))
}
async fn degree_and_zero(
    ctx: &Execution,
    fixture: &Value,
    engine: CoefficientEngine,
    records: &mut Vec<Value>,
    tolerance: Decimal,
) -> Result<()> {
    let a = ctx.scalar(Decimal::ONE).await?.with_grad()?;
    let y = ctx.scalar(Decimal::ONE).await?.with_grad()?;
    let t = ctx.scalar(Decimal::ONE).await?.with_grad()?;
    let mut cost = Cost::for_engine(engine);
    let prepared = PreparedField::new(Field::Timed(&a), &mut cost)?;
    let series = prepared.coefficients(&t, &y, 3, &mut cost).await?;
    let coefficient = &series.coefficients()[3];
    let gradients = grad_graph(coefficient, &[&a, &t]).await?;
    let mixed = grad(&gradients[0], &[&t]).await?.remove(0);
    let label = format!("{engine:?}/unit");
    for (name, tensor) in [
        ("coefficient_3", coefficient),
        ("gradient_a", &gradients[0]),
        ("gradient_t", &gradients[1]),
        ("mixed_a_t", &mixed),
    ] {
        observe(ctx, tensor, &fixture["unit"][name], &label, name, records, tolerance).await?;
    }
    let raw_time = ctx.scalar(Decimal::ZERO).await?.with_grad()?;
    let time = execution::mul_integer(&raw_time, 1).await?;
    let series = prepared.coefficients(&time, &y, 3, &mut cost).await?;
    let first = &series.coefficients()[1];
    let third = &series.coefficients()[3];
    let first_history = grad(first, &[&raw_time]).await?.remove(0);
    let third_history = grad(third, &[&raw_time]).await?.remove(0);
    for (name, tensor) in [
        ("zero_coefficient_1", first),
        ("zero_time_history", &first_history),
        ("zero_coefficient_3", third),
        ("zero_third_time_history", &third_history),
    ] {
        observe(ctx, tensor, &fixture["unit"][name], &label, name, records, tolerance).await?;
    }
    let vector = ctx.tensor(&[Decimal::ONE, -integer(2)], &[2]).await?;
    let series = prepared.coefficients(&t, &vector, 3, &mut cost).await?;
    let loss = series.coefficients()[3].sqr().await?.sum(.., false).await?;
    let derivatives = grad_graph(&loss, &[&a, &t]).await?;
    let mixed = grad(&derivatives[0], &[&t]).await?.remove(0);
    for (name, tensor) in [
        ("vector_loss", &loss),
        ("vector_gradient_a", &derivatives[0]),
        ("vector_gradient_t", &derivatives[1]),
        ("vector_mixed_a_t", &mixed),
    ] {
        observe(ctx, tensor, &fixture["unit"][name], &label, name, records, tolerance).await?;
    }
    Ok(())
}
async fn boundaries(ctx: &Execution, fixture: &Value) -> Result<Value> {
    let constructors = fixture["constructors"]
        .as_array()
        .unwrap()
        .iter()
        .map(value)
        .collect::<Result<Vec<_>>>()?;
    let scalars = ctx.scalars(&constructors).await?;
    let array = ctx.tensor(&constructors, &[constructors.len()]).await?;
    ensure!(
        array.dtype() == DType::DECIMAL512
            && array.device().same_device(&ctx.device.as_ref())
            && array.layout().dims().eq([constructors.len()]),
        "array constructor metadata"
    );
    for (actual, expected) in execution::decimal_values(&array).await?.into_iter().zip(&constructors) {
        ensure!(parts(actual) == parts(*expected), "exact array construction changed");
    }
    for (tensor, expected) in scalars.iter().zip(&constructors) {
        ensure!(
            tensor.layout().rank() == 0 && tensor.device().same_device(&ctx.device.as_ref()),
            "scalar constructor metadata"
        );
        ensure!(
            parts(decimal_number(tensor).await?) == parts(*expected),
            "exact scalar scale/coefficient changed"
        );
    }
    let zero = ctx.scalar(Decimal::ZERO).await?;
    let one = ctx.scalar(Decimal::ONE).await?;
    let mut rejected = 0;
    let invalid = [
        vec![zero.clone()],
        vec![ctx.scalar(Decimal::NEG_ONE).await?],
        vec![ctx.tensor(&[Decimal::ONE], &[1]).await?],
        vec![ctx.scalar(1f64).await?],
        vec![one.clone(); 65],
    ];
    for intervals in invalid {
        let called = std::cell::Cell::new(false);
        let result = match TimeGrid::from_intervals(&zero, &intervals).await {
            Ok(grid) => {
                ode::rollout_on_grid(
                    &one,
                    &grid,
                    3,
                    3,
                    async |_, y, _, _| {
                        called.set(true);
                        TaylorSeries::constant(y.clone())
                    },
                    async |_, _| {
                        called.set(true);
                        Ok(())
                    },
                    &mut Cost::default(),
                )
                .await
            }
            Err(error) => Err(error),
        };
        ensure!(
            result.is_err() && !called.get(),
            "invalid decimal grid reached callback"
        );
        rejected += 1;
    }
    let huge = ctx.scalar(Decimal::from_parts(BigInteger::MAX, i32::MIN)).await?;
    let negative_huge = ctx
        .scalar(Decimal::from_parts(-BigInteger::<15>::MAX, i32::MIN))
        .await?;
    let tiny = ctx.scalar(Decimal::from_parts(BigInteger::ONE, i32::MAX)).await?;
    for (start, terminal, weights) in [
        (&one, &zero, vec![one.clone()]),
        (&zero, &one, vec![]),
        (&zero, &one, vec![zero.clone()]),
        (&zero, &one, vec![one.clone(); 65]),
        (&zero, &one, vec![huge.clone(), huge.clone()]),
        (&negative_huge, &huge, vec![one.clone()]),
        (&zero, &one, vec![tiny, ctx.scalar(integer(10)).await?]),
    ] {
        ensure!(
            TimeGrid::normalized(start, terminal, &weights).await.is_err(),
            "invalid normalized decimal grid accepted"
        );
        rejected += 1;
    }
    ensure!(
        TimeGrid::uniform(&zero, &huge, 2).await.is_err(),
        "unrepresentable uniform grid accepted"
    );
    rejected += 1;
    ensure!(
        TimeGrid::from_intervals(&huge, std::slice::from_ref(&huge))
            .await
            .is_err(),
        "unrepresentable prefix accepted"
    );
    rejected += 1;
    if let Ok(bad) = one.with_grad_dtype(DType::F64) {
        ensure!(
            TimeGrid::from_intervals(&zero, &[bad]).await.is_err(),
            "mismatched cotangent accepted"
        );
    }
    rejected += 1;
    if !matches!(ctx.device, Device::Cpu) {
        let foreign = Tensor::from_slice_on(&[Decimal::ONE], &[], &Device::Cpu).await?;
        ensure!(
            TimeGrid::from_intervals(&zero, std::slice::from_ref(&foreign))
                .await
                .is_err(),
            "foreign owner accepted"
        );
        rejected += 1;
        let foreign_grid = TimeGrid::uniform(&foreign, &foreign, 1).await?;
        let called = std::cell::Cell::new(false);
        let result = ode::rollout_on_grid(
            &one,
            &foreign_grid,
            3,
            3,
            async |_, y, _, _| {
                called.set(true);
                TaylorSeries::constant(y.clone())
            },
            async |_, _| {
                called.set(true);
                Ok(())
            },
            &mut Cost::default(),
        )
        .await;
        ensure!(
            result.is_err() && !called.get(),
            "foreign grid reached coefficient callback"
        );
        rejected += 1;
    }
    let active = TimeGrid::uniform(&zero, &one, 1).await?;
    let wrong_dtype = ctx.scalar(1f64).await?;
    for (state, order, prefix) in [(&one, 0, 0), (&one, 2, 1), (&one, 9, 9), (&wrong_dtype, 3, 3)] {
        let called = std::cell::Cell::new(false);
        let result = ode::rollout_on_grid(
            state,
            &active,
            order,
            prefix,
            async |_, y, _, _| {
                called.set(true);
                TaylorSeries::constant(y.clone())
            },
            async |_, _| {
                called.set(true);
                Ok(())
            },
            &mut Cost::default(),
        )
        .await;
        ensure!(
            result.is_err() && !called.get(),
            "invalid rollout metadata reached callback"
        );
        rejected += 1;
    }
    let unused = ctx.tensor(&[1f32], &[1]).await?;
    let raw_initial = one.with_grad()?;
    let initial = raw_initial.sqr().await?;
    for grid in [
        TimeGrid::uniform(&unused, &unused, 0).await?,
        TimeGrid::from_intervals(&unused, &[]).await?,
    ] {
        ensure!(
            grid.time(0).id() == unused.id() && grid.elapsed()?.is_empty(),
            "empty grid touched unused controls"
        );
        let states = ode::rollout_on_grid(
            &initial,
            &grid,
            0,
            0,
            async |_, _, _, _| anyhow::bail!("empty coefficient callback"),
            async |_, _| anyhow::bail!("empty observer"),
            &mut Cost::default(),
        )
        .await?;
        ensure!(
            states.len() == 1 && states[0].id() == initial.id(),
            "empty rollout identity changed"
        );
        ensure!(
            decimal_number(&grad(&states[0], &[&raw_initial]).await?[0]).await? == integer(2),
            "empty rollout lost initial producer"
        );
    }
    // These values cannot travel through F64; both are valid decimal grids.
    for exponent in [-1000, 1000] {
        let step = ctx.scalar(Decimal::from_parts(BigInteger::ONE, exponent)).await?;
        let grid = TimeGrid::uniform(&zero, &step, 2).await?;
        ensure!(
            decimal_number(grid.terminal()).await? == Decimal::from_parts(BigInteger::from(2), exponent),
            "extreme decimal clock"
        );
        ensure!(grid.elapsed().is_err(), "decimal elapsed times converted to F64");
    }
    let start = ctx.scalar(Decimal::from_parts(BigInteger::ONE, -143)).await?;
    let step = ctx.scalar(Decimal::from_parts(BigInteger::from(4), 1)).await?;
    let uniform = TimeGrid::uniform(&start, &step, 2).await?;
    let prefix = TimeGrid::from_intervals(&start, &[step.clone(), step]).await?;
    let base = decimal_number(&start).await?;
    ensure!(
        decimal_number(uniform.terminal()).await? == base + Decimal::ONE
            && decimal_number(prefix.terminal()).await? == base,
        "uniform/prefix rounding sequence changed"
    );
    let normalized = TimeGrid::normalized(&zero, &one, &vec![one.clone(); 3]).await?;
    ensure!(
        decimal_number(normalized.terminal()).await? == Decimal::ONE - Decimal::from_parts(BigInteger::ONE, 144),
        "normalized endpoint was corrected"
    );
    Ok(
        json!({"exact_constructor_pairs":fixture["constructors"],"invalid_controls_rejected":rejected,
        "zero_step_identity_and_no_callbacks":"passed","extreme_decimal_clocks":"passed",
        "uniform_rounding":uniform.decimal_record().await?,"prefix_rounding":prefix.decimal_record().await?,
        "normalized_rounding":normalized.decimal_record().await?}),
    )
}
async fn f64_sequence(ctx: &Execution) -> Result<Value> {
    if !matches!(ctx.device, Device::Cpu) {
        return Ok(json!({"scope":"qualified in the CPU run"}));
    }
    let a = ctx.scalar(1f64).await?;
    let t = ctx.scalar(1f64).await?;
    let y = ctx.scalar(3.5f64).await?;
    let expected = (7f64 * (1f64 / 3f64)).to_bits();
    ensure!(expected != (7f64 / 3f64).to_bits(), "F64 degree witness is vacuous");
    for engine in [CoefficientEngine::GraphJvp, CoefficientEngine::Recurrence] {
        let mut cost = Cost::for_engine(engine);
        let prepared = PreparedField::new(Field::Timed(&a), &mut cost)?;
        let series = prepared.coefficients(&t, &y, 3, &mut cost).await?;
        ensure!(
            number(&series.coefficients()[3]).await?.to_bits() == expected,
            "F64 reciprocal multiplication changed"
        );
    }
    let start = ctx.scalar(1e16f64).await?;
    let step = ctx.scalar(1f64).await?;
    let uniform = TimeGrid::uniform(&start, &step, 2).await?;
    let prefix = TimeGrid::from_intervals(&start, &[step.clone(), step]).await?;
    ensure!(
        number(uniform.terminal()).await? == 1e16f64 + 2. && number(prefix.terminal()).await? == 1e16f64,
        "F64 clock sequence changed"
    );
    Ok(
        json!({"scope":"CPU","degree_three_bits":expected,"uniform_endpoint":number(uniform.terminal()).await?,"prefix_endpoint":number(prefix.terminal()).await?}),
    )
}
pub(super) fn images(ctx: &Execution) -> Result<Vec<Value>> {
    image_families(ctx, false)
}
pub(super) fn images_with_nn(ctx: &Execution) -> Result<Vec<Value>> {
    image_families(ctx, true)
}
fn image_families(ctx: &Execution, nn: bool) -> Result<Vec<Value>> {
    #[allow(unused_mut)]
    let mut images = Vec::new();
    #[cfg(any(feature = "cuda", feature = "hip"))]
    {
        use sha2::{
            Digest,
            Sha256,
        };
        let hash = |bytes: &[u8]| {
            Sha256::digest(bytes)
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>()
        };
        let mut modules = vec![
            ("unary", &clumsy_kernels::UNARY),
            ("binary", &clumsy_kernels::BINARY),
            ("data", &clumsy_kernels::DATA),
            ("reduce", &clumsy_kernels::REDUCE),
        ];
        if nn {
            modules.push(("nn", &clumsy_kernels::NN));
        }
        for (family, module) in modules {
            match &ctx.device {
                #[cfg(feature = "cuda")]
                Device::Cuda(owner) => owner.inspect_image(module, |source, bytes| {
                    images.push(json!({"family":family,"source":format!("{source:?}"),"sha256":hash(bytes)}))
                })?,
                #[cfg(feature = "hip")]
                Device::Hip(owner) => owner.inspect_image(module, |bytes| {
                    images.push(json!({"family":family,"source":"Hip","sha256":hash(bytes)}))
                })?,
                _ => {}
            }
        }
    }
    let _ = (ctx, nn);
    Ok(images)
}
pub(super) async fn verify(ctx: &Execution) -> Result<Value> {
    let fixture: Value = serde_json::from_str(include_str!("../../tests/fixtures/decimal_time_grid_512.json"))?;
    let tolerance = value(&fixture["ordinary_relative_tolerance"])?;
    let tail_tolerance = value(&fixture["tail_relative_tolerance"])?;
    let mut records = Vec::new();
    let mut cases = Vec::new();
    let images = images(ctx)?;
    let boundaries = boundaries(ctx, &fixture).await?;
    let f64_sequence = f64_sequence(ctx).await?;
    for engine in [CoefficientEngine::GraphJvp, CoefficientEngine::Recurrence] {
        degree_and_zero(ctx, &fixture, engine, &mut records, tolerance).await?;
        for (pair, delta) in fixture["cases"]
            .as_array()
            .unwrap()
            .as_chunks::<2>()
            .0
            .iter()
            .zip(fixture["tail_differences"].as_array().unwrap())
        {
            let (plain, plain_loss, plain_gradient) = case(ctx, &pair[0], engine, &mut records, tolerance).await?;
            cases.push(plain);
            let (tail, tail_loss, tail_gradient) = case(ctx, &pair[1], engine, &mut records, tolerance).await?;
            cases.push(tail);
            let label = format!("{engine:?}/{}-tail-difference", delta["mode"].as_str().unwrap());
            for (name, actual) in [
                ("loss", tail_loss.sub(&plain_loss).await?),
                ("gradient_0", tail_gradient.sub(&plain_gradient).await?),
            ] {
                observe(ctx, &actual, &delta[name], &label, name, &mut records, tail_tolerance).await?;
            }
            println!(
                "DECIMAL_TIME_GRID_CASES_OK {engine:?} {}",
                delta["mode"].as_str().unwrap()
            );
        }
    }
    Ok(
        json!({"status":"verified","reference_order":3,"reference_steps":3,"precision":144,
        "oracle":fixture["oracle"],"ordinary_relative_tolerance":fixture["ordinary_relative_tolerance"],
        "tail_relative_tolerance":fixture["tail_relative_tolerance"],"images":images,"boundaries":boundaries,
        "f64_sequence":f64_sequence,"cases":cases,"records":records}),
    )
}
