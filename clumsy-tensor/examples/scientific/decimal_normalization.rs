//! Exact normalization, physical jets and detached diagnostics on the shared owners.
use super::*;
use clumsy_compute::BigInteger;
use clumsy_tensor::{
    DType,
    autograd::grad_graph,
};
use decimal_grid::{
    close_decimal,
    value,
};
use diagnostics::{
    decimal_gradient_l2,
    decimal_parts,
    decimal_record,
};
use execution::{
    Decimal,
    decimal_values,
    integer,
};

fn parse(values: &Value) -> Result<Vec<Decimal>> {
    values.as_array().context("decimal array")?.iter().map(value).collect()
}
fn observe_value(
    actual: Decimal,
    expected: &Value,
    label: &str,
    name: &str,
    records: &mut Vec<Value>,
    tolerance: Decimal,
) -> Result<()> {
    let reference = value(expected)?;
    close_decimal(actual, reference, tolerance, true, name)?;
    let parts = decimal_parts(actual);
    let roundtrip: Value = serde_json::from_str(&serde_json::to_string(&parts)?)?;
    ensure!(
        decimal_parts(value(&roundtrip)?) == parts,
        "decimal JSON changed coefficient or scale"
    );
    records.push(json!({"case":label,"name":name,"actual":parts,"expected":expected}));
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
        tensor.gradient_spec().is_none_or(|g| g.dtype() == DType::DECIMAL512),
        "{label} {name}: cotangent dtype"
    );
    let actual = decimal_values(tensor).await?;
    let expected = expected.as_array().context("reference tensor")?;
    ensure!(actual.len() == expected.len(), "{label} {name}: reference size");
    for (i, (actual, expected)) in actual.into_iter().zip(expected).enumerate() {
        observe_value(actual, expected, label, &format!("{name}_{i}"), records, tolerance)?;
    }
    Ok(())
}
fn coordinates(tensor: &Tensor, strided: bool) -> Result<Tensor> {
    if strided {
        tensor.narrow(0, 1, 3)?.permute(&[1, 0])
    } else {
        Ok(tensor.clone())
    }
}
async fn case(
    ctx: &Execution,
    case: &Value,
    strided: bool,
    records: &mut Vec<Value>,
    tolerance: Decimal,
) -> Result<(Value, [Tensor; 3])> {
    let label = format!(
        "{}/{}",
        if strided { "offset-transposed" } else { "contiguous" },
        case["label"].as_str().unwrap()
    );
    let raw = parse(&case["raw"])?;
    let norm = physics::Normalize::<Decimal> {
        center: parse(&case["center"])?.try_into().unwrap(),
        scale: parse(&case["scale"])?.try_into().unwrap(),
    };
    let metadata = norm.report();
    ensure!(
        metadata["center_txy"] == case["center"] && metadata["scale_txy"] == case["scale"],
        "normalization report lost exact constants"
    );
    let storage = if strided {
        vec![integer(11), integer(13), raw[0], raw[3], raw[1], raw[4], raw[2], raw[5]]
    } else {
        raw[..6].to_vec()
    };
    let raw_coordinates = ctx
        .tensor(&storage, if strided { &[4, 2] } else { &[2, 3] })
        .await?
        .with_grad()?;
    let raw_amplitude = ctx.scalar(raw[6]).await?.with_grad()?;
    let raw_viscosity = ctx.scalar(raw[7]).await?.with_grad()?;
    let x = coordinates(&raw_coordinates.sqr().await?, strided)?;
    let amplitude = raw_amplitude.sqr().await?;
    let viscosity = raw_viscosity
        .sqr()
        .await?
        .add(&ctx.scalar(Decimal::from_parts(BigInteger::ONE, 2)).await?)
        .await?;
    let normalized = norm.apply(&x).await?;
    let jet = physics::jets(&x, async |x| {
        let normalized = norm.apply(x).await?;
        amplitude.mul(&normalized.sqr().await?.mul(&normalized).await?).await
    })
    .await?;
    let residual = physics::residual(&jet, &viscosity).await?;
    let loss = physics::residual_loss(&residual).await?;
    let gradients = grad_graph(&loss, &[&raw_coordinates, &raw_amplitude, &raw_viscosity]).await?;
    // Inspect live produced gradients, then differentiate those original handles again.
    let norm_value = decimal_gradient_l2(&gradients).await?;
    let mut gradient_records = Vec::new();
    for tensor in &gradients {
        gradient_records.push(decimal_record(tensor).await?);
    }
    let later = grad(&gradients[2], &[&raw_amplitude, &raw_viscosity]).await?;
    let probe = jet
        .dxx
        .sum(.., false)
        .await?
        .add(&jet.dyy.sum(.., false).await?)
        .await?;
    let probe_gradients = grad_graph(&probe, &[&raw_coordinates, &raw_amplitude]).await?;
    let mixed = grad_graph(&probe_gradients[1], &[&raw_coordinates]).await?.remove(0);
    let third = grad(&mixed.sum(.., false).await?, &[&raw_amplitude]).await?.remove(0);
    let expected = &case["expected"];
    for (name, tensor) in [
        ("normalized", &normalized),
        ("value", &jet.value),
        ("dt", &jet.dt),
        ("dx", &jet.dx),
        ("dy", &jet.dy),
        ("dxx", &jet.dxx),
        ("dyy", &jet.dyy),
        ("residual", &residual),
        ("loss", &loss),
        ("jet_probe", &probe),
        ("gradient_amplitude", &gradients[1]),
        ("gradient_viscosity", &gradients[2]),
        ("later_viscosity_amplitude", &later[0]),
        ("later_viscosity_viscosity", &later[1]),
        ("jet_gradient_amplitude", &probe_gradients[1]),
        ("jet_third", &third),
    ] {
        observe(ctx, tensor, &expected[name], &label, name, records, tolerance).await?;
    }
    for (name, tensor) in [
        ("gradient_coordinates", &gradients[0]),
        ("jet_gradient_coordinates", &probe_gradients[0]),
        ("jet_mixed_coordinates", &mixed),
    ] {
        observe(
            ctx,
            &coordinates(tensor, strided)?,
            &expected[name],
            &label,
            name,
            records,
            tolerance,
        )
        .await?;
        if strided {
            observe(
                ctx,
                &tensor.narrow(0, 0, 1)?,
                &json!([["0", 0], ["0", 0]]),
                &label,
                &format!("{name}_padding"),
                records,
                tolerance,
            )
            .await?;
        }
    }
    observe_value(
        norm_value,
        &expected["gradient_norm"][0],
        &label,
        "gradient_norm_0",
        records,
        tolerance,
    )?;
    let metrics = physics::residual_metrics(&residual).await?;
    for name in ["momentum_u_mse", "momentum_v_mse", "divergence_mse"] {
        observe_value(
            value(&metrics[name])?,
            &expected[name][0],
            &label,
            &format!("{name}_0"),
            records,
            tolerance,
        )?;
    }
    println!("DECIMAL_NORMALIZATION_CASE_OK {label}");
    Ok((
        json!({"case":label,"normalization":metadata,"gradient_records":gradient_records,"residual_metrics":metrics}),
        [loss, gradients[1].clone(), probe],
    ))
}
async fn norms(
    ctx: &Execution,
    fixture: &Value,
    records: &mut Vec<Value>,
    tolerance: Decimal,
    tail_tolerance: Decimal,
) -> Result<Value> {
    let mut reports = Vec::new();
    let mut pair = Vec::new();
    for case in fixture["norms"].as_array().unwrap() {
        let inputs = parse(&case["inputs"])?;
        let tensor = ctx.tensor(&inputs, &[inputs.len()]).await?;
        let report = decimal_record(&tensor).await?;
        ensure!(
            report["values"] == case["inputs"],
            "norm input report changed exact storage"
        );
        let actual = decimal_gradient_l2(&[tensor]).await?;
        let label = case["label"].as_str().unwrap();
        observe_value(actual, &case["expected"], "norm", label, records, tolerance)?;
        if label.starts_with("norm-") {
            pair.push(actual);
        }
        reports.push(json!({"case":label,"inputs":report,"norm":decimal_parts(actual)}));
    }
    observe_value(
        pair[1] - pair[0],
        &fixture["norm_tail_difference"],
        "norm",
        "tail-difference",
        records,
        tail_tolerance,
    )?;
    let blocks = ctx.scalars(&[-integer(3), integer(4)]).await?;
    ensure!(
        decimal_gradient_l2(&blocks).await? == integer(5) && decimal_gradient_l2(&[]).await? == Decimal::ZERO,
        "decimal norm tuple grouping"
    );
    let strided = ctx
        .tensor(
            &[
                -integer(9),
                -integer(3),
                integer(11),
                integer(4),
                integer(13),
                integer(17),
            ],
            &[3, 2],
        )
        .await?
        .narrow(0, 0, 2)?
        .narrow(1, 1, 1)?;
    ensure!(
        decimal_gradient_l2(std::slice::from_ref(&strided)).await? == integer(5),
        "strided decimal norm"
    );
    Ok(
        json!({"contract":"host context-rounded scaled sum of squares, I64 temporary exponents, finite representable result",
        "cases":reports,"split_tuple_empty_tuple_and_strided":"passed","strided":decimal_record(&strided).await?}),
    )
}
async fn boundaries(ctx: &Execution) -> Result<Value> {
    let identity = physics::Normalize::<Decimal> {
        center: [Decimal::ZERO; 3],
        scale: [Decimal::ONE; 3],
    };
    let mut errors = Vec::new();
    for invalid in [
        ctx.tensor(&[Decimal::ONE; 3], &[3]).await?,
        ctx.tensor(&[Decimal::ONE; 4], &[2, 2]).await?,
        ctx.tensor(&[1f64; 3], &[1, 3]).await?,
        ctx.tensor(&[1f32; 3], &[1, 3]).await?,
    ] {
        errors.push(
            identity
                .apply(&invalid)
                .await
                .expect_err("invalid normalization metadata accepted")
                .to_string(),
        );
    }
    let one = ctx.tensor(&[Decimal::ONE; 3], &[1, 3]).await?;
    let mismatch = match one.with_grad_dtype(DType::F64) {
        Ok(invalid) => identity
            .apply(&invalid)
            .await
            .expect_err("wrong normalization cotangent accepted")
            .to_string(),
        Err(error) => error.to_string(),
    };
    errors.push(mismatch);
    let maximum = Decimal::from_parts(BigInteger::MAX, i32::MIN);
    let huge = ctx.tensor(&[maximum; 3], &[1, 3]).await?;
    let subtract = physics::Normalize::<Decimal> {
        center: [Decimal::from_parts(-BigInteger::<15>::MAX, i32::MIN); 3],
        scale: [Decimal::ONE; 3],
    };
    errors.push(
        subtract
            .apply(&huge)
            .await
            .expect_err("overflowing normalization subtraction accepted")
            .to_string(),
    );
    let multiply = physics::Normalize::<Decimal> {
        center: [Decimal::ZERO; 3],
        scale: [Decimal::from_parts(BigInteger::ONE, -200); 3],
    };
    errors.push(
        multiply
            .apply(&huge)
            .await
            .expect_err("overflowing normalization multiplication accepted")
            .to_string(),
    );
    let empty = identity.apply(&ctx.tensor::<Decimal>(&[], &[0, 3]).await?).await?;
    ensure!(
        empty.numel() == 0
            && empty.layout().dims().eq([0, 3])
            && empty.dtype() == DType::DECIMAL512
            && empty.device().same_device(&ctx.device.as_ref()),
        "empty normalization metadata"
    );
    let decimal = ctx.scalar(Decimal::ONE).await?;
    let f64_value = ctx.scalar(1f64).await?;
    for invalid in [
        vec![f64_value.clone()],
        vec![decimal, f64_value],
        vec![ctx.scalar(1f32).await?],
        vec![ctx.tensor(&[maximum, maximum], &[2]).await?],
    ] {
        errors.push(
            decimal_gradient_l2(&invalid)
                .await
                .expect_err("invalid decimal norm accepted")
                .to_string(),
        );
    }
    errors.push(
        diagnostics::scalar_report(&ctx.scalar(1f32).await?)
            .await
            .expect_err("unsupported scalar report accepted")
            .to_string(),
    );
    Ok(
        json!({"rejected":errors,"empty_normalization":"preserved [0,3] on its exact owner","negative_and_zero_scales":"qualified by field fixtures"}),
    )
}
pub(super) async fn verify(ctx: &Execution) -> Result<Value> {
    let fixture: Value = serde_json::from_str(include_str!("../../tests/fixtures/decimal_normalization_512.json"))?;
    let tolerance = value(&fixture["ordinary_relative_tolerance"])?;
    let tail_tolerance = value(&fixture["tail_relative_tolerance"])?;
    let mut records = Vec::new();
    let mut cases = Vec::new();
    let images = decimal_grid::images(ctx)?;
    let boundaries = boundaries(ctx).await?;
    let diagnostics = norms(ctx, &fixture, &mut records, tolerance, tail_tolerance).await?;
    for strided in [false, true] {
        let mut pair = Vec::new();
        for entry in fixture["cases"].as_array().unwrap() {
            let (report, outputs) = case(ctx, entry, strided, &mut records, tolerance).await?;
            cases.push(report);
            if pair.len() < 2 {
                pair.push(outputs);
            }
        }
        let label = format!(
            "{}/tail-difference",
            if strided { "offset-transposed" } else { "contiguous" }
        );
        for (i, name) in ["loss", "gradient_amplitude", "jet_probe"].iter().enumerate() {
            observe(
                ctx,
                &pair[1][i].sub(&pair[0][i]).await?,
                &fixture["tail_differences"][name],
                &label,
                name,
                &mut records,
                tail_tolerance,
            )
            .await?;
        }
    }
    Ok(
        json!({"status":"verified","precision":144,"oracle":fixture["oracle"],"ordinary_relative_tolerance":fixture["ordinary_relative_tolerance"],
        "tail_relative_tolerance":fixture["tail_relative_tolerance"],"images":images,"boundaries":boundaries,"diagnostics":diagnostics,"cases":cases,"records":records}),
    )
}
