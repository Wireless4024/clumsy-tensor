//! Saved fixtures produced through the actual scientific algorithm helpers.
use super::coefficients::{
    Field,
    PreparedField,
};
use super::higher_order_verify::Export;
use super::*;

async fn ode_case(out: &mut Export, name: &str, p: Parameters, initial: Tensor) -> Result<Value> {
    let ctx = &Execution::from_tensor(&initial);
    let p = leaves(&p)?;
    let initial = initial.with_grad()?;
    let start = ctx.scalar(0.2).await?.with_grad()?;
    let h = ctx.scalar(0.1).await?.with_grad()?;
    let steps = 2;
    let mut selected = p.iter().collect::<Vec<_>>();
    selected.extend([&initial, &start, &h]);
    let width = selected.iter().map(|v| v.numel()).sum::<usize>();
    let field = match name {
        "riccati" => Field::Riccati(&p[0]),
        "matrix" => Field::Matrix(&p[0]),
        _ => Field::Neural(&p),
    };
    let grid = TimeGrid::uniform(&start, &h, steps).await?;
    let mut variants = Vec::new();
    for order in 1..=4 {
        for engine in [CoefficientEngine::GraphJvp, CoefficientEngine::Recurrence] {
            let id = format!("{name}-p{order}-{engine:?}");
            eprintln!("Exporting {id}");
            let mut cost = ode::Cost::for_engine(engine);
            let prepared = PreparedField::new(field, &mut cost)?;
            let mut coefficients = Vec::new();
            let states = ode::rollout_on_grid(
                &initial,
                &grid,
                order,
                order,
                async |t, z, q, c| {
                    let series = prepared.coefficients(t, z, q, c).await?;
                    coefficients.push(series.coefficients().to_vec());
                    Ok(series)
                },
                async |_, _| Ok(()),
                &mut cost,
            )
            .await?;
            let last = states.last().context("trajectory")?.reshape(&[initial.numel()])?;
            let mut jacobian = Vec::new();
            for i in 0..last.numel() {
                let g = grad(&last.narrow(0, i, 1)?.sum(.., false).await?, &selected).await?;
                jacobian.extend(values_many(&g).await?.concat());
            }
            let mut files = Vec::new();
            for (k, row) in coefficients.iter().enumerate() {
                files.push(out.tensors(&format!("{id}-coefficients-{k}"), row).await?);
            }
            variants.push(json!({"order":order,"engine":format!("{engine:?}"),
            "states":out.tensors(&format!("{id}-state"),&states).await?,"coefficients":files,
            "jacobian":out.array(&format!("{id}-jacobian"),&jacobian,&[initial.numel(),width])?}));
        }
    }
    Ok(
        json!({"id":name,"kind":"ode","field":name,"parameters":out.tensors(&format!("{name}-parameters"),&p).await?,
        "initial":out.tensor(&format!("{name}-initial"),&initial).await?,"start":out.tensor(&format!("{name}-start"),&start).await?,
        "step_size":out.tensor(&format!("{name}-step-size"),&h).await?,"steps":steps,"variants":variants,
        "jacobian_columns":"parameters in block order, initial state, start time, step size"}),
    )
}
async fn physics_case(ctx: &Execution, out: &mut Export, neural: bool) -> Result<Value> {
    let id = if neural { "physics-neural" } else { "physics-analytic" };
    let coordinates = ctx.tensor(&[0.2f64, 0.3, -0.4, 0.6, 0.7, 0.5], &[2, 3]).await?;
    let norm = physics::Normalize {
        center: [0.5, 0.2, -0.1],
        scale: [2., 0.5, 1.5],
    };
    let p = if neural {
        leaves(&parameters(ctx, 3, 3, 3, 79).await?)?
    } else {
        Vec::new()
    };
    let nu = ctx.scalar(0.1).await?.with_grad()?;
    let jets = if neural {
        physics::jets(&coordinates, async |x| physics::model(&p, x, norm).await).await?
    } else {
        physics::jets(&coordinates, async |x| physics::taylor_green(x, 0.1).await).await?
    };
    let residual = physics::residual(&jets, &nu).await?;
    let loss = physics::residual_loss(&residual).await?;
    let mut fields = serde_json::Map::new();
    for (name, value) in [
        ("value", &jets.value),
        ("dt", &jets.dt),
        ("dx", &jets.dx),
        ("dy", &jets.dy),
        ("dxx", &jets.dxx),
        ("dyy", &jets.dyy),
        ("residual", &residual),
        ("loss", &loss),
    ] {
        fields.insert(name.into(), json!(out.tensor(&format!("{id}-{name}"), value).await?));
    }
    let mut case = json!({"id":id,"kind":"physics","neural":neural,"fields":fields,
        "coordinates":out.tensor(&format!("{id}-coordinates"),&coordinates).await?,
        "viscosity":out.tensor(&format!("{id}-viscosity"),&nu).await?});
    if neural {
        let mut selected = p.iter().collect::<Vec<_>>();
        selected.push(&nu);
        let gradient = grad(&loss, &selected).await?;
        case["parameters"] = json!(out.tensors(&format!("{id}-parameters"), &p).await?);
        case["center"] = json!(out.array(&format!("{id}-center"), &norm.center, &[3])?);
        case["scale"] = json!(out.array(&format!("{id}-scale"), &norm.scale, &[3])?);
        case["gradient"] = json!(out.tensors(&format!("{id}-gradient"), &gradient).await?);
    }
    Ok(case)
}
pub(super) async fn export(ctx: &Execution, out: &mut Export) -> Result<Value> {
    let cases = vec![
        ode_case(out, "riccati", vec![ctx.scalar(0.4).await?], ctx.scalar(0.8).await?).await?,
        ode_case(
            out,
            "matrix",
            vec![ctx.tensor(&[-0.1f64, -1., 1., -0.1], &[2, 2]).await?],
            ctx.tensor(&[1f64, 0.3], &[2, 1]).await?,
        )
        .await?,
        ode_case(
            out,
            "neural",
            parameters(ctx, 3, 2, 2, 73).await?,
            initial_states(ctx).await?,
        )
        .await?,
        physics_case(ctx, out, false).await?,
        physics_case(ctx, out, true).await?,
    ];
    Ok(json!(cases))
}
async fn initial_states(ctx: &Execution) -> Result<Tensor> {
    ctx.tensor(&[0.2f64, -0.3], &[1, 2]).await
}
