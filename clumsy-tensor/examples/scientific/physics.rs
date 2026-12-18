//! Pointwise velocity-pressure fields, physical-coordinate jets and residuals.
pub use super::scientific_fields::{
    column,
    jets,
    residual,
    residual_loss,
};
use super::*;
use clumsy_tensor::operation::shape;
#[derive(Clone, Copy)]
pub struct Normalize<T = f64> {
    pub center: [T; 3],
    pub scale: [T; 3],
}
impl Normalize {
    pub async fn apply(self, x: &Tensor) -> Result<Tensor> {
        let ctx = &Execution::from_tensor(x);
        x.sub(&ctx.tensor(&self.center, &[3]).await?)
            .await?
            .mul(&ctx.tensor(&self.scale, &[3]).await?)
            .await
    }
    pub fn report(self) -> Value {
        json!({"center_txy":self.center,"scale_txy":self.scale,"formula":"(physical-center)*scale"})
    }
}
impl Normalize<execution::Decimal> {
    pub async fn apply(self, x: &Tensor) -> Result<Tensor> {
        use execution::{
            Decimal,
            decimal_values,
        };
        ensure!(
            x.dtype() == clumsy_tensor::DType::DECIMAL512
                && x.layout().rank() == 2
                && x.layout().dims().nth(1) == Some(3),
            "decimal normalization requires [N,3] DECIMAL512 coordinates"
        );
        ensure!(
            x.gradient_spec()
                .is_none_or(|g| g.dtype() == clumsy_tensor::DType::DECIMAL512),
            "decimal normalization cotangent dtype"
        );
        // Check rounded arithmetic before native submission, without replacing the live input.
        let context = Decimal::default_context();
        for (i, value) in decimal_values(x).await?.into_iter().enumerate() {
            value
                .sub_with_context(self.center[i % 3], &context)?
                .mul_with_context(self.scale[i % 3], &context)?;
        }
        let ctx = Execution::from_tensor(x);
        x.sub(&ctx.tensor(&self.center, &[3]).await?)
            .await?
            .mul(&ctx.tensor(&self.scale, &[3]).await?)
            .await
    }
    pub fn report(self) -> Value {
        json!({"dtype":"DECIMAL512","encoding":"coefficient-string/scale","center_txy":self.center.map(diagnostics::decimal_parts),
            "scale_txy":self.scale.map(diagnostics::decimal_parts),"formula":"(physical-center)*scale"})
    }
}
pub async fn model(p: &[Tensor], x: &Tensor, norm: Normalize) -> Result<Tensor> {
    mlp(p, &norm.apply(x).await?).await
}
pub async fn residual_metrics(r: &Tensor) -> Result<Value> {
    Ok(
        json!({"momentum_u_mse":diagnostics::scalar_report(&column(r,0)?.sqr().await?.mean(.., false).await?).await?,
        "momentum_v_mse":diagnostics::scalar_report(&column(r,1)?.sqr().await?.mean(.., false).await?).await?,
        "divergence_mse":diagnostics::scalar_report(&column(r,2)?.sqr().await?.mean(.., false).await?).await?}),
    )
}
pub async fn taylor_green(x: &Tensor, nu: f64) -> Result<Tensor> {
    let t = column(x, 0)?;
    let decay = t.mul_scalar(-2. * nu).await?.exp().await?;
    super::scientific_fields::taylor_green_with_decay(x, &decay).await
}
async fn points(ctx: &Execution, n: usize, seed: u64, initial_boundary: bool) -> Result<Tensor> {
    let mut rng = Random(seed);
    let mut points = Vec::new();
    let tau = std::f64::consts::TAU;
    for i in 0..n {
        let mut q = [rng.unit(), tau * rng.unit(), tau * rng.unit()];
        if initial_boundary {
            match i % 4 {
                0 => q[0] = 0.,
                1 => q[1] = if i % 8 == 1 { 0. } else { tau },
                2 => q[2] = if i % 8 == 2 { 0. } else { tau },
                _ => (),
            }
        }
        points.extend(q);
    }
    ctx.tensor(&points, &[n, 3]).await
}
fn tg_norm() -> Normalize {
    Normalize {
        center: [0.5, std::f64::consts::PI, std::f64::consts::PI],
        scale: [2., 1. / std::f64::consts::PI, 1. / std::f64::consts::PI],
    }
}
async fn tg_objective(p: &[Tensor], x: &Tensor, y: &Tensor) -> Result<Tensor> {
    let ctx = &Execution::from_tensor(x);
    let j = jets(x, async |x| model(p, x, tg_norm()).await).await?;
    j.value
        .sub(y)
        .await?
        .sqr()
        .await?
        .mean(.., false)
        .await?
        .add(
            &residual_loss(&residual(&j, &ctx.scalar(0.1).await?).await?)
                .await?
                .mul_scalar(0.1f64)
                .await?,
        )
        .await
}
pub async fn verify(ctx: &Execution) -> Result<Value> {
    let coordinates = [[0.2, 0.3, -0.4], [0.6, 0.7, 0.5], [0.4, -0.2, 0.8]];
    let x = ctx.tensor(&coordinates.concat(), &[3, 3]).await?;
    let nu = 0.1;
    let j = jets(&x, async |x| taylor_green(x, nu).await).await?;
    let mut matrices = Vec::new();
    for value in [&j.value, &j.dt, &j.dx, &j.dy, &j.dxx, &j.dyy] {
        matrices.push(values(value).await?);
    }
    let mut max_error = 0f64;
    for (i, &[t, x, y]) in coordinates.iter().enumerate() {
        let e = (-2. * nu * t).exp();
        let u = -x.cos() * y.sin() * e;
        let v = x.sin() * y.cos() * e;
        let p = -0.25 * ((2. * x).cos() + (2. * y).cos()) * e * e;
        let expected = [
            [u, v, p],
            [-2. * nu * u, -2. * nu * v, -4. * nu * p],
            [
                x.sin() * y.sin() * e,
                x.cos() * y.cos() * e,
                0.5 * (2. * x).sin() * e * e,
            ],
            [
                -x.cos() * y.cos() * e,
                -x.sin() * y.sin() * e,
                0.5 * (2. * y).sin() * e * e,
            ],
            [-u, -v, (2. * x).cos() * e * e],
            [-u, -v, (2. * y).cos() * e * e],
        ];
        for (actual, expected) in matrices.iter().zip(expected) {
            for k in 0..3 {
                close(actual[3 * i + k], expected[k], 2e-11)?;
                max_error = max_error.max((actual[3 * i + k] - expected[k]).abs());
            }
        }
    }
    let r = residual(&j, &ctx.scalar(nu).await?).await?;
    for v in values(&r).await? {
        close(v, 0., 2e-11)?;
    }
    // A nonzero polynomial witness checks later parameter gradients through both jet orders.
    let a = ctx.scalar(0.8).await?.with_grad()?;
    let viscosity = ctx.scalar(0.07).await?.with_grad()?;
    let pj = jets(&x, async |q| {
        let t = column(q, 0)?;
        let x = column(q, 1)?;
        let y = column(q, 2)?;
        shape::cat(
            &[
                &a.mul(&t).await?.mul(&x.sqr().await?).await?.add(&y).await?,
                &a.mul(&t).await?.mul(&y.sqr().await?).await?.add(&x).await?,
                &a.mul(&x).await?.mul(&y).await?,
            ],
            1,
        )
        .await
    })
    .await?;
    let pr = residual(&pj, &viscosity).await?;
    let loss = residual_loss(&pr).await?;
    let g = grad(&loss, &[&a, &viscosity]).await?;
    let mut reference = [0.; 3];
    let mut expected_residual = Vec::new();
    for [t, x, y] in coordinates {
        let a = 0.8;
        let nu = 0.07;
        let u = a * t * x * x + y;
        let v = a * t * y * y + x;
        let ru = a * x * x + 2. * a * t * x * u + v + a * y - 2. * nu * a * t;
        let rv = a * y * y + u + 2. * a * t * y * v + a * x - 2. * nu * a * t;
        let rc = 2. * a * t * (x + y);
        let du = x * x + 4. * a * t * t * x * x * x + 2. * t * x * y + t * y * y + y - 2. * nu * t;
        let dv = y * y + t * x * x + 4. * a * t * t * y * y * y + 2. * t * x * y + x - 2. * nu * t;
        reference[0] += 0.5 * (ru * ru + rv * rv + rc * rc) / 3.;
        reference[1] += (ru * du + rv * dv + rc * 2. * t * (x + y)) / 3.;
        reference[2] += (ru + rv) * (-2. * a * t) / 3.;
        expected_residual.extend([ru, rv, rc]);
    }
    for (a, b) in values(&pr).await?.into_iter().zip(expected_residual) {
        close(a, b, 2e-11)?;
    }
    close(number(&loss).await?, reference[0], 2e-11)?;
    close(number(&g[0]).await?, reference[1], 2e-11)?;
    close(number(&g[1]).await?, reference[2], 2e-11)?;
    ensure!(
        reference[1].abs() > 1e-3 && reference[2].abs() > 1e-3,
        "vacuous polynomial gradients"
    );
    // Coordinate normalization stays inside the jet; these physical derivatives include its scale.
    let norm = Normalize {
        center: [0.1, -0.3, 0.2],
        scale: [2., 0.5, 3.],
    };
    let nj = jets(&x, async |q| norm.apply(q).await?.sqr().await).await?;
    let normalized = values(&norm.apply(&x).await?).await?;
    for (axis, d) in [&nj.dt, &nj.dx, &nj.dy].iter().enumerate() {
        for (i, v) in values(d).await?.into_iter().enumerate() {
            close(
                v,
                if i % 3 == axis {
                    2. * norm.scale[axis] * normalized[i]
                } else {
                    0.
                },
                2e-11,
            )?;
        }
    }
    for (axis, d) in [(1, &nj.dxx), (2, &nj.dyy)] {
        for (i, v) in values(d).await?.into_iter().enumerate() {
            close(
                v,
                if i % 3 == axis {
                    2. * norm.scale[axis].powi(2)
                } else {
                    0.
                },
                2e-11,
            )?;
        }
    }
    let fitted_nu = ctx.scalar(0.17).await?.with_grad()?;
    let vr = residual(&j, &fitted_nu).await?;
    let vl = residual_loss(&vr).await?;
    let moment = number(
        &column(&j.value, 0)?
            .sqr()
            .await?
            .add(&column(&j.value, 1)?.sqr().await?)
            .await?
            .mean(.., false)
            .await?,
    )
    .await?;
    close(number(&vl).await?, 2. * (0.17 - nu).powi(2) * moment, 2e-11)?;
    close(
        number(&grad(&vl, &[&fitted_nu]).await?[0]).await?,
        4. * (0.17 - nu) * moment,
        2e-11,
    )?;
    let p = parameters(ctx, 3, 4, 3, 17).await?;
    let y = taylor_green(&x, 0.1).await?;
    let nonlinear = directional_check("normalized-neural-physics", &p, async |p| tg_objective(p, &x, &y).await).await?;
    Ok(
        json!({"taylor_green_derivative_max_error":max_error,"taylor_green_residual":residual_metrics(&r).await?,
        "polynomial_loss_and_gradients":reference,"normalization_chain_rule":"passed",
        "viscosity_nonzero_reference":"passed","neural_whole_objective":nonlinear,
        "residual_cost":{"model_callbacks":3,"jvp_sweeps":5}}),
    )
}
async fn metrics(p: &[Tensor], x: &Tensor, y: &Tensor) -> Result<Value> {
    let ctx = &Execution::from_tensor(x);
    let j = jets(x, async |x| model(p, x, tg_norm()).await).await?;
    let error = j.value.sub(y).await?;
    Ok(
        json!({"field_mse":number(&error.sqr().await?.mean(.., false).await?).await?,
        "velocity_mse":number(&error.narrow(1,0,2)?.sqr().await?.mean(.., false).await?).await?,
        "pressure_mse":number(&column(&error,2)?.sqr().await?.mean(.., false).await?).await?,
        "residual":residual_metrics(&residual(&j,&ctx.scalar(0.1).await?).await?).await?,"prediction_witness":values(&j.value).await?}),
    )
}
pub async fn train(ctx: &Execution, args: &Args, producer: &Value) -> Result<Value> {
    let x = points(ctx, args.batch, args.seed ^ 0x747261696e, true).await?;
    let y = taylor_green(&x, 0.1).await?;
    let validation = points(ctx, args.batch, args.seed ^ 0x76616c, false).await?;
    let vy = taylor_green(&validation, 0.1).await?;
    let test = points(ctx, args.batch, args.seed ^ 0x74657374, false).await?;
    let ty = taylor_green(&test, 0.1).await?;
    let mut state = parameters(ctx, 3, args.width, 3, args.seed).await?;
    state.push(ctx.scalar(0.2).await?);
    let fixed = experiment::tensor_digest(&[&x, &y, &validation, &vy, &test, &ty]).await?;
    let (session,mut p,_)=experiment::Session::begin(&args.experiment,args.iterations,
        protocol(args,json!({"generator":"taylor-green-v1","samples_targets_sha256":fixed,
            "normalization_sha256":experiment::digest(&tg_norm().report())?,"viscosity_fit":"known field, rate=0.1; state slot 4"})),
        &state,None,producer).await?;
    let mut nu = p.pop().context("missing viscosity")?;
    let viscosity_initial = number(&nu).await?;
    ensure!(viscosity_initial > 0., "checkpoint viscosity must be positive");
    let initial_parameters = report_parameters(&p).await?;
    let mut first_gradient = Value::Null;
    let initial = metrics(&p, &validation, &vy).await?;
    let start = Instant::now();
    let mut trace = Vec::new();
    let mut construction_seconds = 0.;
    let mut backward_seconds = 0.;
    for iteration in session.start..session.end {
        p = leaves(&p)?;
        let now = Instant::now();
        let loss = tg_objective(&p, &x, &y).await?;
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
        let point = json!({"iteration":iteration+1,"loss":value,"gradient_sha256":gradient_sha256});
        if iteration == 0 || (iteration + 1) % 10 == 0 {
            println!("{point}");
        }
        trace.push(point);
    }
    ctx.device.synchronize().await?;
    let training_seconds = start.elapsed().as_secs_f64();
    let final_validation = metrics(&p, &validation, &vy).await?;
    let final_test = metrics(&p, &test, &ty).await?;
    let known = jets(&validation, async |q| taylor_green(q, 0.1).await).await?;
    let mut viscosity_trace = Vec::new();
    for iteration in session.start..session.end {
        nu = nu.detach().with_grad()?;
        let loss = residual_loss(&residual(&known, &nu).await?).await?;
        let gradient = grad(&loss, &[&nu]).await?;
        viscosity_trace.push(json!({"iteration":iteration+1,"nu":number(&nu).await?,"loss":number(&loss).await?,"gradient":number(&gradient[0]).await?}));
        nu = no_grad(async { nu.sub(&gradient[0].mul_scalar(0.1f64).await?).await }).await?;
        ensure!(number(&nu).await? > 0., "viscosity update lost positivity");
    }
    let final_parameters = report_parameters(&p).await?;
    ensure!(
        session.start == session.end || initial_parameters != final_parameters,
        "field parameters unchanged"
    );
    let viscosity_final = number(&nu).await?;
    p.push(nu);
    let segment = session.finish(&p, None).await?;
    Ok(
        json!({"status":"completed","workload":"Taylor-Green PINN and fixed-field viscosity identification",
        "normalization":tg_norm().report(),"physics_weight":0.1,"reference_viscosity":0.1,
        "validation_initial":initial,"validation_final":final_validation,"test_final":final_test,
        "viscosity_initial":viscosity_initial,"viscosity_final":viscosity_final,"viscosity_trace":viscosity_trace,
        "viscosity_scope":"known field fixed at nu=0.1; fit residual coefficient only; separate from neural field fit",
        "training_seconds":training_seconds,"construction_seconds":construction_seconds,"backward_seconds":backward_seconds,
        "trace":trace,"training_samples":values(&x).await?,"validation_samples":values(&validation).await?,"test_samples":values(&test).await?,
        "initial_parameters":initial_parameters,"parameters":final_parameters,"segment":segment,"first_update_gradient":first_gradient,
        "pressure_gauge":"analytic pressure observations fix the Taylor-Green gauge",
        "acceptance":"finite end-to-end updates; accuracy tuning deferred"}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[clumsy_tensor::test]
    async fn f64_physics_verification() -> Result<()> {
        let report = verify(&Execution { device: Device::Cpu }).await?;
        println!("F64_PHYSICS_VERIFICATION {report}");
        Ok(())
    }
}
