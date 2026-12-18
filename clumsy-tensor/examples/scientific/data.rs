//! Checked offline cylinder pack, complete-frame holdouts and a velocity-data PINN.
use super::*;
use clumsy_tensor::operation::shape;
use sha2::{
    Digest,
    Sha256,
};
use std::path::Path;
const POINTS: usize = 5000;
const FRAMES: usize = 200;
const OFFSET: usize = POINTS * 2 + FRAMES;
const BYTES: usize = 24 + (OFFSET + POINTS * FRAMES * 3) * 8;
const PROTOCOL: &str = "cylinder-time-block-140-30-30-v1";
fn sha(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}
fn validate_pack(bytes: &[u8], expected: &str) -> Result<()> {
    ensure!(bytes.len() == BYTES, "cylinder pack size");
    ensure!(&bytes[..8] == b"CYLWKF64", "cylinder pack magic");
    for (i, want) in [POINTS, FRAMES, 2, 3].iter().enumerate() {
        ensure!(
            u32::from_le_bytes(bytes[8 + i * 4..12 + i * 4].try_into()?) as usize == *want,
            "cylinder header dimension"
        );
    }
    ensure!(sha(bytes) == expected, "cylinder pack checksum");
    Ok(())
}
struct Batch {
    x: Tensor,
    y: Tensor,
    ids: Vec<[usize; 2]>,
}
pub struct Cylinder {
    values: Vec<f64>,
    manifest: Value,
    manifest_sha256: String,
    pack_path: PathBuf,
}
impl Cylinder {
    pub async fn load(ctx: &Execution, root: &Path) -> Result<Self> {
        let path = root.join("manifest.json");
        ensure!(
            std::fs::metadata(&path)
                .context("run tools/prepare-cylinder-data.py first")?
                .len()
                < 1024 * 1024,
            "oversized cylinder manifest"
        );
        let bytes = std::fs::read(path)?;
        let manifest_sha256 = sha(&bytes);
        ensure!(
            manifest_sha256 == std::fs::read_to_string(root.join("manifest.sha256"))?.trim(),
            "cylinder manifest checksum"
        );
        let manifest: Value = serde_json::from_slice(&bytes)?;
        ensure!(
            manifest["format"] == "CYLWKF64" && manifest["protocol"] == PROTOCOL,
            "unsupported cylinder format/protocol"
        );
        ensure!(
            manifest["source_sha256"] == "99d9e1f9da7d2dff113ff2723373237b455e2de6c6747ac681846fe86fbba3d0"
                && manifest["revision"] == "932f50a2d8ef4e80d1456bbae6887a73ff5166ef",
            "cylinder source provenance"
        );
        ensure!(
            manifest["points"] == POINTS && manifest["frames"] == FRAMES && manifest["dtype"] == "little-endian-f64",
            "cylinder dimensions/dtype"
        );
        ensure!(
            manifest["coordinate_columns"] == json!(["t", "x", "y"])
                && manifest["field_columns"] == json!(["u", "v", "p"]),
            "cylinder columns"
        );
        ensure!(
            manifest["viscosity"] == 0.01 && manifest["convection"] == 1.0,
            "cylinder physical coefficients"
        );
        for (name, range) in [("train", 0..140), ("validation", 140..170), ("test", 170..200)] {
            ensure!(
                manifest["splits"][name] == json!(range.collect::<Vec<_>>()),
                "cylinder frame split"
            );
        }
        let pack_path = root.join("fields.bin");
        ensure!(
            std::fs::metadata(&pack_path)?.len() == BYTES as u64,
            "cylinder file size"
        );
        let bytes = std::fs::read(&pack_path)?;
        validate_pack(&bytes, manifest["pack_sha256"].as_str().context("pack checksum")?)?;
        let values = bytes[24..]
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| f64::from_le_bytes(c))
            .collect::<Vec<_>>();
        ensure!(values.iter().all(|x| x.is_finite()), "nonfinite cylinder values");
        let data = Self {
            values,
            manifest,
            manifest_sha256,
            pack_path,
        };
        ensure!(
            (1..FRAMES).all(|i| data.time(i) > data.time(i - 1)),
            "cylinder time order"
        );
        for witness in data.manifest["witnesses"].as_array().context("cylinder witnesses")? {
            let frame = witness["frame"].as_u64().context("frame")? as usize;
            let point = witness["point"].as_u64().context("point")? as usize;
            ensure!(frame < FRAMES && point < POINTS, "cylinder witness range");
            let row = data.batch(ctx, &[[frame, point]]).await?;
            for (field, actual) in [("txy", values_of(&row.x).await?), ("uvp", values_of(&row.y).await?)] {
                let expected = witness[field].as_array().context("witness values")?;
                ensure!(expected.len() == 3, "witness shape");
                for (a, b) in actual.into_iter().zip(expected) {
                    close(a, b.as_f64().context("witness number")?, 2e-14)?;
                }
            }
        }
        Ok(data)
    }
    fn time(&self, frame: usize) -> f64 {
        self.values[2 * POINTS + frame]
    }
    fn frames(&self, split: &str) -> Result<std::ops::Range<usize>> {
        match split {
            "train" => Ok(0..140),
            "validation" => Ok(140..170),
            "test" => Ok(170..200),
            _ => anyhow::bail!("unknown cylinder split"),
        }
    }
    async fn batch(&self, ctx: &Execution, ids: &[[usize; 2]]) -> Result<Batch> {
        ensure!(!ids.is_empty(), "empty cylinder batch");
        let mut x = Vec::new();
        let mut y = Vec::new();
        for &[frame, point] in ids {
            ensure!(frame < FRAMES && point < POINTS, "cylinder observation index");
            x.extend([self.time(frame), self.values[2 * point], self.values[2 * point + 1]]);
            let start = OFFSET + (frame * POINTS + point) * 3;
            y.extend_from_slice(&self.values[start..start + 3]);
        }
        Ok(Batch {
            x: ctx.tensor(&x, &[ids.len(), 3]).await?,
            y: ctx.tensor(&y, &[ids.len(), 3]).await?,
            ids: ids.to_vec(),
        })
    }
    async fn sample(&self, ctx: &Execution, split: &str, n: usize, rng: &mut Random) -> Result<Batch> {
        let range = self.frames(split)?;
        let ids = (0..n)
            .map(|_| [range.start + rng.index(range.len()), rng.index(POINTS)])
            .collect::<Vec<_>>();
        self.batch(ctx, &ids).await
    }
    fn norm(&self) -> physics::Normalize {
        physics::Normalize {
            center: [(self.time(0) + self.time(139)) / 2., 4.5, 0.],
            scale: [2. / (self.time(139) - self.time(0)), 2. / 7., 0.5],
        }
    }
    pub async fn check_contracts(&self, ctx: &Execution) -> Result<Value> {
        ensure!(
            self.sample(ctx, "unknown", 1, &mut Random(1)).await.is_err(),
            "unknown split accepted"
        );
        ensure!(
            self.sample(ctx, "train", 0, &mut Random(1)).await.is_err(),
            "empty batch accepted"
        );
        ensure!(
            self.batch(ctx, &[[FRAMES, 0]]).await.is_err() && self.batch(ctx, &[[0, POINTS]]).await.is_err(),
            "invalid observation accepted"
        );
        let bytes = std::fs::read(&self.pack_path)?;
        ensure!(
            validate_pack(&bytes[..bytes.len() - 1], "").is_err(),
            "truncated pack accepted"
        );
        ensure!(validate_pack(&bytes, "wrong-hash").is_err(), "bad checksum accepted");
        for split in ["train", "validation", "test"] {
            let a = self.sample(ctx, split, 16, &mut Random(71)).await?;
            let b = self.sample(ctx, split, 16, &mut Random(71)).await?;
            ensure!(
                a.ids == b.ids
                    && values_of(&a.x).await? == values_of(&b.x).await?
                    && values_of(&a.y).await? == values_of(&b.y).await?,
                "sample determinism"
            );
            ensure!(
                a.ids.iter().all(|r| self.frames(split).unwrap().contains(&r[0])),
                "frame leakage"
            );
        }
        let expected = [1.2, 2.1, 2.9];
        let prediction = [1., 2., 3.];
        let original = centered_pressure_error(&prediction, &expected);
        let shifted = centered_pressure_error(&prediction.map(|p| p + 17.), &expected.map(|p| p - 8.));
        close(original.0, shifted.0, 1e-12)?;
        close(original.1, shifted.1, 1e-12)?;
        let batch = self.sample(ctx, "train", 3, &mut Random(19)).await?;
        let p = parameters(ctx, 3, 2, 3, 17).await?;
        let fd = directional_check("cylinder-neural-physics", &p, async |p| {
            objective(p, &batch, self.norm()).await
        })
        .await?;
        Ok(
            json!({"manifest_sha256":self.manifest_sha256,"points":POINTS,"frames":FRAMES,"splits":[140,30,30],
            "protocol":PROTOCOL,"physical_time_bounds":[self.time(0),self.time(199)],
            "contracts":"header, hashes, witnesses, chronology, complete-frame splits, sample identities, rejected inputs and pressure gauge passed",
            "neural_whole_objective":fd}),
        )
    }
}
async fn values_of(x: &Tensor) -> Result<Vec<f64>> {
    super::values(x).await
}
fn centered_pressure_error(prediction: &[f64], expected: &[f64]) -> (f64, f64) {
    let pm = prediction.iter().sum::<f64>() / prediction.len() as f64;
    let em = expected.iter().sum::<f64>() / expected.len() as f64;
    prediction
        .iter()
        .zip(expected)
        .fold((0., 0.), |(error, energy), (p, e)| {
            (error + ((p - pm) - (e - em)).powi(2), energy + (e - em).powi(2))
        })
}
async fn objective(p: &[Tensor], batch: &Batch, norm: physics::Normalize) -> Result<Tensor> {
    let ctx = &Execution::from_tensor(&batch.x);
    let j = physics::jets(&batch.x, async |x| physics::model(p, x, norm).await).await?;
    let velocity = j
        .value
        .narrow(1, 0, 2)?
        .sub(&batch.y.narrow(1, 0, 2)?)
        .await?
        .sqr()
        .await?
        .mean(.., false)
        .await?;
    let physics = physics::residual_loss(&physics::residual(&j, &ctx.scalar(0.01).await?).await?).await?;
    // One pressure anchor at (x,y)=(1,-2) per sampled time fixes only the spatial gauge.
    let t = batch.x.narrow(1, 0, 1)?;
    let zero = zeros(&t).await?;
    let anchors = shape::cat(&[&t, &zero.add_scalar(1f64).await?, &zero.add_scalar(-2f64).await?], 1).await?;
    let gauge = physics::model(p, &anchors, norm)
        .await?
        .narrow(1, 2, 1)?
        .sqr()
        .await?
        .mean(.., false)
        .await?;
    velocity
        .add(&physics.mul_scalar(0.1f64).await?)
        .await?
        .add(&gauge.mul_scalar(0.01f64).await?)
        .await
}
async fn metrics(data: &Cylinder, p: &[Tensor], split: &str, batch: usize) -> Result<Value> {
    let ctx = &Execution::from_tensor(p.first().context("missing model parameters")?);
    let frames = data.frames(split)?;
    let selected = [frames.start, frames.end - 1];
    let mut per_frame = Vec::new();
    let mut velocity_error = 0.;
    let mut velocity_energy = 0.;
    let mut pressure_error = 0.;
    let mut pressure_energy = 0.;
    for frame in selected {
        let sample = data
            .batch(ctx, &(0..POINTS).map(|i| [frame, i]).collect::<Vec<_>>())
            .await?;
        let prediction = no_grad(async { physics::model(p, &sample.x, data.norm()).await }).await?;
        let prediction = values_of(&prediction).await?;
        let expected = values_of(&sample.y).await?;
        let mut ve = 0.;
        let mut vy = 0.;
        let mut pp = Vec::new();
        let mut py = Vec::new();
        for (p, y) in prediction.as_chunks::<3>().0.iter().zip(expected.as_chunks::<3>().0) {
            ve += (p[0] - y[0]).powi(2) + (p[1] - y[1]).powi(2);
            vy += y[0] * y[0] + y[1] * y[1];
            pp.push(p[2]);
            py.push(y[2]);
        }
        let (pe, energy) = centered_pressure_error(&pp, &py);
        velocity_error += ve;
        velocity_energy += vy;
        pressure_error += pe;
        pressure_energy += energy;
        per_frame.push(
            json!({"frame":frame,"time":data.time(frame),"sites":POINTS,"velocity_rmse":(ve/(2*POINTS) as f64).sqrt(),
            "centered_pressure_rmse":(pe/POINTS as f64).sqrt()}),
        );
    }
    let sample = data.sample(ctx, split, batch, &mut Random(97)).await?;
    let j = physics::jets(&sample.x, async |x| physics::model(p, x, data.norm()).await).await?;
    Ok(
        json!({"frames":per_frame,"velocity_relative_l2":(velocity_error/velocity_energy).sqrt(),
        "centered_pressure_relative_l2":if pressure_energy>1e-20 {Some((pressure_error/pressure_energy).sqrt())}else{None},
        "residual":physics::residual_metrics(&physics::residual(&j,&ctx.scalar(0.01).await?).await?).await?,
        "residual_sample_ids":sample.ids,"prediction_witness":values_of(&j.value).await?}),
    )
}
pub async fn train(ctx: &Execution, args: &Args, producer: &Value) -> Result<Value> {
    let data = Cylinder::load(ctx, &args.data).await?;
    let fixed = json!({"manifest_sha256":data.manifest_sha256,"protocol":PROTOCOL,
        "normalization_sha256":experiment::digest(&data.norm().report())?,
        "validation_residual_ids":data.sample(ctx,"validation",args.batch,&mut Random(97)).await?.ids,
        "test_residual_ids":data.sample(ctx,"test",args.batch,&mut Random(97)).await?.ids});
    let (session, mut p, state) = experiment::Session::begin(
        &args.experiment,
        args.iterations,
        protocol(args, fixed),
        &parameters(ctx, 3, args.width, 3, args.seed).await?,
        Some(args.seed ^ 0x747261696e),
        producer,
    )
    .await?;
    let mut first_gradient = Value::Null;
    let initial_parameters = report_parameters(&p).await?;
    let before = metrics(&data, &p, "validation", args.batch).await?;
    let mut rng = Random(state.context("missing cylinder sampler")?);
    let mut ids = Vec::new();
    let mut trace = Vec::new();
    let start = Instant::now();
    let mut construction_seconds = 0.;
    let mut backward_seconds = 0.;
    for iteration in session.start..session.end {
        let batch = data.sample(ctx, "train", args.batch, &mut rng).await?;
        ids.push(batch.ids.clone());
        p = leaves(&p)?;
        let now = Instant::now();
        let loss = objective(&p, &batch, data.norm()).await?;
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
    let final_parameters = report_parameters(&p).await?;
    ensure!(
        session.start == session.end || initial_parameters != final_parameters,
        "cylinder parameters unchanged"
    );
    let after = metrics(&data, &p, "validation", args.batch).await?;
    let test = metrics(&data, &p, "test", args.batch).await?;
    let segment = session.finish(&p, Some(rng.0)).await?;
    Ok(
        json!({"status":"completed","workload":"cylinder velocity-data PINN","dataset_manifest_sha256":data.manifest_sha256,
        "protocol":PROTOCOL,"split_interpretation":"temporal extrapolation within one simulation; training data and collocation use training frames only",
        "normalization":data.norm().report(),"viscosity":0.01,"convection":1.0,"physics_weight":0.1,"gauge_weight":0.01,
        "pressure_training":"no pressure observations; per-time anchor p(t,1,-2)=0",
        "pressure_evaluation":"prediction and reference independently centered over the same complete spatial frame",
        "validation_initial":before,"validation_final":after,
        "test_final":test,"training_seconds":training_seconds,"segment":segment,"first_update_gradient":first_gradient,
        "construction_seconds":construction_seconds,"backward_seconds":backward_seconds,"trace":trace,
        "training_samples":ids,"initial_parameters":initial_parameters,"parameters":final_parameters,
        "acceptance":"finite end-to-end updates; accuracy tuning deferred"}),
    )
}
