//! Fixed-length live F64/DECIMAL512 grids; normal recording mode on one execution owner.
use super::*;
use execution::{
    Decimal,
    decimal_number,
    integer,
};

enum Elapsed {
    Empty,
    F64(Vec<f64>),
    Decimal(Vec<Decimal>),
}
pub(super) struct TimeGrid {
    points: Vec<Tensor>,
    intervals: Vec<Tensor>,
    elapsed: Elapsed,
    mode: &'static str,
    request: Option<(Tensor, Vec<Tensor>)>,
}
// Use the same rounded arithmetic as the device before submitting decimal grid
// operations. Inspection never replaces a live control or its producer history.
fn decimal_prefix(start: Decimal, steps: &[Decimal]) -> Result<Vec<Decimal>> {
    let context = Decimal::default_context();
    let mut point = start;
    let mut sum = Decimal::ZERO;
    let mut elapsed = Vec::new();
    for &step in steps {
        ensure!(step > Decimal::ZERO, "time grid intervals must be positive");
        point = point.add_with_context(step, &context)?;
        sum = sum.add_with_context(step, &context)?;
        elapsed.push(sum);
    }
    Ok(elapsed)
}
impl TimeGrid {
    fn empty(start: &Tensor, mode: &'static str) -> Self {
        Self {
            points: vec![start.clone()],
            intervals: Vec::new(),
            elapsed: Elapsed::Empty,
            mode,
            request: None,
        }
    }
    pub async fn uniform(start: &Tensor, h: &Tensor, steps: usize) -> Result<Self> {
        if steps == 0 {
            return Ok(Self::empty(start, "uniform-v1"));
        }
        ensure!(steps <= 64, "time grid supports at most 64 intervals");
        ode::validate_controls(start, start, h, steps).await?;
        let elapsed = if start.dtype() == clumsy_tensor::DType::F64 {
            let step = number(h).await?;
            Elapsed::F64((1..=steps).map(|n| n as f64 * step).collect())
        } else {
            let t = decimal_number(start).await?;
            let step = decimal_number(h).await?;
            let context = Decimal::default_context();
            let mut elapsed = Vec::new();
            for n in 0..=steps {
                let offset = step.mul_with_context(integer(n), &context)?;
                t.add_with_context(offset, &context)?;
                if n > 0 {
                    elapsed.push(offset);
                }
            }
            Elapsed::Decimal(elapsed)
        };
        // Keep the existing multiplication-based clock and observation arithmetic.
        let mut points = Vec::new();
        for n in 0..=steps {
            points.push(start.add(&execution::mul_integer(h, n).await?).await?);
        }
        Ok(Self {
            points,
            intervals: vec![h.clone(); steps],
            elapsed,
            mode: "uniform-v1",
            request: None,
        })
    }
    pub async fn from_intervals(start: &Tensor, intervals: &[Tensor]) -> Result<Self> {
        if intervals.is_empty() {
            return Ok(Self::empty(start, "explicit-intervals-v1"));
        }
        ensure!(intervals.len() <= 64, "time grid supports at most 64 intervals");
        ode::validate_scalar_controls(start, &[vec![start], intervals.iter().collect()].concat()).await?;
        if start.dtype() == clumsy_tensor::DType::DECIMAL512 {
            let mut steps = Vec::new();
            for h in intervals {
                steps.push(decimal_number(h).await?);
            }
            let elapsed = Elapsed::Decimal(decimal_prefix(decimal_number(start).await?, &steps)?);
            let mut points = vec![start.clone()];
            for h in intervals {
                points.push(points.last().unwrap().add(h).await?);
            }
            return Ok(Self {
                points,
                intervals: intervals.to_vec(),
                elapsed,
                mode: "explicit-intervals-v1",
                request: None,
            });
        }
        let mut steps = Vec::new();
        for h in intervals {
            steps.push(number(h).await?);
        }
        ensure!(steps.iter().all(|h| *h > 0.), "time grid intervals must be positive");
        let mut points = vec![start.clone()];
        let mut elapsed = Vec::new();
        let mut sum = 0.;
        for (h, value) in intervals.iter().zip(steps) {
            let next = points.last().unwrap().add(h).await?;
            number(&next).await?;
            sum += value;
            ensure!(sum.is_finite(), "nonfinite elapsed time grid");
            elapsed.push(sum);
            points.push(next);
        }
        Ok(Self {
            points,
            intervals: intervals.to_vec(),
            elapsed: Elapsed::F64(elapsed),
            mode: "explicit-intervals-v1",
            request: None,
        })
    }
    pub async fn normalized(start: &Tensor, terminal: &Tensor, weights: &[Tensor]) -> Result<Self> {
        ensure!(
            !weights.is_empty() && weights.len() <= 64,
            "normalized grid requires 1..64 weights"
        );
        ode::validate_scalar_controls(start, &[vec![start, terminal], weights.iter().collect()].concat()).await?;
        let decimal = start.dtype() == clumsy_tensor::DType::DECIMAL512;
        if decimal {
            let t = decimal_number(start).await?;
            let context = Decimal::default_context();
            let horizon = decimal_number(terminal).await?.sub_with_context(t, &context)?;
            ensure!(horizon > Decimal::ZERO, "terminal time must exceed start time");
            let mut values = Vec::new();
            let mut sum = Decimal::ZERO;
            for w in weights {
                let value = decimal_number(w).await?;
                ensure!(value > Decimal::ZERO, "mesh weights must be positive");
                sum = sum.add_with_context(value, &context)?;
                values.push(value);
            }
            let steps = values
                .into_iter()
                .map(|w| horizon.mul_with_context(w.div_with_context(sum, &context)?, &context))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            decimal_prefix(t, &steps)?;
        }
        let horizon = terminal.sub(start).await?;
        if !decimal {
            ensure!(number(&horizon).await? > 0., "terminal time must exceed start time");
        }
        let mut sum = zeros(start).await?;
        for w in weights {
            if !decimal {
                ensure!(number(w).await? > 0., "mesh weights must be positive");
            }
            sum = sum.add(w).await?;
        }
        if !decimal {
            ensure!(number(&sum).await? > 0., "invalid mesh weight sum");
        }
        let mut intervals = Vec::new();
        for w in weights {
            intervals.push(horizon.mul(&w.div(&sum).await?).await?);
        }
        // Preserve the computed prefix endpoint; no detached last-interval correction.
        let mut grid = Self::from_intervals(start, &intervals).await?;
        grid.mode = "normalized-positive-weights-v1";
        grid.request = Some((terminal.clone(), weights.to_vec()));
        Ok(grid)
    }
    pub async fn from_args(ctx: &Execution, args: &Args) -> Result<Self> {
        let start = ctx.scalar(args.start_time).await?;
        if !args.step_sizes.is_empty() {
            ensure!(
                args.step_sizes.len() == args.steps,
                "step-sizes length must equal steps"
            );
            let intervals = ctx.scalars(&args.step_sizes).await?;
            Self::from_intervals(&start, &intervals).await
        } else if let Some(terminal) = args.terminal_time {
            ensure!(
                args.mesh_weights.len() == args.steps,
                "mesh-weights length must equal steps"
            );
            let weights = ctx.scalars(&args.mesh_weights).await?;
            Self::normalized(&start, &ctx.scalar(terminal).await?, &weights).await
        } else {
            ensure!(args.mesh_weights.is_empty(), "mesh-weights require terminal-time");
            Self::uniform(&start, &ctx.scalar(args.step_size).await?, args.steps).await
        }
    }
    pub fn len(&self) -> usize {
        self.intervals.len()
    }
    pub fn time(&self, index: usize) -> &Tensor {
        &self.points[index]
    }
    pub fn interval(&self, index: usize) -> &Tensor {
        &self.intervals[index]
    }
    pub fn terminal(&self) -> &Tensor {
        self.points.last().unwrap()
    }
    pub fn elapsed(&self) -> Result<&[f64]> {
        match &self.elapsed {
            Elapsed::Empty => Ok(&[]),
            Elapsed::F64(values) => Ok(values),
            Elapsed::Decimal(_) => {
                anyhow::bail!("F64 observations cannot consume decimal elapsed times")
            }
        }
    }
    pub fn decimal_elapsed(&self) -> Result<&[Decimal]> {
        match &self.elapsed {
            Elapsed::Empty => Ok(&[]),
            Elapsed::Decimal(values) => Ok(values),
            Elapsed::F64(_) => anyhow::bail!("decimal observations require decimal elapsed times"),
        }
    }
    pub async fn decimal_record(&self) -> Result<Value> {
        let parts = |value: Decimal| json!([value.coefficient().to_string(), value.scale()]);
        let mut points = Vec::new();
        let mut intervals = Vec::new();
        for point in &self.points {
            points.push(parts(decimal_number(point).await?));
        }
        for step in &self.intervals {
            intervals.push(parts(decimal_number(step).await?));
        }
        let elapsed = match &self.elapsed {
            Elapsed::Empty => Vec::new(),
            Elapsed::Decimal(values) => values.iter().copied().map(parts).collect(),
            Elapsed::F64(_) => anyhow::bail!("decimal metadata requires a DECIMAL512 grid"),
        };
        let mut requested = Value::Null;
        let mut weights = Vec::new();
        if let Some((terminal, values)) = &self.request {
            requested = parts(decimal_number(terminal).await?);
            for value in values {
                weights.push(parts(decimal_number(value).await?));
            }
        }
        Ok(
            json!({"schema":"decimal-time-grid-v1","dtype":"DECIMAL512","mode":self.mode,
            "points":points,"intervals":intervals,"elapsed":elapsed,"requested_terminal":requested,"weights":weights}),
        )
    }
    pub async fn validate_for(&self, initial: &Tensor) -> Result<()> {
        if self.len() > 0 {
            ode::validate_scalar_controls(initial, &[self.time(0)]).await?;
        }
        Ok(())
    }
    fn mode(args: &Args) -> &'static str {
        if !args.step_sizes.is_empty() {
            "explicit-intervals-v1"
        } else if args.terminal_time.is_some() {
            "normalized-positive-weights-v1"
        } else {
            "uniform-v1"
        }
    }
    pub async fn identity(&self, args: &Args) -> Result<Value> {
        let mut interval_bits = Vec::new();
        let mut point_bits = Vec::new();
        for v in &self.intervals {
            interval_bits.push(number(v).await?.to_bits());
        }
        for v in &self.points {
            point_bits.push(number(v).await?.to_bits());
        }
        Ok(
            json!({"mode":Self::mode(args),"start_time_bits":args.start_time.to_bits(),
            "interval_bits":interval_bits,"point_bits":point_bits,
            "elapsed_bits":self.elapsed()?.iter().map(|v|v.to_bits()).collect::<Vec<_>>(),
            "terminal_time_bits":args.terminal_time.map(f64::to_bits),
            "mesh_weight_bits":args.mesh_weights.iter().map(|v|v.to_bits()).collect::<Vec<_>>()}),
        )
    }
    pub async fn report(&self, args: &Args) -> Result<Value> {
        let terminal = number(self.terminal()).await?;
        let mut step_sizes = Vec::new();
        let mut expansion_times = Vec::new();
        for v in &self.intervals {
            step_sizes.push(number(v).await?);
        }
        for v in &self.points[..self.len()] {
            expansion_times.push(number(v).await?);
        }
        Ok(
            json!({"mode":Self::mode(args),"step_sizes":step_sizes,"expansion_times":expansion_times,
            "observation_elapsed_times":self.elapsed()?,"realized_terminal_time":terminal,
            "requested_terminal_time":args.terminal_time,"terminal_residual":args.terminal_time.map(|t|terminal-t),
            "mesh_weights":args.mesh_weights,"data_loss_weighting":"equal mean over fixed observation indices"}),
        )
    }
}
