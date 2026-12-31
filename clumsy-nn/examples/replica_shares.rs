//! One replica per gang, one projection trained on a repeating window of samples.
//! Run under `clumsy-gang --slots 1 --gangs 2 --setting shares=40:60`.
use std::cell::Cell;
use std::process::ExitCode;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{
    Duration,
    Instant,
};

use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::mesh::{
    At,
    Decision,
    Position,
    Seat,
    Trainer,
    replica_samples,
};
use clumsy_nn::{
    AdamW,
    AdamWOptions,
    Held,
    MomentPolicy,
    VarBuilder,
    VarStore,
};
use clumsy_runtime::gang;
use clumsy_tensor::mesh::{
    Declared,
    Exchange,
    ExchangeKey,
    GradientPlacement,
    InputBinding,
    Landing,
    MeshAxis,
    MeshCoord,
    MeshLayout,
    MeshShape,
    MeshValue,
    RegionOutput,
    Spread,
    ValueLabel,
    World,
    dry_run,
    follow,
    leave,
};
use clumsy_tensor::{
    DType,
    Device,
    DeviceSelector,
    Result,
    StorageFormat,
    Tensor,
    TensorMut,
};
use futures_util::{
    FutureExt,
    future::LocalBoxFuture,
};

const SAMPLES: usize = 24_576;
const WIDTH: usize = 128;
const WARMUP: usize = 2;
const MEASURED: usize = 9;

async fn block([mut x, weight]: [MeshValue; 2]) -> Result<[RegionOutput; 1]> {
    // Reuse the weight so that more local work still sends just one gradient.
    for _ in 0..4 {
        x = x.linear(&weight).await?;
    }
    Ok([x.into()])
}

fn main() -> ExitCode {
    clumsy_tensor::block_on(async { leave(train().await) })
}

async fn train() -> Result<()> {
    let job = gang::arrive()?.context("run under clumsy-gang")?;
    let pieces = replica_samples(&job, SAMPLES)?;
    if job.gangs < 2 || job.gang.slots != 1 {
        return Err(gang::Refusal::new("use --slots 1 and at least two gangs to time a replica sum").into());
    }
    let replica = job.gang.gang as usize;
    let device = match job.job.get("devices") {
        None => Device::Cpu,
        Some(names) => {
            let name = names.split('+').nth(replica).context("name a device for each gang")?;
            name.parse::<DeviceSelector>()?.open_with_env_images()?
        }
    };
    let mesh = MeshShape::new(job.gangs, 1, 1)?;
    let world = World::enter(mesh, &device).await?;
    let coord = world.coords()[0];
    let rows = pieces.range(replica).unwrap();
    let layout = MeshLayout::at(mesh, MeshCoord::ORIGIN)?;
    let samples = ValueLabel {
        layout: layout.clone().across(
            MeshAxis::Replica,
            Spread::Shard {
                tensor_axis: 0,
                pieces: Arc::new(pieces),
            },
        )?,
        dims: [SAMPLES, WIDTH].into(),
        format: StorageFormat::Dense(DType::F32),
    };
    // Every replica keeps and updates the same weight from the sum of its gradients.
    let replicated = layout.across(MeshAxis::Replica, Spread::Replica)?;
    let weight = Declared {
        label: ValueLabel {
            layout: replicated.clone(),
            dims: [WIDTH, WIDTH].into(),
            format: StorageFormat::Dense(DType::F32),
        },
        tracked: true,
        binding: Some(InputBinding {
            name: "weight".into(),
            gradient: GradientPlacement::Via(replicated.clone()),
            compute: replicated,
        }),
    };
    let inputs = [Declared::new(samples.clone(), false), weight];
    let plan = Rc::new(dry_run(mesh, inputs, block).await?);
    ensure!(
        plan.forward_entries().is_empty() && plan.backward_entries().len() == 1,
        "the local timer needs the weight gradient to be the only exchange"
    );
    world.agree(&plan).await?;

    let model = VarStore::new();
    let mut identity = vec![0f32; WIDTH * WIDTH].into_boxed_slice();
    for i in 0..WIDTH {
        identity[i * WIDTH + i] = 1.;
    }
    let w = TensorMut::from_slice_on(&identity, &[WIDTH, WIDTH], &device).await?;
    drop(identity);
    model.insert_parameter("weight", w)?;
    model.declare_held("weight", Held::entire(&[WIDTH, WIDTH]))?;
    let state = VarStore::new();
    let builder = VarBuilder::from_store(state.clone(), DType::F32, device.clone()).pp("optimizer");
    let options = AdamWOptions {
        moments: MomentPolicy::Dense,
        ..Default::default()
    };
    let adam = AdamW::<f32>::for_seat(
        model.parameters(),
        Default::default(),
        Default::default(),
        options,
        builder,
    )
    .await?;
    let seat = Seat::new(coord, model, state, adam)?;
    let mut trainer = Trainer::new(&world, vec![seat], &samples, 0, Position::default())?;

    // Repeat the same global data, whichever replica takes each row. Generation
    // and upload are setup, not part of the timed windows.
    let data = (rows.start * WIDTH..rows.end * WIDTH)
        .map(|i| (i % 251) as f32 / 251. - 0.5)
        .collect();
    let x = Tensor::from_vec(data, &[rows.len(), WIDTH])?.to_device(&device).await?;
    let timed = Rc::new(TimedSum {
        inner: world.exchange(),
        start: Cell::new(Instant::now()),
        local: Cell::new(None),
    });
    let each = async |at: &At<'_, f32>| -> Result<()> {
        timed.start.set(Instant::now());
        let inputs = at.inputs(|_| Ok(Some(x.clone())))?;
        let run = follow(&plan, at.coord(), at.pass(), &device, timed.clone(), inputs, block).await?;
        // The derivative of half the sum of squares is the output itself.
        let y = run.outputs()[0].clone().unwrap();
        at.backward(run, [Some(y)], 0).await
    };
    device.synchronize().await?;
    world.start().await?;
    let until = Position {
        version: (WARMUP + MEASURED) as u64,
        cursor: u64::MAX,
    };
    let mut local = Vec::new();
    let mut windows = Vec::new();
    loop {
        let start = Instant::now();
        let Some(step) = trainer.step(until, &plan, &each).await? else {
            break;
        };
        device.synchronize().await?;
        let elapsed = start.elapsed();
        ensure!(
            step.verdict == Decision::Commit && step.at.cursor == step.at.version * SAMPLES as u64,
            "timing requires every replica in every committed window"
        );
        let work = timed.local.take().context("expected a replica sum")?;
        if step.at.version > WARMUP as u64 {
            local.push(work);
            windows.push(elapsed);
        }
    }
    world.finish().await?;
    ensure!(windows.len() == MEASURED, "incomplete run");
    let median_ms = |times: &mut [Duration]| {
        times.sort_unstable();
        times[MEASURED / 2].as_secs_f64() * 1000.
    };
    println!(
        "replica {replica} {device:?}: {} samples, median of {MEASURED}: local {:.3} ms, window {:.3} ms",
        rows.len(),
        median_ms(&mut local),
        median_ms(&mut windows)
    );
    Ok(())
}

/// The block's only exchange is the sum of the weight gradient. Stop the
/// local clock with that gradient ready, *before* waiting for other replicas.
struct TimedSum {
    inner: Rc<dyn Exchange>,
    start: Cell<Instant>,
    local: Cell<Option<Duration>>,
}

impl Exchange for TimedSum {
    fn sum<'a>(
        &'a self,
        pass: u64,
        entry: u32,
        at: MeshCoord,
        axis: MeshAxis,
        term: &'a Tensor,
        landing: Landing<'a>,
    ) -> Option<LocalBoxFuture<'a, Result<Tensor>>> {
        let sum = self.inner.sum(pass, entry, at, axis, term, landing)?;
        Some(
            async move {
                term.device().synchronize().await?;
                self.local.set(Some(self.start.get().elapsed()));
                sum.await
            }
            .boxed_local(),
        )
    }

    fn send<'a>(&'a self, key: ExchangeKey, payload: &'a Tensor) -> LocalBoxFuture<'a, Result<()>> {
        self.inner.send(key, payload)
    }

    fn receive<'a>(&'a self, key: ExchangeKey, landing: Landing<'a>) -> LocalBoxFuture<'a, Result<Tensor>> {
        self.inner.receive(key, landing)
    }

    fn poison(&self, cause: &str) {
        self.inner.poison(cause);
    }
}
