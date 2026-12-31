//! Compare the same AdamW windows with ZeRO stages 1–3 and full replication.
//! Run under `clumsy-gang --gangs 2 --slots 1 --setting devices=cuda+hip`.
use std::{
    cell::Cell,
    process::ExitCode,
    rc::Rc,
    sync::Arc,
    time::Instant,
};

use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::mesh::{
    At,
    Decision,
    Parameter,
    Position,
    Seat,
    Trainer,
    held,
    inputs,
    replica_samples,
};
use clumsy_nn::{
    AdamW,
    AdamWOptions,
    MomentPolicy,
    ParameterPolicy,
    VarBuilder,
    VarStore,
};
use clumsy_runtime::gang;
use clumsy_tensor::mesh::{
    Declared,
    ExchangeEntry,
    GradientPlacement,
    InputBinding,
    MeshAxis::{
        Replica,
        Slice,
    },
    MeshCoord,
    MeshLayout,
    MeshValue,
    PieceMap,
    RegionOutput,
    SemanticPlan,
    Spread,
    Transition,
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

const SAMPLES: usize = 96;
const WIDTH: usize = 128;
const INNER: usize = 256;
const WARMUP: usize = 2;
const MEASURED: usize = 9;
const NAMES: [&str; 4] = ["scale", "gate", "up", "down"];
const SHAPES: [&[usize]; 4] = [&[WIDTH], &[INNER, WIDTH], &[INNER, WIDTH], &[WIDTH, INNER]];
const WIDTH_AXIS: [usize; 4] = [0, 1, 1, 0];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Replicated,
    Zero1,
    Zero2,
    Zero3,
}

async fn block([x, scale, gate, up, down]: [MeshValue; 5]) -> Result<[RegionOutput; 1]> {
    let hidden = x.mul(&scale).await?;
    let gated = hidden.linear(&gate).await?.silu().await?;
    let inner = gated.mul(&hidden.linear(&up).await?).await?;
    let sum = inner.linear_partial(&down).await?.all_reduce(Slice).await?;
    Ok([sum.add(&hidden).await?.into()])
}

async fn plan(samples: &ValueLabel, cut: &Arc<PieceMap>, mode: Mode) -> Result<Rc<SemanticPlan>> {
    let mesh = samples.layout.mesh();
    let mut inputs = vec![Declared::new(samples.clone(), false)];
    for (i, name) in NAMES.iter().enumerate() {
        let slice = if i == 0 {
            Spread::Replica
        } else {
            Spread::Shard {
                tensor_axis: 1 - WIDTH_AXIS[i],
                pieces: Arc::new(PieceMap::whole(INNER)),
            }
        };
        let compute = MeshLayout::at(mesh, MeshCoord::ORIGIN)?
            .across(Slice, slice)?
            .across(Replica, Spread::Replica)?;
        let dims = SHAPES[i].into();
        let weight = if mode != Mode::Replicated {
            let update = compute.clone().across(
                Replica,
                Spread::Shard {
                    tensor_axis: WIDTH_AXIS[i],
                    pieces: cut.clone(),
                },
            )?;
            let (storage, gradient) = match mode {
                Mode::Zero1 => (compute.clone(), GradientPlacement::Replicated { update }),
                Mode::Zero2 => (compute.clone(), GradientPlacement::Sharded { update }),
                Mode::Zero3 => (update.clone(), GradientPlacement::Via(update)),
                Mode::Replicated => unreachable!(),
            };
            Parameter {
                name: (*name).into(),
                dims,
                dtype: DType::F32,
                policy: ParameterPolicy::default(),
            }
            .place(storage, gradient, compute)?
            .declared()
        } else {
            Declared {
                label: ValueLabel {
                    layout: compute.clone(),
                    dims,
                    format: samples.format,
                },
                tracked: true,
                binding: Some(InputBinding {
                    name: (*name).into(),
                    gradient: GradientPlacement::Via(compute.clone()),
                    compute,
                }),
            }
        };
        inputs.push(weight);
    }
    let inputs: [_; 5] = inputs.try_into().unwrap();
    Ok(Rc::new(dry_run(mesh, inputs, block).await?))
}

fn bytes(store: &VarStore) -> usize {
    store
        .info()
        .iter()
        .map(|info| info.shape.iter().product::<usize>() * info.dtype.size_in_bytes())
        .sum()
}

// Generate only this seat's elements. Use the same indices to compare the
// replicated result with the local shard, outside the measured windows.
fn indices(i: usize, width: std::ops::Range<usize>) -> impl Iterator<Item = usize> {
    let stride: usize = SHAPES[i][WIDTH_AXIS[i] + 1..].iter().product();
    (0..SHAPES[i].iter().product()).filter(move |at| width.contains(&((at / stride) % WIDTH)))
}

async fn train(
    world: &World,
    device: &Device,
    plan: &Rc<SemanticPlan>,
    x: &Tensor,
    shard: std::ops::Range<usize>,
    mode: Mode,
) -> Result<Vec<[Box<[f32]>; 4]>> {
    let coord = world.coords()[0];
    let model = VarStore::new();
    let width = if mode == Mode::Zero3 { shard.clone() } else { 0..WIDTH };
    for (i, name) in NAMES.iter().enumerate() {
        let part = held(&plan.values()[i + 1].label, coord)?;
        let data: Box<_> = indices(i, width.clone())
            .map(|at| {
                let wave = ((at as f32 * 0.37) + i as f32).sin();
                if i == 0 { 1. + wave * 0.1 } else { wave * 0.03 }
            })
            .collect();
        model.insert_parameter(name, TensorMut::from_slice_on(&data, &part.dims(), device).await?)?;
        model.declare_held(name, part)?;
    }
    let state = VarStore::new();
    let builder = VarBuilder::from_store(state.clone(), DType::F32, device.clone()).pp("optimizer");
    let options = AdamWOptions {
        moments: MomentPolicy::Dense,
        ..Default::default()
    };
    let adam = AdamW::<f32>::for_mesh(
        model.parameters(),
        Default::default(),
        Default::default(),
        options,
        builder,
        plan,
        coord,
    )
    .await?;
    let seat = Seat::new(coord, model, state, adam)?;
    let mut trainer = Trainer::new(world, vec![seat], &plan.values()[0].label, 0, Position::default())?;
    let gradients = Cell::new(0);
    let each = async |at: &At<'_, f32>| -> Result<()> {
        let inputs = at.inputs(|_| Ok(Some(x.clone())))?;
        let run = follow(plan, coord, at.pass(), device, world.exchange(), inputs, block).await?;
        let seed = run.outputs().clone(); // derivative of half the squared norm
        at.backward(run, seed, u64::MAX).await?;
        let bytes = at.gradient_bytes();
        gradients.set(bytes.gpu + bytes.host);
        Ok(())
    };
    let until = Position {
        version: (WARMUP + MEASURED) as u64,
        cursor: u64::MAX,
    };
    let mut windows = Vec::with_capacity(MEASURED);
    device.synchronize().await?;
    loop {
        let start = Instant::now();
        let Some(step) = trainer.step(until, plan, &each).await? else {
            break;
        };
        device.synchronize().await?;
        let elapsed = start.elapsed();
        ensure!(
            step.verdict == Decision::Commit && step.at.cursor == step.at.version * SAMPLES as u64,
            "expected a full committed window"
        );
        if step.at.version > WARMUP as u64 {
            windows.push(elapsed);
        }
    }
    ensure!(windows.len() == MEASURED, "incomplete run");
    windows.sort_unstable();
    let seat = &trainer.seats()[0];
    let parameters = bytes(seat.model());
    let per_column = (1 + 3 * INNER) * size_of::<f32>();
    let owned = if mode == Mode::Replicated { WIDTH } else { shard.len() };
    let reduced = if mode == Mode::Zero1 { WIDTH } else { owned };
    ensure!(parameters == per_column * width.len(), "unexpected weight size");
    ensure!(
        gradients.get() == per_column * reduced,
        "unexpected prepared gradient size"
    );
    ensure!(bytes(seat.state()) == 2 * per_column * owned, "unexpected moment size");
    println!(
        "{} {device:?} {mode:?}: parameter/gradient/AdamW bytes {parameters}/{}/{}, median window {:.3} ms",
        coord.index(Replica),
        gradients.get(),
        bytes(seat.state()),
        windows[MEASURED / 2].as_secs_f64() * 1000.
    );

    // Inspect the actual reduced gradients on the final model. This extra
    // window has the same mean-loss seeds but never steps or enters the timer.
    let window = if world.opens() {
        world.open(until.version, &[]).await?
    } else {
        world.opened().await?.context("missing comparison window")?
    };
    let fed = inputs(plan, coord, seat.model(), |_| Ok(Some(x.clone())))?;
    let run = follow(plan, coord, window.number, device, world.exchange(), fed, block).await?;
    let seed = run.outputs()[0]
        .as_ref()
        .context("missing output")?
        .detach()
        .affine(1. / SAMPLES as f32, 0f32)
        .await?;
    let back = run.backward([Some(seed)]).await?;
    let outcome = world
        .close(&window, until.version, gang::Finding::Veto, &[], async |_| {
            Ok(Vec::new())
        })
        .await?;
    ensure!(outcome.verdict == gang::Verdict::Skip, "incomplete comparison");

    let host = async |tensor: &Tensor| -> Result<Box<[f32]>> {
        let host = tensor.to_device(&Device::Cpu).await?;
        Ok(Box::from(&*host.as_slice::<f32>()?))
    };
    let mut result = Vec::new();
    for (name, gradient) in NAMES.into_iter().zip(&back[1..]) {
        ensure!(
            seat.optimizer().parameter_update_count(name)? == until.version,
            "missed update"
        );
        let (m, v) = seat.optimizer().moments(name)?;
        result.push([
            host(&seat.model().get(name)?).await?,
            host(gradient.as_ref().context("missing gradient")?).await?,
            host(m).await?,
            host(v).await?,
        ]);
    }
    Ok(result)
}

async fn compare() -> Result<()> {
    let job = gang::arrive()?.context("run under clumsy-gang")?;
    ensure!(job.gangs == 2 && job.gang.slots == 1, "use --gangs 2 --slots 1");
    let me = job.gang.gang as usize;
    let device = match job.job.get("devices") {
        None => Device::Cpu,
        Some(names) => names
            .split('+')
            .nth(me)
            .context("name both devices")?
            .parse::<DeviceSelector>()?
            .open_with_env_images()?,
    };
    let mesh = clumsy_tensor::mesh::MeshShape::new(2, 1, 1)?;
    let world = World::enter(mesh, &device).await?;
    let pieces = Arc::new(replica_samples(&job, SAMPLES)?);
    let rows = pieces.range(me).unwrap();
    let samples = ValueLabel {
        layout: MeshLayout::at(mesh, MeshCoord::ORIGIN)?
            .across(Slice, Spread::Replica)?
            .across(Replica, Spread::Shard { tensor_axis: 0, pieces })?,
        dims: [SAMPLES, WIDTH].into(),
        format: StorageFormat::Dense(DType::F32),
    };
    let cut = Arc::new(PieceMap::from_shares(WIDTH, &[3, 1])?);
    let shard = cut.range(me).unwrap();
    let full = plan(&samples, &cut, Mode::Replicated).await?;
    world.agree(&full).await?;
    let mut splits = Vec::new();
    for mode in [Mode::Zero1, Mode::Zero2, Mode::Zero3] {
        let split = plan(&samples, &cut, mode).await?;
        let gathers = split
            .forward_entries()
            .iter()
            .filter(|e| matches!(e, ExchangeEntry::Gather { .. }));
        let scatters = split.backward_entries().iter().filter(|e| {
            matches!(
                e,
                ExchangeEntry::Backward {
                    transition: Transition::ReduceScatter { axis: Replica, .. },
                    ..
                }
            )
        });
        ensure!(
            gathers.count() == if mode == Mode::Zero3 { NAMES.len() } else { 0 },
            "unexpected weight gather count"
        );
        ensure!(
            scatters.count() == if mode == Mode::Zero1 { 0 } else { NAMES.len() },
            "unexpected reduce-scatter count"
        );
        world.agree(&split).await?;
        splits.push((mode, split));
    }
    let data = (rows.start * WIDTH..rows.end * WIDTH)
        .map(|i| (i % 251) as f32 / 251. - 0.5)
        .collect();
    let x = Tensor::from_vec(data, &[rows.len(), WIDTH])?.to_device(&device).await?;
    world.start().await?;
    let reference = train(&world, &device, &full, &x, shard.clone(), Mode::Replicated).await?;
    for (mode, split) in splits {
        let local = train(&world, &device, &split, &x, shard.clone(), mode).await?;
        let mut largest = [0f32; 4];
        for (i, (part, whole)) in local.iter().zip(&reference).enumerate() {
            for (field, (part, whole)) in part.iter().zip(whole).enumerate() {
                let full = (field == 0 && mode != Mode::Zero3) || (field == 1 && mode == Mode::Zero1);
                let width = if full { 0..WIDTH } else { shard.clone() };
                let mut values = part.iter();
                for j in indices(i, width) {
                    let a = values.next().context("short local state")?;
                    let b = whole[j];
                    ensure!(a.is_finite() && b.is_finite(), "non-finite state");
                    largest[field] = largest[field].max((a - b).abs());
                }
                ensure!(values.next().is_none(), "long local state");
            }
        }
        println!(
            "replica {me}: {mode:?}, {} samples, updates {shard:?}, max |Δ| [weight, gradient, first, second]: {largest:?}",
            rows.len()
        );
    }
    world.finish().await
}

fn main() -> ExitCode {
    clumsy_tensor::block_on(async { leave(compare().await) })
}
