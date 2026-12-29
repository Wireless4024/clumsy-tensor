//! Compare the same AdamW windows with ZeRO-3 and replicated weights.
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

async fn block([x, scale, gate, up, down]: [MeshValue; 5]) -> Result<[RegionOutput; 1]> {
    let hidden = x.mul(&scale).await?;
    let gated = hidden.linear(&gate).await?.silu().await?;
    let inner = gated.mul(&hidden.linear(&up).await?).await?;
    let sum = inner.linear_partial(&down).await?.all_reduce(Slice).await?;
    Ok([sum.add(&hidden).await?.into()])
}

async fn plan(samples: &ValueLabel, cut: Option<&Arc<PieceMap>>) -> Result<Rc<SemanticPlan>> {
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
        let weight = if let Some(pieces) = cut {
            let storage = compute.clone().across(
                Replica,
                Spread::Shard {
                    tensor_axis: WIDTH_AXIS[i],
                    pieces: pieces.clone(),
                },
            )?;
            Parameter {
                name: (*name).into(),
                dims,
                dtype: DType::F32,
                policy: ParameterPolicy::default(),
            }
            .place(storage.clone(), Some(storage), compute)?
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
                    gradient: Some(compute.clone()),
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
    zero: bool,
) -> Result<Vec<f32>> {
    let coord = world.coords()[0];
    let model = VarStore::new();
    let width = if zero { shard.clone() } else { 0..WIDTH };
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
    let adam = AdamW::<f32>::for_seat(
        model.parameters(),
        Default::default(),
        Default::default(),
        options,
        builder,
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
    let mode = if zero { "ZeRO-3" } else { "replicated" };
    let parameters = bytes(seat.model());
    ensure!(gradients.get() == parameters, "unexpected prepared gradient size");
    println!(
        "{} {device:?} {mode}: parameter/gradient/AdamW bytes {parameters}/{}/{}, median window {:.3} ms",
        coord.index(Replica),
        gradients.get(),
        bytes(seat.state()),
        windows[MEASURED / 2].as_secs_f64() * 1000.
    );

    let mut result = Vec::new();
    for (i, name) in NAMES.iter().enumerate() {
        let (m, v) = seat.optimizer().moments(name)?;
        for tensor in [&seat.model().get(name)?, m, v] {
            let host = tensor.to_device(&Device::Cpu).await?;
            let data = host.as_slice::<f32>()?;
            if zero {
                result.extend_from_slice(&data);
            } else {
                result.extend(indices(i, shard.clone()).map(|j| data[j]));
            }
        }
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
    let split = plan(&samples, Some(&cut)).await?;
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
        gathers.count() == NAMES.len() && scatters.count() == NAMES.len(),
        "expected a gather and a reduce-scatter for every weight"
    );
    let full = plan(&samples, None).await?;
    world.agree(&split).await?;
    world.agree(&full).await?;
    let data = (rows.start * WIDTH..rows.end * WIDTH)
        .map(|i| (i % 251) as f32 / 251. - 0.5)
        .collect();
    let x = Tensor::from_vec(data, &[rows.len(), WIDTH])?.to_device(&device).await?;
    world.start().await?;
    let local = train(&world, &device, &split, &x, shard.clone(), true).await?;
    let reference = train(&world, &device, &full, &x, shard, false).await?;
    world.finish().await?;
    ensure!(local.len() == reference.len(), "different state sizes");
    let mut largest = 0f32;
    for (a, b) in local.iter().zip(&reference) {
        ensure!(a.is_finite() && b.is_finite(), "non-finite state");
        largest = largest.max((a - b).abs());
    }
    println!(
        "replica {me}: {} samples, max |Δ| over {} weight and moment elements: {largest:e}",
        rows.len(),
        local.len()
    );
    Ok(())
}

fn main() -> ExitCode {
    clumsy_tensor::block_on(async { leave(compare().await) })
}
