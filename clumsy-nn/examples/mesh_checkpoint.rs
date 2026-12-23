//! Take a checkpoint of a matrix that the slices of a mesh hold in parts, restore it, and say
//! what each stage took of time and of host memory.
//! Run with: cargo run --locked -p clumsy-nn --release --example mesh_checkpoint -- <directory> [parameters] [slices]
//! CPU is the default. For CUDA or HIP, enable the matching Cargo feature and set
//! CLUMSY_DEVICE to cuda(0) or hip(0).
//!
//! One process runs every coordinate of a mesh of one replica, one stage and `slices` slices.
//! Each seat holds its rows of an F32 matrix and the dense moments of its AdamW, so a
//! checkpoint holds three times the bytes of the parameters. `<directory>` is the lineage:
//! the run begins two epochs there, one that takes the checkpoint and one that resumes from
//! it, and leaves the parts for the caller to remove.
use std::path::{
    Path,
    PathBuf,
};
use std::sync::Arc;
use std::time::{
    Duration,
    Instant,
    SystemTime,
};

use anyhow::Context;
use clumsy_nn::mesh::{
    Checkpoint,
    Lineage,
    Seat,
    Trainer,
};
use clumsy_nn::*;
use clumsy_tensor::StorageFormat;
use clumsy_tensor::mesh::{
    MeshAxis,
    MeshCoord,
    MeshLayout,
    MeshShape,
    PieceMap,
    Spread,
    ValueLabel,
    World,
};

/// The columns of the matrix.
const WIDTH: usize = 1024;
/// How long the parts may take to write.
const WITHIN: Duration = Duration::from_secs(3600);

/// The most host memory this process has held since the last call, in MiB, where the
/// system says.
fn peak() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let held = status.lines().find_map(|line| line.strip_prefix("VmHWM:"))?;
    let kib: u64 = held.split_whitespace().next()?.parse().ok()?;
    // The next peak counts from what the process holds now.
    std::fs::write("/proc/self/clear_refs", "5").ok()?;
    Some(kib / 1024)
}

fn say(stage: &str, took: Duration) {
    let held = peak().map_or_else(|| "unknown".to_owned(), |peak| format!("{peak} MiB"));
    println!("{stage:<24} {:>9.3} s   peak host memory {held}", took.as_secs_f64());
}

/// The label of a matrix of `rows` rows that the slices of `mesh` cut along its rows.
fn label(mesh: MeshShape, rows: usize) -> Result<ValueLabel> {
    let slices = mesh.extent(MeshAxis::Slice);
    let mut layout = MeshLayout::at(mesh, MeshCoord::ORIGIN)?;
    if slices > 1 {
        let cuts: Vec<usize> = (1..slices as usize)
            .map(|slice| rows * slice / slices as usize)
            .collect();
        let holders: Vec<u32> = (0..slices).collect();
        let pieces = Arc::new(PieceMap::new(rows, 1, &cuts, &holders, slices)?);
        layout = layout.across(MeshAxis::Slice, Spread::Shard { tensor_axis: 0, pieces })?;
    }
    Ok(ValueLabel {
        layout,
        dims: [rows, WIDTH].into(),
        format: StorageFormat::Dense(DType::F32),
    })
}

/// A seat for each coordinate of `world`, which holds its part of the matrix `label` on
/// `device`, drawn as `init` says, with the moments of an AdamW over it.
async fn seats(world: &World, label: &ValueLabel, device: &Device, init: Init) -> Result<Vec<Seat<f32>>> {
    let mut seats = Vec::new();
    for (at, coord) in world.coords().iter().enumerate() {
        let held = clumsy_nn::mesh::held(label, *coord)?;
        let model = VarStore::new();
        let variables = VarBuilder::from_store(model.clone(), DType::F32, device.clone()).with_rng(Rng::new(at as u64));
        variables.get_with_hints(&held.dims(), "weight", init).await?;
        model.declare_held("weight", held)?;
        let kept = VarStore::new();
        let state = VarBuilder::from_store(kept.clone(), DType::F32, device.clone()).pp("optimizer");
        let schedules = StepSchedules::default();
        let optimizer = AdamW::<f32>::new_scheduled(model.parameters(), AdamWConfig::default(), schedules, state);
        seats.push(Seat::new(*coord, model, kept, optimizer.await?)?);
    }
    Ok(seats)
}

/// The sum of every element the seats of `trainer` hold of the matrix, each seat's on its
/// device.
async fn sums(trainer: &Trainer<'_, f32>) -> Result<Vec<f32>> {
    let mut sums = Vec::new();
    for seat in trainer.seats() {
        let sum = seat.model().get("weight")?.sum(.., false).await?;
        sums.push(sum.to_device(&Device::Cpu).await?.as_slice::<f32>()?[0]);
    }
    Ok(sums)
}

/// When the first part of the checkpoint in `directory` was begun and when the last was
/// written: the parts are written once every store is read, and published once written.
fn written(directory: &Path) -> Result<(SystemTime, SystemTime)> {
    let mut times = Vec::new();
    for entry in std::fs::read_dir(directory)? {
        let entry = entry?;
        if entry.file_name().to_string_lossy().ends_with(".safetensors") {
            let metadata = entry.metadata()?;
            times.push((metadata.created()?, metadata.modified()?));
        }
    }
    let begun = times.iter().map(|times| times.0).min();
    let ended = times.iter().map(|times| times.1).max();
    begun.zip(ended).context("the checkpoint has no parts")
}

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let device = Device::from_env()?;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = "usage: mesh_checkpoint <directory> [parameters] [slices]";
    let directory = PathBuf::from(args.first().context(usage)?);
    let parameters: usize = args.get(1).map_or(Ok(1 << 20), |count| count.parse()).context(usage)?;
    let slices: u32 = args.get(2).map_or(Ok(2), |count| count.parse()).context(usage)?;
    let rows = parameters.div_ceil(WIDTH).max(slices as usize);
    let mesh = MeshShape::new(1, 1, slices)?;
    let label = label(mesh, rows)?;
    println!(
        "{} parameters in F32 over {slices} slices on {device:?}: {} bytes in the two stores of every seat together",
        rows * WIDTH,
        rows * WIDTH * 12
    );

    // No step is taken here, so what the driver counts as samples is of no matter: the rows
    // of the matrix stand in for them.
    let began = Instant::now();
    let world = World::enter(mesh).await?;
    let init = Init::Normal { mean: 0., std: 0.02 };
    let lineage = Lineage::enter(&world, Some(&directory))?;
    let mut trainer = Trainer::resume(&world, seats(&world, &label, &device, init).await?, &label, 0, &lineage).await?;
    let held = sums(&trainer).await?;
    say("built", began.elapsed());

    let (began, asked) = (Instant::now(), SystemTime::now());
    let saved = trainer
        .checkpoint(WITHIN)
        .await?
        .context("a process alone takes its checkpoint")?;
    let (took, told) = (began.elapsed(), SystemTime::now());
    let token = saved
        .kept
        .map_err(|cause| anyhow::anyhow!("the checkpoint has no mark: {cause}"))?;
    let taken = Checkpoint::latest(&directory)?.context("the lineage has no checkpoint")?;
    anyhow::ensure!(
        *taken.token() == *token,
        "the lineage holds another checkpoint than this run took"
    );
    let parts = lineage
        .directory()
        .join(format!("checkpoint-{}-{}", taken.epoch(), taken.window()));
    let (begun, ended) = written(&parts)?;
    let between = |from: SystemTime, to: SystemTime| to.duration_since(from).unwrap_or_default();
    println!(
        "read, hashed, serialized {:>9.3} s",
        between(asked, begun).as_secs_f64()
    );
    println!(
        "written                  {:>9.3} s",
        between(begun, ended).as_secs_f64()
    );
    println!("published                {:>9.3} s", between(ended, told).as_secs_f64());
    say("taken, all of it", took);
    drop(trainer.into_seats());
    world.finish().await?;

    // The next epoch of the lineage resumes from the checkpoint, into seats that hold zeros.
    let world = World::enter(mesh).await?;
    let empty = seats(&world, &label, &device, Init::Zeros).await?;
    peak();
    let began = Instant::now();
    let lineage = Lineage::enter(&world, Some(&directory))?;
    let trainer = Trainer::resume(&world, empty, &label, 0, &lineage).await?;
    say("restored", began.elapsed());
    anyhow::ensure!(lineage.base().is_some(), "the epoch resumed from no checkpoint");
    let restored = sums(&trainer).await?;
    anyhow::ensure!(
        held.iter()
            .zip(&restored)
            .all(|(held, restored)| held.to_bits() == restored.to_bits()),
        "the seats hold other sums than before: {held:?} and {restored:?}"
    );
    println!("every seat holds the sum it held: {restored:?}");
    drop(trainer.into_seats());
    world.finish().await
}
