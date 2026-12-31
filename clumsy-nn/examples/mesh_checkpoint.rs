//! Take two checkpoints of a matrix that the slices of a mesh hold in parts, restore the
//! second, and say what each stage took of time and of host memory.
//! Run with: cargo run --locked -p clumsy-nn --release --example mesh_checkpoint -- <directory> [parameters] [slices]
//! CPU is the default. For CUDA or HIP, enable the matching Cargo feature and set
//! CLUMSY_DEVICE to cuda(0) or hip(0).
//!
//! One process runs every coordinate of a mesh of one replica, one stage and `slices` slices.
//! Each seat holds its rows of an F32 matrix and the dense moments of its AdamW, so a
//! checkpoint holds three times the bytes of the parameters. No step is taken, so the
//! moments are zeros. `<directory>` is the lineage:
//! the run begins two epochs there, one that takes the checkpoints and one that resumes from
//! the second, and leaves the parts of both for the caller to remove.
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
    Parameter,
    Seat,
    Trainer,
};
use clumsy_nn::*;
use clumsy_tensor::StorageFormat;
use clumsy_tensor::mesh::{
    GradientPlacement,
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
    let parameter = Parameter {
        name: "weight".into(),
        dims: label.dims.clone(),
        dtype: label.format.value_dtype(),
        policy: ParameterPolicy::default(),
    }
    .place(
        label.layout.clone(),
        GradientPlacement::Via(label.layout.clone()),
        label.layout.clone(),
    )?;
    let mut seats = Vec::new();
    for (at, coord) in world.coords().iter().enumerate() {
        let model = VarStore::for_training()?;
        let rng = Rng::new(at as u64);
        parameter
            .load(*coord, &model, async |held| {
                init.tensor(&held.dims(), parameter.parameter().dtype, device, &rng)
                    .await
            })
            .await?;
        let kept = VarStore::new();
        let state = VarBuilder::from_store(kept.clone(), DType::F32, device.clone()).pp("optimizer");
        // Measure the dense three-tensor checkpoint, independent of the automatic moment policy.
        let options = AdamWOptions {
            moments: MomentPolicy::Dense,
            ..Default::default()
        };
        let optimizer = AdamW::<f32>::new_with_options(
            model.parameters(),
            AdamWConfig::default(),
            StepSchedules::default(),
            options,
            state,
        );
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

/// When the first part of the checkpoint in `directory` was begun, where the filesystem
/// says when a file was: the parts are written once every store is read.
fn begun(directory: &Path) -> Result<Option<SystemTime>> {
    let mut first: Option<SystemTime> = None;
    for entry in std::fs::read_dir(directory)? {
        let entry = entry?;
        if entry.file_name().to_string_lossy().ends_with(".safetensors") {
            let Ok(begun) = entry.metadata()?.created() else {
                return Ok(None);
            };
            first = Some(first.map_or(begun, |first| first.min(begun)));
        }
    }
    Ok(first)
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

    // No step is taken, but the slices still share a batch. The matrix's
    // row cut describes weight ownership, not a partition of the samples.
    let samples = ValueLabel {
        layout: MeshLayout::at(mesh, MeshCoord::ORIGIN)?.across(MeshAxis::Slice, Spread::Replica)?,
        dims: [1].into(),
        format: label.format,
    };
    let began = Instant::now();
    let world = World::enter(mesh, &device).await?;
    let init = Init::Normal { mean: 0., std: 0.02 };
    let lineage = Lineage::enter(&world, Some(&directory))?;
    let filled = seats(&world, &label, &device, init).await?;
    let mut trainer = Trainer::resume(&world, filled, &samples, 0, &lineage).await?;
    let held = sums(&trainer).await?;
    say("built", began.elapsed());

    // The first checkpoint is read into new host memory, and the second into the memory the
    // first was read into, unless this crate was built to release it.
    for memory in ["new memory", "the memory of the one before"] {
        println!("a checkpoint read into {memory}:");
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
        // The last sync of the parts is not told apart from their publication, so the two
        // are one stage here.
        let begun = begun(&parts)?;
        let stage = |name: &str, from: Option<SystemTime>, to: Option<SystemTime>| match from
            .zip(to)
            .and_then(|(from, to)| to.duration_since(from).ok())
        {
            Some(took) => println!("{name:<24} {:>9.3} s", took.as_secs_f64()),
            None => println!("{name:<24}   unknown"),
        };
        stage("read and hashed", Some(asked), begun);
        stage("written and published", begun, Some(told));
        say("taken, all of it", took);
    }
    drop(trainer.into_seats());
    world.finish().await?;

    // The next epoch of the lineage resumes from the checkpoint, into seats that hold zeros.
    let world = World::enter(mesh, &device).await?;
    let empty = seats(&world, &label, &device, Init::Zeros).await?;
    peak();
    let began = Instant::now();
    let lineage = Lineage::enter(&world, Some(&directory))?;
    let trainer = Trainer::resume(&world, empty, &samples, 0, &lineage).await?;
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
