//! The step driver of a mesh program, in a process alone and in the gangs of a job.
use std::alloc::{
    GlobalAlloc,
    Layout,
    System,
};
use std::cell::RefCell;
use std::ops::Range;
use std::path::PathBuf;
use std::process::{
    Command,
    Stdio,
};
use std::rc::Rc;
use std::sync::atomic::{
    AtomicBool,
    AtomicU64,
    AtomicUsize,
    Ordering,
};
use std::sync::{
    Arc,
    Mutex,
    PoisonError,
};
use std::time::{
    Duration,
    Instant,
};

use clumsy_nn::mesh::{
    At,
    Checkpoint,
    Decision,
    Lineage,
    Log,
    Position,
    Seat,
    Trainer,
    log_path,
};
use clumsy_nn::*;
use clumsy_runtime::gang::{
    Base,
    End,
    Entries,
    Fabric,
    Hold,
    Job,
    Ledger,
    arrive,
    launch,
    release,
};
use clumsy_runtime::time::sleep;
use clumsy_tensor::mesh::{
    ExchangeEntry,
    GradientPlacement,
    MeshCoord,
    MeshLayout,
    MeshShape,
    PieceMap,
    SemanticPlan,
    Spread,
    ValueId,
    ValueLabel,
    World,
    dry_run,
    exit_status,
    follow,
    leaving,
};
use futures_util::future::try_join_all;
use serde::{
    Deserialize,
    Serialize,
};
use sha2::{
    Digest as _,
    Sha256,
};

#[path = "common/full_rank.rs"]
mod full_rank;
#[path = "common/mesh_block.rs"]
mod mesh_block;
use mesh_block::*;

/// Four committed windows. No run here comes near the cursor: it ends a run that would never
/// commit again.
const UNTIL: Position = Position {
    version: 4,
    cursor: 600,
};

/// How long a member waits for what its job is set up to bring: a mark, or a gang that asks
/// to be taken back. A job that does not bring it fails its test and does not hang it.
const AWAITED: Duration = Duration::from_secs(60);

/// The system's allocator, which holds up the thread that asks it for a marked number of
/// bytes, once. A checkpoint copies each value it reads into as many bytes as the value
/// has, so a value of a size nothing else in a run has makes its read take as long as a
/// test likes, on the thread that reads it.
struct Lingering;

/// The number of bytes that is marked, or zero, which nobody asks for.
static MARKED_BYTES: AtomicUsize = AtomicUsize::new(0);
/// How many milliseconds the thread that asks for them is held up.
static LINGERS: AtomicU64 = AtomicU64::new(0);
/// Whether a thread was held up since this process began.
static LINGERED: AtomicBool = AtomicBool::new(false);

/// The elements of the value a process that [lingers](Asked::lingers) holds beside what it
/// trains.
const MARKED: usize = 4099;

impl Lingering {
    /// Hold up, for `lasts`, the next thread that asks for `bytes` bytes.
    fn arm(bytes: usize, lasts: Duration) {
        LINGERS.store(lasts.as_millis() as u64, Ordering::SeqCst);
        MARKED_BYTES.store(bytes, Ordering::SeqCst);
    }

    fn asked(bytes: usize) {
        if bytes == MARKED_BYTES.load(Ordering::Relaxed) && MARKED_BYTES.swap(0, Ordering::SeqCst) == bytes {
            std::thread::sleep(Duration::from_millis(LINGERS.load(Ordering::SeqCst)));
            LINGERED.store(true, Ordering::SeqCst);
        }
    }
}

// SAFETY: every call is handed to the system's allocator as it came.
unsafe impl GlobalAlloc for Lingering {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        Self::asked(layout.size());
        // SAFETY: the caller keeps the contract of the system's allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        Self::asked(layout.size());
        // SAFETY: the caller keeps the contract of the system's allocator.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // SAFETY: the caller keeps the contract of the system's allocator.
        unsafe { System.realloc(pointer, layout, size) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: the caller keeps the contract of the system's allocator.
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Lingering = Lingering;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Zero {
    One,
    Two,
    Three,
}

/// What a run is asked for beside training.
#[derive(Clone, Default)]
struct Asked {
    /// The samples whose values are not numbers.
    poison: Range<u64>,
    /// The window in which the loss that is said is not a number.
    lossless: Option<u64>,
    /// Whether the last parameter goes unnamed in the row.
    forgets: bool,
    /// Give each gang its own rows of the scale instead of a copy.
    shard_scale: bool,
    /// Split updates independently of samples, optionally gradients and weights too.
    zero: Option<Zero>,
    /// The learning rate of the optimizer at the last coordinate before its first step and
    /// after it. The others take 1e-2 at every step.
    rates: Option<[f64; 2]>,
    /// Whether the optimizer at the last coordinate has taken a step before the run.
    ahead: bool,
    /// The epoch, the replica and the window of each kill of the last slice of a replica.
    dies: Vec<(u64, u32, u64)>,
    /// Kill after the last reduction instead of before the forward pass.
    after_backward: bool,
    /// The epoch, the replica and the slice of the process that is killed where it would take
    /// the checkpoint of a version, or else once it has taken it.
    falls: Option<(u64, u32, u32, u64, bool)>,
    /// The directory of the lineage a run keeps its windows and its checkpoints in.
    log: Option<PathBuf>,
    /// The versions at which every process takes a checkpoint, once a step has reached each.
    checkpoints: Vec<u64>,
    /// Whether only the process that opens the windows asks for the checkpoints.
    leads: bool,
    /// How many milliseconds a process has for the checkpoint a gang is taken back on, when
    /// the driver takes gangs back. The process that opens the windows then waits, after a
    /// window that comes out void, until as many gangs ask as that window lost.
    admits: Option<u64>,
    /// Whether this process waits, before its first step, for a checkpoint of its lineage to
    /// be marked, and cuts the parts of that checkpoint short.
    spoils: bool,
    /// Whether this process passes the point `the.restore` before its first step. A job
    /// that holds it there keeps it from the window that takes its gang back, as a restore
    /// that is slow in one slot would.
    slow: bool,
    /// The version before whose checkpoint the next epoch of the lineage begins, as it does
    /// when another launcher is given the directory. The process that opens the windows
    /// begins it.
    followed: Option<u64>,
    /// What each coordinate holds beside what is trained.
    odd: Option<Odd>,
    /// How many milliseconds the read of one value takes when the process takes a checkpoint:
    /// every coordinate holds one value more, of [`MARKED`] elements, and the thread that
    /// copies it for the checkpoint is [held up](Lingering) that long.
    lingers: Option<u64>,
    /// Whether the stores say nothing of what their values are parts of.
    undescribed: bool,
    /// Whether the model of every coordinate holds a value more that is encoded and described
    /// as held of a value, which no checkpoint cuts.
    encoded: bool,
    /// Whether the record of the epoch is gone from the lineage before the run enters it.
    unrecorded: bool,
    /// Whether the directory of the lineage is gone before the driver starts its log there.
    unlogged: bool,
    /// The sample a driver that keeps nothing starts at.
    starts: Option<u64>,
    /// A cut from the job's shares or one supplied by hand.
    samples: Option<Arc<PieceMap>>,
    /// Whether the driver is told of other counts of samples than the row was derived for.
    miscounts: bool,
    /// The device every coordinate of the process holds its values on and computes on, which
    /// is the CPU unless one is named.
    device: Option<Device>,
    shows: Shows,
}

/// One more value in the model store of every coordinate, which no optimizer updates.
#[derive(Clone, Copy, PartialEq)]
enum Odd {
    /// A value nobody describes, held alike everywhere.
    Same,
    /// A value nobody describes, held alike everywhere, that one slice knows by another name.
    Known,
    /// One slice's alias is another slice's canonical name for a different value.
    Shadow,
    /// A value nobody describes, of which each slice holds another.
    Slices,
    /// A value nobody describes, of which each replica holds another.
    Replicas,
    /// A value every coordinate describes as the same part of a longer one.
    Short,
}

/// What a run leaves of each parameter at each coordinate.
#[derive(Clone, Copy, Default, PartialEq)]
enum Shows {
    /// Its values after the run.
    #[default]
    Parameters,
    /// Its first moment after the run.
    Moments,
    /// The first forward pass and both stores after every decision, including failed windows.
    Windows,
    /// Its cotangent in the first window, followed with no driver: each replica takes the
    /// samples from its first number to its second, or none, and the seeds are the mean over
    /// all that are taken.
    ByHand(&'static [Option<[u64; 2]>]),
}

/// `tensor` on `device`. A tensor that is there already stays the one it is.
async fn on(tensor: &Tensor, device: &Device) -> Result<Tensor> {
    match (tensor.device(), device) {
        (clumsy_tensor::DeviceRef::Cpu, Device::Cpu) => Ok(tensor.clone()),
        _ => tensor.to_device(device).await,
    }
}

/// `values` of dims `dims` as elements of `T` on `device`.
async fn placed<T: Real>(values: &[f64], dims: &[usize], device: &Device) -> Result<TensorMut> {
    let values: Vec<T> = values.iter().map(|value| T::of(*value)).collect();
    TensorMut::from_slice_on(&values, dims, device).await
}

/// The elements of `value` as `f64`, read from the device that holds it.
async fn host<T: Real>(value: &Tensor) -> Result<Vec<f64>> {
    read::<T>(&on(value, &Device::Cpu).await?)
}

/// The elements of `value`, each as the bits of the `f64` that equals it.
async fn bits<T: Real>(value: &Tensor) -> Result<Vec<u64>> {
    Ok(host::<T>(value).await?.iter().map(|value| value.to_bits()).collect())
}

/// What one coordinate holds of one value: the store and the name of the value, the places in
/// the whole value of the elements its tensor lists, and their bits.
type Value = (String, String, Vec<usize>, Vec<u64>);

/// What a run leaves: the number, verdict, position and loss of each window, and the bits of
/// what it [shows](Shows) of each parameter at each coordinate the process runs.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Left {
    settled: Vec<(u64, Decision, Position, Option<(u64, u64)>)>,
    parameters: Vec<Vec<u64>>,
    outputs: Vec<(Range<u64>, Vec<u64>)>,
    /// The window and the position of each checkpoint, with its token or why it has none.
    saved: Vec<(u64, Position, core::result::Result<String, String>)>,
    /// Every value of both stores at each coordinate the process runs: once an epoch has
    /// restored its base, and after each checkpoint.
    held: Vec<Vec<Vec<Value>>>,
}

/// The places in a whole value of the elements `held` lists, in the order its tensor does.
fn places(held: &Held) -> Vec<usize> {
    let count: usize = held.whole().iter().product();
    let all: Vec<f64> = (0..count).map(|at| at as f64).collect();
    part(&all, held).into_iter().map(|at| at as usize).collect()
}

/// Every value of both stores of each seat of `trainer`, in the order of the stores.
async fn holds<T: Real>(trainer: &Trainer<'_, T>) -> Result<Vec<Vec<Value>>> {
    let mut seats = Vec::new();
    for seat in trainer.seats() {
        let mut values = Vec::new();
        for (store, kept) in [("model", seat.model()), ("state", seat.state())] {
            for info in kept.info() {
                let bits = bits::<T>(&kept.get(&info.name)?).await?;
                let places = info.held.as_ref().map_or_else(|| (0..bits.len()).collect(), places);
                values.push((store.to_owned(), info.name.to_string(), places, bits));
            }
        }
        seats.push(values);
    }
    Ok(seats)
}

/// Each range contributes once, in first-holder order.
fn digest(parts: &[&Vec<Value>]) -> String {
    let hex = |bytes: &[u8]| bytes.iter().map(|byte| format!("{byte:02x}")).collect::<String>();
    let mut all = Sha256::new();
    let mut written = std::collections::BTreeSet::new();
    for part in parts {
        let mut one = Sha256::new();
        for (store, name, places, bits) in part.iter() {
            if !written.insert((store, name, places)) {
                continue;
            }
            let bytes: Vec<u8> = bits.iter().flat_map(|bits| bits.to_le_bytes()).collect();
            let hash = twox_hash::XxHash3_128::oneshot(&bytes).to_be_bytes();
            for text in [store, name, &hex(&hash)] {
                one.update(text.as_bytes());
                one.update([0]);
            }
        }
        all.update(one.finalize());
    }
    hex(&all.finalize())
}

/// Leave as a process that is killed does.
fn die() -> ! {
    let kill = Command::new("kill")
        .args(["-KILL", &std::process::id().to_string()])
        .status();
    kill.expect("this host has a `kill`");
    std::thread::sleep(Duration::from_secs(10));
    panic!("the member outlived its kill");
}

/// Train [`block`] in `world` up to `until` in elements of `T`, on samples that are a function
/// of their place in the data, or run the windows of each log of `replay` again, one log after
/// the other.
async fn train<T: Real>(world: &World, asked: &Asked, until: Position, replay: Vec<Log<T>>) -> Result<Left> {
    let mesh = world.mesh();
    let device = asked.device.clone().unwrap_or(Device::Cpu);
    let holders = |extent: u32| (0..extent).collect::<Vec<_>>();
    let (replicas, slices) = (mesh.extent(REPLICA), mesh.extent(SLICE));
    // An axis of one holder is left whole.
    let cut = |extent: u32, cuts: &'static [usize]| if extent == 1 { &[][..] } else { cuts };
    let pieces = |cuts| PieceMap::new(SAMPLES, 1, cut(replicas, cuts), &holders(replicas), replicas);
    let samples = match &asked.samples {
        Some(map) => map.clone(),
        None => Arc::new(pieces(if replicas == 2 { &[2] } else { &[1, 3] })?),
    };
    let inner = Arc::new(PieceMap::new(INNER, 1, cut(slices, &[2]), &holders(slices), slices)?);
    // What the driver is told the replicas take, which a program may get wrong.
    let counted = match asked.miscounts {
        true => Some(labels(mesh, &Arc::new(pieces(&[2, 3])?), &inner, T::DTYPE)[0].clone()),
        false => None,
    };
    let labels = labels(mesh, &samples, &inner, T::DTYPE);
    let counted = counted.unwrap_or_else(|| labels[0].clone());
    let mut declared = replicated(&labels);
    if let Some(stage) = asked.zero {
        // The width is cut 2:1:1, including disjoint ranges on replica 0.
        // Only slice 0 updates scale: other slices borrow it by broadcast.
        let pieces = Arc::new(PieceMap::new(WIDTH, 1, &[1, 2, 3], &[0, 1, 2, 0], replicas)?);
        for input in 1..5 {
            let compute = labels[input].layout.clone();
            let split = Spread::Shard {
                tensor_axis: usize::from(CUT[input] == Some(0)),
                pieces: pieces.clone(),
            };
            let replica = if input == 1 {
                MeshLayout::at(mesh, MeshCoord::ORIGIN)?.across(REPLICA, Spread::Replica)?
            } else {
                compute.clone()
            };
            let update = replica.clone().across(REPLICA, split.clone())?;
            let (storage, gradient) = match stage {
                Zero::One => (replica, GradientPlacement::Replicated { update }),
                Zero::Two => (replica, GradientPlacement::Sharded { update }),
                Zero::Three => (update, GradientPlacement::Via(compute.clone().across(REPLICA, split)?)),
            };
            let weight = mesh::Parameter {
                name: NAMES[input].into(),
                dims: DIMS[input].into(),
                dtype: T::DTYPE,
                policy: ParameterPolicy::default(),
            };
            declared[input] = weight.place(storage, gradient, compute)?.declared();
        }
    }
    if asked.shard_scale {
        // Scale and samples have matching rows. Gathering columns within a
        // gang requires no exchange that would notice a missing row owner.
        let compute = labels[0].layout.clone();
        let storage = compute.clone().across(
            SLICE,
            clumsy_tensor::mesh::Spread::Shard {
                tensor_axis: 1,
                pieces: Arc::new(PieceMap::new(WIDTH, 1, &[2], &[0, 1], slices)?),
            },
        )?;
        let scale = mesh::Parameter {
            name: NAMES[1].into(),
            dims: labels[0].dims.clone(),
            dtype: T::DTYPE,
            policy: ParameterPolicy::default(),
        };
        declared[1] = scale
            .place(storage.clone(), GradientPlacement::Via(storage), compute)?
            .declared();
    }
    if asked.forgets {
        declared[4].binding = None;
    }
    let plan: Rc<SemanticPlan> = Rc::new(dry_run(mesh, declared, block).await?);
    if let Some(stage) = asked.zero {
        let gathers = plan
            .forward_entries()
            .iter()
            .filter(|e| matches!(e, ExchangeEntry::Gather { .. }));
        assert_eq!(gathers.count(), if stage == Zero::Three { NAMES.len() - 1 } else { 0 });
    }
    world.agree(&plan).await?;

    let coords = world.coords();
    let (mut models, mut seats) = (Vec::new(), Vec::new());
    for coord in coords.iter() {
        let wholes: Vec<_> = (1..5)
            .filter(|&input| plan.values()[input].label.layout.holds(*coord))
            .map(|input| {
                let label = &plan.values()[input].label;
                let held = clumsy_nn::mesh::held(label, *coord).unwrap();
                (NAMES[input], wave(&label.dims, 0.4 + input as f64), held)
            })
            .collect();
        // A store that holds a part of each whole value, and says so unless it is asked not to.
        let model = VarStore::new();
        for (name, values, held) in &wholes {
            model.insert_parameter(name, placed::<T>(&part(values, held), &held.dims(), &device).await?)?;
            if !asked.undescribed {
                model.declare_held(name, held.clone())?;
            }
        }
        if let Some(odd) = asked.odd {
            let short = clumsy_nn::mesh::held(&labels[2], MeshCoord::new(coord.index(REPLICA), 0, 0))?;
            let (dims, phase) = match odd {
                Odd::Same | Odd::Known | Odd::Shadow => (vec![3], 0),
                Odd::Slices => (vec![3], coord.index(SLICE)),
                Odd::Replicas => (vec![3], coord.index(REPLICA)),
                Odd::Short => (short.dims(), 0),
            };
            let values = wave(&dims, 0.2 + f64::from(phase));
            let first = coord.index(SLICE) == 0;
            let name = if odd == Odd::Shadow && !first { "other" } else { "odd" };
            model.insert_buffer(name, placed::<T>(&values, &dims, &device).await?)?;
            if odd == Odd::Short {
                model.declare_held(name, short)?;
            }
            if matches!(odd, Odd::Known | Odd::Shadow) && first {
                model.alias("other", name)?;
            }
        }
        if asked.lingers.is_some() {
            let values = wave(&[MARKED], 0.3);
            model.insert_buffer("marked", placed::<T>(&values, &[MARKED], &device).await?)?;
        }
        let odd = Some(coord) == coords.last();
        let mut schedules = StepSchedules::default();
        if let Some([start, end]) = asked.rates.filter(|_| odd) {
            schedules.learning_rate = Some(Schedule::Linear {
                start: T::of(start),
                end: T::of(end),
                start_step: 0,
                transition_steps: 1,
            });
        }
        let kept = VarStore::new();
        let state = VarBuilder::from_store(kept.clone(), T::DTYPE, device.clone()).pp("optimizer");
        // The tiny projections split a single BNB8 block and this fixture inspects dense moments.
        let options = AdamWOptions {
            moments: MomentPolicy::Dense,
            ..Default::default()
        };
        let mut adam =
            AdamW::<T>::for_mesh(model.parameters(), config(), schedules, options, state, &plan, *coord).await?;
        if asked.ahead && odd {
            let nothing = async |parameter: &NamedVar| {
                let dims: Vec<usize> = parameter.tensor().layout().dims().collect();
                let zeros = tensor::<T>(&vec![0.; dims.iter().product()], &dims)?;
                Ok(Some(on(&zeros, &device).await?))
            };
            adam.step_with(nothing).await?;
        }
        if asked.encoded {
            model.insert_quantized_parameter("coded", coded(&device).await?)?;
            model.declare_held("coded", Held::entire(&[4, 64]))?;
        }
        seats.push(Seat::new(*coord, model.clone(), kept, adam)?);
        models.push((*coord, model));
    }
    // The inputs of the row at a coordinate whose replica takes the samples `taken`. A replica a
    // window runs without takes none, and is fed zeros of the shape it holds.
    let inputs = async |coord: MeshCoord, taken: Range<u64>| -> Result<[Option<Tensor>; 5]> {
        let count = samples.held_by(coord.index(REPLICA)).len();
        let mut values = vec![0.; count * WIDTH];
        for (row, index) in taken.enumerate() {
            for (column, value) in values[row * WIDTH..][..WIDTH].iter_mut().enumerate() {
                let place = (index * WIDTH as u64 + column as u64) as f64;
                let poisoned = asked.poison.contains(&index);
                *value = if poisoned {
                    f64::NAN
                } else {
                    (0.37 * place + 0.4).sin() * 0.5
                };
            }
        }
        let samples = on(&tensor::<T>(&values, &[count, WIDTH])?, &device).await?;
        let (_, model) = models.iter().find(|(seated, _)| *seated == coord).unwrap();
        clumsy_nn::mesh::inputs(&plan, coord, model, |input| match input {
            0 => Ok(Some(samples.clone())),
            4 if asked.forgets => Ok(Some(model.get(NAMES[4])?)),
            _ => unreachable!("a named parameter"),
        })
    };
    if let Shows::ByHand(taken) = asked.shows {
        world.start().await?;
        let over: u64 = taken.iter().flatten().map(|[from, to]| to - from).sum();
        let hand = async |coord: &MeshCoord| -> Result<Vec<Vec<u64>>> {
            let takes = taken[coord.index(REPLICA) as usize];
            let fed = inputs(*coord, takes.map_or(0..0, |[from, to]| from..to)).await?;
            let run = follow(&plan, *coord, 0, &device, world.exchange(), fed, block).await?;
            // The loss is half the square of the output, so the seed of its mean is the output
            // over the samples of the window. A replica that takes none sends none.
            let output = run.outputs()[0].clone().expect("every coordinate has its samples");
            let dims: Vec<usize> = output.layout().dims().collect();
            let mean: Vec<f64> = (host::<T>(&output).await?.iter())
                .map(|value| value / over as f64)
                .collect();
            let seed = match takes {
                Some(_) => Some(on(&tensor::<T>(&mean, &dims)?, &device).await?),
                None => None,
            };
            let back = run.backward([seed]).await?;
            let mut shown = Vec::new();
            for cotangent in &back[1..] {
                shown.push(bits::<T>(cotangent.as_ref().expect("a tracked input")).await?);
            }
            Ok(shown)
        };
        let parameters = try_join_all(coords.iter().map(hand)).await?;
        world.finish().await?;
        return Ok(Left {
            outputs: Vec::new(),
            settled: Vec::new(),
            parameters: parameters.into_iter().flatten().collect(),
            saved: Vec::new(),
            held: Vec::new(),
        });
    }
    let mut replay = replay.into_iter();
    let (mut held, mut saved) = (Vec::new(), Vec::new());
    let mut trainer = match (replay.next(), &asked.log) {
        (Some(log), _) => Trainer::replay(world, seats, &counted, 0, log)?,
        // A member of a job is in the lineage of its job. A process alone keeps one in the
        // directory it is given.
        (None, Some(directory)) => {
            let alone = (world.epoch() == 0).then_some(&**directory);
            if let (true, Some(lineage)) = (asked.unrecorded, world.lineage()) {
                let _ = std::fs::remove_file(lineage.join(format!("start-{}", world.epoch())));
            }
            let lineage = Lineage::enter(world, alone)?;
            if asked.unlogged {
                std::fs::remove_dir_all(lineage.directory())?;
            }
            let trainer = Trainer::resume(world, seats, &counted, 0, &lineage).await?;
            // An epoch with a base holds what it restored.
            if lineage.base().is_some() {
                held.push(holds(&trainer).await?);
            }
            trainer
        }
        (None, None) => {
            let from = Position {
                version: 0,
                cursor: asked.starts.unwrap_or(0),
            };
            Trainer::new(world, seats, &counted, 0, from)?
        }
    };
    if let Some(within) = asked.admits {
        trainer.admits(Duration::from_millis(within))?;
    }
    // What a driver reads of its lineage is read by here, before the processes wait on each
    // other.
    world.start().await?;
    if asked.slow {
        world.point("the.restore").await?;
    }
    if let (true, Some(lineage)) = (asked.spoils, world.lineage()) {
        let began = Instant::now();
        let marked = loop {
            match Checkpoint::latest(lineage)? {
                Some(marked) => break marked,
                None if began.elapsed() > AWAITED => anyhow::bail!("the lineage has no mark after {AWAITED:?}"),
                None => world.idle(sleep(Duration::from_millis(5))).await?,
            }
        };
        let parts = lineage.join(format!("checkpoint-{}-{}", marked.epoch(), marked.window()));
        for part in std::fs::read_dir(parts)? {
            let part = part?.path();
            if part.extension().is_some_and(|extension| extension == "safetensors") {
                std::fs::OpenOptions::new().write(true).open(part)?.set_len(64)?;
            }
        }
    }

    let outputs = RefCell::new(Vec::new());
    let observe = asked.shows == Shows::Windows;
    let lost_shard = std::cell::Cell::new(false);
    let each = async |at: &At<'_, T>| -> Result<()> {
        anyhow::ensure!(!lost_shard.get(), "started another row after losing a scale shard");
        let coord = at.coord();
        let (replica, slice, taken) = (coord.index(REPLICA), coord.index(SLICE), at.samples());
        let dies = asked.dies.contains(&(world.epoch(), replica, at.pass())) && slice + 1 == slices;
        if dies && !asked.after_backward {
            die();
        }
        let fed = inputs(coord, taken.clone()).await?;
        let run = follow(&plan, coord, at.pass(), &device, world.exchange(), fed, block).await?;
        // The loss is half the square of the output, so its cotangent is the output. Every
        // slice holds the output and reports the same samples.
        let output = run.outputs()[0].clone().expect("every coordinate has its samples");
        if observe && at.pass() == 0 {
            let values = bits::<T>(&output).await?;
            outputs.borrow_mut().push((taken.clone(), values));
        }
        at.backward(run, [Some(output.clone())], 0).await?;
        if asked.zero.is_some() {
            let expected: usize = (1..5)
                .filter_map(|input| plan.cotangent(ValueId(input))?.local_dims(coord))
                .map(|dims| dims.iter().product::<usize>() * size_of::<T>())
                .sum();
            let bytes = at.gradient_bytes();
            assert_eq!(bytes.host + bytes.gpu, expected);
        }
        if observe {
            assert!(at.gradient_bytes().host > 0, "no reduced gradient before the verdict");
        }
        if dies {
            die();
        }
        // Samples that are not numbers leave no loss to say: what vetoes their window is the
        // cotangent that comes back.
        let poisoned = taken.clone().any(|index| asked.poison.contains(&index));
        if !poisoned {
            let half: f64 = (host::<T>(&output).await?.iter()).map(|value| value * value / 2.).sum();
            let lost = asked.lossless == Some(at.pass()) && replica == 0 && slice + 1 == slices;
            at.loss(if lost { f64::NAN } else { half });
        }
        Ok(())
    };
    let mut settled = Vec::new();
    loop {
        while let Some(window) = trainer.step(until, &plan, &each).await? {
            if (asked.shard_scale || asked.zero.is_some()) && window.verdict == Decision::Void {
                lost_shard.set(true);
            }
            let loss = window.loss.map(|(sum, count)| (sum.to_bits(), count));
            settled.push((window.window, window.verdict, window.at, loss));
            if observe {
                for seat in trainer.seats() {
                    assert_eq!(seat.optimizer().step_count()?, window.at.version);
                    for parameter in seat.optimizer().parameters().iter().filter(|p| p.options().enabled) {
                        assert_eq!(
                            seat.optimizer().parameter_update_count(parameter.name())?,
                            window.at.version
                        );
                    }
                }
                let current = holds(&trainer).await?;
                if asked.zero.is_some() && window.verdict == Decision::Void {
                    assert_eq!(held.last(), Some(&current), "a void window changed state");
                }
                held.push(current);
            }
            // A gang that was lost takes longer to start again than the windows that are left
            // take, so the process that would take it back waits for it.
            if asked.admits.is_some() && world.opens() && window.verdict == Decision::Void {
                // The gangs that were killed in this window, but for the one that opens them.
                let here = |(epoch, replica, pass): &(u64, u32, u64)| {
                    (*epoch, *pass) == (world.epoch(), window.window) && *replica != 0
                };
                let lost = asked.dies.iter().filter(|kill| here(kill)).count();
                // A gang that spoils the checkpoint it is taken back on, that comes back
                // counting other samples or that is slow in a slot is lost in the window that
                // takes it back, which no kill names.
                let unnamed = ["spoils", "strays", "slow"];
                let unnamed = unnamed.iter().any(|name| world.setting(name).is_some());
                let lost = lost.max(usize::from(unnamed));
                let began = Instant::now();
                while world.asking().len() < lost {
                    anyhow::ensure!(began.elapsed() < AWAITED, "no gang asked within {AWAITED:?}");
                    world.idle(sleep(Duration::from_millis(20))).await?;
                }
            }
            let asks = !asked.leads || world.opens();
            if asks && asked.checkpoints.contains(&window.at.version) && window.verdict == Decision::Commit {
                let falls = |after: bool| {
                    let fell = |coord: &MeshCoord| {
                        let (replica, slice) = (coord.index(REPLICA), coord.index(SLICE));
                        asked.falls == Some((world.epoch(), replica, slice, window.at.version, after))
                    };
                    coords.iter().any(fell)
                };
                if falls(false) {
                    die();
                }
                if asked.followed == Some(window.at.version) && world.opens() {
                    let lineage = world.lineage().or(asked.log.as_deref());
                    Ledger::open(lineage.expect("a run that keeps a lineage"))?.mint(None)?;
                }
                // Nothing but the read of the checkpoint copies the marked value from here on.
                if let Some(lingers) = asked.lingers {
                    Lingering::arm(MARKED * size_of::<T>(), Duration::from_millis(lingers));
                }
                let taken = trainer.checkpoint(Duration::from_secs(30)).await?;
                anyhow::ensure!(
                    asked.lingers.is_none() || LINGERED.load(Ordering::SeqCst),
                    "the checkpoint read no value of the marked size"
                );
                if falls(true) {
                    die();
                }
                if let Some(taken) = taken {
                    let kept = taken.kept.map(String::from).map_err(String::from);
                    saved.push((taken.window, taken.at, kept));
                    if !observe {
                        held.push(holds(&trainer).await?);
                    }
                }
            }
        }
        // The driver of the next log goes on from where this one stands.
        let Some(log) = replay.next() else {
            break;
        };
        trainer = Trainer::replay(world, trainer.into_seats().into_vec(), &labels[0], 0, log)?;
    }
    world.finish().await?;
    let mut parameters = Vec::new();
    for ((coord, model), seat) in models.iter().zip(trainer.seats()) {
        for (input, name) in NAMES.iter().enumerate().skip(1) {
            if !plan.values()[input].label.layout.holds(*coord) {
                assert!(!model.contains(name)?);
                continue;
            }
            // What a process trains stays on the device it was named.
            let host = matches!(model.get(name)?.device(), clumsy_tensor::DeviceRef::Cpu);
            anyhow::ensure!(
                host == matches!(device, Device::Cpu),
                "{name} is held on another device"
            );
            let shown = match asked.shows {
                Shows::Moments => seat.optimizer().moments(name)?.0.clone(),
                _ => model.get(name)?,
            };
            parameters.push(bits::<T>(&shown).await?);
        }
    }
    Ok(Left {
        outputs: outputs.into_inner(),
        settled,
        parameters,
        saved,
        held,
    })
}

/// A run of the mesh of three replicas and two slices in this process alone.
fn alone(asked: Asked, until: Position, replay: Vec<Log<f64>>) -> Result<Left> {
    alone_on([3, 1, 2], asked, until, replay)
}

/// A run of the mesh of `extents` in this process alone.
fn alone_on(
    [replicas, stages, slices]: [u32; 3],
    asked: Asked,
    until: Position,
    replay: Vec<Log<f64>>,
) -> Result<Left> {
    clumsy_runtime::run(async {
        let device = asked.device.as_ref().unwrap_or(&Device::Cpu);
        let world = World::enter(MeshShape::new(replicas, stages, slices)?, device).await?;
        train(&world, &asked, until, replay).await
    })
}

/// An encoded value: a matrix of FP8 codes with the scales of its blocks.
async fn coded(device: &Device) -> Result<Tensor> {
    use clumsy_compute::encoding::{
        Fp8BlockLayout,
        Fp8Grid,
        QuantizedFormat,
    };
    let layout = Fp8BlockLayout::new(4, 64, Fp8Grid::Row32)?;
    let mut bytes = layout.header()?.to_vec();
    bytes.extend([0x38; 256]);
    bytes.resize(layout.scale_offset()?, 0);
    for _ in 0..layout.scale_count()? {
        bytes.extend(1f32.to_le_bytes());
    }
    let format = QuantizedFormat::BlockScaledF8E4M3FN(layout);
    let coded = clumsy_tensor::quantized::from_encoded_format(format, &bytes, device).await?;
    coded.with_dequant_dtype(DType::BF16)?.reshape(&[4, 64])
}

/// Parallel tests can launch jobs with the same name. Claim a fresh directory for each call.
fn scratch(name: &str) -> PathBuf {
    let root = std::env::temp_dir();
    let pid = std::process::id();
    let mut index = 0;
    loop {
        let directory = root.join(format!("clumsy-train-{name}-{pid}-{index}"));
        match std::fs::create_dir(&directory) {
            Ok(()) => return directory,
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => index += 1,
            Err(error) => panic!("create {}: {error}", directory.display()),
        }
    }
}

fn verdicts(left: &Left) -> Vec<Decision> {
    left.settled.iter().map(|window| window.1).collect()
}

use Decision::{
    Commit,
    Skip,
    Void,
};

#[test]
fn a_process_alone_trains_in_windows_that_its_log_replays() {
    let logs = scratch("alone");
    // Sample 7 is one of the two that replica 1 takes in window 1.
    let asked = Asked {
        poison: 7..8,
        log: Some(logs.clone()),
        ..Default::default()
    };
    let left = alone(asked, UNTIL, Vec::new()).unwrap();
    // Every process skips the window: the version stays and the cursor moves on.
    assert_eq!(verdicts(&left), [Commit, Skip, Commit, Commit, Commit]);
    let stands: Vec<_> = left
        .settled
        .iter()
        .map(|window| (window.2.version, window.2.cursor))
        .collect();
    assert_eq!(stands, [(1, 6), (1, 12), (2, 18), (3, 24), (4, 30)]);
    let log = Log::<f64>::read(&log_path(&logs, 1)).unwrap();
    let header = log.header.clone().unwrap();
    assert_eq!(
        (header.epoch, header.mesh, header.start),
        (1, [3, 1, 2], Position::default())
    );
    assert_eq!(
        (&*header.takes, log.heard, log.windows.len()),
        (&[1, 2, 3][..], true, 5)
    );
    for (window, settled) in log.windows.iter().zip(&left.settled) {
        assert_eq!(*window.cut, [[0, 1], [1, 2], [2, 3]]);
        assert!(window.sealed.is_empty());
        assert_eq!(
            (window.window, window.verdict, window.after()),
            (settled.0, settled.1, settled.2)
        );
        // Six samples in a committed window, and no loss on one that is skipped.
        let loss = window.loss.map(|(sum, count)| (sum.to_bits(), count));
        assert_eq!(
            (loss, loss.map(|(_, count)| count)),
            (settled.3, (settled.1 == Commit).then_some(6))
        );
    }
    // A replay passes over the skipped window, on samples that hold no poison, and comes to
    // the same parameters bit for bit.
    assert_eq!(alone(Asked::default(), UNTIL, vec![log]).unwrap(), left);

    // A loss that is not a number beside cotangents that are finite is a veto, and every line
    // of the log reads back.
    let logs = scratch("lossless");
    let asked = Asked {
        lossless: Some(0),
        log: Some(logs.clone()),
        ..Default::default()
    };
    let one = Position { version: 1, ..UNTIL };
    assert_eq!(verdicts(&alone(asked, one, Vec::new()).unwrap()), [Skip, Commit]);
    let log = Log::<f64>::read(&log_path(&logs, 1)).unwrap();
    assert_eq!((log.windows.len(), log.windows[0].loss, log.heard), (2, None, true));

    // A run whose every window is skipped ends at the bound of its cursor.
    let asked = Asked {
        poison: 0..u64::MAX,
        ..Default::default()
    };
    let bound = Position { version: 9, cursor: 18 };
    let left = alone(asked, bound, Vec::new()).unwrap();
    assert_eq!(verdicts(&left), [Skip, Skip, Skip]);
    assert_eq!(left.settled[2].2, Position { version: 0, cursor: 18 });
}

#[test]
fn what_a_program_gets_wrong_is_refused_and_what_diverges_leaves() {
    let ended = |asked: Asked| {
        let error = alone(asked, UNTIL, Vec::new()).unwrap_err();
        (exit_status(&error), format!("{error:#}"))
    };
    let cases = [
        // A parameter the optimizer updates that no cotangent comes back for.
        (
            Asked {
                forgets: true,
                ..Default::default()
            },
            78,
            "no cotangent came back for the parameter down",
        ),
        // Controls that differ at the first window, and controls that come to differ.
        (
            Asked {
                rates: Some([2e-2, 2e-2]),
                ..Default::default()
            },
            78,
            "\"learning_rate\":0.02",
        ),
        (
            Asked {
                rates: Some([1e-2, 2e-2]),
                ..Default::default()
            },
            1,
            "\"learning_rate\":0.02",
        ),
        // An optimizer that has taken a step the start of the run knows nothing of.
        (
            Asked {
                ahead: true,
                ..Default::default()
            },
            78,
            "has taken 1 steps and the run is at version 0",
        ),
        // A log that cannot be started for what the disk says, which is not the program's.
        (
            Asked {
                log: Some(scratch("unlogged")),
                unlogged: true,
                ..Default::default()
            },
            1,
            "windows-1.jsonl",
        ),
    ];
    for (asked, status, cause) in cases {
        let (left, told) = ended(asked);
        assert!(told.contains(cause), "{told}");
        assert_eq!(left, status, "{told}");
    }
    // A run started again in the directory of a lineage is its next epoch, with a log of its
    // own. Nothing was marked, so it starts where the program does.
    let logs = scratch("twice");
    let asked = Asked {
        log: Some(logs.clone()),
        ..Default::default()
    };
    alone(asked.clone(), UNTIL, Vec::new()).unwrap();
    alone(asked, UNTIL, Vec::new()).unwrap();
    for epoch in [1, 2] {
        let header = Log::<f64>::read(&log_path(&logs, epoch)).unwrap().header.unwrap();
        assert_eq!(
            (header.epoch, header.base, header.start),
            (epoch, None, Position::default())
        );
    }
}

/// The test a launcher runs this binary for, once per member of each gang of a job.
const MEMBER: &str = "a_member_of_a_job_that_trains";

#[test]
fn a_member_of_a_job_that_trains() {
    // Only a launcher invites this process.
    let Some(bootstrap) = arrive().unwrap() else {
        return;
    };
    // A job that asks for it has each member write its spans where the job says.
    #[cfg(feature = "fastrace")]
    if let Some(spans) = bootstrap.job.get("spans") {
        clumsy_runtime::gang::report_spans_into(std::path::Path::new(spans)).unwrap();
    }
    // A member says what it is left with, or why it left, where its launcher looks.
    let say = |said: String| {
        let (seen, gang, slot) = (bootstrap.job.get("seen").unwrap(), bootstrap.gang.gang, bootstrap.slot);
        std::fs::write(format!("{seen}/gang-{gang}-slot-{slot}"), said).unwrap();
    };
    let member = async {
        // The device of each gang, in the order of their numbers and with a `+` between two:
        // the replicas of a job can be of several numerical classes. A member opens its device
        // before it enters, and names it as it does.
        let device = World::told("devices")?.map(|devices| {
            let named = devices.split('+').nth(bootstrap.gang.gang as usize);
            named.expect("a device for each gang").parse::<Device>()
        });
        let device = device.transpose()?;
        let mesh = MeshShape::new(bootstrap.gangs, 1, bootstrap.gang.slots)?;
        let world = World::enter(mesh, device.as_ref().unwrap_or(&Device::Cpu)).await?;
        if world.setting("full_rank").is_some() {
            return full_rank::train(&world, None).await;
        }
        let numbers = |text: &str| -> Vec<u64> { text.split(':').map(|part| part.parse().unwrap()).collect() };
        // Each kill as an epoch, a replica and a window, with a `+` between two.
        let dies = world.setting("dies").map_or_else(Vec::new, |dies| {
            let kill = |kill: &str| (numbers(kill)[0], numbers(kill)[1] as u32, numbers(kill)[2]);
            dies.split('+').map(kill).collect()
        });
        // An epoch, a replica, a slice and a version, and whether the checkpoint is taken first.
        let falls = world.setting("falls").map(|falls| {
            let (falls, when) = falls.rsplit_once(':').unwrap();
            let falls = numbers(falls);
            (falls[0], falls[1] as u32, falls[2] as u32, falls[3], when == "after")
        });
        let gang = u64::from(bootstrap.gang.gang);
        // The sample the drivers of one gang start at, after its number.
        let starts = world.setting("from").map(numbers);
        let starts = starts.and_then(|from| (from[0] == gang).then_some(from[1]));
        let poison = world
            .setting("poison")
            .map_or(0..0, |poison| numbers(poison)[0]..numbers(poison)[1]);
        let odd = world.setting("odd").map(|odd| match odd {
            "same" => Odd::Same,
            "known" => Odd::Known,
            "slices" => Odd::Slices,
            "replicas" => Odd::Replicas,
            _ => Odd::Short,
        });
        // The rates of one gang's optimizers, as its number, the first rate and the later one.
        let rates = world.setting("rates").and_then(|rates| {
            let mut rates = rates.split(':');
            let gang: u32 = rates.next().unwrap().parse().unwrap();
            let mut rate = || rates.next().unwrap().parse::<f64>().unwrap();
            (gang == bootstrap.gang.gang).then(|| [rate(), rate()])
        });
        // The gang that its launcher started again first comes back counting other samples
        // to the replicas than the run does, as it [spoils](Asked::spoils) a checkpoint: no
        // other strays. What a checkpoint holds cannot differ so, since the gang restores it.
        let strays = world.setting("strays").is_some() && bootstrap.gang.incarnation == 4;
        let asked = Asked {
            shows: if world.setting("observe").is_some() {
                Shows::Windows
            } else {
                Shows::Parameters
            },
            lossless: world.setting("lossless").map(|window| numbers(window)[0]),
            after_backward: world.setting("after_backward").is_some(),
            forgets: world.setting("forgets").is_some(),
            shard_scale: world.setting("shard_scale").is_some(),
            zero: world.setting("zero").map(|stage| match stage {
                "zero1" => Zero::One,
                "zero2" => Zero::Two,
                "zero3" => Zero::Three,
                _ => panic!("unknown stage {stage}"),
            }),
            log: world.setting("log").map(PathBuf::from),
            checkpoints: world.setting("checkpoint").map_or_else(Vec::new, numbers),
            leads: world.setting("leads").is_some(),
            admits: world.setting("admits").map(|within| numbers(within)[0]),
            // The first incarnations of a job of three gangs are 1 to 3. The gang that its
            // launcher started again first is the next, and no other spoils anything.
            spoils: world.setting("spoils").is_some() && bootstrap.gang.incarnation == 4,
            followed: world.setting("followed").map(|version| numbers(version)[0]),
            // Only the last member of that incarnation is slow.
            slow: world.setting("slow").is_some() && bootstrap.gang.incarnation == 4 && bootstrap.slot == 1,
            unrecorded: world.setting("unrecorded").is_some(),
            samples: world
                .setting("shares")
                .map(|_| mesh::replica_samples(&bootstrap, SAMPLES).map(Arc::new))
                .transpose()?,
            miscounts: strays || world.setting("counts").is_some_and(|counts| numbers(counts)[0] == gang),
            lingers: world.setting("lingers").map(|lingers| numbers(lingers)[0]),
            poison,
            dies,
            falls,
            odd,
            starts,
            rates,
            device,
            ..Default::default()
        };
        // A job can say how many windows it commits and the element type it trains in.
        let until = world.setting("until").map_or(UNTIL, |version| Position {
            version: numbers(version)[0],
            ..UNTIL
        });
        match world.setting("element") {
            Some("f32") => train::<f32>(&world, &asked, until, Vec::new()).await,
            _ => train::<f64>(&world, &asked, until, Vec::new()).await,
        }
    };
    match clumsy_runtime::run(member) {
        Ok(left) => say(serde_json::to_string(&left).unwrap()),
        Err(error) => {
            say(format!("{error:#}"));
            // The launcher hears why before the member waits for its spans.
            let status = leaving(&error);
            #[cfg(feature = "fastrace")]
            clumsy_runtime::gang::flush_spans();
            std::process::exit(status.into());
        }
    }
    #[cfg(feature = "fastrace")]
    clumsy_runtime::gang::flush_spans();
}

/// Launch a job of three gangs of two members, each of which is this binary again, and say how
/// it ended and where its members said what they were left with.
fn job(name: &str, settings: &[(&str, String)], restarts: u32) -> (End, PathBuf) {
    job_within(name, settings, restarts, Duration::from_secs(60))
}

/// A [`job`] whose waits on a peer have the deadline `pass_deadline`.
fn job_within(name: &str, settings: &[(&str, String)], restarts: u32, pass_deadline: Duration) -> (End, PathBuf) {
    job_traced(
        name,
        settings,
        restarts,
        pass_deadline,
        Box::default(),
        None,
        Default::default(),
    )
}

/// A [`job`] whose member in slot 0 of each gang holds at `point` whenever it passes it. The
/// member that holds there for the `kills`th time of the job is killed, and every other
/// hold is released.
fn job_holding(name: &str, settings: &[(&str, String)], restarts: u32, point: &str, kills: usize) -> (End, PathBuf) {
    let trace = scratch(&format!("trace-{name}")).join("trace");
    let holds = Hold {
        point: point.into(),
        slot: Some(0),
        lasts: None,
    };
    /// Ends the watcher when the launch is over, however it ended.
    struct Done(Arc<AtomicBool>);
    impl Drop for Done {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }
    let done = Arc::new(AtomicBool::new(false));
    let watcher = std::thread::spawn({
        let (trace, done, holds) = (trace.clone(), done.clone(), format!(": slot 0 holds at {point}"));
        move || {
            let mut answered = 0;
            while !done.load(Ordering::SeqCst) {
                // A line that is being written is left for the next look.
                let lines = std::fs::read_to_string(&trace).unwrap_or_default();
                let whole = &lines[..lines.rfind('\n').map_or(0, |end| end + 1)];
                let held: Vec<usize> = (whole.lines().enumerate())
                    .filter(|(_, line)| line.ends_with(&holds))
                    .map(|(line, _)| line)
                    .collect();
                for line in held.iter().skip(answered) {
                    answered += 1;
                    if answered == kills {
                        kill(seated(whole, *line));
                    } else {
                        release();
                    }
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    });
    let pass_deadline = Duration::from_secs(60);
    let ended = {
        let _done = Done(done);
        job_traced(
            name,
            settings,
            restarts,
            pass_deadline,
            [holds].into(),
            Some(&trace),
            Default::default(),
        )
    };
    watcher.join().unwrap();
    ended
}

/// The process of the member that line `held` of the trace `lines` says holds: the one its
/// gang seated last in that slot before.
fn seated(lines: &str, held: usize) -> u32 {
    let lines: Vec<&str> = lines.lines().collect();
    let (gang, slot) = lines[held].split_once(": slot ").unwrap();
    let gang = &gang[gang.find(" gang ").unwrap()..gang.find(" incarnation ").unwrap()];
    let slot = slot.split(' ').next().unwrap();
    let seat = format!(": slot {slot} is seated, process ");
    let seated =
        (lines[..held].iter()).rfind(|line| line.contains(&format!("{gang} incarnation ")) && line.contains(&seat));
    let seated = seated.unwrap_or_else(|| panic!("{lines:#?}"));
    let process = seated.split(" process ").nth(1).unwrap().split(' ').next().unwrap();
    process.parse().unwrap()
}

/// Kill `process`, a member of a job of this test's own.
fn kill(process: u32) {
    let killed = Command::new("kill").args(["-KILL", &process.to_string()]).status();
    assert!(killed.expect("this host has a `kill`").success());
}

/// One job that holds at a time: a [`release`] reaches every launcher of this process, and
/// the tests of this binary launch their jobs side by side.
static HOLDING: Mutex<()> = Mutex::new(());

/// A [`job`] with the holds and the trace of [`Job`].
fn job_traced(
    name: &str,
    settings: &[(&str, String)],
    restarts: u32,
    pass_deadline: Duration,
    holds: Box<[Hold]>,
    trace: Option<&std::path::Path>,
    members: [Entries; 2],
) -> (End, PathBuf) {
    let seen = scratch(&format!("seen-{name}"));
    let mut all = vec![("seen", seen.to_str().unwrap().to_owned())];
    all.extend(settings.iter().cloned());
    // A member that is named a card opens it before its gang starts, which takes longer than
    // joining does.
    let cards = settings.iter().any(|(name, _)| *name == "devices");
    let job = Job {
        name: "mesh training".into(),
        rendezvous_deadline: Duration::from_secs(if cards { 300 } else { 60 }),
        pass_deadline,
        settings: Entries::new(all).unwrap(),
        members: members.into(),
        gangs: settings
            .iter()
            .find(|(key, _)| *key == "gangs")
            .map_or(3, |(_, n)| n.parse().unwrap()),
        starts: None,
        memory_node_per_run: false,
        fabric: Fabric::LOOPBACK,
        record: false,
        restarts,
        // A job that keeps a log keeps it in its lineage, unless it is launched without one.
        lineage: (settings.iter())
            .find(|(name, _)| *name == "log")
            .filter(|_| settings.iter().all(|(name, _)| *name != "unkept"))
            .map(|(_, path)| std::path::Path::new(path).into()),
        base: None,
        holds,
        trace: trace.map(Into::into),
    };
    let mut program = Command::new(std::env::current_exe().unwrap());
    program
        .args(["--exact", MEMBER, "--nocapture"])
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    // A test that failed while it held the lock has launched all it will.
    let _alone = (!job.holds.is_empty()).then(|| HOLDING.lock().unwrap_or_else(PoisonError::into_inner));
    (launch(&job, &mut program).unwrap(), seen)
}

/// What the member in `slot` of `gang` said.
fn said(seen: &std::path::Path, gang: u32, slot: u32) -> String {
    std::fs::read_to_string(seen.join(format!("gang-{gang}-slot-{slot}"))).unwrap()
}

/// What the member in `slot` of `gang` was left with.
fn member(seen: &std::path::Path, gang: u32, slot: u32) -> Left {
    serde_json::from_str(&said(seen, gang, slot)).unwrap()
}

/// The numbers of the bits `bits`.
fn numbers(bits: &[Vec<u64>]) -> Vec<Vec<f64>> {
    let values = |bits: &Vec<u64>| bits.iter().map(|bits| f64::from_bits(*bits)).collect();
    bits.iter().map(values).collect()
}

/// Whether the members of `gangs` were left with what `alone` is at their coordinates: the
/// same windows, and the same parameters and the same values at each checkpoint bit for bit, or
/// else the same parameters by value.
fn agree(seen: &std::path::Path, gangs: &[u32], alone: &Left, bits: bool) {
    for (gang, slot) in gangs.iter().flat_map(|gang| [(*gang, 0), (*gang, 1)]) {
        let left = member(seen, gang, slot);
        let at = (gang * 2 + slot) as usize * 4;
        if bits {
            assert_eq!(left.settled, alone.settled, "gang {gang} slot {slot}");
            assert_eq!(left.parameters, alone.parameters[at..][..4], "gang {gang} slot {slot}");
            let held: Vec<_> = alone.held.iter().map(|all| vec![all[at / 4].clone()]).collect();
            assert_eq!(left.held, held, "gang {gang} slot {slot}");
        } else {
            let stands = |left: &Left| {
                left.settled
                    .iter()
                    .map(|window| (window.0, window.1, window.2))
                    .collect::<Vec<_>>()
            };
            assert_eq!(stands(&left), stands(alone), "gang {gang} slot {slot}");
            assert_eq!(
                numbers(&left.parameters),
                numbers(&alone.parameters[at..][..4]),
                "gang {gang} slot {slot}"
            );
        }
    }
}

#[test]
fn slices_cannot_take_different_samples() -> Result<()> {
    clumsy_runtime::run(async {
        let shape = MeshShape::new(1, 1, 2)?;
        let world = World::enter(shape, &Device::Cpu).await?;
        let split = clumsy_tensor::mesh::Spread::Shard {
            tensor_axis: 0,
            pieces: Arc::new(PieceMap::new(SAMPLES, 1, &[2], &[0, 1], 2)?),
        };
        let samples = ValueLabel {
            layout: MeshLayout::at(shape, MeshCoord::ORIGIN)?.across(SLICE, split)?,
            dims: DIMS[0].into(),
            format: clumsy_tensor::StorageFormat::Dense(DType::F64),
        };
        let refused = Trainer::<f64>::new(&world, Vec::new(), &samples, 0, Position::default())
            .err()
            .expect("the samples are split between slices");
        assert_eq!(exit_status(&refused), 78);
        assert!(format!("{refused:#}").contains("only replicas take different samples"));
        world.finish().await
    })
}

/// The same six samples on one owner, two slices and two uneven batches of two slices.
/// Compare by global element, not by the order of the local buffers.
#[test]
fn one_window_protocol_counts_each_sample_once() {
    let asked = Asked {
        log: Some(scratch("owner")),
        shows: Shows::Windows,
        checkpoints: vec![1],
        lossless: Some(2), // window 1 is the checkpoint
        ..Default::default()
    };
    let until = Position { version: 2, ..UNTIL };
    let owner = alone_on([1, 1, 1], asked, until, Vec::new()).unwrap();
    assert_eq!(verdicts(&owner), [Commit, Skip, Commit]);
    assert_eq!(owner.settled[1].2, Position { version: 1, cursor: 12 });
    assert_eq!(owner.settled[2].2, Position { version: 2, cursor: 18 });
    assert_eq!(owner.held[0], owner.held[1]);
    for gangs in [1, 2] {
        let logs = scratch("windows");
        let settings = [
            ("gangs", gangs.to_string()),
            ("log", logs.to_str().unwrap().to_owned()),
            ("observe", String::new()),
            ("checkpoint", "1".to_owned()),
            ("lossless", "2".to_owned()),
            ("until", "2".to_owned()),
        ];
        let (end, seen) = job("windows", &settings, 0);
        assert_eq!(end, End::Finished);
        let log = Log::<f64>::read(&log_path(&logs, 1)).unwrap();
        let counts = if gangs == 1 { vec![[0, 6]] } else { vec![[0, 2], [1, 4]] };
        assert!(log.heard && log.windows.iter().all(|line| *line.cut == counts));
        let mut worst = [0f64; 4];
        let mut check = |field: usize, here: u64, there: u64, scale: f64| {
            let diff = (f64::from_bits(here) - f64::from_bits(there)).abs() / scale;
            assert!(diff <= 1e-12, "field {field} differs by {diff:e} with {gangs} gangs");
            worst[field] = worst[field].max(diff);
        };
        for gang in 0..gangs {
            let range = match (gangs, gang) {
                (1, _) => 0..6,
                (_, 0) => 0..2,
                _ => 2..6,
            };
            for slot in 0..2 {
                let left = member(&seen, gang, slot);
                assert!(left.saved[0].2.is_ok());
                assert_eq!(left.held[0], left.held[1], "Skip changed gang {gang}, slot {slot}");
                let (taken, output) = &left.outputs[0];
                assert_eq!(*taken, range);
                let whole = &owner.outputs[0].1[range.start as usize * WIDTH..range.end as usize * WIDTH];
                assert_eq!(output.len(), whole.len());
                for (&here, &there) in output.iter().zip(whole) {
                    check(0, here, there, 1.);
                }
                assert_eq!(left.settled.len(), owner.settled.len());
                for kind in ["first_moment", "second_moment"] {
                    let moments = left.held[0][0]
                        .iter()
                        .filter(|(_, name, _, bits)| name.contains(kind) && !bits.is_empty());
                    assert_eq!(moments.count(), NAMES.len() - 1, "{kind} of every weight");
                }
                for (i, (ours, reference)) in left.settled.iter().zip(&owner.settled).enumerate() {
                    assert_eq!((ours.0, ours.1, ours.2), (reference.0, reference.1, reference.2));
                    if ours.1 == Commit {
                        let (sum, count) = ours.3.unwrap();
                        assert_eq!(count, SAMPLES as u64);
                        check(1, sum, reference.3.unwrap().0, 1.);
                    } else {
                        assert!(ours.3.is_none());
                    }
                    let full = &owner.held[i][0];
                    assert_eq!(left.held[i][0].len(), full.len());
                    for (store, name, places, bits) in &left.held[i][0] {
                        let value = full.iter().find(|v| (&v.0, &v.1) == (store, name)).unwrap();
                        assert_eq!(places.len(), bits.len());
                        for (&place, &here) in places.iter().zip(bits) {
                            let there = value.3[place];
                            check(3, here, there, 1.);
                            // From zero moments, m1 = (1 - beta1) * the applied gradient.
                            if i == 0 && name.contains("first_moment") {
                                check(2, here, there, 1. - config::<f64>().beta1);
                            }
                        }
                    }
                }
            }
        }
        eprintln!("{gangs} × 2 vs one owner: max |Δ| [output, loss, gradient, state] = {worst:?}");
    }
}

#[test]
fn the_gangs_of_a_job_train_what_a_process_alone_trains() {
    let (logs, own) = (scratch("job-log"), scratch("own-log"));
    // The job takes 3, 1 and 2 samples by share; the reference cuts at 3 and 4.
    let settings = [
        ("log", logs.to_str().unwrap().to_owned()),
        ("shares", "30:10:20".to_owned()),
        ("observe", String::new()),
    ];
    let (ended, seen) = job("job", &settings, 0);
    assert_eq!(ended, End::Finished);
    let asked = Asked {
        samples: Some(Arc::new(PieceMap::new(SAMPLES, 1, &[3, 4], &[0, 1, 2], 3).unwrap())),
        shows: Shows::Windows,
        log: Some(own.clone()),
        ..Default::default()
    };
    let alone = alone(asked, UNTIL, Vec::new()).unwrap();
    assert_eq!(verdicts(&alone), [Commit; 4]);
    agree(&seen, &[0, 1, 2], &alone, true);
    // The two logs are one but for the gangs a window is sealed with: each is of the first
    // epoch of its own lineage.
    let mut theirs = Log::<f64>::read(&log_path(&logs, 1)).unwrap();
    let ours = Log::<f64>::read(&log_path(&own, 1)).unwrap();
    let (their_header, our_header) = (theirs.header.unwrap(), ours.header.unwrap());
    assert_eq!(
        (their_header.epoch, our_header.epoch, theirs.heard, ours.heard),
        (1, 1, true, true)
    );
    assert_eq!(
        (their_header.mesh, their_header.start),
        (our_header.mesh, our_header.start)
    );
    assert_eq!(their_header.takes, our_header.takes);
    for window in &mut theirs.windows {
        let gangs: Vec<u64> = window.sealed.iter().map(|[gang, _]| *gang).collect();
        assert_eq!(gangs, [0, 1, 2]);
        window.sealed = [].into();
    }
    assert_eq!(theirs.windows, ours.windows);
}

#[test]
fn a_job_refuses_empty_or_disputed_shares_before_training() {
    // Even 11:10:9 would put both cuts in the same places as 1:1:1.
    let different = Entries::new([("shares", "11:10:9")]).unwrap();
    for (shares, second, cause) in [
        ("1:10:10", Entries::default(), "holder 0"),
        ("1:1:1", different, "whole job"),
    ] {
        let logs = scratch("shares-log");
        let settings = [
            ("log", logs.to_str().unwrap().to_owned()),
            ("shares", shares.to_owned()),
        ];
        let (ended, seen) = job_traced(
            "shares",
            &settings,
            0,
            Duration::from_secs(60),
            Box::default(),
            None,
            [Entries::default(), second],
        );
        let End::Refused { gang, slot } = ended else {
            panic!("{shares}: {ended:?}");
        };
        let told = said(&seen, gang, slot);
        assert!(told.contains(cause), "{shares}: {told}");
        assert!(!log_path(&logs, 1).exists());
    }
}

#[test]
fn the_gangs_that_stand_train_on_without_a_gang_that_is_lost() {
    let logs = scratch("lost-log");
    // The last member of gang 1 is killed after backward in window 1. Its gang starts again alone and
    // waits at the hub, which takes no gang back: the job ends for it once the gangs that
    // stand have finished.
    let settings = [
        ("observe", String::new()),
        ("log", logs.to_str().unwrap().to_owned()),
        ("dies", "1:1:1".to_owned()),
        ("after_backward", String::new()),
    ];
    let (ended, seen) = job("lost", &settings, 2);
    let End::Failed(reason) = ended else {
        panic!("a job outlived its gang: {ended:?}");
    };
    assert!(reason.starts_with("gang 1: "), "{reason}");
    // The window is void, and those after it are cut for the gangs they are sealed with.
    let log = Log::<f64>::read(&log_path(&logs, 1)).unwrap();
    let came: Vec<_> = log.windows.iter().map(|window| window.verdict).collect();
    assert_eq!((came, log.heard), (vec![Commit, Void, Commit, Commit, Commit], true));
    assert_eq!((log.windows[1].sealed.len(), log.windows[1].cursor), (3, 6));
    for gang in [0, 2] {
        for slot in 0..2 {
            let left = member(&seen, gang, slot);
            assert_eq!(left.settled[0].2, left.settled[1].2);
            assert_eq!(left.held[0], left.held[1], "Void changed gang {gang}, slot {slot}");
        }
    }
    for window in &log.windows[2..] {
        assert_eq!((&*window.cut, window.generation), (&[[0, 1], [2, 3]][..], 1));
        let gangs: Vec<u64> = window.sealed.iter().map(|[gang, _]| *gang).collect();
        assert_eq!(gangs, [0, 2]);
    }
    assert_eq!(log.windows[4].after(), Position { version: 4, cursor: 18 });
    // A process alone that runs the windows of the log again, each under its own number, is
    // left with what the gangs that stand hold.
    let replayed = alone(Asked::default(), UNTIL, vec![log]).unwrap();
    assert_eq!(verdicts(&replayed), [Commit, Void, Commit, Commit, Commit]);
    agree(&seen, &[0, 2], &replayed, false);
}

#[test]
fn zero1_skips_without_publishing_any_update() {
    skip_without_update(Zero::One);
}

#[test]
fn zero2_skips_without_publishing_any_update() {
    skip_without_update(Zero::Two);
}

fn skip_without_update(stage: Zero) {
    let asked = Asked {
        zero: Some(stage),
        poison: 7..8,
        shows: Shows::Windows,
        ..Default::default()
    };
    let left = alone(asked, Position { version: 2, ..UNTIL }, Vec::new()).unwrap();
    assert_eq!(verdicts(&left), [Commit, Skip, Commit]);
    assert_eq!(left.held[0], left.held[1]);
    assert_ne!(left.held[1], left.held[2]);
}

#[test]
fn zero1_gangs_resume_as_replicas_with_the_same_weights_and_moments() {
    resume_as_replicas("zero1");
}

#[test]
fn zero2_gangs_resume_as_replicas_with_the_same_weights_and_moments() {
    resume_as_replicas("zero2");
}

#[test]
fn zero3_gangs_resume_as_replicas_with_the_same_weights_and_moments() {
    resume_as_replicas("zero3");
}

fn resume_as_replicas(stage: &str) {
    let kept = scratch(&format!("{stage}-kept"));
    let settings = [
        ("log", kept.to_str().unwrap().to_owned()),
        ("zero", stage.to_owned()),
        ("checkpoint", "2".to_owned()),
        ("until", "2".to_owned()),
    ];
    let (end, seen) = job(stage, &settings, 0);
    assert_eq!(end, End::Finished, "{}", said(&seen, 0, 0));
    let checkpoint = Checkpoint::latest(&kept).unwrap().unwrap();
    let mut parts = Vec::new();
    for gang in 0..3 {
        for slice in 0..2 {
            let left = member(&seen, gang, slice);
            assert_eq!(left.saved[0].2.as_deref().unwrap(), checkpoint.token());
            parts.push(left.held[0][0].clone());
        }
    }
    assert_eq!(*checkpoint.digest(), *digest(&parts.iter().collect::<Vec<_>>()));
    let run = |log| {
        alone(
            Asked {
                log,
                shows: Shows::Windows,
                ..Default::default()
            },
            UNTIL,
            Vec::new(),
        )
        .unwrap()
    };
    let replicated = run(None);
    // Compare both moment buffers at the checkpoint in global index order.
    // The scale lives only on slice 0 and gang 0 owns disjoint columns.
    fn moments(seats: &[Vec<Value>], partitioned: bool) -> std::collections::BTreeMap<(&str, usize), u64> {
        let mut all = std::collections::BTreeMap::new();
        for (store, name, indices, values) in seats.iter().flatten() {
            if store == "state" {
                for (&index, &value) in indices.iter().zip(values) {
                    if let Some(old) = all.insert((name.as_str(), index), value) {
                        assert!(!partitioned, "duplicate owner of {name}[{index}]");
                        assert_eq!(old, value);
                    }
                }
            }
        }
        all
    }
    assert_eq!(moments(&parts, true), moments(&replicated.held[1], false));
    let resumed = run(Some(kept));
    // Every seat restores the named AdamW slots from all six owners, then
    // trains another two steps. Compare the entire state, including counters.
    assert_eq!(resumed.held, replicated.held[1..]);
}

#[test]
fn zero1_voids_the_window_and_refuses_to_train_without_an_owner() {
    lose_owner("zero1");
}

#[test]
fn zero2_losing_an_owner_before_forward_prevents_the_next_row() {
    lose_owner("zero2");
}

#[test]
fn zero3_losing_an_owner_before_forward_prevents_the_next_row() {
    lose_owner("zero3");
}

fn lose_owner(stage: &str) {
    let settings = [
        ("zero", stage.to_owned()),
        ("dies", "1:1:1".to_owned()),
        ("observe", String::new()),
    ];
    let (end, seen) = job(&format!("lost-{stage}"), &settings, 0);
    let cause = said(&seen, 0, 0);
    assert!(cause.contains("no remaining owner of scale"), "{end:?}: {cause}");
}

#[test]
fn a_lost_scale_shard_stops_training_without_a_lineage() {
    let settings = [
        ("gangs", "2".to_owned()),
        ("shard_scale", String::new()),
        ("dies", "1:1:1".to_owned()),
        ("after_backward", String::new()),
    ];
    let (end, seen) = job("lost-scale", &settings, 0);
    let cause = said(&seen, 0, 0);
    assert!(cause.contains("no remaining owner of scale"), "{end:?}: {cause}");
}

/// The windows of `log` that took a step, with what each came to, and those that took a
/// checkpoint, with whether each was marked.
fn came(log: &Log<f64>) -> (Vec<(u64, Decision)>, Vec<(u64, bool)>) {
    let steps = log.windows.iter().map(|window| (window.window, window.verdict));
    let checkpoints = log.checkpoints.iter().map(|taken| (taken.window, taken.kept.is_ok()));
    (steps.collect(), checkpoints.collect())
}

#[test]
fn a_gang_that_is_lost_is_taken_back_on_a_checkpoint_and_trains_on() {
    let (logs, own) = (scratch("back-log"), scratch("back-own"));
    // The last member of gang 1 is killed inside window 1. Its gang starts again and asks,
    // and the process that opens the windows takes it back on a checkpoint. Every process
    // takes one more once the run is over.
    let settings = [
        ("log", logs.to_str().unwrap().to_owned()),
        ("dies", "1:1:1".to_owned()),
        ("admits", "30000".to_owned()),
        ("checkpoint", "4".to_owned()),
    ];
    let (ended, seen) = job("back", &settings, 1);
    assert_eq!(ended, End::Finished);

    // Window 2 is the checkpoint the gang comes back on, and window 3 the step that takes it
    // back: from the state and the sample of the checkpoint, sealed with a later incarnation
    // of the gang under a later generation, and cut for every replica.
    let log = Log::<f64>::read(&log_path(&logs, 1)).unwrap();
    let steps = vec![(0, Commit), (1, Void), (3, Commit), (4, Commit), (5, Commit)];
    assert_eq!(came(&log), (steps, vec![(2, true), (6, true)]));
    let (lost, base, back) = (&log.windows[1], &log.checkpoints[0], &log.windows[2]);
    assert_eq!((base.state, base.cursor), (1, 6));
    assert_eq!((back.state, back.cursor), (1, 6));
    assert!(back.generation > base.generation && base.generation > lost.generation);
    for window in &log.windows[2..] {
        assert_eq!(&*window.cut, &[[0, 1], [1, 2], [2, 3]][..]);
        let gangs: Vec<u64> = window.sealed.iter().map(|[gang, _]| *gang).collect();
        assert_eq!(gangs, [0, 1, 2]);
        assert!(window.sealed[1][1] > lost.sealed[1][1], "{:?}", window.sealed);
    }

    // The gang that came back took the three steps that were left, and ends holding what
    // the gang that opens the windows holds, in both stores and bit for bit.
    let after = [(3, 2, 12), (4, 3, 18), (5, 4, 24)];
    for slot in 0..2 {
        let (hub, returned) = (member(&seen, 0, slot), member(&seen, 1, slot));
        let stands = returned.settled.iter().map(|window| (window.0, window.1, window.2));
        let expected = after.map(|(window, version, cursor)| (window, Commit, Position { version, cursor }));
        assert_eq!(stands.collect::<Vec<_>>(), expected, "slot {slot}");
        assert_eq!(returned.held, hub.held, "slot {slot}");
        assert_eq!(returned.saved, hub.saved, "slot {slot}");
    }
    // A void window moves nothing, so the job took the steps of a process alone that lost
    // nothing, and its last checkpoint is of the same state bit for bit.
    let asked = Asked {
        log: Some(own.clone()),
        checkpoints: vec![4],
        ..Default::default()
    };
    alone(asked, UNTIL, Vec::new()).unwrap();
    let theirs = Checkpoint::latest(&logs).unwrap().expect("the job took a checkpoint");
    let ours = Checkpoint::latest(&own)
        .unwrap()
        .expect("the process took a checkpoint");
    let at = Position { version: 4, cursor: 24 };
    assert_eq!((theirs.window(), theirs.position(), ours.position()), (6, at, at));
    assert_eq!(theirs.digest(), ours.digest());
    // A process alone that runs the windows of the log again is left with what the gangs
    // hold.
    let replayed = alone(Asked::default(), UNTIL, vec![log]).unwrap();
    agree(&seen, &[0, 2], &replayed, false);

    // A driver that keeps no lineage has no checkpoint to take a gang back on.
    let asked = Asked {
        admits: Some(1),
        ..Default::default()
    };
    let refused = alone(asked, UNTIL, Vec::new()).unwrap_err();
    assert_eq!(exit_status(&refused), 78, "{refused:#}");
    assert!(format!("{refused:#}").contains("built without one"), "{refused:#}");
}

/// What a window of a training job comes to is under the span the window was opened under,
/// in every process: the steps of a region, the parts of a checkpoint and its publication,
/// and the restore of a gang that is taken back.
#[cfg(feature = "fastrace")]
#[test]
fn what_a_window_of_a_job_that_trains_comes_to_is_under_its_span() {
    let (logs, spans) = (scratch("spans-log"), scratch("spans-files"));
    // As in the job above: gang 1 is lost inside window 1 and taken back in window 3 on the
    // checkpoint of window 2, and every process takes one more in window 6.
    let settings = [
        ("log", logs.to_str().unwrap().to_owned()),
        ("dies", "1:1:1".to_owned()),
        ("admits", "30000".to_owned()),
        ("checkpoint", "4".to_owned()),
        ("spans", spans.to_str().unwrap().to_owned()),
    ];
    let (ended, _) = job("spans", &settings, 1);
    assert_eq!(ended, End::Finished);

    fn text(span: &str, opens: String) -> &str {
        let from = span.find(&opens).unwrap_or_else(|| panic!("no {opens} in {span}")) + opens.len();
        &span[from..from + span[from..].find('"').unwrap()]
    }
    fn field<'a>(span: &'a str, key: &str) -> &'a str {
        text(span, format!("\"{key}\":\""))
    }
    fn property<'a>(span: &'a str, key: &str) -> &'a str {
        text(span, format!("[\"{key}\",\""))
    }
    let files: Vec<String> = (std::fs::read_dir(&spans).unwrap())
        .map(|file| std::fs::read_to_string(file.unwrap().path()).unwrap())
        .collect();
    let named = |name: &str| -> Vec<&str> {
        // The last line of the member that was killed may be part-way written.
        let lines = files.iter().flat_map(|file| file.lines());
        let whole = lines.filter(|span| span.ends_with('}'));
        whole.filter(|span| field(span, "name") == name).collect()
    };
    // The process that opens the windows opened seven, each in a span.
    let windows = named("gang.window");
    let window = |number: u64| -> &str {
        let mut of = (windows.iter()).filter(|span| property(span, "window") == number.to_string());
        match (of.next(), of.next()) {
            (Some(span), None) => span,
            _ => panic!("not one span of window {number}: {windows:?}"),
        }
    };
    assert_eq!(windows.len(), 7, "{windows:?}");
    let under = |span: &str, number: u64| {
        let above = window(number);
        field(span, "trace_id") == field(above, "trace_id") && field(span, "parent_id") == field(above, "span_id")
    };
    let of_window = |span: &str| property(span, "window").parse::<u64>().unwrap();
    // It decided each: the window gang 1 was lost in is void, and every other is committed.
    let decided = named("gang.decide");
    assert_eq!(decided.len(), 7, "{decided:?}");
    for decide in decided {
        let number = of_window(decide);
        assert!(under(decide, number), "{decide}");
        let verdict = if number == 1 { "void" } else { "commit" };
        assert_eq!(property(decide, "verdict"), verdict, "{decide}");
    }
    // Windows 2 and 6 take a checkpoint. Each process that stands writes its part of it,
    // which gang 1 does not in window 2, and the process that decides publishes it.
    let parts = named("mesh.checkpoint");
    let count = |number: u64| parts.iter().filter(|part| of_window(part) == number).count();
    assert_eq!((parts.len(), count(2), count(6)), (10, 4, 6), "{parts:?}");
    for part in &parts {
        assert!(under(part, of_window(part)), "{part}");
        assert_eq!(
            (property(part, "kept"), property(part, "ended")),
            ("true", "done"),
            "{part}"
        );
    }
    let published = named("mesh.publish");
    let numbers: Vec<u64> = published.iter().map(|span| of_window(span)).collect();
    assert!(numbers == [2, 6] || numbers == [6, 2], "{published:?}");
    for publish in published {
        assert!(under(publish, of_window(publish)), "{publish}");
        let said = ["gang", "slot", "kept"].map(|key| property(publish, key));
        assert_eq!(said, ["0", "0", "true"], "{publish}");
    }
    // Window 3 takes gang 1 back, and both its members restore the checkpoint of window 2
    // under the span of window 3.
    assert_eq!(property(window(3), "taken_back"), "1", "{}", window(3));
    let restored = named("mesh.restore");
    assert_eq!(restored.len(), 2, "{restored:?}");
    for restore in restored {
        assert!(under(restore, 3), "{restore}");
        let said = ["gang", "base", "version", "cursor", "ended"].map(|key| property(restore, key));
        assert_eq!(said, ["1", "2", "1", "6", "done"], "{restore}");
    }
    // The steps of a region run under the window that takes them, in every process.
    let forward = named("mesh.forward");
    assert!(!forward.is_empty());
    for direction in forward {
        let pass = property(direction, "pass").parse::<u64>().unwrap();
        assert!(under(direction, pass), "{direction}");
    }
}

#[test]
fn two_gangs_that_are_lost_in_one_window_are_taken_back_together() {
    let (logs, own) = (scratch("both-log"), scratch("both-own"));
    // The last member of each gang but the one that opens the windows is killed inside
    // window 1, and the process that opens them waits until both gangs ask.
    let settings = [
        ("log", logs.to_str().unwrap().to_owned()),
        ("dies", "1:1:1+1:2:1".to_owned()),
        ("admits", "30000".to_owned()),
        ("checkpoint", "4".to_owned()),
    ];
    let (ended, seen) = job("both", &settings, 2);
    assert_eq!(ended, End::Finished);
    // One checkpoint, of the one gang that stood, brings both back into one window.
    let log = Log::<f64>::read(&log_path(&logs, 1)).unwrap();
    let steps = vec![(0, Commit), (1, Void), (3, Commit), (4, Commit), (5, Commit)];
    assert_eq!(came(&log), (steps, vec![(2, true), (6, true)]));
    for window in &log.windows[2..] {
        let gangs: Vec<u64> = window.sealed.iter().map(|[gang, _]| *gang).collect();
        assert_eq!(gangs, [0, 1, 2]);
    }
    for (gang, slot) in [(1, 0), (1, 1), (2, 0), (2, 1)] {
        let (hub, returned) = (member(&seen, 0, slot), member(&seen, gang, slot));
        assert_eq!(returned.saved, hub.saved, "gang {gang} slot {slot}");
    }
    // The job took the steps of a process alone that lost nothing.
    let asked = Asked {
        log: Some(own.clone()),
        checkpoints: vec![4],
        ..Default::default()
    };
    alone(asked, UNTIL, Vec::new()).unwrap();
    let theirs = Checkpoint::latest(&logs).unwrap().expect("the job took a checkpoint");
    let ours = Checkpoint::latest(&own)
        .unwrap()
        .expect("the process took a checkpoint");
    assert_eq!(theirs.digest(), ours.digest());
}

#[test]
fn a_job_that_loses_its_hub_while_it_takes_a_gang_back_goes_on_from_that_checkpoint() {
    let logs = scratch("hub-back-log");
    // Gang 1 is lost in window 1. Window 2 is the checkpoint it is taken back on, and the
    // last member of gang 0 is killed inside window 3, which takes it back.
    let settings = [
        ("log", logs.to_str().unwrap().to_owned()),
        ("dies", "1:1:1+1:0:3".to_owned()),
        ("admits", "30000".to_owned()),
    ];
    let (ended, _) = job("hub-back", &settings, 2);
    assert_eq!(ended, End::Finished);
    assert_eq!(came(&Log::<f64>::read(&log_path(&logs, 1)).unwrap()).1, [(2, true)]);
    // Every gang starts again under the next epoch, from the checkpoint the gang was to come
    // back on, and takes the three steps that are left.
    let again = Log::<f64>::read(&log_path(&logs, 2)).unwrap();
    let header = again.header.as_ref().unwrap();
    assert_eq!((header.epoch, header.start), (2, Position { version: 1, cursor: 6 }));
    let steps: Vec<_> = again.windows.iter().map(|window| window.verdict).collect();
    assert_eq!((steps, again.heard), (vec![Commit; 3], true));
}

/// The gangs each window of `log` is sealed with, with the incarnation of each.
fn sealed(log: &Log<f64>) -> Vec<Vec<[u64; 2]>> {
    log.windows.iter().map(|window| window.sealed.to_vec()).collect()
}

#[test]
fn a_gang_that_is_lost_again_in_the_window_that_takes_it_back_is_taken_back_later() {
    let logs = scratch("again-log");
    // The last member of gang 1 is killed inside window 1, and the last member of its next
    // incarnation inside window 3, which takes the gang back.
    let settings = [
        ("log", logs.to_str().unwrap().to_owned()),
        ("dies", "1:1:1+1:1:3".to_owned()),
        ("admits", "30000".to_owned()),
    ];
    let (ended, seen) = job("again", &settings, 2);
    assert_eq!(ended, End::Finished);
    // The next try waits a step, and the incarnation after that comes back on a checkpoint
    // of its own.
    let log = Log::<f64>::read(&log_path(&logs, 1)).unwrap();
    let steps = vec![(0, Commit), (1, Void), (3, Void), (4, Commit), (6, Commit), (7, Commit)];
    assert_eq!(came(&log), (steps, vec![(2, true), (5, true)]));
    let sealed = sealed(&log);
    let gangs = |at: usize| sealed[at].iter().map(|[gang, _]| *gang).collect::<Vec<_>>();
    assert_eq!(
        [gangs(2), gangs(3), gangs(4)],
        [vec![0, 1, 2], vec![0, 2], vec![0, 1, 2]]
    );
    assert!(sealed[4][1][1] > sealed[2][1][1]);
    for slot in 0..2 {
        let (hub, returned) = (member(&seen, 0, slot), member(&seen, 1, slot));
        assert_eq!(returned.parameters, hub.parameters, "slot {slot}");
    }
}

#[test]
fn a_gang_that_is_taken_back_stays_when_another_gang_voids_its_window() {
    let logs = scratch("other-log");
    // The last member of gang 1 is killed inside window 1. Window 3 takes its next
    // incarnation back, and the last member of gang 2 is killed inside it.
    let settings = [
        ("log", logs.to_str().unwrap().to_owned()),
        ("dies", "1:1:1+1:2:3".to_owned()),
        ("admits", "30000".to_owned()),
    ];
    let (ended, seen) = job("other", &settings, 2);
    assert_eq!(ended, End::Finished);
    let log = Log::<f64>::read(&log_path(&logs, 1)).unwrap();
    let steps = vec![(0, Commit), (1, Void), (3, Void), (4, Commit), (6, Commit), (7, Commit)];
    assert_eq!(came(&log), (steps, vec![(2, true), (5, true)]));
    // The window that took gang 1 back is void over gang 2, and gang 1 is in the next one
    // all the same, as the incarnation that window 3 was sealed with.
    let sealed = sealed(&log);
    let gangs = |at: usize| sealed[at].iter().map(|[gang, _]| *gang).collect::<Vec<_>>();
    assert_eq!(
        [gangs(2), gangs(3), gangs(4)],
        [vec![0, 1, 2], vec![0, 1], vec![0, 1, 2]]
    );
    assert_eq!(sealed[3][1], sealed[2][1]);
    assert!(sealed[4][2][1] > sealed[2][2][1]);
    for (gang, slot) in [(1, 0), (1, 1), (2, 0), (2, 1)] {
        let (hub, returned) = (member(&seen, 0, slot), member(&seen, gang, slot));
        assert_eq!(returned.parameters, hub.parameters, "gang {gang} slot {slot}");
    }
}

#[test]
fn a_gang_that_comes_back_counting_other_samples_fails_and_is_not_refused() {
    let logs = scratch("strays-log");
    let settings = [
        ("log", logs.to_str().unwrap().to_owned()),
        ("dies", "1:1:1".to_owned()),
        ("admits", "30000".to_owned()),
        ("strays", "yes".to_owned()),
    ];
    // What differs at the window that takes a gang back is an ordinary error. A refusal
    // would end the job as one that no other attempt can run.
    let (ended, seen) = job("strays", &settings, 1);
    let End::Failed(reason) = ended else {
        panic!("{ended:?}");
    };
    assert!(
        reason.starts_with("gang 1: ") && reason.contains("exit status: 1"),
        "{reason}"
    );
    let told = [said(&seen, 1, 0), said(&seen, 1, 1)];
    let takes = ["window 3 is opened with", "\"takes\":[1,2,3]", "\"takes\":[2,1,3]"];
    assert!(
        told.iter().any(|told| takes.iter().all(|part| told.contains(part))),
        "{told:?}"
    );
}

#[test]
fn a_gang_that_is_slow_in_one_slot_when_it_is_taken_back_is_lost_alone() {
    let logs = scratch("slow-log");
    // The last member of gang 1 is killed inside window 1. The last member of its next
    // incarnation is held away from window 3, which takes the gang back, and nobody has it
    // go on: it keeps away for longer than the deadline of a pass, as a restore that is slow
    // in one slot would.
    let settings = [
        ("log", logs.to_str().unwrap().to_owned()),
        ("dies", "1:1:1".to_owned()),
        ("admits", "30000".to_owned()),
        ("slow", String::new()),
    ];
    let holds = Hold {
        point: "the.restore".into(),
        slot: Some(1),
        lasts: None,
    };
    let (ended, seen) = job_traced(
        "slow",
        &settings,
        2,
        Duration::from_secs(3),
        [holds].into(),
        None,
        Default::default(),
    );
    assert_eq!(ended, End::Finished);
    // The window is void at the deadline, and the gang is all that is lost: the gangs that
    // stood go on under the same epoch, and the next incarnation comes back later.
    assert!(!log_path(&logs, 2).exists());
    let log = Log::<f64>::read(&log_path(&logs, 1)).unwrap();
    let steps = vec![(0, Commit), (1, Void), (3, Void), (4, Commit), (6, Commit), (7, Commit)];
    assert_eq!(came(&log), (steps, vec![(2, true), (5, true)]));
    let sealed = sealed(&log);
    let gangs = |at: usize| sealed[at].iter().map(|[gang, _]| *gang).collect::<Vec<_>>();
    assert_eq!(
        [gangs(2), gangs(3), gangs(4)],
        [vec![0, 1, 2], vec![0, 2], vec![0, 1, 2]]
    );
    assert!(sealed[4][1][1] > sealed[2][1][1]);
    for (gang, slot) in [(1, 0), (1, 1), (2, 0), (2, 1)] {
        let (hub, other) = (member(&seen, 0, slot), member(&seen, gang, slot));
        assert_eq!(other.parameters, hub.parameters, "gang {gang} slot {slot}");
    }
}

#[test]
fn a_gang_is_not_taken_back_on_a_checkpoint_that_has_no_mark() {
    let logs = scratch("unmarked-log");
    // Each replica holds another value of one name, so no checkpoint of this job is one
    // state.
    let settings = [
        ("log", logs.to_str().unwrap().to_owned()),
        ("dies", "1:1:1".to_owned()),
        ("admits", "30000".to_owned()),
        ("odd", "replicas".to_owned()),
    ];
    let (ended, _) = job("unmarked", &settings, 1);
    let End::Failed(reason) = ended else {
        panic!("a job outlived its gang: {ended:?}");
    };
    assert!(reason.starts_with("gang 1: "), "{reason}");
    // The gangs that stand train to the end. The first try is before window 3, and the next
    // one waits a step: there is no checkpoint between windows 3 and 4.
    let log = Log::<f64>::read(&log_path(&logs, 1)).unwrap();
    let steps = vec![(0, Commit), (1, Void), (3, Commit), (4, Commit), (6, Commit)];
    assert_eq!(came(&log), (steps, vec![(2, false), (5, false)]));
    for window in &log.windows[2..] {
        let gangs: Vec<u64> = window.sealed.iter().map(|[gang, _]| *gang).collect();
        assert_eq!(gangs, [0, 2]);
    }
}

#[test]
fn a_gang_that_cannot_read_the_checkpoint_it_is_taken_back_on_fails_and_the_job_goes_on() {
    let spoiled = |name: &str, restarts: u32| {
        let logs = scratch(&format!("{name}-log"));
        let settings = [
            ("log", logs.to_str().unwrap().to_owned()),
            ("dies", "1:1:1".to_owned()),
            ("admits", "30000".to_owned()),
            ("spoils", "yes".to_owned()),
        ];
        let (ended, seen) = job(name, &settings, restarts);
        (ended, seen, Log::<f64>::read(&log_path(&logs, 1)).unwrap())
    };
    // The gang that is taken back fails over what it reads, which is no refusal: with no
    // restart left the job ends over a gang that failed.
    let (ended, seen, log) = spoiled("spoiled", 1);
    let End::Failed(reason) = ended else {
        panic!("{ended:?}");
    };
    assert!(
        reason.starts_with("gang 1: ") && reason.contains("exit status: 1"),
        "{reason}"
    );
    let told = [said(&seen, 1, 0), said(&seen, 1, 1)];
    assert!(told.iter().any(|told| told.contains("checkpoint-1-2")), "{told:?}");
    assert_eq!(came(&log).1, [(2, true)]);

    // With one left the job goes on: the window that took the gang back is void, the next
    // try waits a step, and the incarnation after that is taken back on another checkpoint.
    let (ended, seen, log) = spoiled("spoiled-again", 2);
    let told = [said(&seen, 1, 0), said(&seen, 1, 1)];
    assert_eq!(ended, End::Finished, "{told:?} {:?}", came(&log));
    let steps = vec![(0, Commit), (1, Void), (3, Void), (4, Commit), (6, Commit), (7, Commit)];
    assert_eq!(came(&log), (steps, vec![(2, true), (5, true)]));
    let sealed = |at: usize| log.windows[at].sealed.iter().map(|[gang, _]| *gang).collect::<Vec<_>>();
    assert_eq!(
        [sealed(2), sealed(3), sealed(4)],
        [vec![0, 1, 2], vec![0, 2], vec![0, 1, 2]]
    );
    assert!(log.windows[4].sealed[1][1] > log.windows[2].sealed[1][1]);
    for slot in 0..2 {
        let (hub, returned) = (member(&seen, 0, slot), member(&seen, 1, slot));
        assert_eq!(returned.parameters, hub.parameters, "slot {slot}");
    }
}

#[test]
fn a_job_that_loses_its_hub_starts_again_under_a_new_log() {
    let logs = scratch("hub-log");
    // The last member of gang 0 is killed inside window 1 of the first epoch.
    let settings = [("log", logs.to_str().unwrap().to_owned()), ("dies", "1:0:1".to_owned())];
    let (ended, seen) = job("hub", &settings, 2);
    assert_eq!(ended, End::Finished);
    // Every gang started again from the start under the next epoch: the run is that of a
    // process alone, and it is in a new file.
    let alone = alone(Asked::default(), UNTIL, Vec::new()).unwrap();
    agree(&seen, &[0, 1, 2], &alone, true);
    let again = Log::<f64>::read(&log_path(&logs, 2)).unwrap();
    assert_eq!(
        (again.header.unwrap().epoch, again.windows.len(), again.heard),
        (2, 4, true)
    );
    // The file of the first epoch stays, and nothing says its last window was heard.
    let first = Log::<f64>::read(&log_path(&logs, 1)).unwrap();
    assert_eq!((first.windows[0].verdict, first.heard), (Commit, false));
}

#[test]
fn a_job_ends_for_what_its_program_gets_wrong() {
    let logs = scratch("taken-log");
    std::fs::write(log_path(&logs, 1), "").unwrap();
    let cases = [
        ("forgets", "yes".to_owned(), "no cotangent came back"),
        ("log", logs.to_str().unwrap().to_owned(), "exists"),
    ];
    for (name, value, cause) in cases {
        // The job has restarts to spend, and spends none.
        let (ended, seen) = job(name, &[(name, value)], 2);
        let End::Refused { gang, slot } = ended else {
            panic!("{name}: {ended:?}");
        };
        let told = said(&seen, gang, slot);
        assert!(told.contains(cause), "{name}: {told}");
    }

    // A member that holds other controls than its first window is opened with is refused too,
    // and names both.
    let both = |told: &str, window: u64| {
        let rates = ["\"learning_rate\":0.01", "\"learning_rate\":0.02"];
        told.contains(&format!("window {window} is opened with")) && rates.iter().all(|rate| told.contains(rate))
    };
    let (ended, seen) = job("rates", &[("rates", "1:0.02:0.02".to_owned())], 2);
    let End::Refused { gang: 1, slot } = ended else {
        panic!("{ended:?}");
    };
    let told = said(&seen, 1, slot);
    assert!(both(&told, 0), "{told}");
    // So is a member whose driver starts at another sample than its first window does, or
    // counts other samples to the replicas.
    let (ended, seen) = job("cursor", &[("from", "1:6".to_owned())], 2);
    let End::Refused { gang: 1, slot } = ended else {
        panic!("{ended:?}");
    };
    let told = said(&seen, 1, slot);
    let cause = "window 0 starts at sample 0 and this process starts at sample 6";
    assert!(told.contains(cause), "{told}");
    let (ended, seen) = job("counts", &[("counts", "1".to_owned())], 2);
    let End::Refused { gang: 1, slot } = ended else {
        panic!("{ended:?}");
    };
    let told = said(&seen, 1, slot);
    let takes = ["window 0 is opened with", "\"takes\":[1,2,3]", "\"takes\":[2,1,3]"];
    assert!(takes.iter().all(|part| told.contains(part)), "{told}");
    // One whose controls come to differ has diverged: it leaves, and its gang is lost to a job
    // that has no restart to spend.
    let (ended, seen) = job("rates-later", &[("rates", "1:0.01:0.02".to_owned())], 0);
    assert!(matches!(ended, End::Failed(_)), "{ended:?}");
    let told: String = (0..2)
        .map(|slot| std::fs::read_to_string(seen.join(format!("gang-1-slot-{slot}"))).unwrap_or_default())
        .collect();
    assert!(both(&told, 1), "{told}");
}

#[test]
fn the_seeds_of_a_window_are_weighed_by_the_samples_of_its_cut() {
    let logs = scratch("weighed");
    let asked = Asked {
        log: Some(logs.clone()),
        ..Default::default()
    };
    alone(asked, UNTIL, Vec::new()).unwrap();
    let one = Position { version: 1, ..UNTIL };
    let shown = |shows| Asked {
        shows,
        ..Default::default()
    };
    // The cut of the first window and the samples each replica takes of it: with every
    // replica, and without replica 1.
    type Taken = &'static [Option<[u64; 2]>];
    let cuts: [(&[[u64; 2]], Taken); 2] = [
        (&[[0, 1], [1, 2], [2, 3]], &[Some([0, 1]), Some([1, 3]), Some([3, 6])]),
        (&[[0, 1], [2, 3]], &[Some([0, 1]), None, Some([1, 4])]),
    ];
    for (cut, taken) in cuts {
        // The driver runs the window of a log that says the cut.
        let mut log = Log::<f64>::read(&log_path(&logs, 1)).unwrap();
        log.windows[0].cut = cut.into();
        let driven = alone(shown(Shows::Moments), one, vec![log]).unwrap();
        let by_hand = alone(shown(Shows::ByHand(taken)), one, Vec::new()).unwrap();
        // After one step from nothing, a first moment is the gradient times one less its decay.
        let fresh = 1. - config::<f64>().beta1;
        assert_eq!(driven.parameters.len(), by_hand.parameters.len());
        for (moments, gradients) in driven.parameters.iter().zip(&by_hand.parameters) {
            let gradients: Vec<f64> = gradients.iter().map(|bits| fresh * f64::from_bits(*bits)).collect();
            let largest = gradients
                .iter()
                .fold(0f64, |largest, gradient| largest.max(gradient.abs()));
            assert!(
                largest > 1e-6 && moments.len() == gradients.len(),
                "{cut:?}: {gradients:?}"
            );
            for (moment, gradient) in moments.iter().zip(&gradients) {
                let moment = f64::from_bits(*moment);
                assert!(
                    (moment - gradient).abs() <= 1e-9 * largest,
                    "{cut:?}: {moment} {gradient}"
                );
            }
        }
    }
}

#[clumsy_compute_macros::test]
async fn bnb8_checkpoint_changes_block_owners_without_requantizing() -> Result<()> {
    bnb8_checkpoint_on(&Device::Cpu).await
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "select a CUDA or HIP owner with CLUMSY_DEVICE and matching kernel images"]
async fn native_bnb8_checkpoint_changes_block_owners_without_requantizing() -> Result<()> {
    let device = Device::from_env()?;
    assert!(
        device.as_ref().native_gpu().is_some(),
        "expected CUDA or HIP, got {device}"
    );
    println!("BNB8 checkpoint on {device}");
    bnb8_checkpoint_on(&device).await
}

/// Train through a row cut inside a block, moving only whole blocks between updaters.
/// Each row is half a block; the last row of the matrix is the short global tail.
async fn bnb8_checkpoint_on(device: &Device) -> Result<()> {
    use clumsy_compute::{
        BF16,
        Cast,
    };
    use clumsy_tensor::bytes::to_le_bytes;
    use clumsy_tensor::mesh::{
        MeshValue,
        RegionOutput,
        Spread,
    };

    let dims = [7, 128];
    let weights = wave(&dims, 0.4);
    let load = async |held: &Held| {
        let values: Vec<_> = part(&weights, held)
            .into_iter()
            .map(|x| (x as f32).conv::<BF16>())
            .collect();
        TensorMut::from_slice_on(&values, &held.dims(), device).await
    };
    let builder = |store: &VarStore| VarBuilder::from_store(store.clone(), DType::F32, device.clone()).pp("optimizer");
    let model = VarStore::for_training()?;
    model.insert_parameter("weight", load(&Held::entire(&dims)).await?)?;
    let state = VarStore::new();
    let mut owner = AdamW::new(model.parameters(), config(), builder(&state)).await?;
    let directory = scratch("bnb8");
    let shape = MeshShape::new(1, 1, 2)?;
    let replica = MeshLayout::at(shape, MeshCoord::ORIGIN)?.across(SLICE, Spread::Replica)?;
    let rows = |pieces| {
        replica.clone().across(
            SLICE,
            Spread::Shard {
                tensor_axis: 0,
                pieces: Arc::new(pieces),
            },
        )
    };
    let compute = rows(PieceMap::new(7, 1, &[3], &[0, 1], 2)?)?;
    let samples = ValueLabel {
        layout: replica.clone(),
        dims: [1].into(),
        format: clumsy_tensor::StorageFormat::Dense(DType::F32),
    };
    let first: [&[usize]; 2] = [&[0, 2, 3], &[1]];
    let second: [&[usize]; 2] = [&[0, 1, 2], &[3]];
    let epochs = [
        (PieceMap::new(7, 1, &[2, 4], &[0, 1, 0], 2)?, first),
        (PieceMap::new(7, 1, &[6], &[0, 1], 2)?, second),
    ];
    for (epoch, (pieces, blocks)) in epochs.into_iter().enumerate() {
        let world = World::enter(shape, device).await?;
        let storage = rows(pieces)?;
        let weight = mesh::Parameter {
            name: "weight".into(),
            dims: dims.into(),
            dtype: DType::BF16,
            policy: ParameterPolicy::default(),
        }
        .place(
            storage.clone(),
            GradientPlacement::Via(replica.clone()),
            compute.clone(),
        )?;
        #[cfg(feature = "ggml")]
        let frozen = {
            let mut frozen = mesh::Parameter {
                name: "frozen".into(),
                dims: dims.into(),
                dtype: DType::BF16,
                policy: ParameterPolicy {
                    enabled: false,
                    ..Default::default()
                },
            }
            .place(storage.clone(), GradientPlacement::Frozen, storage)?;
            frozen.encode_frozen_rows()?;
            frozen
        };
        let region = async |[value]: [MeshValue; 1]| Ok([RegionOutput::from(value)]);
        let plan = Rc::new(dry_run(shape, [weight.declared()], region).await?);
        world.agree(&plan).await?;
        let mut seats = Vec::new();
        for coord in shape.coords() {
            let part = VarStore::for_training()?;
            weight.load(coord, &part, &load).await?;
            // Immutable encoded bytes must match even when a new row run
            // crosses the boundary between two parts of the checkpoint.
            #[cfg(feature = "ggml")]
            frozen.load(coord, &part, &load).await?;
            let kept = VarStore::new();
            let adam = AdamW::new(part.parameters(), config(), builder(&kept)).await?;
            assert!(adam.master_weight("weight")?.is_none());
            assert_eq!(
                adam.encoded_moments("weight")?.first_scale.numel(),
                blocks[coord.index(SLICE) as usize].len()
            );
            seats.push(Seat::new(coord, part, kept, adam)?);
        }
        let lineage = Lineage::enter(&world, Some(&directory))?;
        let mut trainer = Trainer::resume(&world, seats, &samples, 0, &lineage).await?;
        let check = async |trainer: &Trainer<'_, f32>, version: u64| -> Result<()> {
            assert_eq!(
                trainer.position(),
                Position {
                    version,
                    cursor: version
                }
            );
            for seat in trainer.seats() {
                let mine = blocks[seat.coord().index(SLICE) as usize];
                assert_eq!(seat.optimizer().parameter_update_count("weight")?, version);
                assert_eq!(*seat.state().metadata(), *state.metadata());
                for (local, whole) in [(seat.model(), &model), (seat.state(), &state)] {
                    for info in whole.info() {
                        let reference = whole.get(&info.name)?;
                        let shard = local.get(&info.name)?;
                        assert!(reference.device().same_device(&device.as_ref()), "{}", info.name);
                        assert!(shard.device().same_device(&device.as_ref()), "{}", info.name);
                        let bytes = to_le_bytes(&reference).await?;
                        let width = match info.dtype {
                            DType::BF16 => 2 * 256,
                            DType::U8 => 256,
                            DType::F32 => 4,
                            other => panic!("unexpected storage {other:?}"),
                        };
                        let parts: Vec<_> = bytes.chunks(width).collect();
                        let expected: Vec<_> = mine.iter().flat_map(|&block| parts[block]).copied().collect();
                        assert_eq!(to_le_bytes(&shard).await?, expected, "{}", info.name);
                    }
                }
            }
            Ok(())
        };
        if epoch == 1 {
            check(&trainer, 1).await?;
        }
        world.start().await?;
        let mut gradient = wave(&dims, 1.3 + epoch as f64);
        for (index, value) in gradient.iter_mut().enumerate() {
            *value *= (1 + index / 256) as f64;
        }
        let each = async |at: &At<'_, f32>| {
            let inputs = at.inputs(|_| unreachable!())?;
            let run = follow(&plan, at.coord(), at.pass(), device, world.exchange(), inputs, region).await?;
            let held = weight.local(at.coord())?.compute.unwrap();
            let seed = placed::<f32>(&part(&gradient, &held), &held.dims(), device)
                .await?
                .into_tensor();
            at.backward(run, [Some(seed)], 0).await
        };
        let version = epoch as u64 + 1;
        let until = Position {
            version,
            cursor: version,
        };
        assert_eq!(trainer.step(until, &plan, each).await?.unwrap().verdict, Commit);
        let seed = placed::<f32>(&gradient, &dims, device).await?.into_tensor();
        owner.step_with(async |_| Ok(Some(seed.clone()))).await?;
        check(&trainer, version).await?;
        if epoch == 0 {
            let saved = trainer.checkpoint(Duration::from_secs(30)).await?.unwrap();
            saved.kept.expect("complete block coverage");
        }
        world.finish().await?;
    }
    std::fs::remove_dir_all(directory)?;
    Ok(())
}

#[test]
fn a_process_alone_goes_on_from_the_checkpoint_of_its_lineage() {
    let kept = scratch("kept");
    let asked = Asked {
        log: Some(kept.clone()),
        checkpoints: vec![2],
        ..Default::default()
    };
    // The run takes a checkpoint in window 2, once two windows have brought it to version 2,
    // and trains on.
    let whole = alone(asked, UNTIL, Vec::new()).unwrap();
    let windows: Vec<u64> = whole.settled.iter().map(|window| window.0).collect();
    assert_eq!((windows, verdicts(&whole)), (vec![0, 1, 3, 4], vec![Commit; 4]));
    let at = Position { version: 2, cursor: 12 };
    let checkpoint = Checkpoint::latest(&kept)
        .unwrap()
        .expect("the lineage holds a checkpoint");
    assert_eq!(
        (
            checkpoint.epoch(),
            checkpoint.window(),
            checkpoint.position(),
            checkpoint.mesh()
        ),
        (1, 2, at, [3, 1, 2])
    );
    let first = Log::<f64>::read(&log_path(&kept, 1)).unwrap();
    let [taken] = &*first.checkpoints else {
        panic!("{:?}", first.checkpoints);
    };
    assert_eq!((taken.window, taken.state, taken.cursor), (2, 2, 12));
    assert_eq!(taken.kept.as_deref(), Ok(checkpoint.token()));
    assert_eq!((first.windows.len(), first.heard), (4, true));

    // A run in the same directory is the next epoch. It starts from the checkpoint, and is
    // left with what the run that went on was left with.
    let asked = Asked {
        log: Some(kept.clone()),
        ..Default::default()
    };
    let rest = alone(asked, UNTIL, Vec::new()).unwrap();
    let stands: Vec<_> = rest.settled.iter().map(|window| (window.1, window.2)).collect();
    let (three, four) = (Position { version: 3, cursor: 18 }, Position { version: 4, cursor: 24 });
    assert_eq!(stands, [(Commit, three), (Commit, four)]);
    assert_eq!(rest.parameters, whole.parameters);
    let second = Log::<f64>::read(&log_path(&kept, 2)).unwrap();
    let header = second.header.clone().unwrap();
    let base = Base {
        epoch: 1,
        window: 2,
        token: checkpoint.token().into(),
    };
    assert_eq!((header.epoch, header.start, header.base), (2, at, Some(base.clone())));

    // So is a process alone that runs the windows of the first log below the checkpoint
    // again, and then those of the second. A replay takes no checkpoint it is asked for.
    let asked = Asked {
        checkpoints: vec![2],
        ..Default::default()
    };
    let replayed = alone(asked, UNTIL, vec![first.below(&base).unwrap(), second]).unwrap();
    assert_eq!((&replayed.parameters, replayed.saved.len()), (&whole.parameters, 0));
}

#[test]
fn a_checkpoint_that_was_changed_is_not_loaded() {
    let saved = |name: &str| {
        let kept = scratch(name);
        let asked = Asked {
            log: Some(kept.clone()),
            checkpoints: vec![2],
            ..Default::default()
        };
        alone(asked, UNTIL, Vec::new()).unwrap();
        kept
    };
    let loads = |kept: &PathBuf| {
        let asked = Asked {
            log: Some(kept.clone()),
            ..Default::default()
        };
        alone(asked, UNTIL, Vec::new()).map_err(|error| format!("{error:#}"))
    };
    // The last byte of a part is of one of its values, which is read against its hash.
    let kept = saved("changed-part");
    let part = kept.join("checkpoint-1-2/model-0-0-1.safetensors");
    let mut bytes = std::fs::read(&part).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    std::fs::write(&part, bytes).unwrap();
    let told = loads(&kept).unwrap_err();
    assert!(told.contains("is not the value its manifest lists"), "{told}");
    // The mark of a window names the bytes of its manifest.
    let kept = saved("changed-manifest");
    let manifest = kept.join("checkpoint-1-2/manifest.json");
    let mut bytes = std::fs::read(&manifest).unwrap();
    bytes.push(b' ');
    std::fs::write(&manifest, bytes).unwrap();
    let told = format!(
        "{:#}",
        Checkpoint::latest(&kept).err().expect("the manifest was changed")
    );
    assert!(
        told.contains("is not the manifest the mark of its window names"),
        "{told}"
    );
    assert!(loads(&kept).unwrap_err().contains("is not the manifest the mark"));
    // A part that is gone is found out too.
    let kept = saved("lost-part");
    std::fs::remove_file(kept.join("checkpoint-1-2/state-0-0-0.safetensors")).unwrap();
    let told = loads(&kept).unwrap_err();
    assert!(told.contains("state-0-0-0.safetensors"), "{told}");
}

/// What `CLUMSY_CONFIG_SET` chooses for `key` in the environment of this test, which is the
/// one its crates were built in when Cargo runs it. A choice of null is no choice.
fn chosen(key: &str) -> Option<String> {
    let set = std::env::var("CLUMSY_CONFIG_SET").unwrap_or_default();
    let choice = (set.split(',').filter_map(|setting| setting.trim().split_once('=')))
        .find(|(name, _)| name.trim() == key)
        .map(|(_, choice)| choice.trim().trim_matches(['"', '\'']).to_owned());
    choice.filter(|choice| choice != "null")
}

#[test]
fn a_checkpoint_whose_stores_take_longer_to_read_than_a_pass_may_is_taken() {
    // Every process reads for longer than its launcher lets a member that runs move nothing:
    // the deadline of a pass and two seconds.
    let (deadline, lingers) = (Duration::from_secs(3), Duration::from_secs(7));
    let kept = scratch("lingers-kept");
    let settings = [
        ("log", kept.to_str().unwrap().to_owned()),
        ("checkpoint", "2".to_owned()),
        ("lingers", lingers.as_millis().to_string()),
    ];
    let began = Instant::now();
    let (ended, seen) = job_within("lingers", &settings, 0, deadline);
    // A build that has the launcher judge the read ends the gang of the first process it
    // finds there. A file may choose as well, and then either build is the one that ran.
    let judged = match chosen("clumsy.mesh.checkpoint.read") {
        Some(choice) => Some(choice == "Running"),
        None if std::env::var_os("CLUMSY_CONFIG").is_none() => Some(false),
        None => None,
    };
    if let End::Failed(told) = &ended {
        assert!(judged != Some(false), "{told}");
        assert!(told.contains(" runs and has moved nothing for 5s"), "{told}");
        return;
    }
    assert!(judged != Some(true), "{ended:?}");
    assert_eq!(ended, End::Finished);
    assert!(began.elapsed() >= lingers);
    let taken = Checkpoint::latest(&kept).unwrap().expect("the job took a checkpoint");
    let at = Position { version: 2, cursor: 12 };
    for (gang, slot) in (0..3).flat_map(|gang| [(gang, 0), (gang, 1)]) {
        let saved = [(2, at, Ok(taken.token().to_owned()))];
        assert_eq!(member(&seen, gang, slot).saved, saved, "gang {gang} slot {slot}");
    }
}

#[test]
fn the_gangs_of_a_job_take_the_checkpoint_a_process_alone_takes() {
    let (kept, own) = (scratch("job-kept"), scratch("own-kept"));
    let settings = [
        ("log", kept.to_str().unwrap().to_owned()),
        ("checkpoint", "2".to_owned()),
    ];
    let (ended, seen) = job("kept", &settings, 0);
    assert_eq!(ended, End::Finished);
    let asked = |directory: &PathBuf, version| Asked {
        log: Some(directory.clone()),
        checkpoints: vec![version],
        ..Default::default()
    };
    let whole = alone(asked(&own, 2), UNTIL, Vec::new()).unwrap();
    agree(&seen, &[0, 1, 2], &whole, true);
    // The two checkpoints are of one position and of one state.
    let theirs = Checkpoint::latest(&kept).unwrap().expect("the job took a checkpoint");
    let ours = Checkpoint::latest(&own)
        .unwrap()
        .expect("the process took a checkpoint");
    let at = Position { version: 2, cursor: 12 };
    for checkpoint in [&theirs, &ours] {
        let of = (checkpoint.epoch(), checkpoint.window(), checkpoint.mesh());
        assert_eq!((of, checkpoint.position()), ((1, 2, [3, 1, 2]), at));
    }
    assert_eq!(theirs.digest(), ours.digest());
    // The hash is of what the processes of replica 0 hold, and every process heard the token.
    let hub = [member(&seen, 0, 0), member(&seen, 0, 1)];
    assert_eq!(*theirs.digest(), *digest(&[&hub[0].held[0][0], &hub[1].held[0][0]]));
    assert_eq!(*ours.digest(), *digest(&[&whole.held[0][0], &whole.held[0][1]]));
    for (gang, slot) in (0..3).flat_map(|gang| [(gang, 0), (gang, 1)]) {
        let saved = [(2, at, Ok(theirs.token().to_owned()))];
        assert_eq!(member(&seen, gang, slot).saved, saved, "gang {gang} slot {slot}");
    }
    assert_eq!(whole.saved, [(2, at, Ok(ours.token().to_owned()))]);
    // A process that is in a step when the window of a checkpoint opens serves it there. Here
    // only the process that opens the windows asks, and it alone is told what came of it.
    let led = scratch("led-kept");
    let settings = [
        ("log", led.to_str().unwrap().to_owned()),
        ("checkpoint", "2".to_owned()),
        ("leads", "yes".to_owned()),
    ];
    let (ended, seen) = job("led", &settings, 0);
    assert_eq!(ended, End::Finished);
    let led = Checkpoint::latest(&led).unwrap().expect("the job took a checkpoint");
    assert_eq!((led.window(), led.position(), led.digest()), (2, at, theirs.digest()));
    for (gang, slot) in (0..3).flat_map(|gang| [(gang, 0), (gang, 1)]) {
        let left = member(&seen, gang, slot);
        let heard = ((gang, slot) == (0, 0)).then(|| (2, at, Ok(led.token().to_owned())));
        assert_eq!(left.saved, Vec::from_iter(heard), "gang {gang} slot {slot}");
        let at = (gang * 2 + slot) as usize * 4;
        assert_eq!(left.settled, whole.settled, "gang {gang} slot {slot}");
        assert_eq!(left.parameters, whole.parameters[at..][..4], "gang {gang} slot {slot}");
    }
    // A checkpoint of another version is of another state.
    let later = scratch("later-kept");
    alone(asked(&later, 3), UNTIL, Vec::new()).unwrap();
    let later = Checkpoint::latest(&later)
        .unwrap()
        .expect("the process took a checkpoint");
    let three = Position { version: 3, cursor: 18 };
    assert_eq!((later.window(), later.position()), (3, three));
    assert_ne!(later.digest(), ours.digest());

    // The checkpoint of the job loads into a mesh of one coordinate, which holds every value
    // whole: each is the parts the processes of replica 0 hold of it, put together.
    let asked = Asked {
        log: Some(kept.clone()),
        ..Default::default()
    };
    let one = alone_on([1, 1, 1], asked, Position { version: 3, ..UNTIL }, Vec::new()).unwrap();
    let [restored] = &*one.held[0] else {
        panic!("a mesh of one coordinate has {} seats", one.held[0].len());
    };
    assert_eq!(restored.len(), hub[0].held[0][0].len());
    for (store, name, places, bits) in restored {
        assert_eq!(*places, (0..bits.len()).collect::<Vec<_>>(), "{store} {name}");
        let mut whole = vec![None; bits.len()];
        for part in hub.iter().map(|left| &left.held[0][0]) {
            let part = part.iter().find(|value| (&value.0, &value.1) == (store, name));
            let (_, _, places, bits) = part.unwrap_or_else(|| panic!("replica 0 holds no {store} {name}"));
            for (place, bits) in places.iter().zip(bits) {
                assert!(whole[*place].is_none_or(|known| known == *bits), "{store} {name}");
                whole[*place] = Some(*bits);
            }
        }
        let bits: Vec<_> = bits.iter().copied().map(Some).collect();
        assert_eq!(whole, bits, "{store} {name}");
    }
    // It stands where the checkpoint does, and its next window is the third step.
    let stands: Vec<_> = one.settled.iter().map(|window| (window.1, window.2)).collect();
    assert_eq!(stands, [(Commit, three)]);
}

/// How far apart two processes hold the values of one kind: how many of their elements
/// differ, and by at most how much, as the difference over the size of the value it is from
/// and as the count of representable values of the element type between the two.
#[cfg(all(feature = "cuda", feature = "hip"))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Apart {
    differ: usize,
    of: usize,
    relative: f64,
    steps: u64,
}

#[cfg(all(feature = "cuda", feature = "hip"))]
impl Apart {
    /// Take in `ours` against `theirs`, which are `f32` if they are `single`.
    fn take(&mut self, ours: f64, theirs: f64, single: bool) {
        assert!(ours.is_finite() && theirs.is_finite(), "{ours} against {theirs}");
        // The bits of a number as an integer that is ordered as the numbers are.
        let ordered = |value: f64| -> i64 {
            if single {
                let bits = (value as f32).to_bits() as i32;
                i64::from(if bits < 0 { i32::MIN - bits } else { bits })
            } else {
                let bits = value.to_bits() as i64;
                if bits < 0 { i64::MIN - bits } else { bits }
            }
        };
        self.of += 1;
        // A zero of the other sign is another state to a checkpoint, and no step away.
        self.differ += usize::from(ours.to_bits() != theirs.to_bits());
        if theirs != 0. {
            self.relative = self.relative.max((ours - theirs).abs() / theirs.abs());
        }
        self.steps = self.steps.max(ordered(ours).abs_diff(ordered(theirs)));
    }

    /// Both of two.
    fn with(self, other: Self) -> Self {
        Self {
            differ: self.differ + other.differ,
            of: self.of + other.of,
            relative: self.relative.max(other.relative),
            steps: self.steps.max(other.steps),
        }
    }
}

#[cfg(all(feature = "cuda", feature = "hip"))]
impl core::fmt::Display for Apart {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let Self {
            differ,
            of,
            relative,
            steps,
        } = self;
        match differ {
            0 => write!(f, "the same bits"),
            _ => write!(
                f,
                "{differ} of {of} elements differ, by at most {steps} steps ({relative:.1e} of the value)"
            ),
        }
    }
}

/// The kinds of value a replica holds that a step changes.
#[cfg(all(feature = "cuda", feature = "hip"))]
const KINDS: [&str; 3] = ["parameters", "first moments", "second moments"];

/// How far apart `ours` and `theirs` hold each of the [`KINDS`] at the checkpoint both took
/// last, as two processes at one slice.
#[cfg(all(feature = "cuda", feature = "hip"))]
fn apart(ours: &Left, theirs: &Left, single: bool) -> [Apart; 3] {
    let mut apart = [Apart::default(); 3];
    let last = |left: &Left| left.held.last().expect("a checkpoint")[0].clone();
    let (ours, theirs) = (last(ours), last(theirs));
    assert_eq!(ours.len(), theirs.len(), "the processes hold other values");
    for (ours, theirs) in ours.iter().zip(&theirs) {
        assert_eq!(ours.0, theirs.0);
        assert_eq!(
            (&ours.1, &ours.2),
            (&theirs.1, &theirs.2),
            "the processes hold other values"
        );
        let kind = match (&*ours.0, &*ours.1) {
            ("model", _) => 0,
            (_, name) if name.contains("first_moment") => 1,
            (_, name) if name.contains("second_moment") => 2,
            (_, name) => panic!("{name} is no moment"),
        };
        for (ours, theirs) in ours.3.iter().zip(&theirs.3) {
            apart[kind].take(f64::from_bits(*ours), f64::from_bits(*theirs), single);
        }
    }
    assert!(
        apart.iter().all(|apart| apart.of > 0),
        "a kind of value is held by neither"
    );
    apart
}

/// Replicas on the CPU, on a CUDA card and on a HIP card train one model as the gangs of one
/// job, and are held to one state bit for bit: every replica takes the same cotangents, since
/// what the replicas exchange crosses as the bits it is, and on these devices each operation
/// of the optimizer's step rounds alike in the default build. The optimizer promises that for
/// no device, so this test is what says it of the two cards it runs on. A checkpoint of such a
/// job has its mark.
///
/// A job with a card in it is still not the job on the CPU: what a card computes of a window
/// can differ from the CPU's in its last places, and every replica then steps on that. The run
/// says how far each job is from the job on the CPU, after a few windows and after many and
/// in each element type, and holds that to finite values and the same verdicts only.
///
/// The members of a gang share a card, which the development device lock does not admit: hold
/// the locks of both cards around the command and leave `CLUMSY_DEVICE_LOCK` off.
#[cfg(all(feature = "cuda", feature = "hip"))]
#[test]
#[ignore = "requires a CUDA and a HIP owner and matching images"]
fn the_replicas_of_a_job_hold_one_state_on_whatever_devices_they_train() {
    // What the members of a job of three replicas on `devices` were left with, in the order
    // of their gangs and slots: each takes a checkpoint at the last of its `windows`.
    let job = |devices: &str, element: &str, windows: u64| -> Vec<Left> {
        let name = format!("classes-{element}-{windows}-{}", devices.replace('+', "-"));
        let logs = scratch(&name);
        let settings = [
            ("log", logs.to_str().unwrap().to_owned()),
            ("devices", devices.to_owned()),
            ("element", element.to_owned()),
            ("until", windows.to_string()),
            ("checkpoint", windows.to_string()),
        ];
        // The first pass on a card loads its kernels.
        let (ended, seen) = job_within(&name, &settings, 0, Duration::from_secs(300));
        assert_eq!(ended, End::Finished, "{devices} in {element}");
        let members = (0..3).flat_map(|gang| [(gang, 0), (gang, 1)]);
        members.map(|(gang, slot)| member(&seen, gang, slot)).collect()
    };
    let verdicts = |left: &Left| -> Vec<_> { left.settled.iter().map(|window| (window.0, window.1)).collect() };
    let losses = |left: &Left| -> Vec<_> { left.settled.iter().map(|window| window.3).collect() };
    // How far apart two jobs hold each of the kinds, over all their members.
    let between = |ours: &[Left], theirs: &[Left], single: bool| -> [Apart; 3] {
        let mut all = [Apart::default(); 3];
        for (ours, theirs) in ours.iter().zip(theirs) {
            let one = apart(ours, theirs, single);
            all = core::array::from_fn(|kind| all[kind].with(one[kind]));
        }
        all
    };
    for (element, windows) in [("f64", 4), ("f64", 64), ("f32", 4), ("f32", 64)] {
        let single = element == "f32";
        let alone = job("cpu+cpu+cpu", element, windows);
        let mut cards = Vec::new();
        for devices in ["cuda+cuda+cuda", "hip+hip+hip", "cpu+cuda+hip"] {
            let left = job(devices, element, windows);
            // Each replica holds what replica 0 holds at its slice, and the checkpoint is marked.
            let mut own = [Apart::default(); 3];
            for (at, member) in left.iter().enumerate() {
                let one = apart(member, &left[at % 2], single);
                own = core::array::from_fn(|kind| own[kind].with(one[kind]));
            }
            assert!(
                own.iter().all(|apart| apart.differ == 0),
                "{devices} in {element}: {own:?}"
            );
            let kept = &left[0].saved.last().expect("a checkpoint").2;
            assert!(kept.is_ok(), "{devices} in {element}: {kept:?}");
            // A replica on a card commits the windows the CPU commits.
            for (at, member) in left.iter().enumerate() {
                assert_eq!(verdicts(member), verdicts(&alone[at]), "member {at} on {devices}");
            }

            // The windows whose loss the job says otherwise than the job on the CPU does.
            let (ours, theirs) = (losses(&left[0]), losses(&alone[0]));
            let other: Vec<_> = (ours.iter().zip(&theirs).enumerate())
                .filter(|(_, (ours, theirs))| ours != theirs)
                .map(|(window, _)| window)
                .collect();
            let loss = match other.first() {
                Some(first) => format!("another loss in {} windows, from window {first}", other.len()),
                None => "the same losses".into(),
            };
            println!("{element}, {windows} windows, replicas on {devices}, against the job on the CPU: {loss}");
            for (kind, apart) in KINDS.iter().zip(between(&left, &alone, single)) {
                println!("  {kind}: {apart}");
            }
            cards.push(left);
        }
        println!("{element}, {windows} windows, the job on CUDA against the job on HIP:");
        for (kind, apart) in KINDS.iter().zip(between(&cards[0], &cards[1], single)) {
            println!("  {kind}: {apart}");
        }
    }
}

/// A gang on a card that is lost is taken back on a checkpoint the replica on the CPU wrote,
/// takes the steps that are left and ends holding what the others hold, bit for bit and on its
/// card. It runs as the test above does, under the locks of both cards.
#[cfg(all(feature = "cuda", feature = "hip"))]
#[test]
#[ignore = "requires a CUDA and a HIP owner and matching images"]
fn a_gang_on_a_card_that_is_lost_is_taken_back_on_a_checkpoint() {
    // The last member of the gang is killed inside window 1.
    for (gang, device) in [(1, "cuda"), (2, "hip")] {
        let logs = scratch(&format!("back-{device}"));
        let settings = [
            ("log", logs.to_str().unwrap().to_owned()),
            ("devices", "cpu+cuda+hip".to_owned()),
            ("dies", format!("1:{gang}:1")),
            ("admits", "30000".to_owned()),
            ("checkpoint", "4".to_owned()),
        ];
        let (ended, seen) = job_within(&format!("back-{device}"), &settings, 1, Duration::from_secs(300));
        assert_eq!(ended, End::Finished, "{device}");
        // Window 2 is the checkpoint the gang comes back on, and window 3 takes it back.
        let log = Log::<f64>::read(&log_path(&logs, 1)).unwrap();
        let steps = vec![(0, Commit), (1, Void), (3, Commit), (4, Commit), (5, Commit)];
        assert_eq!(came(&log), (steps, vec![(2, true), (6, true)]), "{device}");
        let after = [(3, 2, 12), (4, 3, 18), (5, 4, 24)];
        for slot in 0..2 {
            let (hub, returned) = (member(&seen, 0, slot), member(&seen, gang, slot));
            let stands = returned.settled.iter().map(|window| (window.0, window.1, window.2));
            let expected = after.map(|(window, version, cursor)| (window, Commit, Position { version, cursor }));
            assert_eq!(stands.collect::<Vec<_>>(), expected, "{device} slot {slot}");
            // What it held at the last checkpoint, which is the one every process asked for.
            assert_eq!((hub.held.len(), hub.saved.len()), (1, 1), "{device} slot {slot}");
            assert_eq!(returned.held, hub.held, "{device} slot {slot}");
            assert_eq!(returned.saved, hub.saved, "{device} slot {slot}");
        }
    }
}

#[test]
fn a_job_that_loses_its_hub_goes_on_from_its_checkpoint() {
    // A job whose hub is lost after the checkpoint in window `base`, where the run stands at
    // `at`: its second epoch starts there, and its members end with what a process alone
    // holds that runs the windows of the first log below the checkpoint again and then those
    // of the second, bit for bit or else by value.
    let resumed = |name: &str, settings: &[(&str, &str)], base: u64, at: Position, bits: bool| {
        let kept = scratch(&format!("{name}-kept"));
        let mut all = vec![("log", kept.to_str().unwrap().to_owned())];
        all.extend(settings.iter().map(|(name, value)| (*name, (*value).to_owned())));
        let (ended, seen) = job(name, &all, 3);
        assert_eq!(ended, End::Finished, "{name}");
        let first = Log::<f64>::read(&log_path(&kept, 1)).unwrap();
        let second = Log::<f64>::read(&log_path(&kept, 2)).unwrap();
        let taken = first.checkpoints.iter().find(|taken| taken.window == base);
        let token = taken.and_then(|taken| taken.kept.clone().ok());
        let token = token.unwrap_or_else(|| panic!("{name}: {:?}", first.checkpoints));
        let header = second.header.clone().unwrap();
        let base = Base {
            epoch: 1,
            window: base,
            token,
        };
        assert_eq!((header.epoch, header.start), (2, at), "{name}");
        assert_eq!(header.base, Some(base.clone()), "{name}");
        let after = second.windows.len();
        let replayed = alone(Asked::default(), UNTIL, vec![first.below(&base).unwrap(), second]).unwrap();
        let from = replayed.settled.len() - after;
        for (gang, slot) in (0..3).flat_map(|gang| [(gang, 0), (gang, 1)]) {
            let left = member(&seen, gang, slot);
            let at = (gang * 2 + slot) as usize * 4;
            assert_eq!(
                left.settled,
                replayed.settled[from..],
                "{name}: gang {gang} slot {slot}"
            );
            let (theirs, ours) = (&left.parameters, &replayed.parameters[at..][..4]);
            match bits {
                true => assert_eq!(theirs, ours, "{name}: gang {gang} slot {slot}"),
                false => assert_eq!(numbers(theirs), numbers(ours), "{name}: gang {gang} slot {slot}"),
            }
        }
        replayed
    };
    // The last member of gang 0 is killed in the window after the checkpoint.
    let settings = [("checkpoint", "2"), ("dies", "1:0:3")];
    let at = Position { version: 2, cursor: 12 };
    let replayed = resumed("after", &settings, 2, at, true);
    // The run is that of a process alone that never stopped.
    let plain = alone(Asked::default(), UNTIL, Vec::new()).unwrap();
    assert_eq!(replayed.parameters, plain.parameters);

    // Window 1 is skipped for sample 7, and window 2 is void: the last member of gang 1 is
    // killed in it. The checkpoint is taken after window 3, which the gangs that stand took
    // four samples in, and then the hub is lost.
    let settings = [("checkpoint", "2"), ("poison", "7:8"), ("dies", "1:1:2+1:0:5")];
    let at = Position { version: 2, cursor: 16 };
    let replayed = resumed("around", &settings, 4, at, false);
    assert_eq!(verdicts(&replayed), [Commit, Skip, Void, Commit, Commit, Commit]);
}

#[test]
fn an_epoch_starts_from_the_last_window_that_was_marked() {
    let plain = alone(Asked::default(), UNTIL, Vec::new()).unwrap();
    let run = |name: &str, checkpoints: &str, falls: &str| {
        let kept = scratch(&format!("{name}-kept"));
        let settings = [
            ("log", kept.to_str().unwrap().to_owned()),
            ("checkpoint", checkpoints.to_owned()),
            ("falls", falls.to_owned()),
        ];
        let (ended, seen) = job(name, &settings, 2);
        (ended, seen, kept)
    };
    // What the second epoch of a job says it starts from, when every member ends with what a
    // process alone that never stopped holds.
    let started = |name: &str, checkpoints: &str, falls: &str| {
        let (ended, seen, kept) = run(name, checkpoints, falls);
        assert_eq!(ended, End::Finished, "{name}");
        for (gang, slot) in (0..3).flat_map(|gang| [(gang, 0), (gang, 1)]) {
            let at = (gang * 2 + slot) as usize * 4;
            let left = member(&seen, gang, slot);
            assert_eq!(
                left.parameters,
                plain.parameters[at..][..4],
                "{name}: gang {gang} slot {slot}"
            );
        }
        let header = Log::<f64>::read(&log_path(&kept, 2)).unwrap().header.unwrap();
        (header.base.map(|base| (base.epoch, base.window)), header.start)
    };
    // The process that opens the windows is killed where it would take the checkpoint of
    // version 2. No window is marked, and the next epoch starts where the program does.
    let from = started("unmarked", "2", "1:0:0:2:before");
    assert_eq!(from, (None, Position::default()));
    // With the checkpoint of version 1 marked before it, the next epoch starts from that one.
    let from = started("marked-before", "1:2", "1:0:0:2:before");
    assert_eq!(from, (Some((1, 1)), Position { version: 1, cursor: 6 }));
    // Killed once it has taken the checkpoint, it leaves a mark the next epoch starts from.
    let from = started("marked", "2", "1:0:0:2:after");
    let at = Position { version: 2, cursor: 12 };
    assert_eq!(from, (Some((1, 2)), at));

    // A member of another gang is killed where it would take the checkpoint. The window loses
    // its gang, and has its mark all the same: the state is what replica 0 wrote.
    let (ended, seen, kept) = run("spoke", "2", "1:1:1:2:before");
    let End::Failed(reason) = ended else {
        panic!("a job outlived its gang: {ended:?}");
    };
    assert!(reason.starts_with("gang 1: "), "{reason}");
    let checkpoint = Checkpoint::latest(&kept).unwrap().expect("the window was marked");
    assert_eq!(
        (checkpoint.epoch(), checkpoint.window(), checkpoint.position()),
        (1, 2, at)
    );
    let log = Log::<f64>::read(&log_path(&kept, 1)).unwrap();
    let kept: Vec<_> = log.checkpoints.iter().map(|taken| taken.kept.as_deref()).collect();
    assert_eq!(kept, [Ok(checkpoint.token())]);
    // The gangs that stand train on, and heard of the mark.
    for gang in [0, 2] {
        let left = member(&seen, gang, 0);
        assert_eq!(left.saved, [(2, at, Ok(checkpoint.token().to_owned()))], "gang {gang}");
        assert_eq!(
            left.settled.last().map(|window| window.2.version),
            Some(4),
            "gang {gang}"
        );
    }
}

#[test]
fn a_decider_killed_between_a_manifest_and_its_mark_leaves_the_window_unmarked() {
    let plain = alone(Asked::default(), UNTIL, Vec::new()).unwrap();
    let kept = scratch("unmarked-manifest-kept");
    let settings = [
        ("log", kept.to_str().unwrap().to_owned()),
        ("checkpoint", "1:2".to_owned()),
    ];
    // The process that decides the windows holds each time it has written a manifest. It
    // goes on from the first hold and marks the window of version 1. At the second it is
    // killed from outside: the window of version 2 has its manifest by then, and no mark.
    let (ended, seen) = job_holding("unmarked-manifest", &settings, 2, "checkpoint.manifest.after", 2);
    assert_eq!(ended, End::Finished);
    let mut marks: Vec<_> = (std::fs::read_dir(&kept).unwrap())
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|name| name.starts_with("done-1-"))
        .collect();
    marks.sort();
    assert_eq!(marks, ["done-1-1"]);
    // A checkpoint takes a window of its own: the steps took the windows 0 and 2, and the
    // checkpoints 1 and 3.
    assert!(kept.join("checkpoint-1-3").join("manifest.json").is_file());
    // The next epoch starts from the mark, and every member ends with what a process alone
    // that never stopped holds.
    let header = Log::<f64>::read(&log_path(&kept, 2)).unwrap().header.unwrap();
    let at = Position { version: 1, cursor: 6 };
    assert_eq!(
        (header.base.map(|base| (base.epoch, base.window)), header.start),
        (Some((1, 1)), at)
    );
    for (gang, slot) in (0..3).flat_map(|gang| [(gang, 0), (gang, 1)]) {
        let at = (gang * 2 + slot) as usize * 4;
        let left = member(&seen, gang, slot);
        assert_eq!(left.parameters, plain.parameters[at..][..4], "gang {gang} slot {slot}");
    }
}

#[test]
fn an_epoch_that_another_has_followed_takes_no_more_checkpoints() {
    // A job that takes a checkpoint at the versions 1 and 3. Before the second, the next
    // epoch of its lineage begins, as it does when another launcher is given the directory.
    let kept = scratch("followed-kept");
    let settings = [
        ("log", kept.to_str().unwrap().to_owned()),
        ("checkpoint", "1:3".to_owned()),
        ("followed", "3".to_owned()),
    ];
    let (ended, seen) = job("followed", &settings, 3);
    // The process that would mark the window is refused, which ends the job though it has
    // restarts left.
    assert_eq!(ended, End::Refused { gang: 0, slot: 0 });
    let why = said(&seen, 0, 0);
    assert!(
        why.contains("epoch 2 has begun") && why.contains("epoch 1 marks no more windows"),
        "{why}"
    );
    // The lineage holds the one mark the first epoch made while it was the last.
    let mut marks: Vec<_> = (std::fs::read_dir(&kept).unwrap())
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|name| name.starts_with("done-"))
        .collect();
    marks.sort();
    assert_eq!(marks, ["done-1-1"]);
    // The epoch that followed resumes from it, and so does whoever looks for the newest.
    let checkpoint = Checkpoint::latest(&kept).unwrap().expect("the first window was marked");
    let at = Position { version: 1, cursor: 6 };
    assert_eq!(
        (checkpoint.epoch(), checkpoint.window(), checkpoint.position()),
        (1, 1, at)
    );
    let latest = Ledger::open(&kept).unwrap().latest().unwrap();
    let latest = latest.map(|(epoch, base)| (epoch, base.map(|base| (base.epoch, base.window, base.token))));
    assert_eq!(latest, Some((2, Some((1, 1, checkpoint.token().into())))));
    // The log of the first epoch says the one checkpoint that was kept.
    let log = Log::<f64>::read(&log_path(&kept, 1)).unwrap();
    let said: Vec<_> = log.checkpoints.iter().map(|taken| taken.kept.as_deref()).collect();
    assert_eq!(said, [Ok(checkpoint.token())]);

    // A process alone whose lineage another run goes on in is refused the same way.
    let kept = scratch("followed-alone");
    let asked = Asked {
        log: Some(kept.clone()),
        checkpoints: vec![1, 3],
        followed: Some(3),
        ..Default::default()
    };
    let Err(error) = alone(asked, UNTIL, Vec::new()) else {
        panic!("a run outlived its lineage");
    };
    assert_eq!(exit_status(&error), 78, "{error:#}");
    assert!(
        format!("{error:#}").contains("epoch 1 marks no more windows"),
        "{error:#}"
    );
    let ledger = Ledger::open(&kept).unwrap();
    assert!(ledger.marked(1, 1).unwrap().is_some());
    assert_eq!(ledger.marked(1, 4).unwrap(), None);
}

#[test]
fn a_checkpoint_that_is_not_one_state_has_no_mark_and_the_run_goes_on() {
    let plain = alone(Asked::default(), UNTIL, Vec::new()).unwrap();
    let at = Position { version: 2, cursor: 12 };
    // The name of a part is taken in the directory of the checkpoint of window 2.
    let taken = |kept: &std::path::Path, part: &str| {
        let directory = kept.join("checkpoint-1-2");
        std::fs::create_dir(&directory).unwrap();
        std::fs::write(directory.join(part), "").unwrap();
    };
    let cases = [
        (None, "slot 0: a part was not written"),
        (
            Some(Odd::Slices),
            "(replica 0, stage 0, slice 1) holds another state than the checkpoint owners wrote",
        ),
        (
            Some(Odd::Replicas),
            "(replica 1, stage 0, slice 0) holds another state than the checkpoint owners wrote",
        ),
        (Some(Odd::Short), "the parts of odd of the model stores do not cover it"),
        (
            Some(Odd::Known),
            "odd of the model stores is not known as other by every holder",
        ),
        (Some(Odd::Shadow), "other names two values of the model stores"),
    ];
    for (case, (odd, cause)) in cases.into_iter().enumerate() {
        let kept = scratch(&format!("unmarked-{case}"));
        if odd.is_none() {
            taken(&kept, "state-0-0-1.safetensors");
        }
        let asked = Asked {
            log: Some(kept.clone()),
            checkpoints: vec![2],
            odd,
            ..Default::default()
        };
        let left = alone(asked, UNTIL, Vec::new()).unwrap();
        let [(2, stood, Err(told))] = &*left.saved else {
            panic!("{cause}: {:?}", left.saved);
        };
        assert!(told.contains(cause), "{told}");
        assert_eq!(*stood, at, "{cause}");
        assert!(Checkpoint::latest(&kept).unwrap().is_none(), "{cause}");
        let log = Log::<f64>::read(&log_path(&kept, 1)).unwrap();
        let said: Vec<_> = log.checkpoints.iter().map(|taken| taken.kept.clone()).collect();
        assert_eq!(said, [Err(told.as_str().into())], "{cause}");
        // The run went on, and ends where one that takes no checkpoint does.
        assert_eq!(
            (verdicts(&left), &left.parameters),
            (vec![Commit; 4], &plain.parameters),
            "{cause}"
        );
    }

    // In a job every process hears why the window has no mark: a part the other member of the
    // hub could not write, and a state another gang holds differently.
    let cases = [
        ("taken", None, "slot 1: a part was not written"),
        (
            "apart",
            Some("replicas"),
            "gang 1, slot 0 holds another state than the checkpoint owners wrote",
        ),
    ];
    for (name, odd, cause) in cases {
        let kept = scratch(&format!("{name}-kept"));
        let mut settings = vec![
            ("log", kept.to_str().unwrap().to_owned()),
            ("checkpoint", "2".to_owned()),
        ];
        match odd {
            Some(odd) => settings.push(("odd", odd.to_owned())),
            None => taken(&kept, "state-0-0-1.safetensors"),
        }
        let (ended, seen) = job(name, &settings, 0);
        assert_eq!(ended, End::Finished, "{name}");
        assert!(Checkpoint::latest(&kept).unwrap().is_none(), "{name}");
        for (gang, slot) in (0..3).flat_map(|gang| [(gang, 0), (gang, 1)]) {
            let left = member(&seen, gang, slot);
            let [(2, stood, Err(told))] = &*left.saved else {
                panic!("{name}: {:?}", left.saved);
            };
            assert!(told.contains(cause) && *stood == at, "{name}: {told}");
            let at = (gang * 2 + slot) as usize * 4;
            assert_eq!(
                left.parameters,
                plain.parameters[at..][..4],
                "{name}: gang {gang} slot {slot}"
            );
        }
    }
}

#[clumsy_compute_macros::test]
async fn adamw_cannot_merge_a_binding_with_another_owners_alias() -> Result<()> {
    let shape = MeshShape::new(1, 1, 2)?;
    let world = World::enter(shape, &Device::Cpu).await?;
    let samples = ValueLabel {
        layout: MeshLayout::at(shape, MeshCoord::ORIGIN)?,
        dims: DIMS[0].into(),
        format: clumsy_tensor::StorageFormat::Dense(DType::F64),
    };
    let mut seats = Vec::new();
    for (coord, name) in shape.coords().zip(["tied", "weight"]) {
        let model = VarStore::new();
        model.insert_parameter(name, TensorMut::from_slice(&[1f64], &[1])?)?;
        if name == "weight" {
            model.alias("tied", name)?;
        }
        let state = VarStore::new();
        let adam = AdamW::new_typed(model.parameters(), config::<f64>(), builder::<f64>(&state)).await?;
        seats.push(Seat::new(coord, model, state, adam)?);
    }
    let directory = scratch("binding-alias");
    let lineage = Lineage::enter(&world, Some(&directory))?;
    let result = Trainer::resume(&world, seats, &samples, 0, &lineage).await;
    let error = result.err().expect("incompatible AdamW bindings");
    assert_eq!(exit_status(&error), 78, "{error:#}");
    assert!(
        format!("{error:#}").contains("conflicting AdamW alias tied"),
        "{error:#}"
    );
    std::fs::remove_dir_all(directory)?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_parameter_can_move_from_replica_one_to_an_empty_seat_but_not_disappear() -> Result<()> {
    use clumsy_tensor::mesh::Spread;
    let shape = MeshShape::new(2, 1, 1)?;
    let root = MeshLayout::at(shape, MeshCoord::ORIGIN)?;
    let samples = ValueLabel {
        layout: root.across(
            REPLICA,
            Spread::Shard {
                tensor_axis: 0,
                pieces: Arc::new(PieceMap::new(2, 1, &[1], &[0, 1], 2)?),
            },
        )?,
        dims: [2, WIDTH].into(),
        format: clumsy_tensor::StorageFormat::Dense(DType::F64),
    };
    let directory = scratch("pinned");
    for (epoch, owner, length) in [(1, 1, WIDTH), (2, 0, WIDTH), (3, 0, WIDTH - 1), (4, 0, 0)] {
        let world = World::enter(shape, &Device::Cpu).await?;
        let mut seats = Vec::new();
        for coord in shape.coords() {
            let model = VarStore::for_training()?;
            if coord.index(REPLICA) == owner && length != 0 {
                let value = if epoch == 1 { 1f64 } else { 0. };
                model.insert_parameter("scale", TensorMut::from_slice(&vec![value; length], &[length])?)?;
                model.declare_held("scale", Held::new(&[WIDTH], [(0, 0..length)])?)?;
                model.alias("tied", "scale")?;
            }
            let state = VarStore::new();
            let adam = AdamW::for_seat(
                model.parameters(),
                config::<f64>(),
                Default::default(),
                Default::default(),
                builder::<f64>(&state),
            )
            .await?;
            seats.push(Seat::new(coord, model, state, adam)?);
        }
        let lineage = Lineage::enter(&world, Some(&directory))?;
        let result = Trainer::resume(&world, seats, &samples, 0, &lineage).await;
        if length != WIDTH {
            let error = result.err().expect("incomplete destination");
            assert_eq!(exit_status(&error), 78, "{error:#}");
            assert!(format!("{error:#}").contains("scale"), "{error:#}");
            assert!(!log_path(&directory, epoch).exists());
            continue;
        }
        let mut trainer = result?;
        world.start().await?;
        if epoch == 1 {
            trainer
                .checkpoint(Duration::from_secs(30))
                .await?
                .unwrap()
                .kept
                .expect("one writer");
            let parts = directory.join("checkpoint-1-0");
            assert!(parts.join("model-1-0-0.safetensors").is_file());
            assert!(!parts.join("model-0-0-0.safetensors").exists());
        } else {
            let seat = &trainer.seats()[0];
            assert_eq!(bits::<f64>(&seat.model().get("tied")?).await?, [1f64.to_bits(); WIDTH]);
            assert!(seat.optimizer().moments("tied").is_ok());
            assert!(trainer.seats()[1].state().info().is_empty());
        }
        world.finish().await?;
    }
    std::fs::remove_dir_all(directory)?;
    Ok(())
}

#[test]
fn what_a_lineage_cannot_give_a_run_is_refused() {
    // A member whose epoch has no record in the lineage of its job, and a job that was
    // launched without a lineage.
    let kept = scratch("refused-kept");
    let cases = [
        ("unrecorded", "epoch 1 has no record in the lineage at"),
        ("unkept", "this job keeps no lineage"),
    ];
    for (name, cause) in cases {
        let settings = [("log", kept.to_str().unwrap().to_owned()), (name, "yes".to_owned())];
        let (ended, seen) = job(name, &settings, 2);
        let End::Refused { gang, slot } = ended else {
            panic!("{name}: {ended:?}");
        };
        let told = said(&seen, gang, slot);
        assert!(told.contains(cause), "{name}: {told}");
    }

    let refused = |mesh: [u32; 3], asked: Asked, cause: &str| {
        let error = alone_on(mesh, asked, UNTIL, Vec::new()).unwrap_err();
        let told = format!("{error:#}");
        assert!(told.contains(cause), "{told}");
        assert_eq!(exit_status(&error), 78, "{told}");
    };
    // A checkpoint asked of a driver that keeps nothing.
    let asked = Asked {
        checkpoints: vec![1],
        ..Default::default()
    };
    refused([3, 1, 2], asked, "a checkpoint is kept in a lineage");

    // A value that no checkpoint cuts is refused where the driver that keeps a lineage is
    // built, and not after the training up to the first checkpoint. A driver that keeps
    // nothing trains with it.
    let coded = |log: Option<PathBuf>| Asked {
        log,
        encoded: true,
        ..Default::default()
    };
    let cause = "is encoded; a checkpoint cuts only dense values and whole Q8_0 rows";
    refused([1, 1, 1], coded(Some(scratch("coded"))), cause);
    alone_on([1, 1, 1], coded(None), UNTIL, Vec::new()).unwrap();

    // Two lineages with a checkpoint each: one of the program's values, and one of a value
    // more.
    let (kept, more) = (scratch("plain-kept"), scratch("more-kept"));
    let saves = |directory: &PathBuf, odd| Asked {
        log: Some(directory.clone()),
        checkpoints: vec![2],
        odd,
        ..Default::default()
    };
    alone(saves(&kept, None), UNTIL, Vec::new()).unwrap();
    alone(saves(&more, Some(Odd::Same)), UNTIL, Vec::new()).unwrap();
    let loads = |directory: &PathBuf, odd, undescribed| Asked {
        log: Some(directory.clone()),
        odd,
        undescribed,
        ..Default::default()
    };
    // A checkpoint holds a value the program lacks, and a program a value its checkpoint lacks.
    let cause = "the checkpoint holds odd in its model stores, and no seat of this process does";
    refused([3, 1, 2], loads(&more, None, false), cause);
    // Each member can fit its local subset. The union still has to cover the
    // base before any member may run another step.
    let (end, seen) = job("missing-owner", &[("log", more.display().to_string())], 0);
    let End::Refused { gang, slot } = end else {
        panic!("{end:?}")
    };
    let cause = said(&seen, gang, slot);
    assert!(cause.contains("no seat holds odd"), "{cause}");
    let cause = "holds odd in its model store, and the checkpoint does not";
    refused([3, 1, 2], loads(&kept, Some(Odd::Same), false), cause);
    // A mesh of one coordinate that does not say its tensors are whole values.
    let cause = "is not the value the checkpoint holds";
    refused([1, 1, 1], loads(&kept, None, true), cause);
    // What was refused wrote nothing, and the lineage still loads.
    let left = alone(loads(&more, Some(Odd::Same), false), UNTIL, Vec::new()).unwrap();
    assert_eq!(left.settled.last().map(|window| window.2.version), Some(4));
}

#[test]
fn a_mesh_whose_reports_have_no_room_is_refused_where_its_driver_is_built() {
    // A driver of no seats on a mesh of these extents, which keeps a lineage in `kept` when
    // it is given one. It is refused either way: for its mesh, or else for what it was
    // handed.
    let built = |[replicas, stages, slices]: [u32; 3], kept: Option<PathBuf>| {
        let made: Result<()> = clumsy_runtime::run(async {
            let world = World::enter(MeshShape::new(replicas, stages, slices)?, &Device::Cpu).await?;
            let samples = ValueLabel {
                layout: MeshLayout::at(world.mesh(), MeshCoord::ORIGIN)?,
                dims: DIMS[0].into(),
                format: clumsy_tensor::StorageFormat::Dense(DType::F64),
            };
            match kept {
                Some(directory) => {
                    let lineage = Lineage::enter(&world, Some(&directory))?;
                    Trainer::<f64>::resume(&world, Vec::new(), &samples, 0, &lineage).await?;
                }
                None => {
                    Trainer::<f64>::new(&world, Vec::new(), &samples, 0, UNTIL)?;
                }
            }
            Ok(())
        });
        let error = made.expect_err("a driver of no seats");
        (exit_status(&error), format!("{error:#}"))
    };
    // What a driver says of a window fits the reports of 53 replicas, and not those of 54.
    let narrow = "a mesh of 54 replicas leaves what a process says of a window 55 bytes, and this driver says up to 56";
    let unseated = "this process was given no seat";
    let uncut = "the samples are not cut along the replica axis, which has 53";
    for keeps in [false, true] {
        let kept = |name: &str| keeps.then(|| scratch(name));
        let (status, told) = built([54, 1, 1], kept("narrow"));
        assert!(status == 78 && told.contains(narrow), "{keeps}: {status}, {told}");
        let (status, told) = built([53, 1, 1], kept("roomy"));
        let handed = if keeps { unseated } else { uncut };
        assert!(status == 78 && told.contains(handed), "{keeps}: {status}, {told}");
    }
}

#[test]
fn a_seat_holds_what_its_optimizer_steps() {
    let made: Result<Vec<(u8, String)>> = clumsy_runtime::run(async {
        let coord = MeshCoord::new(0, 0, 0);
        let store = |phase: f64| -> Result<VarStore> {
            let store = VarStore::new();
            store.insert_parameter("scale", TensorMut::from_slice(&wave(&[4], phase), &[4])?)?;
            Ok(store)
        };
        let told = |seat: Result<Seat<f64>>| {
            let error = seat.err().expect("the seat is refused");
            (exit_status(&error), format!("{error:#}"))
        };
        let mut all = Vec::new();
        // The seat of the stores its optimizer was made of, one whose model holds another
        // tensor under the parameter's name, one whose state is another store, and the seat
        // of an optimizer that leaves a parameter of its model out of its updates.
        for case in 0..4 {
            let (model, kept) = (store(0.1)?, VarStore::new());
            if case == 3 {
                model.insert_parameter("still", TensorMut::from_slice(&wave(&[4], 0.2), &[4])?)?;
            }
            let mut parameters = model.parameters();
            if case == 3 {
                parameters.exclude_names(&["still"])?;
            }
            let state = builder::<f64>(&kept);
            let adam = AdamW::<f64>::new_scheduled(parameters, config(), Default::default(), state).await?;
            all.push(match case {
                0 | 3 => Seat::new(coord, model, kept, adam).map(|_| (0, String::new()))?,
                1 => told(Seat::new(coord, store(0.1)?, kept, adam)),
                _ => told(Seat::new(coord, model, VarStore::new(), adam)),
            });
        }
        Ok(all)
    });
    let [held, model, state, still] = &*made.unwrap() else {
        panic!("four seats");
    };
    assert_eq!((held.0, still.0), (0, 0));
    let cause = "updates scale, which the model of the seat does not hold";
    assert!(model.0 == 78 && model.1.contains(cause), "{model:?}");
    let cause = "keeps the moments of scale outside the state of the seat";
    assert!(state.0 == 78 && state.1.contains(cause), "{state:?}");
}
