//! The step driver of a mesh program, in a process alone and in the gangs of a job.
use std::ops::Range;
use std::path::PathBuf;
use std::process::{
    Command,
    Stdio,
};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use clumsy_nn::mesh::{
    At,
    Decision,
    Log,
    Position,
    Seat,
    Trainer,
    log_path,
};
use clumsy_nn::*;
use clumsy_runtime::gang::{
    Bootstrap,
    End,
    Entries,
    Job,
    launch,
};
use clumsy_tensor::mesh::{
    Declared,
    MeshCoord,
    MeshShape,
    PieceMap,
    SemanticPlan,
    World,
    dry_run,
    exit_status,
    follow,
};
use futures_util::future::try_join_all;
use serde::{
    Deserialize,
    Serialize,
};

#[path = "common/mesh_block.rs"]
mod mesh_block;
use mesh_block::*;

/// Four committed windows. No run here comes near the cursor: it ends a run that would never
/// commit again.
const UNTIL: Position = Position {
    version: 4,
    cursor: 600,
};

/// What a run is asked for beside training.
#[derive(Clone, Default)]
struct Asked {
    /// The samples whose values are not numbers.
    poison: Range<u64>,
    /// The window in which the loss that is said is not a number.
    lossless: Option<u64>,
    /// Whether the last parameter goes unnamed on the way back.
    forgets: bool,
    /// The learning rate of the optimizer at the last coordinate before its first step and
    /// after it. The others take 1e-2 at every step.
    rates: Option<[f64; 2]>,
    /// Whether the optimizer at the last coordinate has taken a step before the run.
    ahead: bool,
    /// The epoch, the replica and the window in which the last slice of the replica is killed.
    dies: Option<(u64, u32, u64)>,
    /// Where the windows are recorded.
    log: Option<PathBuf>,
    shows: Shows,
}

/// What a run leaves of each parameter at each coordinate.
#[derive(Clone, Copy, Default, PartialEq)]
enum Shows {
    /// Its values after the run.
    #[default]
    Parameters,
    /// Its first moment after the run.
    Moments,
    /// Its cotangent in the first window, followed with no driver: each replica takes the
    /// samples from its first number to its second, or none, and the seeds are the mean over
    /// all that are taken.
    ByHand(&'static [Option<[u64; 2]>]),
}

fn bits(value: &Tensor) -> Result<Vec<u64>> {
    Ok(read::<f64>(value)?.iter().map(|value| value.to_bits()).collect())
}

/// What a run leaves: the number, verdict, position and loss of each window, and the bits of
/// what it [shows](Shows) of each parameter at each coordinate the process runs.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Left {
    settled: Vec<(u64, Decision, Position, Option<(u64, u64)>)>,
    parameters: Vec<Vec<u64>>,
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

/// Train [`block`] in `world` up to `until`, on samples that are a function of their place in
/// the data, or run the windows of `replay` again.
async fn train(world: &World, asked: &Asked, until: Position, replay: Option<Log<f64>>) -> Result<Left> {
    let mesh = world.mesh();
    let holders = |extent: u32| (0..extent).collect::<Vec<_>>();
    let (replicas, slices) = (mesh.extent(REPLICA), mesh.extent(SLICE));
    let samples = Arc::new(PieceMap::new(SAMPLES, 1, &[1, 3], &holders(replicas), replicas)?);
    let inner = Arc::new(PieceMap::new(INNER, 1, &[2], &holders(slices), slices)?);
    let labels = labels(mesh, &samples, &inner, DType::F64);
    let declared = labels.clone().map(|label| Declared { label, tracked: true });
    let plan: Rc<SemanticPlan> = Rc::new(dry_run(mesh, declared, block).await?);
    world.agree(&plan).await?;
    world.start().await?;

    let coords = world.coords();
    let (mut models, mut seats) = (Vec::new(), Vec::new());
    for coord in coords.iter() {
        let wholes: Vec<_> = (1..5)
            .map(|input| {
                let held = clumsy_nn::mesh::held(&labels[input], *coord).unwrap();
                (NAMES[input], wave(DIMS[input], 0.4 + input as f64), held)
            })
            .collect();
        let model = holder::<f64>(&wholes)?;
        let odd = Some(coord) == coords.last();
        let mut schedules = StepSchedules::default();
        if let Some([start, end]) = asked.rates.filter(|_| odd) {
            schedules.learning_rate = Some(Schedule::Linear {
                start,
                end,
                start_step: 0,
                transition_steps: 1,
            });
        }
        let state = builder::<f64>(&VarStore::new());
        let mut adam = AdamW::<f64>::new_scheduled(model.parameters(), config(), schedules, state).await?;
        if asked.ahead && odd {
            let nothing = async |parameter: &NamedVar| {
                let dims: Vec<usize> = parameter.tensor().layout().dims().collect();
                Ok(Some(tensor::<f64>(&vec![0.; dims.iter().product()], &dims)?))
            };
            adam.step_with(nothing).await?;
        }
        seats.push(Seat::new(*coord, adam));
        models.push((*coord, model));
    }
    // The inputs of the row at a coordinate whose replica takes the samples `taken`. A replica a
    // window runs without takes none, and is fed zeros of the shape it holds.
    let inputs = |coord: MeshCoord, taken: Range<u64>| -> Result<[Option<Tensor>; 5]> {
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
        let mut inputs = vec![Some(tensor::<f64>(&values, &[count, WIDTH])?)];
        let (_, model) = models.iter().find(|(seated, _)| *seated == coord).unwrap();
        for name in &NAMES[1..] {
            inputs.push(Some(model.get(name)?));
        }
        Ok(<[Option<Tensor>; 5]>::try_from(inputs).expect("five inputs"))
    };
    if let Shows::ByHand(taken) = asked.shows {
        let over: u64 = taken.iter().flatten().map(|[from, to]| to - from).sum();
        let hand = async |coord: &MeshCoord| -> Result<Vec<Vec<u64>>> {
            let takes = taken[coord.index(REPLICA) as usize];
            let fed = inputs(*coord, takes.map_or(0..0, |[from, to]| from..to))?;
            let run = follow(&plan, *coord, 0, &Device::Cpu, world.exchange(), fed, block).await?;
            // The loss is half the square of the output, so the seed of its mean is the output
            // over the samples of the window. A replica that takes none sends none.
            let output = run.outputs()[0].clone().expect("every coordinate has its samples");
            let dims: Vec<usize> = output.layout().dims().collect();
            let mean: Vec<f64> = read::<f64>(&output)?.iter().map(|value| value / over as f64).collect();
            let seed = takes.map(|_| tensor::<f64>(&mean, &dims)).transpose()?;
            let back = run.backward([seed]).await?;
            let back = back[1..]
                .iter()
                .map(|cotangent| bits(cotangent.as_ref().expect("a tracked input")));
            back.collect()
        };
        let parameters = try_join_all(coords.iter().map(hand)).await?;
        world.finish().await?;
        return Ok(Left {
            settled: Vec::new(),
            parameters: parameters.into_iter().flatten().collect(),
        });
    }
    let mut trainer = match replay {
        Some(log) => Trainer::replay(world, seats, &labels[0], 0, log)?,
        None => Trainer::new(world, seats, &labels[0], 0, Position::default())?,
    };
    if let Some(directory) = &asked.log {
        trainer.record_in(directory)?;
    }

    let each = async |at: &At<'_, f64>| -> Result<()> {
        let coord = at.coord();
        let (replica, slice, taken) = (coord.index(REPLICA), coord.index(SLICE), at.samples());
        if asked.dies == Some((world.epoch(), replica, at.pass())) && slice + 1 == slices {
            die();
        }
        let fed = inputs(coord, taken.clone())?;
        let run = follow(&plan, coord, at.pass(), &Device::Cpu, world.exchange(), fed, block).await?;
        // The loss is half the square of the output, so its cotangent is the output. Every
        // slice of a replica holds the output, and one of them says the loss.
        let output = run.outputs()[0].clone().expect("every coordinate has its samples");
        // Samples that are not numbers leave no loss to say: what vetoes their window is the
        // cotangent that comes back.
        let poisoned = taken.clone().any(|index| asked.poison.contains(&index));
        if slice == 0 && !poisoned {
            let half: f64 = read::<f64>(&output)?.iter().map(|value| value * value / 2.).sum();
            let lost = asked.lossless == Some(at.pass());
            at.loss(if lost { f64::NAN } else { half }, taken.count() as u64);
        }
        let named = |input: usize| (!(asked.forgets && input == 4)).then_some(NAMES[input]);
        let parameters = [None, named(1), named(2), named(3), named(4)];
        at.backward(run, [Some(output)], parameters).await
    };
    let mut settled = Vec::new();
    while let Some(window) = trainer.step(until, &each).await? {
        let loss = window.loss.map(|(sum, count)| (sum.to_bits(), count));
        settled.push((window.window, window.verdict, window.at, loss));
    }
    world.finish().await?;
    let mut parameters = Vec::new();
    for ((_, model), seat) in models.iter().zip(trainer.seats()) {
        for name in &NAMES[1..] {
            let shown = match asked.shows {
                Shows::Moments => seat.optimizer().moments(name)?.0.clone(),
                _ => model.get(name)?,
            };
            parameters.push(bits(&shown)?);
        }
    }
    Ok(Left { settled, parameters })
}

/// A run of the mesh of three replicas and two slices in this process alone.
fn alone(asked: Asked, until: Position, replay: Option<Log<f64>>) -> Result<Left> {
    clumsy_runtime::run(async {
        let world = World::enter(MeshShape::new(3, 1, 2)?).await?;
        train(&world, &asked, until, replay).await
    })
}

/// An empty directory of this test process under `name`.
fn scratch(name: &str) -> PathBuf {
    let directory = std::env::temp_dir().join(format!("clumsy-train-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    directory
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
    let left = alone(asked, UNTIL, None).unwrap();
    // Every process skips the window: the version stays and the cursor moves on.
    assert_eq!(verdicts(&left), [Commit, Skip, Commit, Commit, Commit]);
    let stands: Vec<_> = left
        .settled
        .iter()
        .map(|window| (window.2.version, window.2.cursor))
        .collect();
    assert_eq!(stands, [(1, 6), (1, 12), (2, 18), (3, 24), (4, 30)]);
    let log = Log::<f64>::read(&log_path(&logs, 0)).unwrap();
    let header = log.header.clone().unwrap();
    assert_eq!(
        (header.epoch, header.mesh, header.start),
        (0, [3, 1, 2], Position::default())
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
    assert_eq!(alone(Asked::default(), UNTIL, Some(log)).unwrap(), left);

    // A loss that is not a number beside cotangents that are finite is a veto, and every line
    // of the log reads back.
    let logs = scratch("lossless");
    let asked = Asked {
        lossless: Some(0),
        log: Some(logs.clone()),
        ..Default::default()
    };
    let one = Position { version: 1, ..UNTIL };
    assert_eq!(verdicts(&alone(asked, one, None).unwrap()), [Skip, Commit]);
    let log = Log::<f64>::read(&log_path(&logs, 0)).unwrap();
    assert_eq!((log.windows.len(), log.windows[0].loss, log.heard), (2, None, true));

    // A run whose every window is skipped ends at the bound of its cursor.
    let asked = Asked {
        poison: 0..u64::MAX,
        ..Default::default()
    };
    let bound = Position { version: 9, cursor: 18 };
    let left = alone(asked, bound, None).unwrap();
    assert_eq!(verdicts(&left), [Skip, Skip, Skip]);
    assert_eq!(left.settled[2].2, Position { version: 0, cursor: 18 });
}

#[test]
fn what_a_program_gets_wrong_is_refused_and_what_diverges_leaves() {
    let ended = |asked: Asked| {
        let error = alone(asked, UNTIL, None).unwrap_err();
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
    ];
    for (asked, status, cause) in cases {
        let (left, told) = ended(asked);
        assert!(told.contains(cause), "{told}");
        assert_eq!(left, status, "{told}");
    }
    // A log that is there is another launch's.
    let logs = scratch("twice");
    let asked = Asked {
        log: Some(logs),
        ..Default::default()
    };
    alone(asked.clone(), UNTIL, None).unwrap();
    let (left, told) = ended(asked);
    assert!(told.contains("exists") && left == 78, "{left}: {told}");
}

/// The test a launcher runs this binary for, once per member of each gang of a job.
const MEMBER: &str = "a_member_of_a_job_that_trains";

#[test]
fn a_member_of_a_job_that_trains() {
    // Only a launcher hands this process a bootstrap.
    let Some(bootstrap) = Bootstrap::from_env().unwrap() else {
        return;
    };
    // A member says what it is left with, or why it left, where its launcher looks.
    let say = |said: String| {
        let (seen, gang, slot) = (bootstrap.job.get("seen").unwrap(), bootstrap.gang.gang, bootstrap.slot);
        std::fs::write(format!("{seen}/gang-{gang}-slot-{slot}"), said).unwrap();
    };
    let member = async {
        let world = World::enter(MeshShape::new(3, 1, 2)?).await?;
        let dies = world.setting("dies").map(|dies| {
            let mut dies = dies.split(':').map(|part| part.parse::<u64>().unwrap());
            (dies.next().unwrap(), dies.next().unwrap() as u32, dies.next().unwrap())
        });
        // The rates of one gang's optimizers, as its number, the first rate and the later one.
        let rates = world.setting("rates").and_then(|rates| {
            let mut rates = rates.split(':');
            let gang: u32 = rates.next().unwrap().parse().unwrap();
            let mut rate = || rates.next().unwrap().parse::<f64>().unwrap();
            (gang == bootstrap.gang.gang).then(|| [rate(), rate()])
        });
        let asked = Asked {
            forgets: world.setting("forgets").is_some(),
            log: world.setting("log").map(PathBuf::from),
            dies,
            rates,
            ..Default::default()
        };
        train(&world, &asked, UNTIL, None).await
    };
    match clumsy_runtime::run(member) {
        Ok(left) => say(serde_json::to_string(&left).unwrap()),
        Err(error) => {
            say(format!("{error:#}"));
            std::process::exit(exit_status(&error).into());
        }
    }
}

/// Launch a job of three gangs of two members, each of which is this binary again, and say how
/// it ended and where its members said what they were left with.
fn job(name: &str, settings: &[(&str, String)], restarts: u32) -> (End, PathBuf) {
    let seen = scratch(name);
    let mut all = vec![("seen", seen.to_str().unwrap().to_owned())];
    all.extend(settings.iter().cloned());
    let job = Job {
        name: "mesh training".into(),
        rendezvous_deadline: Duration::from_secs(60),
        pass_deadline: Duration::from_secs(60),
        settings: Entries::new(all).unwrap(),
        members: vec![Entries::default(); 2].into(),
        gangs: 3,
        restarts,
        lineage: None,
        base: None,
    };
    let mut program = Command::new(std::env::current_exe().unwrap());
    program
        .args(["--exact", MEMBER, "--nocapture"])
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    (launch(&job, &mut program).unwrap(), seen)
}

/// What the member in `slot` of `gang` said.
fn said(seen: &std::path::Path, gang: u32, slot: u32) -> String {
    std::fs::read_to_string(seen.join(format!("gang-{gang}-slot-{slot}"))).unwrap()
}

/// Whether the members of `gangs` were left with what `alone` is at their coordinates: the
/// same windows, and the same parameters bit for bit, or else by value.
fn agree(seen: &std::path::Path, gangs: &[u32], alone: &Left, bits: bool) {
    for (gang, slot) in gangs.iter().flat_map(|gang| [(*gang, 0), (*gang, 1)]) {
        let left: Left = serde_json::from_str(&said(seen, gang, slot)).unwrap();
        let at = (gang * 2 + slot) as usize * 4;
        let numbers = |bits: &[Vec<u64>]| -> Vec<Vec<f64>> {
            let values = |bits: &Vec<u64>| bits.iter().map(|bits| f64::from_bits(*bits)).collect();
            bits.iter().map(values).collect()
        };
        if bits {
            assert_eq!(left.settled, alone.settled, "gang {gang} slot {slot}");
            assert_eq!(left.parameters, alone.parameters[at..][..4], "gang {gang} slot {slot}");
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
fn the_gangs_of_a_job_train_what_a_process_alone_trains() {
    let (logs, own) = (scratch("job-log"), scratch("own-log"));
    let (ended, seen) = job("job", &[("log", logs.to_str().unwrap().to_owned())], 0);
    assert_eq!(ended, End::Finished);
    let asked = Asked {
        log: Some(own.clone()),
        ..Default::default()
    };
    let alone = alone(asked, UNTIL, None).unwrap();
    assert_eq!(verdicts(&alone), [Commit; 4]);
    agree(&seen, &[0, 1, 2], &alone, true);
    // The two logs are one but for the epoch and the gangs a window is sealed with.
    let mut theirs = Log::<f64>::read(&log_path(&logs, 1)).unwrap();
    let ours = Log::<f64>::read(&log_path(&own, 0)).unwrap();
    let (their_header, our_header) = (theirs.header.unwrap(), ours.header.unwrap());
    assert_eq!(
        (their_header.epoch, our_header.epoch, theirs.heard, ours.heard),
        (1, 0, true, true)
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
fn the_gangs_that_stand_train_on_without_a_gang_that_is_lost() {
    let logs = scratch("lost-log");
    // The last member of gang 1 is killed inside window 1. Its gang starts again alone and has
    // no way back, so the job ends for it once the gangs that stand have finished.
    let settings = [("log", logs.to_str().unwrap().to_owned()), ("dies", "1:1:1".to_owned())];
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
    for window in &log.windows[2..] {
        assert_eq!((&*window.cut, window.generation), (&[[0, 1], [2, 3]][..], 1));
        let gangs: Vec<u64> = window.sealed.iter().map(|[gang, _]| *gang).collect();
        assert_eq!(gangs, [0, 2]);
    }
    assert_eq!(log.windows[4].after(), Position { version: 4, cursor: 18 });
    // A process alone that runs the windows of the log again, each under its own number, is
    // left with what the gangs that stand hold.
    let replayed = alone(Asked::default(), UNTIL, Some(log)).unwrap();
    assert_eq!(verdicts(&replayed), [Commit, Void, Commit, Commit, Commit]);
    agree(&seen, &[0, 2], &replayed, false);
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
    let alone = alone(Asked::default(), UNTIL, None).unwrap();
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
    alone(asked, UNTIL, None).unwrap();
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
        let mut log = Log::<f64>::read(&log_path(&logs, 0)).unwrap();
        log.windows[0].cut = cut.into();
        let driven = alone(shown(Shows::Moments), one, Some(log)).unwrap();
        let by_hand = alone(shown(Shows::ByHand(taken)), one, None).unwrap();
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
