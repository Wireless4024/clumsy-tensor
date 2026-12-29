//! What a mesh program keeps in its lineage: checkpoints of what its seats hold, each taken
//! in a window of its own.
//!
//! In `checkpoint-<epoch>-<window>`, one holder of each named range writes its bytes.
//! A writer's `model-<replica>-<stage>-<slice>.safetensors` and `state-…` identify
//! their window, coordinate, position and each value's XXH128. Other holders check
//! their copies without writing them. Coordinates locate files, not parameters.
//! `manifest.json` lists the parts. A checkpoint is complete when the
//! [ledger](gang::Ledger) of the lineage holds the mark of its window, whose token is the
//! SHA-256 of the manifest's bytes. A directory without a mark is not a checkpoint.

use core::result::Result as Outcome;
use core::sync::atomic::{
    AtomicBool,
    Ordering,
};
use core::time::Duration;
use std::collections::{
    BTreeMap,
    BTreeSet,
};
use std::fs::{
    self,
    File,
    OpenOptions,
};
use std::io::{
    self,
    Write as _,
};
use std::path::{
    Path,
    PathBuf,
};
use std::rc::Rc;
use std::sync::Arc;

use anyhow::{
    Context,
    bail,
    ensure,
};
use clumsy_runtime::gang::{
    self,
    Ledger,
};
use clumsy_tensor::mesh::{
    MeshAxis,
    MeshCoord,
    World,
};
use clumsy_tensor::optim::OptimizerElement;
use serde::de::DeserializeOwned;
use serde::{
    Deserialize,
    Serialize,
};
use sha2::{
    Digest as _,
    Sha256,
};

use super::log::Position;
use super::refused;
use super::train::Seat;
pub(super) use crate::checkpoint::Room;
use crate::checkpoint::{
    SavedValues,
    Staged,
    value_hash,
    write_values,
};
use crate::model::archive::SourceArchive;
use crate::{
    AdamW,
    Result,
    StateAliases,
    StateInfo,
    VarStore,
};

const FORMAT: &str = "clumsy.checkpoint";
const VERSION: u32 = 3;
/// The header entry of a part that says what the part is of.
const PART_KEY: &str = "clumsy.checkpoint.part";
const MANIFEST: &str = "manifest.json";

fn hex(bytes: &[u8]) -> Box<str> {
    bytes
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>()
        .into()
}

/// The two stores of a seat.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Kind {
    Model,
    State,
}

impl Kind {
    const ALL: [Self; 2] = [Self::Model, Self::State];

    fn name(self) -> &'static str {
        match self {
            Self::Model => "model",
            Self::State => "state",
        }
    }

    fn of<T>(self, seat: &Seat<T>) -> &VarStore {
        match self {
            Self::Model => seat.model(),
            Self::State => seat.state(),
        }
    }

    fn file(self, [replica, stage, slice]: Coord) -> String {
        format!("{}-{replica}-{stage}-{slice}.safetensors", self.name())
    }
}

type Coord = [u32; 3];
type Metadata = BTreeMap<String, Rc<str>>;

fn indices(coord: MeshCoord) -> Coord {
    [MeshAxis::Replica, MeshAxis::Stage, MeshAxis::Slice].map(|axis| coord.index(axis))
}

/// The lineage a mesh program keeps its log and its checkpoints in, as one epoch sees it.
pub struct Lineage {
    root: Box<Path>,
    epoch: u64,
    base: Option<gang::Base>,
}

impl Lineage {
    /// Enter the lineage of `world`.
    ///
    /// A member of a job is in the lineage its launcher was given, in the epoch the launcher
    /// recorded there before it started the member. A job without a lineage, or an epoch
    /// without its record, is [refused](gang::Refusal). A member begins no epoch.
    ///
    /// A process alone keeps its lineage in the directory `alone`, which is made when it is
    /// not there, and begins the next epoch of it here, as a launcher does for a job. Without
    /// a directory it is refused: a run that keeps nothing has no lineage to enter.
    pub fn enter(world: &World, alone: Option<&Path>) -> Result<Self> {
        if world.epoch() == 0 {
            let root =
                alone.ok_or_else(|| refused("a process alone was given no directory to keep a lineage in".into()))?;
            let root = std::path::absolute(root).with_context(|| format!("the lineage at {}", root.display()))?;
            fs::create_dir_all(&root).with_context(|| format!("the lineage at {}", root.display()))?;
            let started = Ledger::open(&root)?.mint(None)?;
            return Ok(Self {
                root: root.into(),
                epoch: started.epoch,
                base: started.base,
            });
        }
        let root = world
            .lineage()
            .ok_or_else(|| refused("this job keeps no lineage: its launcher was given no directory for one".into()))?;
        let epoch = world.epoch();
        let started = Ledger::open(root)?.started(epoch)?.ok_or_else(|| {
            refused(format!(
                "epoch {epoch} has no record in the lineage at {}",
                root.display()
            ))
        })?;
        Ok(Self {
            root: root.into(),
            epoch,
            base: started.base,
        })
    }

    /// The directory of the lineage.
    pub fn directory(&self) -> &Path {
        &self.root
    }

    /// The epoch of the lineage this process runs in. For a member it is the epoch of its
    /// job. A process alone, whose World is in epoch 0, has the one it began here.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// The complete window the epoch resumes from. Without one it starts where the program
    /// does.
    pub fn base(&self) -> Option<&gang::Base> {
        self.base.as_ref()
    }
}

/// Which checkpoint a window takes.
#[derive(Clone, Debug)]
pub(super) struct Identity {
    pub root: Box<Path>,
    pub optimizer: String,
    pub epoch: u64,
    pub window: u64,
    pub at: Position,
}

impl Identity {
    fn directory(&self) -> PathBuf {
        directory(&self.root, self.epoch, self.window)
    }
}

fn directory(root: &Path, epoch: u64, window: u64) -> PathBuf {
    root.join(format!("checkpoint-{epoch}-{window}"))
}

/// What a part says of itself in its header.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Described {
    epoch: u64,
    window: u64,
    coord: Coord,
    at: Position,
    /// The XXH128 of the bytes of each value, by its name.
    hashes: BTreeMap<Box<str>, Box<str>>,
}

/// One store of one part, as the manifest lists it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Stored {
    /// The values of the file, in its order.
    state: Vec<StateInfo>,
    aliases: StateAliases,
    hashes: BTreeMap<Box<str>, Box<str>>,
    /// A writer's AdamW bindings can be a subset of the manifest's.
    metadata_hash: Box<str>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Part {
    coord: Coord,
    model: Stored,
    state: Stored,
}

impl Part {
    fn layout<T>(seat: &Seat<T>) -> Self {
        let describe = |store: &VarStore| Stored {
            state: store.info(),
            aliases: store.aliases(),
            hashes: BTreeMap::new(),
            metadata_hash: "".into(),
        };
        Self {
            coord: indices(seat.coord()),
            model: describe(seat.model()),
            state: describe(seat.state()),
        }
    }

    fn stored(&self, kind: Kind) -> &Stored {
        match kind {
            Kind::Model => &self.model,
            Kind::State => &self.state,
        }
    }

    /// What the part holds, as one hash: of each store in turn, the name and the hash of each
    /// value in the order of the store.
    fn digest(&self) -> [u8; 32] {
        let mut digest = Sha256::new();
        for kind in Kind::ALL {
            let stored = self.stored(kind);
            for info in &stored.state {
                let hash = stored.hashes.get(&*info.name).map_or("", |hash| hash);
                held(&mut digest, kind, &info.name, hash);
            }
        }
        digest.finalize().into()
    }
}

/// Add one value to the hash of what a coordinate holds.
fn held(digest: &mut Sha256, kind: Kind, name: &str, hash: &str) {
    for text in [kind.name(), name, hash] {
        digest.update(text.as_bytes());
        digest.update([0]);
    }
}

/// The list of a checkpoint.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    format: Box<str>,
    version: u32,
    epoch: u64,
    window: u64,
    /// The extents of the mesh along its replica, stage and slice axes.
    mesh: [u32; 3],
    at: Position,
    model: Metadata,
    /// Common metadata, including the combined AdamW selection and counters.
    state: Metadata,
    /// Writers in coordinate order, each logical range listed once.
    parts: Vec<Part>,
}

impl Manifest {
    fn local_state<T: OptimizerElement + Serialize + DeserializeOwned>(
        &self,
        key: &str,
        model: &[StateInfo],
    ) -> Result<Metadata> {
        let mut state = self.state.clone();
        let record = state
            .get_mut(key)
            .with_context(|| format!("no AdamW host metadata under {key}"))?;
        *record = AdamW::<T>::local_record(record, model)?;
        Ok(state)
    }
}

/// The epoch's complete inventory, including names that would disappear
/// altogether if a gang were lost. A job declares each seat before World::start;
/// the first sealed window can read them all, without a second rendezvous.
pub(super) struct Owners {
    parts: Vec<Part>,
    required: Option<[BTreeSet<Rc<str>>; 2]>,
}

fn declaration(root: &Path, epoch: u64, [replica, stage, slice]: Coord) -> PathBuf {
    root.join(format!("seat-{epoch}-{replica}-{stage}-{slice}.json"))
}

impl Owners {
    pub(super) fn register<T>(
        world: &World,
        lineage: &Lineage,
        seats: &[Seat<T>],
        base: Option<&Checkpoint>,
    ) -> Result<Self> {
        if world.epoch() == 0 {
            let parts = seats.iter().map(Part::layout).collect();
            return Ok(Self { parts, required: None });
        }
        for seat in seats {
            let part = Part::layout(seat);
            let path = declaration(lineage.directory(), lineage.epoch, part.coord);
            // A gang coming back into this epoch must supply the same ranges.
            if path.try_exists()? {
                let previous: Part = serde_json::from_slice(&fs::read(&path)?)?;
                ensure!(
                    previous == part,
                    "the ownership of {} changed within the epoch",
                    seat.coord()
                );
            } else {
                let temporary = path.with_extension("tmp");
                fs::write(&temporary, serde_json::to_vec(&part)?)?;
                fs::rename(temporary, path)?;
            }
        }
        let required = base.map(|base| {
            Kind::ALL.map(|kind| {
                base.manifest
                    .parts
                    .iter()
                    .flat_map(|part| &part.stored(kind).state)
                    .map(|info| info.name.clone())
                    .collect()
            })
        });
        Ok(Self {
            parts: Vec::new(),
            required,
        })
    }

    pub(super) fn ready(&mut self, world: &World, root: &Path, epoch: u64) -> Result<()> {
        if self.parts.is_empty() {
            let mut parts = Vec::new();
            for coord in world.mesh().coords().map(indices) {
                let path = declaration(root, epoch, coord);
                let bytes = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
                let part: Part = serde_json::from_slice(&bytes)?;
                ensure!(part.coord == coord, "{} describes the wrong seat", path.display());
                parts.push(part);
            }
            if let Some(required) = &self.required {
                one_state(&parts).map_err(|cause| refused(cause.into()))?;
                for (kind, names) in Kind::ALL.into_iter().zip(required) {
                    let live: BTreeSet<_> = parts
                        .iter()
                        .flat_map(|part| &part.stored(kind).state)
                        .map(|info| &info.name)
                        .collect();
                    if let Some(name) = names.iter().find(|name| !live.contains(name)) {
                        return Err(refused(format!(
                            "no seat holds {name} of the checkpoint's {} store",
                            kind.name()
                        )));
                    }
                }
            }
            self.parts = parts;
        }
        Ok(())
    }

    /// Assign each range to its first participating holder. Copies can replace
    /// one another; no other cut or name can stand in for a missing range.
    pub(super) fn writers(&self, replicas: &[u32]) -> Result<Writers<'_>> {
        let mut seen: BTreeMap<_, Vec<_>> = BTreeMap::new();
        let mut writers = BTreeMap::new();
        for part in &self.parts {
            if !replicas.contains(&part.coord[0]) {
                continue;
            }
            let mut names = BTreeSet::new();
            for kind in Kind::ALL {
                for info in &part.stored(kind).state {
                    let ranges = seen.entry((kind, &info.name)).or_default();
                    if !ranges.contains(&&info.held) {
                        ranges.push(&info.held);
                        names.insert((kind, info.name.clone()));
                    }
                }
            }
            if !names.is_empty() {
                writers.insert(part.coord, names);
            }
        }
        for part in &self.parts {
            if replicas.contains(&part.coord[0]) {
                continue;
            }
            for kind in Kind::ALL {
                for info in &part.stored(kind).state {
                    ensure!(
                        seen.get(&(kind, &info.name))
                            .is_some_and(|ranges| ranges.contains(&&info.held)),
                        "no remaining owner of {} {:?} in the {} store",
                        info.name,
                        info.held,
                        kind.name()
                    );
                }
            }
        }
        ensure!(!writers.is_empty(), "no state to checkpoint");
        Ok(Writers {
            holders: &self.parts,
            names: writers,
        })
    }
}

pub(super) struct Writers<'a> {
    holders: &'a [Part],
    names: BTreeMap<Coord, BTreeSet<(Kind, Rc<str>)>>,
}

/// What one process holds in a checkpoint window, read once.
pub(super) struct Taken {
    /// The files of the parts this process writes, by name.
    files: Vec<(String, Staged)>,
    /// What each coordinate of the process holds, as one hash.
    pub digests: Box<[(MeshCoord, [u8; 32])]>,
}

/// Q8_0 frozen weights are cut by complete rows. Neither a block nor its
/// scale straddles a run when the checkpoint is read under a different cut.
pub(super) fn cuts<T>(seat: &Seat<T>) -> Result<()> {
    let coord = seat.coord();
    for kind in Kind::ALL {
        let store = kind.of(seat);
        if let Some(info) = store.info().into_iter().find(|info| match (&info.held, info.encoding) {
            (Some(held), Some(clumsy_tensor::QuantizedFormat::Q8_0)) => {
                held.cuts().iter().any(|axis| axis.axis() + 1 == held.whole().len())
            }
            (Some(_), Some(_)) => true,
            _ => false,
        }) {
            return Err(refused(format!(
                "{} at {coord} is encoded; a checkpoint cuts only dense values and whole Q8_0 rows",
                info.name
            )));
        }
    }
    Ok(())
}

/// What a process does, once its parts of a checkpoint are written, with the host memory
/// they were read into. `clumsy.mesh.checkpoint.room` selects it when this crate is built.
#[clumsy_compute_macros::clumsy_config("clumsy.mesh.checkpoint.room")]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum CheckpointRoom {
    /// It keeps it, and the next checkpoint is read into it. A card fills memory that was
    /// used before at the rate of its link, so every checkpoint after the first is read
    /// in a fraction of the time. Between two checkpoints the process holds as much host
    /// memory as it does while it takes one.
    #[default]
    Kept,
    /// It gives it back. Every checkpoint is read into new memory, which has to be given
    /// its frames while the card waits.
    Released,
}

/// Read every local value once. A copy contributes to the report, not the files.
pub(super) async fn take<T>(
    seats: &[Seat<T>],
    identity: &Identity,
    room: &mut Room,
    writers: &Writers<'_>,
) -> Result<Taken> {
    let mut files = Vec::new();
    let mut digests = Vec::with_capacity(seats.len());
    let kept = CheckpointRoom::default() == CheckpointRoom::Kept;
    room.begin();
    for seat in seats {
        let coord = seat.coord();
        let at = indices(coord);
        let writes = writers.names.get(&at);
        // A store is shared, and may have been told of such a value since its driver was built.
        cuts(seat)?;
        ensure!(
            writers.holders.contains(&Part::layout(seat)),
            "the ownership of {coord} changed within the epoch"
        );
        let mut digest = Sha256::new();
        for kind in Kind::ALL {
            let store = kind.of(seat);
            let snapshot = store.snapshot(room).await?;
            let mut hashes = BTreeMap::new();
            for (name, bytes) in snapshot.hashes() {
                let hash = hex(&bytes);
                held(&mut digest, kind, name, &hash);
                if writes.is_some_and(|names| names.contains(&(kind, name.clone()))) {
                    hashes.insert(Box::from(&**name), hash);
                }
            }
            digest.update(serde_json::to_vec(snapshot.metadata())?);
            let described = Described {
                epoch: identity.epoch,
                window: identity.window,
                coord: at,
                at: identity.at,
                hashes,
            };
            let description = writes
                .map(|_| serde_json::to_string(&described))
                .transpose()?
                .map(|text| (PART_KEY, text));
            if let Some(staged) = snapshot.stage(
                |name| described.hashes.contains_key(name),
                description,
                kept.then_some(room),
            )? {
                files.push((kind.file(at), staged));
            }
        }
        digests.push((coord, digest.finalize().into()));
    }
    room.end();
    Ok(Taken {
        files,
        digests: digests.into(),
    })
}

/// Write `files` into `directory`, each under a name nobody holds, durably.
fn write(directory: &Path, files: &[(String, Staged)]) -> io::Result<()> {
    match fs::create_dir(directory) {
        // Whoever writes first makes the directory: nobody knows the window's number sooner.
        Err(error) if error.kind() != io::ErrorKind::AlreadyExists => return Err(error),
        _ => {}
    }
    for (name, staged) in files {
        // A part goes to its file a value at a time, under a name of this process's own, and
        // is linked to its name once it is whole and on disk: a name that is held stays held.
        // The file keeps the permissions this process gives a file it creates. The writer
        // fills a temporary file beside it first, which stays behind if the process is killed.
        let own = directory.join(format!(".{name}.{}", std::process::id()));
        let created = OpenOptions::new().write(true).create_new(true).open(&own)?;
        let permissions = created.metadata()?.permissions();
        drop(created);
        let written = (staged.write(&own).map_err(io::Error::other))
            .and_then(|()| match fs::metadata(&own)?.permissions() == permissions {
                true => Ok(()),
                false => fs::set_permissions(&own, permissions),
            })
            .and_then(|()| File::open(&own)?.sync_all())
            .and_then(|()| fs::hard_link(&own, directory.join(name)));
        let removed = fs::remove_file(&own);
        written?;
        removed?;
    }
    File::open(directory)?.sync_all()
}

/// Write the parts `taken` holds, off this thread, within `within`. A process is idle for
/// the World while it writes, so a slow disk is not taken for a process that is stuck. What
/// went wrong is what the process says of the window. The memory the parts were read into
/// comes back to `room` with the thread that wrote them, where [`CheckpointRoom`] keeps it.
pub(super) async fn put(
    world: &World,
    identity: &Identity,
    taken: &mut Taken,
    within: Duration,
    room: &mut Room,
) -> Result<Outcome<(), Box<str>>> {
    let files = core::mem::take(&mut taken.files);
    if files.is_empty() {
        return Ok(Ok(()));
    }
    let directory = identity.directory();
    let kept = CheckpointRoom::default() == CheckpointRoom::Kept;
    // Memory that is given back is given back by the thread that wrote from it.
    let written = clumsy_runtime::run_blocking(move || (write(&directory, &files), kept.then_some(files)));
    Ok(match world.idle(world.within(within, written)).await? {
        None => Err(format!("a part was not written within {within:?}").into()),
        Some(Err(error)) => Err(format!("a part was not written: {error}").into()),
        Some(Ok((written, files))) => {
            room.keep((files.into_iter().flatten()).flat_map(|(_, staged)| staged.into_buffers()));
            written.map_err(|error| format!("a part was not written: {error}").into())
        }
    })
}

/// What a process says of a checkpoint window when it closes it.
#[derive(Debug, Default, Serialize, Deserialize)]
pub(super) struct Said {
    /// The hash of the values and metadata here. The World identifies the seat.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    held: Option<Box<str>>,
    /// Why the process wrote nothing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failed: Option<Box<str>>,
}

/// How many digits of the hash of what a coordinate holds a note says.
const SAID: usize = 32;

/// The note `said` makes of `cause`, with the cause cut until the note takes at most `longest`
/// bytes, whatever its escapes take.
pub(super) fn fitted(
    mut cause: &str,
    longest: usize,
    said: impl Fn(&str) -> serde_json::Result<Vec<u8>>,
) -> serde_json::Result<Vec<u8>> {
    loop {
        let note = said(cause)?;
        if note.len() <= longest || cause.is_empty() {
            return Ok(note);
        }
        let mut end = cause.len() / 2;
        while !cause.is_char_boundary(end) {
            end -= 1;
        }
        cause = &cause[..end];
    }
}

impl Said {
    /// A member reports a fixed-size digest. A failure is cut to fit the report instead.
    pub(super) fn note(taken: &Taken, written: &Outcome<(), Box<str>>, longest: usize) -> Result<Vec<u8>> {
        if let Err(cause) = written {
            let said = |cause: &str| {
                serde_json::to_vec(&Self {
                    held: None,
                    failed: Some(cause.into()),
                })
            };
            return Ok(fitted(cause, longest, said)?);
        }
        let [(_, digest)] = &*taken.digests else {
            return Ok(serde_json::to_vec(&Self::default())?);
        };
        Ok(serde_json::to_vec(&Self {
            held: Some(hex(digest)[..SAID].into()),
            failed: None,
        })?)
    }
}

/// Open a part and read what it says of itself and what it was saved from.
async fn part(
    directory: &Path,
    kind: Kind,
    at: Coord,
) -> Result<(SourceArchive<'static>, Described, Stored, Metadata)> {
    let path = directory.join(kind.file(at));
    let archive = SourceArchive::open(&path)
        .await
        .with_context(|| format!("open {}", path.display()))?;
    let described: Described = archive
        .schema(PART_KEY)
        .with_context(|| format!("{}", path.display()))?;
    let saved = archive.saved_state().with_context(|| format!("{}", path.display()))?;
    let stored = Stored {
        state: saved.state.to_vec(),
        aliases: saved.aliases.clone(),
        hashes: described.hashes.clone(),
        metadata_hash: hex(&Sha256::digest(serde_json::to_vec(&saved.metadata)?)),
    };
    Ok((archive, described, stored, saved.metadata.clone()))
}

/// Publish only once the writers cover the epoch's state and each participant's
/// values and optimizer record agree with what those writers saved.
///
/// `said` is what the processes said of the window, with the gang and the slot of each, and
/// `held` what this process itself holds at the coordinates it runs. `within` bounds the
/// publication, for a process that others wait on.
///
/// Once the manifest is written and before the mark is made, the process passes the
/// [point](World::point) `checkpoint.manifest.after`. A hold there is a part of the
/// publication, and counts to `within` as the rest does.
///
/// An error is one after which nobody knows whether the window has its mark, one that came
/// before the mark was begun, after which the window has none, or the
/// [refusal](gang::Refusal) of an epoch that another has followed, which marks nothing.
pub(super) async fn publish<T: OptimizerElement + Serialize + DeserializeOwned>(
    world: &World,
    identity: &Identity,
    writers: &Writers<'_>,
    said: &[(u32, u32, Said)],
    held: &[(MeshCoord, [u8; 32])],
    within: Option<Duration>,
) -> Result<Outcome<Box<str>, Box<str>>> {
    // Set once the publication is given up, so that a mark nobody has begun to make is not
    // made. One that is being made when the time runs out may still land.
    let abandoned = Arc::new(AtomicBool::new(false));
    let published = published::<T>(world, identity, writers, said, held, abandoned.clone());
    match within {
        None => published.await,
        Some(within) => match world.within(within, published).await {
            Some(published) => published,
            None => {
                abandoned.store(true, Ordering::SeqCst);
                Ok(Err(format!("the checkpoint was not published within {within:?}").into()))
            }
        },
    }
}

async fn published<T: OptimizerElement + Serialize + DeserializeOwned>(
    world: &World,
    identity: &Identity,
    writers: &Writers<'_>,
    said: &[(u32, u32, Said)],
    held: &[(MeshCoord, [u8; 32])],
    abandoned: Arc<AtomicBool>,
) -> Result<Outcome<Box<str>, Box<str>>> {
    let directory = identity.directory();
    let manifest = match assemble::<T>(world, identity, writers, said, held).await {
        Ok(manifest) => manifest,
        Err(error) => return Ok(Err(format!("{error:#}").into())),
    };
    let bytes = serde_json::to_vec(&manifest)?;
    let token = hex(&Sha256::digest(&bytes));
    let (root, epoch, window) = (identity.root.clone(), identity.epoch, identity.window);
    let marked = token.clone();
    let lineage = root.clone();
    let write = move || -> io::Result<()> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(directory.join(MANIFEST))?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        File::open(&directory)?.sync_all()?;
        File::open(&lineage)?.sync_all()
    };
    if let Err(error) = clumsy_runtime::run_blocking(write).await? {
        return Ok(Err(format!("the manifest was not written: {error}").into()));
    }
    world.point("checkpoint.manifest.after").await?;
    let mark = move || -> io::Result<Outcome<(), Box<str>>> {
        if abandoned.load(Ordering::SeqCst) {
            return Ok(Err("the checkpoint was given up before its mark".into()));
        }
        let ledger = Ledger::open(&root)?;
        match ledger.mark(epoch, window, &marked) {
            Ok(()) => Ok(Ok(())),
            // An epoch that another has followed marks nothing at any attempt, and the run
            // of it is over.
            Err(error) if gang::refusal(&error).is_some() => Err(error),
            // A mark that is not there was not linked, and the window is as it was. Anything
            // else is a mark nobody can vouch for.
            Err(error) => match ledger.marked(epoch, window)? {
                None => Ok(Err(format!("the window was not marked: {error}").into())),
                Some(_) => Err(error),
            },
        }
    };
    let marked = clumsy_runtime::run_blocking(mark).await.and_then(|marked| marked)?;
    Ok(marked.map(|()| token))
}

/// Whether the hashes of a store are of the values of its state list, and of no other.
fn same_names(stored: &Stored) -> bool {
    stored.state.len() == stored.hashes.len() && stored.state.iter().all(|info| stored.hashes.contains_key(&*info.name))
}

/// Whether the parts are one state: of each store, every value is described the
/// same way wherever it is held, its copies are equal, and what is held of it in parts is
/// all of it, once. An alias names one value, and every part that holds the value knows it by
/// that alias, so a seat restores the aliases of what it holds whichever parts it reads.
fn one_state(parts: &[Part]) -> Outcome<(), Box<str>> {
    for kind in Kind::ALL {
        let store = kind.name();
        let mut values: BTreeMap<&str, Vec<(&StateInfo, &str)>> = BTreeMap::new();
        for part in parts {
            let stored = part.stored(kind);
            for info in &stored.state {
                let hash = stored.hashes.get(&*info.name).map_or("", |hash| hash);
                values.entry(&info.name).or_default().push((info, hash));
            }
        }
        let mut known: BTreeMap<&str, &str> = BTreeMap::new();
        for part in parts {
            for (alias, name) in &part.stored(kind).aliases {
                if values.contains_key(alias.as_ref()) || *known.entry(alias).or_insert(name) != &**name {
                    return Err(format!("{alias} names two values of the {store} stores").into());
                }
            }
        }
        for part in parts {
            let stored = part.stored(kind);
            for (alias, name) in &known {
                let holds = stored.state.iter().any(|info| &*info.name == *name);
                if holds && stored.aliases.get(*alias).map(|name| &**name) != Some(*name) {
                    return Err(format!("{name} of the {store} stores is not known as {alias} by every holder").into());
                }
            }
        }
        for (name, holders) in values {
            let (first, _) = holders[0];
            let whole = |info: &StateInfo| info.held.as_ref().map(|held| held.whole().to_vec());
            let mut covered = Some(0usize);
            let mut seen: Vec<(&StateInfo, &str)> = Vec::new();
            for (info, hash) in &holders {
                let same = (
                    info.role,
                    info.dtype,
                    &info.encoding,
                    &info.policy,
                    info.gradient_dtype,
                    whole(info),
                ) == (
                    first.role,
                    first.dtype,
                    &first.encoding,
                    &first.policy,
                    first.gradient_dtype,
                    whole(first),
                );
                if !same || (info.held.is_none() && info.shape != first.shape) {
                    return Err(format!("{name} of the {store} stores is not described alike by every holder").into());
                }
                if let Some((_, other)) = seen.iter().find(|(known, _)| known.held == info.held) {
                    if other != hash {
                        return Err(format!("the copies of {name} of the {store} stores differ").into());
                    }
                    continue;
                }
                // Parts that differ hold no element twice, so what they hold adds up to no
                // more than the whole.
                if let Some(held) = &info.held {
                    let known = seen.iter().filter_map(|(known, _)| known.held.as_ref());
                    if known.into_iter().any(|known| known.overlaps(held)) {
                        return Err(format!("{name} of the {store} stores is held twice in parts that differ").into());
                    }
                    covered = covered
                        .zip(held.elements())
                        .and_then(|(covered, held)| covered.checked_add(held));
                }
                seen.push((info, hash));
            }
            if first
                .held
                .as_ref()
                .is_some_and(|held| covered.is_none() || covered != held.elements_of_whole())
            {
                return Err(format!("the parts of {name} of the {store} stores do not cover it").into());
            }
        }
    }
    Ok(())
}

async fn assemble<T: OptimizerElement + Serialize + DeserializeOwned>(
    world: &World,
    identity: &Identity,
    writers: &Writers<'_>,
    said: &[(u32, u32, Said)],
    own: &[(MeshCoord, [u8; 32])],
) -> Result<Manifest> {
    let mut reports = BTreeMap::new();
    for (gang, slot, said) in said {
        if let Some(failed) = &said.failed {
            bail!("gang {gang}, slot {slot}: {failed}");
        }
        if let Some(coord) = world.coord_of(*gang, *slot) {
            let hash = said.held.as_ref().context("missing checkpoint report")?;
            ensure!(hash.len() == SAID, "invalid checkpoint report from {coord}");
            reports.insert(indices(coord), (format!("gang {gang}, slot {slot}"), hash.clone()));
        }
    }
    for (coord, digest) in own {
        reports.insert(indices(*coord), (coord.to_string(), hex(digest)));
    }
    one_state(writers.holders).map_err(anyhow::Error::msg)?;
    let directory = identity.directory();
    let mut manifest = Manifest {
        format: FORMAT.into(),
        version: VERSION,
        epoch: identity.epoch,
        window: identity.window,
        mesh: MeshAxis::ALL.map(|axis| world.mesh().extent(axis)),
        at: identity.at,
        model: Metadata::new(),
        state: Metadata::new(),
        parts: Vec::new(),
    };
    let key = &identity.optimizer;
    let mut records = Vec::new();
    for (&coord, names) in &writers.names {
        ensure!(reports.contains_key(&coord), "missing checkpoint writer at {coord:?}");
        let mut stores = Vec::new();
        for kind in Kind::ALL {
            let (_, described, stored, mut metadata) =
                part(&directory, kind, coord).await.context("a part is not there")?;
            let ours = Described {
                epoch: identity.epoch,
                window: identity.window,
                coord,
                at: identity.at,
                hashes: described.hashes.clone(),
            };
            ensure!(
                described == ours
                    && same_names(&stored)
                    && stored
                        .state
                        .iter()
                        .all(|info| names.contains(&(kind, info.name.clone()))),
                "{} is not a part of this window",
                kind.file(coord)
            );
            let common = match kind {
                Kind::Model => &mut manifest.model,
                Kind::State => {
                    records.push(
                        metadata
                            .remove(key)
                            .with_context(|| format!("no AdamW host metadata under {key}"))?,
                    );
                    &mut manifest.state
                }
            };
            if manifest.parts.is_empty() {
                *common = metadata;
            } else {
                ensure!(
                    *common == metadata,
                    "the {} stores hold different host metadata",
                    kind.name()
                );
            }
            stores.push(stored);
        }
        let state = stores.pop().expect("two stores");
        let model = stores.pop().expect("two stores");
        manifest.parts.push(Part { coord, model, state });
    }
    let record = AdamW::<T>::combined_record(records.iter().map(Rc::as_ref), identity.at.version)?;
    manifest.state.insert(key.clone(), record);
    one_state(&manifest.parts).map_err(anyhow::Error::msg)?;
    for holder in writers.holders {
        if let Some((from, digest)) = reports.get(&holder.coord) {
            let expected = manifest.report::<T>(key, holder)?;
            ensure!(
                expected.starts_with(&**digest),
                "{from} holds another state than the checkpoint owners wrote"
            );
        }
    }
    Ok(manifest)
}

impl Manifest {
    /// Reconstruct a seat's report in its own order. Its ranges need not be
    /// in one file, and its optimizer need not step every selected parameter.
    fn report<T: OptimizerElement + Serialize + DeserializeOwned>(&self, key: &str, holder: &Part) -> Result<Box<str>> {
        let mut digest = Sha256::new();
        let state = self.local_state::<T>(key, &holder.model.state)?;
        for (kind, metadata) in [(Kind::Model, &self.model), (Kind::State, &state)] {
            for info in &holder.stored(kind).state {
                let hash = self
                    .parts
                    .iter()
                    .find_map(|part| {
                        let stored = part.stored(kind);
                        let hash = stored.hashes.get(&*info.name)?;
                        stored.state.contains(info).then_some(hash)
                    })
                    .with_context(|| format!("missing range of {} in the {} store", info.name, kind.name()))?;
                held(&mut digest, kind, &info.name, hash);
            }
            digest.update(serde_json::to_vec(metadata)?);
        }
        Ok(hex(&digest.finalize()))
    }
}

/// A complete checkpoint of a lineage.
pub struct Checkpoint {
    directory: PathBuf,
    token: Box<str>,
    manifest: Manifest,
}

impl Checkpoint {
    /// The checkpoint of `window` of `epoch` in the lineage at `lineage`. A window without a
    /// mark has none, and a manifest that is not the one the mark names is an error.
    pub fn open(lineage: &Path, epoch: u64, window: u64) -> Result<Self> {
        let token = Ledger::open(lineage)?.marked(epoch, window)?.with_context(|| {
            format!(
                "window {window} of epoch {epoch} is not complete in the lineage at {}",
                lineage.display()
            )
        })?;
        let directory = directory(lineage, epoch, window);
        let path = directory.join(MANIFEST);
        let bytes = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
        ensure!(
            *hex(&Sha256::digest(&bytes)) == *token,
            "{} is not the manifest the mark of its window names",
            path.display()
        );
        let manifest: Manifest = serde_json::from_slice(&bytes).with_context(|| format!("{}", path.display()))?;
        ensure!(
            &*manifest.format == FORMAT && manifest.version == VERSION,
            "{} is not a manifest this build reads",
            path.display()
        );
        ensure!(
            (manifest.epoch, manifest.window) == (epoch, window),
            "{} is the manifest of another window",
            path.display()
        );
        Ok(Self {
            directory,
            token,
            manifest,
        })
    }

    /// The checkpoint an epoch that began now in the lineage at `lineage` would resume from.
    /// Nothing when it would start where the program does. This reads only.
    pub fn latest(lineage: &Path) -> Result<Option<Self>> {
        match Ledger::open(lineage)?.latest()? {
            Some((_, Some(base))) => Self::open(lineage, base.epoch, base.window).map(Some),
            _ => Ok(None),
        }
    }

    pub fn epoch(&self) -> u64 {
        self.manifest.epoch
    }

    pub fn window(&self) -> u64 {
        self.manifest.window
    }

    /// The token of the window's mark: the SHA-256 of the manifest's bytes.
    pub fn token(&self) -> &str {
        &self.token
    }

    /// The version and the sample the checkpoint stands at.
    pub fn position(&self) -> Position {
        self.manifest.at
    }

    /// The extents of the mesh the checkpoint was taken on, along its replica, stage and
    /// slice axes.
    pub fn mesh(&self) -> [u32; 3] {
        self.manifest.mesh
    }

    /// What the checkpoint holds, as one hash that depends on how its mesh cuts the values.
    ///
    /// It is the SHA-256 over the parts in writer coordinate order, of the SHA-256
    /// of each part. The hash of a part is over its model store and then its state store, and
    /// in each over the values in the order of the store: the name of the store, a zero byte,
    /// the name of the value, a zero byte, the XXH128 of the value's little-endian bytes in
    /// lower-case hexadecimal, and a zero byte.
    pub fn digest(&self) -> Box<str> {
        let mut digest = Sha256::new();
        for part in &self.manifest.parts {
            digest.update(part.digest());
        }
        hex(&digest.finalize())
    }

    /// Whether `seats`, the seats of one process, hold the state this checkpoint was taken
    /// of, so that it restores into them: [`restore`](Self::restore) writes nothing unless
    /// this holds. `every` says that the process runs every coordinate of its World, so a
    /// value the checkpoint holds and no seat does is a value the program lacks.
    fn fits<T: OptimizerElement + Serialize + DeserializeOwned>(
        &self,
        seats: &[Seat<T>],
        every: bool,
    ) -> Result<Vec<Metadata>> {
        if every {
            let parts: Vec<_> = seats.iter().map(Part::layout).collect();
            one_state(&parts).map_err(|cause| refused(cause.into()))?;
        }
        for kind in Kind::ALL {
            let store = kind.name();
            let mut known: BTreeMap<&str, &StateInfo> = BTreeMap::new();
            let mut aliases = StateAliases::new();
            for part in &self.manifest.parts {
                let stored = part.stored(kind);
                known.extend(stored.state.iter().map(|info| (&*info.name, info)));
                aliases.extend(stored.aliases.iter().map(|(alias, name)| (alias.clone(), name.clone())));
            }
            let mut held = std::collections::BTreeSet::new();
            for seat in seats {
                let coord = seat.coord();
                let live = kind.of(seat);
                for info in live.info() {
                    let saved = known.get(&*info.name).ok_or_else(|| {
                        refused(format!(
                            "{coord} holds {} in its {store} store, and the checkpoint does not",
                            info.name
                        ))
                    })?;
                    let mut saved = (*saved).clone();
                    // The cut aside: a value both describe is the same when its whole is.
                    let whole = |info: &StateInfo| info.held.as_ref().map(|held| held.whole().to_vec());
                    if whole(&saved).is_some() && whole(&saved) == whole(&info) {
                        saved.held.clone_from(&info.held);
                        saved.shape.clone_from(&info.shape);
                    }
                    if saved != info {
                        return Err(refused(format!(
                            "{} of the {store} store at {coord} is not the value the checkpoint holds: {info:?} here and \
                             {saved:?} there",
                            info.name
                        )));
                    }
                    held.insert(info.name.clone());
                }
                for (alias, name) in live.aliases() {
                    if aliases.get(&alias) != Some(&name) {
                        return Err(refused(format!(
                            "the {store} store at {coord} knows {name} as {alias}, and the checkpoint does not"
                        )));
                    }
                }
                // An alias of a value this seat holds is part of the value's store.
                let (own, names) = (live.aliases(), live.info());
                for (alias, name) in &aliases {
                    let here = names.iter().any(|info| *info.name == **name);
                    if here && own.get(alias) != Some(name) {
                        return Err(refused(format!(
                            "the checkpoint knows {name} of the {store} store as {alias}, and {coord} does not"
                        )));
                    }
                }
            }
            if let Some(lacking) = known.keys().find(|name| every && !held.contains(**name)) {
                return Err(refused(format!(
                    "the checkpoint holds {lacking} in its {store} stores, and no seat of this process does"
                )));
            }
        }
        let mut states = Vec::with_capacity(seats.len());
        for seat in seats {
            let coord = seat.coord();
            let optimizer = seat.optimizer();
            let key = optimizer.record_key();
            let state = self.manifest.local_state::<T>(&key, &seat.model().info())?;
            let step = optimizer.accepts(&state[&key]);
            let step =
                step.map_err(|error| refused(format!("the optimizer at {coord} and the checkpoint: {error:#}")))?;
            if step != self.manifest.at.version {
                let version = self.manifest.at.version;
                bail!("the checkpoint is of version {version} and its optimizers have taken {step} steps");
            }
            states.push(state);
        }
        Ok(states)
    }

    /// Restore the checkpoint into `seats`, the seats of one process: every value of both
    /// stores of each, whatever part of it the seat holds, and the host metadata of the
    /// stores. A value comes from the parts that were written of it, cut to what the seat
    /// holds, and every value that is read is checked against its hash. A part that holds
    /// nothing a seat does is not read for it.
    ///
    /// Nothing is written unless every seat [fits](Self::fits). A failure after that may
    /// leave some values restored and others not.
    pub(super) async fn restore<T: OptimizerElement + Serialize + DeserializeOwned>(
        &self,
        seats: &[Seat<T>],
        every: bool,
    ) -> Result<()> {
        let states = self.fits(seats, every)?;
        let mut parts = Parts {
            checkpoint: self,
            open: BTreeMap::new(),
        };
        let mut scratch = Scratch::default();
        for (seat, state) in seats.iter().zip(states) {
            for (kind, metadata) in [(Kind::Model, self.manifest.model.clone()), (Kind::State, state)] {
                let store = kind.of(seat);
                let mut values = Listed {
                    parts: &mut parts,
                    scratch: &mut scratch,
                    kind,
                    live: (store.info().into_iter())
                        .map(|info| (info.name.clone(), info))
                        .collect(),
                };
                write_values(store, &mut values).await?;
                let archive = parts.any(kind).await?;
                store.restore_metadata(metadata, archive.metadata())?;
            }
        }
        Ok(())
    }
}

/// The bytes a restore reads values into. They are kept from one value to the next, so a
/// restore holds one value at a time: the largest it has read, and beside it the largest
/// it has put together.
#[derive(Default)]
struct Scratch {
    /// What a part holds of the value last read.
    read: Vec<u8>,
    /// The value last put together from more than one part.
    joined: Vec<u8>,
}

/// The values of one store as its tensors hold them, each read from the parts of a
/// checkpoint when it is asked for.
struct Listed<'a, 'c> {
    parts: &'a mut Parts<'c>,
    scratch: &'a mut Scratch,
    kind: Kind,
    /// What the store says of each of its values.
    live: BTreeMap<Rc<str>, StateInfo>,
}

impl SavedValues for Listed<'_, '_> {
    async fn saved(&mut self, name: &str) -> Result<&[u8]> {
        let live = self.live.get(name);
        let live = live.with_context(|| format!("{name} is not a value of the store being restored"))?;
        self.parts.value(self.kind, live, self.scratch).await
    }
}

/// The parts of a checkpoint that a restore has opened.
struct Parts<'a> {
    checkpoint: &'a Checkpoint,
    open: BTreeMap<(usize, Kind), SourceArchive<'static>>,
}

impl Parts<'_> {
    /// The file of the store `kind` of the part at `index` of the manifest, opened once and
    /// checked against what the manifest lists of it.
    async fn archive(&mut self, index: usize, kind: Kind) -> Result<&mut SourceArchive<'static>> {
        if !self.open.contains_key(&(index, kind)) {
            let manifest = &self.checkpoint.manifest;
            let listed = &manifest.parts[index];
            let at = listed.coord;
            let (archive, described, stored, _) = part(&self.checkpoint.directory, kind, at).await?;
            let ours = Described {
                epoch: manifest.epoch,
                window: manifest.window,
                coord: at,
                at: manifest.at,
                hashes: listed.stored(kind).hashes.clone(),
            };
            let same = described == ours && stored == *listed.stored(kind);
            ensure!(
                same,
                "{} in {} is not the part its manifest lists",
                kind.file(at),
                self.checkpoint.directory.display()
            );
            self.open.insert((index, kind), archive);
        }
        Ok(self.open.get_mut(&(index, kind)).expect("opened above"))
    }

    /// Fill `into` with what the part at `index` holds of the value `name` of a store `kind`.
    async fn read(&mut self, index: usize, kind: Kind, name: &str, into: &mut Vec<u8>) -> Result<()> {
        let archive = self.archive(index, kind).await?;
        let range = archive.range(name)?;
        // The read fills all of `into` or fails, so only what the buffer grows by is zeroed.
        (into.try_reserve_exact(range.len().saturating_sub(into.len())))
            .with_context(|| format!("{name} is larger than memory"))?;
        into.resize(range.len(), 0);
        archive.read_owned_range(&range, into).await
    }

    /// Any part of the store `kind`.
    async fn any(&mut self, kind: Kind) -> Result<&SourceArchive<'static>> {
        Ok(&*self.archive(0, kind).await?)
    }

    /// The bytes of the value `live` of a store `kind`, as a tensor that holds what `live`
    /// says of the value lists them: from the first part that holds each range of it. Only
    /// the parts that hold some of it are read and hashed.
    ///
    /// What a part holds of it that is the whole of it as `live` holds it is lent as it was
    /// read. A value that takes several parts is put together first.
    async fn value<'s>(&mut self, kind: Kind, live: &StateInfo, scratch: &'s mut Scratch) -> Result<&'s [u8]> {
        let Scratch { read, joined } = scratch;
        let name = &*live.name;
        let checkpoint = self.checkpoint;
        let wanted = live.held.as_ref();
        let listed = |held: &crate::Held| {
            (held.elements()).with_context(|| format!("{name} is described with more elements than this host counts"))
        };
        let mut holders: Vec<(usize, &StateInfo, &str)> = Vec::new();
        for (index, part) in checkpoint.manifest.parts.iter().enumerate() {
            let stored = part.stored(kind);
            let held = stored.state.iter().find(|info| &*info.name == name);
            let (Some(info), Some(hash)) = (held, stored.hashes.get(name)) else {
                continue;
            };
            // A part that holds nothing `live` does is not read, and neither is one that
            // holds what another did: it is a copy of it.
            let shares = match (wanted, &info.held) {
                (Some(wanted), Some(held)) => wanted.overlaps(held),
                _ => true,
            };
            if shares && holders.iter().all(|(_, read, _)| read.held != info.held) {
                holders.push((index, info, &**hash));
            }
        }
        let listed_as = |saved: &[u8], index: usize, hash: &str| {
            ensure!(
                *hex(&value_hash(saved)) == *hash,
                "{name} in {} of {} is not the value its manifest lists",
                kind.file(checkpoint.manifest.parts[index].coord),
                checkpoint.directory.display()
            );
            Ok(())
        };
        // A value nobody cut is whole in every part that holds it, and so is one that the
        // only part to read cut as `live` does.
        let uncut = holders
            .iter()
            .find(|(_, info, _)| wanted.is_none() || info.held.is_none());
        let whole = uncut.or(match &holders[..] {
            [only] if only.1.held.as_ref() == wanted => Some(only),
            _ => None,
        });
        if let Some(&(index, _, hash)) = whole {
            self.read(index, kind, name, read).await?;
            listed_as(read, index, hash)?;
            return Ok(read);
        }
        joined.clear();
        let mut filled = 0;
        for &(index, info, hash) in &holders {
            self.read(index, kind, name, read).await?;
            let saved = &read[..];
            listed_as(saved, index, hash)?;
            let (Some(wanted), Some(held)) = (wanted, &info.held) else {
                unreachable!("an uncut value is whole in one part");
            };
            let elements = listed(held)?;
            if elements == 0 {
                continue;
            }
            let (block, width) = match info.encoding {
                Some(format) => (format.block_values(), format.block_bytes()),
                None => (1, saved.len() / elements),
            };
            let room = (listed(wanted)? / block).checked_mul(width);
            let room = room.with_context(|| format!("{name} is larger than memory"))?;
            if joined.is_empty() {
                (joined.try_reserve_exact(room)).with_context(|| format!("{name} is larger than memory"))?;
                joined.resize(room, 0);
            }
            // What both hold is copied a stretch at a time, as the ranges of the two say.
            wanted.runs(held, |at, from, len| {
                let bytes = |values| values / block * width;
                joined[bytes(at)..][..bytes(len)].copy_from_slice(&saved[bytes(from)..][..bytes(len)]);
                filled += len;
            });
        }
        let wanted = wanted.map(listed).transpose()?.unwrap_or(0);
        ensure!(
            filled == wanted,
            "the checkpoint holds {filled} of the {wanted} elements this process holds of {name}"
        );
        Ok(joined)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        DType,
        Held,
        Role,
    };

    #[test]
    fn the_hash_of_a_value_is_the_xxh128_of_its_bytes() {
        // What `xxhsum -H2` prints of no bytes.
        let hash = value_hash(b"");
        assert_eq!(&*hex(&hash), "99aa06d3014798d86001c324468d497f");
        assert_ne!(hash, value_hash(&[0]));
    }

    #[test]
    fn a_note_says_what_a_coordinate_holds_or_why_nothing_was_written() {
        let taken = Taken {
            files: Vec::new(),
            digests: [(MeshCoord::new(1, 0, 1), [0xab; 32])].into(),
        };
        let note = |written: Outcome<(), Box<str>>, longest| Said::note(&taken, &written, longest).unwrap();
        let read = |note: &[u8]| serde_json::from_slice::<Said>(note).unwrap();
        let whole = note(Ok(()), gang::NOTE_MAX);
        assert_eq!(read(&whole).held, Some("ab".repeat(SAID / 2).into()));
        assert!(whole.len() <= gang::report_note_max(53));
        // A cause is cut to what fits, with what its escapes take.
        let cause = "\"\u{1}\u{e9}".repeat(100);
        let failed = note(Err(cause.as_str().into()), 64);
        let said = read(&failed).failed.expect("the note says why");
        assert!(failed.len() <= 64 && !said.is_empty() && cause.starts_with(&*said));
    }

    /// A manifest of one stage, with a part per slice that holds `held` of the one value of
    /// its model store under `hash`.
    fn of_parts(parts: &[(&Held, &str)]) -> Manifest {
        let none = || Stored {
            state: Vec::new(),
            aliases: StateAliases::new(),
            hashes: BTreeMap::new(),
            metadata_hash: "".into(),
        };
        let part = |slice: usize, (held, hash): &(&Held, &str)| Part {
            coord: [0, 0, slice as u32],
            model: Stored {
                state: vec![StateInfo {
                    name: "w".into(),
                    role: Role::Parameter,
                    dtype: DType::F32,
                    shape: held.dims(),
                    encoding: None,
                    policy: None,
                    gradient_dtype: None,
                    held: Some((*held).clone()),
                }],
                hashes: [("w".into(), (*hash).into())].into(),
                ..none()
            },
            state: none(),
        };
        Manifest {
            format: FORMAT.into(),
            version: VERSION,
            epoch: 0,
            window: 0,
            mesh: [1, 1, parts.len() as u32],
            at: Position { version: 0, cursor: 0 },
            model: BTreeMap::new(),
            state: BTreeMap::new(),
            parts: parts
                .iter()
                .enumerate()
                .map(|(slice, held)| part(slice, held))
                .collect(),
        }
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn the_parts_of_a_value_hold_each_place_of_it_once() {
        let rows = |whole: &[usize], rows: core::ops::Range<usize>| Held::new(whole, [(0, rows)]).unwrap();
        let state = |parts: &[(&Held, &str)]| one_state(&of_parts(parts).parts).map_err(String::from);
        let refused = |parts: &[(&Held, &str)], text: &str| assert_eq!(state(parts), Err(text.into()));
        let [low, high, across, last] = [0..3, 3..6, 2..5, 4..6].map(|held| rows(&[6, 2], held));
        assert_eq!(state(&[(&low, "a"), (&high, "b")]), Ok(()));
        // Parts that share a place are refused though what they hold adds up to the whole.
        refused(
            &[(&low, "a"), (&across, "b")],
            "w of the model stores is held twice in parts that differ",
        );
        refused(
            &[(&low, "a"), (&last, "b")],
            "the parts of w of the model stores do not cover it",
        );
        // Holders of the same part are copies of it.
        assert_eq!(state(&[(&low, "a"), (&high, "b"), (&low, "a")]), Ok(()));
        refused(
            &[(&low, "a"), (&high, "b"), (&low, "c")],
            "the copies of w of the model stores differ",
        );
        // What the parts hold is compared by their ranges, whatever the value has of elements.
        let large = [1 << 31, 1 << 31];
        let [half, other, more] = [0..1 << 30, 1 << 30..1 << 31, (1 << 30) - 1..1 << 31].map(|held| rows(&large, held));
        assert_eq!(state(&[(&half, "a"), (&other, "b")]), Ok(()));
        refused(
            &[(&half, "a"), (&more, "b")],
            "w of the model stores is held twice in parts that differ",
        );
        refused(&[(&half, "a")], "the parts of w of the model stores do not cover it");
        let whole = Held::entire(&large);
        assert_eq!(state(&[(&whole, "a"), (&whole, "a")]), Ok(()));
    }

    #[test]
    fn a_loss_can_remove_a_copy_but_not_the_last_owner_of_a_range() {
        let [low, high] = [0..2, 2..4].map(|rows| Held::new(&[4], [(0, rows)]).unwrap());
        let mut parts = of_parts(&[(&low, "a"), (&high, "b"), (&high, "b")]).parts;
        parts[1].coord = [1, 0, 0];
        parts[2].coord = [2, 0, 0];
        let owners = Owners { parts, required: None };
        let writers = owners.writers(&[0, 2]).unwrap();
        assert_eq!(
            writers.names.keys().copied().collect::<Vec<_>>(),
            [[0, 0, 0], [2, 0, 0]]
        );
        assert!(owners.writers(&[0]).is_err());
    }
}
