//! Where the coordinates of a mesh run: all in this process, or one in each member of a gang.

use core::cell::{
    Cell,
    OnceCell,
};
use std::fs::File;
use std::io::{
    self,
    Read as _,
    Write as _,
};
use std::path::Path;
use std::process::ExitCode;
use std::rc::Rc;
use std::time::Duration;

use clumsy_runtime::gang::{
    self,
    Announced,
    EXIT_REFUSED,
    Entries,
    Finding,
    Outcome,
    Verdict,
    Window,
};
use clumsy_runtime::time::timeout;
use sha2::{
    Digest,
    Sha256,
};

use super::cohort::{
    CohortExchange,
    Decided,
    Partition,
};
use super::{
    Exchange,
    GangExchange,
    LocalExchange,
    MeshAxis,
    MeshCoord,
    MeshShape,
    Refusal,
    Seating,
    SemanticPlan,
    transit,
};
use crate::{
    Device,
    Error,
    Result,
    Tensor,
};

enum Carrier {
    /// Every coordinate is a task of this thread.
    Alone(Rc<LocalExchange>),
    /// One coordinate in this process. Slot 0 of gang 0 coordinates the windows.
    Among(Rc<CohortExchange>),
}

impl Carrier {
    /// The gang this process is a member of.
    fn gang(&self) -> Option<&GangExchange> {
        self.cohort().map(CohortExchange::gang)
    }

    fn cohort(&self) -> Option<&CohortExchange> {
        match self {
            Self::Alone(_) => None,
            Self::Among(exchange) => Some(exchange),
        }
    }
}

/// The World a program runs in, which one program enters the same way alone and as a member
/// of a gang.
///
/// The program dry-runs its regions, has the World [agree](Self::agree) on each row,
/// [starts](Self::start), follows the rows at every coordinate [this process
/// runs](Self::coords) over the World's [hand-off](Self::exchange) and
/// [finishes](Self::finish). A World that is dropped before it finished ends its gang, once
/// the hand-offs it gave out are dropped as well.
///
/// A program that serves requests is [idle](Self::idle) between them. The process that
/// accepts a request [begins](Self::begin) each pass it takes, and the others of its gang
/// wait to be [announced](Self::announced) one.
///
/// A program that changes a state in steps runs each step in a window. One process
/// [opens](Self::open) a window, the others wait for it to be [opened](Self::opened), every
/// process follows its row under the window's number as the pass, and each
/// [closes](Self::close) the window with what it found, to learn whether the window's
/// results are to be applied. In a job of several gangs each gang runs one replica of the
/// mesh. One gang runs the entire mesh. A process alone opens and decides its own windows.
pub struct World {
    mesh: MeshShape,
    carrier: Carrier,
    /// What the launcher told this member alone, then what it told every member.
    told: [Entries; 2],
    /// The epoch of the job this process was started into.
    epoch: u64,
    /// The directory of the job's lineage, when the launcher was given one.
    lineage: Option<Box<Path>>,
    /// How long a member waits on a peer inside a pass.
    pass_deadline: Option<Duration>,
    /// The number of the next window a process alone opens, and the window that is open.
    windows: Cell<(u64, Option<u64>)>,
    /// Why a process alone has no more windows: a note it could not have said in a job, or a
    /// record that failed. A member of a job ends its attempt for either.
    ended: OnceCell<Box<str>>,
}

/// What lends memory of `device` to the other members of a gang on this host, when it is a
/// card this build lends memory of.
fn lender(device: &Device) -> Result<Option<Rc<dyn gang::Lender>>> {
    #[cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]
    if let Some(card) = crate::pool::card::Card::of(device)? {
        return Ok(Some(Rc::new(card)));
    }
    let _ = device;
    Ok(None)
}

/// The extents of `mesh` in the order of its axes, as the members of a job publish them.
fn extents(mesh: MeshShape) -> String {
    MeshAxis::ALL.map(|axis| mesh.extent(axis).to_string()).join("x")
}

impl World {
    /// Enter the World of `mesh` this process was started into, as a program that runs on
    /// `device`.
    ///
    /// A process a launcher invited is a member of its gang: it [arrives](gang::arrive) at the
    /// launcher, which answers with its [`Bootstrap`](gang::Bootstrap). It joins the gang
    /// and runs the coordinate of its slot, in the order of [`Seating::in_order`]. The mesh and
    /// the digest of the running executable are settings every member must hold alike, so a
    /// member started for another mesh or from another build is refused. They are published
    /// as `mesh` and `build`, names a launcher's own settings cannot use. Any other process is
    /// alone and runs every coordinate as a task of this thread.
    ///
    /// In a job of several gangs the gangs are the replicas of the mesh: gang `g` runs replica
    /// `g`, and its slots run the coordinates of that replica in the order of
    /// [`Seating::column`]. A mesh with another number of replicas than the job has gangs is
    /// refused. The gangs join each other when the World [starts](Self::start), and a gang
    /// that holds another mesh or another build than gang 0 is refused there.
    ///
    /// A member names the device it runs on as it enters, since two members of a gang on one
    /// host settle what their route crosses in while they join. A tensor crosses in chunks,
    /// of at most 4 MiB in host memory. Where both named a card and the cards can, they lend each other
    /// memory of them, and a chunk of 1 MiB or more that one sends from a tensor on its card
    /// to a tensor on the other's passes through no host memory. A tensor of 4 MiB or more
    /// lands in memory its card lends for that tensor alone, which the sender's card writes
    /// and the tensor then is: it is copied once, counted in
    /// [block bytes](Self::block_bytes), and keeps that memory lent while it lives. Where a
    /// card lends none for a tensor, its chunks after the first are up to
    /// `clumsy.gang.card.chunk_bytes` long and are copied twice. A shorter chunk crosses in
    /// host memory, so a pair that hands over short tensors alone counts no
    /// [card bytes](Self::card_bytes); `clumsy.mesh.card.min_chunk_bytes` sets that length
    /// when the program is built. A tensor on
    /// another device than the one named crosses in host memory too, as every tensor of a
    /// pair whose cards cannot. A program that is told its device by its launcher asks
    /// [`told`](Self::told) before it enters. A process alone opens no route, and its device
    /// decides nothing here.
    pub async fn enter(mesh: MeshShape, device: &Device) -> Result<Self> {
        let Some(bootstrap) = gang::arrive()? else {
            return Ok(Self {
                mesh,
                carrier: Carrier::Alone(Rc::new(LocalExchange::new())),
                told: Default::default(),
                epoch: 0,
                lineage: None,
                pass_deadline: None,
                windows: Cell::default(),
                ended: OnceCell::new(),
            });
        };
        let several = bootstrap.gangs > 1;
        let replicas = mesh.extent(MeshAxis::Replica);
        if several && replicas != bootstrap.gangs {
            let gangs = bootstrap.gangs;
            let reason = format!("the mesh has {replicas} replicas and the job has {gangs} gangs");
            return Err(gang::Refusal::new(reason).into());
        }
        // A gang started for another mesh is refused before this member takes a seat in it.
        let seating = if several {
            Seating::column(mesh, bootstrap.gang.gang)
        } else {
            Seating::in_order(mesh)
        };
        let (filled, slots) = (seating.slots(), bootstrap.gang.slots);
        if filled != slots {
            let reason = format!("the seating fills {filled} slots and the gang has {slots}");
            return Err(gang::Refusal::new(reason).into());
        }
        let settings = [("mesh", extents(mesh)), ("build", build()?)];
        let alike = several.then(|| Sha256::digest(format!("{settings:?}")).into());
        let published = Entries::new(settings)?;
        let attempt = Rc::new(gang::join(&bootstrap, &published, lender(device)?).await?);
        let exchange = GangExchange::new(attempt, seating)?;
        let carrier = Carrier::Among(Rc::new(CohortExchange::new(exchange, alike)));
        Ok(Self {
            mesh,
            carrier,
            epoch: bootstrap.gang.epoch,
            lineage: bootstrap.lineage.map(|path| Path::new(&*path).into()),
            pass_deadline: Some(bootstrap.pass_deadline),
            told: [bootstrap.member, bootstrap.job],
            windows: Cell::default(),
            ended: OnceCell::new(),
        })
    }

    /// The epoch of the job this process was started into. A launcher counts epochs from 1,
    /// or goes on after the ones in the ledger of the job's [lineage](Self::lineage), and
    /// moves on when it starts every gang again. A process alone is in epoch 0.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// The directory of the lineage the job keeps what it resumes from in, as an absolute
    /// path, when its launcher was given one. The [ledger](gang::Ledger) there has the record
    /// of this [epoch](Self::epoch). A process alone was handed none.
    pub fn lineage(&self) -> Option<&Path> {
        self.lineage.as_deref()
    }

    /// How long a member of a job waits on a peer inside a pass. A member that runs and
    /// reaches no such wait for two seconds longer is taken for stuck, so this is the time
    /// a member has for what it does alone between two of them. A process alone has no
    /// deadline.
    pub fn pass_deadline(&self) -> Option<Duration> {
        self.pass_deadline
    }

    pub fn mesh(&self) -> MeshShape {
        self.mesh
    }

    /// What the launcher told this member under `name`: a setting of its own, or else one of
    /// the whole job. This is how the members of one program come to differ, for one in the
    /// device each runs on. A process alone was told nothing.
    pub fn setting(&self, name: &str) -> Option<&str> {
        self.told.iter().find_map(|entries| entries.get(name))
    }

    /// What the launcher told this process under `name`, for a program that asks before it
    /// [enters](Self::enter): the same as [`setting`](Self::setting) gives afterwards. A
    /// process alone was told nothing.
    pub fn told(name: &str) -> Result<Option<Box<str>>> {
        let Some(bootstrap) = gang::arrive()? else {
            return Ok(None);
        };
        let told = [&bootstrap.member, &bootstrap.job];
        Ok(told.into_iter().find_map(|entries| entries.get(name)).map(Box::from))
    }

    /// Host staging mapped by this process for its gang peers, independent of
    /// device caches. Do not add both members' views of a shared mapping when
    /// budgeting physical host memory. Zero for a process alone.
    pub fn host_staging_bytes(&self) -> u64 {
        self.carrier.gang().map_or(0, GangExchange::host_staging_bytes)
    }

    /// Payload bytes this process has sent and received **within its gang**,
    /// including host-staged transfers and [`Self::card_bytes`]. Excludes
    /// framing, control messages, and transfers between gangs. After a
    /// successful exchange each end counts the payload; sum over members
    /// and divide by two for the gang total. Zero for a process alone.
    pub fn payload_bytes(&self) -> u64 {
        self.carrier.gang().map_or(0, GangExchange::payload_bytes)
    }

    /// How many bytes this process has sent into and taken out of memory that its card and
    /// another member's lend each other: what crossed between the two cards and through no
    /// host memory. A process alone hands its tensors over as they are, and counts none.
    pub fn card_bytes(&self) -> u64 {
        self.carrier.gang().map_or(0, GangExchange::card_bytes)
    }

    /// How many of [those bytes](Self::card_bytes) this process received in the tensor they
    /// are: another member's card wrote them into memory that this card lent for the tensor,
    /// and this process copied none of them. A tensor of 4 MiB or more that lands on a card
    /// from a card that lends it memory lands so, where its card lends such memory.
    pub fn block_bytes(&self) -> u64 {
        self.carrier.gang().map_or(0, GangExchange::block_bytes)
    }

    /// The coordinates this process runs: every one when it is alone, its own as a member.
    pub fn coords(&self) -> Box<[MeshCoord]> {
        match self.carrier.gang() {
            None => self.mesh.coords().collect(),
            Some(gang) => [gang.coord()].into(),
        }
    }

    /// The coordinate of a job member, for instance the author of one of the
    /// [reports](Decided::notes). A process alone runs every coordinate, not a single seat.
    pub fn coord_of(&self, gang: u32, slot: u32) -> Option<MeshCoord> {
        let cohort = self.carrier.cohort()?;
        let coord = cohort.gang().seating.coord(slot)?;
        if cohort.several() {
            let coord = coord.with(MeshAxis::Replica, gang);
            self.mesh.contains(coord).then_some(coord)
        } else {
            (gang == 0).then_some(coord)
        }
    }

    /// The hand-off between the coordinates of this World.
    pub fn exchange(&self) -> Rc<dyn Exchange> {
        match &self.carrier {
            Carrier::Alone(exchange) => exchange.clone(),
            Carrier::Among(exchange) => exchange.clone(),
        }
    }

    /// After a commit, gather each stepped range of a replicated parameter.
    /// Call in the same order at all owners, before the next window.
    /// In-process replay uses the recorded window number as its pass.
    pub async fn gather_update(
        &self,
        pass: u64,
        plan: &SemanticPlan,
        coord: MeshCoord,
        input: usize,
        part: &Tensor,
    ) -> Result<Tensor> {
        let Some(shard) = plan.update_shard(input) else {
            anyhow::bail!("input {input} has no sharded update");
        };
        anyhow::ensure!(
            plan.mesh() == self.mesh
                && self.mesh.contains(coord)
                && shard.local_dims(coord).is_some_and(|dims| *dims == *part.shape())
                && shard.format == part.format(),
            "wrong update shard for input {input} at {coord}"
        );
        let entry = u32::try_from(plan.entries().len() + input)?;
        if let Some(cohort) = self.carrier.cohort().filter(|c| c.several()) {
            return cohort
                .partition(pass, entry, coord, Partition::Publish, &shard, part)
                .await;
        }
        transit::gather_update(self.exchange().as_ref(), pass, entry, coord, &shard, part).await
    }

    /// Check that every process of this World follows `plan`. A member that derived another
    /// row is refused, and with it the gang. Every member checks its rows in the same order,
    /// before the World [starts](Self::start). A process alone has one row.
    ///
    /// A row is a row of one mesh, and that mesh is this World's: a row derived for another
    /// mesh is refused in every process, since its sums would wait for coordinates nobody runs,
    /// or miss the terms of replicas no gang runs.
    ///
    /// The gangs of a job compare their rows when the World starts, and a gang that holds
    /// another row than gang 0 is refused there. Across gangs a window can broadcast
    /// named state from gang 0, gather named shards from a full set of replicas,
    /// and sum input cotangents (all-reduce or reduce-scatter). Other replica-axis
    /// exchanges are refused in every gang.
    ///
    /// A gang that [asks to be taken back](Self::asking) is held to the same rows in the same
    /// order when its own World starts. A row that is checked after the start is not said to
    /// a gang that already waits for a window, and that gang is lost over it.
    pub async fn agree(&self, plan: &SemanticPlan) -> Result<()> {
        let (row, world) = (plan.mesh(), self.mesh);
        if row != world {
            let (row, world) = (extents(row), extents(world));
            let reason = format!("the row is of a mesh of {row} and the World is of a mesh of {world}");
            return Err(gang::Refusal::new(reason).into());
        }
        match &self.carrier {
            Carrier::Alone(_) => Ok(()),
            Carrier::Among(exchange) => exchange.agree(plan).await,
        }
    }

    /// Wait until every process of this World is ready. The passes follow. The gangs of a job
    /// join each other here, each once its own members are ready. A member that starts its
    /// World again is [refused](gang::Refusal).
    pub async fn start(&self) -> Result<()> {
        match &self.carrier {
            Carrier::Alone(_) => Ok(()),
            Carrier::Among(exchange) => exchange.start().await,
        }
    }

    /// Whether this process opens the windows of its World and decides them: the member in
    /// slot 0 of gang 0 in a job, and a process alone.
    pub fn opens(&self) -> bool {
        match &self.carrier {
            Carrier::Alone(_) => true,
            Carrier::Among(exchange) => exchange.opens(),
        }
    }

    /// The gangs of the job that ask to be taken back into this World, in the order of their
    /// numbers. A gang that was lost and that its launcher started again calls gang 0 when
    /// its World [starts](Self::start), as the gang before it did. When the process that
    /// [opens the windows](Self::opens) has gathered the gangs by then, the gang holds the
    /// rows this World agreed on and waits for a window, and it is part of none until that
    /// process [takes it back](Self::admit). A gang that calls while that process still
    /// gathers is gathered with the others, and asks nothing.
    ///
    /// A gang asks once every process of gang 0 holds the gang's member in its own slot, by
    /// what each has told the process that opens the windows. Nothing in any other process,
    /// for a process alone and in a World of one gang.
    pub fn asking(&self) -> Box<[gang::Member]> {
        match &self.carrier {
            Carrier::Among(exchange) => exchange.asking(),
            _ => [].into(),
        }
    }

    /// Take `member`, which [asks](Self::asking), back: the next window this process
    /// [opens](Self::open) is sealed with its gang, and the sums of that window have a term
    /// of its replica again. The answer is whether the gang asks, which it does of the
    /// process that opens the windows alone.
    ///
    /// Nothing is carried over to the gang and nothing is checked of what it holds, which is
    /// what its program loaded when it started. The program takes it back only into a window
    /// whose state the gang can come by, and the note of that window is where it says how:
    /// its first window is all a gang that comes back is told.
    ///
    /// A gang is taken back in every slot or not at all, and only when it still asks as the
    /// window opens. No member of gang 0 waits for a member of the gang there: when one was
    /// lost since its slot last said that it holds it, the window is void, which can take as
    /// long as the [deadline of a pass](Self::pass_deadline), and the gang is lost again.
    pub fn admit(&self, member: gang::Member) -> bool {
        match &self.carrier {
            Carrier::Among(exchange) => exchange.admit(member),
            _ => false,
        }
    }

    /// The replicas `window` has terms of, ascending: those of the gangs it is sealed with in
    /// a job of several gangs, where gang `g` runs replica `g`, and every replica of the mesh
    /// otherwise.
    pub fn replicas(&self, window: &Window) -> Box<[u32]> {
        match &self.carrier {
            Carrier::Among(exchange) if exchange.several() => window.sealed.iter().map(|member| member.gang).collect(),
            _ => (0..self.mesh.extent(MeshAxis::Replica)).collect(),
        }
    }

    /// Open the next window on the state of version `state`, with a `note` on it whose
    /// meaning is the program's. The process that [opens the windows](Self::opens) does this,
    /// and every process then follows its row under the window's number as the pass. A window
    /// carries one run, and is [closed](Self::close) before the next is opened.
    ///
    /// In a job the window is sealed with the gangs this process knows to stand and those it
    /// [took back](Self::admit) since the last one. A gang it knows to be lost is left out,
    /// and the sums of the window have no term of its replica: [`replicas`](Self::replicas)
    /// says which it has. A loss that another slot of gang 0 found, and whose word has not
    /// reached this process yet, is not known here: the window is still sealed with that
    /// gang, and is void as well. The gangs are sealed after the note is taken, so a note
    /// cannot say which they are. It can name the gangs the process took back, of which one
    /// that has gone since is not sealed.
    ///
    /// A note is no longer than [`gang::window_note_max`] allows the job, and a longer one
    /// ends this member's attempt.
    ///
    /// The window of a process alone is sealed with no gang and has a term of every replica.
    /// Every note of its windows is held to the length it has in a job of one gang for each
    /// replica of the mesh, so a program that runs alone says nothing a job could not. A note
    /// that is longer [ends its windows](Self::close), as a member's attempt ends.
    ///
    /// A window is closed before the next is opened. A process that opens one with a window
    /// still open is [refused](gang::Refusal), alone and in a job: going on with one open is
    /// the program's doing, whatever left it open. In a job so is a process that opens one
    /// before the World has [started](Self::start), and one that does not
    /// [open the windows](Self::opens).
    pub async fn open(&self, state: u64, note: &[u8]) -> Result<Rc<Window>> {
        if let Some(cohort) = self.carrier.cohort() {
            return cohort.open(state, note).await;
        }
        self.standing()?;
        let (number, open) = self.windows.get();
        if let Some(open) = open {
            return Err(gang::Refusal::new(format!("window {open} is open and was not closed")).into());
        }
        self.short("a window", gang::window_note_max(self.gangs()), note)?;
        self.windows.set((number + 1, Some(number)));
        Ok(Rc::new(Window {
            generation: 0,
            number,
            sealed: [].into(),
            state,
            note: note.into(),
        }))
    }

    /// Wait for the next window to be opened, as long as that takes. Nothing when the World
    /// parts instead, and what is left is to [finish](Self::finish). The process that opens
    /// the windows has nobody to wait for. A process of a gang that [asks](Self::asking)
    /// waits here to be taken back, and leaves with an error when the World parts without
    /// it. A process that awaits a window with one still open, or that opens the windows
    /// itself, is [refused](gang::Refusal), and so is one in a job that awaits a window
    /// before the World has [started](Self::start).
    pub async fn opened(&self) -> Result<Option<Rc<Window>>> {
        match self.carrier.cohort() {
            Some(cohort) => cohort.opened().await,
            None => {
                self.standing()?;
                Err(gang::Refusal::new("a process alone opens its windows itself").into())
            }
        }
    }

    /// Close `window`: say what this process found in its results, which it computed from the
    /// state of version `state`, with a `note` on it whose meaning is the program's, and take
    /// the decision on the window. A note is no longer than
    /// [`gang::report_note_max`] allows the job.
    ///
    /// The process that opened the window decides it once every process has said what it
    /// found. A window is [committed](gang::Verdict::Commit) when every process holds its
    /// results, computed from the window's state. Its results are to be applied then, and
    /// only then: a veto or another state [skips](gang::Verdict::Skip) it, and losing a
    /// spoke gang inside the window makes it [void](gang::Verdict::Void). Sums can be
    /// partial in that case and must not be applied.
    ///
    /// `record` is called in the process that decides, once, when the verdict stands and
    /// before any other process hears it, with the verdict and [the notes](Decided::notes).
    /// It is where a program writes down what must outlast the decision. What it returns is
    /// the note on the outcome, which is no longer than [`gang::OUTCOME_NOTE_MAX`]. When it
    /// fails the process ends its attempt with nothing said, so no process applies a window
    /// whose record was not made. A record that is [refused](gang::Refusal) refuses the
    /// process. Every process passes the same `record`, and it is called in one.
    ///
    /// A process alone has no attempt to end. One whose record fails, or that says a note a
    /// job could not, has no windows from then on: the window stays undecided, its record is
    /// not asked for again, and every later call to open, await or close one returns the
    /// cause.
    ///
    /// A window is closed once. A process that closes one that is not the window it has open
    /// is [refused](gang::Refusal), alone and in a job.
    pub async fn close(
        &self,
        window: &Window,
        state: u64,
        finding: Finding,
        note: &[u8],
        record: impl AsyncFnOnce(&Decided<'_>) -> Result<Vec<u8>>,
    ) -> Result<Outcome> {
        if let Some(cohort) = self.carrier.cohort() {
            return cohort.close(window, state, finding, note, record).await;
        }
        self.standing()?;
        let (next, open) = self.windows.get();
        if open != Some(window.number) {
            let number = window.number;
            return Err(gang::Refusal::new(format!("window {number} is not the window that is open")).into());
        }
        self.short("a report", gang::report_note_max(self.gangs()), note)?;
        let held = state == window.state && finding == Finding::Holds;
        let decided = Decided {
            verdict: if held { Verdict::Commit } else { Verdict::Skip },
            notes: [(0, 0, note)].into(),
        };
        let note = record(&decided).await.map_err(|error| self.end(error))?;
        self.short("an outcome", gang::OUTCOME_NOTE_MAX, &note)?;
        self.windows.set((next, None));
        Ok(Outcome {
            window: window.number,
            verdict: decided.verdict,
            note: note.into(),
        })
    }

    /// The gangs of the job a process alone holds its notes to: one for each replica.
    fn gangs(&self) -> u32 {
        self.mesh.extent(MeshAxis::Replica)
    }

    /// Whether a process alone still has windows.
    fn standing(&self) -> Result<()> {
        match self.ended.get() {
            Some(cause) => Err(Error::msg(format!("the windows of this process ended: {cause}"))),
            None => Ok(()),
        }
    }

    /// End the windows of a process alone for `cause`, which is returned.
    fn end(&self, cause: Error) -> Error {
        let _ = self.ended.set(format!("{cause:#}").into());
        cause
    }

    /// A process alone's check of a note it says, which `what` holds `longest` bytes of in a
    /// job of one gang for each replica. A note that is too long ends its windows.
    fn short(&self, what: &str, longest: usize, note: &[u8]) -> Result<()> {
        if note.len() > longest {
            let (long, replicas) = (note.len(), self.gangs());
            return Err(self.end(Error::msg(format!(
                "the note of {what} takes {long} bytes, and with {replicas} replicas it holds {longest}"
            ))));
        }
        Ok(())
    }

    /// Wait for `wait`, which may take as long as it likes: a request to come, its client to
    /// take what it is sent, or work of this process's own that no pass bounds. A member of a
    /// gang is [idle](gang::Attempt::idle) for as long as the wait takes, when its launcher
    /// does not take it for stuck, and runs again when it ends. A gang that ends meanwhile
    /// ends the wait with its cause.
    pub async fn idle<T>(&self, wait: impl Future<Output = T>) -> Result<T> {
        match self.carrier.gang() {
            None => Ok(wait.await),
            Some(gang) => gang.idle(wait).await,
        }
    }

    /// Pass the point `name`: a place between two steps of the program where a job that is
    /// run to see how it takes a fault can [hold](gang::Attempt::point) a member. A member
    /// that was not asked to hold there goes straight on, and so does a process alone.
    pub async fn point(&self, name: &str) -> Result<()> {
        match self.carrier.gang() {
            None => Ok(()),
            Some(gang) => gang.point(name).await,
        }
    }

    /// Wait for `wait`, for no longer than this process runs for `deadline`: how a program
    /// bounds work that other processes wait on. A member of a gang that a launcher stands
    /// by does not [count](gang::Attempt::within) the time it was stopped for, beyond a
    /// second at a time, so a job that is stopped as a whole and continued does not run out
    /// of time by that. `None` once the deadline has passed.
    pub async fn within<T>(&self, deadline: Duration, wait: impl Future<Output = T>) -> Option<T> {
        match self.carrier.gang() {
            None => timeout(deadline, wait).await.ok(),
            Some(gang) => gang.within(deadline, wait).await,
        }
    }

    /// Announce the pass `pass` to the other processes of this process's gang, with a `note`
    /// on it whose meaning is the program's: what they must know of a request to run their
    /// part. The process that accepts a request does this for each pass the request takes, and
    /// every process follows its row under that pass. A note is no longer than
    /// [`gang::NOTE_MAX`]. A process alone has nobody to tell, and its notes are held to the
    /// same length. In a job of several gangs the other gangs hear nothing of the pass: what
    /// they run together runs in a [window](Self::open).
    pub async fn begin(&self, pass: u64, note: &[u8]) -> Result<()> {
        match self.carrier.gang() {
            None if note.len() > gang::NOTE_MAX => {
                let longest = gang::NOTE_MAX;
                Err(Error::msg(format!(
                    "the note of pass {pass} is longer than {longest} bytes"
                )))
            }
            None => Ok(()),
            Some(gang) => gang.begin(pass, note).await,
        }
    }

    /// Wait for the next pass another process of this process's gang announces, as long as
    /// that takes. Nothing when the World parts instead, and what is left is to
    /// [finish](Self::finish). A process alone is announced nothing.
    pub async fn announced(&self) -> Result<Option<Announced>> {
        match self.carrier.gang() {
            None => Ok(None),
            Some(gang) => gang.announced().await,
        }
    }

    /// Part from the other processes of this World, once every pass is done and every window
    /// is closed. A window that is still open is [refused](gang::Refusal), unless the windows
    /// of the process or its attempt have ended: the program was told of that already. A
    /// program whose step failed leaves with that error and does not finish first: its window
    /// is still open, and the refusal would say nothing of the error.
    pub async fn finish(&self) -> Result<()> {
        match &self.carrier {
            Carrier::Alone(_) => match (self.windows.get().1, self.ended.get()) {
                (Some(open), None) => {
                    Err(gang::Refusal::new(format!("window {open} is open and was not closed")).into())
                }
                _ => Ok(()),
            },
            Carrier::Among(exchange) => exchange.finish().await,
        }
    }
}

/// The identity of the running build: the SHA-256 of its executable, which holds everything
/// that was decided when it was built.
fn build() -> Result<String> {
    let mut executable = File::open(std::env::current_exe()?)?;
    let mut digest = Sha256::new();
    let mut part = vec![0; 1 << 20];
    loop {
        let read = executable.read(&mut part)?;
        if read == 0 {
            break;
        }
        digest.update(&part[..read]);
    }
    Ok(digest.finalize().iter().map(|byte| format!("{byte:02x}")).collect())
}

/// How a program leaves after `outcome`: well, or with the [status](exit_status) of its error,
/// which goes to standard error first and, for a member of a gang, to its launcher: a
/// launcher hears how a member left from the member, wherever the member runs. The error is
/// written in one piece, because the members of a gang share a standard error and their lines
/// would run into each other.
pub fn leave(outcome: Result<()>) -> ExitCode {
    let Err(error) = outcome else {
        return ExitCode::SUCCESS;
    };
    let _ = io::stderr().write_all(format!("{error:#}\n").as_bytes());
    ExitCode::from(leaving(&error))
}

/// Tell the launcher that stands by this process that the process leaves over `error`, and
/// give the [status](exit_status) it leaves with. A process no launcher stands by tells
/// nobody. A program that does not leave through [`leave`] says so here before it exits.
pub fn leaving(error: &Error) -> u8 {
    let status = exit_status(error);
    gang::leaving(status == EXIT_REFUSED, &format!("{error:#}"));
    status
}

/// The exit status of a program that ends with `error`: [`EXIT_REFUSED`] when a region or a
/// member was refused, which another attempt would be as well, and 1 for any other failure.
/// Whoever started the program reads it. The program's launcher is [told](leaving) the same,
/// and tells by it whether starting the gang again can help.
pub fn exit_status(error: &Error) -> u8 {
    let refused = |cause: &(dyn core::error::Error + 'static)| {
        let wrapped = cause.downcast_ref::<io::Error>().and_then(gang::refusal);
        wrapped.is_some() || cause.is::<gang::Refusal>() || cause.is::<Refusal>()
    };
    if error.chain().any(refused) { EXIT_REFUSED } else { 1 }
}
