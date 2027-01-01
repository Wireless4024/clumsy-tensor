//! Native job entry, membership, process services and exit handling.
use super::super::{
    GangExchange,
    Refusal,
    Seating,
};
use super::*;
use clumsy_runtime::gang::{
    self,
    Announced,
    EXIT_REFUSED,
    Entries,
};
use clumsy_runtime::time::timeout;
use sha2::{
    Digest,
    Sha256,
};
use std::fs::File;
use std::io::{
    self,
    Read as _,
    Write as _,
};
use std::path::Path;
use std::process::ExitCode;
use std::time::Duration;

#[derive(Default)]
pub(super) struct Launch {
    /// What the launcher told this member alone, then what it told every member.
    told: [Entries; 2],
    /// The epoch of the job this process was started into.
    epoch: u64,
    /// The directory of the job's lineage, when the launcher was given one.
    lineage: Option<Box<Path>>,
    /// How long a member waits on a peer inside a pass.
    pass_deadline: Option<Duration>,
}

impl Carrier {
    /// The gang this process is a member of.
    fn gang(&self) -> Option<&GangExchange> {
        self.cohort().map(CohortExchange::gang)
    }

    pub(super) fn cohort(&self) -> Option<&CohortExchange> {
        match self {
            Self::Alone(_) => None,
            Self::Among(exchange) => Some(exchange),
        }
    }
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
            return Ok(Self::local(mesh));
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
            launch: Launch {
                epoch: bootstrap.gang.epoch,
                lineage: bootstrap.lineage.map(|path| Path::new(&*path).into()),
                pass_deadline: Some(bootstrap.pass_deadline),
                told: [bootstrap.member, bootstrap.job],
            },
            windows: Cell::default(),
            ended: OnceCell::new(),
        })
    }

    /// The epoch of the job this process was started into. A launcher counts epochs from 1,
    /// or goes on after the ones in the ledger of the job's [lineage](Self::lineage), and
    /// moves on when it starts every gang again. A process alone is in epoch 0.
    pub fn epoch(&self) -> u64 {
        self.launch.epoch
    }

    /// The directory of the lineage the job keeps what it resumes from in, as an absolute
    /// path, when its launcher was given one. The [ledger](gang::Ledger) there has the record
    /// of this [epoch](Self::epoch). A process alone was handed none.
    pub fn lineage(&self) -> Option<&Path> {
        self.launch.lineage.as_deref()
    }

    /// How long a member of a job waits on a peer inside a pass. A member that runs and
    /// reaches no such wait for two seconds longer is taken for stuck, so this is the time
    /// a member has for what it does alone between two of them. A process alone has no
    /// deadline.
    pub fn pass_deadline(&self) -> Option<Duration> {
        self.launch.pass_deadline
    }

    /// What the launcher told this member under `name`: a setting of its own, or else one of
    /// the whole job. This is how the members of one program come to differ, for one in the
    /// device each runs on. A process alone was told nothing.
    pub fn setting(&self, name: &str) -> Option<&str> {
        self.launch.told.iter().find_map(|entries| entries.get(name))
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
