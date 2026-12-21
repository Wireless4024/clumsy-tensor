//! Where the coordinates of a mesh run: all in this process, or one in each member of a gang.

use std::fs::File;
use std::io::{
    self,
    Read as _,
    Write as _,
};
use std::process::ExitCode;
use std::rc::Rc;

use clumsy_runtime::gang::{
    self,
    Announced,
    Bootstrap,
    EXIT_REFUSED,
    Entries,
    Finding,
    Outcome,
    Window,
};
use sha2::{
    Digest,
    Sha256,
};

use super::cohort::CohortExchange;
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
};
use crate::{
    Error,
    Result,
};

enum Carrier {
    /// Every coordinate is a task of this thread.
    Alone(Rc<LocalExchange>),
    /// This process is one member of a gang and runs one coordinate.
    Joined(Rc<GangExchange>),
    /// This process is one member of one of the gangs of a job, each of which runs a replica.
    Among(Rc<CohortExchange>),
}

impl Carrier {
    /// The gang this process is a member of.
    fn gang(&self) -> Option<&GangExchange> {
        match self {
            Self::Alone(_) => None,
            Self::Joined(exchange) => Some(exchange),
            Self::Among(exchange) => Some(exchange.gang()),
        }
    }

    /// The cohort a window runs in: there is one in a job of several gangs.
    fn cohort(&self) -> Result<&CohortExchange> {
        match self {
            Self::Among(exchange) => Ok(exchange),
            _ => Err(Error::msg("a World has windows when it is a job of several gangs")),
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
/// accepts a request [begins](Self::begin) each pass it takes, and the others wait to be
/// [announced](Self::announced) one.
///
/// In a job of several gangs each gang runs one replica of the mesh, and the replicas meet in
/// windows. One process [opens](Self::open) a window, the others wait for it to be
/// [opened](Self::opened), every process follows its row under the window's number as the
/// pass, and each [closes](Self::close) the window with what it found, to learn whether the
/// window's results are to be applied.
pub struct World {
    mesh: MeshShape,
    carrier: Carrier,
    /// What the launcher told this member alone, then what it told every member.
    told: [Entries; 2],
}

/// The extents of `mesh` in the order of its axes, as the members of a job publish them.
fn extents(mesh: MeshShape) -> String {
    MeshAxis::ALL.map(|axis| mesh.extent(axis).to_string()).join("x")
}

impl World {
    /// Enter the World of `mesh` this process was started into.
    ///
    /// A process a launcher handed a [`Bootstrap`] is a member of its gang. It joins the gang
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
    pub async fn enter(mesh: MeshShape) -> Result<Self> {
        let Some(bootstrap) = Bootstrap::from_env()? else {
            let carrier = Carrier::Alone(Rc::new(LocalExchange::new()));
            let told = Default::default();
            return Ok(Self { mesh, carrier, told });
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
        let alike: [u8; 32] = Sha256::digest(format!("{settings:?}")).into();
        let published = Entries::new(settings)?;
        let attempt = Rc::new(gang::join(&bootstrap, &published).await?);
        let exchange = GangExchange::new(attempt, seating)?;
        let carrier = if several {
            Carrier::Among(Rc::new(CohortExchange::new(exchange, alike)))
        } else {
            Carrier::Joined(Rc::new(exchange))
        };
        let told = [bootstrap.member, bootstrap.job];
        Ok(Self { mesh, carrier, told })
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

    /// The coordinates this process runs: every one when it is alone, its own as a member.
    pub fn coords(&self) -> Box<[MeshCoord]> {
        match self.carrier.gang() {
            None => self.mesh.coords().collect(),
            Some(gang) => [gang.coord()].into(),
        }
    }

    /// The hand-off between the coordinates of this World.
    pub fn exchange(&self) -> Rc<dyn Exchange> {
        match &self.carrier {
            Carrier::Alone(exchange) => exchange.clone(),
            Carrier::Joined(exchange) => exchange.clone(),
            Carrier::Among(exchange) => exchange.clone(),
        }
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
    /// another row than gang 0 is refused there. Between gangs one thing crosses: the sum
    /// that brings the cotangent of a region's input to every replica. A row that moves
    /// anything else along the replica axis is refused here, in every gang.
    pub async fn agree(&self, plan: &SemanticPlan) -> Result<()> {
        let (row, world) = (plan.mesh(), self.mesh);
        if row != world {
            let (row, world) = (extents(row), extents(world));
            let reason = format!("the row is of a mesh of {row} and the World is of a mesh of {world}");
            return Err(gang::Refusal::new(reason).into());
        }
        match &self.carrier {
            Carrier::Alone(_) => Ok(()),
            Carrier::Joined(exchange) => exchange.agree(plan).await,
            Carrier::Among(exchange) => exchange.agree(plan).await,
        }
    }

    /// Wait until every process of this World is ready. The passes follow. The gangs of a job
    /// join each other here, each once its own members are ready.
    pub async fn start(&self) -> Result<()> {
        match &self.carrier {
            Carrier::Alone(_) => Ok(()),
            Carrier::Joined(exchange) => exchange.start().await,
            Carrier::Among(exchange) => exchange.start().await,
        }
    }

    /// Whether this process opens the windows of its World and decides them: the member in
    /// slot 0 of gang 0, in a job of several gangs. A World of one gang, or of a process
    /// alone, has no windows.
    pub fn opens(&self) -> bool {
        matches!(&self.carrier, Carrier::Among(exchange) if exchange.opens())
    }

    /// Open the next window on the state of version `state`, with a `note` on it whose
    /// meaning is the program's. The process that [opens the windows](Self::opens) does this,
    /// and every process then follows its row under the window's number as the pass. A window
    /// carries one run.
    ///
    /// The window is sealed with the gangs this process knows to stand. A gang it knows to be
    /// lost is left out, and the sums of the window have no term of its replica. A loss that
    /// another slot of gang 0 found after it reported on the last window is not known here
    /// yet: the window is still sealed with that gang, and is void as well.
    pub async fn open(&self, state: u64, note: &[u8]) -> Result<Rc<Window>> {
        self.carrier.cohort()?.open(state, note).await
    }

    /// Wait for the next window to be opened, as long as that takes. Nothing when the World
    /// parts instead, and what is left is to [finish](Self::finish).
    pub async fn opened(&self) -> Result<Option<Rc<Window>>> {
        self.carrier.cohort()?.opened().await
    }

    /// Close `window`: say what this process found in its results, which it computed from the
    /// state of version `state`, and take the decision on the window. The process that opened
    /// the window decides it once every process has said what it found, with `note` on the
    /// decision. A window is [committed](gang::Verdict::Commit) when every process holds its
    /// results, computed from the window's state. Its results are to be applied then, and
    /// only then: a gang lost inside the window makes it [void](gang::Verdict::Void), and its
    /// sums may be short of that replica's term.
    pub async fn close(&self, window: &Window, state: u64, finding: Finding, note: &[u8]) -> Result<Outcome> {
        self.carrier.cohort()?.close(window, state, finding, note).await
    }

    /// Wait for `wait`, which is something outside this World: a request to come, or its
    /// client to take what it is sent. It may take as long as it likes: a member of a gang is
    /// idle from here until it [begins](Self::begin) a pass or is [announced](Self::announced)
    /// one, and only a pass has a deadline. A gang that ends meanwhile ends the wait with its
    /// cause.
    pub async fn idle<T>(&self, wait: impl Future<Output = T>) -> Result<T> {
        match self.carrier.gang() {
            None => Ok(wait.await),
            Some(gang) => gang.idle(wait).await,
        }
    }

    /// Announce the pass `pass` to the other processes of this World, with a `note` on it
    /// whose meaning is the program's: what they must know of a request to run their part.
    /// The process that accepts a request does this for each pass the request takes, and every
    /// process follows its row under that pass. A note is no longer than [`gang::NOTE_MAX`]. A
    /// process alone has nobody to tell, and its notes are held to the same length.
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

    /// Wait for the next pass another process of this World announces, as long as that takes.
    /// Nothing when the World parts instead, and what is left is to [finish](Self::finish). A
    /// process alone is announced nothing.
    pub async fn announced(&self) -> Result<Option<Announced>> {
        match self.carrier.gang() {
            None => Ok(None),
            Some(gang) => gang.announced().await,
        }
    }

    /// Part from the other processes of this World, once every pass is done.
    pub async fn finish(&self) -> Result<()> {
        match &self.carrier {
            Carrier::Alone(_) => Ok(()),
            Carrier::Joined(exchange) => exchange.finish().await,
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
/// which goes to standard error first. The error is written in one piece, because the members
/// of a gang share a standard error and their lines would run into each other.
pub fn leave(outcome: Result<()>) -> ExitCode {
    let Err(error) = outcome else {
        return ExitCode::SUCCESS;
    };
    let _ = io::stderr().write_all(format!("{error:#}\n").as_bytes());
    ExitCode::from(exit_status(&error))
}

/// The exit status of a program that ends with `error`: [`EXIT_REFUSED`] when a region or a
/// member was refused, which another attempt would be as well, and 1 for any other failure. A
/// launcher tells by it whether starting the gang again can help.
pub fn exit_status(error: &Error) -> u8 {
    let refused = |cause: &(dyn core::error::Error + 'static)| {
        let wrapped = cause.downcast_ref::<io::Error>().and_then(gang::refusal);
        wrapped.is_some() || cause.is::<gang::Refusal>() || cause.is::<Refusal>()
    };
    if error.chain().any(refused) { EXIT_REFUSED } else { 1 }
}
