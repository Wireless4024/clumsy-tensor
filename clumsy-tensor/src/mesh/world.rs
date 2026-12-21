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
};
use sha2::{
    Digest,
    Sha256,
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
pub struct World {
    mesh: MeshShape,
    carrier: Carrier,
    /// What the launcher told this member alone, then what it told every member.
    told: [Entries; 2],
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
    pub async fn enter(mesh: MeshShape) -> Result<Self> {
        let Some(bootstrap) = Bootstrap::from_env()? else {
            let carrier = Carrier::Alone(Rc::new(LocalExchange::new()));
            let told = Default::default();
            return Ok(Self { mesh, carrier, told });
        };
        // A gang started for another mesh is refused before this member takes a seat in it.
        let seating = Seating::in_order(mesh);
        let (filled, slots) = (seating.slots(), bootstrap.gang.slots);
        if filled != slots {
            let reason = format!("the seating fills {filled} slots and the gang has {slots}");
            return Err(gang::Refusal::new(reason).into());
        }
        let extents = MeshAxis::ALL.map(|axis| mesh.extent(axis).to_string());
        let published = Entries::new([("mesh", extents.join("x")), ("build", build()?)])?;
        let attempt = Rc::new(gang::join(&bootstrap, &published).await?);
        let exchange = GangExchange::new(attempt, seating)?;
        let carrier = Carrier::Joined(Rc::new(exchange));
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
        match &self.carrier {
            Carrier::Alone(_) => self.mesh.coords().collect(),
            Carrier::Joined(exchange) => [exchange.coord()].into(),
        }
    }

    /// The hand-off between the coordinates of this World.
    pub fn exchange(&self) -> Rc<dyn Exchange> {
        match &self.carrier {
            Carrier::Alone(exchange) => exchange.clone(),
            Carrier::Joined(exchange) => exchange.clone(),
        }
    }

    /// Check that every process of this World follows `plan`. A member that derived another
    /// row is refused, and with it the gang. Every member checks its rows in the same order,
    /// before the World [starts](Self::start). A process alone has one row.
    pub async fn agree(&self, plan: &SemanticPlan) -> Result<()> {
        match &self.carrier {
            Carrier::Alone(_) => Ok(()),
            Carrier::Joined(exchange) => exchange.agree(plan).await,
        }
    }

    /// Wait until every process of this World is ready. The passes follow.
    pub async fn start(&self) -> Result<()> {
        match &self.carrier {
            Carrier::Alone(_) => Ok(()),
            Carrier::Joined(exchange) => exchange.start().await,
        }
    }

    /// Wait for `wait`, which is something outside this World: a request to come, or its
    /// client to take what it is sent. It may take as long as it likes: a member of a gang is
    /// idle from here until it [begins](Self::begin) a pass or is [announced](Self::announced)
    /// one, and only a pass has a deadline. A gang that ends meanwhile ends the wait with its
    /// cause.
    pub async fn idle<T>(&self, wait: impl Future<Output = T>) -> Result<T> {
        match &self.carrier {
            Carrier::Alone(_) => Ok(wait.await),
            Carrier::Joined(exchange) => exchange.idle(wait).await,
        }
    }

    /// Announce the pass `pass` to the other processes of this World, with a `note` on it
    /// whose meaning is the program's: what they must know of a request to run their part.
    /// The process that accepts a request does this for each pass the request takes, and every
    /// process follows its row under that pass. A note is no longer than [`gang::NOTE_MAX`]. A
    /// process alone has nobody to tell, and its notes are held to the same length.
    pub async fn begin(&self, pass: u64, note: &[u8]) -> Result<()> {
        match &self.carrier {
            Carrier::Alone(_) if note.len() > gang::NOTE_MAX => {
                let longest = gang::NOTE_MAX;
                Err(Error::msg(format!(
                    "the note of pass {pass} is longer than {longest} bytes"
                )))
            }
            Carrier::Alone(_) => Ok(()),
            Carrier::Joined(exchange) => exchange.begin(pass, note).await,
        }
    }

    /// Wait for the next pass another process of this World announces, as long as that takes.
    /// Nothing when the World parts instead, and what is left is to [finish](Self::finish). A
    /// process alone is announced nothing.
    pub async fn announced(&self) -> Result<Option<Announced>> {
        match &self.carrier {
            Carrier::Alone(_) => Ok(None),
            Carrier::Joined(exchange) => exchange.announced().await,
        }
    }

    /// Part from the other processes of this World, once every pass is done.
    pub async fn finish(&self) -> Result<()> {
        match &self.carrier {
            Carrier::Alone(_) => Ok(()),
            Carrier::Joined(exchange) => exchange.finish().await,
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
