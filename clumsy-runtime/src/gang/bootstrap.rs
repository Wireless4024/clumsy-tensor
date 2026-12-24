//! What a launcher hands every program it starts, and what it answers each one that arrives.

use super::{
    Entries,
    Identity,
    refuse,
    wire::{
        Reader,
        Writer,
        malformed,
    },
};
use std::{
    io,
    process::Command,
    time::Duration,
};

const INVITATION: &str = "CLUMSY_INVITATION";
const SLOT: &str = "CLUMSY_SLOT";
const GANG: &str = "CLUMSY_GANG";

/// What a launcher hands every program it starts for one gang incarnation, the same for each
/// of them: where it listens and the words to say there.
///
/// It travels as two environment variables. `CLUMSY_INVITATION` is
/// `ADDRESS:PORT,INCARNATION,CREDENTIAL`, one word that whatever carries a start to its member
/// passes on whole. `CLUMSY_SLOT` is the slot the program claims, for a start that numbers its
/// own members. A program that has neither was not invited and is alone.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Invitation {
    /// Where the launcher listens for the members of the incarnation, as `host:port`.
    pub launcher: Box<str>,
    /// The gang incarnation the program was started for. A launcher turns away a program
    /// that was started for another.
    pub incarnation: u64,
    /// The credential of the job.
    pub credential: Box<str>,
    /// The slot the program claims. Without a claim the launcher seats it in the lowest slot
    /// that is free when it arrives.
    pub slot: Option<u32>,
}

impl Invitation {
    /// The invitation this process was started with, or `None` when it has none and is alone.
    pub fn from_env() -> io::Result<Option<Self>> {
        Self::read(|name| std::env::var(name).ok())
    }

    /// The invitation in the variables `variable` reads, or `None` when it reads neither. One
    /// that does not read, and a claim that comes without an invitation, are
    /// [refused](super::Refusal): neither is taken for a process alone.
    pub fn read(variable: impl Fn(&str) -> Option<String>) -> io::Result<Option<Self>> {
        fn number<T: std::str::FromStr>(name: &str, text: &str) -> io::Result<T> {
            text.parse()
                .map_err(|_| refuse(format!("{name}=`{text}` is not a number it can hold")))
        }
        let claim = variable(SLOT);
        let Some(invited) = variable(INVITATION) else {
            return match claim {
                Some(_) => Err(refuse(format!("{SLOT} is set and {INVITATION} is not"))),
                None => Ok(None),
            };
        };
        let mut words = invited.splitn(3, ',');
        let (Some(launcher), Some(incarnation), Some(credential)) = (words.next(), words.next(), words.next()) else {
            return Err(refuse(format!(
                "{INVITATION}=`{invited}` is not ADDRESS:PORT,INCARNATION,CREDENTIAL"
            )));
        };
        Ok(Some(Self {
            launcher: launcher.into(),
            incarnation: number(INVITATION, incarnation)?,
            credential: credential.into(),
            slot: claim.map(|claim| number(SLOT, &claim)).transpose()?,
        }))
    }

    /// The variables that hand this invitation to a program, as a launcher sets them.
    pub fn variables(&self) -> Vec<(&'static str, String)> {
        let Self {
            launcher,
            incarnation,
            credential,
            slot,
        } = self;
        let mut variables = vec![(INVITATION, format!("{launcher},{incarnation},{credential}"))];
        variables.extend(slot.map(|slot| (SLOT, slot.to_string())));
        variables
    }

    /// Hand this invitation to `program` in its environment. Nothing stays there of an
    /// invitation the launcher was handed itself.
    pub fn hand_to(&self, program: &mut Command) {
        program.env_remove(INVITATION).env_remove(SLOT);
        program.envs(self.variables());
    }

    /// Tell `program`, in its environment as `CLUMSY_GANG`, which gang of the job its run
    /// starts the members of. It is for a run that chooses where its members start: a host
    /// for each gang, say. A member is answered its gang and does not read the variable.
    pub(super) fn name_gang(program: &mut Command, gang: u32) {
        program.env(GANG, gang.to_string());
    }

    /// Arrive at the launcher: say the words of this invitation, be seated and take what the
    /// launcher answers. The connection stays open as this process's lifeline, which
    /// [`join`](super::join) reports over and which ends the process once its launcher is
    /// gone. A process is one member and arrives once: asked again, it is told the same.
    pub fn arrive(&self) -> io::Result<Bootstrap> {
        super::lifeline::arrive(self)
    }
}

/// Where a member of another gang than the hub finds the hub.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Counterpart {
    /// The incarnation of the hub gang.
    pub incarnation: u64,
    /// Where the hub's member in the same slot listens for the other gangs, as `host:port`.
    pub address: Box<str>,
}

/// One member's place in one gang incarnation: what a launcher answers the member's
/// [arrival](Invitation::arrive) with.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Bootstrap {
    pub gang: Identity,
    pub slot: u32,
    /// How many gangs the job has. They are numbered from 0, and gang 0 is the hub the
    /// others join.
    pub gangs: u32,
    /// The hub's member in this slot, for a member of every other gang.
    pub hub: Option<Counterpart>,
    /// Where the gang's meeting point listens, as `host:port`.
    pub rendezvous: Box<str>,
    /// How long the gang has to be complete, bound and told to go, counted from when this
    /// member joins.
    pub rendezvous_deadline: Duration,
    /// How long a wait inside a pass may last.
    pub pass_deadline: Duration,
    /// The directory of the lineage the job keeps what it resumes from in, as an absolute
    /// path, when it keeps one. Its [ledger](super::Ledger) has the record of this epoch.
    pub lineage: Option<Box<str>>,
    /// Settings every member of the job must hold alike.
    pub job: Entries,
    /// Settings of this member, published to the others and not compared.
    pub member: Entries,
    /// The [points](super::Attempt::point) this member holds at when it reaches them, by
    /// name. A member holds nowhere unless whoever launched its job asked for it.
    pub holds: Box<[Box<str>]>,
}

impl Bootstrap {
    pub(super) fn write(&self, out: &mut Writer) {
        let Self {
            gang,
            slot,
            gangs,
            hub,
            rendezvous,
            rendezvous_deadline,
            pass_deadline,
            lineage,
            job,
            member,
            holds,
        } = self;
        gang.write(out);
        out.u32(*slot);
        out.u32(*gangs);
        out.u8(u8::from(hub.is_some()));
        if let Some(Counterpart { incarnation, address }) = hub {
            out.u64(*incarnation);
            out.text(address);
        }
        out.text(rendezvous);
        out.u64(rendezvous_deadline.as_millis() as u64);
        out.u64(pass_deadline.as_millis() as u64);
        out.u8(u8::from(lineage.is_some()));
        if let Some(lineage) = lineage {
            out.text(lineage);
        }
        job.write(out);
        member.write(out);
        out.u32(holds.len() as u32);
        for point in holds {
            out.text(point);
        }
    }

    /// A bootstrap as [written](Self::write). One that names a slot or a gang its job has
    /// not, or a hub where its gang has none, is malformed.
    pub(super) fn read(from: &mut Reader<'_>) -> io::Result<Self> {
        let gang = Identity::read(from)?;
        let (slot, gangs) = (from.u32()?, from.u32()?);
        let hub = match from.u8()? {
            0 => None,
            _ => Some(Counterpart {
                incarnation: from.u64()?,
                address: from.text()?,
            }),
        };
        let rendezvous = from.text()?;
        let rendezvous_deadline = Duration::from_millis(from.u64()?);
        let pass_deadline = Duration::from_millis(from.u64()?);
        let lineage = match from.u8()? {
            0 => None,
            _ => Some(from.text()?),
        };
        let bootstrap = Self {
            gang,
            slot,
            gangs,
            hub,
            rendezvous,
            rendezvous_deadline,
            pass_deadline,
            lineage,
            job: Entries::read(from)?,
            member: Entries::read(from)?,
            holds: (0..from.u32()?).map(|_| from.text()).collect::<io::Result<_>>()?,
        };
        if bootstrap.slot >= bootstrap.gang.slots || bootstrap.gang.gang >= bootstrap.gangs {
            return Err(malformed("a bootstrap names a slot or a gang its job does not have"));
        }
        // Gang 0 is the hub, and every other gang is told where it listens.
        if (bootstrap.gang.gang == 0) == bootstrap.hub.is_some() {
            return Err(malformed("a bootstrap hands the hub a hub, or another gang none"));
        }
        Ok(bootstrap)
    }
}
