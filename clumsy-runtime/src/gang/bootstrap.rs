//! What a launcher hands one member, one environment variable per field.

use super::{
    Entries,
    Identity,
    refuse,
};
use std::{
    io,
    process::Command,
    time::Duration,
};

const JOB: &str = "CLUMSY_JOB";
const EPOCH: &str = "CLUMSY_JOB_EPOCH";
const GANG: &str = "CLUMSY_GANG";
const GANGS: &str = "CLUMSY_GANGS";
const INCARNATION: &str = "CLUMSY_GANG_INCARNATION";
const SLOT: &str = "CLUMSY_SLOT";
const SLOTS: &str = "CLUMSY_SLOTS";
const RENDEZVOUS: &str = "CLUMSY_RENDEZVOUS";
const CREDENTIAL: &str = "CLUMSY_CREDENTIAL";
const RENDEZVOUS_DEADLINE: &str = "CLUMSY_RENDEZVOUS_DEADLINE_MS";
const PASS_DEADLINE: &str = "CLUMSY_PASS_DEADLINE_MS";
const LIFELINE: &str = "CLUMSY_LIFELINE";
const LINEAGE: &str = "CLUMSY_LINEAGE";
const HUB: &str = "CLUMSY_HUB";
const HUB_INCARNATION: &str = "CLUMSY_HUB_INCARNATION";
const JOB_SETTINGS: &str = "CLUMSY_JOB_SETTINGS";
const MEMBER_SETTINGS: &str = "CLUMSY_MEMBER_SETTINGS";

const REQUIRED: [&str; 11] = [
    JOB,
    EPOCH,
    GANG,
    GANGS,
    INCARNATION,
    SLOT,
    SLOTS,
    RENDEZVOUS,
    CREDENTIAL,
    RENDEZVOUS_DEADLINE,
    PASS_DEADLINE,
];
const OPTIONAL: [&str; 6] = [LIFELINE, LINEAGE, HUB, HUB_INCARNATION, JOB_SETTINGS, MEMBER_SETTINGS];

/// Where a member of another gang than the hub finds the hub.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Counterpart {
    /// The incarnation of the hub gang.
    pub incarnation: u64,
    /// Where the hub's member in the same slot listens for the other gangs, as `host:port`.
    pub address: Box<str>,
}

/// One member's place in one gang incarnation.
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
    /// Where the supervisor listens for this member, when there is one.
    pub lifeline: Option<Box<str>>,
    /// The directory of the lineage the job keeps what it resumes from in, as an absolute
    /// path, when it keeps one. Its [ledger](super::Ledger) has the record of this epoch.
    pub lineage: Option<Box<str>>,
    /// Settings every member of the job must hold alike.
    pub job: Entries,
    /// Settings of this member, published to the others and not compared.
    pub member: Entries,
}

impl Bootstrap {
    /// What a launcher handed this process, or `None` when none did and the process is alone.
    pub fn from_env() -> io::Result<Option<Self>> {
        Self::read(|name| std::env::var(name).ok())
    }

    /// The bootstrap in the variables `variable` reads, or `None` when it reads none of them.
    /// A bootstrap that is there in part is refused: it is never taken for a process alone.
    pub fn read(variable: impl Fn(&str) -> Option<String>) -> io::Result<Option<Self>> {
        if REQUIRED.iter().chain(&OPTIONAL).all(|name| variable(name).is_none()) {
            return Ok(None);
        }
        let missing: Vec<&str> = REQUIRED.into_iter().filter(|name| variable(name).is_none()).collect();
        if !missing.is_empty() {
            return Err(refuse(format!(
                "the bootstrap is there in part: {} not set",
                missing.join(", ")
            )));
        }
        let text = |name: &str| variable(name).unwrap_or_default();
        fn number<T: std::str::FromStr>(name: &str, text: String) -> io::Result<T> {
            text.parse()
                .map_err(|_| refuse(format!("{name}=`{text}` is not a number it can hold")))
        }
        let settings =
            |name: &str| Entries::parse(&text(name)).map_err(|error| refuse(format!("{name} does not read: {error}")));
        let bootstrap = Self {
            gang: Identity {
                job: text(JOB).into(),
                epoch: number(EPOCH, text(EPOCH))?,
                gang: number(GANG, text(GANG))?,
                incarnation: number(INCARNATION, text(INCARNATION))?,
                slots: number(SLOTS, text(SLOTS))?,
                credential: text(CREDENTIAL).into(),
            },
            slot: number(SLOT, text(SLOT))?,
            gangs: number(GANGS, text(GANGS))?,
            hub: match (variable(HUB), variable(HUB_INCARNATION)) {
                (Some(address), Some(incarnation)) => Some(Counterpart {
                    incarnation: number(HUB_INCARNATION, incarnation)?,
                    address: address.into(),
                }),
                (None, None) => None,
                (hub, _) => {
                    let missing = if hub.is_some() { HUB_INCARNATION } else { HUB };
                    return Err(refuse(format!("the bootstrap is there in part: {missing} not set")));
                }
            },
            rendezvous: text(RENDEZVOUS).into(),
            rendezvous_deadline: Duration::from_millis(number(RENDEZVOUS_DEADLINE, text(RENDEZVOUS_DEADLINE))?),
            pass_deadline: Duration::from_millis(number(PASS_DEADLINE, text(PASS_DEADLINE))?),
            lifeline: variable(LIFELINE).map(Into::into),
            lineage: variable(LINEAGE).map(Into::into),
            job: settings(JOB_SETTINGS)?,
            member: settings(MEMBER_SETTINGS)?,
        };
        if bootstrap.slot >= bootstrap.gang.slots {
            return Err(refuse(format!(
                "{SLOT}={} is no slot of a gang of {SLOTS}={}",
                bootstrap.slot, bootstrap.gang.slots
            )));
        }
        let gang = bootstrap.gang.gang;
        if gang >= bootstrap.gangs {
            return Err(refuse(format!(
                "{GANG}={gang} is no gang of a job of {GANGS}={}",
                bootstrap.gangs
            )));
        }
        // Gang 0 is the hub, and every other gang is told where it listens.
        if (gang == 0) == bootstrap.hub.is_some() {
            let handed = if gang == 0 {
                "the hub itself is handed"
            } else {
                "is not handed"
            };
            return Err(refuse(format!("{GANG}={gang} {handed} {HUB}")));
        }
        Ok(Some(bootstrap))
    }

    /// The variables that hand this bootstrap to a member, as a launcher sets them.
    pub fn variables(&self) -> Vec<(&'static str, String)> {
        let Self {
            gang,
            slot,
            gangs,
            hub,
            rendezvous,
            rendezvous_deadline,
            pass_deadline,
            lifeline,
            lineage,
            job,
            member,
        } = self;
        let mut variables = vec![
            (JOB, gang.job.to_string()),
            (EPOCH, gang.epoch.to_string()),
            (GANG, gang.gang.to_string()),
            (INCARNATION, gang.incarnation.to_string()),
            (SLOT, slot.to_string()),
            (SLOTS, gang.slots.to_string()),
            (GANGS, gangs.to_string()),
            (RENDEZVOUS, rendezvous.to_string()),
            (CREDENTIAL, gang.credential.to_string()),
            (RENDEZVOUS_DEADLINE, rendezvous_deadline.as_millis().to_string()),
            (PASS_DEADLINE, pass_deadline.as_millis().to_string()),
            (JOB_SETTINGS, job.to_string()),
            (MEMBER_SETTINGS, member.to_string()),
        ];
        variables.extend(lifeline.iter().map(|lifeline| (LIFELINE, lifeline.to_string())));
        variables.extend(lineage.iter().map(|lineage| (LINEAGE, lineage.to_string())));
        if let Some(Counterpart { incarnation, address }) = hub {
            variables.extend([(HUB, address.to_string()), (HUB_INCARNATION, incarnation.to_string())]);
        }
        variables
    }

    /// Hand this bootstrap to `program` in its environment. Nothing stays there of a bootstrap
    /// the launcher was handed itself.
    pub fn hand_to(&self, program: &mut Command) {
        for name in REQUIRED.iter().chain(&OPTIONAL) {
            program.env_remove(name);
        }
        program.envs(self.variables());
    }
}
