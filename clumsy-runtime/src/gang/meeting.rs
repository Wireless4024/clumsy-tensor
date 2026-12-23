//! The meeting point of one gang incarnation. It gathers and decides nothing: both of its
//! answers, the table and the word to go, are counts reaching the number of slots.

use super::{
    Entries,
    Fabric,
    Identity,
    Refusal,
    wire::{
        Reader,
        Writer,
        malformed,
        read_frame,
        write_frame,
    },
};
use std::{
    collections::HashMap,
    io,
    net::{
        Shutdown,
        SocketAddr,
        TcpListener,
        TcpStream,
    },
    sync::mpsc::{
        Receiver,
        RecvTimeoutError,
        Sender,
        channel,
    },
    thread,
    time::{
        Duration,
        Instant,
    },
};

/// What one member publishes to the others.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Seat {
    /// Where the member listens for the sessions of this incarnation, as `address:port`.
    pub session: Box<str>,
    /// Settings every member must hold alike. Each member compares them with its own.
    pub job: Entries,
    /// Settings of this member alone.
    pub member: Entries,
    /// Where a member of the hub gang listens for the members of the other gangs in its
    /// slot, as `host:port`. At slot 0 the other members of the hub gang call there too.
    pub cohort: Option<Box<str>>,
}

impl Seat {
    fn write(&self, out: &mut Writer) {
        out.text(&self.session);
        self.job.write(out);
        self.member.write(out);
        // No address is empty.
        out.text(self.cohort.as_deref().unwrap_or_default());
    }

    fn read(from: &mut Reader<'_>) -> io::Result<Self> {
        Ok(Self {
            session: from.text()?,
            job: Entries::read(from)?,
            member: Entries::read(from)?,
            cohort: Some(from.text()?).filter(|listens| !listens.is_empty()),
        })
    }
}

/// A member's arrival.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Hello {
    pub gang: Identity,
    pub slot: u32,
    pub seat: Seat,
}

/// Every member's seat, by slot.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Table(Box<[Seat]>);

impl Table {
    pub fn seats(&self) -> &[Seat] {
        &self.0
    }
}

pub(super) enum ToMeeting {
    Hello(Hello),
    Bound,
}

impl ToMeeting {
    pub fn frame(&self) -> Vec<u8> {
        let mut out = Writer::default();
        match self {
            Self::Hello(Hello { gang, slot, seat }) => {
                out.u8(0);
                gang.write(&mut out);
                out.u32(*slot);
                seat.write(&mut out);
            }
            Self::Bound => out.u8(1),
        }
        out.frame()
    }

    fn read(fields: &[u8]) -> io::Result<Self> {
        let mut from = Reader(fields);
        let said = match from.u8()? {
            0 => Self::Hello(Hello {
                gang: Identity::read(&mut from)?,
                slot: from.u32()?,
                seat: Seat::read(&mut from)?,
            }),
            1 => Self::Bound,
            _ => return Err(malformed("a member said something the meeting point does not know")),
        };
        from.end()?;
        Ok(said)
    }
}

pub(super) enum FromMeeting {
    Table(Table),
    Go,
    Refused(Box<str>),
}

impl FromMeeting {
    fn frame(&self) -> Vec<u8> {
        let mut out = Writer::default();
        match self {
            Self::Table(Table(seats)) => {
                out.u8(0);
                out.u32(seats.len() as u32);
                seats.iter().for_each(|seat| seat.write(&mut out));
            }
            Self::Go => out.u8(1),
            Self::Refused(reason) => {
                out.u8(2);
                out.text(reason);
            }
        }
        out.frame()
    }

    pub fn read(fields: &[u8]) -> io::Result<Self> {
        let mut from = Reader(fields);
        let said = match from.u8()? {
            0 => {
                let count = from.u32()?;
                let seats = (0..count).map(|_| Seat::read(&mut from));
                Self::Table(Table(seats.collect::<io::Result<_>>()?))
            }
            1 => Self::Go,
            2 => Self::Refused(from.text()?),
            _ => return Err(malformed("the meeting point said something a member does not know")),
        };
        from.end()?;
        Ok(said)
    }
}

/// The state of a meeting point, with no I/O in it.
pub struct MeetingPoint {
    gang: Identity,
    seats: Box<[Option<Seat>]>,
    bound: Box<[bool]>,
    /// The network a member has to listen inside, when the gang has one.
    fabric: Option<Fabric>,
}

impl MeetingPoint {
    pub fn new(gang: Identity) -> Self {
        let slots = gang.slots as usize;
        Self {
            gang,
            fabric: None,
            seats: vec![None; slots].into(),
            bound: vec![false; slots].into(),
        }
    }

    /// Seat only a member that listens inside `fabric`, for its sessions and for the other
    /// gangs alike: what it publishes is where every peer calls it.
    pub fn within(mut self, fabric: Fabric) -> Self {
        self.fabric = Some(fabric);
        self
    }

    /// Seat a member. The table is the answer once every slot is seated. A member of another
    /// job, gang or incarnation is refused, and so is a slot the gang does not have or that is
    /// taken, and a member that listens outside the [fabric](Self::within) of the gang.
    pub fn arrive(&mut self, hello: Hello) -> Result<Option<Table>, Refusal> {
        let Hello { gang, slot, seat } = hello;
        if let Some(field) = self.gang.differs(&gang) {
            return Err(Refusal(format!("the {field} is not that of {}", self.gang).into()));
        }
        let Some(place) = self.seats.get_mut(slot as usize) else {
            return Err(Refusal(
                format!("a gang of {} has no slot {slot}", self.gang.slots).into(),
            ));
        };
        if place.is_some() {
            return Err(Refusal(format!("slot {slot} is taken").into()));
        }
        if let Some(fabric) = self.fabric {
            for listens in [Some(&seat.session), seat.cohort.as_ref()].into_iter().flatten() {
                let inside = listens
                    .parse::<SocketAddr>()
                    .is_ok_and(|listens| fabric.contains(listens.ip()));
                if !inside {
                    return Err(Refusal(
                        format!("slot {slot} listens at {listens}, outside the fabric {fabric}").into(),
                    ));
                }
            }
        }
        *place = Some(seat);
        Ok(self.table())
    }

    /// Mark a seated member bound. The answer is whether every slot is, which is the word to
    /// go.
    pub fn bind(&mut self, slot: u32) -> Result<bool, Refusal> {
        let Some(bound) = self.bound.get_mut(slot as usize) else {
            return Err(Refusal(
                format!("a gang of {} has no slot {slot}", self.gang.slots).into(),
            ));
        };
        if self.seats.iter().any(Option::is_none) {
            return Err(Refusal(
                format!("slot {slot} is bound before the gang is complete").into(),
            ));
        }
        if std::mem::replace(bound, true) {
            return Err(Refusal(format!("slot {slot} is bound twice").into()));
        }
        Ok(self.bound.iter().all(|bound| *bound))
    }

    /// What every member published, once every slot is seated.
    pub fn table(&self) -> Option<Table> {
        self.seats.iter().cloned().collect::<Option<_>>().map(Table)
    }

    /// The slots that have not arrived.
    pub fn absent(&self) -> impl Iterator<Item = u32> + '_ {
        let absent = |(slot, seat): (usize, &Option<Seat>)| seat.is_none().then_some(slot as u32);
        self.seats.iter().enumerate().filter_map(absent)
    }

    /// The slots that are not bound.
    pub fn unbound(&self) -> impl Iterator<Item = u32> + '_ {
        let unbound = |(slot, bound): (usize, &bool)| (!bound).then_some(slot as u32);
        self.bound.iter().enumerate().filter_map(unbound)
    }
}

/// How often a host that does nothing else looks at its meeting point.
const TICK: Duration = Duration::from_millis(1);

/// What a caller said, by the order of its arrival. An error is its stream ending.
type Said = (usize, io::Result<ToMeeting>);

/// The meeting point of one gang on its listener. The thread that hosts it drives it a
/// [step](Self::step) at a time, between whatever else it watches, and each caller is read on
/// a plain thread of its own, so no event loop is needed. Dropping it turns every caller away.
pub(super) struct Meeting {
    listener: TcpListener,
    host: Host,
    events: Sender<Said>,
    inbox: Receiver<Said>,
    until: Instant,
}

impl Meeting {
    /// Seat only members that listen inside `fabric`.
    pub fn within(mut self, fabric: Fabric) -> Self {
        self.host.point.fabric = Some(fabric);
        self
    }

    /// The meeting point of `gang` on `listener`, which has `deadline` from now to see every
    /// member told to go.
    pub fn open(listener: TcpListener, gang: Identity, deadline: Duration) -> io::Result<Self> {
        listener.set_nonblocking(true)?;
        let (events, inbox) = channel();
        Ok(Self {
            listener,
            host: Host {
                point: MeetingPoint::new(gang),
                callers: HashMap::new(),
                seated: HashMap::new(),
            },
            events,
            inbox,
            until: Instant::now() + deadline,
        })
    }

    /// What every member published, once every one of them has arrived.
    pub fn table(&self) -> Option<Table> {
        self.host.point.table()
    }

    /// Admit who has come and take in what the callers said, waiting at most `wait` for the
    /// first of it. The answer is whether every member was told to go.
    ///
    /// An error ends the gathering: the gang is not complete and bound at the deadline, or a
    /// seated member left before the word to go. A caller that is not a member is turned away
    /// and the gathering goes on.
    pub fn step(&mut self, wait: Duration) -> io::Result<bool> {
        loop {
            match self.listener.accept() {
                Ok((caller, _)) => self.host.admit(caller, &self.events)?,
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => break,
                Err(error) => return Err(error),
            }
        }
        let mut said = match self.inbox.recv_timeout(wait) {
            Ok(said) => Some(said),
            Err(RecvTimeoutError::Timeout) => None,
            Err(RecvTimeoutError::Disconnected) => unreachable!("the meeting holds a sender"),
        };
        while let Some((caller, words)) = said {
            if self.host.hear(caller, words)? {
                return Ok(true);
            }
            said = self.inbox.try_recv().ok();
        }
        if Instant::now() >= self.until {
            return Err(self.host.late());
        }
        Ok(false)
    }
}

impl Drop for Meeting {
    fn drop(&mut self) {
        // Every reader thread ends with its stream.
        for caller in self.host.callers.values() {
            let _ = caller.shutdown(Shutdown::Both);
        }
    }
}

/// Host the meeting point of `gang` on `listener` until every member has been told to go.
///
/// It runs on the calling thread and on plain threads of its own, so it needs no event loop.
/// It fails when the gang is not complete and bound within `deadline`, or when a seated member
/// leaves before the word to go. A caller that is not a member is turned away and the
/// gathering goes on.
pub fn serve(listener: TcpListener, gang: Identity, deadline: Duration) -> io::Result<()> {
    let mut meeting = Meeting::open(listener, gang, deadline)?;
    while !meeting.step(TICK)? {}
    Ok(())
}

struct Host {
    point: MeetingPoint,
    /// The streams to answer on, by the order of arrival.
    callers: HashMap<usize, TcpStream>,
    /// The slot of each caller that is seated.
    seated: HashMap<usize, u32>,
}

impl Host {
    fn admit(&mut self, caller: TcpStream, events: &Sender<Said>) -> io::Result<()> {
        // An accepted stream may inherit the listener's mode.
        caller.set_nonblocking(false)?;
        caller.set_nodelay(true)?;
        let id = self.callers.len();
        let mut reader = caller.try_clone()?;
        self.callers.insert(id, caller);
        let events = events.clone();
        thread::Builder::new().name("clumsy-meeting".into()).spawn(move || {
            loop {
                let said = read_frame(&mut reader).and_then(|fields| ToMeeting::read(&fields));
                let ended = said.is_err();
                if events.send((id, said)).is_err() || ended {
                    return;
                }
            }
        })?;
        Ok(())
    }

    /// Take in what a caller said. The answer is whether every member was told to go.
    fn hear(&mut self, caller: usize, said: io::Result<ToMeeting>) -> io::Result<bool> {
        let seated = self.seated.get(&caller).copied();
        let answer = match (said, seated) {
            (Ok(ToMeeting::Hello(hello)), None) => {
                let slot = hello.slot;
                self.point.arrive(hello).map(|table| {
                    self.seated.insert(caller, slot);
                    table.map(FromMeeting::Table)
                })
            }
            (Ok(ToMeeting::Bound), Some(slot)) => self.point.bind(slot).map(|all| all.then_some(FromMeeting::Go)),
            (Ok(ToMeeting::Hello(_)), Some(slot)) => Err(Refusal(format!("slot {slot} said hello twice").into())),
            (Ok(ToMeeting::Bound), None) => Err(Refusal("a caller without a seat is bound".into())),
            (Err(error), Some(slot)) => {
                return Err(io::Error::new(
                    error.kind(),
                    format!("slot {slot} left the meeting point before the word to go: {error}"),
                ));
            }
            // A caller that never became a member.
            (Err(_), None) => {
                self.dismiss(caller);
                return Ok(false);
            }
        };
        match answer {
            Ok(None) => Ok(false),
            Ok(Some(word)) => {
                let go = matches!(word, FromMeeting::Go);
                let frame = word.frame();
                for seated in self.seated.keys() {
                    write_frame(&mut &self.callers[seated], &frame)?;
                }
                Ok(go)
            }
            Err(refusal) if seated.is_some() => Err(io::Error::other(refusal)),
            Err(refusal) => {
                let frame = FromMeeting::Refused(refusal.to_string().into()).frame();
                // The caller may be gone already. It is turned away either way.
                let _ = write_frame(&mut &self.callers[&caller], &frame);
                self.dismiss(caller);
                Ok(false)
            }
        }
    }

    fn dismiss(&mut self, caller: usize) {
        if let Some(stream) = self.callers.get(&caller) {
            let _ = stream.shutdown(Shutdown::Both);
        }
    }

    fn late(&self) -> io::Error {
        let slots = |slots: Vec<u32>| {
            let slots: Vec<String> = slots.iter().map(u32::to_string).collect();
            slots.join(", ")
        };
        let absent: Vec<u32> = self.point.absent().collect();
        let what = if absent.is_empty() {
            format!("not bound: slot {}", slots(self.point.unbound().collect()))
        } else {
            format!("not arrived: slot {}", slots(absent))
        };
        io::Error::new(
            io::ErrorKind::TimedOut,
            format!("the gang was not complete at the rendezvous deadline, {what}"),
        )
    }
}
