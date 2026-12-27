//! The memory that two members on one host hand the chunks of a transfer over in: slots of a
//! file that both map, and how the two ends of a session come to share them.
//!
//! The end that receives makes the file and the end that sends maps it too. A slot is
//! written by the sender from the credit that lends it until the sender says it is filled,
//! and read by the receiver from then until the receiver lends it again. Nothing but that
//! order keeps a writer out of a slot that is read: the file is sealed in its length only.
//!
//! The two ends agree while their session opens, before it carries anything. An end whose
//! session joins one address offers the name of a socket that only its own network namespace
//! reaches; each end hands the descriptor of its file to the other's socket, maps what it was
//! handed and says whether that holds. Only two ends that both say yes share. Every other
//! pair carries its chunks as bytes, over what its [build](TransportChoice) chose, and no
//! transfer finds out part-way.
//!
//! Two ends that share their slots and each run on a card go one step further, when what
//! [lends](Lender) the memory of their cards lets them: each lends the other memory of its
//! card, a twin for every slot, and a chunk that leaves one card for the other can cross
//! there, through no host memory. Each end writes a pattern over the first and the last bytes of
//! every twin it borrowed and the lender reads it back, at every session, so a pair one of whose
//! cards does not reach those bytes of the other stays in the slots both ends map. What lies
//! between them in a twin is not checked.

use super::wire::{
    Reader,
    Writer,
    malformed,
    receive_frame,
    send_frame,
};
#[cfg(target_os = "linux")]
use crate::buf::ReadBuffers;
use crate::net::TcpStream;
use std::{
    any::Any,
    future::Future,
    io,
    pin::Pin,
    rc::Rc,
};

/// How many chunks one direction of a route holds between their source and where they land.
/// A receiver asks for at most that many ahead, so the next chunk is filled while one lands.
pub(super) const SLOTS: usize = 4;

/// Whether a route may hand its chunks over in memory. `clumsy.gang.route` selects it when
/// this crate is built.
#[clumsy_compute_macros::clumsy_config("clumsy.gang.route")]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) enum RouteChoice {
    /// The two ends of a session that joins one address share the slots of each direction,
    /// and a chunk crosses in them. Every other session carries its chunks as bytes.
    #[default]
    Shared,
    /// Every session carries its chunks as bytes.
    Staged,
}

/// What carries the chunks of a session whose two ends share no slots. `clumsy.gang.transport`
/// selects it when this crate is built, and the two ends of a session must have been built
/// with the same choice.
#[clumsy_compute_macros::clumsy_config("clumsy.gang.transport")]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) enum TransportChoice {
    /// The session's own stream, as frames.
    #[default]
    Tcp,
    /// A libfabric endpoint that the session opens for its chunks. A pair that cannot open
    /// one is refused: nothing falls back to the stream.
    Ofi,
}

/// Whether two ends that share their slots may also lend each other the memory of their
/// cards. `clumsy.gang.cards` selects it when this crate is built.
#[clumsy_compute_macros::clumsy_config("clumsy.gang.cards")]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) enum CardChoice {
    /// Two ends that share their slots and each run on a card lend each other memory of it,
    /// when their [lenders](Lender) can.
    #[default]
    Linked,
    /// Every chunk crosses in host memory.
    Apart,
}

/// What names lent memory to another process.
#[cfg(unix)]
pub type Descriptor = std::os::fd::OwnedFd;
/// What names lent memory to another process. This system has nothing that does.
#[cfg(not(unix))]
pub enum Descriptor {}

/// A wait on a card, which ends once the card has finished. One that is dropped earlier keeps
/// the memory it reads and writes until the card has.
pub type CardWait<'a, T> = Pin<Box<dyn Future<Output = io::Result<T>> + 'a>>;

/// What lends memory of the card a member runs on to the other end of a session on its
/// host, and borrows what that end lends. A program that runs on a card hands one in when it
/// [joins](super::join). The gang knows no card: it passes on what a lender gives it, keeps
/// the memory for as long as the route stands, and hands it back to the
/// [source](super::Source) and the [landing](super::Landing) of each transfer. A landing may
/// lend more of its card later, a [block](super::Block) for one transfer at a time, which
/// the sender borrows through its lender as one slot and keeps until the receiver says that
/// it let go.
///
/// An error of the kind [`Unsupported`](io::ErrorKind::Unsupported) from [`lend`](Self::lend)
/// or [`borrow`](Self::borrow) says that the two cards never lend each other memory, by what
/// they are or by their vendor's rules: the pair stays in its slots, and the operator is not
/// told. Any other error, and every error of a later step, says that they set out to and could
/// not, which the operator is told. A lender that cannot tell which of the two it met answers
/// with another kind. A block that [`borrow`](Self::borrow) gives an error for ends nothing:
/// what lands in it crosses in the slots and their twins, and the operator is told of an
/// error of any kind but that one, once for the process.
pub trait Lender {
    /// Memory on this member's card for `slots` slots of `slot_bytes`, slot after slot from
    /// its start: the memory, the descriptor that names it to another process, and the words
    /// the other end's [`borrow`](Self::borrow) needs beside the descriptor.
    fn lend(&self, slot_bytes: usize, slots: usize) -> io::Result<(Rc<dyn Any>, Descriptor, Box<str>)>;

    /// The memory another member [lent](Self::lend) with `words`, as this member's card
    /// reaches it. A card that cannot reach it, or may not by its vendor's rules, is an error
    /// that says why.
    fn borrow(&self, descriptor: Descriptor, words: &str, slot_bytes: usize, slots: usize) -> io::Result<Rc<dyn Any>>;

    /// Write `bytes` from byte `at` of memory this member [borrowed](Self::borrow) on, the way
    /// a chunk crosses: out of memory of its own card. The bytes lie within one slot.
    fn write<'a>(&'a self, borrowed: &'a Rc<dyn Any>, at: usize, bytes: Box<[u8]>) -> CardWait<'a, ()>;

    /// The `bytes` bytes from byte `at` of memory this member [lent](Self::lend) on, which lie
    /// within one slot.
    fn read<'a>(&'a self, lent: &'a Rc<dyn Any>, at: usize, bytes: usize) -> CardWait<'a, Box<[u8]>>;
}

/// Say what carries the chunks of this end of `session`, and take what the other end says.
/// Both ends call it once they have [agreed](agree) on their slots.
pub(super) async fn carried(session: &TcpStream, ours: TransportChoice) -> io::Result<TransportChoice> {
    let mut said = Writer::default();
    said.u8(ours as u8);
    send_frame(session, said.frame()).await?;
    let fields = receive_frame(session).await?;
    let mut heard = Reader(&fields);
    let theirs = heard.u8()?;
    heard.end()?;
    [TransportChoice::Tcp, TransportChoice::Ofi]
        .into_iter()
        .find(|choice| *choice as u8 == theirs)
        .ok_or_else(|| malformed("a session names something else than a stream or a fabric for its chunks"))
}

/// What the two ends of a session agreed their chunks cross in.
pub(super) enum Agreed {
    /// Memory both ends map: the slots this end made, which it receives in, and the slots
    /// the other end made, which it sends in.
    #[cfg(target_os = "linux")]
    Shared {
        inward: ReadBuffers,
        outward: ReadBuffers,
        cards: Cards,
    },
    /// Bytes, over what the build chose for them, and why. `failed` when this end set out to
    /// share and could not: the pair is slower than its place allows, which its operator is
    /// told.
    Staged { why: Box<str>, failed: bool },
}

/// Whether two ends that share their slots also lend each other memory of their cards.
pub(super) enum Cards {
    /// Memory of this end's card, which the other end sends into, and memory of the other
    /// end's card, which this end sends into. Each holds a twin for every slot of its
    /// direction, and is what the [lender](Lender) of this end gave for it. `doors` hands the
    /// other end what this end lends later, and takes what that end does.
    #[cfg(target_os = "linux")]
    Linked {
        inward: Rc<dyn Any>,
        outward: Rc<dyn Any>,
        doors: Doors,
    },
    /// Every chunk crosses in the slots both ends map, and why. `failed` when this end set
    /// out to lend and borrow and could not, which its operator is told.
    Apart { why: Box<str>, failed: bool },
}

#[cfg(target_os = "linux")]
pub(super) use linux::Doors;

/// What hands a descriptor to the other end of a session. This system has nothing that does.
#[cfg(not(target_os = "linux"))]
pub(super) enum Doors {}

#[cfg(not(target_os = "linux"))]
impl Doors {
    pub fn hand(&self, _: &Descriptor) -> io::Result<()> {
        match *self {}
    }

    pub fn take(&self) -> io::Result<Descriptor> {
        match *self {}
    }
}

/// One word of the agreement: yes, with what the other end needs for its next step, or no
/// and why.
type Word = Result<Box<str>, Box<str>>;

/// Say `ours` and take what the other end says at the same step. Both ends say theirs
/// first, and a word is far smaller than what a session holds unread.
async fn exchange(session: &TcpStream, ours: &Word) -> io::Result<Word> {
    let mut said = Writer::default();
    let (yes, with) = match ours {
        Ok(with) => (1, with),
        Err(why) => (0, why),
    };
    said.u8(yes);
    said.text(with);
    send_frame(session, said.frame()).await?;
    let fields = receive_frame(session).await?;
    let mut heard = Reader(&fields);
    let yes = heard.u8()?;
    let with = heard.text()?;
    heard.end()?;
    match yes {
        1 => Ok(Ok(with)),
        0 => Ok(Err(with)),
        _ => Err(malformed("a word of a session's agreement is neither yes nor no")),
    }
}

/// Agree with the other end of `session` on what the chunks of its route cross in. Both
/// ends call it once the session has shown whose it is and before it carries anything else.
#[cfg(not(target_os = "linux"))]
pub(super) async fn agree(
    session: &TcpStream,
    _: RouteChoice,
    _: CardChoice,
    _: Option<&dyn Lender>,
) -> io::Result<Agreed> {
    let why: Box<str> = "this system hands no memory from one process to another".into();
    // Consume the peer's word, but our refusal alone settles the route.
    let _peer_offer = exchange(session, &Err(why.clone())).await?;
    Ok(Agreed::Staged { why, failed: false })
}

/// Agree with the other end of `session` on what the chunks of its route cross in. Both
/// ends call it once the session has shown whose it is and before it carries anything else.
///
/// Each step is one word from each end, so both know after it whether the next one comes.
/// Two ends that share their slots then settle whether their [cards](Cards) lend each other
/// memory, as far as `cards` lets this end and with what `lender` lends.
#[cfg(target_os = "linux")]
pub(super) async fn agree(
    session: &TcpStream,
    choice: RouteChoice,
    cards: CardChoice,
    lender: Option<&dyn Lender>,
) -> io::Result<Agreed> {
    let staged = |why: Box<str>, failed| Ok(Agreed::Staged { why, failed });
    let theirs = |why: &str| -> Box<str> { format!("the other end shares none: {why}").into() };

    // What this end lends, and where it takes what the other end lends. One address is one
    // host and one network namespace, which is as far as the name of a door reaches. A
    // pair that a cable or two namespaces join has two, and its bytes stay on its link.
    let own: Result<linux::Own, (Box<str>, bool)> = match choice {
        RouteChoice::Staged => Err(("this build hands no chunk over in memory".into(), false)),
        RouteChoice::Shared if session.local_addr()?.ip() != session.peer_addr()?.ip() => {
            Err(("the session joins two addresses".into(), false))
        }
        RouteChoice::Shared => {
            linux::Own::make().map_err(|error| (format!("it has no slots to lend: {error}").into(), true))
        }
    };
    let offer: Word = match &own {
        Ok(own) => Ok(own.name.clone()),
        Err((why, _)) => Err(why.clone()),
    };
    let (own, door) = match (own, exchange(session, &offer).await?) {
        (Err((why, failed)), _) => return staged(why, failed),
        (Ok(_), Err(why)) => return staged(theirs(&why), false),
        (Ok(own), Ok(door)) => (own, door),
    };

    // Each end hands its file to the other's door, and says so: nothing waits at a door.
    let handed = own.hand(&door);
    let said: Word = match &handed {
        Ok(_) => Ok(Box::default()),
        Err(error) => Err(format!("it could not hand its slots over: {error}").into()),
    };
    let heard = exchange(session, &said).await?;
    match (said, heard) {
        (Err(why), _) => return staged(why, true),
        (Ok(_), Err(why)) => return staged(theirs(&why), false),
        (Ok(_), Ok(_)) => {}
    }

    // Each end maps what it was handed, and says whether that is the slots of a route.
    let taken = own.take();
    let said: Word = match &taken {
        Ok(_) => Ok(Box::default()),
        Err(error) => Err(format!("it could not take the other end's slots: {error}").into()),
    };
    let heard = exchange(session, &said).await?;
    let (outward, here) = match (taken, said, heard) {
        (Ok(taken), _, Ok(_)) => taken,
        (_, Err(why), _) => return staged(why, true),
        (_, Ok(_), Err(why)) => return staged(theirs(&why), false),
        (Err(error), Ok(_), Ok(_)) => return Err(error),
    };
    // Both ends said that they handed their slots over, so this end's connection stands.
    let there = handed?;
    let cards = linux::link(session, cards, lender, linux::Doors { there, here }).await?;
    Ok(Agreed::Shared {
        inward: own.slots,
        outward,
        cards,
    })
}

#[cfg(all(test, target_os = "linux"))]
pub(super) use linux::plain;

#[cfg(test)]
mod built {
    use super::{
        CardChoice,
        RouteChoice,
        TransportChoice,
    };

    /// Check that the build chose `built` for the setting `name`, whose source default is
    /// `default`.
    fn chosen(name: &str, built: String, default: &str) {
        let set = std::env::var("CLUMSY_CONFIG_SET").unwrap_or_default();
        let asked = (set.split(',').filter_map(|setting| setting.trim().split_once('=')))
            .find(|(key, _)| key.trim() == name)
            .map(|(_, choice)| choice.trim().trim_matches(['"', '\'']).to_owned());
        // The test reads the environment it runs in, which is the one its crate was built in
        // when Cargo runs it. A choice of null is no choice.
        match asked.as_deref().filter(|asked| *asked != "null") {
            Some(asked) => assert_eq!(built, asked, "CLUMSY_CONFIG_SET must rebuild what {name} chose"),
            // A file may choose as well. Without one the source says.
            None if std::env::var_os("CLUMSY_CONFIG").is_none() => assert_eq!(built, default),
            None => {}
        }
    }

    #[test]
    fn the_build_says_whether_a_route_may_share() {
        chosen("clumsy.gang.route", format!("{:?}", RouteChoice::default()), "Shared");
    }

    #[test]
    fn the_build_says_how_long_a_chunk_in_card_memory_may_be() {
        chosen(
            "clumsy.gang.card.chunk_bytes",
            crate::gang::route::CARD_CHUNK.to_string(),
            "33554432",
        );
    }

    #[test]
    fn the_build_says_whether_cards_may_lend_each_other_memory() {
        chosen("clumsy.gang.cards", format!("{:?}", CardChoice::default()), "Linked");
    }

    #[test]
    fn the_build_says_what_carries_the_chunks_of_a_pair_that_shares_none() {
        chosen(
            "clumsy.gang.transport",
            format!("{:?}", TransportChoice::default()),
            "Tcp",
        );
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use super::{
        super::{
            route::{
                CARD_CHUNK,
                CHUNK,
            },
            wire::malformed,
        },
        CardChoice,
        Cards,
        Lender,
        SLOTS,
        Word,
        exchange,
    };
    use crate::{
        buf::ReadBuffers,
        net::TcpStream,
    };
    use std::{
        any::Any,
        fs::File,
        hash::{
            BuildHasher,
            Hasher,
            RandomState,
        },
        io,
        os::{
            fd::{
                AsFd,
                AsRawFd,
                FromRawFd,
            },
            linux::net::SocketAddrExt,
            unix::net::{
                SocketAddr,
                UnixListener,
                UnixStream,
            },
        },
        rc::Rc,
    };

    /// What one end of a session lends the other: the slots it receives in, and the door it
    /// takes the other end's slots at.
    pub struct Own {
        file: File,
        pub slots: ReadBuffers,
        door: UnixListener,
        /// The name of the door, which only this end's network namespace reaches and which
        /// is told to the other end alone.
        pub name: Box<str>,
    }

    /// A word that nothing else on the host comes up with.
    fn word() -> u64 {
        RandomState::new().build_hasher().finish()
    }

    /// A door that takes what one end hands over, under a name that nothing else on the host
    /// has. Nothing waits at it: an end takes what was handed there once it is told that it
    /// was.
    fn door() -> io::Result<(UnixListener, Box<str>)> {
        let name: Box<str> = format!("clumsy-gang-slots-{:016x}{:016x}", word(), word()).into();
        let door = UnixListener::bind_addr(&SocketAddr::from_abstract_name(&*name)?)?;
        door.set_nonblocking(true)?;
        Ok((door, name))
    }

    impl Own {
        pub fn make() -> io::Result<Self> {
            let file = make(CHUNK, SLOTS)?;
            // SAFETY: the other end writes these slots as the route orders, which is what
            // its end of the session is held to.
            let slots = unsafe { slots(&file, CHUNK, SLOTS)? };
            let (door, name) = door()?;
            Ok(Self {
                file,
                slots,
                door,
                name,
            })
        }

        /// Hand the file of this end's slots to the door the other end named. The connection
        /// is kept until the agreement ends, so that what it carries is there to take, and
        /// for as long as the route stands by a pair whose cards [link](Doors).
        pub fn hand(&self, door: &str) -> io::Result<UnixStream> {
            let there = UnixStream::connect_addr(&SocketAddr::from_abstract_name(door)?)?;
            hand(&there, &self.file)?;
            Ok(there)
        }

        /// The slots the other end handed to this end's door, which it has said it did, and
        /// the connection it handed them over, which carries what it hands over next.
        pub fn take(&self) -> io::Result<(ReadBuffers, UnixStream)> {
            let (here, _) = self.door.accept()?;
            // SAFETY: the other end writes and reads these slots as the route orders.
            let slots = unsafe { slots(&taken(&here)?, CHUNK, SLOTS)? };
            Ok((slots, here))
        }
    }

    /// The length of a stretch of a twin that the two ends check. A check of every byte costs
    /// what the host takes to make, upload, download and compare all that a pair lends: two
    /// members on one RTX 4080 linked in 0.27 s with 128 MiB lent by each and in 2.1 s with
    /// 1 GiB, of which lending and borrowing were under half a millisecond. With these
    /// stretches the same two linked in 7 to 9 ms with either.
    const SAMPLE: usize = 4096;
    const _: () = assert!(CARD_CHUNK >= 2 * SAMPLE);

    /// Where the stretches of [`SAMPLE`] bytes that the two ends check begin in what an end
    /// lent: the first and the last of every twin. A card that maps what it borrowed short, or
    /// from another start, misses one of them. What lies between them is not read.
    fn samples() -> impl Iterator<Item = usize> {
        (0..SLOTS).flat_map(|twin| [twin * CARD_CHUNK, (twin + 1) * CARD_CHUNK - SAMPLE])
    }

    /// The two connections a pair handed its slots over, one from each end to the door of the
    /// other, which carry every descriptor the pair hands over after that. Nothing waits at
    /// one: an end takes a descriptor once the session has told it that one was handed.
    pub struct Doors {
        /// Reaches the other end's door.
        pub(super) there: UnixStream,
        /// What reached this end's door.
        pub(super) here: UnixStream,
    }

    impl Doors {
        /// Hand `descriptor` to the other end, which is told of it on the session after.
        pub fn hand(&self, descriptor: &super::Descriptor) -> io::Result<()> {
            hand(&self.there, descriptor)
        }

        /// The next descriptor the other end handed over, which it has said it did.
        pub fn take(&self) -> io::Result<super::Descriptor> {
            taken(&self.here).map(Into::into)
        }
    }

    /// The bytes an end writes over the [`samples`] of what it borrowed when the other end
    /// said `seed`, one after the other, and that end looks for in what it lent.
    fn pattern(seed: u64, bytes: usize) -> Box<[u8]> {
        let mut pattern = vec![0; bytes].into_boxed_slice();
        let mut word = seed;
        for part in pattern.chunks_mut(8) {
            // A step of SplitMix64: no two parts of a slab repeat, whatever the seed.
            word = word.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut mixed = word;
            mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            mixed ^= mixed >> 31;
            part.copy_from_slice(&mixed.to_le_bytes()[..part.len()]);
        }
        pattern
    }

    /// Settle with the other end of `session`, which shares its slots with this end, whether
    /// their cards lend each other memory. `doors` are the connections the two ends handed
    /// their slots over, which a pair that links keeps.
    ///
    /// Each step is one word from each end, as in [`agree`](super::agree). An end lends
    /// memory of its card and hands the descriptor over; it borrows what the other end lent
    /// and writes that end's pattern over the [`samples`] of it; and it reads its own pattern
    /// out of those of what it lent. A pair one of whose ends says no at any step stays apart.
    pub async fn link(
        session: &TcpStream,
        choice: CardChoice,
        lender: Option<&dyn Lender>,
        doors: Doors,
    ) -> io::Result<Cards> {
        let apart = |why: Box<str>, failed| Ok(Cards::Apart { why, failed });
        let theirs = |why: &str| -> Box<str> { format!("the other end says: {why}").into() };
        // A lender that says its card never could has not failed.
        let never = |error: &io::Error| error.kind() == io::ErrorKind::Unsupported;
        let (bytes, seed) = (2 * SLOTS * SAMPLE, word());

        let lent: Result<(&dyn Lender, Rc<dyn Any>, Box<str>), (Box<str>, bool)> =
            match (choice, lender) {
                (CardChoice::Apart, _) => Err(("this build lends no memory of a card".into(), false)),
                (CardChoice::Linked, None) => Err(("it was handed nothing that lends memory of a card".into(), false)),
                (CardChoice::Linked, Some(lender)) => match lender.lend(CARD_CHUNK, SLOTS) {
                    Ok((memory, descriptor, words)) => (doors.hand(&descriptor))
                        .map(|()| (lender, memory, words))
                        .map_err(|error| {
                            (
                                format!("it could not hand the memory of its card over: {error}").into(),
                                true,
                            )
                        }),
                    Err(error) => Err((format!("its card lends no memory: {error}").into(), !never(&error))),
                },
            };
        let offer: Word = match &lent {
            Ok((_, _, words)) => Ok(format!("{seed:016x} {words}").into()),
            Err((why, _)) => Err(why.clone()),
        };
        let (lender, inward, offered) = match (lent, exchange(session, &offer).await?) {
            (Err((why, failed)), _) => return apart(why, failed),
            (Ok(_), Err(why)) => return apart(theirs(&why), false),
            (Ok((lender, inward, _)), Ok(offered)) => (lender, inward, offered),
        };
        let offered =
            (offered.split_once(' ')).and_then(|(seed, words)| Some((u64::from_str_radix(seed, 16).ok()?, words)));
        let Some((their_seed, words)) = offered else {
            return Err(malformed("an end lends memory of its card and names no pattern for it"));
        };

        // What this end says of the step it could not take, and whether it failed there.
        let borrowed = async {
            let descriptor =
                (doors.take()).map_err(|error| (format!("it was not handed the memory: {error}"), true))?;
            let outward = (lender.borrow(descriptor, words, CARD_CHUNK, SLOTS)).map_err(|error| {
                let why = format!("its card does not reach the memory lent to it: {error}");
                (why, !never(&error))
            })?;
            // A card that reaches the memory and cannot write it has failed, whatever it says.
            for (at, sample) in samples().zip(pattern(their_seed, bytes).chunks(SAMPLE)) {
                let written = lender.write(&outward, at, sample.into()).await;
                written.map_err(|error| (format!("its card could not write the memory lent to it: {error}"), true))?;
            }
            Ok::<_, (String, bool)>(outward)
        };
        let borrowed = borrowed.await;
        let said: Word = match &borrowed {
            Ok(_) => Ok(Box::default()),
            Err((why, _)) => Err(why.as_str().into()),
        };
        let heard = exchange(session, &said).await?;
        let outward = match (borrowed, heard) {
            (Err((why, failed)), _) => return apart(why.into(), failed),
            (Ok(_), Err(why)) => return apart(theirs(&why), false),
            (Ok(outward), Ok(_)) => outward,
        };

        // The other end has said that its card finished writing, so what it wrote is here.
        let read = async {
            let mut read = Vec::with_capacity(bytes);
            for at in samples() {
                read.extend_from_slice(&lender.read(&inward, at, SAMPLE).await?);
            }
            io::Result::Ok(read)
        };
        let said: Word = match read.await {
            Ok(read) if *read == *pattern(seed, bytes) => Ok(Box::default()),
            Ok(_) => Err("what was written into the memory its card lent is not what arrived".into()),
            Err(error) => Err(format!("it could not read the memory of its card: {error}").into()),
        };
        let heard = exchange(session, &said).await?;
        match (said, heard) {
            (Err(why), _) => apart(why, true),
            (Ok(_), Err(why)) => apart(theirs(&why), false),
            (Ok(_), Ok(_)) => Ok(Cards::Linked { inward, outward, doors }),
        }
    }

    /// The seals of a file of slots: its length stays what it is, so no access to a mapping of it
    /// is past its end, and the seals stay what they are.
    const SEALS: libc::c_int = libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_SEAL;

    /// A new file of `slots` slots of `slot_bytes`, which no path names and which lives as long
    /// as a descriptor or a mapping of it does.
    fn make(slot_bytes: usize, slots: usize) -> io::Result<File> {
        let flags = libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING;
        // SAFETY: the name is a C string. The call makes a descriptor or fails.
        let made = unsafe { libc::memfd_create(c"clumsy-gang-slots".as_ptr(), flags) };
        if made < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `made` is a new descriptor that nothing else owns.
        let file = unsafe { File::from_raw_fd(made) };
        file.set_len((slot_bytes * slots) as u64)?;
        // SAFETY: the descriptor is open, and the seals are flags.
        if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_ADD_SEALS, SEALS) } < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(file)
    }

    /// The slots of `file`, once it is seen to be what [`make`] makes for `slots` slots of
    /// `slot_bytes`: that long and sealed in its length. A file a peer hands over is checked
    /// before a byte of it is mapped.
    ///
    /// # Safety
    /// The other end of the session keeps to the order of the route: it writes a slot only while
    /// it is lent to it, and reads one only once it is said to be filled.
    unsafe fn slots(file: &File, slot_bytes: usize, slots: usize) -> io::Result<ReadBuffers> {
        let wrong = |what: &str| io::Error::new(io::ErrorKind::InvalidData, format!("a file of slots {what}"));
        if file.metadata()?.len() != (slot_bytes * slots) as u64 {
            return Err(wrong("has another length than its slots"));
        }
        // SAFETY: the descriptor is open, and the call only reads its seals.
        let seals = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) };
        if seals < 0 {
            return Err(io::Error::last_os_error());
        }
        if seals & SEALS != SEALS {
            return Err(wrong("is not sealed in its length"));
        }
        // SAFETY: the file keeps its length, and the caller answers for the other end.
        unsafe { ReadBuffers::mapped(file, slot_bytes, slots) }
    }

    /// Room for the control message of one descriptor, aligned as its header is.
    #[repr(C, align(8))]
    struct Control([u8; 32]);

    impl Control {
        /// The room, and how much of it a message of one descriptor takes with its padding.
        fn new() -> (Self, usize) {
            // SAFETY: the length of a control message that carries one descriptor is a constant.
            let space = unsafe { libc::CMSG_SPACE(size_of::<libc::c_int>() as u32) } as usize;
            let control = Self([0; 32]);
            assert!(space <= control.0.len() && align_of::<libc::cmsghdr>() <= align_of::<Self>());
            (control, space)
        }
    }

    /// Hand `descriptor` to the other end of `socket`, beside one byte.
    fn hand(socket: &UnixStream, descriptor: impl AsFd) -> io::Result<()> {
        let mut byte = [1u8];
        let mut part = libc::iovec {
            iov_base: byte.as_mut_ptr().cast(),
            iov_len: 1,
        };
        let (mut control, space) = Control::new();
        // SAFETY: an all-zero message header is valid, and every pointer set below outlives the call.
        let mut message: libc::msghdr = unsafe { std::mem::zeroed() };
        message.msg_iov = &mut part;
        message.msg_iovlen = 1;
        message.msg_control = control.0.as_mut_ptr().cast();
        message.msg_controllen = space as _;
        // SAFETY: the control buffer is aligned for its header and holds one header and one
        // descriptor, as its length says.
        unsafe {
            let header = libc::CMSG_FIRSTHDR(&message);
            (*header).cmsg_level = libc::SOL_SOCKET;
            (*header).cmsg_type = libc::SCM_RIGHTS;
            (*header).cmsg_len = libc::CMSG_LEN(size_of::<libc::c_int>() as u32) as _;
            libc::CMSG_DATA(header)
                .cast::<libc::c_int>()
                .write_unaligned(descriptor.as_fd().as_raw_fd());
            if libc::sendmsg(socket.as_raw_fd(), &message, libc::MSG_NOSIGNAL) != 1 {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(())
    }

    /// Take the descriptor the other end of `socket` handed over. Nothing waits here: the other
    /// end says on the session that it has handed it, and only then is it taken.
    fn taken(socket: &UnixStream) -> io::Result<File> {
        let mut byte = [0u8];
        let mut part = libc::iovec {
            iov_base: byte.as_mut_ptr().cast(),
            iov_len: 1,
        };
        let (mut control, _) = Control::new();
        // SAFETY: as in `hand`.
        let mut message: libc::msghdr = unsafe { std::mem::zeroed() };
        message.msg_iov = &mut part;
        message.msg_iovlen = 1;
        message.msg_control = control.0.as_mut_ptr().cast();
        // The room is for one descriptor and no padding, so a second one that was sent beside
        // it is installed nowhere.
        // SAFETY: the length of a control message that carries one descriptor is a constant.
        message.msg_controllen = unsafe { libc::CMSG_LEN(size_of::<libc::c_int>() as u32) } as _;
        let flags = libc::MSG_DONTWAIT | libc::MSG_CMSG_CLOEXEC;
        // SAFETY: the buffers are as long as the header says and the control buffer is aligned
        // for its header, and a descriptor that came is owned by the file made of it alone.
        unsafe {
            match libc::recvmsg(socket.as_raw_fd(), &mut message, flags) {
                1 => {}
                0 => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "the other end closed and handed nothing over",
                    ));
                }
                _ => return Err(io::Error::last_os_error()),
            }
            let header = libc::CMSG_FIRSTHDR(&message);
            if header.is_null() || (*header).cmsg_level != libc::SOL_SOCKET || (*header).cmsg_type != libc::SCM_RIGHTS {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "no descriptor was handed over",
                ));
            }
            Ok(File::from_raw_fd(
                libc::CMSG_DATA(header).cast::<libc::c_int>().read_unaligned(),
            ))
        }
    }

    /// A lender for tests: host memory both ends map stands in for the memory of a card, so
    /// an agreement and a route run as they do between two cards on a machine with none.
    #[cfg(test)]
    pub mod plain {
        use super::{
            super::{
                CardWait,
                Descriptor,
                Lender,
            },
            make,
            slots,
        };
        use crate::buf::{
            ReadBuffer,
            ReadBuffers,
        };
        use std::{
            any::Any,
            fs::File,
            io,
            rc::Rc,
        };

        #[derive(Default)]
        pub struct Plain {
            /// The error this lender's card reaches no memory another lent with, when it
            /// reaches none.
            pub refuses: Option<(io::ErrorKind, &'static str)>,
            /// The kind of error this lender's card lends no memory with, when it lends none.
            pub lends_none: Option<io::ErrorKind>,
            /// The kind of error this lender's card writes no memory it borrowed with, when it
            /// writes none.
            pub writes_none: Option<io::ErrorKind>,
            /// The byte of what this lender borrowed that arrives changed, when one does.
            pub garbles: Option<usize>,
        }

        /// Every slot of what a [`Plain`] lent or borrowed, in the order of their numbers.
        pub fn whole(memory: &ReadBuffers) -> io::Result<Vec<ReadBuffer>> {
            let slots = (0..memory.slots()).map(|_| memory.acquire(memory.slot_bytes()));
            let mut slots = slots.collect::<io::Result<Vec<_>>>()?;
            slots.sort_by_key(|slot| memory.number(slot));
            Ok(slots)
        }

        fn mine(memory: &Rc<dyn Any>) -> &ReadBuffers {
            memory.downcast_ref().expect("memory of this lender")
        }

        impl Lender for Plain {
            fn lend(&self, slot_bytes: usize, count: usize) -> io::Result<(Rc<dyn Any>, Descriptor, Box<str>)> {
                if let Some(kind) = self.lends_none {
                    return Err(io::Error::new(kind, "no memory to lend"));
                }
                let file = make(slot_bytes, count)?;
                // SAFETY: a test is both ends, and writes a twin only as the route orders.
                let memory = unsafe { slots(&file, slot_bytes, count)? };
                Ok((Rc::new(memory), file.into(), "plain".into()))
            }

            fn borrow(
                &self,
                descriptor: Descriptor,
                words: &str,
                slot_bytes: usize,
                count: usize,
            ) -> io::Result<Rc<dyn Any>> {
                assert_eq!(words, "plain");
                if let Some((kind, why)) = self.refuses {
                    return Err(io::Error::new(kind, why));
                }
                // SAFETY: as in `lend`.
                Ok(Rc::new(unsafe { slots(&File::from(descriptor), slot_bytes, count)? }))
            }

            fn write<'a>(&'a self, borrowed: &'a Rc<dyn Any>, at: usize, mut bytes: Box<[u8]>) -> CardWait<'a, ()> {
                Box::pin(async move {
                    if let Some(kind) = self.writes_none {
                        return Err(io::Error::new(kind, "nothing is written"));
                    }
                    let memory = mine(borrowed);
                    if let Some(changed) = self.garbles.and_then(|byte| bytes.get_mut(byte.checked_sub(at)?)) {
                        *changed ^= 1;
                    }
                    let (slot, at) = (at / memory.slot_bytes(), at % memory.slot_bytes());
                    whole(memory)?[slot].as_bytes_mut()[at..at + bytes.len()].copy_from_slice(&bytes);
                    Ok(())
                })
            }

            fn read<'a>(&'a self, lent: &'a Rc<dyn Any>, at: usize, bytes: usize) -> CardWait<'a, Box<[u8]>> {
                Box::pin(async move {
                    let memory = mine(lent);
                    let (slot, at) = (at / memory.slot_bytes(), at % memory.slot_bytes());
                    Ok(whole(memory)?[slot].as_bytes()[at..at + bytes].into())
                })
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::{
            super::{
                Agreed,
                RouteChoice,
                agree,
                exchange,
            },
            plain::{
                Plain,
                whole,
            },
            *,
        };
        use crate::net::{
            TcpListener,
            TcpStream,
        };
        use futures_util::future::try_join;

        /// The two ends of a session, the second of which was called at `address`.
        async fn session(address: &str) -> io::Result<(TcpStream, TcpStream)> {
            let listener = TcpListener::bind((address, 0)).await?;
            let called = listener.local_addr()?;
            let (caller, (answerer, _)) = try_join(TcpStream::connect(called), listener.accept()).await?;
            Ok((caller, answerer))
        }

        fn staged(agreed: Agreed) -> (Box<str>, bool) {
            match agreed {
                Agreed::Staged { why, failed } => (why, failed),
                Agreed::Shared { .. } => panic!("the ends share"),
            }
        }

        /// A slot of `ours` reads what was written to the slot of that number of `theirs`.
        fn seen(ours: &ReadBuffers, theirs: &ReadBuffers, mark: u8) -> io::Result<()> {
            let mut written = ours.acquire(CHUNK)?;
            let number = ours.number(&written);
            written.as_bytes_mut()[..2].copy_from_slice(&[mark, mark]);
            let read: Vec<_> = (0..SLOTS).map(|_| theirs.acquire(CHUNK)).collect::<io::Result<_>>()?;
            let read = read.iter().find(|slot| theirs.number(slot) == number).unwrap();
            assert_eq!(read.as_bytes()[..3], [mark, mark, 0]);
            Ok(())
        }

        #[test]
        fn two_ends_on_one_address_share_the_slots_of_each_direction() -> io::Result<()> {
            crate::block_on(async {
                let (caller, answerer) = session("127.0.0.1").await?;
                let agreed = try_join(
                    agree(&caller, RouteChoice::Shared, CardChoice::Linked, None),
                    agree(&answerer, RouteChoice::Shared, CardChoice::Linked, None),
                );
                let (
                    Agreed::Shared { inward, outward, cards },
                    Agreed::Shared {
                        inward: at,
                        outward: to,
                        ..
                    },
                ) = agreed.await?
                else {
                    panic!("two ends on one address share");
                };
                // What one end sends in is what the other receives in, each way.
                seen(&outward, &at, 4)?;
                seen(&to, &inward, 6)?;
                assert!(!outward.shares_memory(&inward));
                // Neither runs on a card, which is nothing an operator is told.
                let (why, failed) = apart(cards);
                assert_eq!(&*why, "it was handed nothing that lends memory of a card");
                assert!(!failed);
                Ok(())
            })
        }

        /// What the two ends of a session on one address make of their cards, the first
        /// with `caller` and the second with `answerer` to lend their memory.
        async fn carded(
            caller: (CardChoice, Option<&dyn Lender>),
            answerer: (CardChoice, Option<&dyn Lender>),
        ) -> io::Result<(Cards, Cards)> {
            let (calls, answers) = session("127.0.0.1").await?;
            let agreed = try_join(
                agree(&calls, RouteChoice::Shared, caller.0, caller.1),
                agree(&answers, RouteChoice::Shared, answerer.0, answerer.1),
            );
            match agreed.await? {
                (Agreed::Shared { cards, .. }, Agreed::Shared { cards: theirs, .. }) => Ok((cards, theirs)),
                _ => panic!("two ends on one address share"),
            }
        }

        fn apart(cards: Cards) -> (Box<str>, bool) {
            match cards {
                Cards::Apart { why, failed } => (why, failed),
                Cards::Linked { .. } => panic!("the cards lend each other memory"),
            }
        }

        #[test]
        fn two_ends_with_cards_lend_each_other_memory() -> io::Result<()> {
            crate::block_on(async {
                let (ours, theirs) = (Plain::default(), Plain::default());
                let linked = (CardChoice::Linked, Some(&ours as &dyn Lender));
                let (caller, answerer) = carded(linked, (CardChoice::Linked, Some(&theirs))).await?;
                let (
                    Cards::Linked { inward, outward, .. },
                    Cards::Linked {
                        inward: at,
                        outward: to,
                        ..
                    },
                ) = (caller, answerer)
                else {
                    panic!("two ends with cards lend each other memory");
                };
                // What one end sends into is what the other lent, each way, twin by twin.
                for (sent, lent, mark) in [(&outward, &at, 3u8), (&to, &inward, 5)] {
                    let (sent, lent) = (sent.downcast_ref().unwrap(), lent.downcast_ref().unwrap());
                    for (number, mut twin) in whole(sent)?.into_iter().enumerate() {
                        twin.as_bytes_mut()[..2].copy_from_slice(&[mark, number as u8]);
                    }
                    for (number, twin) in whole(lent)?.into_iter().enumerate() {
                        assert_eq!(twin.as_bytes()[..2], [mark, number as u8]);
                    }
                }
                Ok(())
            })
        }

        #[test]
        fn an_end_that_lends_none_keeps_both_in_their_slots() -> io::Result<()> {
            crate::block_on(async {
                let lender = Plain::default();
                let linked = (CardChoice::Linked, Some(&lender as &dyn Lender));
                for (other, says) in [
                    (
                        (CardChoice::Linked, None),
                        "it was handed nothing that lends memory of a card",
                    ),
                    (
                        (CardChoice::Apart, Some(&lender as &dyn Lender)),
                        "this build lends no memory of a card",
                    ),
                ] {
                    let (lends, lends_none) = carded(linked, other).await?;
                    let (why, failed) = apart(lends);
                    assert_eq!(*why, format!("the other end says: {says}"));
                    assert!(!failed);
                    let (why, failed) = apart(lends_none);
                    assert_eq!(&*why, says);
                    assert!(!failed);
                }
                // One whose card never lends has not failed, and one whose card should have has.
                for (kind, fails) in [(io::ErrorKind::Other, true), (io::ErrorKind::Unsupported, false)] {
                    let none = Plain {
                        lends_none: Some(kind),
                        ..Plain::default()
                    };
                    let (lends, lends_none) = carded(linked, (CardChoice::Linked, Some(&none))).await?;
                    let (why, failed) = apart(lends_none);
                    assert!(why.starts_with("its card lends no memory: "), "{why}");
                    assert_eq!(failed, fails);
                    let (why, failed) = apart(lends);
                    assert!(
                        why.starts_with("the other end says: its card lends no memory: "),
                        "{why}"
                    );
                    assert!(!failed);
                }
                Ok(())
            })
        }

        #[test]
        fn a_card_that_does_not_reach_or_whose_bytes_do_not_arrive_keeps_both_in_their_slots() -> io::Result<()> {
            crate::block_on(async {
                let honest = Plain::default();
                let linked = (CardChoice::Linked, Some(&honest as &dyn Lender));
                // The end whose card reaches nothing is the one that says so.
                // One whose card never could has not failed, and one whose card could have has.
                for (kind, fails) in [(io::ErrorKind::Other, true), (io::ErrorKind::Unsupported, false)] {
                    let far = Plain {
                        refuses: Some((kind, "another kind of card")),
                        ..Plain::default()
                    };
                    let (near, far) = carded(linked, (CardChoice::Linked, Some(&far))).await?;
                    let (why, failed) = apart(far);
                    assert!(
                        why.contains("does not reach") && why.contains("another kind of card"),
                        "{why}"
                    );
                    assert_eq!(failed, fails);
                    let (why, failed) = apart(near);
                    assert!(why.starts_with("the other end says: its card does not reach"), "{why}");
                    assert!(!failed);
                }
                // One whose card reaches the memory and cannot write it has failed, whatever
                // its lender says of it.
                let mute = Plain {
                    writes_none: Some(io::ErrorKind::Unsupported),
                    ..Plain::default()
                };
                let (_, mute) = carded(linked, (CardChoice::Linked, Some(&mute))).await?;
                let (why, failed) = apart(mute);
                assert!(
                    why.starts_with("its card could not write the memory lent to it: "),
                    "{why}"
                );
                assert!(failed);
                // The end that reads other bytes than it asked for is the one that finds out,
                // whichever end of whichever twin they are in.
                for byte in (0..SLOTS).flat_map(|twin| [twin * CARD_CHUNK, (twin + 1) * CARD_CHUNK - 1]) {
                    let garbles = Plain {
                        garbles: Some(byte),
                        ..Plain::default()
                    };
                    let (reads, wrote) = carded(linked, (CardChoice::Linked, Some(&garbles))).await?;
                    let (why, failed) = apart(reads);
                    assert!(why.contains("is not what arrived"), "{byte}: {why}");
                    assert!(failed);
                    let (why, failed) = apart(wrote);
                    assert!(
                        why.starts_with("the other end says: what was written into the memory its card lent"),
                        "{byte}: {why}"
                    );
                    assert!(!failed);
                }
                Ok(())
            })
        }

        #[test]
        fn an_end_that_shares_none_keeps_both_in_the_session() -> io::Result<()> {
            crate::block_on(async {
                let (caller, answerer) = session("127.0.0.1").await?;
                let agreed = try_join(
                    agree(&caller, RouteChoice::Shared, CardChoice::Linked, None),
                    agree(&answerer, RouteChoice::Staged, CardChoice::Linked, None),
                );
                let (shares, shares_none) = agreed.await?;
                let (why, failed) = staged(shares);
                assert!(why.starts_with("the other end shares none: this build"), "{why}");
                assert!(!failed);
                let (why, failed) = staged(shares_none);
                assert!(why.starts_with("this build"), "{why}");
                assert!(!failed);
                Ok(())
            })
        }

        #[test]
        fn two_addresses_keep_both_ends_in_the_session() -> io::Result<()> {
            crate::block_on(async {
                // A call to another address of the loopback leaves from the first one.
                let (caller, answerer) = session("127.0.0.2").await?;
                assert_ne!(caller.local_addr()?.ip(), caller.peer_addr()?.ip());
                let agreed = try_join(
                    agree(&caller, RouteChoice::Shared, CardChoice::Linked, None),
                    agree(&answerer, RouteChoice::Shared, CardChoice::Linked, None),
                );
                let (caller, answerer) = agreed.await?;
                for end in [caller, answerer] {
                    let (why, failed) = staged(end);
                    assert_eq!(&*why, "the session joins two addresses");
                    assert!(!failed);
                }
                Ok(())
            })
        }

        /// What an end that keeps to the agreement makes of one that does not: the other end
        /// offers a door of its own, then hands over `handed` when it hands anything, and
        /// says that it did when `says` is so.
        async fn lied_to(handed: Option<File>, says: bool) -> io::Result<(Box<str>, bool)> {
            let (honest, liar) = session("127.0.0.1").await?;
            let lies = async {
                let (door, name) = door()?;
                let theirs = exchange(&liar, &Ok(name)).await?.unwrap();
                let there = UnixStream::connect_addr(&SocketAddr::from_abstract_name(&*theirs)?)?;
                if let Some(handed) = &handed {
                    hand(&there, handed)?;
                }
                let said = if says {
                    Ok(Box::default())
                } else {
                    Err("it would not".into())
                };
                if exchange(&liar, &said).await?.is_ok() && says {
                    // It takes what the honest end lent, and hears what that end made of it.
                    taken(&door.accept()?.0)?;
                    assert!(exchange(&liar, &Ok(Box::default())).await?.is_err());
                }
                Ok(())
            };
            let (agreed, ()) = try_join(agree(&honest, RouteChoice::Shared, CardChoice::Linked, None), lies).await?;
            Ok(staged(agreed))
        }

        #[test]
        fn an_end_is_not_fooled_into_slots_that_are_none() -> io::Result<()> {
            crate::block_on(async {
                // A file of another length, a file whose length may change, and no file.
                let (why, failed) = lied_to(Some(make(CHUNK, SLOTS - 1)?), true).await?;
                assert!(
                    why.contains("could not take") && why.contains("another length"),
                    "{why}"
                );
                assert!(failed);
                // SAFETY: the name is a C string, and the new descriptor is the file's alone.
                let plain = unsafe { File::from_raw_fd(libc::memfd_create(c"plain".as_ptr(), libc::MFD_CLOEXEC)) };
                plain.set_len((CHUNK * SLOTS) as u64)?;
                let (why, failed) = lied_to(Some(plain), true).await?;
                assert!(why.contains("could not take") && why.contains("not sealed"), "{why}");
                assert!(failed);
                let (why, failed) = lied_to(None, true).await?;
                assert!(why.contains("could not take"), "{why}");
                assert!(failed);
                // An end that says it handed nothing over is believed, and is the one at fault.
                let (why, failed) = lied_to(None, false).await?;
                assert_eq!(&*why, "the other end shares none: it would not");
                assert!(!failed);
                Ok(())
            })
        }

        #[test]
        fn a_file_of_slots_keeps_its_length_and_another_file_is_no_slots() -> io::Result<()> {
            const SLOT: usize = 1 << 16;
            let file = make(SLOT, 4)?;
            assert!(file.set_len(SLOT as u64).is_err());
            assert!(file.set_len(8 * SLOT as u64).is_err());
            // SAFETY: this test is both ends.
            let (ours, theirs) = unsafe { (slots(&file, SLOT, 4)?, slots(&file.try_clone()?, SLOT, 4)?) };
            let mut written = ours.acquire(SLOT)?;
            let number = ours.number(&written).unwrap();
            written.as_bytes_mut().fill(5);
            drop(written);
            let read: Vec<_> = (0..4).map(|_| theirs.acquire(SLOT)).collect::<io::Result<_>>()?;
            let filled = read.iter().find(|slot| theirs.number(slot) == Some(number)).unwrap();
            assert!(filled.as_bytes().iter().all(|byte| *byte == 5));
            // Slots of another size, and a file nothing sealed.
            let error = unsafe { slots(&file, SLOT, 2) }.err().unwrap();
            assert!(error.to_string().contains("another length"), "{error}");
            // SAFETY: the name is a C string, and the new descriptor is the file's alone.
            let plain = unsafe { File::from_raw_fd(libc::memfd_create(c"plain".as_ptr(), libc::MFD_CLOEXEC)) };
            plain.set_len(4 * SLOT as u64)?;
            let error = unsafe { slots(&plain, SLOT, 4) }.err().unwrap();
            assert!(error.to_string().contains("not sealed"), "{error}");
            Ok(())
        }

        #[test]
        fn a_descriptor_handed_over_is_the_same_file() -> io::Result<()> {
            const SLOT: usize = 1 << 16;
            let (here, there) = UnixStream::pair()?;
            // Nothing was handed over yet, and nothing waits for it.
            assert!(taken(&there).is_err());
            let file = make(SLOT, 2)?;
            hand(&here, &file)?;
            let theirs = taken(&there)?;
            // SAFETY: this test is both ends.
            let (ours, theirs) = unsafe { (slots(&file, SLOT, 2)?, slots(&theirs, SLOT, 2)?) };
            let mut written = ours.acquire(SLOT)?;
            let number = ours.number(&written).unwrap();
            written.as_bytes_mut().fill(3);
            drop(written);
            let read: Vec<_> = (0..2).map(|_| theirs.acquire(SLOT)).collect::<io::Result<_>>()?;
            let filled = read.iter().find(|slot| theirs.number(slot) == Some(number)).unwrap();
            assert!(filled.as_bytes().iter().all(|byte| *byte == 3));
            Ok(())
        }
    }
}
