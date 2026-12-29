//! A route moves the bytes of a transfer over one session: one transfer each way at a time,
//! chunk by chunk, and never a chunk the receiver has not asked for.
//!
//! A chunk crosses in a slot. The receiver asks for a chunk with a credit that names the slot
//! it lends for it, the sender fills that slot and says so, and the receiver lends the slot
//! again once what landed the chunk has let go of it. On a route whose two ends
//! [share](super::slots) their slots, the word that a slot is filled is all that crosses the
//! session. On every other route that word carries the chunk's bytes, from the sender's slot
//! of that number to the receiver's.
//!
//! Where the two ends also [lend each other](super::slots) memory of their cards, every slot
//! has a twin there. A receiver whose landing is on its card lends both with one credit, the
//! sender fills the twin where its [source](Source::fill_card) takes the chunk there and the
//! slot where it does not, and the word that the chunk is filled says which. So a chunk that
//! leaves one card for the other can pass through no host memory, and every other chunk
//! crosses as it does without cards.
//!
//! A landing on its card may also lend memory of that card for the whole of its transfer, a
//! [block](Block), and land there. Its credits name the block beside a slot. A chunk that the
//! sender's source [writes there](Source::fill_block) is where it lands and is copied no
//! further, and one it does not crosses in the slot. The first chunk is no longer than a slot
//! and says which it is: after one that crossed in the block, the rest follows as one chunk.

#[cfg(feature = "fastrace")]
use super::tracing;
use super::{
    attempt::{
        Announced,
        Shared,
        within,
    },
    refuse,
    slots::{
        Agreed,
        CardChoice,
        Cards,
        Descriptor,
        Doors,
        Lender,
        RouteChoice,
        SLOTS,
        TransportChoice,
        agree,
        carried,
    },
};
use crate::{
    IoBufMut,
    JoinHandle,
    buf::{
        ReadBuffer,
        ReadBuffers,
    },
    net::TcpStream,
    sync::LocalSemaphore,
    tagged::{
        OfiInfo,
        Policy,
        PostedReceive,
        TaggedEndpoint,
        Transport,
    },
    transfer::{
        ByteSource,
        TransferReport,
    },
};
use futures_channel::oneshot;
use futures_util::{
    FutureExt as _,
    TryFutureExt as _,
    future::{
        Either,
        join,
        select,
    },
    stream::{
        FuturesOrdered,
        StreamExt as _,
    },
};
use std::{
    any::Any,
    cell::{
        Cell,
        RefCell,
    },
    collections::{
        HashMap,
        VecDeque,
    },
    fmt,
    future::{
        Future,
        poll_fn,
    },
    io::{
        self,
        Write as _,
    },
    ops::Range,
    pin::{
        Pin,
        pin,
    },
    rc::Rc,
    sync::Once,
    task::Poll,
    time::{
        Duration,
        Instant,
    },
};
use zerocopy::{
    FromBytes,
    Immutable,
    IntoBytes,
    byteorder::big_endian::{
        U16,
        U32,
        U64,
    },
};

// The tags of a session, in each direction. One transfer at a time each way keeps them few. The first two are
// words: the goodbye, the announcements and what is agreed on cross the session's stream whatever carries its
// chunks, so that a session's end is read where its peer was verified, and in order with what was said before it.
// The other two are messages, a credit and the chunk it asked for.
const CONTROL: u16 = 0;
const AGREE: u16 = 1;
const CREDIT: u16 = 2;
const DATA: u16 = 3;

/// The most bytes of a chunk that crosses in a slot or in a frame, and the size of a slot. A
/// chunk in the memory of a card may be [longer](CARD_CHUNK). A receiver asks for [`SLOTS`]
/// chunks ahead at most, which a session's inbox holds.
pub(super) const CHUNK: usize = 4 << 20;
// A chunk crosses a session as one frame, and the chunks that are asked for ahead wait in an
// inbox of twice the largest frame, beside the few small frames of the route.
const _: () = {
    let frame = crate::tagged::MAX_MESSAGE;
    assert!(CHUNK <= frame && SLOTS * CHUNK < 2 * frame);
};
/// The most bytes that cross in one chunk through the twin of a slot, and the size of a twin.
/// `clumsy.gang.card.chunk_bytes` sets it when this crate is built, to no less than a slot holds. Such a chunk crosses
/// in no frame, so it need not fit one. A longer chunk means fewer exchanges between the two ends, and less that lands
/// while another chunk is filled. Between two A100 cards joined by NVLink, 256 MiB that was copied out of
/// the twins crossed at 180 to 184 GiB/s with this default, at 192 to 194 GiB/s in chunks of up to 64 MiB, at 168 to
/// 183 GiB/s in chunks of up to 128 MiB, at 157 GiB/s in chunks of up to 256 MiB and at 73 to
/// 78 GiB/s in chunks of 4 MiB, where the driver's own copy ran at 247 GiB/s. A linked pair
/// keeps [`SLOTS`] twins of this size on the card of each end. This default takes half the
/// memory of twins of 64 MiB, which landed 256 MiB up to 7.5% sooner there and 1 GiB 3 to 10%
/// sooner.
pub(super) const CARD_CHUNK: usize =
    clumsy_compute_macros::clumsy_config_literal!("clumsy.gang.card.chunk_bytes", [4194304..=1073741824], 33554432);
const _: () = assert!(CARD_CHUNK >= CHUNK);
/// What a credit says before the label, as it crosses: big-endian fields with nothing between
/// them. They are the length of the transfer, where the chunk begins and how long it is, and the
/// number of the slot that is lent for it. A number from [`SLOTS`] on lends the slot that many
/// below it together with its twin in the memory of the receiver's card. Then comes the
/// [block](Block) the transfer lands in, which is lent beside the slot, or zero for none; how
/// long that block is when the sender has not heard of it yet, and zero otherwise; how many
/// bytes of the lender's words for such a block follow the fields; and how many numbers of
/// blocks that the receiver [let go](Gone) follow those words, four bytes each, which the
/// first credit of a transfer may carry whether or not it names a block. Only a credit that
/// lends a twin or a block asks for more than a slot holds.
#[derive(FromBytes, IntoBytes, Immutable)]
#[repr(C)]
struct Asked {
    total: U64,
    offset: U64,
    length: U64,
    slot: U32,
    block: U32,
    lent: U64,
    words: U16,
    gone: U16,
}
const ASKED: usize = size_of::<Asked>();
/// What the word that a chunk is filled carries when the chunk is in the twin of its slot or
/// in the block of its transfer. The word of a chunk that is in the slot itself carries
/// nothing.
const IN_CARD: u8 = 1;
const LABEL_MAX: usize = 256;
/// The most bytes of a lender's words for a block that a credit carries.
const WORDS_MAX: usize = 256;
/// The most a credit holds: its fields, the words a block may bring, the numbers of the blocks
/// let go, and the label.
const CREDIT_MAX: usize = ASKED + WORDS_MAX + 4 * GONE_MAX + LABEL_MAX;
/// The most numbers of blocks let go that one credit carries. What is over waits for the next
/// transfer.
const GONE_MAX: usize = 64;

/// How long the chunk is that a credit asks for, with `left` bytes of the transfer still to
/// cross: what a slot holds of them, or up to `most` where the credit lends memory of a card
/// that holds as many.
fn asked_for(asked: u64, most: usize, left: usize) -> io::Result<usize> {
    let long = asked > CHUNK as u64 && asked <= most.min(left) as u64;
    if asked == CHUNK.min(left) as u64 || long {
        Ok(asked as usize)
    } else {
        Err(io::Error::other(
            "a credit asks for a chunk of a length the route does not carry",
        ))
    }
}
const AGREE_MAX: usize = 1 << 16;
const GOODBYE: &[u8] = b"goodbye";
/// What announces a pass, before its number, the span it is announced under and its note.
const BEGIN: &[u8] = b"begin";
/// The longest note a pass is announced with, in bytes.
pub const NOTE_MAX: usize = 1 << 12;

/// The span a pass is announced under, as the announcement carries it: the trace in sixteen
/// bytes, the span in eight and whether it is sampled in one, each number big-endian. All
/// zero when no span stands for the announcement, which is what a build that collects no
/// spans says of every pass. Every build carries it, so members of two builds are one gang.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Above(pub [u8; Self::BYTES]);

impl Above {
    pub const BYTES: usize = 16 + 8 + 1;
    /// No span stands for the announcement.
    pub const NONE: Self = Self([0; Self::BYTES]);
}

/// What the announcement of a pass says between [`BEGIN`] and its note, as it crosses: the
/// number of the pass, big-endian, and the span the announcement stands under.
#[derive(FromBytes, IntoBytes, Immutable)]
#[repr(C)]
struct Begun {
    pass: U64,
    above: [u8; Above::BYTES],
}

/// One direction of a route: the slots its chunks cross in.
pub struct Lane {
    memory: ReadBuffers,
    /// The same slots with none to acquire, which is all of them that leaves the route.
    slots: ReadBuffers,
    /// Memory of the receiver's card with a twin for every slot, as this end's
    /// [lender](Lender) gave it, where the two ends lend each other such memory.
    card: Option<Rc<dyn Any>>,
    /// The blocks of the receiver's card that the receiver lent this end and has not let go
    /// of, by their numbers: each as this end's [lender](Lender) gave it, or `None` for one
    /// this end's card does not reach, and how long.
    blocks: RefCell<HashMap<u32, (Option<Rc<dyn Any>>, usize)>>,
    /// The blocks of this end's card that it let go of and has not told the sender of.
    gone: Gone,
    kept: RefCell<Vec<Rc<dyn Any>>>,
}

/// Where a receiver says which of the blocks it lent it has let go of. Whatever owns a block
/// keeps this, so that it can say so whenever the block ends, also once the route has.
#[derive(Clone, Default)]
pub struct Gone(Rc<RefCell<Vec<u32>>>);

impl Gone {
    /// This end has let go of the block numbered `number`, and names it in no credit again.
    /// The sender hears of it with the first credit of the next transfer this end receives,
    /// whatever lands that one, and lets go of its mapping then: until then, or the route's
    /// end, that mapping keeps the memory.
    pub fn say(&self, number: u32) {
        self.0.borrow_mut().push(number);
    }
}

impl Lane {
    fn over(memory: ReadBuffers, card: Option<Rc<dyn Any>>) -> Self {
        Self {
            slots: memory.unleased(),
            memory,
            card,
            blocks: RefCell::default(),
            gone: Gone::default(),
            kept: RefCell::default(),
        }
    }

    /// The [block](Block) numbered `number` of the receiver's card, as this end's
    /// [lender](Lender) gave a `T` for it when this end borrowed it. The transfer whose
    /// credits name the block lands there, each byte at its offset of the transfer. A source
    /// writes it only inside [`Source::fill_block`], and whatever its card may still write
    /// keeps the handle until the card has finished, as with [the twins](Self::card).
    pub fn block<T: 'static>(&self, number: u32) -> Option<Rc<T>> {
        self.blocks.borrow().get(&number)?.0.clone()?.downcast().ok()
    }

    /// Where this end says that it [let go](Gone::say) of a block it lent over this lane.
    pub fn gone(&self) -> Gone {
        self.gone.clone()
    }

    /// The memory of the receiver's card that this lane's chunks may cross in, when the two
    /// ends lend each other such memory and this end's [lender](Lender) gave a `T` for it.
    /// The twin of the slot numbered `n` is the `n`th stretch in it of the length that the
    /// lender was [asked](Lender::lend) to give a slot, which is how long a chunk in it may
    /// be, and may be more than a slot of host memory holds. Its
    /// bytes are the route's to order as a slot's are: a source writes a twin only inside
    /// [`Source::fill_card`], and a landing reads one only while it holds the
    /// [chunk](Crossed::Card) that crossed there. A slot orders its twin and does not keep
    /// it: the memory lasts as long as the route or any handle this gave, so a copy that a
    /// card may still run after its wait is dropped keeps the handle until the card has
    /// finished.
    pub fn card<T: 'static>(&self) -> Option<Rc<T>> {
        self.card.clone()?.downcast().ok()
    }

    /// The slots as memory, which stays the same for as long as the route stands: what is
    /// set up for it once holds for every chunk. None of them can be acquired here. Their
    /// bytes are reached through the slot of a chunk and no other way, since the peer may
    /// write whatever no chunk of this end is in.
    pub fn slots(&self) -> &ReadBuffers {
        &self.slots
    }

    /// Which slot of the lane `slot` is, counted as the slots were made, when it is one.
    pub fn number(&self, slot: &ReadBuffer) -> Option<usize> {
        self.memory.number(slot)
    }

    /// Something that is set up once for the slots of this lane and lasts as long as the
    /// route does, such as a card's registration of their memory: the one of its type that
    /// `is` accepts, and what `make` gives when there is none yet.
    pub fn kept<T: 'static, E>(
        &self,
        is: impl Fn(&T) -> bool,
        make: impl FnOnce() -> Result<T, E>,
    ) -> Result<Rc<T>, E> {
        let kept = |kept: &Rc<dyn Any>| kept.clone().downcast::<T>().ok().filter(|kept| is(kept));
        let found = self.kept.borrow().iter().find_map(kept);
        if let Some(found) = found {
            return Ok(found);
        }
        let made = Rc::new(make()?);
        self.kept.borrow_mut().push(made.clone());
        Ok(made)
    }
}

/// Where one transfer comes from. The route asks for each chunk in order, into the slot the
/// receiver lends for it, and it may ask for a chunk while the ones before it are still
/// being written: each has a slot of its own.
pub trait Source {
    /// How many bytes the transfer has.
    fn bytes(&self) -> usize;

    /// Write the bytes from `offset` of the transfer on over the whole of `slot`, a slot of
    /// `lane`, and give it back once nothing writes it any more: from then on the receiver
    /// reads it.
    fn fill(&self, lane: &Lane, offset: usize, slot: ReadBuffer) -> impl Future<Output = io::Result<ReadBuffer>>;

    /// Write the `length` bytes from `offset` of the transfer on over the start of the twin
    /// of the slot numbered `number` in the [card memory](Lane::card) of `lane`, and say so
    /// once the card has finished. A source may say no to any chunk, and one whose bytes are
    /// not on the card that reaches that memory does: it writes nothing then, and is asked
    /// to [fill](Self::fill) the slot. A chunk longer than a slot has no slot to fall back
    /// to. It is asked only of a transfer whose source has filled a twin before, and a
    /// source that says no to it ends the transfer in an error.
    /// The route keeps the slot meanwhile, and a wait that is dropped early leaves the card
    /// writing: whatever writes there [keeps the memory](Lane::card) until the card has finished.
    fn fill_card(
        &self,
        _lane: &Lane,
        _offset: usize,
        _number: usize,
        _length: usize,
    ) -> impl Future<Output = io::Result<bool>> {
        async { Ok(false) }
    }

    /// Write the `length` bytes from `offset` of the transfer on at that offset of the
    /// [block](Lane::block) numbered `number` of `lane`, and say so once the card has
    /// finished. A source may say no to a chunk, as it may to [a twin](Self::fill_card): it
    /// writes nothing then, and is asked to [fill](Self::fill) the slot. A chunk longer than
    /// a slot has no slot to fall back to, and a source that says no to it ends the transfer
    /// in an error. Such a chunk is asked only of a transfer whose first chunk the source
    /// wrote there.
    /// A wait that is dropped early leaves the card writing, and whatever writes there keeps
    /// the memory until the card has finished.
    fn fill_block(
        &self,
        _lane: &Lane,
        _offset: usize,
        _number: u32,
        _length: usize,
    ) -> impl Future<Output = io::Result<bool>> {
        async { Ok(false) }
    }
}

/// Memory of the receiver's card that one whole transfer lands in, as its
/// [landing](Landing::block) lends it to the sender. The receiver numbers its blocks, gives
/// no two that it lends over one route the same number, and [says](Gone::say) when it lets go
/// of one.
pub struct Block {
    /// What names the block in a credit. Zero names none.
    pub number: u32,
    /// How long the block is as the lender was asked for it, which is no less than its
    /// transfer.
    pub bytes: usize,
    /// What a sender that has not heard of the block needs to borrow it: the descriptor that
    /// names it to another process and the [lender's](Lender::lend) words beside it, where
    /// the block was lent as one slot of `bytes`. `None` for a block that a landing has lent
    /// over this route before, whether or not a chunk of the transfer it was lent for was
    /// written there: the sender ends its send at a second descriptor for one number.
    pub fresh: Option<(Descriptor, Box<str>)>,
}

impl<S: ByteSource> Source for S {
    fn bytes(&self) -> usize {
        self.byte_len()
    }

    async fn fill(&self, _: &Lane, offset: usize, slot: ReadBuffer) -> io::Result<ReadBuffer> {
        let mut report = TransferReport {
            requested_bytes: self.byte_len(),
            completed_bytes: offset,
            ..Default::default()
        };
        report.stage(self, slot).await
    }
}

/// Where one transfer lands. The route hands over each chunk in order, on its way.
pub trait Landing {
    /// Whether this landing takes a chunk out of the [card memory](Lane::card) of `lane` as
    /// well as out of a slot. One that says so asks where each chunk
    /// [crossed](Chunk::crossed).
    fn on_card(&self, _lane: &Lane) -> bool {
        false
    }

    /// Memory of this end's card that the whole transfer lands in, each byte at its offset
    /// of the transfer, when this landing has such memory to lend. It is asked once, before
    /// the first chunk, of a landing that [takes chunks on its card](Self::on_card), for a
    /// transfer that has bytes. A chunk that the peer's source wrote there
    /// [is where it lands](Crossed::Block). Where the first chunk comes in its slot, because
    /// the peer's source writes no block or its card does not reach this one, the rest of the
    /// transfer crosses as it does with no block lent, in slots and
    /// [their twins](Crossed::Card), and this landing takes each from there. A block that a
    /// transfer did not finish in holds no value, and the peer may still write it: its
    /// landing lets go of it and lends it to no other transfer.
    fn block(&mut self, _lane: &Lane) -> io::Result<Option<Block>> {
        Ok(None)
    }

    /// Take `chunk`, whose bytes begin at `offset` of the transfer, [as a slot](Chunk::slot)
    /// of `lane` or [into memory](Chunk::into) of the landing's own, or [where it
    /// crossed](Chunk::crossed) when this landing takes one [from a card](Self::on_card). A
    /// landing takes every chunk it is handed.
    fn land(&mut self, lane: &Lane, offset: usize, chunk: Chunk<'_>) -> impl Future<Output = io::Result<()>>;
}

/// One chunk of a transfer that the peer was asked for, on its way to where it lands: in
/// the slot that was lent for it, where the two ends share their slots or a fabric carries
/// the chunk, in the twin of that slot where it was lent as well and the peer's source wrote
/// there, in the block of its landing where that was lent and the peer's source wrote there,
/// and in the session's stream otherwise. The landing says where it takes it, so
/// a chunk that comes off the stream passes through no memory that its landing has no use
/// for.
pub struct Chunk<'a> {
    route: &'a Route,
    lent: Lent<'a>,
    /// Whether the twin of the slot was lent with it.
    twin: bool,
    /// Whether the block of the transfer was lent with the slot.
    block: bool,
    length: usize,
    taken: &'a Cell<bool>,
    /// Set once a chunk of the transfer has crossed in the twin of its slot or in its block.
    carded: &'a Cell<bool>,
    #[cfg(feature = "fastrace")]
    traced: &'a tracing::Exchange,
}

/// Wait for the chunk of `length` bytes that the fabric lands in the slot it was handed.
async fn landed(posted: PostedReceive<'_, ReadBuffer>, length: usize) -> io::Result<ReadBuffer> {
    let (crossed, slot) = posted.taken().await;
    if crossed? != length {
        return Err(io::Error::other(
            "a chunk crossed with another length than it was asked for",
        ));
    }
    Ok(slot)
}

/// Take the word that a chunk of `length` bytes is filled on a route whose two ends share
/// their slots, and whether it says that the chunk is in the memory of a card: the twin of
/// its slot or the block of its transfer. Only a chunk that was `lent` one of the two may be
/// there, and only a chunk that a slot holds may be in its slot.
async fn filled(route: &Route, lent: bool, length: usize) -> io::Result<bool> {
    let (read, word) = route.endpoint.recv_tagged(DATA, Vec::with_capacity(1)).await;
    match (word.get(..read?), lent) {
        (Some([]), _) if length <= CHUNK => Ok(false),
        (Some([]), _) => Err(io::Error::other("a chunk longer than a slot is said to be in its slot")),
        (Some([IN_CARD]), true) => Ok(true),
        _ => Err(io::Error::other(
            "a chunk is said to be in memory that was not lent for it",
        )),
    }
}

/// Where a chunk crossed, for a landing that [takes](Landing::on_card) one from a card's
/// memory as well.
pub enum Crossed {
    /// In the slot that was lent for it, as [`Chunk::slot`] gives it.
    Slot(ReadBuffer),
    /// In the twin of this slot in the [card memory](Lane::card) of the lane, from the
    /// twin's start. The slot itself holds nothing of the chunk, which may be longer than
    /// the slot. The peer is lent both again
    /// once the slot is dropped, so whatever still reads the twin keeps the slot until then,
    /// and [the memory](Lane::card) for as long as its card may read.
    Card(ReadBuffer),
    /// In the [block](Landing::block) of its landing, at its offset of the transfer: the
    /// chunk is where it lands, and its slot is lent again.
    Block,
}

/// The slot that is lent for a chunk. A fabric is handed the slot before the credit for the
/// chunk goes, so the chunk finds its receive waiting and is never early: the slot is then
/// inside that receive until the chunk has crossed.
enum Lent<'a> {
    Slot(ReadBuffer),
    Posted(PostedReceive<'a, ReadBuffer>),
}

impl Chunk<'_> {
    /// How many bytes the chunk has.
    pub fn len(&self) -> usize {
        self.length
    }

    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// The chunk in the slot that was lent for it, a slot of the lane it lands from. The
    /// peer is lent the slot again once it is dropped, so whatever still reads it keeps it
    /// until then. A chunk that crossed in the memory of a card is in no slot, which is an
    /// error here: only a landing that [takes one from there](Landing::on_card) is sent one.
    pub async fn slot(self) -> io::Result<ReadBuffer> {
        match self.crossed().await? {
            Crossed::Slot(slot) => Ok(slot),
            Crossed::Card(_) | Crossed::Block => Err(io::Error::other(
                "a chunk that crossed in the memory of a card is taken as a slot",
            )),
        }
    }

    /// The chunk where it crossed: in the slot that was lent for it, in the twin of that
    /// slot when the landing [takes](Landing::on_card) a chunk from there and the peer's
    /// source [filled](Source::fill_card) it, or in the [block](Landing::block) of the
    /// landing when the peer's source [wrote it there](Source::fill_block).
    pub async fn crossed(self) -> io::Result<Crossed> {
        let (route, lent, twin, length, taken) = (self.route, self.lent, self.twin, self.length, self.taken);
        let (carded, block) = (self.carded, self.block);
        let crossed = async {
            match lent {
                Lent::Posted(posted) => landed(posted, length).await.map(Crossed::Slot),
                Lent::Slot(slot) if route.staged.is_none() => Ok(match filled(route, twin || block, length).await? {
                    true => {
                        route.in_cards.set(route.in_cards.get() + length as u64);
                        carded.set(true);
                        if block {
                            route.in_blocks.set(route.in_blocks.get() + length as u64);
                            Crossed::Block
                        } else {
                            Crossed::Card(slot)
                        }
                    }
                    false => Crossed::Slot(slot),
                }),
                Lent::Slot(slot) => {
                    let crossed = route.endpoint.recv_into(DATA, length, slot).await;
                    crossed.result.map(|()| Crossed::Slot(crossed.destination))
                }
            }
        };
        let crossed = route.within("for a chunk it asked for", crossed);
        #[cfg(feature = "fastrace")]
        let crossed = self.traced.waiting(crossed);
        let crossed = crossed.await?;
        taken.set(true);
        Ok(crossed)
    }

    /// The chunk in `into`, which has room for exactly its bytes. The slot that was lent for
    /// it is free again with that. A chunk that comes off the session's stream goes to `into`
    /// and through no slot. One that crossed in its slot, shared or handed to a fabric, is
    /// copied out of it. One that crossed in the memory of a card is an error here, as it is
    /// [taken as a slot](Self::slot).
    pub async fn into<B: IoBufMut>(self, mut into: B) -> io::Result<B> {
        let (route, lent, length, taken) = (self.route, self.lent, self.length, self.taken);
        let twin = self.twin || self.block;
        if into.bytes_total() != length {
            return Err(io::Error::other("a chunk is taken into memory of another length"));
        }
        let crossed = async {
            let slot = match lent {
                Lent::Posted(posted) => landed(posted, length).await?,
                Lent::Slot(slot) if route.staged.is_none() => {
                    if filled(route, twin, length).await? {
                        return Err(io::Error::other(
                            "a chunk that crossed in the memory of a card is taken into host memory",
                        ));
                    }
                    slot
                }
                Lent::Slot(_) => {
                    let crossed = route.endpoint.recv_into(DATA, length, into).await;
                    return crossed.result.map(|()| crossed.destination);
                }
            };
            // SAFETY: `into` has room for `length` bytes, the slot holds as many, and nothing
            // writes them any more: the peer has said so of a slot both ends map, and the
            // fabric has completed the receive of one it was handed.
            unsafe {
                into.write_ptr()
                    .copy_from_nonoverlapping(slot.as_bytes().as_ptr(), length);
                into.set_init(length);
            }
            Ok(into)
        };
        let crossed = route.within("for a chunk it asked for", crossed);
        #[cfg(feature = "fastrace")]
        let crossed = self.traced.waiting(crossed);
        let into = crossed.await?;
        taken.set(true);
        Ok(into)
    }
}

/// Lands a transfer in one host buffer.
pub struct HostLanding(Option<Vec<u8>>);

impl HostLanding {
    pub fn new(bytes: usize) -> Self {
        Self(Some(Vec::with_capacity(bytes)))
    }

    /// The bytes that have landed.
    pub fn into_bytes(self) -> Vec<u8> {
        self.0.unwrap_or_default()
    }
}

impl Landing for HostLanding {
    async fn land(&mut self, _: &Lane, offset: usize, chunk: Chunk<'_>) -> io::Result<()> {
        let gone = || io::Error::other("a chunk before this one did not land");
        let mut buffer = self.0.take().ok_or_else(gone)?;
        let range: Range<usize> = offset..offset + chunk.len();
        if range.start != buffer.len() || range.end > buffer.bytes_total() {
            return Err(io::Error::other("a chunk does not follow the bytes that have landed"));
        }
        self.0 = Some(chunk.into(buffer.slice_mut(range)).await?.into_inner());
        Ok(())
    }
}

/// The two ends of a route did not mean the same transfer. The receiver names what it waits
/// for before a byte moves, so nothing has landed under the wrong name.
#[derive(Debug)]
pub struct Mismatch {
    /// The slot that waits for `asked`.
    pub receiver: u32,
    /// The label and length this member sends.
    pub sent: (Box<[u8]>, u64),
    /// The label and length the receiver waits for, and the offset it is at.
    pub asked: (Box<[u8]>, u64, u64),
}

impl fmt::Display for Mismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            receiver,
            sent: (sent, sent_bytes),
            asked: (asked, asked_bytes, offset),
        } = self;
        write!(
            f,
            "slot {receiver} waits for transfer {} of {asked_bytes} bytes at byte {offset}, and is sent transfer {} of \
             {sent_bytes} bytes",
            Label(asked),
            Label(sent),
        )
    }
}

impl std::error::Error for Mismatch {}

struct Label<'a>(&'a [u8]);

impl fmt::Display for Label<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.iter().try_for_each(|byte| write!(f, "{byte:02x}"))
    }
}

/// A label both ends can name in a credit.
fn named(label: &[u8]) -> io::Result<()> {
    if label.len() > LABEL_MAX {
        return Err(io::Error::other("a transfer label is too long"));
    }
    Ok(())
}

/// A wait for the end of what a route answers to, which gives what ended it.
pub(super) type Ended<'a> = Pin<Box<dyn Future<Output = io::Error> + 'a>>;

/// What a route answers to: who ends when an exchange fails, and how long a wait on the peer
/// may take.
pub(super) trait Scope {
    /// This end, as a cause names it.
    fn here(&self) -> String;
    /// The other end, which is in the slot `slot`, as a cause names it.
    fn there(&self, slot: u32) -> String;
    /// Whether the scope still carries anything.
    fn check(&self) -> io::Result<()>;
    /// Wait until the scope carries nothing any more. A wait on something of this end, which
    /// no session ends, is raced with it.
    fn ended(&self) -> Ended<'_>;
    /// End the scope for `cause`.
    fn poison(&self, cause: &str);
    /// End the scope over `error`, and give the error to report.
    fn failed(&self, error: io::Error) -> io::Error;
    /// How long a wait on the peer may take. `None` waits for as long as the session stands.
    fn deadline(&self) -> Option<Duration>;
    /// A wait on the peer began or ended well.
    fn moved(&self);
    /// How long this process has not run so far, which no wait on the peer counts.
    fn away(&self) -> Duration;
    /// A chunk of `bytes` of a transfer has left for the peer.
    fn sent(&self, bytes: usize);
    /// A chunk of `bytes` of a transfer has landed from the peer.
    fn received(&self, bytes: usize);
    /// The peer has announced a pass under the span `above`.
    fn announce(&self, pass: Announced, above: Above);
    /// The peer has said goodbye.
    fn part(&self);
}

impl Scope for Shared {
    fn here(&self) -> String {
        format!("slot {}", self.slot)
    }

    fn there(&self, slot: u32) -> String {
        format!("slot {slot}")
    }

    fn check(&self) -> io::Result<()> {
        Shared::check(self)
    }

    fn ended(&self) -> Ended<'_> {
        Box::pin(self.until(|shared| shared.check().err()))
    }

    fn poison(&self, cause: &str) {
        Shared::poison(self, cause);
    }

    fn failed(&self, error: io::Error) -> io::Error {
        Shared::failed(self, error)
    }

    fn deadline(&self) -> Option<Duration> {
        Some(self.pass_deadline)
    }

    fn moved(&self) {
        Shared::moved(self);
    }

    fn away(&self) -> Duration {
        Shared::away(self)
    }

    fn sent(&self, bytes: usize) {
        Shared::sent(self, bytes);
    }

    fn received(&self, bytes: usize) {
        Shared::received(self, bytes);
    }

    fn announce(&self, pass: Announced, above: Above) {
        Shared::announce(self, pass, above);
    }

    fn part(&self) {
        Shared::part(self);
    }
}

/// The way to one peer: another slot of the gang, or the same slot of another gang.
pub struct Route {
    scope: Rc<dyn Scope>,
    peer: u32,
    endpoint: Rc<TaggedEndpoint>,
    /// The slots this end lends, a credit each, and lands from.
    inward: Lane,
    /// The slots the peer lends: its memory on a route that shares, this end's on one that
    /// does not.
    outward: Lane,
    /// The slots of `outward` that this end holds no chunk in, by their number. A credit
    /// takes the one it names, and the word of its chunk puts it back once it has crossed,
    /// while the peer may still read it: that a slot is lent only once nothing holds it is
    /// the receiver's rule to keep, and nothing here can tell a credit that breaks it for a
    /// slot that was put back. A credit for a slot that is being filled, or is filled and
    /// waits for its word, finds none and ends the send. One for the slot of the word on its
    /// way waits for that word.
    free: RefCell<Box<[Option<ReadBuffer>]>>,
    /// Why the chunks cross as bytes, when they do.
    staged: Option<Box<str>>,
    /// Why no chunk crosses in the memory of a card, when none does.
    apart: Option<Box<str>>,
    payload: Cell<u64>,
    /// The bytes of the chunks this end sent into and took out of the memory of a card.
    in_cards: Cell<u64>,
    /// The bytes of the chunks that were where they land when this end heard of them.
    in_blocks: Cell<u64>,
    /// What hands the peer the blocks this end lends and takes the ones it lends, and what
    /// borrows those, on a route whose two ends lend each other memory of their cards.
    lending: Option<(Doors, Rc<dyn Lender>)>,
    sending: LocalSemaphore,
    receiving: LocalSemaphore,
    agreeing: LocalSemaphore,
    watcher: JoinHandle<()>,
    goodbye: Cell<Option<oneshot::Receiver<()>>>,
}

impl Route {
    /// Open the route to the slot `peer` over `session`, which has shown whose it is and has
    /// carried nothing else. The two ends first [agree](super::slots) on what its chunks
    /// cross in, as far as `choice` lets this end, so no transfer finds out later.
    ///
    /// A pair that shares no slots carries its chunks over what `transport` says, which both
    /// ends must have been built with. Two ends that were built with another choice each, or
    /// with a fabric that they cannot open between them or whose messages hold less than a
    /// chunk, are [refused](super::Refusal): a pair never falls back to its stream.
    ///
    /// A pair that shares its slots also lends each other memory of its cards, as far as
    /// `cards` lets this end and `lender` can.
    pub(super) async fn over(
        scope: Rc<dyn Scope>,
        peer: u32,
        session: TcpStream,
        choice: RouteChoice,
        transport: TransportChoice,
        cards: CardChoice,
        lender: Option<Rc<dyn Lender>>,
    ) -> io::Result<Self> {
        let agreed = agree(&session, choice, cards, lender.as_deref()).await?;
        let (here, there) = (scope.here(), scope.there(peer));
        let theirs = carried(&session, transport).await?;
        if theirs != transport {
            return Err(refuse(format!(
                "{here} was built to carry its chunks over {transport:?} and {there} over {theirs:?}"
            )));
        }
        // A pair that shares its slots hands no chunk to anything else. The few words about a
        // slot cross its stream, and it opens no endpoint for them.
        let fabric = transport == TransportChoice::Ofi && matches!(agreed, Agreed::Staged { .. });
        let policy = if fabric { Policy::RequireOfi } else { Policy::TcpOnly };
        // The carrier decides before either end sends a message whether a fabric joins the two
        // and holds a chunk in one, so both ends are told the same.
        let endpoint = match TaggedEndpoint::open_for(session, policy, CHUNK).await {
            Ok(endpoint) => endpoint,
            // The two ends ended up with no fabric between them: they have none in common, its
            // messages hold less than a chunk, or one end could open none of its own, whatever
            // kept it from that. Every other failure is of the session, which the next attempt
            // may not meet.
            Err(error) if fabric && error.kind() == io::ErrorKind::Unsupported => {
                return Err(refuse(format!(
                    "{here} and {there} were built to carry their chunks over a fabric and none joins them: {error}"
                )));
            }
            Err(error) => return Err(error),
        };
        let (inward, outward, staged, cards) = match agreed {
            #[cfg(target_os = "linux")]
            Agreed::Shared { inward, outward, cards } => (inward, outward, None, cards),
            Agreed::Staged { why, failed } => {
                if failed {
                    slower(&here, &there, &why);
                }
                let cards = Cards::Apart {
                    why: "the two ends share no slots".into(),
                    failed: false,
                };
                (
                    ReadBuffers::new(CHUNK, SLOTS)?,
                    ReadBuffers::new(CHUNK, SLOTS)?,
                    Some(why),
                    cards,
                )
            }
        };
        let (inward_card, outward_card, lending, apart) = match cards {
            // Only a pair with a lender at each end links.
            #[cfg(target_os = "linux")]
            Cards::Linked { inward, outward, doors } => {
                (Some(inward), Some(outward), lender.map(|lender| (doors, lender)), None)
            }
            Cards::Apart { why, failed } => {
                if failed {
                    unlinked(&here, &there, &why);
                }
                (None, None, None, Some(why))
            }
        };
        let mut free: Box<[Option<ReadBuffer>]> = (0..outward.slots()).map(|_| None).collect();
        for _ in 0..outward.slots() {
            let slot = outward.acquire(outward.slot_bytes())?;
            let number = outward.number(&slot).expect("a slot of its own pool");
            free[number] = Some(slot);
        }
        let endpoint = Rc::new(endpoint);
        let (heard, goodbye) = oneshot::channel();
        let watcher = crate::spawn(watch(endpoint.clone(), scope.clone(), peer, heard));
        Ok(Self {
            scope,
            peer,
            endpoint,
            inward: Lane::over(inward, inward_card),
            outward: Lane::over(outward, outward_card),
            free: RefCell::new(free),
            staged,
            apart,
            payload: Cell::new(0),
            in_cards: Cell::new(0),
            in_blocks: Cell::new(0),
            lending,
            sending: LocalSemaphore::new(1),
            receiving: LocalSemaphore::new(1),
            agreeing: LocalSemaphore::new(1),
            watcher,
            goodbye: Cell::new(Some(goodbye)),
        })
    }

    /// The slot at the other end.
    pub fn peer(&self) -> u32 {
        self.peer
    }

    /// Why the chunks of this route cross as bytes, in its session's stream or over the
    /// [fabric](Self::fabric) its build chose. `None` on a route whose two ends share the
    /// memory a chunk crosses in.
    pub fn staged(&self) -> Option<&str> {
        self.staged.as_deref()
    }

    /// Why no chunk of this route crosses in the memory of a card. `None` on a route whose
    /// two ends lend each other memory of their cards, where a chunk crosses there when its
    /// landing [takes](Landing::on_card) it there and its source [fills](Source::fill_card)
    /// it there. A route may give no reason and still carry no chunk that way.
    pub fn apart(&self) -> Option<&str> {
        self.apart.as_deref()
    }

    /// Host capacity reserved at this end, even when card-to-card traffic
    /// bypasses it. Shared routes map the same two backings at both ends.
    pub fn host_staging_bytes(&self) -> u64 {
        [&self.inward, &self.outward]
            .into_iter()
            .map(|lane| lane.memory.stats().allocated_bytes as u64)
            .sum()
    }

    /// Payload bytes this end has sent or landed, including host slots,
    /// byte streams and card memory. Counts each chunk once here, not the
    /// underlying copies or protocol messages. Its peer counts it too.
    pub fn payload_bytes(&self) -> u64 {
        self.payload.get()
    }

    /// How many bytes of its transfers this end has sent into and taken out of the memory of
    /// a card. Every other byte crossed in a slot or as bytes.
    pub fn card_bytes(&self) -> u64 {
        self.in_cards.get()
    }

    /// How many bytes of the transfers this end received were [where they land](Crossed::Block)
    /// when it heard of them: the peer's card wrote them into a [block](Block) of this end's
    /// card, and this end copied none of them. They are among [`card_bytes`](Self::card_bytes).
    pub fn block_bytes(&self) -> u64 {
        self.in_blocks.get()
    }

    /// The fabric that carries the chunks of this route, with the provider libfabric chose for
    /// it. `None` on a route whose chunks cross in memory its two ends share or in its
    /// session's stream.
    pub fn fabric(&self) -> Option<OfiInfo> {
        self.endpoint.ofi_info()
    }

    /// The slot a credit lends for a chunk of `length` bytes, with its number, and whether
    /// the twin of the slot is lent with it: a number past the slots names both. A peer that
    /// keeps to the route names a slot only while no chunk of this end is in it, and a twin
    /// only where the two ends lend each other memory of their cards.
    fn lent(&self, credit: u32, length: usize) -> io::Result<(usize, ReadBuffer, bool)> {
        let twin = credit as usize >= SLOTS;
        if twin && self.outward.card.is_none() {
            return Err(io::Error::other(
                "a credit lends memory of a card, and this route has none",
            ));
        }
        let number = credit as usize - if twin { SLOTS } else { 0 };
        let slot = self.free.borrow_mut().get_mut(number).and_then(Option::take);
        let mut slot =
            slot.ok_or_else(|| io::Error::other(format!("a credit names slot {credit}, which is not there to lend")))?;
        let start = slot.range().start;
        slot.set_range(start..start + length)?;
        Ok((number, slot, twin))
    }

    /// The block that a credit for a transfer of `total` bytes names, or zero where it
    /// names none or one that this end's card does not reach, once this end has let go of
    /// the blocks the credit says are `gone` and borrowed the block where the credit lends
    /// it with `words`. A peer that keeps to the route names a block only beside a slot,
    /// lends one under a number it has given no other, and names none that is shorter than
    /// its transfer. A block that this end's lender cannot borrow is no end of the transfer:
    /// the credit lends a slot beside it, and the chunk crosses there.
    fn block(&self, fields: &Asked, words: &[u8], gone: &[u8], total: usize) -> io::Result<u32> {
        let mut blocks = self.outward.blocks.borrow_mut();
        for number in gone.as_chunks::<4>().0 {
            blocks.remove(&u32::from_be_bytes(*number));
        }
        let (number, lent) = (fields.block.get(), fields.lent.get());
        if lent == 0 && !words.is_empty() {
            return Err(io::Error::other("a credit has words for a block and lends none"));
        }
        if number == 0 {
            return if lent == 0 {
                Ok(0)
            } else {
                Err(io::Error::other("a credit lends a block and gives it no number"))
            };
        }
        if fields.slot.get() as usize >= SLOTS {
            return Err(io::Error::other("a credit names a block and the twin of a slot"));
        }
        if lent != 0 {
            let Some((doors, lender)) = &self.lending else {
                return Err(io::Error::other(
                    "a credit lends memory of a card, and this route has none",
                ));
            };
            if blocks.contains_key(&number) {
                return Err(io::Error::other(format!(
                    "a credit lends block {number}, which it lent before"
                )));
            }
            let words = str::from_utf8(words).map_err(|_| io::Error::other("the words of a block are no text"))?;
            let bytes = usize::try_from(lent).map_err(|_| io::Error::other("a block is longer than memory"))?;
            let descriptor = doors.take().map_err(|error| {
                io::Error::new(
                    error.kind(),
                    format!("a credit lends block {number} and no descriptor came for it: {error}"),
                )
            })?;
            let memory = match lender.borrow(descriptor, words, bytes, 1) {
                Ok(memory) => Some(memory),
                // A lender that says its card never could has not failed.
                Err(error) => {
                    if error.kind() != io::ErrorKind::Unsupported {
                        let (here, there) = (self.scope.here(), self.scope.there(self.peer));
                        unborrowed(&here, &there, &error.to_string());
                    }
                    None
                }
            };
            blocks.insert(number, (memory, bytes));
        }
        match blocks.get(&number) {
            Some((_, bytes)) if total > *bytes => Err(io::Error::other(format!(
                "a credit names block {number}, which is shorter than its transfer"
            ))),
            Some((Some(_), _)) => Ok(number),
            Some((None, _)) => Ok(0),
            None => Err(io::Error::other(format!(
                "a credit names block {number}, which is not lent"
            ))),
        }
    }

    /// Send the whole of `source` as the transfer `label`.
    ///
    /// The peer names the transfer it waits for before each chunk. A peer that waits for
    /// another label or length ends the attempt with a [`Mismatch`], and so does every other
    /// failure, a wait past the deadline and a send dropped part-way.
    pub async fn send(&self, label: &[u8], source: &impl Source) -> io::Result<()> {
        let total = source.bytes();
        #[cfg(feature = "fastrace")]
        let traced = tracing::Exchange::begin("gang.send", &*self.scope, self.peer, "label", label, total);
        let _turn = self.sending.acquire().await;
        #[cfg(feature = "fastrace")]
        traced.turned();
        let chunks = async {
            named(label)?;
            // How far the credits of this transfer have asked.
            let mut asked_to = 0;
            // The chunks that are being filled, in the order they were asked for. Their words
            // go out in that order, since a word does not say which chunk it is of. A chunk
            // begins to fill when its credit is heard, so a card copies the chunks it has heard
            // of one behind the other.
            let mut filling = FuturesOrdered::new();
            let hear = || {
                let asked = async {
                    let space = Vec::with_capacity(CREDIT_MAX);
                    let (read, credit) = self.endpoint.recv_tagged(CREDIT, space).await;
                    read.map(|_| credit)
                };
                asked.boxed_local()
            };
            // The receive of the next credit, while the transfer has one to come. It is kept
            // until the credit is heard: a chunk that is filled first does not end it.
            let mut credit = Some(hear());
            // The chunks that are filled and wait for their word, in order. One word crosses
            // at a time, and the next credit is heard and its chunk filled meanwhile: where a
            // word carries the bytes of its chunk, that is while the chunk before crosses.
            let mut filled = VecDeque::<(usize, ReadBuffer, bool, usize)>::with_capacity(SLOTS);
            // Nothing of this end writes a slot or its twin once its word is on its way. Where
            // the two ends share them, which of the two holds the chunk is all the peer has
            // to hear.
            let say = |(number, slot, in_card, length): (usize, ReadBuffer, bool, usize)| {
                let said = async move {
                    let slot = match self.staged {
                        None => {
                            let word = if in_card { vec![IN_CARD] } else { Vec::new() };
                            self.endpoint.send_tagged(DATA, word).await.0?;
                            if in_card {
                                self.in_cards.set(self.in_cards.get() + length as u64);
                            }
                            slot
                        }
                        Some(_) => {
                            let (sent, slot) = self.endpoint.send_tagged(DATA, slot).await;
                            sent?;
                            slot
                        }
                    };
                    Ok((number, slot, length))
                };
                self.within("to hand over a chunk", said)
            };
            // The word that is on its way, and the number of the slot it holds until it has
            // crossed.
            let mut word = pin!(None);
            let mut crossing = None;
            // The credit that was heard last, until its chunk begins to fill: where the chunk
            // begins, how long it is, the number the credit names and the block it names, or
            // zero. One that names the slot of the word on its way waits for that word, and
            // no later credit is heard before then: a fabric may say that a word has crossed
            // after the peer has answered it.
            let mut heard: Option<(usize, usize, u32, u32)> = None;
            enum Next {
                Heard(io::Result<Vec<u8>>),
                Filled(io::Result<(usize, ReadBuffer, bool, usize)>),
                Said(io::Result<(usize, ReadBuffer, usize)>),
            }
            loop {
                if word.is_none()
                    && let Some(chunk) = filled.pop_front()
                {
                    crossing = Some(chunk.0);
                    word.set(Some(say(chunk)));
                }
                if let Some((offset, length, number, block)) =
                    heard.take_if(|(_, _, number, _)| crossing != Some(*number as usize % SLOTS))
                {
                    let fill = async move {
                        let (number, mut slot, twin) = self.lent(number, length.min(CHUNK))?;
                        let in_card = if block != 0 {
                            source.fill_block(&self.outward, offset, block, length).await?
                        } else {
                            twin && (source.fill_card(&self.outward, offset, number, length)).await?
                        };
                        if !in_card {
                            if length > CHUNK {
                                return Err(io::Error::other(if block != 0 {
                                    "a chunk longer than a slot is asked of a source that fills no block"
                                } else {
                                    "a chunk longer than a slot is asked of a source that fills no twin"
                                }));
                            }
                            slot = source.fill(&self.outward, offset, slot).await?;
                            if self.outward.memory.number(&slot) != Some(number) || slot.len() != length {
                                return Err(io::Error::other("a source gave back another slot than it was to fill"));
                            }
                        }
                        Ok((number, slot, in_card, length))
                    };
                    filling.push_back(self.within("to hand over a chunk", fill));
                    credit = (asked_to < total).then(&hear);
                }
                let next = if word.is_none() && filling.is_empty() {
                    let Some(asked) = credit.as_mut() else {
                        return Ok(());
                    };
                    // Only now is this a wait on the peer, with a deadline: while a chunk is
                    // being filled or crosses, the peer may be waiting for this end.
                    let asked = self.within("to be asked for a chunk", asked);
                    #[cfg(feature = "fastrace")]
                    let asked = traced.waiting(asked);
                    Next::Heard(asked.await)
                } else {
                    let underway = poll_fn(|cx| {
                        if let Some(said) = word.as_mut().as_pin_mut()
                            && let Poll::Ready(said) = said.poll(cx)
                        {
                            return Poll::Ready(Next::Said(said));
                        }
                        if !filling.is_empty()
                            && let Poll::Ready(Some(chunk)) = filling.poll_next_unpin(cx)
                        {
                            return Poll::Ready(Next::Filled(chunk));
                        }
                        if let Some(asked) = credit.as_mut()
                            && let Poll::Ready(asked) = asked.poll_unpin(cx)
                        {
                            return Poll::Ready(Next::Heard(asked));
                        }
                        Poll::Pending
                    });
                    underway.await
                };
                match next {
                    Next::Heard(asked) => {
                        credit = None;
                        let asked = asked?;
                        let short = || io::Error::other("a credit is too short");
                        let (fields, rest) = Asked::read_from_prefix(&asked[..]).map_err(|_| short())?;
                        let words = rest.split_at_checked(fields.words.get() as usize);
                        let (words, rest) = words.ok_or_else(short)?;
                        let gone = rest.split_at_checked(4 * fields.gone.get() as usize);
                        let (gone, asked_label) = gone.ok_or_else(short)?;
                        let (asked_total, asked_offset) = (fields.total.get(), fields.offset.get());
                        let (asked_length, number) = (fields.length.get(), fields.slot.get());
                        if (asked_label, asked_total, asked_offset) != (label, total as u64, asked_to as u64) {
                            return Err(io::Error::other(Mismatch {
                                receiver: self.peer,
                                sent: (label.into(), total as u64),
                                asked: (asked_label.into(), asked_total, asked_offset),
                            }));
                        }
                        let block = self.block(&fields, words, gone, total)?;
                        // A block holds its whole transfer, and a twin a chunk of its length.
                        let most = match (block, number as usize >= SLOTS) {
                            (0, false) => CHUNK,
                            (0, true) => CARD_CHUNK,
                            _ => usize::MAX,
                        };
                        let length = asked_for(asked_length, most, total - asked_to)?;
                        heard = Some((asked_to, length, number, block));
                        asked_to += length;
                    }
                    Next::Filled(chunk) => filled.push_back(chunk?),
                    Next::Said(said) => {
                        word.set(None);
                        crossing = None;
                        let (number, slot, length) = said?;
                        self.free.borrow_mut()[number] = Some(slot);
                        self.payload.set(self.payload.get() + length as u64);
                        self.scope.sent(length);
                        #[cfg(feature = "fastrace")]
                        traced.moved(length);
                    }
                }
            }
        };
        let sent = self.guarded("sending to", chunks).await;
        #[cfg(feature = "fastrace")]
        traced.ended(&sent);
        sent
    }

    /// Receive the transfer `label` of exactly `bytes` into `landing`.
    ///
    /// Each chunk is asked for only once a slot is free for it, so no more is in flight than
    /// this end has room for, and a slot is lent only while nothing of this end holds it.
    /// Every failure, a wait past the deadline and a receive dropped part-way end the
    /// attempt.
    pub async fn receive(&self, label: &[u8], bytes: usize, landing: &mut impl Landing) -> io::Result<()> {
        #[cfg(feature = "fastrace")]
        let traced = tracing::Exchange::begin("gang.receive", &*self.scope, self.peer, "label", label, bytes);
        let _turn = self.receiving.acquire().await;
        #[cfg(feature = "fastrace")]
        traced.turned();
        let chunks = async {
            named(label)?;
            let slots = &self.inward.memory;
            let fabric = self.endpoint.transport() == Transport::Ofi;
            let on_card = self.inward.card.is_some() && landing.on_card(&self.inward);
            // A landing on this end's card may lend memory of it that the whole transfer
            // lands in. The first credit tells the sender what it has not heard of it.
            let mut block = match &self.lending {
                Some(_) if on_card && bytes > 0 => landing.block(&self.inward)?,
                _ => None,
            };
            if let Some(block) = &block {
                let words = block.fresh.as_ref().map_or(0, |(_, words)| words.len());
                if block.number == 0 || block.bytes < bytes || words > WORDS_MAX {
                    return Err(io::Error::other("a landing lends a block that no credit can name"));
                }
            }
            // The block that the credits name: the one the landing lends, until the first
            // chunk comes in its slot.
            let mut into = block.as_ref().map(|block| (block.number, block.bytes));
            // The chunks that are asked for and have not landed, in order: where each begins,
            // how long it is, the slot that is lent for it, and whether its twin or the
            // block is lent beside it.
            let mut lent = VecDeque::with_capacity(slots.slots());
            // Whether a chunk of this transfer has crossed in the twin of its slot or in the
            // block.
            let carded = Cell::new(false);
            // A transfer whose second chunk may be longer than a slot asks for its first chunk
            // alone: where that one crossed says how long the next may be, and a chunk that
            // is asked for before then is as short as a slot.
            let long = into.is_some() || (on_card && CARD_CHUNK > CHUNK && bytes > 2 * CHUNK);
            let (alone, mut landed) = (long, false);
            // Where the next chunk to ask for begins, and whether there is one. A transfer
            // of no bytes is one chunk of none.
            let (mut next, mut more) = (0, true);
            loop {
                // Ask for a chunk for every slot that is free, so that the peer fills the
                // next ones while one lands. With none on its way, wait for the slot that
                // something still holds of an earlier chunk.
                while more {
                    if alone && !landed && !lent.is_empty() {
                        break;
                    }
                    // A landing on this end's card that lends no block, or whose block the
                    // first chunk did not cross in, is lent the twin of every slot it is lent.
                    let twin = on_card && into.is_none();
                    // A chunk is longer than a slot once the peer's source has filled a twin
                    // for this transfer: the twin holds it, and its slot is lent beside it.
                    // The block is lent with the first chunk, and again with all that
                    // follows it as one chunk where the first crossed there.
                    let most = match into {
                        Some(_) if next > 0 => bytes,
                        None if twin && carded.get() => CARD_CHUNK,
                        _ => CHUNK,
                    };
                    let length = most.min(bytes - next);
                    let slot = match slots.try_acquire(length.min(CHUNK))? {
                        Some(slot) => slot,
                        None if !lent.is_empty() => break,
                        None => {
                            // No session ends this wait, so the scope's end does.
                            let freed = self.within(
                                "for a slot that a landing still holds",
                                slots.acquire_async(length.min(CHUNK)),
                            );
                            match select(pin!(freed), self.scope.ended()).await {
                                Either::Left((freed, _)) => freed?,
                                Either::Right((ended, _)) => return Err(ended),
                            }
                        }
                    };
                    let number = slots.number(&slot).expect("a slot of its own pool") as u32;
                    // What the sender has not heard of the block goes with the first credit:
                    // the descriptor is handed over before the credit that says so. So do
                    // the blocks this end let go of, whether or not this transfer has one.
                    let fresh = block.take().and_then(|block| block.fresh);
                    if let (Some((descriptor, _)), Some((doors, _))) = (&fresh, &self.lending) {
                        doors.hand(descriptor)?;
                    }
                    let gone: Vec<u32> = match &self.lending {
                        Some(_) if next == 0 => {
                            let mut gone = self.inward.gone.0.borrow_mut();
                            let told = gone.len().min(GONE_MAX);
                            gone.drain(..told).collect()
                        }
                        _ => Vec::new(),
                    };
                    let words = fresh.as_ref().map_or("", |(_, words)| words);
                    let fields = Asked {
                        total: U64::new(bytes as u64),
                        offset: U64::new(next as u64),
                        length: U64::new(length as u64),
                        slot: U32::new(if twin { number + SLOTS as u32 } else { number }),
                        block: U32::new(into.map_or(0, |(number, _)| number)),
                        lent: U64::new(fresh.as_ref().and(into).map_or(0, |(_, bytes)| bytes) as u64),
                        words: U16::new(words.len() as u16),
                        gone: U16::new(gone.len() as u16),
                    };
                    let mut credit = Vec::with_capacity(ASKED + words.len() + 4 * gone.len() + label.len());
                    credit.extend(fields.as_bytes());
                    credit.extend(words.as_bytes());
                    credit.extend(gone.iter().flat_map(|number| number.to_be_bytes()));
                    credit.extend(label);
                    // Chunks cross in the order of their credits and receives are matched in the
                    // order they were posted, so each chunk lands in the slot its credit names.
                    let slot = if fabric {
                        let posted = self.endpoint.post_recv(DATA, slot).map_err(|(error, _)| error);
                        Lent::Posted(self.within("to hand a slot to the fabric", posted).await?)
                    } else {
                        Lent::Slot(slot)
                    };
                    let asked = self.endpoint.send_tagged(CREDIT, credit).map(|(sent, _)| sent);
                    self.within("to ask for a chunk", asked).await?;
                    lent.push_back((next, length, slot, twin, into.is_some()));
                    next += length;
                    more = next < bytes;
                }
                let Some((offset, length, lent, twin, block)) = lent.pop_front() else {
                    return Ok(());
                };
                // What crosses comes in the order of the credits, so the next is this chunk.
                let taken = Cell::new(false);
                let chunk = Chunk {
                    route: self,
                    lent,
                    twin,
                    block,
                    length,
                    taken: &taken,
                    carded: &carded,
                    #[cfg(feature = "fastrace")]
                    traced: &traced,
                };
                landing.land(&self.inward, offset, chunk).await?;
                if !taken.get() {
                    return Err(io::Error::other("a landing left a chunk where it was"));
                }
                // A first chunk that came in its slot says that the sender writes nothing
                // into the block: the rest crosses as it does with none lent.
                if !carded.get() {
                    into = None;
                }
                self.payload.set(self.payload.get() + length as u64);
                self.scope.received(length);
                landed = true;
                #[cfg(feature = "fastrace")]
                traced.moved(length);
            }
        };
        let received = self.guarded("receiving from", chunks).await;
        #[cfg(feature = "fastrace")]
        traced.ended(&received);
        received
    }

    /// Check that the peer holds the same bytes under the name `what`: a digest of a plan,
    /// for one. Both ends call it in the same order. A peer that holds other bytes is
    /// [refused](super::Refusal), and the attempt ends.
    pub async fn agree(&self, what: &str, ours: &[u8]) -> io::Result<()> {
        #[cfg(feature = "fastrace")]
        let traced = {
            let (what, bytes) = (what.as_bytes(), ours.len());
            tracing::Exchange::begin("gang.agree", &*self.scope, self.peer, "what", what, bytes)
        };
        let _turn = self.agreeing.acquire().await;
        #[cfg(feature = "fastrace")]
        traced.turned();
        let compared = async {
            if ours.len() > AGREE_MAX {
                return Err(io::Error::other(format!("the {what} is too long to agree on")));
            }
            let said = self.endpoint.say(AGREE, ours.to_vec());
            let heard = self.endpoint.hear(AGREE, Vec::with_capacity(AGREE_MAX));
            let both = self.within("to agree", join(said, heard).map(Ok));
            #[cfg(feature = "fastrace")]
            let both = traced.waiting(both);
            let ((said, _), (heard, theirs)) = both.await?;
            said?;
            heard?;
            if *theirs != *ours {
                let (here, there) = (self.scope.here(), self.scope.there(self.peer));
                return Err(refuse(format!("{there} holds another {what} than {here}")));
            }
            Ok(())
        };
        let agreed = self.guarded("agreeing with", compared).await;
        #[cfg(feature = "fastrace")]
        traced.ended(&agreed);
        agreed
    }

    /// Tell the peer that the pass `pass` begins under the span `above`, with `note`, which
    /// is no longer than [`NOTE_MAX`].
    pub(super) async fn announce(&self, pass: u64, above: &Above, note: &[u8]) -> io::Result<()> {
        let told = async {
            let begun = Begun {
                pass: U64::new(pass),
                above: above.0,
            };
            let mut begin = Vec::with_capacity(BEGIN.len() + size_of::<Begun>() + note.len());
            begin.extend(BEGIN);
            begin.extend(begun.as_bytes());
            begin.extend(note);
            let sent = self.endpoint.say(CONTROL, begin).map(|(sent, _)| sent);
            self.within("to announce a pass", sent).await
        };
        self.guarded("announcing a pass to", told).await
    }

    /// Say goodbye and wait for the peer's.
    pub(super) async fn farewell(&self) -> io::Result<()> {
        let goodbye = self.goodbye.take();
        let parted = async {
            let goodbye = goodbye.ok_or_else(|| io::Error::other("goodbye was said before"))?;
            self.endpoint.say(CONTROL, GOODBYE.to_vec()).await.0?;
            let early = |_| io::Error::other("the session ended before its goodbye");
            self.within("for its goodbye", goodbye.map_err(early)).await
        };
        self.guarded("parting from", parted).await
    }

    /// Run one exchange with the peer. Its failure, or its future dropped before it ends,
    /// ends what the route answers to: the session is then part-way through and carries
    /// nothing more.
    async fn guarded<T>(&self, doing: &'static str, exchange: impl Future<Output = io::Result<T>>) -> io::Result<T> {
        struct Underway<'a>(&'a Route, &'static str, bool);
        impl Drop for Underway<'_> {
            fn drop(&mut self) {
                let Self(route, doing, ended) = self;
                if !*ended {
                    let (here, there) = (route.scope.here(), route.scope.there(route.peer));
                    route.scope.poison(&format!("{here} gave up {doing} {there}"));
                }
            }
        }
        self.scope.check()?;
        let mut underway = Underway(self, doing, false);
        let outcome = exchange.await;
        underway.2 = true;
        outcome.map_err(|error| {
            let typed = error
                .get_ref()
                .is_some_and(|inner| inner.is::<Mismatch>() || inner.is::<super::Refusal>());
            let error = if typed {
                error
            } else {
                let (here, there) = (self.scope.here(), self.scope.there(self.peer));
                io::Error::new(error.kind(), format!("{here} {doing} {there}: {error}"))
            };
            self.scope.failed(error)
        })
    }

    /// Bound a wait on the peer by the deadline of what the route answers to, when it has one.
    /// The deadline counts the time this process runs, as every deadline of a pass
    /// [does](within).
    pub(super) async fn within<T>(&self, what: &str, wait: impl Future<Output = io::Result<T>>) -> io::Result<T> {
        let started = Instant::now();
        let Some(deadline) = self.scope.deadline() else {
            self.scope.moved();
            let outcome = wait.await;
            if outcome.is_ok() {
                self.scope.moved();
            }
            return outcome;
        };
        // A member that begins a wait has come out of what it computed before it, so the wait
        // is counted apart from that: each has the deadline of its own.
        self.scope.moved();
        let mut wait = pin!(wait);
        let away = || self.scope.away();
        let before = away();
        let mut outcome = within(away, deadline, wait.as_mut()).await;
        if outcome.is_none() {
            // The deadline also ran while this thread was busy elsewhere, in a kernel of its
            // own for one. What it waits for may sit unread in the socket, so now that the
            // thread is free the wait gets a short while more.
            let grace = (deadline / 8).min(Duration::from_millis(250));
            outcome = within(away, grace, wait).await;
        }
        let Some(outcome) = outcome else {
            let stopped = away().saturating_sub(before);
            let waited = started.elapsed().saturating_sub(stopped);
            let stopped = match stopped {
                Duration::ZERO => String::new(),
                stopped => format!(", and did not run for {stopped:?} besides"),
            };
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                format!("it waited {waited:?} {what}{stopped}"),
            ));
        };
        // A wait on the peer that ends well is a sign that this member is not stuck.
        if outcome.is_ok() {
            self.scope.moved();
        }
        outcome
    }
}

impl Drop for Route {
    fn drop(&mut self) {
        self.watcher.abort();
    }
}

/// Tell whoever reads this process's standard error that two ends on one address share no
/// memory, once for the process: their transfers are slower than where they run allows, and
/// nothing else would show it.
fn slower(here: &str, there: &str, why: &str) {
    static SAID: Once = Once::new();
    SAID.call_once(|| {
        let line = format!(
            "clumsy gang: {here} and {there} are joined by one address and share no memory, so their chunks cross as \
             bytes: {why}\n"
        );
        let _ = io::stderr().write_all(line.as_bytes());
    });
}

/// Tell whoever reads this process's standard error that two ends that share their slots and
/// set out to lend each other memory of their cards could not, once for the process: a chunk
/// between their cards passes through host memory, and nothing else would show it.
fn unlinked(here: &str, there: &str, why: &str) {
    static SAID: Once = Once::new();
    SAID.call_once(|| {
        let line = format!(
            "clumsy gang: {here} and {there} share their slots and their cards lend each other no memory, so their \
             chunks cross in host memory: {why}\n"
        );
        let _ = io::stderr().write_all(line.as_bytes());
    });
}

/// Tell whoever reads this process's standard error that this end set out to borrow a block
/// of the other end's card and could not, once for the process, whatever block and pair it
/// was: what lands in such a block crosses in the slots and in the memory the two cards lent
/// each other when they linked, and nothing else would show it.
fn unborrowed(here: &str, there: &str, why: &str) {
    static SAID: Once = Once::new();
    SAID.call_once(|| {
        let line = format!(
            "clumsy gang: the card of {here} does not reach a block that {there} lent it, so what lands there crosses \
             in their slots and in the memory their cards lent each other before: {why}\n"
        );
        let _ = io::stderr().write_all(line.as_bytes());
    });
}

/// Take the passes the peer announces until its goodbye. A session that ends without one ends
/// what the route answers to, whether or not anything waits on it at the time.
async fn watch(endpoint: Rc<TaggedEndpoint>, scope: Rc<dyn Scope>, peer: u32, heard: oneshot::Sender<()>) {
    let cause = loop {
        let space = Vec::with_capacity(BEGIN.len() + size_of::<Begun>() + NOTE_MAX);
        let (read, said) = endpoint.hear(CONTROL, space).await;
        if let Err(error) = read {
            let there = scope.there(peer);
            break format!("the session with {there} ended before its goodbye: {error}");
        }
        if said == GOODBYE {
            scope.part();
            // Nobody waits for it yet when this member has more to do.
            let _ = heard.send(());
            return;
        }
        let begun = said.strip_prefix(BEGIN).map(Begun::read_from_prefix);
        let Some(Ok((begun, note))) = begun else {
            break format!("{} said something no route knows", scope.there(peer));
        };
        let pass = Announced {
            pass: begun.pass.get(),
            from: peer,
            note: note.into(),
        };
        scope.announce(pass, Above(begun.above));
    };
    scope.poison(&cause);
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::{
        super::slots::plain,
        *,
    };
    use crate::{
        net::TcpListener,
        tagged::Transport,
        time::{
            sleep,
            timeout,
        },
    };
    use futures_util::future::{
        try_join,
        try_join4,
    };
    use socket2::SockRef;

    async fn session() -> io::Result<(TcpStream, TcpStream)> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let called = listener.local_addr()?;
        let (caller, (answerer, _)) = try_join(TcpStream::connect(called), listener.accept()).await?;
        caller.set_nodelay(true)?;
        answerer.set_nodelay(true)?;
        Ok((caller, answerer))
    }

    /// A session whose sockets hold less than a chunk between them, however much room a socket
    /// of this host begins with: a word that carries a chunk has not crossed before the other
    /// end has read some of it.
    fn narrow() -> io::Result<(TcpStream, TcpStream)> {
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let caller = std::net::TcpStream::connect(listener.local_addr()?)?;
        let (answerer, _) = listener.accept()?;
        for end in [&caller, &answerer] {
            let socket = SockRef::from(end);
            socket.set_send_buffer_size(CHUNK / 16)?;
            socket.set_recv_buffer_size(CHUNK / 16)?;
            end.set_nodelay(true)?;
        }
        Ok((TcpStream::from_std(caller)?, TcpStream::from_std(answerer)?))
    }

    fn end() -> Rc<Shared> {
        Rc::new(Shared::alone())
    }

    /// The two ends of a route that `choice` lets share, with their chunks in the session
    /// where they do not.
    async fn pair(choice: RouteChoice) -> io::Result<(Route, Route)> {
        pair_over(choice, TransportChoice::Tcp).await
    }

    /// The two ends of a route that `choice` lets share, with their chunks over `transport`
    /// where they do not.
    async fn pair_over(choice: RouteChoice, transport: TransportChoice) -> io::Result<(Route, Route)> {
        let (caller, answerer) = session().await?;
        let (here, there) = try_join(
            Route::over(end(), 1, caller, choice, transport, CardChoice::Linked, None),
            Route::over(end(), 0, answerer, choice, transport, CardChoice::Linked, None),
        )
        .await?;
        for route in [&here, &there] {
            assert_eq!(route.staged().is_none(), choice == RouteChoice::Shared);
        }
        Ok((here, there))
    }

    /// Whether `error` turns its member away for good, which no other attempt mends.
    fn refused(error: &io::Error) -> bool {
        error.get_ref().is_some_and(|inner| inner.is::<super::super::Refusal>())
    }

    /// The builds are compared whether or not the pair shares its slots: a pair that shares
    /// today is one that may not tomorrow.
    #[test]
    fn ends_built_for_two_transports_refuse_each_other() -> io::Result<()> {
        crate::block_on(async {
            for choice in [RouteChoice::Shared, RouteChoice::Staged] {
                let (caller, answerer) = session().await?;
                let (stream, fabric) = join(
                    Route::over(end(), 1, caller, choice, TransportChoice::Tcp, CardChoice::Linked, None),
                    Route::over(
                        end(),
                        0,
                        answerer,
                        choice,
                        TransportChoice::Ofi,
                        CardChoice::Linked,
                        None,
                    ),
                )
                .await;
                for refusal in [stream.err(), fabric.err()] {
                    let refusal = refusal.expect("two ends that carry their chunks differently opened a route");
                    assert!(refused(&refusal), "{refusal}, {choice:?}");
                    let said = refusal.to_string();
                    assert!(said.contains("Tcp") && said.contains("Ofi"), "{said}");
                }
            }
            Ok(())
        })
    }

    /// Two ends built for a fabric that cannot open one between them are turned away for good:
    /// another attempt would meet the same two builds, and neither end takes its stream instead.
    #[test]
    fn ends_with_no_fabric_in_common_are_refused() -> io::Result<()> {
        crate::block_on(async {
            let (caller, answerer) = session().await?;
            // The other end says it was built for a fabric, and then offers none.
            let bare = async {
                agree(&answerer, RouteChoice::Staged, CardChoice::Linked, None).await?;
                carried(&answerer, TransportChoice::Ofi).await?;
                io::Result::Ok(TaggedEndpoint::open(answerer, Policy::TcpOnly).await)
            };
            let route = Route::over(
                end(),
                1,
                caller,
                RouteChoice::Staged,
                TransportChoice::Ofi,
                CardChoice::Linked,
                None,
            );
            let (route, bare) = join(route, bare).await;
            let refusal = route.err().expect("a route opened over a fabric that one end has not");
            assert!(refused(&refusal), "{refusal}");
            assert!(refusal.to_string().contains("none joins them"), "{refusal}");
            let bare = bare?
                .err()
                .expect("an end that offered no fabric took its stream instead");
            assert_eq!(bare.kind(), io::ErrorKind::Unsupported, "{bare}");
            Ok(())
        })
    }

    /// The fabric is for the chunks of a pair that carries bytes. A pair that shares its
    /// slots has none to carry, and opens no endpoint whatever its build chose.
    #[test]
    fn a_pair_that_shares_its_slots_opens_no_endpoint() -> io::Result<()> {
        crate::block_on(async {
            let (here, there) = pair_over(RouteChoice::Shared, TransportChoice::Ofi).await?;
            for route in [&here, &there] {
                assert_eq!(route.endpoint.transport(), Transport::Tcp);
                assert!(route.fabric().is_none());
            }
            let (out, mut landed) = (payload(CHUNK + 1, 3), HostLanding::new(CHUNK + 1));
            try_join(
                here.send(b"shared", &out),
                there.receive(b"shared", out.len(), &mut landed),
            )
            .await?;
            assert_eq!(landed.into_bytes(), out);
            Ok(())
        })
    }

    /// A pair that shares no slots and was built for a fabric: each chunk crosses it into the
    /// slot its credit names, both ways at once, and the goodbye crosses the stream.
    #[test]
    #[ignore = "requires libfabric with FI_TAGGED and FI_WAIT_FD"]
    fn transfers_of_every_length_cross_a_fabric() -> io::Result<()> {
        crate::run(async {
            let (out, back) = (payload(9 * CHUNK + 5, 1), payload(9 * CHUNK + 5, 2));
            let (here, there) = pair_over(RouteChoice::Staged, TransportChoice::Ofi).await?;
            for route in [&here, &there] {
                assert_eq!(route.endpoint.transport(), Transport::Ofi);
                assert!(route.fabric().is_some());
            }
            for (round, bytes) in [0, 1, CHUNK - 1, CHUNK, CHUNK + 1, 9 * CHUNK + 5]
                .into_iter()
                .enumerate()
            {
                let (out, back) = (&out[..bytes], &back[..bytes]);
                let (mut landed, mut returned) = (HostLanding::new(bytes), HostLanding::new(bytes));
                let label = [round as u8];
                try_join4(
                    here.send(&label, &out),
                    there.receive(&label, bytes, &mut landed),
                    there.send(&label, &back),
                    here.receive(&label, bytes, &mut returned),
                )
                .await?;
                assert!(landed.into_bytes() == out, "{bytes} bytes out");
                assert!(returned.into_bytes() == back, "{bytes} bytes back");
            }
            try_join(here.farewell(), there.farewell()).await?;
            Ok(())
        })
    }

    fn payload(bytes: usize, salt: u32) -> Vec<u8> {
        let byte = |at: u32| (at.wrapping_add(salt).wrapping_mul(2_654_435_761) >> 24) as u8;
        (0..bytes as u32).map(byte).collect()
    }

    #[test]
    fn transfers_of_every_length_cross_both_ways_in_memory_and_in_the_session() -> io::Result<()> {
        crate::block_on(async {
            // Keep an unrelated local pool full throughout both directions.
            let local = ReadBuffers::regions(2 * CHUNK, CHUNK)?;
            let mut source = local.acquire(CHUNK)?;
            let mut destination = local.acquire(CHUNK)?;
            assert!(local.try_acquire(1)?.is_none());
            let (out, back) = (payload(9 * CHUNK + 5, 1), payload(9 * CHUNK + 5, 2));
            for choice in [RouteChoice::Shared, RouteChoice::Staged] {
                let (here, there) = pair(choice).await?;
                assert_eq!(here.inward.slots().allocations().count(), 1);
                assert_eq!(here.host_staging_bytes(), 32 << 20);
                assert!(!here.outward.slots().owns(&source));
                for (round, bytes) in [0, 1, CHUNK - 1, CHUNK, CHUNK + 1, 9 * CHUNK + 5]
                    .into_iter()
                    .enumerate()
                {
                    let (out, back) = (&out[..bytes], &back[..bytes]);
                    let (mut landed, mut returned) = (HostLanding::new(bytes), HostLanding::new(bytes));
                    let label = [round as u8];
                    source.as_bytes_mut().fill(round as u8);
                    let (crossing, copied) = futures_util::future::join(
                        try_join4(
                            here.send(&label, &out),
                            there.receive(&label, bytes, &mut landed),
                            there.send(&label, &back),
                            here.receive(&label, bytes, &mut returned),
                        ),
                        crate::transfer(source, destination),
                    )
                    .await;
                    crossing?;
                    copied.result?;
                    (source, destination) = (copied.source, copied.destination);
                    assert_eq!(destination.as_bytes(), source.as_bytes());
                    assert!(landed.into_bytes() == out, "{bytes} bytes out, {choice:?}");
                    assert!(returned.into_bytes() == back, "{bytes} bytes back, {choice:?}");
                }
                assert_eq!(local.stats().free_bytes, 0);
                // Every slot is where a later transfer finds it.
                for route in [&here, &there] {
                    assert_eq!(route.inward.memory.stats().checked_out, 0);
                    assert!(route.free.borrow().iter().all(Option::is_some));
                }
            }
            Ok(())
        })
    }

    #[test]
    fn what_is_set_up_for_a_lane_is_made_once_and_its_slots_lend_nothing() -> io::Result<()> {
        crate::block_on(async {
            let (here, _there) = pair(RouteChoice::Shared).await?;
            let lane = &here.inward;
            let made = Cell::new(0);
            let make = |key: u32| {
                made.set(made.get() + 1);
                io::Result::Ok(key)
            };
            let first = lane.kept(|kept: &u32| *kept == 7, || make(7))?;
            let again = lane.kept(|kept: &u32| *kept == 7, || make(7))?;
            let other = lane.kept(|kept: &u32| *kept == 8, || make(8))?;
            assert!(Rc::ptr_eq(&first, &again) && *other == 8 && made.get() == 2);
            // Another type is another thing, and a set-up that fails leaves nothing behind.
            assert_eq!(*lane.kept(|_: &u64| true, || io::Result::Ok(9u64))?, 9);
            let failed = lane.kept(|_: &i8| true, || Err::<i8, _>(io::Error::other("no")));
            assert!(failed.is_err() && *lane.kept(|_: &i8| true, || io::Result::Ok(1i8))? == 1);
            // The slots are the lane's own memory, and none of them is acquired through it.
            assert_eq!(lane.slots().slots(), here.inward.memory.slots());
            assert!(lane.slots().try_acquire(1)?.is_none());
            let lease = here.inward.memory.acquire(1)?;
            assert!(lane.slots().owns(&lease) && lane.number(&lease).is_some());
            Ok(())
        })
    }

    #[test]
    fn an_end_that_would_share_carries_bytes_with_one_that_shares_none() -> io::Result<()> {
        crate::block_on(async {
            let (caller, answerer) = session().await?;
            let (here, there) = try_join(
                Route::over(
                    end(),
                    1,
                    caller,
                    RouteChoice::Shared,
                    TransportChoice::Tcp,
                    CardChoice::Linked,
                    None,
                ),
                Route::over(
                    end(),
                    0,
                    answerer,
                    RouteChoice::Staged,
                    TransportChoice::Tcp,
                    CardChoice::Linked,
                    None,
                ),
            )
            .await?;
            assert!(
                here.staged()
                    .is_some_and(|why| why.contains("the other end shares none"))
            );
            assert!(there.staged().is_some());
            let bytes = 2 * CHUNK + 3;
            let (out, back) = (payload(bytes, 5), payload(bytes, 6));
            let (mut landed, mut returned) = (HostLanding::new(bytes), HostLanding::new(bytes));
            try_join4(
                here.send(b"out", &out),
                there.receive(b"out", bytes, &mut landed),
                there.send(b"back", &back),
                here.receive(b"back", bytes, &mut returned),
            )
            .await?;
            assert!(landed.into_bytes() == out && returned.into_bytes() == back);
            Ok(())
        })
    }

    /// Each length finds the memory of the longer one before it: a slot on a route that
    /// shares them or hands them to a fabric, and what the session kept of a frame on one
    /// that does neither.
    async fn shorter_after_longer(here: &Route, there: &Route, over: &str) -> io::Result<()> {
        for (round, bytes) in [CHUNK, CHUNK - CHUNK / 4, CHUNK / 4, 1].into_iter().enumerate() {
            let out = payload(bytes, 7 + round as u32);
            let mut landed = HostLanding::new(bytes);
            let label = [b'l', round as u8];
            try_join(here.send(&label, &out), there.receive(&label, bytes, &mut landed)).await?;
            assert!(landed.into_bytes() == out, "{bytes} bytes, {over}");
        }
        Ok(())
    }

    #[test]
    fn a_shorter_transfer_after_a_longer_one_carries_only_its_own_bytes() -> io::Result<()> {
        crate::block_on(async {
            for choice in [RouteChoice::Shared, RouteChoice::Staged] {
                let (here, there) = pair(choice).await?;
                shorter_after_longer(&here, &there, &format!("{choice:?}")).await?;
            }
            Ok(())
        })
    }

    /// The two ends of a route between two members that each run on a card, for which a
    /// lender of plain memory stands.
    async fn carded() -> io::Result<(Route, Route)> {
        let (caller, answerer) = session().await?;
        let lender = || Some(Rc::new(plain::Plain::default()) as Rc<dyn Lender>);
        let (choice, transport) = (RouteChoice::Shared, TransportChoice::Tcp);
        try_join(
            Route::over(end(), 1, caller, choice, transport, CardChoice::Linked, lender()),
            Route::over(end(), 0, answerer, choice, transport, CardChoice::Linked, lender()),
        )
        .await
    }

    /// The twin of the slot numbered `number` in the card memory of `lane`.
    fn twin(lane: &Lane, number: usize) -> io::Result<ReadBuffer> {
        let memory = lane.card::<ReadBuffers>().expect("a lane between two cards");
        Ok(plain::whole(&memory)?.swap_remove(number))
    }

    /// Bytes on a card. A chunk that fills its slot goes into the twin wherever one was
    /// lent, a shorter one is kept off the card as a source may, and how many went into
    /// twins and how many into slots is counted.
    struct OnCard<'a>(&'a [u8], Cell<(usize, usize)>);

    impl Source for OnCard<'_> {
        fn bytes(&self) -> usize {
            self.0.len()
        }

        async fn fill(&self, lane: &Lane, offset: usize, slot: ReadBuffer) -> io::Result<ReadBuffer> {
            let (twins, slots) = self.1.get();
            self.1.set((twins, slots + 1));
            self.0.fill(lane, offset, slot).await
        }

        async fn fill_card(&self, lane: &Lane, offset: usize, number: usize, length: usize) -> io::Result<bool> {
            if length < CHUNK {
                return Ok(false);
            }
            let (twins, slots) = self.1.get();
            self.1.set((twins + 1, slots));
            let mut twin = twin(lane, number)?;
            twin.as_bytes_mut()[..length].copy_from_slice(&self.0[offset..offset + length]);
            Ok(true)
        }
    }

    /// Lands on a card: takes each chunk from where it crossed, and counts the twins.
    struct OntoCard(Vec<u8>, usize);

    impl Landing for OntoCard {
        fn on_card(&self, lane: &Lane) -> bool {
            lane.card::<ReadBuffers>().is_some()
        }

        async fn land(&mut self, lane: &Lane, offset: usize, chunk: Chunk<'_>) -> io::Result<()> {
            let length = chunk.len();
            assert_eq!(offset, self.0.len());
            match chunk.crossed().await? {
                Crossed::Slot(slot) => self.0.extend_from_slice(&slot.as_bytes()[..length]),
                Crossed::Card(slot) => {
                    self.1 += 1;
                    let twin = twin(lane, lane.number(&slot).unwrap())?;
                    self.0.extend_from_slice(&twin.as_bytes()[..length]);
                }
                Crossed::Block => panic!("a landing that lends no block is handed a chunk in one"),
            }
            Ok(())
        }
    }

    /// Bytes on a card whose source writes them into the block of their landing, as far as
    /// `takes` says for a chunk of that length, and counts the chunks it wrote into a block
    /// and into slots.
    struct IntoBlocks<'a>(&'a [u8], fn(usize) -> bool, Cell<(usize, usize)>);

    impl Source for IntoBlocks<'_> {
        fn bytes(&self) -> usize {
            self.0.len()
        }

        async fn fill(&self, lane: &Lane, offset: usize, slot: ReadBuffer) -> io::Result<ReadBuffer> {
            let (blocks, slots) = self.2.get();
            self.2.set((blocks, slots + 1));
            self.0.fill(lane, offset, slot).await
        }

        async fn fill_block(&self, lane: &Lane, offset: usize, number: u32, length: usize) -> io::Result<bool> {
            if !(self.1)(length) {
                return Ok(false);
            }
            let (blocks, slots) = self.2.get();
            self.2.set((blocks + 1, slots));
            let memory = lane.block::<ReadBuffers>(number).expect("a block this end borrowed");
            let mut block = plain::whole(&memory)?.swap_remove(0);
            block.as_bytes_mut()[offset..offset + length].copy_from_slice(&self.0[offset..offset + length]);
            Ok(true)
        }
    }

    /// A block of plain memory as a landing lends it, for a transfer of up to `bytes`.
    struct Lends {
        number: u32,
        bytes: usize,
        memory: Rc<dyn Any>,
        fresh: Option<(Descriptor, Box<str>)>,
        /// How many chunks were where they land, how many came in a slot and how many in
        /// the twin of one.
        crossed: (usize, usize, usize),
    }

    impl Lends {
        fn new(number: u32, bytes: usize) -> io::Result<Self> {
            // Plain memory is lent in whole pages.
            let bytes = bytes.next_multiple_of(CHUNK);
            let (memory, descriptor, words) = plain::Plain::default().lend(bytes, 1)?;
            Ok(Self {
                number,
                bytes,
                memory,
                fresh: Some((descriptor, words)),
                crossed: (0, 0, 0),
            })
        }

        /// The first `bytes` bytes of the block.
        fn landed(&self, bytes: usize) -> io::Result<Vec<u8>> {
            let memory = self.memory.downcast_ref().expect("plain memory");
            Ok(plain::whole(memory)?[0].as_bytes()[..bytes].to_vec())
        }
    }

    impl Landing for Lends {
        fn on_card(&self, lane: &Lane) -> bool {
            lane.card::<ReadBuffers>().is_some()
        }

        fn block(&mut self, _: &Lane) -> io::Result<Option<Block>> {
            Ok(Some(Block {
                number: self.number,
                bytes: self.bytes,
                fresh: self.fresh.take(),
            }))
        }

        async fn land(&mut self, lane: &Lane, offset: usize, chunk: Chunk<'_>) -> io::Result<()> {
            let length = chunk.len();
            let crossed = chunk.crossed().await?;
            let memory = self.memory.downcast_ref().expect("plain memory");
            let mut block = plain::whole(memory)?.swap_remove(0);
            let into = &mut block.as_bytes_mut()[offset..offset + length];
            match crossed {
                Crossed::Block => self.crossed.0 += 1,
                Crossed::Slot(slot) => {
                    self.crossed.1 += 1;
                    into.copy_from_slice(&slot.as_bytes()[..length]);
                }
                Crossed::Card(slot) => {
                    self.crossed.2 += 1;
                    let twin = twin(lane, lane.number(&slot).unwrap())?;
                    into.copy_from_slice(&twin.as_bytes()[..length]);
                }
            }
            Ok(())
        }
    }

    /// A transfer whose landing lends a block and whose source writes there is where it
    /// lands after two chunks, the first no longer than a slot and the second all the rest,
    /// and the block serves the next transfer with nothing handed over again.
    #[test]
    fn a_transfer_lands_in_the_block_its_landing_lends() -> io::Result<()> {
        crate::block_on(async {
            let (here, there) = carded().await?;
            let bytes = payload(CARD_CHUNK + 3 * CHUNK + 5, 11);
            let mut landing = Lends::new(7, bytes.len())?;
            for round in 0..2 {
                let source = IntoBlocks(&bytes[round..], |_| true, Cell::default());
                let label = [b'b', round as u8];
                landing.crossed = (0, 0, 0);
                try_join(
                    here.send(&label, &source),
                    there.receive(&label, source.0.len(), &mut landing),
                )
                .await?;
                assert!(landing.landed(source.0.len())? == source.0);
                assert_eq!((source.2.get(), landing.crossed), ((2, 0), (2, 0, 0)));
                assert!(landing.fresh.is_none());
            }
            let crossed = (2 * bytes.len() - 1) as u64;
            assert_eq!((here.card_bytes(), there.card_bytes()), (crossed, crossed));
            // Only the end that received them counts them as bytes that were where they land.
            assert_eq!((here.block_bytes(), there.block_bytes()), (0, crossed));
            // A transfer that a slot holds is one chunk.
            let source = IntoBlocks(&bytes[..CHUNK - 1], |_| true, Cell::default());
            try_join(
                here.send(b"short", &source),
                there.receive(b"short", CHUNK - 1, &mut landing),
            )
            .await?;
            assert!(landing.landed(CHUNK - 1)? == source.0);
            assert_eq!((source.2.get(), landing.crossed), ((1, 0), (3, 0, 0)));
            Ok(())
        })
    }

    /// A source that writes no block fills the slots, and its chunks land in the block the
    /// way they cross without one: none of them is longer than a slot.
    #[test]
    fn a_source_that_writes_no_block_lands_there_through_the_slots() -> io::Result<()> {
        crate::block_on(async {
            let (here, there) = carded().await?;
            let bytes = payload(3 * CHUNK + 5, 12);
            let mut landing = Lends::new(1, bytes.len())?;
            try_join(
                here.send(b"host", &&bytes[..]),
                there.receive(b"host", bytes.len(), &mut landing),
            )
            .await?;
            assert!(landing.landed(bytes.len())? == bytes);
            assert_eq!(landing.crossed, (0, 4, 0));
            // The sender borrowed the block all the same, and the next source writes there.
            let source = IntoBlocks(&bytes, |_| true, Cell::default());
            try_join(
                here.send(b"card", &source),
                there.receive(b"card", bytes.len(), &mut landing),
            )
            .await?;
            assert_eq!((source.2.get(), landing.crossed), ((2, 0), (2, 4, 0)));
            let total = 2 * bytes.len() as u64;
            assert_eq!((here.payload_bytes(), there.payload_bytes()), (total, total));
            assert_eq!(
                (here.card_bytes(), there.card_bytes()),
                (bytes.len() as u64, bytes.len() as u64)
            );
            Ok(())
        })
    }

    /// The sender lets go of a block with the first credit after the receiver said that it
    /// has, whatever that transfer lands in, and a credit that names the block after that
    /// ends the send.
    #[test]
    fn a_block_the_receiver_let_go_of_is_lent_no_more() -> io::Result<()> {
        crate::block_on(async {
            let (here, there) = carded().await?;
            let bytes = payload(CHUNK + 5, 13);
            let held = |number| here.outward.block::<ReadBuffers>(number).is_some();
            let mut first = Lends::new(1, bytes.len())?;
            let mut second = Lends::new(2, bytes.len())?;
            let source = IntoBlocks(&bytes, |_| true, Cell::default());
            try_join(
                here.send(b"one", &source),
                there.receive(b"one", bytes.len(), &mut first),
            )
            .await?;
            try_join(
                here.send(b"two", &source),
                there.receive(b"two", bytes.len(), &mut second),
            )
            .await?;
            assert!(held(1) && held(2));
            // A transfer that lands in host memory tells of the one.
            there.inward.gone().say(1);
            let mut host = HostLanding::new(bytes.len());
            try_join(
                here.send(b"host", &source),
                there.receive(b"host", bytes.len(), &mut host),
            )
            .await?;
            assert!(host.into_bytes() == bytes);
            assert!(!held(1) && held(2));
            assert!(there.inward.gone.0.borrow().is_empty());
            // One that lands in a block tells of the other, and of no more than a credit
            // carries: the last of these waits for the next transfer.
            there.inward.gone().say(2);
            (0..GONE_MAX as u32).for_each(|number| there.inward.gone().say(100 + number));
            let mut third = Lends::new(3, bytes.len())?;
            try_join(
                here.send(b"three", &source),
                there.receive(b"three", bytes.len(), &mut third),
            )
            .await?;
            assert!(third.landed(bytes.len())? == bytes);
            assert!(!held(2) && held(3));
            assert_eq!(*there.inward.gone.0.borrow(), [99 + GONE_MAX as u32]);
            let (sent, _) = join(
                here.send(b"again", &source),
                there.receive(b"again", bytes.len(), &mut first),
            )
            .await;
            let error = sent.unwrap_err();
            assert!(
                error.to_string().contains("a credit names block 1, which is not lent"),
                "{error}"
            );
            // The number that waited went with the first credit of that transfer.
            assert!(there.inward.gone.0.borrow().is_empty());
            Ok(())
        })
    }

    /// Lends and borrows the twins of a pair, and reaches no block.
    #[derive(Default)]
    struct NoBlocks(plain::Plain);

    impl Lender for NoBlocks {
        fn lend(&self, slot_bytes: usize, slots: usize) -> io::Result<(Rc<dyn Any>, Descriptor, Box<str>)> {
            self.0.lend(slot_bytes, slots)
        }

        fn borrow(
            &self,
            descriptor: Descriptor,
            words: &str,
            slot_bytes: usize,
            slots: usize,
        ) -> io::Result<Rc<dyn Any>> {
            if slots == 1 {
                return Err(io::Error::other("the card maps no more"));
            }
            self.0.borrow(descriptor, words, slot_bytes, slots)
        }

        fn write<'a>(
            &'a self,
            borrowed: &'a Rc<dyn Any>,
            at: usize,
            bytes: Box<[u8]>,
        ) -> super::super::CardWait<'a, ()> {
            self.0.write(borrowed, at, bytes)
        }

        fn read<'a>(&'a self, lent: &'a Rc<dyn Any>, at: usize, bytes: usize) -> super::super::CardWait<'a, Box<[u8]>> {
            self.0.read(lent, at, bytes)
        }
    }

    /// A sender whose card does not reach a block it is lent fills the slot that is lent
    /// beside it, and the rest of the transfer crosses in the twins as it does with no block
    /// lent: this time and every time the block is named again.
    #[test]
    fn a_block_the_sender_cannot_borrow_leaves_its_transfers_in_the_twins() -> io::Result<()> {
        crate::block_on(async {
            let (caller, answerer) = session().await?;
            let (choice, transport) = (RouteChoice::Shared, TransportChoice::Tcp);
            let (near, far): (Rc<dyn Lender>, Rc<dyn Lender>) =
                (Rc::<NoBlocks>::default(), Rc::<plain::Plain>::default());
            let (here, there) = try_join(
                Route::over(end(), 1, caller, choice, transport, CardChoice::Linked, Some(near)),
                Route::over(end(), 0, answerer, choice, transport, CardChoice::Linked, Some(far)),
            )
            .await?;
            assert!(here.apart().is_none() && there.apart().is_none());
            let bytes = payload((1 + SLOTS) * CHUNK + CARD_CHUNK + 5, 15);
            let mut landing = Lends::new(1, bytes.len())?;
            for (round, label) in [b"first", b"again"].into_iter().enumerate() {
                let source = OnCard(&bytes, Cell::default());
                landing.crossed = (0, 0, 0);
                try_join(
                    here.send(label, &source),
                    there.receive(label, bytes.len(), &mut landing),
                )
                .await?;
                assert!(landing.landed(bytes.len())? == bytes, "round {round}");
                // Nothing is where it lands. The first chunk came in its slot. A chunk as
                // long as a slot followed in the twin of every slot, which is all the
                // receiver asks for until one has come in a twin, then one as long as a
                // twin, and the last few bytes in a slot, as a source may keep them.
                assert_eq!((source.1.get(), landing.crossed), ((SLOTS + 1, 2), (0, 2, SLOTS + 1)));
                assert!(here.outward.block::<ReadBuffers>(1).is_none());
            }
            Ok(())
        })
    }

    /// A chunk longer than a slot has no slot to cross in, so a source that wrote the first
    /// chunk into a block and writes no more there ends its send.
    #[test]
    fn a_source_that_leaves_its_block_for_a_long_chunk_ends_the_send() -> io::Result<()> {
        crate::block_on(async {
            let (here, there) = carded().await?;
            let bytes = payload(3 * CHUNK, 14);
            let mut landing = Lends::new(1, bytes.len())?;
            let source = IntoBlocks(&bytes, |length| length <= CHUNK, Cell::default());
            let received = there.receive(b"label", bytes.len(), &mut landing);
            let (sent, _) = join(here.send(b"label", &source), received).await;
            let refused = "a chunk longer than a slot is asked of a source that fills no block";
            let error = sent.unwrap_err();
            assert!(error.to_string().contains(refused), "{error}");
            Ok(())
        })
    }

    /// A chunk crosses in the memory of a card exactly when its source and its landing are
    /// both on the cards of two ends that lend each other memory.
    #[test]
    fn a_chunk_crosses_in_card_memory_only_between_two_cards() -> io::Result<()> {
        crate::block_on(async {
            let (here, there) = carded().await?;
            assert!(here.staged().is_none() && here.apart().is_none() && there.apart().is_none());
            // The first chunk is asked for alone and fills the twin of its slot. The source
            // has filled a twin by then, so the next chunk is as long as a twin, and the tail
            // the source keeps off the card crosses in a slot of the same transfer.
            let carded = CHUNK + CARD_CHUNK;
            let bytes = payload(carded + 5, 9);
            let (twins, chunks) = (2, carded / CHUNK + 1);
            for (from, to) in [(&here, &there), (&there, &here)] {
                let source = OnCard(&bytes, Cell::default());
                let mut landing = OntoCard(Vec::new(), 0);
                try_join(
                    from.send(b"cards", &source),
                    to.receive(b"cards", bytes.len(), &mut landing),
                )
                .await?;
                assert!(landing.0 == bytes);
                assert_eq!((source.1.get(), landing.1), ((twins, 1), twins));
            }
            // A source in host memory fills the slots, whatever its landing takes.
            let mut landing = OntoCard(Vec::new(), 0);
            try_join(
                here.send(b"host", &&bytes[..]),
                there.receive(b"host", bytes.len(), &mut landing),
            )
            .await?;
            assert!(landing.0 == bytes);
            assert_eq!(landing.1, 0);
            // A landing in host memory is lent no twin, so a source on a card fills the slots.
            let source = OnCard(&bytes, Cell::default());
            let mut landing = HostLanding::new(bytes.len());
            try_join(
                here.send(b"down", &source),
                there.receive(b"down", bytes.len(), &mut landing),
            )
            .await?;
            assert!(landing.into_bytes() == bytes);
            assert_eq!(source.1.get(), (0, chunks));
            // Each end counts what it sent into a card's memory and what it took out of one:
            // all but the tails of the two transfers that crossed there, and nothing of the
            // others.
            let crossed = 2 * carded as u64;
            assert_eq!((here.card_bytes(), there.card_bytes()), (crossed, crossed));
            Ok(())
        })
    }

    /// Two ends whose cards lend each other no memory say why, and no twin is lent.
    #[test]
    fn a_pair_whose_cards_are_apart_lends_no_twin() -> io::Result<()> {
        crate::block_on(async {
            let (here, there) = pair(RouteChoice::Shared).await?;
            assert_eq!(here.apart(), Some("it was handed nothing that lends memory of a card"));
            let bytes = payload(2 * CHUNK, 4);
            let source = OnCard(&bytes, Cell::default());
            let mut landing = OntoCard(Vec::new(), 0);
            try_join(
                here.send(b"none", &source),
                there.receive(b"none", bytes.len(), &mut landing),
            )
            .await?;
            assert!(landing.0 == bytes);
            assert_eq!((source.1.get(), landing.1), ((0, 2), 0));
            let (here, _there) = pair(RouteChoice::Staged).await?;
            assert_eq!(here.apart(), Some("the two ends share no slots"));
            Ok(())
        })
    }

    /// Fills its first chunk only once it was asked for as many as a receiver asks for ahead,
    /// as a copy that a card is slow with ends after the ones it began later.
    struct Lagging<'a>(&'a [u8], Cell<usize>);

    impl Source for Lagging<'_> {
        fn bytes(&self) -> usize {
            self.0.len()
        }

        async fn fill(&self, lane: &Lane, offset: usize, slot: ReadBuffer) -> io::Result<ReadBuffer> {
            self.1.set(self.1.get() + 1);
            while offset == 0 && self.1.get() < SLOTS {
                sleep(Duration::from_millis(1)).await;
            }
            self.0.fill(lane, offset, slot).await
        }
    }

    /// Takes a while to fill its first chunk.
    struct Slow<'a>(&'a [u8], Duration);

    impl Source for Slow<'_> {
        fn bytes(&self) -> usize {
            self.0.len()
        }

        async fn fill(&self, lane: &Lane, offset: usize, slot: ReadBuffer) -> io::Result<ReadBuffer> {
            if offset == 0 {
                sleep(self.1).await;
            }
            self.0.fill(lane, offset, slot).await
        }
    }

    /// Takes a while over its first chunk once that has landed, and so asks for no chunk
    /// after the ones it asked for ahead until then.
    struct Slowly(HostLanding, Duration);

    impl Landing for Slowly {
        async fn land(&mut self, lane: &Lane, offset: usize, chunk: Chunk<'_>) -> io::Result<()> {
            self.0.land(lane, offset, chunk).await?;
            if offset == 0 {
                sleep(self.1).await;
            }
            Ok(())
        }
    }

    /// The deadline of a wait for a credit counts the time the sender waits on its peer, not
    /// the time it fills chunks in: a fill and a landing that each stay within the deadline
    /// are no stall, though the credit after them comes later than one deadline after the
    /// credit before it.
    #[test]
    fn a_wait_for_a_credit_does_not_count_what_the_sender_fills_meanwhile() -> io::Result<()> {
        crate::block_on(async {
            let (here, there) = pair(RouteChoice::Shared).await?;
            let bytes = payload((SLOTS + 1) * CHUNK, 12);
            let pause = Duration::from_millis(650);
            let source = Slow(&bytes, pause);
            let mut landing = Slowly(HostLanding::new(bytes.len()), pause);
            try_join(
                here.send(b"slow", &source),
                there.receive(b"slow", bytes.len(), &mut landing),
            )
            .await?;
            assert!(landing.0.into_bytes() == bytes);
            Ok(())
        })
    }

    /// A sender begins to fill every chunk it was asked for ahead before the first of them
    /// is filled, and the chunks land in the order they were asked for whichever was filled
    /// first.
    #[test]
    fn a_sender_fills_the_chunks_it_was_asked_for_ahead_together() -> io::Result<()> {
        crate::block_on(async {
            for choice in [RouteChoice::Shared, RouteChoice::Staged] {
                let (here, there) = pair(choice).await?;
                let bytes = payload(SLOTS * CHUNK + 5, 11);
                let source = Lagging(&bytes, Cell::default());
                let mut landing = HostLanding::new(bytes.len());
                try_join(
                    here.send(b"ahead", &source),
                    there.receive(b"ahead", bytes.len(), &mut landing),
                )
                .await?;
                assert!(landing.into_bytes() == bytes);
                assert_eq!(source.1.get(), SLOTS + 1);
            }
            Ok(())
        })
    }

    #[test]
    fn the_bytes_of_an_announcement_are_the_pass_and_then_the_span() {
        let span: [u8; Above::BYTES] = std::array::from_fn(|at| at as u8 + 1);
        let begun = Begun {
            pass: U64::new(0x0102_0304_0506_0708),
            above: span,
        };
        let mut bytes = 0x0102_0304_0506_0708_u64.to_be_bytes().to_vec();
        bytes.extend(span);
        assert_eq!(begun.as_bytes(), bytes);
        assert_eq!((size_of::<Begun>(), align_of::<Begun>()), (8 + Above::BYTES, 1));
        bytes.extend(b"note");
        let Ok((read, note)) = Begun::read_from_prefix(&bytes[..]) else {
            panic!("a whole announcement is read");
        };
        assert_eq!(
            (read.pass.get(), read.above, note),
            (0x0102_0304_0506_0708, span, &b"note"[..])
        );
        assert!(Begun::read_from_prefix(&bytes[..8 + Above::BYTES - 1]).is_err());
    }

    /// A credit crosses as big-endian fields with nothing between them and the label behind
    /// them, and one that ends within its fields is not read.
    #[test]
    fn the_bytes_of_a_credit_are_its_fields_and_then_its_label() {
        let fields = Asked {
            total: U64::new(0x0102_0304_0506_0708),
            offset: U64::new(0x1112_1314_1516_1718),
            length: U64::new(0x2122_2324_2526_2728),
            slot: U32::new(0x3132_3334),
            block: U32::new(0x4142_4344),
            lent: U64::new(0x5152_5354_5556_5758),
            words: U16::new(0),
            gone: U16::new(0),
        };
        let mut credit = fields.as_bytes().to_vec();
        let mut plain = Vec::new();
        plain.extend(0x0102_0304_0506_0708u64.to_be_bytes());
        plain.extend(0x1112_1314_1516_1718u64.to_be_bytes());
        plain.extend(0x2122_2324_2526_2728u64.to_be_bytes());
        plain.extend(0x3132_3334u32.to_be_bytes());
        plain.extend(0x4142_4344u32.to_be_bytes());
        plain.extend(0x5152_5354_5556_5758u64.to_be_bytes());
        plain.extend([0; 4]);
        assert_eq!((credit.len(), &credit), (ASKED, &plain));
        assert_eq!(ASKED, 44);
        credit.extend(b"label");
        let Ok((read, label)) = Asked::read_from_prefix(&credit[..]) else {
            panic!("a whole credit is not read");
        };
        assert_eq!(
            (read.total.get(), read.offset.get()),
            (fields.total.get(), fields.offset.get())
        );
        assert_eq!(
            (read.length.get(), read.slot.get(), label),
            (fields.length.get(), fields.slot.get(), &b"label"[..])
        );
        assert_eq!(
            (read.block.get(), read.lent.get()),
            (fields.block.get(), fields.lent.get())
        );
        assert!(Asked::read_from_prefix(&credit[..ASKED - 1]).is_err());
        // The fields have no alignment of their own: a credit is read wherever it lies.
        assert_eq!(align_of::<Asked>(), 1);
    }

    /// Counts the chunks it was asked for, and which slot each went into.
    struct Counted<'a>(&'a [u8], RefCell<Vec<usize>>);

    impl Source for Counted<'_> {
        fn bytes(&self) -> usize {
            self.0.len()
        }

        async fn fill(&self, lane: &Lane, offset: usize, slot: ReadBuffer) -> io::Result<ReadBuffer> {
            self.1.borrow_mut().push(lane.number(&slot).unwrap());
            self.0.fill(lane, offset, slot).await
        }
    }

    /// Keeps the slot of every chunk it lands, as something that still reads it does.
    struct Holding(Rc<RefCell<Vec<(usize, usize, ReadBuffer)>>>);

    impl Landing for Holding {
        async fn land(&mut self, lane: &Lane, offset: usize, chunk: Chunk<'_>) -> io::Result<()> {
            let slot = chunk.slot().await?;
            let number = lane.number(&slot).unwrap();
            self.0.borrow_mut().push((offset, number, slot));
            Ok(())
        }
    }

    /// A slot that a landing still holds is lent for no other chunk, and the one it lets go
    /// of is the one the next chunk is asked for in.
    async fn held_slots_are_not_lent(here: &Route, there: &Route) -> io::Result<()> {
        let bytes = payload((SLOTS + 2) * CHUNK, 3);
        let source = Counted(&bytes, RefCell::default());
        let held = Rc::new(RefCell::new(Vec::new()));
        let mut landing = Holding(held.clone());
        let moved = try_join(
            here.send(b"held", &source),
            there.receive(b"held", bytes.len(), &mut landing),
        );
        let watched = async {
            while held.borrow().len() < SLOTS {
                sleep(Duration::from_millis(1)).await;
            }
            // Every slot is held, so the sender is asked for nothing more, however
            // long it waits.
            sleep(Duration::from_millis(50)).await;
            assert_eq!(source.1.borrow().len(), SLOTS);
            assert_eq!(held.borrow().len(), SLOTS);
            // What is held is what was sent, while later chunks cross.
            let whole = |held: &[(usize, usize, ReadBuffer)]| {
                (held.iter()).all(|(offset, _, slot)| slot.as_bytes() == &bytes[*offset..*offset + slot.len()])
            };
            assert!(whole(&held.borrow()));
            // The slot that is let go is the one the next chunk is asked for in.
            let (_, freed, slot) = held.borrow_mut().remove(1);
            drop(slot);
            while source.1.borrow().len() <= SLOTS {
                sleep(Duration::from_millis(1)).await;
            }
            assert_eq!(source.1.borrow()[SLOTS], freed);
            while held.borrow().len() < SLOTS {
                sleep(Duration::from_millis(1)).await;
            }
            assert!(whole(&held.borrow()));
            let (_, freed, slot) = held.borrow_mut().remove(0);
            drop(slot);
            while held.borrow().len() < SLOTS {
                sleep(Duration::from_millis(1)).await;
            }
            assert_eq!(source.1.borrow()[SLOTS + 1], freed);
            assert!(whole(&held.borrow()));
            io::Result::Ok(())
        };
        try_join(moved, watched).await?;
        assert_eq!(source.1.borrow().len(), SLOTS + 2);
        Ok(())
    }

    #[test]
    fn a_slot_that_a_landing_holds_is_not_lent() -> io::Result<()> {
        crate::block_on(async {
            for choice in [RouteChoice::Shared, RouteChoice::Staged] {
                let (here, there) = pair(choice).await?;
                held_slots_are_not_lent(&here, &there).await?;
            }
            Ok(())
        })
    }

    #[test]
    fn a_wait_for_a_held_slot_ends_with_what_the_route_answers_to() -> io::Result<()> {
        crate::block_on(async {
            for choice in [RouteChoice::Shared, RouteChoice::Staged] {
                let (caller, answerer) = session().await?;
                // No deadline of the scope ends the wait within this test.
                let mut scope = Shared::alone();
                scope.pass_deadline = Duration::from_secs(3600);
                let scope = Rc::new(scope);
                let (here, there) = try_join(
                    Route::over(end(), 1, caller, choice, TransportChoice::Tcp, CardChoice::Linked, None),
                    Route::over(
                        scope.clone(),
                        0,
                        answerer,
                        choice,
                        TransportChoice::Tcp,
                        CardChoice::Linked,
                        None,
                    ),
                )
                .await?;
                // One chunk more than there are slots, into a landing that lets go of none.
                let slots = there.inward.memory.slots();
                let out = payload((slots + 1) * CHUNK, 3);
                let held = Rc::new(RefCell::new(Vec::new()));
                let mut landing = Holding(held.clone());
                let waits = async {
                    let receiving = there.receive(b"held", out.len(), &mut landing);
                    let ending = async {
                        while held.borrow().len() < slots {
                            sleep(Duration::from_millis(1)).await;
                        }
                        // The last chunk waits for a slot by now, on nothing a session ends.
                        sleep(Duration::from_millis(20)).await;
                        scope.poison("it is told to end");
                    };
                    join(receiving, ending).await.0
                };
                let sending = here.send(b"held", &out);
                let received = match select(pin!(waits), pin!(sending)).await {
                    Either::Left((received, _)) => received,
                    Either::Right((sent, _)) => panic!("the send ended first: {sent:?}, {choice:?}"),
                };
                let ended = received.unwrap_err().to_string();
                assert!(ended.contains("it is told to end"), "{ended}, {choice:?}");
            }
            Ok(())
        })
    }

    /// Says that a chunk landed which it let go of: it begins to take it and gives up before
    /// the chunk came, or fails to take it and keeps the failure to itself.
    struct Careless(bool);

    impl Landing for Careless {
        async fn land(&mut self, _: &Lane, _: usize, chunk: Chunk<'_>) -> io::Result<()> {
            if self.0 {
                assert!(chunk.slot().now_or_never().is_none());
            } else {
                let longer = vec![0u8; chunk.len() + 1];
                assert!(chunk.into(longer).await.is_err());
            }
            Ok(())
        }
    }

    /// The peer of `there` sends nothing, so the chunk has not come when the landing lets go.
    async fn let_go_ends_the_receive(there: &Route, begins: bool, over: &str) {
        let ended = there
            .receive(b"let go", 5, &mut Careless(begins))
            .await
            .unwrap_err()
            .to_string();
        assert!(ended.contains("a landing left a chunk where it was"), "{ended}, {over}");
        // Nothing later takes a chunk one word early: the session carries no more.
        let after = there.receive(b"after", 5, &mut HostLanding::new(5)).await;
        assert!(after.is_err(), "{over}");
    }

    #[test]
    fn a_chunk_that_its_landing_let_go_of_ends_the_receive() -> io::Result<()> {
        crate::block_on(async {
            for choice in [RouteChoice::Shared, RouteChoice::Staged] {
                for begins in [true, false] {
                    let (_here, there) = pair(choice).await?;
                    let_go_ends_the_receive(&there, begins, &format!("{choice:?}")).await;
                }
            }
            Ok(())
        })
    }

    /// A fabric that stops under a route ends what the route answers to, over what stopped the fabric: a
    /// receive that waits on the fabric fails with it, and with no transfer under way the session's stream
    /// brings it.
    #[cfg(target_pointer_width = "64")]
    #[test]
    #[ignore = "requires libfabric with FI_TAGGED and FI_WAIT_FD"]
    fn a_fabric_that_stops_is_the_cause_its_scope_ends_over() -> io::Result<()> {
        crate::run(async {
            let gone = "tagged fabric stopped: its provider is gone";
            for receives in [true, false] {
                let (caller, answerer) = session().await?;
                let scope = end();
                let (here, there) = try_join(
                    Route::over(
                        end(),
                        1,
                        caller,
                        RouteChoice::Staged,
                        TransportChoice::Ofi,
                        CardChoice::Linked,
                        None,
                    ),
                    Route::over(
                        scope.clone(),
                        0,
                        answerer,
                        RouteChoice::Staged,
                        TransportChoice::Ofi,
                        CardChoice::Linked,
                        None,
                    ),
                )
                .await?;
                if receives {
                    // No send answers the receive, so its chunk waits on the fabric when the fabric stops.
                    let mut landing = HostLanding::new(CHUNK);
                    let receiving = there.receive(b"lost", CHUNK, &mut landing);
                    let stopping = async {
                        sleep(Duration::from_millis(20)).await;
                        there.endpoint.stop_fabric(gone);
                    };
                    let (received, ()) = join(receiving, stopping).await;
                    let received = received.expect_err("a receive outlived its fabric");
                    assert!(received.to_string().contains(gone), "{received}");
                } else {
                    there.endpoint.stop_fabric(gone);
                }
                let ended = async {
                    loop {
                        match scope.check() {
                            Err(ended) => break ended.to_string(),
                            Ok(()) => sleep(Duration::from_millis(1)).await,
                        }
                    }
                };
                let ended = timeout(Duration::from_secs(20), ended).await;
                let ended = ended.expect("the scope did not hear of its fabric's stop");
                assert!(ended.contains(gone), "{ended}");
                // Only the stream tells a member that carries nothing of its fabric's stop.
                assert!(receives || ended.contains("ended before its goodbye"), "{ended}");
                drop(here);
            }
            Ok(())
        })
    }

    /// A fabric is handed each slot before its chunk is asked for, and the route lends, keeps
    /// and takes back its slots as it does where a chunk comes off the stream: a slot that is
    /// held is in no receive, a shorter chunk lands in a receive of its own length, and a
    /// chunk that its landing gives up ends the receive.
    #[test]
    #[ignore = "requires libfabric with FI_TAGGED and FI_WAIT_FD"]
    fn a_fabric_is_handed_only_the_slots_that_are_free() -> io::Result<()> {
        crate::run(async {
            let (here, there) = pair_over(RouteChoice::Staged, TransportChoice::Ofi).await?;
            shorter_after_longer(&here, &there, "a fabric").await?;
            held_slots_are_not_lent(&here, &there).await?;
            for begins in [true, false] {
                let (_here, there) = pair_over(RouteChoice::Staged, TransportChoice::Ofi).await?;
                let_go_ends_the_receive(&there, begins, "a fabric").await;
            }
            Ok(())
        })
    }

    #[test]
    fn a_credit_for_a_twin_ends_the_send_of_a_route_without_cards() -> io::Result<()> {
        crate::block_on(async {
            let (caller, answerer) = session().await?;
            let own = end();
            // The other end keeps to the session and not to the route.
            let stray = async {
                agree(&answerer, RouteChoice::Staged, CardChoice::Linked, None).await?;
                carried(&answerer, TransportChoice::Tcp).await?;
                let endpoint = TaggedEndpoint::open(answerer, Policy::TcpOnly).await?;
                endpoint.send_tagged(CREDIT, credit(8, 0, 8, SLOTS as u32)).await.0?;
                Ok(endpoint)
            };
            let route = Route::over(
                own.clone(),
                1,
                caller,
                RouteChoice::Shared,
                TransportChoice::Tcp,
                CardChoice::Linked,
                None,
            );
            let (route, _stray) = try_join(route, stray).await?;
            // The first number past the slots asks for the twin of a slot, and this pair runs
            // on no card.
            let error = route.send(b"label", &[7u8; 8]).await.unwrap_err();
            assert!(error.to_string().contains("this route has none"), "{error}");
            assert!(Scope::check(&*own).is_err());
            Ok(())
        })
    }

    /// The credit for `length` bytes at `offset` of the transfer `label` of `total` bytes, in
    /// the slot or twin that `number` names.
    fn credit(total: usize, offset: usize, length: u64, number: u32) -> Vec<u8> {
        credit_into(total, offset, length, number, (0, 0, ""))
    }

    /// The same credit, which also names the block `block`: its number, how long it is where
    /// the credit lends it, and the lender's words for it.
    fn credit_into(total: usize, offset: usize, length: u64, number: u32, block: (u32, u64, &str)) -> Vec<u8> {
        let fields = Asked {
            total: U64::new(total as u64),
            offset: U64::new(offset as u64),
            length: U64::new(length),
            slot: U32::new(number),
            block: U32::new(block.0),
            lent: U64::new(block.1),
            words: U16::new(block.2.len() as u16),
            gone: U16::new(0),
        };
        let mut credit = fields.as_bytes().to_vec();
        credit.extend(block.2.as_bytes());
        credit.extend(b"label");
        credit
    }

    /// What ends the send of `total` bytes on a route between two cards whose other end keeps
    /// to the session and to the agreement, and asks for a first chunk of `length` bytes in
    /// the slot or twin that `number` names.
    async fn stray(total: usize, length: u64, number: u32) -> io::Result<io::Error> {
        strays(total, credit(total, 0, length, number), None).await
    }

    /// What ends the send of `total` bytes on such a route whose other end sends `credit`
    /// first, once it has handed over a block of `hands` bytes where it hands one.
    async fn strays(total: usize, credit: Vec<u8>, hands: Option<usize>) -> io::Result<io::Error> {
        let (caller, answerer) = session().await?;
        let own = end();
        let lender = || Rc::new(plain::Plain::default());
        let stray = async {
            let theirs = lender();
            let agreed = agree(&answerer, RouteChoice::Shared, CardChoice::Linked, Some(&*theirs)).await?;
            carried(&answerer, TransportChoice::Tcp).await?;
            let endpoint = TaggedEndpoint::open(answerer, Policy::TcpOnly).await?;
            let mut lent = None;
            if let Some(bytes) = hands {
                let Agreed::Shared {
                    cards: Cards::Linked { doors, .. },
                    ..
                } = &agreed
                else {
                    panic!("the two ends lend each other memory of their cards");
                };
                let (memory, descriptor, _) = theirs.lend(bytes, 1)?;
                doors.hand(&descriptor)?;
                lent = Some(memory);
            }
            endpoint.send_tagged(CREDIT, credit).await.0?;
            Ok((endpoint, agreed, lent))
        };
        let (choice, transport) = (RouteChoice::Shared, TransportChoice::Tcp);
        let route = Route::over(
            own.clone(),
            1,
            caller,
            choice,
            transport,
            CardChoice::Linked,
            Some(lender()),
        );
        let (route, _stray) = try_join(route, stray).await?;
        assert_eq!(route.apart(), None);
        let bytes = vec![7u8; total];
        let error = route.send(b"label", &&bytes[..]).await.unwrap_err();
        assert!(Scope::check(&*own).is_err());
        Ok(error)
    }

    /// A credit that names a block keeps to what a block is: it stands beside a slot, the
    /// sender has borrowed it or borrows it with what the credit hands over, and it holds its
    /// transfer.
    #[test]
    fn a_credit_for_a_block_that_is_not_lent_so_ends_the_send() -> io::Result<()> {
        crate::block_on(async {
            let total = 2 * CHUNK;
            let first = |number, block| credit_into(total, 0, CHUNK as u64, number, block);
            let cases: [(Vec<u8>, Option<usize>, &str); 6] = [
                (
                    first(0, (3, 0, "plain")),
                    None,
                    "a credit has words for a block and lends none",
                ),
                (first(0, (3, 0, "")), None, "a credit names block 3, which is not lent"),
                (
                    first(SLOTS as u32, (3, 0, "")),
                    None,
                    "a credit names a block and the twin of a slot",
                ),
                (
                    first(0, (0, total as u64, "plain")),
                    None,
                    "a credit lends a block and gives it no number",
                ),
                (
                    first(0, (3, total as u64, "plain")),
                    None,
                    "a credit lends block 3 and no descriptor came for it",
                ),
                (
                    first(0, (3, CHUNK as u64, "plain")),
                    Some(CHUNK),
                    "a credit names block 3, which is shorter than its transfer",
                ),
            ];
            for (credit, hands, refused) in cases {
                let error = strays(total, credit, hands).await?;
                assert!(error.to_string().contains(refused), "{refused}: {error}");
            }
            Ok(())
        })
    }

    #[test]
    fn a_credit_for_a_slot_that_is_not_there_ends_the_send() -> io::Result<()> {
        crate::block_on(async {
            // The numbers past the slots and their twins name nothing, and the peer is told
            // the number it sent.
            let error = stray(8, 8, 2 * SLOTS as u32).await?;
            let named = format!("a credit names slot {}, which is not there to lend", 2 * SLOTS);
            assert!(error.to_string().contains(&named), "{error}");
            Ok(())
        })
    }

    /// A fabric may say that a word has crossed after the peer has answered it, so a credit
    /// may name the slot of the word that is on its way. It waits for that word, and its
    /// chunk follows in the same slot.
    #[test]
    fn a_credit_for_the_slot_of_the_word_on_its_way_waits_for_it() -> io::Result<()> {
        crate::block_on(async {
            let (caller, answerer) = narrow()?;
            let total = 2 * CHUNK;
            let (choice, transport) = (RouteChoice::Staged, TransportChoice::Tcp);
            // The other end keeps to the session and to the agreement, and asks for both
            // chunks in the first slot before it takes either.
            let eager = async {
                agree(&answerer, choice, CardChoice::Linked, None).await?;
                carried(&answerer, transport).await?;
                let endpoint = TaggedEndpoint::open_for(answerer, Policy::TcpOnly, CHUNK).await?;
                for offset in [0, CHUNK] {
                    let asked = credit(total, offset, CHUNK as u64, 0);
                    endpoint.send_tagged(CREDIT, asked).await.0?;
                }
                Ok(endpoint)
            };
            let route = Route::over(end(), 1, caller, choice, transport, CardChoice::Linked, None);
            let (route, endpoint) = try_join(route, eager).await?;
            let bytes = payload(total, 17);
            let take = async {
                let mut taken = Vec::with_capacity(total);
                for _ in 0..2 {
                    let (read, chunk) = endpoint.recv_tagged(DATA, Vec::with_capacity(CHUNK)).await;
                    read?;
                    taken.extend(chunk);
                }
                Ok::<_, io::Error>(taken)
            };
            let ((), taken) = try_join(route.send(b"label", &&bytes[..]), take).await?;
            assert!(taken == bytes);
            Ok(())
        })
    }

    #[test]
    fn a_credit_for_a_chunk_the_route_does_not_carry_ends_the_send() -> io::Result<()> {
        crate::block_on(async {
            let (total, twin) = (CHUNK + 1, SLOTS as u32);
            // A slot holds no more than a slot's worth, and a chunk is what a slot holds of
            // the transfer unless a twin holds more of it.
            for (length, number) in [(total as u64, 0), (1, 0), (1, twin), (total as u64 + 1, twin)] {
                let error = stray(total, length, number).await?;
                let refused = "a credit asks for a chunk of a length the route does not carry";
                assert!(
                    error.to_string().contains(refused),
                    "{length} bytes in {number}: {error}"
                );
            }
            // A twin holds more, and a source in host memory fills none.
            if CARD_CHUNK > CHUNK {
                let error = stray(total, total as u64, twin).await?;
                let refused = "a chunk longer than a slot is asked of a source that fills no twin";
                assert!(error.to_string().contains(refused), "{error}");
            }
            Ok(())
        })
    }

    #[test]
    fn a_credit_asks_for_no_more_than_a_twin_holds() {
        let (most, left) = (CARD_CHUNK as u64, usize::MAX);
        assert_eq!(asked_for(most, CARD_CHUNK, left).ok(), Some(CARD_CHUNK));
        assert!(asked_for(most + 1, CARD_CHUNK, left).is_err());
        assert_eq!(asked_for(most, CHUNK, left).is_ok(), CARD_CHUNK == CHUNK);
        assert_eq!(asked_for(CHUNK as u64, CHUNK, left).ok(), Some(CHUNK));
        // A block holds all that is left of its transfer, and no credit asks for more.
        assert_eq!(
            asked_for(most + 1, usize::MAX, most as usize + 1).ok(),
            Some(CARD_CHUNK + 1)
        );
        assert!(asked_for(most + 1, usize::MAX, most as usize).is_err());
    }

    /// On a card for the chunks a slot would hold, and off it for a longer one.
    struct Leaving<'a>(&'a [u8]);

    impl Source for Leaving<'_> {
        fn bytes(&self) -> usize {
            self.0.len()
        }

        async fn fill(&self, lane: &Lane, offset: usize, slot: ReadBuffer) -> io::Result<ReadBuffer> {
            self.0.fill(lane, offset, slot).await
        }

        async fn fill_card(&self, lane: &Lane, offset: usize, number: usize, length: usize) -> io::Result<bool> {
            if length > CHUNK {
                return Ok(false);
            }
            let mut twin = twin(lane, number)?;
            twin.as_bytes_mut()[..length].copy_from_slice(&self.0[offset..offset + length]);
            Ok(true)
        }
    }

    /// A chunk longer than a slot has no slot to cross in, so a source that filled twins and
    /// then fills none ends its send.
    #[test]
    fn a_source_that_leaves_its_card_ends_the_send_of_a_long_chunk() -> io::Result<()> {
        if CARD_CHUNK == CHUNK {
            return Ok(());
        }
        crate::block_on(async {
            let (here, there) = carded().await?;
            let bytes = payload(SLOTS * CHUNK + CARD_CHUNK, 9);
            let (source, mut landing) = (Leaving(&bytes), OntoCard(Vec::new(), 0));
            let sent = here.send(b"cards", &source);
            let received = there.receive(b"cards", bytes.len(), &mut landing);
            let error = match select(pin!(sent), pin!(received)).await {
                Either::Left((sent, _)) => sent.unwrap_err(),
                Either::Right((received, _)) => panic!("the receive ended first: {received:?}"),
            };
            let refused = "a chunk longer than a slot is asked of a source that fills no twin";
            assert!(error.to_string().contains(refused), "{error}");
            Ok(())
        })
    }

    /// A peer that says a chunk longer than a slot is in its slot ends the receive.
    #[test]
    fn a_long_chunk_that_is_said_to_be_in_its_slot_ends_the_receive() -> io::Result<()> {
        if CARD_CHUNK == CHUNK {
            return Ok(());
        }
        crate::block_on(async {
            let (caller, answerer) = session().await?;
            let own = end();
            let lender = || Rc::new(plain::Plain::default());
            let stray = async {
                let theirs = lender();
                let agreed = agree(&answerer, RouteChoice::Shared, CardChoice::Linked, Some(&*theirs)).await?;
                carried(&answerer, TransportChoice::Tcp).await?;
                let endpoint = TaggedEndpoint::open(answerer, Policy::TcpOnly).await?;
                Ok((endpoint, agreed))
            };
            let (choice, transport) = (RouteChoice::Shared, TransportChoice::Tcp);
            let route = Route::over(
                own.clone(),
                1,
                caller,
                choice,
                transport,
                CardChoice::Linked,
                Some(lender()),
            );
            let (route, (endpoint, _agreed)) = try_join(route, stray).await?;
            assert_eq!(route.apart(), None);
            // Says of every chunk a slot holds that it is in its twin, and of a longer one
            // that it is in its slot.
            let answers = async {
                loop {
                    let (read, credit) = endpoint
                        .recv_tagged(CREDIT, Vec::with_capacity(ASKED + LABEL_MAX))
                        .await;
                    if read.is_err() {
                        break;
                    }
                    let Ok((fields, _)) = Asked::read_from_prefix(&credit[..]) else {
                        break;
                    };
                    let word = if fields.length.get() > CHUNK as u64 {
                        Vec::new()
                    } else {
                        vec![IN_CARD]
                    };
                    if endpoint.send_tagged(DATA, word).await.0.is_err() {
                        break;
                    }
                }
            };
            let mut landing = OntoCard(Vec::new(), 0);
            let received = route.receive(b"label", SLOTS * CHUNK + CARD_CHUNK, &mut landing);
            let error = match select(pin!(received), pin!(answers)).await {
                Either::Left((received, _)) => received.unwrap_err(),
                Either::Right(_) => panic!("the peer ended first"),
            };
            let refused = "a chunk longer than a slot is said to be in its slot";
            assert!(error.to_string().contains(refused), "{error}");
            Ok(())
        })
    }

    /// Writes over slots of a session that is gone, each time it is asked for a chunk.
    struct Scribbling<'a>(&'a [u8], RefCell<Vec<ReadBuffer>>);

    impl Source for Scribbling<'_> {
        fn bytes(&self) -> usize {
            self.0.len()
        }

        async fn fill(&self, lane: &Lane, offset: usize, slot: ReadBuffer) -> io::Result<ReadBuffer> {
            for stale in &mut *self.1.borrow_mut() {
                stale.as_bytes_mut().fill(0xee);
            }
            self.0.fill(lane, offset, slot).await
        }
    }

    #[test]
    fn what_a_lost_peer_writes_late_reaches_no_other_session() -> io::Result<()> {
        crate::block_on(async {
            // A peer is lost, and keeps the slots it sent in mapped and writes them.
            let (kept, lost) = pair(RouteChoice::Shared).await?;
            let stale: Vec<ReadBuffer> = lost.free.borrow_mut().iter_mut().filter_map(Option::take).collect();
            assert_eq!(stale.len(), SLOTS);
            drop((kept, lost));
            let (here, there) = pair(RouteChoice::Shared).await?;
            let bytes = payload(3 * SLOTS * CHUNK, 5);
            let source = Scribbling(&bytes, RefCell::new(stale));
            let mut landing = HostLanding::new(bytes.len());
            try_join(
                there.send(b"late", &source),
                here.receive(b"late", bytes.len(), &mut landing),
            )
            .await?;
            assert!(landing.into_bytes() == bytes);
            Ok(())
        })
    }

    /// A scope that counts the bytes whose words have crossed.
    struct Tally(Rc<Shared>, Cell<usize>);

    impl Scope for Tally {
        fn here(&self) -> String {
            Scope::here(&*self.0)
        }

        fn there(&self, slot: u32) -> String {
            Scope::there(&*self.0, slot)
        }

        fn check(&self) -> io::Result<()> {
            Scope::check(&*self.0)
        }

        fn ended(&self) -> Ended<'_> {
            Scope::ended(&*self.0)
        }

        fn poison(&self, cause: &str) {
            Scope::poison(&*self.0, cause);
        }

        fn failed(&self, error: io::Error) -> io::Error {
            Scope::failed(&*self.0, error)
        }

        fn deadline(&self) -> Option<Duration> {
            Scope::deadline(&*self.0)
        }

        fn moved(&self) {
            Scope::moved(&*self.0);
        }

        fn away(&self) -> Duration {
            Scope::away(&*self.0)
        }

        fn sent(&self, bytes: usize) {
            self.1.set(self.1.get() + bytes);
            Scope::sent(&*self.0, bytes);
        }

        fn received(&self, bytes: usize) {
            Scope::received(&*self.0, bytes);
        }

        fn announce(&self, pass: Announced, above: Above) {
            Scope::announce(&*self.0, pass, above);
        }

        fn part(&self) {
            Scope::part(&*self.0);
        }
    }

    /// Notes how many bytes had crossed when each of its chunks began to fill.
    struct Noting<'a>(&'a [u8], &'a Tally, RefCell<Vec<usize>>);

    impl Source for Noting<'_> {
        fn bytes(&self) -> usize {
            self.0.len()
        }

        async fn fill(&self, lane: &Lane, offset: usize, slot: ReadBuffer) -> io::Result<ReadBuffer> {
            self.2.borrow_mut().push(self.1.1.get());
            self.0.fill(lane, offset, slot).await
        }
    }

    /// Where a word carries the bytes of its chunk, a sender hears the next credit and fills
    /// its chunk while that word is on its way: the second chunk begins to fill before the
    /// first has crossed.
    #[test]
    fn a_sender_fills_the_next_chunk_while_a_word_is_on_its_way() -> io::Result<()> {
        crate::block_on(async {
            let (caller, answerer) = narrow()?;
            let own = Rc::new(Tally(end(), Cell::default()));
            let (choice, transport) = (RouteChoice::Staged, TransportChoice::Tcp);
            let (here, there) = try_join(
                Route::over(own.clone(), 1, caller, choice, transport, CardChoice::Linked, None),
                Route::over(end(), 0, answerer, choice, transport, CardChoice::Linked, None),
            )
            .await?;
            let bytes = payload(SLOTS * CHUNK, 13);
            let source = Noting(&bytes, &own, RefCell::default());
            let mut landing = HostLanding::new(bytes.len());
            try_join(
                here.send(b"beside", &source),
                there.receive(b"beside", bytes.len(), &mut landing),
            )
            .await?;
            assert!(landing.into_bytes() == bytes);
            let crossed = source.2.into_inner();
            assert_eq!(crossed.len(), SLOTS);
            assert_eq!(crossed[1], 0, "the second chunk waited for the first to cross");
            Ok(())
        })
    }
}
