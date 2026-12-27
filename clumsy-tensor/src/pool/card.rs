//! Memory of a card that two processes on one host lend each other, slot by slot.
//!
//! One process lends memory of its card for a fixed number of slots and hands the other the
//! descriptor that names it, with a few words. The other borrows it, which maps it on its own
//! card. A sender then copies a range of a tensor on its card into a slot of what it
//! borrowed, and the receiver copies that slot of what it lent into a tensor on its card:
//! neither copy passes through host memory. Which slot is written and read when is the two
//! processes' to agree, as a [gang](clumsy_runtime::gang) does by the slots of a route.
//!
//! A tensor of a slot or more that lands on a card lands in a [block](Blocks) of that card
//! instead, which the card lends for it and the sender's card writes: the one copy leaves it
//! where it stays.
//!
//! A card reaches what another card of its vendor lent where its driver lets it. On HIP that
//! is the same card alone: two processes that share one. Nothing crosses between two vendors.

use std::{
    any::Any,
    cell::RefCell,
    collections::{
        HashMap,
        VecDeque,
    },
    fmt,
    io,
    io::Write as _,
    ops::Range,
    rc::{
        Rc,
        Weak,
    },
    sync::Once,
};

use anyhow::{
    Context as _,
    ensure,
};
use clumsy_gpu_driver::{
    Buffer,
    Event,
    GpuBackend,
    Lent,
    ReadLease,
    Stream,
    WriteLease,
};
use clumsy_runtime::gang::{
    Block,
    CardWait,
    Descriptor,
    Gone,
    Lender,
};

use crate::{
    DType,
    Device,
    PooledAllocation,
    ReadRange,
    Result,
    Storage,
    StorageFormat,
    WriteRange,
    storage::{
        Allocation,
        ReadPermission,
        WritePermission,
    },
};

/// The stream a card's lent and borrowed memory is written and read on, apart from the one
/// the card computes on.
enum Streams {
    #[cfg(feature = "cuda")]
    Cuda(Rc<Stream<clumsy_gpu_driver::Cuda>>),
    #[cfg(feature = "hip")]
    Hip(Rc<Stream<clumsy_gpu_driver::Hip>>),
}

enum Memory {
    #[cfg(feature = "cuda")]
    Cuda(Buffer<clumsy_gpu_driver::Cuda, u8>),
    #[cfg(feature = "hip")]
    Hip(Buffer<clumsy_gpu_driver::Hip, u8>),
}

/// A card as what lends its memory to the other members of a gang on its host, and borrows
/// theirs.
pub(crate) struct Card {
    device: Device,
    stream: Streams,
}

impl Card {
    /// What lends memory of `device`, or `None` for a device that is no card.
    pub(crate) fn of(device: &Device) -> Result<Option<Self>> {
        let stream = match device {
            #[cfg(feature = "cuda")]
            Device::Cuda(card) => Streams::Cuda(card.context().new_stream()?),
            #[cfg(feature = "hip")]
            Device::Hip(card) => Streams::Hip(card.context().new_stream()?),
            _ => return Ok(None),
        };
        Ok(Some(Self {
            device: device.clone(),
            stream,
        }))
    }

    fn slots(&self, slot_bytes: usize, memory: Memory) -> Rc<dyn Any> {
        Rc::new(CardSlots {
            device: self.device.clone(),
            slot_bytes,
            memory,
        })
    }
}

/// The identity of the card `stream` runs on, on its host.
fn identity<B: GpuBackend>(stream: &Stream<B>) -> Result<u128> {
    Ok(u128::from_be_bytes(stream.context().card()?))
}

/// Memory of `stream`'s card for `bytes` bytes, the descriptor that names it, and the words
/// that go with the descriptor: the vendor, the card and how long the memory is.
fn lend<B: GpuBackend>(
    vendor: &str,
    stream: &Rc<Stream<B>>,
    bytes: usize,
) -> Result<(Buffer<B, u8>, Descriptor, Box<str>)> {
    let (memory, lent) = stream.lend(bytes)?;
    let words = format!("{vendor} {:032x} {}", identity(stream)?, lent.bytes);
    Ok((memory, lent.descriptor, words.into()))
}

/// The vendor, the card and the length that the words beside a descriptor state.
fn stated(words: &str) -> Option<(&str, u128, usize)> {
    let mut parts = words.split(' ');
    let vendor = parts.next()?;
    let card = u128::from_str_radix(parts.next()?, 16).ok()?;
    let bytes = parts.next()?.parse().ok()?;
    parts.next().is_none().then_some((vendor, card, bytes))
}

/// What a card of `stream`'s vendor lent as `descriptor` and `bytes` bytes, mapped on
/// `stream`'s card, or what its driver answers for a card that reaches none of that memory.
fn borrow<B: GpuBackend>(
    stream: &Rc<Stream<B>>,
    descriptor: Descriptor,
    bytes: usize,
) -> core::result::Result<Buffer<B, u8>, clumsy_gpu_driver::Error> {
    // SAFETY: the words beside the descriptor say that a card of this vendor lent memory of
    // this length under it, and a gang takes both from the other end of one session, which is
    // a member that runs this program.
    unsafe { stream.borrow(&Lent { descriptor, bytes }) }
}

impl Lender for Card {
    fn lend(&self, slot_bytes: usize, slots: usize) -> io::Result<(Rc<dyn Any>, Descriptor, Box<str>)> {
        let lent = || {
            let bytes = slot_bytes.checked_mul(slots);
            let bytes = bytes.context("the slots of a route are longer than memory")?;
            Ok::<_, anyhow::Error>(match &self.stream {
                #[cfg(feature = "cuda")]
                Streams::Cuda(stream) => {
                    let (memory, descriptor, words) = lend("cuda", stream, bytes)?;
                    (Memory::Cuda(memory), descriptor, words)
                }
                #[cfg(feature = "hip")]
                Streams::Hip(stream) => {
                    let (memory, descriptor, words) = lend("hip", stream, bytes)?;
                    (Memory::Hip(memory), descriptor, words)
                }
            })
        };
        // Whatever keeps a card from lending is a failure: the driver's own word for what it
        // does not support covers a slab it could not cut whole, which another try may.
        let (memory, descriptor, words) = lent().map_err(io::Error::other)?;
        Ok((self.slots(slot_bytes, memory), descriptor, words))
    }

    fn borrow(&self, descriptor: Descriptor, words: &str, slot_bytes: usize, slots: usize) -> io::Result<Rc<dyn Any>> {
        let malformed = |what: &str| io::Error::new(io::ErrorKind::InvalidData, what.to_owned());
        // Two cards that never lend each other memory are no failure of either.
        let never = |why: String| io::Error::new(io::ErrorKind::Unsupported, why);
        let (vendor, card, bytes) =
            stated(words).ok_or_else(|| malformed("a card lent memory and did not say whose"))?;
        if slot_bytes.checked_mul(slots).is_none_or(|needed| bytes < needed) {
            return Err(malformed("a card lent less memory than the slots of a route take"));
        }
        let memory = match &self.stream {
            #[cfg(feature = "cuda")]
            Streams::Cuda(stream) if vendor == "cuda" => {
                // A CUDA card maps what another lent as it maps its own. Its driver refuses
                // the map with `CUDA_ERROR_INVALID_DEVICE` for two cards it keeps apart, so
                // that answer for memory of another card is the pair never lending. The same
                // answer for its own memory, and every other refusal, is a failure.
                const KEPT_APART: u32 = 101;
                match borrow(stream, descriptor, bytes) {
                    Ok(memory) => Memory::Cuda(memory),
                    Err(error @ clumsy_gpu_driver::Error::Native { code: KEPT_APART, .. })
                        if identity(stream).map_err(io::Error::other)? != card =>
                    {
                        return Err(never(format!("the CUDA driver keeps the two cards apart: {error}")));
                    }
                    Err(error) => return Err(io::Error::other(error)),
                }
            }
            #[cfg(feature = "hip")]
            Streams::Hip(stream) if vendor == "hip" => {
                if identity(stream).map_err(io::Error::other)? != card {
                    return Err(never(
                        "another hip card lent it, and a hip card maps its own memory alone".into(),
                    ));
                }
                Memory::Hip(borrow(stream, descriptor, bytes).map_err(io::Error::other)?)
            }
            #[cfg(feature = "cuda")]
            Streams::Cuda(_) => return Err(never(format!("a {vendor} card lent it, and this one is a cuda card"))),
            #[cfg(feature = "hip")]
            Streams::Hip(_) => return Err(never(format!("a {vendor} card lent it, and this one is a hip card"))),
        };
        Ok(self.slots(slot_bytes, memory))
    }

    fn write<'a>(&'a self, borrowed: &'a Rc<dyn Any>, at: usize, bytes: Box<[u8]>) -> CardWait<'a, ()> {
        Box::pin(async move { own(borrowed)?.write(at, &bytes).await.map_err(io::Error::other) })
    }

    fn read<'a>(&'a self, lent: &'a Rc<dyn Any>, at: usize, bytes: usize) -> CardWait<'a, Box<[u8]>> {
        Box::pin(async move { own(lent)?.read(at, bytes).map_err(io::Error::other) })
    }
}

/// What a [`Card`] gave a gang as memory it lent or borrowed.
fn own(memory: &Rc<dyn Any>) -> io::Result<&CardSlots> {
    let slots = memory.downcast_ref();
    slots.ok_or_else(|| io::Error::other("a card is handed memory that another lender gave"))
}

/// Copy `source` over `range` of `memory` on the memory's stream, and wait for the card.
async fn copy_in<B: GpuBackend>(memory: &Buffer<B, u8>, range: Range<usize>, source: ReadLease<B>) -> Result<()> {
    drop(memory.stream().copy(source, memory.lease_write(range)?)?.await?);
    Ok(())
}

/// Copy `range` of `memory` into `target` on the memory's stream, and wait for the card.
async fn copy_out<B: GpuBackend>(memory: &Buffer<B, u8>, range: Range<usize>, target: WriteLease<B>) -> Result<()> {
    let source = memory.lease_read(core::slice::from_ref(&range))?.slice(range)?;
    drop(memory.stream().copy(source, target)?.await?);
    Ok(())
}

/// Where the `bytes` bytes from byte `at` on lie in `memory`, which holds them all.
fn stretch<B: GpuBackend>(memory: &Buffer<B, u8>, at: usize, bytes: usize) -> Result<Range<usize>> {
    let end = at.checked_add(bytes).filter(|end| *end <= memory.len());
    Ok(at..end.context("a stretch lies outside the memory of a card")?)
}

/// Write `bytes` from byte `at` of `memory` on the way a chunk crosses: out of memory of the
/// card that reaches it.
async fn write<B: GpuBackend>(memory: &Buffer<B, u8>, at: usize, bytes: &[u8]) -> Result<()> {
    let target = stretch(memory, at, bytes.len())?;
    let held = memory.stream().clone_htod(bytes)?;
    let range = 0..bytes.len();
    let source = held.lease_read(core::slice::from_ref(&range))?.slice(range)?;
    copy_in(memory, target, source).await
}

/// The `bytes` bytes of `memory` from byte `at` on.
fn read<B: GpuBackend>(memory: &Buffer<B, u8>, at: usize, bytes: usize) -> Result<Box<[u8]>> {
    Ok(memory
        .stream()
        .clone_dtoh(&memory.slice(stretch(memory, at, bytes)?)?)?
        .into())
}

/// The shortest chunk that crosses in the memory two cards lend each other. A shorter one
/// crosses in a slot of host memory. `clumsy.mesh.card.min_chunk_bytes` sets it when this
/// crate is built: 0 sends every chunk through the memory of the cards, and a length no
/// chunk reaches sends none. The members of a gang run one build, so one length holds for
/// both ends of a route.
///
/// One default serves both vendors, and two members on one RTX 4080 set it: there a chunk
/// of 512 KiB landed sooner through a slot of host memory, and one of 1 MiB sooner through
/// the memory of the card. With two members on one `gfx1201` card a chunk of 256 KiB landed
/// sooner through a slot and one of 1 MiB sooner through the card; one of 512 KiB went
/// either way from one run to the next. Between two A100 the memory of the cards won from
/// between 64 KiB and 256 KiB over NVLink; over PCIe alone a chunk of 256 KiB went either
/// way and one of 512 KiB landed sooner through the cards
/// ([#128](https://github.com/Wireless4024/clumsy-tensor/issues/128)).
const SHORTEST: usize = clumsy_compute_macros::clumsy_config_literal!(
    "clumsy.mesh.card.min_chunk_bytes",
    [0..=9223372036854775807],
    1048576
);

/// Whether a chunk of `length` bytes is shorter than the build sends through the memory of
/// a card.
// A build may set the length to 0, and no chunk is short then.
#[allow(clippy::absurd_extreme_comparisons)]
pub(crate) const fn short(length: usize) -> bool {
    length < SHORTEST
}

/// Memory of a card with a slot for every slot of a lane, as the process that lent it and
/// the process that borrowed it each hold it. A slot is the stretch of `slot_bytes` at its
/// number.
///
/// A copy that the card still runs keeps this memory, also once its wait is dropped: the
/// wait ends only when the card has finished.
pub(crate) struct CardSlots {
    device: Device,
    slot_bytes: usize,
    memory: Memory,
}

impl CardSlots {
    /// The device whose card reaches this memory.
    pub(crate) fn device(&self) -> &Device {
        &self.device
    }

    fn len(&self) -> usize {
        match &self.memory {
            #[cfg(feature = "cuda")]
            Memory::Cuda(memory) => memory.len(),
            #[cfg(feature = "hip")]
            Memory::Hip(memory) => memory.len(),
        }
    }

    /// The first `length` bytes of the slot numbered `number`.
    fn slot(&self, number: usize, length: usize) -> Result<Range<usize>> {
        let bytes = self.len();
        let start = number.checked_mul(self.slot_bytes);
        let within = start.filter(|start| length <= self.slot_bytes && bytes - self.slot_bytes >= *start);
        let start = within.context("a chunk lies outside the slots of a card")?;
        Ok(start..start + length)
    }

    /// Copy `source`, which lies on the card that reaches this memory, over the start of the
    /// slot numbered `number`.
    pub(crate) async fn fill(&self, number: usize, source: &ReadRange) -> Result<()> {
        self.copy(self.slot(number, source.len())?, source).await
    }

    /// Copy `source`, which lies on the card that reaches this memory, over the bytes from
    /// byte `at` on of memory that is one slot: a [block](Blocks) this end borrowed, which a
    /// transfer lands in each byte at its offset.
    pub(crate) async fn fill_at(&self, at: usize, source: &ReadRange) -> Result<()> {
        let end = at.checked_add(source.len());
        let end = end.filter(|end| *end <= self.slot_bytes && self.slot_bytes <= self.len());
        self.copy(at..end.context("a chunk lies outside a block of a card")?, source)
            .await
    }

    async fn copy(&self, range: Range<usize>, source: &ReadRange) -> Result<()> {
        ensure!(
            source.device().same_device(&self.device.as_ref()),
            "a chunk on another device is copied into the memory of a card"
        );
        // A lease may hold several ranges with holes between them: this checks the one span.
        let source = source.slice(0..source.len())?;
        let kept = (source.owner.clone(), source.retained.clone());
        match (&self.memory, &source.permission) {
            #[cfg(feature = "cuda")]
            (Memory::Cuda(memory), ReadPermission::Cuda(lease)) => {
                copy_in(memory, range, lease.slice(source.range.clone())?.keep_alive(kept)).await?
            }
            #[cfg(feature = "hip")]
            (Memory::Hip(memory), ReadPermission::Hip(lease)) => {
                copy_in(memory, range, lease.slice(source.range.clone())?.keep_alive(kept)).await?
            }
            #[allow(unreachable_patterns)]
            _ => anyhow::bail!("a range and the slots of a card are of two backends"),
        }
        Ok(())
    }

    /// Copy the start of the slot numbered `number` over the whole of `target`, which lies
    /// on the card that reaches this memory.
    pub(crate) async fn land(&self, number: usize, target: WriteRange) -> Result<()> {
        ensure!(
            target.device().same_device(&self.device.as_ref()),
            "a chunk in the memory of a card lands on another device"
        );
        let range = self.slot(number, target.len())?;
        let WriteRange {
            owner,
            permission,
            retained,
            ..
        } = target;
        match (&self.memory, permission) {
            #[cfg(feature = "cuda")]
            (Memory::Cuda(memory), WritePermission::Cuda(lease)) => {
                copy_out(memory, range, lease.keep_alive((owner.clone(), retained.clone()))).await?
            }
            #[cfg(feature = "hip")]
            (Memory::Hip(memory), WritePermission::Hip(lease)) => {
                copy_out(memory, range, lease.keep_alive((owner.clone(), retained.clone()))).await?
            }
            #[allow(unreachable_patterns)]
            _ => anyhow::bail!("a range and the slots of a card are of two backends"),
        }
        drop(retained);
        Ok(())
    }

    async fn write(&self, at: usize, bytes: &[u8]) -> Result<()> {
        match &self.memory {
            #[cfg(feature = "cuda")]
            Memory::Cuda(memory) => write(memory, at, bytes).await,
            #[cfg(feature = "hip")]
            Memory::Hip(memory) => write(memory, at, bytes).await,
        }
    }

    fn read(&self, at: usize, bytes: usize) -> Result<Box<[u8]>> {
        match &self.memory {
            #[cfg(feature = "cuda")]
            Memory::Cuda(memory) => read(memory, at, bytes),
            #[cfg(feature = "hip")]
            Memory::Hip(memory) => read(memory, at, bytes),
        }
    }
}

/// The most bytes of blocks that a lane keeps idle, lent and held by no tensor, for the
/// tensors that land next. `clumsy.mesh.card.idle_block_bytes` sets it when this crate is
/// built. Lending a block and letting it go cost more than one copy saves. Between two
/// streams of one RTX 4080 in one process, a block of 256 MiB or more took 2 ms to let go at
/// either end and the lend that followed as long again
/// ([#138](https://github.com/Wireless4024/clumsy-tensor/issues/138)), where one copy fewer
/// of 256 MiB saved 0.13 to 0.14 ms between two A100 joined by NVLink. So a block is kept
/// and lent again, and this is what keeping may cost a card for each lane. Over it the lane
/// lets go of the block that has waited longest.
///
/// A block that a lane lets go of is freed once the sender has unmapped it too, which the
/// sender does when it hears of it: with the first credit of the next transfer that way.
///
/// A card whose runtime keeps what its process borrowed until the process ends would hold
/// every block that a lane let go of. [`clumsy_gpu_driver::Device::keeps_borrowed`] tells
/// such a runtime, which is HIP's before ROCm 7.12.0
/// ([#129](https://github.com/Wireless4024/clumsy-tensor/issues/129)). A lane whose card runs
/// one keeps every block that it may lend again whatever this length, and lends no more once
/// all it ever lent would pass it: what lands after that lands as it does with no block. It
/// is the borrower's runtime that keeps or gives back, and the lane asks the driver of its
/// own card in its place: on HIP the two share a card, and they are taken to load one
/// runtime.
const IDLE: usize = clumsy_compute_macros::clumsy_config_literal!(
    "clumsy.mesh.card.idle_block_bytes",
    [0..=9223372036854775807],
    1073741824
);

/// A block as its lane keeps it, whether a tensor holds it or none does.
struct Kept<B: GpuBackend> {
    /// All that the card lent, which is as long as was asked or longer: a card lends whole
    /// units of its own.
    whole: Buffer<B, u8>,
    /// The bytes it was lent for. The tensor that holds it holds that many from its start.
    bytes: usize,
}

/// The blocks of one card that one lane lends, for one vendor.
struct Pool<B: GpuBackend> {
    /// The stream the card computes on, which a tensor's memory is on.
    stream: Rc<Stream<B>>,
    vendor: &'static str,
    /// Whether a card that borrowed a block holds it until its process ends, as the driver of
    /// this lane's card says of its runtime.
    for_good: bool,
    /// The blocks that tensors hold, by their numbers, and whether the transfer of each has
    /// finished.
    held: HashMap<u32, (Kept<B>, bool)>,
    /// The blocks no tensor holds, the one that has waited longest first, each with the
    /// point of the card's stream at which its tensor was dropped: the card may read the
    /// block up to there.
    idle: VecDeque<(u32, Kept<B>, Event<B>)>,
    idle_bytes: usize,
    /// The bytes of every block this lane has lent.
    lent_bytes: usize,
    /// The number of the block lent last. A lane gives no two the same.
    last: u32,
}

/// The number of a block, its first bytes as a tensor holds them, and what a sender that
/// has not heard of it needs.
type Taken<B> = (u32, Buffer<B, u8>, Option<(Descriptor, Box<str>)>);

impl<B: GpuBackend> Pool<B> {
    fn new(stream: &Rc<Stream<B>>, vendor: &'static str, for_good: bool) -> Self {
        Self {
            stream: stream.clone(),
            vendor,
            for_good,
            held: HashMap::new(),
            idle: VecDeque::new(),
            idle_bytes: 0,
            lent_bytes: 0,
            last: 0,
        }
    }

    /// A block for a tensor of `bytes` bytes: an idle one that was lent for as many and that
    /// the card has finished reading, or a new one. `None` where this lane lends none: it
    /// has lent all it may, or its card captures a graph, which lends no memory.
    fn take(&mut self, bytes: usize) -> Result<Option<Taken<B>>> {
        if self.stream.is_capturing()? {
            return Ok(None);
        }
        // A block that the card may still read is passed over, not waited for: the peer's
        // card writes a block as soon as it hears of it.
        let ready =
            |(_, kept, after): &(u32, Kept<B>, Event<B>)| kept.bytes == bytes && matches!(after.query(), Ok(true));
        if let Some(at) = self.idle.iter().position(ready) {
            let memory = self.idle[at].1.whole.slice(0..bytes)?;
            let (number, kept, _) = self.idle.remove(at).expect("the block that was found");
            self.idle_bytes -= kept.whole.len();
            self.held.insert(number, (kept, false));
            return Ok(Some((number, memory, None)));
        }
        if self.for_good && bytes > IDLE.saturating_sub(self.lent_bytes) {
            return Ok(None);
        }
        let number = self.last.checked_add(1);
        let number = number.context("a lane has lent as many blocks as it can number")?;
        let (whole, descriptor, words) = lend(self.vendor, &self.stream, bytes)?;
        let memory = whole.slice(0..bytes)?;
        self.lent_bytes = self.lent_bytes.saturating_add(whole.len());
        self.last = number;
        self.held.insert(number, (Kept { whole, bytes }, false));
        Ok(Some((number, memory, Some((descriptor, words)))))
    }

    fn finished(&mut self, number: u32) {
        if let Some((_, finished)) = self.held.get_mut(&number) {
            *finished = true;
        }
    }

    /// The tensor that held the block numbered `number` is dropped. The block waits for the
    /// next tensor where a whole transfer landed in it and nothing else of this process can
    /// reach it from now on. Otherwise the lane lets go of it and says so through `gone`, as
    /// it does of the blocks that have waited longest once more wait than it may keep.
    /// Letting go of a block waits for the card's stream, as freeing memory of a card does.
    fn back(&mut self, number: u32, gone: impl Fn(u32)) {
        let Some((kept, finished)) = self.held.remove(&number) else {
            return;
        };
        let length = kept.whole.len();
        // The peer's card writes a block that is lent again, and knows nothing of what this
        // process does with it. What this card was told to do with the block is on its
        // stream by now, and the lane waits for that. Whatever else holds the block's
        // memory, as a captured graph holds what it reads, may tell the card more at any
        // later time, and a range that is still leased may be on no stream yet: such a block is
        // not lent again. A stream that captures records no point.
        let alone = Rc::strong_count(kept.whole.allocation()) == 1 && !kept.whole.allocation().access().has_leases();
        let after = if finished && alone {
            // What earlier work on the card left to report is not this drop's to take: it
            // stays for the next call that can pass it on, before anything that recording
            // the point leaves.
            let card = self.stream.context();
            let earlier = card.check_err();
            let after = self.stream.record_event().ok();
            card.record_err(earlier.and(card.check_err()));
            after
        } else {
            None
        };
        match after {
            Some(after) if self.for_good || length <= IDLE => {
                self.idle_bytes += length;
                self.idle.push_back((number, kept, after));
            }
            _ => gone(number),
        }
        while !self.for_good && self.idle_bytes > IDLE {
            let (oldest, kept, _) = self.idle.pop_front().expect("idle bytes are of idle blocks");
            self.idle_bytes -= kept.whole.len();
            gone(oldest);
        }
    }
}

enum Pools {
    #[cfg(feature = "cuda")]
    Cuda(Pool<clumsy_gpu_driver::Cuda>),
    #[cfg(feature = "hip")]
    Hip(Pool<clumsy_gpu_driver::Hip>),
}

/// The blocks of its card that one lane lends: memory that one whole tensor lands in and
/// then is. The sender's card writes a block, so what crosses is copied once.
///
/// A block is lent as the tensor's memory is: on the stream the card computes on, and for
/// the bytes of that tensor, whose storage holds it. When the last owner of the storage is
/// dropped the block comes back here and waits, up to [a budget](IDLE), for a tensor of as
/// many bytes, since [lending and letting go cost more than a copy saves](IDLE). The peer's
/// card writes a block the moment it is lent again, so one that this card may still read is
/// not lent: a block comes back with the point its card's stream had reached, and waits
/// until the card has passed it.
///
/// A lane keeps one of these for as long as its route stands. A block that outlives the
/// route is freed with its tensor.
pub(crate) struct Blocks {
    device: Device,
    gone: Gone,
    pools: RefCell<Pools>,
}

impl Blocks {
    /// The blocks of the card `device` for the lane that says through `gone` which it let
    /// go of.
    pub(crate) fn over(gone: Gone, device: &Device) -> Result<Self> {
        let pools = match device {
            #[cfg(feature = "cuda")]
            Device::Cuda(card) => Pools::Cuda(Pool::new(card.stream(), "cuda", card.context().keeps_borrowed()?)),
            #[cfg(feature = "hip")]
            Device::Hip(card) => Pools::Hip(Pool::new(card.stream(), "hip", card.context().keeps_borrowed()?)),
            _ => anyhow::bail!("a device that is no card lends no block"),
        };
        Ok(Self {
            device: device.clone(),
            gone,
            pools: RefCell::new(pools),
        })
    }

    /// The device whose card these blocks are of.
    pub(crate) fn device(&self) -> &Device {
        &self.device
    }

    /// A block for a value of `dtype` in `bytes` bytes, and the storage of that value in
    /// it, which gives the block back when its last owner is dropped. `None` where this
    /// lane lends none for it: it lends no more, or its card set out to lend and could not,
    /// which it [says once](unlent). [`fresh`](Block::fresh) is `None` for a block that was
    /// lent before.
    ///
    /// An error is what earlier work on the card left to report. It is that work's failure
    /// and no word on whether the card lends, so it is the caller's to pass on.
    ///
    /// # Safety
    /// The caller reads none of the storage and lets nothing else read it before every byte
    /// of it is written with values of `dtype`, by the peer's card or by range writes.
    pub(crate) unsafe fn take(self: &Rc<Self>, dtype: DType, bytes: usize) -> Result<Option<(Block, Storage)>> {
        match &*self.pools.borrow() {
            #[cfg(feature = "cuda")]
            Pools::Cuda(pool) => pool.stream.context().check_err()?,
            #[cfg(feature = "hip")]
            Pools::Hip(pool) => pool.stream.context().check_err()?,
        }
        // SAFETY: the caller keeps this function's contract, which is that one's.
        let block = unsafe { self.block(dtype, bytes) };
        Ok(block.unwrap_or_else(|error| {
            unlent(&error);
            None
        }))
    }

    /// As [`take`](Self::take), with every failure of the card to lend as an error.
    ///
    /// # Safety
    /// As [`take`](Self::take).
    unsafe fn block(self: &Rc<Self>, dtype: DType, bytes: usize) -> Result<Option<(Block, Storage)>> {
        let taken = match (&mut *self.pools.borrow_mut(), &self.device) {
            #[cfg(feature = "cuda")]
            (Pools::Cuda(pool), Device::Cuda(device)) => pool.take(bytes)?.map(|(number, memory, fresh)| {
                let allocation = crate::CudaAllocation {
                    data: Some(memory),
                    device: device.clone(),
                };
                (number, Allocation::Cuda(allocation), fresh)
            }),
            #[cfg(feature = "hip")]
            (Pools::Hip(pool), Device::Hip(device)) => pool.take(bytes)?.map(|(number, memory, fresh)| {
                let allocation = crate::HipAllocation {
                    data: Some(memory),
                    device: device.clone(),
                };
                (number, Allocation::Hip(allocation), fresh)
            }),
            #[allow(unreachable_patterns)]
            _ => anyhow::bail!("the blocks of a card are of another backend than their device"),
        };
        let Some((number, allocation, fresh)) = taken else {
            return Ok(None);
        };
        // From here on the block comes back when this owner is dropped, whatever fails.
        let loan = Loan {
            blocks: Rc::downgrade(self),
            number,
        };
        let block = PooledAllocation::lent(allocation, loan);
        ensure!(
            StorageFormat::Dense(dtype).storage_alignment() <= block.alignment(),
            "a block of a card requires stronger representation alignment"
        );
        // SAFETY: the caller lets nothing read the storage until every byte of it is written.
        let storage = unsafe { Storage::pooled(dtype, block) };
        Ok(Some((Block { number, bytes, fresh }, storage)))
    }

    /// A whole transfer has landed in the block numbered `number`: it holds a value, and
    /// its descriptor reached the sender.
    pub(crate) fn finished(&self, number: u32) {
        match &mut *self.pools.borrow_mut() {
            #[cfg(feature = "cuda")]
            Pools::Cuda(pool) => pool.finished(number),
            #[cfg(feature = "hip")]
            Pools::Hip(pool) => pool.finished(number),
        }
    }

    fn back(&self, number: u32) {
        // Whatever drops a tensor must not panic here. A block that cannot come back stays
        // lent and held until the route ends.
        let Ok(mut pools) = self.pools.try_borrow_mut() else {
            return;
        };
        match &mut *pools {
            #[cfg(feature = "cuda")]
            Pools::Cuda(pool) => pool.back(number, |number| self.gone.say(number)),
            #[cfg(feature = "hip")]
            Pools::Hip(pool) => pool.back(number, |number| self.gone.say(number)),
        }
    }

    /// How many blocks wait for a tensor, and how many bytes they are.
    #[cfg(test)]
    fn idle(&self) -> (usize, usize) {
        match &*self.pools.borrow() {
            #[cfg(feature = "cuda")]
            Pools::Cuda(pool) => (pool.idle.len(), pool.idle_bytes),
            #[cfg(feature = "hip")]
            Pools::Hip(pool) => (pool.idle.len(), pool.idle_bytes),
        }
    }
}

/// What the storage of a tensor in a [block](Blocks) holds beside its bytes: dropping it
/// gives the block back to the lane that lent it, if that lane still stands.
pub(crate) struct Loan {
    blocks: Weak<Blocks>,
    number: u32,
}

impl fmt::Debug for Loan {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("Loan").field("number", &self.number).finish()
    }
}

impl Drop for Loan {
    fn drop(&mut self) {
        if let Some(blocks) = self.blocks.upgrade() {
            blocks.back(self.number);
        }
    }
}

/// Tell whoever reads this process's standard error that a card set out to lend a block and
/// could not, once for the process: what would have landed there lands as it does with no
/// block, and nothing else would show it.
fn unlent(error: &anyhow::Error) {
    static SAID: Once = Once::new();
    SAID.call_once(|| {
        let line = format!(
            "clumsy mesh: a card lends no block for a tensor to land in, which lands as it does without: {error:#}\n"
        );
        let _ = io::stderr().write_all(line.as_bytes());
    });
}

#[cfg(test)]
mod tests {
    use std::{
        cell::RefCell,
        rc::Rc,
    };

    use clumsy_gpu_driver::{
        GpuBackend,
        Stream,
    };
    use clumsy_runtime::gang::Gone;

    use super::{
        Blocks,
        IDLE,
        Pool,
        SHORTEST,
    };
    use crate::{
        DType,
        Device,
    };

    /// A block that a whole transfer landed in waits for the next tensor of its length and
    /// is lent again under its number with nothing to hand over, and one that no transfer
    /// finished in is let go.
    fn a_block_waits_for_the_next_tensor_of_its_length(device: &Device, settle: impl Fn()) {
        const BYTES: usize = 4 << 20;
        let blocks = Rc::new(Blocks::over(Gone::default(), device).unwrap());
        let take = |bytes| {
            // SAFETY: nothing reads any of these storages.
            let taken = unsafe { blocks.take(DType::U8, bytes) };
            taken.unwrap().expect("a lane that lends")
        };
        let (first, storage) = take(BYTES);
        assert!((first.number, first.bytes, first.fresh.is_some()) == (1, BYTES, true));
        drop(storage);
        assert_eq!(blocks.idle(), (0, 0), "a block nothing landed in waits for a tensor");
        let (second, storage) = take(BYTES);
        assert!((second.number, second.fresh.is_some()) == (2, true));
        blocks.finished(second.number);
        drop(storage);
        let (idle, bytes) = blocks.idle();
        assert!(idle == 1 && bytes >= BYTES, "{idle} blocks of {bytes} bytes wait");
        // The card has passed the point at which the tensor was dropped.
        settle();
        let (other, kept) = take(2 * BYTES);
        assert!((other.number, other.fresh.is_some()) == (3, true));
        let (again, storage) = take(BYTES);
        assert!((again.number, again.fresh.is_none()) == (2, true));
        assert_eq!(blocks.idle(), (0, 0));
        // A tensor that outlives its lane frees its block with itself.
        drop(blocks);
        drop((kept, storage));
    }

    /// A block whose memory something else of this process still holds when its tensor is
    /// dropped, as a captured graph holds what it reads, is not lent again.
    fn a_block_that_is_still_held_is_let_go<B: GpuBackend>(stream: &Rc<Stream<B>>, vendor: &'static str) {
        let mut pool = Pool::new(stream, vendor, false);
        let (number, memory, _) = pool.take(4 << 20).unwrap().expect("a lane that lends");
        pool.finished(number);
        let held = memory.clone();
        drop(memory);
        let said = RefCell::new(Vec::new());
        pool.back(number, |number| said.borrow_mut().push(number));
        assert!(pool.held.is_empty() && pool.idle.is_empty());
        assert_eq!(*said.borrow(), [number]);
        drop(held);
    }

    /// What earlier work on a card left to report is the error of the next tensor that asks
    /// for a block, and no word on whether the card lends. A card that cannot lend gives no
    /// block and no error. A block that comes back leaves what is to report where it was.
    fn a_card_reports_what_earlier_work_left<B: GpuBackend>(device: &Device, card: &Rc<clumsy_gpu_driver::Device<B>>) {
        const BYTES: usize = 4 << 20;
        const LEFT: &str = "left by earlier work";
        let blocks = Rc::new(Blocks::over(Gone::default(), device).unwrap());
        let leave = || card.record_err::<()>(Err(clumsy_gpu_driver::Error::Invalid(LEFT)));
        // SAFETY: nothing reads any of these storages.
        let take = |bytes| unsafe { blocks.take(DType::U8, bytes) };
        leave();
        let error = take(BYTES).err().expect("a block for a tensor after work that failed");
        assert!(format!("{error:#}").contains(LEFT), "{error:#}");
        // No card lends memory of no bytes.
        assert!(take(0).unwrap().is_none());
        let (block, storage) = take(BYTES).unwrap().expect("a lane that lends");
        blocks.finished(block.number);
        leave();
        drop(storage);
        assert_eq!(blocks.idle().0, 1, "a block waits whatever earlier work left to report");
        let left = card.check_err().expect_err("what earlier work left is still to report");
        assert!(left.to_string().contains(LEFT), "{left}");
    }

    /// A block that comes back while its card has work left that it was given before is
    /// passed over, and lent again once the card has done that work. `busy` gives the card
    /// work that lasts: what stands for a kernel that still reads the tensor.
    fn a_block_its_card_may_still_read_is_passed_over<B: GpuBackend>(
        stream: &Rc<Stream<B>>,
        vendor: &'static str,
        busy: impl FnOnce(),
    ) {
        const BYTES: usize = 4 << 20;
        let mut pool = Pool::new(stream, vendor, false);
        let (first, memory, _) = pool.take(BYTES).unwrap().expect("a lane that lends");
        pool.finished(first);
        busy();
        drop(memory);
        pool.back(first, |_| panic!("a block that a whole transfer landed in is let go"));
        let (second, other, fresh) = pool.take(BYTES).unwrap().expect("a lane that lends");
        assert!(
            second != first && fresh.is_some(),
            "a block that its card may still read is lent again"
        );
        stream.synchronize().unwrap();
        let (again, _memory, fresh) = pool.take(BYTES).unwrap().expect("an idle block");
        assert!(again == first && fresh.is_none());
        drop(other);
    }

    /// What a lane keeps of the blocks that come back, for a build that leaves the budget
    /// as it is: one that lets go keeps the newest up to the budget and says which it let
    /// go of, and one that keeps for good lends no more once it has lent the budget.
    fn a_lane_keeps_no_more_than_its_budget<B: GpuBackend>(
        stream: &Rc<Stream<B>>,
        vendor: &'static str,
        for_good: bool,
    ) {
        if IDLE != 1 << 30 {
            return;
        }
        const BYTES: usize = 256 << 20;
        let mut pool = Pool::new(stream, vendor, for_good);
        let taken: Vec<_> = (0..5).map_while(|_| pool.take(BYTES).unwrap()).collect();
        let lends = if for_good { 4 } else { 5 };
        assert_eq!(taken.len(), lends, "a lane lent other than its budget allows");
        let said = RefCell::new(Vec::new());
        for (number, memory, _) in taken {
            pool.finished(number);
            drop(memory);
            pool.back(number, |number| said.borrow_mut().push(number));
        }
        // Four blocks are the budget, and the one that came back first has waited longest.
        let idle: Vec<u32> = pool.idle.iter().map(|(number, ..)| *number).collect();
        assert_eq!(idle, if for_good { [1, 2, 3, 4] } else { [2, 3, 4, 5] });
        assert_eq!(*said.borrow(), if for_good { vec![] } else { vec![1] });
        assert!(pool.idle_bytes <= IDLE);
        stream.synchronize().unwrap();
        let (number, _memory, fresh) = pool.take(BYTES).unwrap().expect("an idle block");
        assert!(number == idle[0] && fresh.is_none());
    }

    /// A lane takes its rule from the driver of its card: where a borrower keeps what it
    /// borrowed the lane lends no more than the budget, and elsewhere it lends on.
    fn a_lane_asks_its_card_what_a_borrower_keeps(device: &Device, keeps: bool) {
        if IDLE != 1 << 30 {
            return;
        }
        let blocks = Rc::new(Blocks::over(Gone::default(), device).unwrap());
        // SAFETY: nothing reads any of these storages.
        let take = || unsafe { blocks.take(DType::U8, 256 << 20) }.unwrap();
        let taken: Vec<_> = (0..5).map_while(|_| take()).collect();
        assert_eq!(
            taken.len(),
            if keeps { 4 } else { 5 },
            "a lane lent other than its card's driver allows"
        );
    }

    /// The bytes of the memory a test has its card fill, and how many times over: work
    /// that lasts far longer than the calls between a block's return and its next lending.
    const SCRATCH: usize = 1 << 30;
    const FILLS: usize = 8;

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a CUDA device; run explicitly with --ignored"]
    fn a_cuda_block_waits_for_the_next_tensor_of_its_length() {
        let card = crate::CudaDevice::new(0).unwrap();
        let device = Device::Cuda(card.clone());
        a_block_waits_for_the_next_tensor_of_its_length(&device, || card.stream().synchronize().unwrap());
        a_block_that_is_still_held_is_let_go(card.stream(), "cuda");
        a_card_reports_what_earlier_work_left(&device, card.context());
        let stream = card.stream().clone();
        // SAFETY: nothing reads the memory, which the card only fills.
        let mut scratch = unsafe { stream.alloc::<u8>(SCRATCH) }.unwrap();
        a_block_its_card_may_still_read_is_passed_over(&stream, "cuda", || {
            let (address, _guard) = scratch.device_ptr_mut(&stream).unwrap();
            for _ in 0..FILLS {
                // SAFETY: the memory is this test's own, on this stream, and outlives the
                // fills: its drop waits for the stream or frees in the stream's order.
                unsafe { stream.memset_d8(address, 0, SCRATCH) }.unwrap();
            }
        });
        drop(scratch);
        a_lane_keeps_no_more_than_its_budget(card.stream(), "cuda", false);
        a_lane_asks_its_card_what_a_borrower_keeps(&device, card.context().keeps_borrowed().unwrap());
    }

    #[cfg(feature = "hip")]
    #[test]
    #[ignore = "requires a HIP device; run explicitly with --ignored"]
    fn a_hip_block_waits_for_the_next_tensor_of_its_length() {
        let card = crate::HipDevice::new(0).unwrap();
        let device = Device::Hip(card.clone());
        a_block_waits_for_the_next_tensor_of_its_length(&device, || card.stream().synchronize().unwrap());
        a_block_that_is_still_held_is_let_go(card.stream(), "hip");
        a_card_reports_what_earlier_work_left(&device, card.context());
        let stream = card.stream().clone();
        // SAFETY: nothing reads the memory, which the card only fills.
        let mut scratch = unsafe { stream.alloc::<u8>(SCRATCH) }.unwrap();
        a_block_its_card_may_still_read_is_passed_over(&stream, "hip", || {
            let (address, _guard) = scratch.device_ptr_mut(&stream).unwrap();
            for _ in 0..FILLS {
                // SAFETY: the memory is this test's own, on this stream, and outlives the
                // fills: its drop waits for the stream or frees in the stream's order.
                unsafe { stream.memset_d8(address, 0, SCRATCH) }.unwrap();
            }
        });
        drop(scratch);
        // A HIP card's runtime is of either kind, and a lane's bookkeeping holds on any.
        a_lane_keeps_no_more_than_its_budget(card.stream(), "hip", true);
        a_lane_keeps_no_more_than_its_budget(card.stream(), "hip", false);
        a_lane_asks_its_card_what_a_borrower_keeps(&device, card.context().keeps_borrowed().unwrap());
    }

    #[test]
    fn the_build_says_the_shortest_chunk_a_card_takes() {
        let set = std::env::var("CLUMSY_CONFIG_SET").unwrap_or_default();
        let asked = (set.split(',').filter_map(|setting| setting.trim().split_once('=')))
            .find(|(key, _)| key.trim() == "clumsy.mesh.card.min_chunk_bytes")
            .map(|(_, length)| length.trim().to_owned());
        // The test reads the environment it runs in, which is the one its crate was built in
        // when Cargo runs it. A length of null is no length.
        match asked.as_deref().filter(|asked| *asked != "null") {
            Some(asked) => assert_eq!(
                asked.parse(),
                Ok(SHORTEST),
                "CLUMSY_CONFIG_SET must rebuild the shortest chunk a card takes"
            ),
            // A file may set it as well. Without one the source says.
            None if std::env::var_os("CLUMSY_CONFIG").is_none() => assert_eq!(SHORTEST, 1 << 20),
            None => {}
        }
    }
}
