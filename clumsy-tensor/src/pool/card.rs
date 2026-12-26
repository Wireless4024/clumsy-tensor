//! Memory of a card that two processes on one host lend each other, slot by slot.
//!
//! One process lends memory of its card for a fixed number of slots and hands the other the
//! descriptor that names it, with a few words. The other borrows it, which maps it on its own
//! card. A sender then copies a range of a tensor on its card into a slot of what it
//! borrowed, and the receiver copies that slot of what it lent into a tensor on its card:
//! neither copy passes through host memory. Which slot is written and read when is the two
//! processes' to agree, as a [gang](clumsy_runtime::gang) does by the slots of a route.
//!
//! A card reaches what another card of its vendor lent where its driver lets it. On HIP that
//! is the same card alone: two processes that share one. Nothing crosses between two vendors.

use std::{
    any::Any,
    io,
    ops::Range,
    rc::Rc,
};

use anyhow::{
    Context as _,
    ensure,
};
use clumsy_gpu_driver::{
    Buffer,
    GpuBackend,
    Lent,
    ReadLease,
    Stream,
    WriteLease,
};
use clumsy_runtime::gang::{
    CardWait,
    Descriptor,
    Lender,
};

use crate::{
    Device,
    ReadRange,
    Result,
    WriteRange,
    storage::{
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

    /// The first `length` bytes of the slot numbered `number`.
    fn slot(&self, number: usize, length: usize) -> Result<Range<usize>> {
        let bytes = match &self.memory {
            #[cfg(feature = "cuda")]
            Memory::Cuda(memory) => memory.len(),
            #[cfg(feature = "hip")]
            Memory::Hip(memory) => memory.len(),
        };
        let start = number.checked_mul(self.slot_bytes);
        let within = start.filter(|start| length <= self.slot_bytes && bytes - self.slot_bytes >= *start);
        let start = within.context("a chunk lies outside the slots of a card")?;
        Ok(start..start + length)
    }

    /// Copy `source`, which lies on the card that reaches this memory, over the start of the
    /// slot numbered `number`.
    pub(crate) async fn fill(&self, number: usize, source: &ReadRange) -> Result<()> {
        ensure!(
            source.device().same_device(&self.device.as_ref()),
            "a chunk on another device is copied into the memory of a card"
        );
        let range = self.slot(number, source.len())?;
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

#[cfg(test)]
mod tests {
    use super::SHORTEST;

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
