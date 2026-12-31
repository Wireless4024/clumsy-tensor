//! The hand-off between coordinates that run in the members of one gang.

use std::rc::Rc;
use std::time::Duration;
use zerocopy::{
    FromBytes,
    Immutable,
    IntoBytes,
    byteorder::big_endian::{
        U32,
        U64,
    },
};

use clumsy_runtime::gang::{
    Announced,
    Attempt,
    HostLanding,
    Mismatch,
    Refusal,
    Route,
};
use futures_util::future::{
    LocalBoxFuture,
    try_join_all,
};
use futures_util::{
    FutureExt as _,
    TryFutureExt as _,
};

use super::payload::{
    Incoming,
    Outgoing,
};
use super::{
    Exchange,
    ExchangeKey,
    Landing,
    MeshAxis,
    MeshCoord,
    MeshShape,
    SemanticPlan,
};
use crate::bytes::{
    from_le_bytes,
    to_le_bytes,
};
use crate::{
    Result,
    Tensor,
};

/// Which slot of a gang runs which coordinate of a mesh.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Seating {
    /// The coordinate each slot runs.
    coords: Box<[MeshCoord]>,
}

impl Seating {
    /// One coordinate per slot, in the order [`MeshShape::coords`] gives them.
    pub fn in_order(mesh: MeshShape) -> Self {
        Self {
            coords: mesh.coords().collect(),
        }
    }

    /// One coordinate per slot: those of replica `replica`, in the order
    /// [`MeshShape::coords`] gives them. This seats one gang of a job whose gangs are the
    /// replicas of `mesh`.
    pub fn column(mesh: MeshShape, replica: u32) -> Self {
        let of_replica = |coord: &MeshCoord| coord.index(MeshAxis::Replica) == replica;
        Self {
            coords: mesh.coords().filter(of_replica).collect(),
        }
    }

    /// The number of slots the seating fills.
    pub fn slots(&self) -> u32 {
        self.coords.len() as u32
    }

    /// The coordinate `slot` runs.
    pub fn coord(&self, slot: u32) -> Option<MeshCoord> {
        self.coords.get(slot as usize).copied()
    }

    /// The slot that runs `coord`.
    pub fn slot(&self, coord: MeshCoord) -> Option<u32> {
        let at = self.coords.iter().position(|seated| *seated == coord)?;
        Some(at as u32)
    }
}

/// A hand-off between coordinates seated at the slots of a gang. A payload crosses as
/// little-endian bytes over the route between the two members, named by its whole key: a
/// sender whose receiver waits under another key, another pass for one, is told both keys
/// before a byte moves, and the attempt ends for both.
///
/// A gang carries one ordered pass at a time. A route moves one transfer each way, so
/// both members must agree on the order in each direction. Distinct keys detect a mismatch;
/// they do not let independent runs overtake one another. A pipeline can keep several local
/// runs in flight because its schedule orders all transfers between stages.
pub struct GangExchange {
    attempt: Rc<Attempt>,
    pub(super) seating: Seating,
}

impl GangExchange {
    /// The hand-off of `attempt` under `seating`, which must fill exactly the gang's slots. A
    /// seating that does not is [refused](Refusal): the gang was started for another mesh.
    pub fn new(attempt: Rc<Attempt>, seating: Seating) -> Result<Self> {
        let slots = attempt.gang().slots;
        if seating.slots() != slots {
            let filled = seating.slots();
            let refusal = Refusal::new(format!("the seating fills {filled} slots and the gang has {slots}"));
            return Err(refusal.into());
        }
        Ok(Self { attempt, seating })
    }

    /// The attempt this hand-off runs in.
    pub(super) fn attempt(&self) -> &Attempt {
        &self.attempt
    }

    /// The coordinate this member runs.
    pub fn coord(&self) -> MeshCoord {
        let seated = self.seating.coord(self.attempt.slot());
        seated.expect("the seating fills the gang's slots")
    }

    /// Check with every other member that it follows `plan`, by the plan's digest. A member
    /// that derived another row is refused, and with it the gang, before anything runs. Every
    /// member checks its plans in the same order, before the gang [starts](Self::start).
    pub async fn agree(&self, plan: &SemanticPlan) -> Result<()> {
        let digest = plan.digest();
        let slot = self.attempt.slot();
        let peers = (0..self.seating.slots()).filter(|peer| *peer != slot);
        let agreed = peers.map(|peer| {
            let digest = &digest;
            async move { self.attempt.route(peer)?.agree("plan digest", digest).await }
        });
        try_join_all(agreed).await?;
        Ok(())
    }

    /// Report this member ready and wait until every member is. The passes follow.
    pub fn start(&self) -> impl Future<Output = Result<()>> + '_ {
        self.attempt.start().err_into()
    }

    /// Wait for `wait`, which may take as long as it likes, as [`Attempt::idle`] does.
    pub fn idle<'a, T: 'a>(&'a self, wait: impl Future<Output = T> + 'a) -> impl Future<Output = Result<T>> + 'a {
        self.attempt.idle(wait).err_into()
    }

    /// Pass the point `name`, as [`Attempt::point`] does.
    pub fn point<'a>(&'a self, name: &'a str) -> impl Future<Output = Result<()>> + 'a {
        self.attempt.point(name).err_into()
    }

    /// Wait for `wait` within `deadline`, as [`Attempt::within`] does.
    pub fn within<'a, T: 'a>(
        &'a self,
        deadline: Duration,
        wait: impl Future<Output = T> + 'a,
    ) -> impl Future<Output = Option<T>> + 'a {
        self.attempt.within(deadline, wait)
    }

    /// Announce the pass `pass` to every other member, as [`Attempt::begin`] does.
    pub fn begin<'a>(&'a self, pass: u64, note: &'a [u8]) -> impl Future<Output = Result<()>> + 'a {
        self.attempt.begin(pass, note).err_into()
    }

    /// Wait for the next pass another member announces, as [`Attempt::announced`] does.
    pub fn announced(&self) -> impl Future<Output = Result<Option<Announced>>> + '_ {
        self.attempt.announced().err_into()
    }

    /// Part from every other member, once every pass is done.
    pub fn finish(&self) -> impl Future<Output = Result<()>> + '_ {
        self.attempt.finish().err_into()
    }

    /// Host credit reservations mapped by this member, once per peer.
    pub fn host_staging_bytes(&self) -> u64 {
        self.counted(Route::host_staging_bytes)
    }

    /// Total payload sent and received within this gang, over every route.
    pub fn payload_bytes(&self) -> u64 {
        self.counted(Route::payload_bytes)
    }

    /// The bytes this member's routes moved in the memory of a card, as [`Route::card_bytes`]
    /// counts them.
    pub fn card_bytes(&self) -> u64 {
        self.counted(Route::card_bytes)
    }

    /// The bytes this member's routes received where they land, as [`Route::block_bytes`]
    /// counts them.
    pub fn block_bytes(&self) -> u64 {
        self.counted(Route::block_bytes)
    }

    /// What the routes of this member to every other count, together.
    fn counted(&self, count: fn(&Route) -> u64) -> u64 {
        let slot = self.attempt.slot();
        let peers = (0..self.seating.slots()).filter(|peer| *peer != slot);
        peers.filter_map(|peer| self.attempt.route(peer).ok()).map(count).sum()
    }

    fn route(&self, peer: MeshCoord) -> Result<&Route> {
        let slot = self.seating.slot(peer);
        let slot = slot.ok_or_else(|| anyhow::anyhow!("no slot of the gang runs {peer:?}"))?;
        Ok(self.attempt.route(slot)?)
    }
}

/// The bytes that name an exchange on a route: big-endian fields with nothing between them. The
/// coordinates of the two ends follow the pass and the entry, an index for each axis in the order
/// of [`MeshAxis::ALL`].
#[derive(FromBytes, IntoBytes, Immutable)]
#[repr(C)]
struct Label {
    pass: U64,
    entry: U32,
    sender: [U32; 3],
    receiver: [U32; 3],
}

fn label(key: ExchangeKey) -> Label {
    let indices = |coord: MeshCoord| MeshAxis::ALL.map(|axis| U32::new(coord.index(axis)));
    Label {
        pass: U64::new(key.pass()),
        entry: U32::new(key.entry()),
        sender: indices(key.sender()),
        receiver: indices(key.receiver()),
    }
}

fn key(label: &[u8]) -> Option<ExchangeKey> {
    let label = Label::read_from_bytes(label).ok()?;
    let coord = |[replica, stage, slice]: [U32; 3]| MeshCoord::new(replica.get(), stage.get(), slice.get());
    Some(ExchangeKey::new(
        label.pass.get(),
        label.entry.get(),
        coord(label.sender),
        coord(label.receiver),
    ))
}

/// A route's failure in the words of the mesh: a transfer the two ends name differently is
/// told by both keys, above the route's own error.
fn told(error: std::io::Error) -> anyhow::Error {
    let named = error.get_ref().and_then(|inner| inner.downcast_ref::<Mismatch>());
    let keys = named.and_then(|mismatch| Some((key(&mismatch.asked.0)?, key(&mismatch.sent.0)?, mismatch)));
    let retold = keys.map(|(asked, sent, mismatch)| {
        format!(
            "slot {} waits for {asked:?} of {} bytes and is sent {sent:?} of {} bytes",
            mismatch.receiver, mismatch.asked.1, mismatch.sent.1,
        )
    });
    let error = anyhow::Error::from(error);
    match retold {
        Some(retold) => error.context(retold),
        None => error,
    }
}

impl Exchange for GangExchange {
    fn send<'a>(&'a self, key: ExchangeKey, payload: &'a Tensor) -> LocalBoxFuture<'a, Result<()>> {
        async move {
            let route = self.route(key.receiver())?;
            if let Some(payload) = Outgoing::of(payload)? {
                return route.send(label(key).as_bytes(), &payload).await.map_err(told);
            }
            let bytes = to_le_bytes(payload).await?;
            route.send(label(key).as_bytes(), &bytes).await.map_err(told)
        }
        .boxed_local()
    }

    fn receive<'a>(&'a self, key: ExchangeKey, landing: Landing<'a>) -> LocalBoxFuture<'a, Result<Tensor>> {
        async move {
            let route = self.route(key.sender())?;
            let bytes = landing.bytes();
            let bytes = bytes.ok_or_else(|| anyhow::anyhow!("the landing of {key:?} is larger than memory"))?;
            if let Some(mut room) = Incoming::room(bytes, landing.dtype, landing.dims, landing.device)? {
                route
                    .receive(label(key).as_bytes(), bytes, &mut room)
                    .await
                    .map_err(told)?;
                return room.landed();
            }
            let mut host = HostLanding::new(bytes);
            route
                .receive(label(key).as_bytes(), bytes, &mut host)
                .await
                .map_err(told)?;
            from_le_bytes(&host.into_bytes(), landing.dtype, landing.dims, landing.device).await
        }
        .boxed_local()
    }

    fn poison(&self, cause: &str) {
        self.attempt.poison(cause);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bytes_of_a_label_are_its_fields_in_order() {
        let named = ExchangeKey::new(
            0x0102_0304_0506_0708,
            9,
            MeshCoord::new(10, 11, 12),
            MeshCoord::new(13, 14, 15),
        );
        let mut bytes = 0x0102_0304_0506_0708_u64.to_be_bytes().to_vec();
        for word in 9..=15_u32 {
            bytes.extend(word.to_be_bytes());
        }
        assert_eq!(label(named).as_bytes(), bytes);
        assert_eq!((size_of::<Label>(), align_of::<Label>()), (36, 1));
        let read = key(&bytes).map(|read| label(read).as_bytes().to_vec());
        assert_eq!(read, Some(bytes.clone()));
        assert!(key(&bytes[..35]).is_none());
    }
}
