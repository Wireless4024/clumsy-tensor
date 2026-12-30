//! The transitions computed: what one coordinate sends, receives and builds.
//!
//! A coordinate takes part in a transition when the result lives there. Everything received is
//! combined in ascending index order along the axis, so every coordinate adds the same terms
//! in the same order. A carrier that adds the terms of a sum in one place adds them in that
//! order too, and hands each coordinate the result. The candidates of a maximum are not added:
//! they are laid side by side in that order, for the coordinate to choose among. The result is
//! never tracked.

use anyhow::Context as _;
use futures_util::future::{
    LocalBoxFuture,
    try_join,
    try_join_all,
};

use super::scope::Seat;
use super::{
    Exchange,
    ExchangeKey,
    Landing,
    MeshAxis,
    MeshCoord,
    OpClass,
    PieceMap,
    PieceSet,
    ReduceKind,
    Spread,
    Transition,
    ValueLabel,
};
use crate::operation::shape::cat;
use crate::{
    DType,
    Device,
    Result,
    Tensor,
};

/// Compute step `step` of the seat's plan, a transition, from this coordinate's local tensor
/// of its source. `None` means no tensor here at this step: the placement
/// excludes this coordinate, or the gather is deferred to each use.
pub(super) async fn run(seat: &Seat, step: u32, source: Option<&Tensor>) -> Result<Option<Tensor>> {
    let plan = &seat.plan;
    let planned = &plan.steps()[step as usize];
    let OpClass::Transition(transition) = &planned.class else {
        anyhow::bail!("step {step} is not a transition");
    };
    let from = &plan.values()[planned.operands[0].0 as usize].label;
    let to = &plan.values()[plan.inputs() + step as usize].label;
    if let Transition::TakeShard {
        axis,
        tensor_axis,
        pieces,
    } = transition
    {
        if !to.layout.holds(seat.coord) {
            return Ok(None);
        }
        let whole = source
            .context("the source of a transition has no local tensor here")?
            .detach();
        let held = pieces.held_by(seat.coord.index(*axis));
        return Ok(Some(take(&whole, *tensor_axis, &held).await?));
    }
    // A borrowed view has entries at its uses, not at its declaration.
    let Some(entry) = plan.forward_entry(step) else {
        debug_assert!(matches!(transition, Transition::AllGather { .. }));
        return Ok(None);
    };
    exchange(seat, entry, transition, from, to, source).await
}

/// Carry out entry `entry` of the seat's plan at this coordinate: `transition` takes what is
/// spread as `from` to what is spread as `to`. A gather moves a value even on replay;
/// the other backward entries move cotangents. Both labels give local shapes and types.
/// `None` means the result does not live at this coordinate.
///
/// What a coordinate sends and what it waits for are in flight together: a hand-off may hold a
/// send until its receiver waits, and every coordinate of the axis sends before it has all it
/// receives.
pub(super) async fn exchange(
    seat: &Seat,
    entry: u32,
    transition: &Transition,
    from: &ValueLabel,
    to: &ValueLabel,
    source: Option<&Tensor>,
) -> Result<Option<Tensor>> {
    let exchanged = exchanged(seat, entry, transition, from, to, source);
    #[cfg(feature = "fastrace")]
    let exchanged = super::tracing::transition(seat, entry, transition, exchanged);
    exchanged.await
}

/// What [`exchange`] carries out.
async fn exchanged(
    seat: &Seat,
    entry: u32,
    transition: &Transition,
    from: &ValueLabel,
    to: &ValueLabel,
    source: Option<&Tensor>,
) -> Result<Option<Tensor>> {
    let Some(dims) = to.local_dims(seat.coord) else {
        return Ok(None);
    };
    let lane = Lane {
        exchange: seat.exchange.as_ref(),
        pass: seat.pass,
        coord: seat.coord,
        device: &seat.device,
        extent: seat.plan.mesh().extent(transition.axis()),
        entry,
        axis: transition.axis(),
        dtype: to.format.value_dtype(),
    };
    let own = lane.own();
    // The history of the source ends here.
    let source = source.map(Tensor::detach);
    let present = || {
        source
            .as_ref()
            .context("the source of a transition has no local tensor here")
    };

    let result = match transition {
        Transition::BroadcastFrom { root, .. } => {
            if let Some(broadcast) = seat.exchange.broadcast(
                seat.pass,
                entry,
                seat.coord,
                (lane.axis, *root),
                source.as_ref(),
                lane.landing(&dims),
            ) {
                broadcast.await?
            } else if own == *root {
                let whole = present()?;
                lane.share(whole).await?;
                whole.clone()
            } else {
                lane.receive(*root, &dims).await?
            }
        }
        Transition::AllReduce { .. } => {
            let mine = present()?;
            let candidates = matches!(
                from.layout.spread(lane.axis),
                Some(Spread::Partial(ReduceKind::MaxWithIndex))
            );
            if candidates {
                try_join(lane.share(mine), lane.collect(mine, from)).await?.1
            } else if let Some(sum) =
                seat.exchange
                    .sum(seat.pass, entry, seat.coord, lane.axis, mine, lane.landing(&dims))
            {
                sum.await?
            } else {
                try_join(lane.share(mine), lane.sum(mine, &dims)).await?.1
            }
        }
        Transition::ReduceScatter {
            tensor_axis, pieces, ..
        } => {
            let mine = present()?;
            if let Some(scatter) = seat.exchange.shards(seat.pass, entry, seat.coord, transition, to, mine) {
                return scatter.await.map(Some);
            }
            let mut parts = Vec::new();
            for peer in lane.peers() {
                parts.push((peer, take(mine, *tensor_axis, &pieces.held_by(peer)).await?));
            }
            let kept = take(mine, *tensor_axis, &pieces.held_by(own)).await?;
            let sends = try_join_all(parts.iter().map(|(peer, part)| lane.send(*peer, part)));
            try_join(sends, lane.sum(&kept, &dims)).await?.1
        }
        Transition::AllGather { .. } => {
            let mine = present()?;
            if let Some(gather) = seat
                .exchange
                .shards(seat.pass, entry, seat.coord, transition, from, mine)
            {
                return gather.await.map(Some);
            }
            lane.gather(mine, from).await?
        }
        Transition::TakeShard { .. } => anyhow::bail!("taking a shard exchanges nothing"),
    };
    Ok(Some(result))
}

// Only a World gathers an update, and `wasm32` has none to enter.
#[cfg(not(target_arch = "wasm32"))]
pub(super) async fn gather_update(
    exchange: &dyn Exchange,
    pass: u64,
    entry: u32,
    coord: MeshCoord,
    shard: &ValueLabel,
    mine: &Tensor,
) -> Result<Tensor> {
    let axis = MeshAxis::Replica;
    let lane = Lane {
        exchange,
        pass,
        entry,
        coord,
        axis,
        device: &mine.device().to_owned(),
        extent: shard.layout.mesh().extent(axis),
        dtype: shard.format.value_dtype(),
    };
    lane.gather(mine, shard).await
}

/// The hand-offs of one entry as one coordinate takes part in them.
struct Lane<'a> {
    exchange: &'a dyn Exchange,
    pass: u64,
    coord: MeshCoord,
    device: &'a Device,
    extent: u32,
    entry: u32,
    axis: MeshAxis,
    /// The element type the entry carries.
    dtype: DType,
}

impl<'a> Lane<'a> {
    async fn gather(&self, mine: &Tensor, from: &ValueLabel) -> Result<Tensor> {
        let Some(Spread::Shard { tensor_axis, pieces }) = from.layout.spread(self.axis) else {
            anyhow::bail!("entry {} gathers what is not sharded along its axis", self.entry);
        };
        let gather = async {
            let mut shards = Vec::with_capacity(self.extent as usize);
            for holder in 0..self.extent {
                let shard = if holder == self.own() {
                    mine.clone()
                } else {
                    let held = from.local_dims(self.at(holder));
                    self.receive(holder, &held.context("a peer along the axis holds its shard")?)
                        .await?
                };
                shards.push(shard);
            }
            assemble(shards, *tensor_axis, pieces).await
        };
        Ok(try_join(self.share(mine), gather).await?.1)
    }

    fn own(&self) -> u32 {
        self.coord.index(self.axis)
    }

    /// The coordinate at `index` along the axis.
    fn at(&self, index: u32) -> MeshCoord {
        self.coord.with(self.axis, index)
    }

    fn peers(&self) -> impl Iterator<Item = u32> + use<> {
        let own = self.own();
        (0..self.extent).filter(move |&peer| peer != own)
    }

    fn send<'b>(&self, peer: u32, payload: &'b Tensor) -> LocalBoxFuture<'b, Result<()>>
    where
        'a: 'b,
    {
        let key = ExchangeKey::new(self.pass, self.entry, self.coord, self.at(peer));
        self.exchange.send(key, payload)
    }

    /// Hand `payload` to every peer. An axis of one coordinate has no peer, and nothing is read
    /// back from the device.
    async fn share(&self, payload: &Tensor) -> Result<()> {
        try_join_all(self.peers().map(|peer| self.send(peer, payload))).await?;
        Ok(())
    }

    /// What `peer` sends here, in the shape `dims`.
    fn receive<'b>(&self, peer: u32, dims: &'b [usize]) -> LocalBoxFuture<'b, Result<Tensor>>
    where
        'a: 'b,
    {
        let key = ExchangeKey::new(self.pass, self.entry, self.at(peer), self.coord);
        self.exchange.receive(key, self.landing(dims))
    }

    fn landing<'b>(&self, dims: &'b [usize]) -> Landing<'b>
    where
        'a: 'b,
    {
        Landing {
            dtype: self.dtype,
            dims,
            device: self.device,
        }
    }

    /// The sum along the axis in ascending index order, with `mine` as this coordinate's term.
    async fn sum(&self, mine: &Tensor, dims: &[usize]) -> Result<Tensor> {
        let own = self.own();
        let mut sum = None;
        for index in 0..self.extent {
            let term = if index == own {
                mine.clone()
            } else {
                self.receive(index, dims).await?
            };
            sum = Some(add(sum, term).await?);
        }
        sum.context("a mesh axis has a coordinate")
    }

    /// What every coordinate along the axis holds of `from`, side by side along the last tensor
    /// axis in ascending index order, with `mine` as this coordinate's.
    async fn collect(&self, mine: &Tensor, from: &ValueLabel) -> Result<Tensor> {
        let own = self.own();
        let mut held = Vec::with_capacity(self.extent as usize);
        for index in 0..self.extent {
            held.push(if index == own {
                mine.clone()
            } else {
                let dims = from
                    .local_dims(self.at(index))
                    .context("a peer along the axis holds its candidate")?;
                self.receive(index, &dims).await?
            });
        }
        cat(&held[..], mine.rank() - 1).await
    }
}

pub(super) async fn add(sum: Option<Tensor>, term: Tensor) -> Result<Tensor> {
    match sum {
        Some(sum) => sum.add(&term).await,
        None => Ok(term),
    }
}

/// Reassemble packed shards in logical order, including interleaved cuts.
pub(super) async fn assemble(shards: Vec<Tensor>, axis: usize, pieces: &PieceMap) -> Result<Tensor> {
    let mut parts = Vec::with_capacity(pieces.piece_count());
    for (holder, shard) in shards.into_iter().enumerate() {
        for (global, local) in pieces.held_by(holder as u32).ranges() {
            parts.push((global.start, shard.narrow(axis, local.start, local.len())?));
        }
    }
    parts.sort_by_key(|(start, _)| *start);
    let parts: Vec<_> = parts.into_iter().map(|(_, part)| part).collect();
    cat(&parts[..], axis).await
}

/// The pieces of `set` cut out of tensor axis `tensor_axis` of a whole local tensor, in global
/// order.
pub(super) async fn take(whole: &Tensor, tensor_axis: usize, set: &PieceSet) -> Result<Tensor> {
    let parts = set
        .ranges()
        .map(|(global, _)| whole.narrow(tensor_axis, global.start, global.len()))
        .collect::<Result<Vec<_>>>()?;
    match &parts[..] {
        [only] => Ok(only.clone()),
        parts => cat(parts, tensor_axis).await,
    }
}
