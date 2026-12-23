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
    ExchangeKey,
    Landing,
    MeshAxis,
    MeshCoord,
    OpClass,
    PieceSet,
    ReduceKind,
    Spread,
    Transition,
    ValueLabel,
};
use crate::operation::shape::cat;
use crate::{
    DType,
    Result,
    Tensor,
};

/// Compute step `step` of the seat's plan, a transition, from this coordinate's local tensor
/// of its source. `None` means the result does not live at this coordinate.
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
    let entry = plan
        .forward_entry(step)
        .context("an exchanging transition has an entry")?;
    exchange(seat, entry, transition, from, to, source).await
}

/// Carry out entry `entry` of the seat's plan at this coordinate: `transition` takes what is
/// spread as `from` to what is spread as `to`. A forward entry moves a value, a backward entry
/// a cotangent, and the two labels say which shape and element type each coordinate holds.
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
        seat,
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
        Transition::BroadcastFrom { root, .. } if own == *root => {
            let whole = present()?;
            lane.share(whole).await?;
            whole.clone()
        }
        Transition::BroadcastFrom { root, .. } => lane.receive(*root, &dims).await?,
        Transition::AllReduce { .. } => {
            let mine = present()?;
            let candidates = matches!(
                from.layout.spread(lane.axis),
                Some(Spread::Partial(ReduceKind::MaxWithIndex))
            );
            if candidates {
                try_join(lane.share(mine), lane.collect(mine, from)).await?.1
            } else if let Some(sum) = lane.summed(mine, &dims) {
                sum.await?
            } else {
                try_join(lane.share(mine), lane.sum(mine, &dims)).await?.1
            }
        }
        Transition::ReduceScatter {
            tensor_axis, pieces, ..
        } => {
            let mine = present()?;
            let mut parts = Vec::new();
            for peer in lane.peers() {
                parts.push((peer, take(mine, *tensor_axis, &pieces.held_by(peer)).await?));
            }
            let kept = take(mine, *tensor_axis, &pieces.held_by(own)).await?;
            let sends = try_join_all(parts.iter().map(|(peer, part)| lane.send(*peer, part)));
            try_join(sends, lane.sum(&kept, &dims)).await?.1
        }
        Transition::AllGather { .. } => {
            let Some(Spread::Shard { tensor_axis, pieces }) = from.layout.spread(lane.axis) else {
                anyhow::bail!("entry {entry} gathers what is not sharded along its axis");
            };
            let mine = present()?;
            let gather = async {
                // Every piece, keyed by where it starts on the logical axis.
                let mut parts = Vec::new();
                for holder in 0..lane.extent() {
                    let shard = if holder == own {
                        mine.clone()
                    } else {
                        let held = from.local_dims(lane.at(holder));
                        lane.receive(holder, &held.context("a peer along the axis holds its shard")?)
                            .await?
                    };
                    for (global, local) in pieces.held_by(holder).ranges() {
                        parts.push((global.start, shard.narrow(*tensor_axis, local.start, local.len())?));
                    }
                }
                parts.sort_by_key(|(start, _)| *start);
                let parts: Vec<Tensor> = parts.into_iter().map(|(_, part)| part).collect();
                cat(&parts[..], *tensor_axis).await
            };
            try_join(lane.share(mine), gather).await?.1
        }
        Transition::TakeShard { .. } => anyhow::bail!("taking a shard exchanges nothing"),
    };
    Ok(Some(result))
}

/// The hand-offs of one entry as one coordinate takes part in them.
struct Lane<'a> {
    seat: &'a Seat,
    entry: u32,
    axis: MeshAxis,
    /// The element type the entry carries.
    dtype: DType,
}

impl<'a> Lane<'a> {
    fn own(&self) -> u32 {
        self.seat.coord.index(self.axis)
    }

    fn extent(&self) -> u32 {
        self.seat.plan.mesh().extent(self.axis)
    }

    /// The coordinate at `index` along the axis.
    fn at(&self, index: u32) -> MeshCoord {
        self.seat.coord.with(self.axis, index)
    }

    fn peers(&self) -> impl Iterator<Item = u32> + use<> {
        let own = self.own();
        (0..self.extent()).filter(move |&peer| peer != own)
    }

    fn send<'b>(&self, peer: u32, payload: &'b Tensor) -> LocalBoxFuture<'b, Result<()>>
    where
        'a: 'b,
    {
        let seat = self.seat;
        let key = ExchangeKey::new(seat.pass, self.entry, seat.coord, self.at(peer));
        seat.exchange.send(key, payload)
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
        let seat = self.seat;
        let key = ExchangeKey::new(seat.pass, self.entry, self.at(peer), seat.coord);
        let landing = Landing {
            dtype: self.dtype,
            dims,
            device: &seat.device,
        };
        seat.exchange.receive(key, landing)
    }

    /// The sum along the axis as the carrier adds it, with `mine` as this coordinate's term, or
    /// `None` when the carrier leaves the adding to the coordinates.
    fn summed<'b>(&self, mine: &'b Tensor, dims: &'b [usize]) -> Option<LocalBoxFuture<'b, Result<Tensor>>>
    where
        'a: 'b,
    {
        let seat = self.seat;
        let landing = Landing {
            dtype: self.dtype,
            dims,
            device: &seat.device,
        };
        seat.exchange
            .sum(seat.pass, self.entry, seat.coord, self.axis, mine, landing)
    }

    /// The sum along the axis in ascending index order, with `mine` as this coordinate's term.
    async fn sum(&self, mine: &Tensor, dims: &[usize]) -> Result<Tensor> {
        let own = self.own();
        let mut sum = None;
        for index in 0..self.extent() {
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
        let mut held = Vec::with_capacity(self.extent() as usize);
        for index in 0..self.extent() {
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

async fn add(sum: Option<Tensor>, term: Tensor) -> Result<Tensor> {
    match sum {
        Some(sum) => sum.add(&term).await,
        None => Ok(term),
    }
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
