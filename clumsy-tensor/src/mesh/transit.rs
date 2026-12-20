//! The transitions computed: what one coordinate sends, receives and builds.
//!
//! A coordinate takes part in a transition when the result lives there. Everything received is
//! combined in ascending index order along the axis, so every coordinate adds the same terms
//! in the same order. The result is never tracked.

use anyhow::Context as _;

use super::scope::Seat;
use super::{
    ExchangeKey,
    OpClass,
    PieceSet,
    Spread,
    Transition,
    ValueLabel,
};
use crate::bytes::{
    from_le_bytes,
    to_le_bytes,
};
use crate::operation::shape::cat;
use crate::{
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
pub(super) async fn exchange(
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
    let axis = transition.axis();
    let own = seat.coord.index(axis);
    let extent = seat.plan.mesh().extent(axis);
    // The history of the source ends here.
    let source = source.map(Tensor::detach);
    let present = || {
        source
            .as_ref()
            .context("the source of a transition has no local tensor here")
    };

    let peers = || (0..extent).filter(|&peer| peer != own);
    let send = |peer: u32, bytes: Box<[u8]>| {
        let key = ExchangeKey::new(seat.pass, entry, seat.coord, seat.coord.with(axis, peer));
        seat.exchange.send(key, bytes)
    };
    // Every peer gets the same tensor. An axis of one coordinate has no peer, and nothing is
    // read back from the device.
    let share = async |tensor: &Tensor| {
        if extent > 1 {
            let bytes = to_le_bytes(tensor).await?.into_boxed_slice();
            for peer in peers() {
                send(peer, bytes.clone())?;
            }
        }
        Ok::<_, anyhow::Error>(())
    };
    let receive = async |peer: u32, dims: &[usize]| {
        let key = ExchangeKey::new(seat.pass, entry, seat.coord.with(axis, peer), seat.coord);
        let bytes = seat.exchange.receive(key).await?;
        from_le_bytes(&bytes, to.format.value_dtype(), dims, &seat.device).await
    };

    let result = match transition {
        Transition::BroadcastFrom { root, .. } if own == *root => {
            let whole = present()?;
            share(whole).await?;
            whole.clone()
        }
        Transition::BroadcastFrom { root, .. } => receive(*root, &dims).await?,
        Transition::AllReduce { .. } => {
            let mine = present()?;
            share(mine).await?;
            let mut sum = None;
            for index in 0..extent {
                let term = if index == own {
                    mine.clone()
                } else {
                    receive(index, &dims).await?
                };
                sum = Some(add(sum, term).await?);
            }
            sum.context("a mesh axis has a coordinate")?
        }
        Transition::ReduceScatter {
            tensor_axis, pieces, ..
        } => {
            let mine = present()?;
            for peer in peers() {
                let part = take(mine, *tensor_axis, &pieces.held_by(peer)).await?;
                send(peer, to_le_bytes(&part).await?.into_boxed_slice())?;
            }
            let kept = take(mine, *tensor_axis, &pieces.held_by(own)).await?;
            let mut sum = None;
            for index in 0..extent {
                let term = if index == own {
                    kept.clone()
                } else {
                    receive(index, &dims).await?
                };
                sum = Some(add(sum, term).await?);
            }
            sum.context("a mesh axis has a coordinate")?
        }
        Transition::AllGather { .. } => {
            let Some(Spread::Shard { tensor_axis, pieces }) = from.layout.spread(axis) else {
                anyhow::bail!("entry {entry} gathers what is not sharded along its axis");
            };
            let mine = present()?;
            share(mine).await?;
            // Every piece, keyed by where it starts on the logical axis.
            let mut parts = Vec::new();
            for holder in 0..extent {
                let shard = if holder == own {
                    mine.clone()
                } else {
                    let held = from.local_dims(seat.coord.with(axis, holder));
                    receive(holder, &held.context("a peer along the axis holds its shard")?).await?
                };
                for (global, local) in pieces.held_by(holder).ranges() {
                    parts.push((global.start, shard.narrow(*tensor_axis, local.start, local.len())?));
                }
            }
            parts.sort_by_key(|(start, _)| *start);
            let parts: Vec<Tensor> = parts.into_iter().map(|(_, part)| part).collect();
            cat(&parts[..], *tensor_axis).await?
        }
        Transition::TakeShard { .. } => anyhow::bail!("taking a shard exchanges nothing"),
    };
    Ok(Some(result))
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
