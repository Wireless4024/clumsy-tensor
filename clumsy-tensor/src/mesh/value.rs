//! The values of a region. A partial is a type of its own with only the linear operations, and
//! a weighted mean and a maximum are types with only their reductions.
//!
//! Every method checks its operands and records its steps before its first suspension point, so
//! a step the rulebook or the row turns down is refused before any arithmetic. In a dry run
//! nothing else happens. In a run the step is then computed on this coordinate's local tensors,
//! when its result lives here, and a result that is not what the row says is refused after it.

use std::sync::Arc;

use anyhow::Context as _;
use clumsy_compute::ops::{
    Add,
    Mul,
    Silu,
};

use super::scope::{
    Recorded,
    Seat,
    record,
    record_local,
};
use super::{
    LocalOperation,
    MeshAxis,
    OpClass,
    OpKey,
    PieceMap,
    PieceSet,
    Spread,
    Transition,
    ValueId,
    transit,
};
use crate::operation::creation::full;
use crate::operation::shape::stack;
use crate::reduce::{
    max_with_index,
    sum_squares_to_shape,
    weighted_sum_to_shape,
};
use crate::{
    Device,
    Result,
    Tensor,
};

const ADD: OpKey = OpKey::of::<Add>();
const MUL: OpKey = OpKey::of::<Mul>();
const LINEAR: OpKey = OpKey {
    key: "clumsy.mesh.linear",
    version: 1,
};
const LINEAR_CLASS: OpClass = OpClass::MatMul { rhs_transposed: true };
const SUM_SQUARES: OpKey = OpKey {
    key: "clumsy.mesh.sum_squares",
    version: 1,
};
const WEIGHTED_SUM: OpKey = OpKey {
    key: "clumsy.mesh.weighted_sum",
    version: 1,
};
const PAIR_QUOTIENT: OpKey = OpKey {
    key: "clumsy.mesh.pair_quotient",
    version: 1,
};
const MAX_CANDIDATE: OpKey = OpKey {
    key: "clumsy.mesh.max_candidate",
    version: 1,
};
const INDEX_CANDIDATE: OpKey = OpKey {
    key: "clumsy.mesh.index_candidate",
    version: 1,
};
const MAX_OF_CANDIDATES: OpKey = OpKey {
    key: "clumsy.mesh.max_of_candidates",
    version: 1,
};
const INDEX_OF_CANDIDATES: OpKey = OpKey {
    key: "clumsy.mesh.index_of_candidates",
    version: 1,
};

/// A value of one region.
#[derive(Clone, Copy, Debug)]
pub(super) struct Handle {
    pub(super) scope: u64,
    pub(super) id: ValueId,
}

/// A value and, in a run, this coordinate's local tensor of it.
#[derive(Clone, Debug)]
struct Held {
    handle: Handle,
    local: Option<Tensor>,
}

/// A whole distributed value inside a region: along every mesh axis it is a replica, a shard,
/// or lives at one index.
#[derive(Clone, Debug)]
pub struct MeshValue(Held);

/// Contributions to a sum that has not happened yet.
///
/// The operations a sum cannot pass through are not methods of this type, so a region that
/// applies one to contributions does not compile. An activation:
///
/// ```compile_fail,E0599
/// # use clumsy_tensor::mesh::MeshPartial;
/// async fn nonlinear(partial: &MeshPartial) -> clumsy_tensor::Result<()> {
///     partial.silu().await?;
///     Ok(())
/// }
/// ```
///
/// A bias added to every contribution:
///
/// ```compile_fail,E0308
/// # use clumsy_tensor::mesh::{MeshPartial, MeshValue};
/// async fn bias(partial: &MeshPartial, bias: &MeshValue) -> clumsy_tensor::Result<()> {
///     partial.add(bias).await?;
///     Ok(())
/// }
/// ```
///
/// A product of two partials:
///
/// ```compile_fail,E0308
/// # use clumsy_tensor::mesh::MeshPartial;
/// async fn product(lhs: &MeshPartial, rhs: &MeshPartial) -> clumsy_tensor::Result<()> {
///     lhs.mul(rhs).await?;
///     Ok(())
/// }
/// ```
///
/// Reducing first makes each of them legal:
///
/// ```
/// # use clumsy_tensor::mesh::{MeshAxis, MeshPartial, MeshValue};
/// async fn reduced(lhs: &MeshPartial, rhs: &MeshPartial, bias: &MeshValue) -> clumsy_tensor::Result<MeshValue> {
///     let lhs = lhs.all_reduce(MeshAxis::Slice).await?;
///     let rhs = rhs.all_reduce(MeshAxis::Slice).await?;
///     lhs.mul(&rhs).await?.silu().await?.add(bias).await
/// }
/// ```
#[derive(Clone, Debug)]
pub struct MeshPartial(Held);

/// A weighted mean that has not happened yet: each coordinate holds its share of `Σ w·x` and of
/// `Σ w` as a pair along a last axis of extent two. Its reductions are its only operations, and
/// a region does not hand it back.
#[derive(Clone, Debug)]
pub struct MeshMean(Held);

/// A maximum along a tensor axis that has not happened yet: each coordinate holds the maximum
/// of its pieces as a candidate, and where that element sits in the whole axis. Its reductions
/// are its only operations, and a region does not hand it back.
#[derive(Clone, Debug)]
pub struct MeshMax {
    value: Held,
    index: Held,
}

/// What a region hands back.
#[derive(Clone, Debug)]
pub enum RegionOutput {
    Value(MeshValue),
    Partial(MeshPartial),
}

impl RegionOutput {
    pub(super) fn handle(&self) -> Handle {
        match self {
            Self::Value(MeshValue(held)) | Self::Partial(MeshPartial(held)) => held.handle,
        }
    }

    pub(super) fn into_local(self) -> Option<Tensor> {
        match self {
            Self::Value(MeshValue(held)) | Self::Partial(MeshPartial(held)) => held.local,
        }
    }
}

impl From<MeshValue> for RegionOutput {
    fn from(value: MeshValue) -> Self {
        Self::Value(value)
    }
}

impl From<MeshPartial> for RegionOutput {
    fn from(partial: MeshPartial) -> Self {
        Self::Partial(partial)
    }
}

/// Where and as which step a recorded step computes, when its result lives at this coordinate.
fn computing(recorded: &Recorded) -> Option<(&Seat, u32)> {
    let (seat, step) = recorded.run.as_ref()?;
    let result = seat.plan.inputs() + *step as usize;
    let lives = seat.plan.values()[result].label.layout.holds(seat.coord);
    lives.then_some((seat, *step))
}

fn payload(operand: &Held) -> Result<&Tensor> {
    match &operand.local {
        Some(local) => Ok(local),
        None => anyhow::bail!("an operand of a step that runs here has no local tensor"),
    }
}

/// Apply a checked local operation. The same call on a single owner and on a mesh
/// returns a whole value: each cut of a summed family inserts an all-reduce.
/// Inputs must be supplied in `Operation::INPUTS` order, including frozen tensors.
pub async fn local<Op: LocalOperation>(operation: &Op, inputs: &[&MeshValue]) -> Result<MeshValue> {
    let handles: Box<[_]> = inputs.iter().map(|input| input.0.handle).collect();
    let (recorded, bound, resolved) = record_local(operation, &handles)?;
    let mut source = recorded.handle;
    let mut reductions = Vec::new();
    let mut sums = MeshAxis::ALL
        .into_iter()
        .rev()
        .filter(|&axis| matches!(resolved.label.layout.spread(axis), Some(Spread::Partial(_))))
        .peekable();
    while let Some(axis) = sums.next() {
        let sum = Transition::AllReduce { axis };
        let next = record(
            OpKey::transition(sum.kind()),
            OpClass::Transition(sum),
            &[source],
            sums.peek().is_some(),
        )?;
        source = next.handle;
        reductions.push(next);
    }
    let local = match computing(&recorded) {
        Some((seat, step)) => {
            let units = resolved.held(seat.coord);
            let tensors = inputs
                .iter()
                .enumerate()
                .map(|(i, input)| seat.operand(step, i, payload(&input.0)?))
                .collect::<Result<Box<[_]>>>()?;
            Some(
                seat.compute(step, async {
                    crate::cast::wide_bf16_cotangent(bound.forward(&tensors, &units).await?)
                })
                .await?,
            )
        }
        None => None,
    };
    let mut result = Held {
        handle: recorded.handle,
        local,
    };
    for sum in reductions {
        result = Held {
            handle: sum.handle,
            local: carry(&sum, &result).await?,
        };
    }
    Ok(MeshValue(result))
}

/// A step without operands: `make` gives its result where the result lives.
pub(super) async fn source(
    op: OpKey,
    class: OpClass,
    make: impl AsyncFnOnce(&Seat, u32) -> Result<Tensor>,
) -> Result<MeshValue> {
    let recorded = record(op, class, &[], false)?;
    let local = match computing(&recorded) {
        Some((seat, step)) => Some(seat.compute(step, make(seat, step)).await?),
        None => None,
    };
    Ok(MeshValue(Held {
        handle: recorded.handle,
        local,
    }))
}

async fn unary(
    op: OpKey,
    class: OpClass,
    partial: bool,
    source: &Held,
    compute: impl AsyncFnOnce(&Tensor) -> Result<Tensor>,
) -> Result<Held> {
    let recorded = record(op, class, &[source.handle], partial)?;
    let local = match computing(&recorded) {
        Some((seat, step)) => {
            let source = seat.operand(step, 0, payload(source)?)?;
            Some(seat.compute(step, compute(&source)).await?)
        }
        None => None,
    };
    Ok(Held {
        handle: recorded.handle,
        local,
    })
}

async fn binary(op: OpKey, class: OpClass, partial: bool, [lhs, rhs]: [&Held; 2]) -> Result<Held> {
    let recorded = record(op, class, &[lhs.handle, rhs.handle], partial)?;
    let local = match computing(&recorded) {
        Some((seat, step)) if lhs.local.is_none() || rhs.local.is_none() => Some(
            seat.borrow_weight(step, [lhs.local.as_ref(), rhs.local.as_ref()])
                .await?,
        ),
        Some((seat, step)) => {
            let lhs = seat.operand(step, 0, payload(lhs)?)?;
            let rhs = seat.operand(step, 1, payload(rhs)?)?;
            let class = &seat.plan.steps()[step as usize].class;
            Some(seat.compute(step, evaluate(class, &lhs, &rhs)).await?)
        }
        None => None,
    };
    Ok(Held {
        handle: recorded.handle,
        local,
    })
}

pub(super) async fn evaluate(class: &OpClass, input: &Tensor, weights: &Tensor) -> Result<Tensor> {
    match class {
        OpClass::Add => input.add(weights).await,
        OpClass::Mul => input.mul(weights).await,
        OpClass::MatMul { rhs_transposed: true } => input.matmul(&weights.transpose(-2, -1)?, None).await,
        OpClass::WeightedSum { axes } => {
            let mut target = input.shape();
            for &axis in axes {
                target[axis] = 1;
            }
            let (sum, weight) = weighted_sum_to_shape(input, weights, &target[..]).await?;
            let last = sum.rank();
            stack(&[sum, weight][..], last).await
        }
        _ => unreachable!("not a binary mesh operation"),
    }
}

fn add(partial: bool, operands: [&Held; 2]) -> impl Future<Output = Result<Held>> {
    binary(ADD, OpClass::Add, partial, operands)
}

fn mul(partial: bool, operands: [&Held; 2]) -> impl Future<Output = Result<Held>> {
    binary(MUL, OpClass::Mul, partial, operands)
}

/// The matrix product of the left operand with the transpose of the right one.
fn linear(partial: bool, operands: [&Held; 2]) -> impl Future<Output = Result<Held>> {
    binary(LINEAR, LINEAR_CLASS, partial, operands)
}

/// Run the recorded transition on this coordinate's local tensor of its source.
async fn carry(recorded: &Recorded, source: &Held) -> Result<Option<Tensor>> {
    let Some((seat, step)) = &recorded.run else {
        return Ok(None);
    };
    match transit::run(seat, *step, source.local.as_ref()).await? {
        Some(result) => Ok(Some(seat.arrived(*step, &result)?)),
        None => Ok(None),
    }
}

async fn transition(transition: Transition, source: &Held) -> Result<Held> {
    let op = OpKey::transition(transition.kind());
    let recorded = record(op, OpClass::Transition(transition), &[source.handle], false)?;
    let local = carry(&recorded, source).await?;
    Ok(Held {
        handle: recorded.handle,
        local,
    })
}

/// Reduce the pair of a weighted mean with `transition`, then divide the sum by the weight
/// where the reduced pair lives. Both steps are recorded before the first suspension point,
/// and the division is the local step whose rule sends a cotangent of the mean back to the
/// pair.
async fn mean(transition: Transition, pair: &Held) -> Result<Held> {
    let op = OpKey::transition(transition.kind());
    let reduction = record(op, OpClass::Transition(transition), &[pair.handle], false)?;
    let quotient = record(PAIR_QUOTIENT, OpClass::PairQuotient, &[reduction.handle], false)?;
    let reduced = Held {
        handle: reduction.handle,
        local: carry(&reduction, pair).await?,
    };
    let divide = async |pair: &Tensor| {
        let half = |index| pair.narrow(-1, index, 1)?.squeeze(-1);
        half(0)?.div(&half(1)?).await
    };
    let local = match computing(&quotient) {
        Some((seat, step)) => {
            let pair = seat.operand(step, 0, payload(&reduced)?)?;
            Some(seat.compute(step, divide(&pair)).await?)
        }
        None => None,
    };
    Ok(Held {
        handle: quotient.handle,
        local,
    })
}

/// This coordinate's pieces of tensor axis `tensor_axis` of value `source`, when a mesh axis
/// cuts that axis.
fn held_along(seat: &Seat, source: Handle, tensor_axis: usize) -> Option<PieceSet> {
    let label = &seat.plan.values()[source.id.0 as usize].label;
    MeshAxis::ALL
        .into_iter()
        .find_map(|axis| match label.layout.spread(axis) {
            Some(Spread::Shard {
                tensor_axis: cut,
                pieces,
            }) if *cut == tensor_axis => Some(pieces.held_by(seat.coord.index(axis))),
            _ => None,
        })
}

/// Where the elements that `selected` names among the pieces `held` sit in the whole axis: U32,
/// in the shape of `selected` with a last axis of extent one. A holder's pieces lie in ascending
/// global order, so the lowest local index among equal elements is the lowest global one too.
async fn global_index(seat: &Seat, held: &PieceSet, selected: &Tensor) -> Result<Tensor> {
    let table: Vec<u32> = (0..held.len())
        .map(|local| held.to_global(local).map(|global| global as u32))
        .collect::<Option<_>>()
        .context("a piece set places every local index")?;
    let table = Tensor::from_slice_on(&table, &[table.len()], &seat.device).await?;
    let mut shape = selected.shape();
    let count: usize = shape.iter().product();
    let global = table.index_select(&selected.reshape(&[count][..])?, 0).await?;
    shape.push(1);
    global.reshape(&shape[..])
}

/// The candidate that wins along the last axis, and its index: a NaN over a number, then the
/// greater value, then the lower index. That is the element one owner of the whole axis
/// selects. The value is gathered, so its cotangent goes to that candidate alone.
async fn winner(candidates: &Tensor, globals: &Tensor, device: &Device) -> Result<(Tensor, Tensor)> {
    let values = candidates.detach();
    let shape = values.shape();
    // The top is a NaN when one is among the candidates, and no candidate equals a NaN.
    let (top, _) = max_with_index(&values, -1).await?;
    let unordered = values.ne(&values).await?;
    let eligible = unordered.bitor(&values.eq(&top).await?).await?;
    // No index reaches the greatest U32: an axis that long is refused.
    let never = full(u32::MAX, &shape, device).await?;
    let listed = eligible.where_cond(globals, &never).await?;
    // The lowest index listed, one candidate after another: U32 has no reduction of its own.
    let mut index = listed.narrow(-1, 0, 1)?;
    for candidate in 1..shape.last().copied().unwrap_or(0) {
        let next = listed.narrow(-1, candidate, 1)?;
        index = next.lt(&index).await?.where_cond(&next, &index).await?;
    }
    let won = globals.eq(&index).await?;
    let (one, zero) = (full(1f32, &shape, device).await?, full(0f32, &shape, device).await?);
    let (_, place) = max_with_index(&won.where_cond(&one, &zero).await?, -1).await?;
    let value = candidates.gather(&place, -1).await?.squeeze(-1)?;
    Ok((value, index.squeeze(-1)?))
}

/// The steps that choose among the candidates of a maximum, recorded together.
struct Choice {
    values: Recorded,
    indices: Recorded,
    value: Recorded,
    index: Recorded,
}

impl MeshValue {
    pub(super) fn input(scope: u64, id: ValueId, local: Option<Tensor>) -> Self {
        Self(Held {
            handle: Handle { scope, id },
            local,
        })
    }

    /// `x * sigmoid(x)`, element by element.
    pub async fn silu(&self) -> Result<Self> {
        let silu = async |input: &Tensor| input.silu().await;
        Ok(Self(
            unary(OpKey::of::<Silu>(), OpClass::Elementwise, false, &self.0, silu).await?,
        ))
    }

    pub async fn add(&self, other: &Self) -> Result<Self> {
        Ok(Self(add(false, [&self.0, &other.0]).await?))
    }

    pub async fn mul(&self, other: &Self) -> Result<Self> {
        Ok(Self(mul(false, [&self.0, &other.0]).await?))
    }

    /// The matrix product of `self` with the transpose of `weight`, whose shape is
    /// `[out, in]`. It is refused when the result is a partial: [`Self::linear_partial`]
    /// states that outcome.
    pub async fn linear(&self, weight: &Self) -> Result<Self> {
        Ok(Self(linear(false, [&self.0, &weight.0]).await?))
    }

    /// The same product where both operands hold the same pieces of the contracted axis, so
    /// each coordinate computes one term of the sum. It is refused when the result is whole.
    pub async fn linear_partial(&self, weight: &Self) -> Result<MeshPartial> {
        Ok(MeshPartial(linear(true, [&self.0, &weight.0]).await?))
    }

    /// The sum of squares over the tensor axes in `axes`, named in ascending order and each
    /// kept with extent one, for F32 and F64. The value is sharded along one of them, so each
    /// coordinate computes one term of the sum from the pieces it holds. It is refused when
    /// the result is whole.
    pub async fn sum_squares(&self, axes: &[usize]) -> Result<MeshPartial> {
        let class = OpClass::SumSquares { axes: axes.into() };
        let squares = async |input: &Tensor| {
            let mut target = input.shape();
            for &axis in axes {
                target[axis] = 1;
            }
            sum_squares_to_shape(input, &target[..]).await
        };
        Ok(MeshPartial(unary(SUM_SQUARES, class, true, &self.0, squares).await?))
    }

    /// The weighted mean `Σ w·x / Σ w` over the tensor axes in `axes`, named in ascending order
    /// and each kept with extent one, for F32 and F64. `weights` has the shape of `self` and is
    /// cut into the same pieces, along one of those axes. Each coordinate weighs the pieces it
    /// holds, and a reduction of the [`MeshMean`] adds the shares up and divides. A total
    /// weight of zero divides by zero, as it does for one owner. It is refused when the result
    /// is whole.
    pub async fn weighted_mean(&self, weights: &Self, axes: &[usize]) -> Result<MeshMean> {
        let class = OpClass::WeightedSum { axes: axes.into() };
        Ok(MeshMean(
            binary(WEIGHTED_SUM, class, true, [&self.0, &weights.0]).await?,
        ))
    }

    /// The maximum along tensor axis `axis`, kept with extent one, and the U32 index of the
    /// element it selects in the whole axis, for F32, F64 and BF16. The value is sharded along
    /// `axis`, so each coordinate has the maximum of its pieces as a candidate, and a reduction
    /// of the [`MeshMax`] chooses among the candidates. It is refused when the result is whole.
    pub async fn max_with_index(&self, axis: usize) -> Result<MeshMax> {
        let operand = [self.0.handle];
        let value = record(MAX_CANDIDATE, OpClass::MaxCandidate { axis }, &operand, true)?;
        let index = record(INDEX_CANDIDATE, OpClass::IndexCandidate { axis }, &operand, true)?;
        let mut held = [None, None];
        if let (Some((seat, step)), Some((_, index_step))) = (computing(&value), computing(&index)) {
            let source = seat.operand(step, 0, payload(&self.0)?)?;
            let mut selected = None;
            let candidate = async {
                let (value, index) = max_with_index(&source, axis).await?;
                selected = Some(index);
                value.unsqueeze(value.rank())
            };
            let candidate = seat.compute(step, candidate).await?;
            let pieces = held_along(seat, self.0.handle, axis).context("a candidate is of a sharded axis")?;
            let selected = selected.context("a maximum selects an index")?;
            let global = seat.compute(index_step, global_index(seat, &pieces, &selected)).await?;
            held = [Some(candidate), Some(global)];
        }
        let [value_local, index_local] = held;
        Ok(MeshMax {
            value: Held {
                handle: value.handle,
                local: value_local,
            },
            index: Held {
                handle: index.handle,
                local: index_local,
            },
        })
    }

    /// Shard to replica along `axis`.
    pub async fn all_gather(&self, axis: MeshAxis) -> Result<Self> {
        Ok(Self(transition(Transition::AllGather { axis }, &self.0).await?))
    }

    /// Replica to shard along `axis`: each coordinate keeps its pieces of `tensor_axis`.
    pub async fn take_shard(&self, axis: MeshAxis, tensor_axis: usize, pieces: Arc<PieceMap>) -> Result<Self> {
        let take = Transition::TakeShard {
            axis,
            tensor_axis,
            pieces,
        };
        Ok(Self(transition(take, &self.0).await?))
    }

    /// A value that lives at index `root` of `axis` to a replica along it.
    pub async fn broadcast_from(&self, axis: MeshAxis, root: u32) -> Result<Self> {
        Ok(Self(
            transition(Transition::BroadcastFrom { axis, root }, &self.0).await?,
        ))
    }
}

impl MeshPartial {
    pub async fn add(&self, other: &Self) -> Result<Self> {
        Ok(Self(add(true, [&self.0, &other.0]).await?))
    }

    pub async fn mul(&self, whole: &MeshValue) -> Result<Self> {
        Ok(Self(mul(true, [&self.0, &whole.0]).await?))
    }

    /// The matrix product of every contribution with the transpose of `weight`.
    pub async fn linear(&self, weight: &MeshValue) -> Result<Self> {
        Ok(Self(linear(true, [&self.0, &weight.0]).await?))
    }

    /// Partial to replica along `axis`: every coordinate ends with the sum.
    pub async fn all_reduce(&self, axis: MeshAxis) -> Result<MeshValue> {
        Ok(MeshValue(transition(Transition::AllReduce { axis }, &self.0).await?))
    }

    /// Partial to shard along `axis`: each coordinate ends with its pieces of the sum.
    pub async fn reduce_scatter(&self, axis: MeshAxis, tensor_axis: usize, pieces: Arc<PieceMap>) -> Result<MeshValue> {
        let scatter = Transition::ReduceScatter {
            axis,
            tensor_axis,
            pieces,
        };
        Ok(MeshValue(transition(scatter, &self.0).await?))
    }
}

impl MeshMean {
    /// Along `axis`, every coordinate ends with the mean.
    pub async fn all_reduce(&self, axis: MeshAxis) -> Result<MeshValue> {
        Ok(MeshValue(mean(Transition::AllReduce { axis }, &self.0).await?))
    }

    /// Along `axis`, each coordinate ends with its pieces of the mean.
    pub async fn reduce_scatter(&self, axis: MeshAxis, tensor_axis: usize, pieces: Arc<PieceMap>) -> Result<MeshValue> {
        let scatter = Transition::ReduceScatter {
            axis,
            tensor_axis,
            pieces,
        };
        Ok(MeshValue(mean(scatter, &self.0).await?))
    }
}

impl MeshMax {
    /// Along `axis`, every coordinate ends with the maximum and with the U32 index of the
    /// element it selects in the whole tensor axis. A NaN wins over a number, and among equal
    /// values the lowest index does, as for one owner.
    pub async fn all_reduce(&self, axis: MeshAxis) -> Result<(MeshValue, MeshValue)> {
        let choice = self.choose(axis)?;
        let [value, index] = self.chosen(&choice).await?;
        Ok((MeshValue(value), MeshValue(index)))
    }

    /// The same maximum and index, of which each coordinate ends with its pieces of
    /// `tensor_axis`. Every coordinate chooses among whole candidates first, so this sends what
    /// [`Self::all_reduce`] sends.
    pub async fn reduce_scatter(
        &self,
        axis: MeshAxis,
        tensor_axis: usize,
        pieces: Arc<PieceMap>,
    ) -> Result<(MeshValue, MeshValue)> {
        let choice = self.choose(axis)?;
        let shard = |source: &Recorded| {
            let take = Transition::TakeShard {
                axis,
                tensor_axis,
                pieces: pieces.clone(),
            };
            let op = OpKey::transition(take.kind());
            record(op, OpClass::Transition(take), &[source.handle], false)
        };
        let (value_shard, index_shard) = (shard(&choice.value)?, shard(&choice.index)?);
        let [value, index] = self.chosen(&choice).await?;
        let value = Held {
            handle: value_shard.handle,
            local: carry(&value_shard, &value).await?,
        };
        let index = Held {
            handle: index_shard.handle,
            local: carry(&index_shard, &index).await?,
        };
        Ok((MeshValue(value), MeshValue(index)))
    }

    /// Record the collection of both candidates along `axis` and the choice among them.
    fn choose(&self, axis: MeshAxis) -> Result<Choice> {
        let collect = |source: &Held| {
            let reduce = Transition::AllReduce { axis };
            let op = OpKey::transition(reduce.kind());
            record(op, OpClass::Transition(reduce), &[source.handle], false)
        };
        let (values, indices) = (collect(&self.value)?, collect(&self.index)?);
        let operands = [values.handle, indices.handle];
        let value = record(MAX_OF_CANDIDATES, OpClass::MaxOfCandidates, &operands, false)?;
        let index = record(INDEX_OF_CANDIDATES, OpClass::IndexOfCandidates, &operands, false)?;
        Ok(Choice {
            values,
            indices,
            value,
            index,
        })
    }

    /// Carry out a recorded choice: the maximum and its index where they live.
    async fn chosen(&self, choice: &Choice) -> Result<[Held; 2]> {
        // Every coordinate waits for the values before their indices.
        let values = Held {
            handle: choice.values.handle,
            local: carry(&choice.values, &self.value).await?,
        };
        let indices = Held {
            handle: choice.indices.handle,
            local: carry(&choice.indices, &self.index).await?,
        };
        let mut chosen = [None, None];
        if let (Some((seat, step)), Some((_, index_step))) = (computing(&choice.value), computing(&choice.index)) {
            let candidates = seat.operand(step, 0, payload(&values)?)?;
            let globals = payload(&indices)?;
            let mut selected = None;
            let value = async {
                let (value, index) = winner(&candidates, globals, &seat.device).await?;
                selected = Some(index);
                Ok(value)
            };
            let value = seat.compute(step, value).await?;
            let index = seat
                .compute(index_step, async { selected.context("a choice selects an index") })
                .await?;
            chosen = [Some(value), Some(index)];
        }
        let [value, index] = chosen;
        Ok([
            Held {
                handle: choice.value.handle,
                local: value,
            },
            Held {
                handle: choice.index.handle,
                local: index,
            },
        ])
    }
}
