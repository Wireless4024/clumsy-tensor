//! The rulebook: which operations a layout allows, what they produce and what flows back.
//!
//! Every rule reads one mesh axis at a time. Along an axis a value is a replica, a shard, a
//! partial (a contribution to a reduction that has not happened yet), or pinned to one index. A
//! value pinned to the only index of an extent-one axis reads as a replica there, so a World of
//! one follows the rules of a larger one.
//!
//! A cotangent is spread like its value, except that the cotangent of a partial is a replica:
//! every contribution to a sum receives the cotangent of the sum. The candidates of a maximum
//! differ, as [`declared_cotangent`] says. [`adjoint`] says how the cotangent each operand gets
//! back from one use is spread. Where that differs from the operand's own cotangent, the
//! backward pass owes an exchange.

use std::sync::Arc;

use super::canon::{
    Canon,
    Sink,
};
use super::refusal::{
    Algorithm,
    Cause,
    DrawFault,
    Lowering,
    Refusal,
    Rule,
};
use super::{
    Distribution,
    MeshAxis,
    MeshCoord,
    MeshError,
    MeshLayout,
    PieceMap,
    ReduceKind,
    Spread,
};
use crate::{
    DType,
    DTypeCapabilities,
    StorageFormat,
};

/// What the rulebook knows about one value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValueLabel {
    pub layout: MeshLayout,
    /// The shape of the logical value, not of one coordinate's local tensor.
    pub dims: Box<[usize]>,
    pub format: StorageFormat,
}

impl ValueLabel {
    // Only whole Q8_0 rows may be encoded independently at each holder.
    // Neither the encoding blocks nor their scales may depend on the cut.
    pub(super) fn local_format(&self) -> bool {
        match self.format {
            StorageFormat::Dense(_) => true,
            StorageFormat::Encoded(crate::QuantizedFormat::Q8_0) => {
                self.dims.len() == 2
                    && !MeshAxis::ALL
                        .into_iter()
                        .any(|axis| matches!(self.layout.spread(axis), Some(Spread::Shard { tensor_axis: 1, .. })))
            }
            StorageFormat::Encoded(_) => false,
        }
    }

    /// The shape of the local tensor at `coord`, or `None` when the value does not live there.
    /// A sharded tensor axis is as long as the pieces the coordinate holds.
    pub fn local_dims(&self, coord: MeshCoord) -> Option<Box<[usize]>> {
        if !self.layout.holds(coord) {
            return None;
        }
        let mut dims = self.dims.clone();
        for axis in MeshAxis::ALL {
            if let Some(Spread::Shard { tensor_axis, pieces }) = self.layout.spread(axis) {
                *dims.get_mut(*tensor_axis)? = pieces.held_by(coord.index(axis)).len();
            }
        }
        Some(dims)
    }

    /// The label of this value's cotangent: spread as [`declared_cotangent`] says, of the same
    /// shape, and of the element type a leaf of this format takes by convention, whichever
    /// operation sends it back. Encoded inputs are frozen on the mesh.
    pub fn cotangent(&self) -> Option<Self> {
        if matches!(self.format, StorageFormat::Encoded(_)) {
            return None;
        }
        let dtype = self.format.default_gradient_dtype()?;
        Some(Self {
            layout: declared_cotangent(&self.layout).ok()?,
            dims: self.dims.clone(),
            format: StorageFormat::Dense(dtype),
        })
    }
}

/// How an operation treats the layouts of its operands, or what it makes when it has none.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OpClass {
    /// One or more explicit inputs and a single result, computed on complete units.
    Local(super::LocalStep),
    /// No operand: a random value spread as `label` says. `site` names the logical operation
    /// that draws, see [`DrawKey`](super::DrawKey).
    Draw {
        site: u64,
        label: ValueLabel,
        distribution: Distribution,
    },
    /// One operand, element by element, not linear.
    Elementwise,
    /// A broadcasting sum of two operands.
    Add,
    /// A broadcasting product of two operands.
    Mul,
    /// A matrix product. The last axis of the left operand contracts with the second to last
    /// axis of the right operand, or with its last axis when `rhs_transposed`.
    MatMul {
        rhs_transposed: bool,
    },
    /// One operand: the sum of its squares over the tensor axes in `axes`, in ascending order,
    /// each kept with extent one. A coordinate that holds a shard of one of them computes one
    /// term of the sum.
    SumSquares {
        axes: Box<[usize]>,
    },
    /// Two operands of one shape, a value and its weights: the pair of `Σ w·x` and `Σ w` over
    /// the tensor axes in `axes`, in ascending order and each kept with extent one. The pair
    /// lies along a new last axis of extent two, so its halves are reduced together.
    WeightedSum {
        axes: Box<[usize]>,
    },
    /// One operand whose last axis is such a pair, reduced: the sum divided by the weight,
    /// without that axis.
    PairQuotient,
    /// One operand: its maximum along tensor axis `axis`, kept with extent one, as the candidate
    /// of each coordinate that holds a shard of that axis. Candidates lie along a new last
    /// axis, of extent one until an all-reduce lays them side by side.
    MaxCandidate {
        axis: usize,
    },
    /// One operand: where the element that [`Self::MaxCandidate`] selects sits in the whole
    /// tensor axis `axis`, as U32 and laid out as that candidate.
    IndexCandidate {
        axis: usize,
    },
    /// Two operands, collected candidates and their indices: the candidate that wins, without
    /// the candidate axis. A NaN wins over a number, then the greater value, and among equal
    /// values the lower index.
    MaxOfCandidates,
    /// The same two operands: the index of the candidate that wins, as U32.
    IndexOfCandidates,
    Transition(Transition),
}

/// A change of layout along one mesh axis. The logical value stays the same, except for the
/// candidates of a maximum: their all-reduce collects them, and the choice that follows makes
/// the value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Transition {
    /// Partial to replica: every coordinate ends with the reduced value. Of the candidates of
    /// a maximum it ends with every one, side by side along the last tensor axis in index
    /// order.
    AllReduce { axis: MeshAxis },
    /// Shard to replica: every coordinate ends with every piece.
    AllGather { axis: MeshAxis },
    /// Partial to shard: each coordinate ends with its pieces of the reduced value.
    ReduceScatter {
        axis: MeshAxis,
        tensor_axis: usize,
        pieces: Arc<PieceMap>,
    },
    /// Replica to shard: each coordinate keeps its pieces. Nothing is exchanged.
    TakeShard {
        axis: MeshAxis,
        tensor_axis: usize,
        pieces: Arc<PieceMap>,
    },
    /// A value at index `root` to a replica.
    BroadcastFrom { axis: MeshAxis, root: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransitionKind {
    AllReduce,
    AllGather,
    ReduceScatter,
    TakeShard,
    BroadcastFrom,
}

impl Transition {
    pub fn axis(&self) -> MeshAxis {
        match self {
            Self::AllReduce { axis }
            | Self::AllGather { axis }
            | Self::ReduceScatter { axis, .. }
            | Self::TakeShard { axis, .. }
            | Self::BroadcastFrom { axis, .. } => *axis,
        }
    }

    pub fn kind(&self) -> TransitionKind {
        match self {
            Self::AllReduce { .. } => TransitionKind::AllReduce,
            Self::AllGather { .. } => TransitionKind::AllGather,
            Self::ReduceScatter { .. } => TransitionKind::ReduceScatter,
            Self::TakeShard { .. } => TransitionKind::TakeShard,
            Self::BroadcastFrom { .. } => TransitionKind::BroadcastFrom,
        }
    }

    /// Whether coordinates hand data to each other. Taking a shard of a replica does not.
    pub fn exchanges(&self) -> bool {
        !matches!(self, Self::TakeShard { .. })
    }
}

/// The label of the result, or the refusal. Nothing is computed.
pub fn compose(class: &OpClass, operands: &[&ValueLabel]) -> Result<ValueLabel, Refusal> {
    Ok(resolve(class, operands)?.0)
}

/// How the cotangent each operand gets back from this use is spread, given that the result's
/// cotangent is spread as [`declared_cotangent`] says.
pub fn adjoint(class: &OpClass, operands: &[&ValueLabel]) -> Result<Box<[MeshLayout]>, Refusal> {
    Ok(resolve(class, operands)?.1)
}

/// How the cotangent of a value is spread once every use has contributed: like the value, with
/// a replica where the value is partial.
///
/// A candidate of a maximum is labelled the same way, but a coordinate holds the cotangent of
/// its own candidate, not a copy of one tensor. That cotangent stays where it is: no rule owes
/// an exchange on a candidate, and a region hands none out.
pub fn declared_cotangent(layout: &MeshLayout) -> Result<MeshLayout, MeshError> {
    MeshAxis::ALL
        .into_iter()
        .try_fold(layout.clone(), |cotangent, axis| match layout.spread(axis) {
            Some(Spread::Partial(_)) => cotangent.across(axis, Spread::Replica),
            _ => Ok(cotangent),
        })
}

/// Bring one contribution to the declared layout, one axis at a time. Finish the
/// local sums before the replica sum, the only one that can cross gangs.
pub(super) fn cotangent_exchanges(
    contributed: &MeshLayout,
    declared: &MeshLayout,
) -> Result<Vec<Transition>, MeshAxis> {
    let mut exchanges = Vec::new();
    for axis in MeshAxis::ALL.into_iter().rev() {
        let transition = match (slot(contributed, axis), slot(declared, axis)) {
            (Slot::Replica, Slot::Replica) => continue,
            (Slot::At(from), Slot::At(to)) if from == to => continue,
            (
                Slot::Shard {
                    tensor_axis: from,
                    pieces: held,
                },
                Slot::Shard {
                    tensor_axis: to,
                    pieces,
                },
            ) if from == to && held.same_pieces(pieces) => continue,
            (Slot::Partial(ReduceKind::Sum), Slot::Replica) => Transition::AllReduce { axis },
            (Slot::Shard { .. }, Slot::Replica) => Transition::AllGather { axis },
            (Slot::At(root), Slot::Replica) => Transition::BroadcastFrom { axis, root },
            _ => return Err(axis),
        };
        exchanges.push(transition);
    }
    Ok(exchanges)
}

/// How a value sits on one mesh axis, as the rules read it.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Slot<'a> {
    Replica,
    Shard {
        tensor_axis: usize,
        pieces: &'a Arc<PieceMap>,
    },
    Partial(ReduceKind),
    At(u32),
}

pub(super) fn slot(layout: &MeshLayout, axis: MeshAxis) -> Slot<'_> {
    match layout.spread(axis) {
        Some(Spread::Replica) => Slot::Replica,
        Some(Spread::Shard { tensor_axis, pieces }) => Slot::Shard {
            tensor_axis: *tensor_axis,
            pieces,
        },
        Some(Spread::Partial(kind)) => Slot::Partial(*kind),
        None => match layout.pinned(axis) {
            Some(index) if index > 0 || layout.mesh().extent(axis) > 1 => Slot::At(index),
            // The only index of an extent-one axis.
            _ => Slot::Replica,
        },
    }
}

/// Where a result or a cotangent sits on one mesh axis.
#[derive(Clone)]
enum Out {
    /// Exactly as this operand sits there.
    Like(usize),
    Across(Spread),
}

/// What one mesh axis decides: the result, and the cotangent each operand gets back. A class
/// with one operand leaves the second cotangent unread.
struct AxisRule {
    output: Out,
    cotangents: [Out; 2],
}

impl AxisRule {
    fn unary(output: Out, cotangent: Out) -> Self {
        Self {
            output,
            cotangents: [cotangent, Out::Like(0)],
        }
    }

    /// Both operands and the result sit alike.
    fn alike() -> Self {
        Self {
            output: Out::Like(0),
            cotangents: [Out::Like(0), Out::Like(1)],
        }
    }
}

fn replica() -> Out {
    Out::Across(Spread::Replica)
}

/// A partial cotangent. Whatever the kind of a result, the shares of a cotangent add up.
fn partial() -> Out {
    partial_of(ReduceKind::Sum)
}

fn partial_of(kind: ReduceKind) -> Out {
    Out::Across(Spread::Partial(kind))
}

fn shard(tensor_axis: usize, pieces: &Arc<PieceMap>) -> Out {
    Out::Across(Spread::Shard {
        tensor_axis,
        pieces: pieces.clone(),
    })
}

pub(super) fn illegal(rule: Rule, operand: usize, axis: MeshAxis, lowering: Lowering) -> Cause {
    Cause::Illegal {
        rule,
        operand,
        axis,
        lowering,
    }
}

pub(super) fn before(operand: usize, transition: TransitionKind) -> Lowering {
    Lowering::Before { operand, transition }
}

fn resolve(class: &OpClass, operands: &[&ValueLabel]) -> Result<(ValueLabel, Box<[MeshLayout]>), Cause> {
    let expected = match class {
        OpClass::Local(step) => {
            let resolved = step.resolve(operands)?;
            return Ok((resolved.label, resolved.back));
        }
        OpClass::Draw { .. } => 0,
        OpClass::Elementwise
        | OpClass::SumSquares { .. }
        | OpClass::PairQuotient
        | OpClass::MaxCandidate { .. }
        | OpClass::IndexCandidate { .. }
        | OpClass::Transition(_) => 1,
        OpClass::Add
        | OpClass::Mul
        | OpClass::MatMul { .. }
        | OpClass::WeightedSum { .. }
        | OpClass::MaxOfCandidates
        | OpClass::IndexOfCandidates => 2,
    };
    let decides = matches!(class, OpClass::MaxOfCandidates | OpClass::IndexOfCandidates);
    if operands.len() != expected {
        return Err(Cause::Operands { expected });
    }
    if let OpClass::Draw {
        label, distribution, ..
    } = class
    {
        drawn(label, *distribution).map_err(Cause::Draw)?;
        return Ok((label.clone(), Box::default()));
    }
    let first = operands[0];
    let mesh = first.layout.mesh();
    for (index, operand) in operands.iter().enumerate() {
        if operand.layout.mesh() != mesh {
            return Err(Cause::Mesh { operand: index });
        }
        // The indices of candidates are U32 beside values of another element type.
        let format = if decides && index == 1 {
            StorageFormat::Dense(DType::U32)
        } else {
            first.format
        };
        if !matches!(operand.format, StorageFormat::Dense(_)) || operand.format != format {
            return Err(Cause::Format { operand: index });
        }
        for axis in MeshAxis::ALL {
            match slot(&operand.layout, axis) {
                Slot::Shard { tensor_axis, pieces } if !pieces.fits(&operand.dims, tensor_axis) => {
                    return Err(Cause::Shape { operand: index });
                }
                // The halves of a pair are sums and their quotient is not, and a candidate is
                // no part of a maximum: no arithmetic takes either before its reduction.
                Slot::Partial(ReduceKind::WeightedMean | ReduceKind::MaxWithIndex)
                    if !matches!(class, OpClass::Transition(_)) =>
                {
                    let reduce = before(index, TransitionKind::AllReduce);
                    return Err(illegal(Rule::KindPassesNothing, index, axis, reduce));
                }
                _ => {}
            }
        }
    }
    let reduces = matches!(
        class,
        OpClass::SumSquares { .. } | OpClass::WeightedSum { .. } | OpClass::PairQuotient
    );
    if reduces && !matches!(first.format, StorageFormat::Dense(DType::F32 | DType::F64)) {
        return Err(Cause::Format { operand: 0 });
    }
    let selects = decides || matches!(class, OpClass::MaxCandidate { .. } | OpClass::IndexCandidate { .. });
    if selects
        && !matches!(
            first.format,
            StorageFormat::Dense(DType::F32 | DType::F64 | DType::BF16)
        )
    {
        return Err(Cause::Format { operand: 0 });
    }
    // Arithmetic is for element types that have a cotangent. An index is only handed on.
    let computes = matches!(
        class,
        OpClass::Elementwise | OpClass::Add | OpClass::Mul | OpClass::MatMul { .. }
    );
    if computes && first.format.default_gradient_dtype().is_none() {
        return Err(Cause::Format { operand: 0 });
    }
    let dims = match class {
        OpClass::Draw { .. } | OpClass::Local(_) => unreachable!("resolved separately"),
        OpClass::Elementwise => first.dims.clone(),
        OpClass::Transition(transition) => carried(transition, first)?,
        OpClass::MaxCandidate { axis } | OpClass::IndexCandidate { axis } => {
            // An index is U32, and an empty axis has no element to select.
            let fits = first
                .dims
                .get(*axis)
                .is_some_and(|&extent| extent != 0 && u32::try_from(extent).is_ok());
            if !fits {
                return Err(Cause::Shape { operand: 0 });
            }
            let mut candidate = first.dims.to_vec();
            candidate[*axis] = 1;
            candidate.push(1);
            candidate.into()
        }
        OpClass::MaxOfCandidates | OpClass::IndexOfCandidates => {
            if operands[1].dims != first.dims {
                return Err(Cause::Shape { operand: 1 });
            }
            match first.dims.split_last() {
                Some((_, reduced)) => reduced.into(),
                None => return Err(Cause::Shape { operand: 0 }),
            }
        }
        OpClass::SumSquares { axes } => contracted(axes, &first.dims)?,
        OpClass::WeightedSum { axes } => {
            if operands[1].dims != first.dims {
                return Err(Cause::Shape { operand: 1 });
            }
            let mut pair = contracted(axes, &first.dims)?.into_vec();
            pair.push(2);
            pair.into()
        }
        OpClass::PairQuotient => match first.dims.split_last() {
            Some((2, reduced)) => reduced.into(),
            _ => return Err(Cause::Shape { operand: 0 }),
        },
        OpClass::Add | OpClass::Mul => broadcast(&first.dims, &operands[1].dims)
            .ok_or(Cause::Shape { operand: 1 })?
            .into(),
        OpClass::MatMul { rhs_transposed } => matmul_dims(*rhs_transposed, &first.dims, &operands[1].dims)?,
    };

    let mut output = Vec::with_capacity(MeshAxis::COUNT);
    let mut back = [Vec::with_capacity(MeshAxis::COUNT), Vec::with_capacity(MeshAxis::COUNT)];
    for axis in MeshAxis::ALL {
        let rule = match class {
            OpClass::Draw { .. } | OpClass::Local(_) => unreachable!("resolved separately"),
            OpClass::Elementwise => elementwise(slot(&first.layout, axis), axis)?,
            OpClass::SumSquares { axes } => {
                let summed = output.iter().any(|out| matches!(out, Out::Across(Spread::Partial(_))));
                squares(axes, slot(&first.layout, axis), summed, axis)?
            }
            OpClass::WeightedSum { axes } => {
                let summed = output.iter().any(|out| matches!(out, Out::Across(Spread::Partial(_))));
                let slots = [slot(&first.layout, axis), slot(&operands[1].layout, axis)];
                weighted(axes, slots, summed, axis)?
            }
            OpClass::PairQuotient => quotient(slot(&first.layout, axis), first.dims.len(), axis)?,
            OpClass::MaxCandidate { axis: selected } | OpClass::IndexCandidate { axis: selected } => {
                let summed = output.iter().any(|out| matches!(out, Out::Across(Spread::Partial(_))));
                candidate(*selected, slot(&first.layout, axis), summed, axis)?
            }
            OpClass::MaxOfCandidates | OpClass::IndexOfCandidates => {
                let slots = [slot(&first.layout, axis), slot(&operands[1].layout, axis)];
                decide(slots, first.dims.len(), axis)?
            }
            OpClass::Add | OpClass::Mul => {
                let slots = [slot(&first.layout, axis), slot(&operands[1].layout, axis)];
                pointwise(matches!(class, OpClass::Add), slots, operands, dims.len(), axis)?
            }
            OpClass::MatMul { rhs_transposed } => {
                let slots = [slot(&first.layout, axis), slot(&operands[1].layout, axis)];
                matmul(*rhs_transposed, slots, operands, dims.len(), axis)?
            }
            OpClass::Transition(transition) => transit(transition, slot(&first.layout, axis), first, axis)?,
        };
        output.push(rule.output);
        let [lhs, rhs] = rule.cotangents;
        back[0].push(lhs);
        back[1].push(rhs);
    }
    let layout = assemble(operands, output)?;
    let cotangents = back
        .into_iter()
        .take(operands.len())
        .map(|outs| assemble(operands, outs))
        .collect::<Result<_, _>>()?;
    let format = match class {
        OpClass::IndexCandidate { .. } | OpClass::IndexOfCandidates => StorageFormat::Dense(DType::U32),
        _ => first.format,
    };
    let label = ValueLabel { layout, dims, format };
    Ok((label, cotangents))
}

impl MeshLayout {
    /// Whether every shard cuts a tensor axis its shape has, with pieces that cover it.
    pub(super) fn shards_fit(&self, dims: &[usize]) -> bool {
        MeshAxis::ALL.into_iter().all(|axis| match self.spread(axis) {
            Some(Spread::Shard { tensor_axis, pieces }) => pieces.fits(dims, *tensor_axis),
            _ => true,
        })
    }
}

/// What stops a draw from making a value with this label, if anything.
fn drawn(label: &ValueLabel, distribution: Distribution) -> Result<(), DrawFault> {
    if !label.layout.shards_fit(&label.dims) {
        return Err(DrawFault::Shape);
    }
    if label.layout.partial_kind().is_some() {
        return Err(DrawFault::Partial);
    }
    let StorageFormat::Dense(dtype @ (DType::F32 | DType::F64 | DType::BF16)) = label.format else {
        return Err(DrawFault::Format);
    };
    distribution.sampler(dtype).map_err(|_| DrawFault::Parameters)?;
    // An element is addressed by its index in the global shape.
    let count = label
        .dims
        .iter()
        .try_fold(1u64, |count, &extent| count.checked_mul(extent as u64));
    count.map(|_| ()).ok_or(DrawFault::Extent)
}

fn assemble(operands: &[&ValueLabel], outs: Vec<Out>) -> Result<MeshLayout, MeshError> {
    let mut layout = MeshLayout::at(operands[0].layout.mesh(), MeshCoord::ORIGIN)?;
    for (axis, out) in MeshAxis::ALL.into_iter().zip(outs) {
        layout = match out {
            Out::Like(operand) => layout.placed_like(axis, &operands[operand].layout)?,
            Out::Across(spread) => layout.across(axis, spread)?,
        };
    }
    Ok(layout)
}

fn elementwise(slot: Slot<'_>, axis: MeshAxis) -> Result<AxisRule, Cause> {
    match slot {
        Slot::Partial(_) => {
            let reduce = before(0, TransitionKind::AllReduce);
            Err(illegal(Rule::NonlinearOnPartial, 0, axis, reduce))
        }
        _ => Ok(AxisRule::unary(Out::Like(0), Out::Like(0))),
    }
}

/// The operand's shape with each of `axes` at extent one.
fn contracted(axes: &[usize], dims: &[usize]) -> Result<Box<[usize]>, Cause> {
    let ascending = axes.windows(2).all(|pair| pair[0] < pair[1]);
    if !ascending || axes.last().is_none_or(|&axis| axis >= dims.len()) {
        return Err(Cause::Shape { operand: 0 });
    }
    let mut dims: Box<[usize]> = dims.into();
    for &axis in axes {
        dims[axis] = 1;
    }
    Ok(dims)
}

/// A sum of squares over `axes`. A shard of a contracted axis leaves one term of the sum at
/// each coordinate, and `summed` says an earlier mesh axis already did: one reduction sums
/// along one mesh axis.
fn squares(axes: &[usize], slot: Slot<'_>, summed: bool, axis: MeshAxis) -> Result<AxisRule, Cause> {
    match slot {
        Slot::Partial(_) => {
            let reduce = before(0, TransitionKind::AllReduce);
            Err(illegal(Rule::NonlinearOnPartial, 0, axis, reduce))
        }
        Slot::Shard { tensor_axis, .. } if axes.contains(&tensor_axis) => {
            if summed {
                let gather = before(0, TransitionKind::AllGather);
                return Err(illegal(Rule::UnsupportedCut, 0, axis, gather));
            }
            Ok(AxisRule::unary(partial_of(ReduceKind::SumOfSquares), Out::Like(0)))
        }
        _ => Ok(AxisRule::unary(Out::Like(0), Out::Like(0))),
    }
}

/// The pair of a weighted sum and its total weight over `axes`. Value and weights are cut
/// alike, so a coordinate weighs the pieces it holds and no others. `summed` is as for
/// [`squares`].
fn weighted(axes: &[usize], slots: [Slot<'_>; 2], summed: bool, axis: MeshAxis) -> Result<AxisRule, Cause> {
    let disagree = |operand, lowering| Err(illegal(Rule::SpreadsDisagree, operand, axis, lowering));
    Ok(match slots {
        [Slot::Replica, Slot::Replica] => AxisRule::alike(),
        [
            Slot::Shard { tensor_axis, pieces },
            Slot::Shard {
                tensor_axis: weight_axis,
                pieces: weight,
            },
        ] => {
            if tensor_axis != weight_axis || !pieces.same_pieces(weight) {
                return disagree(1, Lowering::Missing(Algorithm::Reshard));
            }
            if !axes.contains(&tensor_axis) {
                return Ok(AxisRule::alike());
            }
            if summed {
                let gather = before(0, TransitionKind::AllGather);
                return Err(illegal(Rule::UnsupportedCut, 0, axis, gather));
            }
            AxisRule {
                output: partial_of(ReduceKind::WeightedMean),
                cotangents: [Out::Like(0), Out::Like(1)],
            }
        }
        // Where the sum already happens along another mesh axis, the operand cut here is gathered:
        // a shard of the whole one would lead back to the refusal of two cut operands.
        [Slot::Shard { tensor_axis, .. }, Slot::Replica] if summed && axes.contains(&tensor_axis) => {
            let gather = before(0, TransitionKind::AllGather);
            return Err(illegal(Rule::UnsupportedCut, 0, axis, gather));
        }
        [Slot::Replica, Slot::Shard { tensor_axis, .. }] if summed && axes.contains(&tensor_axis) => {
            let gather = before(1, TransitionKind::AllGather);
            return Err(illegal(Rule::UnsupportedCut, 1, axis, gather));
        }
        [Slot::Shard { .. }, Slot::Replica] => return disagree(1, before(1, TransitionKind::TakeShard)),
        [Slot::Replica, Slot::Shard { .. }] => return disagree(0, before(0, TransitionKind::TakeShard)),
        [Slot::Partial(_), Slot::Partial(_)] => {
            let reduce = before(0, TransitionKind::AllReduce);
            return Err(illegal(Rule::ProductOfPartials, 1, axis, reduce));
        }
        // Every contribution would bring the whole total of the weights with it.
        [Slot::Partial(_), Slot::Replica] => {
            let reduce = before(0, TransitionKind::AllReduce);
            return Err(illegal(Rule::BiasOnContribution, 1, axis, reduce));
        }
        [Slot::Partial(_), _] => return disagree(0, before(0, TransitionKind::AllReduce)),
        [_, Slot::Partial(_)] => return disagree(1, before(1, TransitionKind::AllReduce)),
        [Slot::At(_), _] => pinned_with(slots, 0, axis)?,
        [_, Slot::At(_)] => pinned_with(slots, 1, axis)?,
    })
}

/// The quotient of a reduced pair, whose axis is the last of `rank`. A coordinate needs both
/// halves, so the pair axis is not cut.
fn quotient(slot: Slot<'_>, rank: usize, axis: MeshAxis) -> Result<AxisRule, Cause> {
    match slot {
        Slot::Partial(_) => {
            let reduce = before(0, TransitionKind::AllReduce);
            Err(illegal(Rule::NonlinearOnPartial, 0, axis, reduce))
        }
        Slot::Shard { tensor_axis, .. } if tensor_axis + 1 == rank => {
            let gather = before(0, TransitionKind::AllGather);
            Err(illegal(Rule::UnsupportedCut, 0, axis, gather))
        }
        _ => Ok(AxisRule::unary(Out::Like(0), Out::Like(0))),
    }
}

/// The shape a transition leaves. An all-reduce of the candidates of a maximum lays one from
/// every coordinate along their last axis. Every other transition keeps the shape.
fn carried(transition: &Transition, operand: &ValueLabel) -> Result<Box<[usize]>, Cause> {
    let Transition::AllReduce { axis } = transition else {
        return Ok(operand.dims.clone());
    };
    if !matches!(slot(&operand.layout, *axis), Slot::Partial(ReduceKind::MaxWithIndex)) {
        return Ok(operand.dims.clone());
    }
    let Some((1, reduced)) = operand.dims.split_last() else {
        return Err(Cause::Shape { operand: 0 });
    };
    let mut collected = reduced.to_vec();
    collected.push(operand.layout.mesh().extent(*axis) as usize);
    Ok(collected.into())
}

/// The candidate each coordinate has for a maximum along tensor axis `selected`, or its index.
/// A coordinate that holds a shard of that axis knows the maximum of its pieces only. `summed`
/// is as for [`squares`].
fn candidate(selected: usize, slot: Slot<'_>, summed: bool, axis: MeshAxis) -> Result<AxisRule, Cause> {
    match slot {
        Slot::Partial(_) => {
            let reduce = before(0, TransitionKind::AllReduce);
            Err(illegal(Rule::NonlinearOnPartial, 0, axis, reduce))
        }
        Slot::Shard { tensor_axis, .. } if tensor_axis == selected => {
            if summed {
                let gather = before(0, TransitionKind::AllGather);
                return Err(illegal(Rule::UnsupportedCut, 0, axis, gather));
            }
            Ok(AxisRule::unary(partial_of(ReduceKind::MaxWithIndex), Out::Like(0)))
        }
        _ => Ok(AxisRule::unary(Out::Like(0), Out::Like(0))),
    }
}

/// The choice among collected candidates, whose axis is the last of `rank`. Candidates and
/// their indices are cut alike, as a value and its weights are, and a coordinate needs every
/// candidate, so their axis is not cut. A choice is not linear in what it chooses among.
fn decide(slots: [Slot<'_>; 2], rank: usize, axis: MeshAxis) -> Result<AxisRule, Cause> {
    for (operand, slot) in slots.into_iter().enumerate() {
        match slot {
            Slot::Shard { tensor_axis, .. } if tensor_axis + 1 == rank => {
                let gather = before(operand, TransitionKind::AllGather);
                return Err(illegal(Rule::UnsupportedCut, operand, axis, gather));
            }
            Slot::Partial(_) => {
                let reduce = before(operand, TransitionKind::AllReduce);
                return Err(illegal(Rule::NonlinearOnPartial, operand, axis, reduce));
            }
            _ => {}
        }
    }
    weighted(&[], slots, false, axis)
}

fn pointwise(
    add: bool,
    slots: [Slot<'_>; 2],
    operands: &[&ValueLabel],
    rank: usize,
    axis: MeshAxis,
) -> Result<AxisRule, Cause> {
    Ok(match slots {
        [Slot::Replica, Slot::Replica] => AxisRule::alike(),
        [
            Slot::Shard {
                tensor_axis: lhs_axis,
                pieces: lhs,
            },
            Slot::Shard {
                tensor_axis: rhs_axis,
                pieces: rhs,
            },
        ] => {
            // Broadcasting aligns tensor axes from the end.
            let from_end = operands[0].dims.len() - lhs_axis;
            if from_end != operands[1].dims.len() - rhs_axis || !lhs.same_pieces(rhs) {
                let reshard = Lowering::Missing(Algorithm::Reshard);
                return Err(illegal(Rule::SpreadsDisagree, 1, axis, reshard));
            }
            AxisRule {
                output: shard(rank - from_end, lhs),
                cotangents: [Out::Like(0), Out::Like(1)],
            }
        }
        [Slot::Shard { tensor_axis, pieces }, Slot::Replica] => {
            shard_with_replica(0, tensor_axis, pieces, operands, rank, axis)?
        }
        [Slot::Replica, Slot::Shard { tensor_axis, pieces }] => {
            shard_with_replica(1, tensor_axis, pieces, operands, rank, axis)?
        }
        [Slot::Partial(lhs), Slot::Partial(rhs)] if add => {
            if lhs != rhs {
                let reduce = before(0, TransitionKind::AllReduce);
                return Err(illegal(Rule::KindsDisagree, 1, axis, reduce));
            }
            AxisRule {
                output: partial_of(lhs),
                cotangents: [replica(), replica()],
            }
        }
        [Slot::Partial(_), Slot::Partial(_)] => {
            let reduce = before(0, TransitionKind::AllReduce);
            return Err(illegal(Rule::ProductOfPartials, 1, axis, reduce));
        }
        [Slot::Partial(kind), Slot::Replica | Slot::Shard { .. }] => partial_with_whole(add, 0, kind, slots[1], axis)?,
        [Slot::Replica | Slot::Shard { .. }, Slot::Partial(kind)] => partial_with_whole(add, 1, kind, slots[0], axis)?,
        [Slot::At(_), _] => pinned_with(slots, 0, axis)?,
        [_, Slot::At(_)] => pinned_with(slots, 1, axis)?,
    })
}

/// A shard meets a replica: legal when the replica broadcasts over the sharded tensor axis.
fn shard_with_replica(
    sharded: usize,
    tensor_axis: usize,
    pieces: &Arc<PieceMap>,
    operands: &[&ValueLabel],
    rank: usize,
    axis: MeshAxis,
) -> Result<AxisRule, Cause> {
    let whole = 1 - sharded;
    let from_end = operands[sharded].dims.len() - tensor_axis;
    let dims = &operands[whole].dims;
    if dims.len() >= from_end && dims[dims.len() - from_end] != 1 {
        let take = before(whole, TransitionKind::TakeShard);
        return Err(illegal(Rule::SpreadsDisagree, whole, axis, take));
    }
    // Each coordinate sums its own pieces into the broadcast operand's cotangent.
    let mut cotangents = [Out::Like(0), Out::Like(1)];
    cotangents[whole] = partial();
    Ok(AxisRule {
        output: shard(rank - from_end, pieces),
        cotangents,
    })
}

/// A partial meets a replica or a shard.
fn partial_with_whole(
    add: bool,
    contribution: usize,
    kind: ReduceKind,
    whole: Slot<'_>,
    axis: MeshAxis,
) -> Result<AxisRule, Cause> {
    let other = 1 - contribution;
    if add {
        let reduce = before(contribution, TransitionKind::AllReduce);
        return Err(illegal(Rule::BiasOnContribution, other, axis, reduce));
    }
    if matches!(whole, Slot::Shard { .. }) {
        let scatter = before(contribution, TransitionKind::ReduceScatter);
        return Err(illegal(Rule::SpreadsDisagree, other, axis, scatter));
    }
    let mut cotangents = [partial(), partial()];
    cotangents[contribution] = replica();
    Ok(AxisRule {
        output: partial_of(kind),
        cotangents,
    })
}

/// A value pinned to one index of the axis meets the other operand.
fn pinned_with(slots: [Slot<'_>; 2], pinned: usize, axis: MeshAxis) -> Result<AxisRule, Cause> {
    let other = 1 - pinned;
    let transition = match (slots[pinned], slots[other]) {
        (Slot::At(index), Slot::At(met)) if index != met => TransitionKind::BroadcastFrom,
        // The pair exists at the pinned index only, and so does the cotangent of a replica.
        (_, Slot::At(_) | Slot::Replica) => {
            return Ok(AxisRule {
                output: Out::Like(pinned),
                cotangents: [Out::Like(pinned), Out::Like(pinned)],
            });
        }
        (_, Slot::Shard { .. }) => TransitionKind::AllGather,
        (_, Slot::Partial(_)) => TransitionKind::AllReduce,
    };
    Err(illegal(Rule::SubmeshesDiffer, other, axis, before(other, transition)))
}

fn matmul(
    rhs_transposed: bool,
    slots: [Slot<'_>; 2],
    operands: &[&ValueLabel],
    rank: usize,
    axis: MeshAxis,
) -> Result<AxisRule, Cause> {
    let [lhs_rank, rhs_rank] = [operands[0].dims.len(), operands[1].dims.len()];
    // The tensor axes the product contracts, and the right operand's axis that survives.
    let lhs_inner = lhs_rank - 1;
    let (rhs_inner, rhs_outer) = if rhs_transposed {
        (rhs_rank - 1, rhs_rank - 2)
    } else {
        (rhs_rank - 2, rhs_rank - 1)
    };
    let disagree = |operand, lowering| Err(illegal(Rule::SpreadsDisagree, operand, axis, lowering));
    let distributed = Lowering::Missing(Algorithm::DistributedMatMul);
    Ok(match slots {
        [Slot::Replica, Slot::Replica] => AxisRule::alike(),
        // Each coordinate computes its pieces of the output columns and a partial cotangent
        // of the replicated left operand.
        [Slot::Replica, Slot::Shard { tensor_axis, pieces }] if tensor_axis == rhs_outer => AxisRule {
            output: shard(rank - 1, pieces),
            cotangents: [partial(), Out::Like(1)],
        },
        [Slot::Replica, Slot::Shard { tensor_axis, .. }] if tensor_axis == rhs_inner => {
            return disagree(0, before(0, TransitionKind::TakeShard));
        }
        [Slot::Shard { tensor_axis, pieces }, Slot::Replica] if tensor_axis + 2 == lhs_rank => AxisRule {
            output: shard(rank - 2, pieces),
            cotangents: [Out::Like(0), partial()],
        },
        [Slot::Shard { tensor_axis, .. }, Slot::Replica] if tensor_axis == lhs_inner => {
            return disagree(1, before(1, TransitionKind::TakeShard));
        }
        // The shards lie along a batch axis the replicated operand has no entries along: each
        // coordinate computes its own batch entries, and its share of the replica's cotangent.
        [Slot::Shard { tensor_axis, pieces }, Slot::Replica]
            if tensor_axis + 2 < lhs_rank && spans_once(operands[1], lhs_rank - tensor_axis) =>
        {
            AxisRule {
                output: shard(rank - (lhs_rank - tensor_axis), pieces),
                cotangents: [Out::Like(0), partial()],
            }
        }
        [Slot::Replica, Slot::Shard { tensor_axis, pieces }]
            if tensor_axis + 2 < rhs_rank && spans_once(operands[0], rhs_rank - tensor_axis) =>
        {
            AxisRule {
                output: shard(rank - (rhs_rank - tensor_axis), pieces),
                cotangents: [partial(), Out::Like(1)],
            }
        }
        // Both operands hold the same pieces of the contracted axis: each coordinate has one
        // term of the sum.
        [
            Slot::Shard {
                tensor_axis: lhs_axis,
                pieces: lhs,
            },
            Slot::Shard {
                tensor_axis: rhs_axis,
                pieces: rhs,
            },
        ] if lhs_axis == lhs_inner && rhs_axis == rhs_inner => {
            if !lhs.same_pieces(rhs) {
                return disagree(1, Lowering::Missing(Algorithm::Reshard));
            }
            AxisRule {
                output: partial_of(ReduceKind::Sum),
                cotangents: [Out::Like(0), Out::Like(1)],
            }
        }
        [Slot::Shard { .. }, Slot::Replica] => return disagree(0, distributed),
        [Slot::Replica | Slot::Shard { .. }, Slot::Shard { .. }] => return disagree(1, distributed),
        [Slot::Partial(_), Slot::Partial(_)] => {
            let reduce = before(0, TransitionKind::AllReduce);
            return Err(illegal(Rule::ProductOfPartials, 1, axis, reduce));
        }
        [Slot::Partial(kind), Slot::Replica] => AxisRule {
            output: partial_of(kind),
            cotangents: [replica(), partial()],
        },
        [Slot::Replica, Slot::Partial(kind)] => AxisRule {
            output: partial_of(kind),
            cotangents: [partial(), replica()],
        },
        [Slot::Partial(_), Slot::Shard { .. }] => return disagree(1, before(0, TransitionKind::AllReduce)),
        [Slot::Shard { .. }, Slot::Partial(_)] => return disagree(0, before(1, TransitionKind::AllReduce)),
        [Slot::At(_), _] => pinned_with(slots, 0, axis)?,
        [_, Slot::At(_)] => pinned_with(slots, 1, axis)?,
    })
}

/// Whether `operand` has one entry along the tensor axis that is `from_end` axes from its last:
/// it does not reach that far, or its extent there is one.
fn spans_once(operand: &ValueLabel, from_end: usize) -> bool {
    let rank = operand.dims.len();
    rank < from_end || operand.dims[rank - from_end] == 1
}

fn transit(transition: &Transition, slot: Slot<'_>, operand: &ValueLabel, axis: MeshAxis) -> Result<AxisRule, Cause> {
    if transition.axis() != axis {
        // The other axes pass through. A partial there gets the cotangent of its sum back.
        let back = if matches!(slot, Slot::Partial(_)) {
            replica()
        } else {
            Out::Like(0)
        };
        return Ok(AxisRule::unary(Out::Like(0), back));
    }
    // A sum folds the terms with Tensor addition; a maximum only collects
    // candidates. An axis with one coordinate has no second term to add.
    if matches!(
        transition,
        Transition::AllReduce { .. } | Transition::ReduceScatter { .. }
    ) && matches!(slot, Slot::Partial(kind) if kind != ReduceKind::MaxWithIndex)
        && operand.layout.mesh().extent(axis) > 1
        && !crate::execution::supports_add(operand.format.value_dtype())
    {
        return Err(Cause::Format { operand: 0 });
    }
    Ok(match (transition, slot) {
        (Transition::AllReduce { .. }, Slot::Partial(_)) => AxisRule::unary(replica(), replica()),
        // Each coordinate takes its own pieces of the gathered cotangent.
        (Transition::AllGather { .. }, Slot::Shard { .. }) => AxisRule::unary(replica(), Out::Like(0)),
        // Each coordinate has the cotangent of its pieces only, so the source's is a shard.
        (
            Transition::ReduceScatter {
                tensor_axis, pieces, ..
            },
            Slot::Partial(_),
        )
        | (
            Transition::TakeShard {
                tensor_axis, pieces, ..
            },
            Slot::Replica,
        ) => {
            // A maximum is chosen where every candidate is: its reduction comes first.
            if matches!(slot, Slot::Partial(ReduceKind::MaxWithIndex)) {
                let reduce = before(0, TransitionKind::AllReduce);
                return Err(illegal(Rule::KindPassesNothing, 0, axis, reduce));
            }
            // The pair axis of a weighted mean is not one of the mean's own.
            let pair = matches!(slot, Slot::Partial(ReduceKind::WeightedMean)) && tensor_axis + 1 == operand.dims.len();
            if pair || !pieces.fits(&operand.dims, *tensor_axis) {
                return Err(Cause::Shape { operand: 0 });
            }
            AxisRule::unary(shard(*tensor_axis, pieces), shard(*tensor_axis, pieces))
        }
        (Transition::BroadcastFrom { root, .. }, _) if operand.layout.pinned(axis) == Some(*root) => {
            AxisRule::unary(replica(), Out::Like(0))
        }
        _ => {
            return Err(Cause::WrongSource {
                transition: transition.kind(),
                axis,
            });
        }
    })
}

fn broadcast(lhs: &[usize], rhs: &[usize]) -> Option<Vec<usize>> {
    let rank = lhs.len().max(rhs.len());
    let dim = |dims: &[usize], axis: usize| (axis + dims.len()).checked_sub(rank).map_or(1, |own| dims[own]);
    (0..rank)
        .map(|axis| match (dim(lhs, axis), dim(rhs, axis)) {
            (lhs, rhs) if lhs == rhs => Some(lhs),
            (1, other) | (other, 1) => Some(other),
            _ => None,
        })
        .collect()
}

fn matmul_dims(rhs_transposed: bool, lhs: &[usize], rhs: &[usize]) -> Result<Box<[usize]>, Cause> {
    let [lhs_batch @ .., rows, inner] = lhs else {
        return Err(Cause::Shape { operand: 0 });
    };
    let [rhs_batch @ .., first, second] = rhs else {
        return Err(Cause::Shape { operand: 1 });
    };
    let (rhs_inner, columns) = if rhs_transposed {
        (second, first)
    } else {
        (first, second)
    };
    let batch = broadcast(lhs_batch, rhs_batch).filter(|_| inner == rhs_inner);
    let mut dims = batch.ok_or(Cause::Shape { operand: 1 })?;
    dims.extend([*rows, *columns]);
    Ok(dims.into())
}

impl Canon for ValueLabel {
    fn canon(&self, out: &mut Sink) {
        let Self { layout, dims, format } = self;
        out.put(layout);
        out.put(&dims[..]);
        out.put(format);
    }
}

impl Canon for OpClass {
    fn canon(&self, out: &mut Sink) {
        match self {
            Self::Draw {
                site,
                label,
                distribution,
            } => {
                out.u8(0);
                out.u64(*site);
                out.put(label);
                out.put(distribution);
            }
            Self::Elementwise => out.u8(1),
            Self::Add => out.u8(2),
            Self::Mul => out.u8(3),
            Self::MatMul { rhs_transposed } => {
                out.u8(4);
                out.bool(*rhs_transposed);
            }
            Self::Transition(transition) => {
                out.u8(5);
                out.put(transition);
            }
            Self::SumSquares { axes } => {
                out.u8(6);
                out.put(&axes[..]);
            }
            Self::WeightedSum { axes } => {
                out.u8(7);
                out.put(&axes[..]);
            }
            Self::PairQuotient => out.u8(8),
            Self::MaxCandidate { axis } => {
                out.u8(9);
                out.size(*axis);
            }
            Self::IndexCandidate { axis } => {
                out.u8(10);
                out.size(*axis);
            }
            Self::MaxOfCandidates => out.u8(11),
            Self::IndexOfCandidates => out.u8(12),
            Self::Local(step) => {
                out.u8(13);
                out.put(step);
            }
        }
    }
}

impl Canon for Transition {
    fn canon(&self, out: &mut Sink) {
        match self {
            Self::AllReduce { axis } => {
                out.u8(0);
                out.put(axis);
            }
            Self::AllGather { axis } => {
                out.u8(1);
                out.put(axis);
            }
            Self::ReduceScatter {
                axis,
                tensor_axis,
                pieces,
            } => {
                out.u8(2);
                out.put(axis);
                out.size(*tensor_axis);
                out.put(&**pieces);
            }
            Self::TakeShard {
                axis,
                tensor_axis,
                pieces,
            } => {
                out.u8(3);
                out.put(axis);
                out.size(*tensor_axis);
                out.put(&**pieces);
            }
            Self::BroadcastFrom { axis, root } => {
                out.u8(4);
                out.put(axis);
                out.u32(*root);
            }
        }
    }
}
