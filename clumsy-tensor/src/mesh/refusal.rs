//! Refusals: why the rulebook turned an operation down, and the step that would make it legal.

use core::fmt;

use super::{
    MeshAxis,
    MeshError,
    OpKey,
    TransitionKind,
};

/// An operation, an input or a whole run that was turned down.
///
/// A step is refused before its arithmetic and its exchange, with one exception:
/// [`Cause::Tape`] judges the result of the arithmetic and comes after it. A run refused when it
/// ends, because it took fewer steps than its row or handed back other outputs, has computed
/// and exchanged everything before that.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    /// The step of the region that was refused. `None` when no step was: the rulebook was asked
    /// about bare labels, an operation ran outside a region, an input, a coordinate's share of
    /// a value or a cotangent was turned down, or a run was refused when it ended.
    pub at: Option<RefusedAt>,
    pub cause: Cause,
}

/// The step of a region a refusal belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RefusedAt {
    pub step: u32,
    pub op: OpKey,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Cause {
    /// A layout rule forbids the operation along `axis`. `operand` is the operand the rule
    /// objects to and `lowering` is the step that is missing.
    Illegal {
        rule: Rule,
        operand: usize,
        axis: MeshAxis,
        lowering: Lowering,
    },
    /// The operation is legal, but the caller asked for the other outcome: a whole value where
    /// the result is a partial, or a partial where it is whole.
    WrongOutcome { expected_partial: bool },
    /// A transition was applied to a value that is not spread the way it consumes.
    WrongSource { transition: TransitionKind, axis: MeshAxis },
    /// The class takes another number of operands.
    Operands { expected: usize },
    /// The operand's global shape does not fit the operation or its piece map.
    Shape { operand: usize },
    /// The operand is not dense, its element type differs from operand 0, or the operation does
    /// not take that element type.
    Format { operand: usize },
    /// The operand lives on another mesh than operand 0.
    Mesh { operand: usize },
    /// The labels of the result do not form a layout.
    Label(MeshError),
    /// A region cannot start from this input.
    Input { input: u32, fault: InputFault },
    /// A region cannot make this draw.
    Draw(DrawFault),
    /// The declaration of a local operation is invalid independently of placement.
    Local(Box<str>),
    /// A run needs every coordinate along `axis` to hold a piece of this value's shard.
    EmptyShard { value: u32, axis: MeshAxis },
    /// The run left its plan: this step is not the one the row has here, or the region ended
    /// with steps or outputs other than the row's.
    Strayed,
    /// A local result has the wrong shape, format, device, tracking or cotangent type.
    Tape,
    /// The cotangent given for this output is not the one its row takes at this coordinate: it
    /// is for an output no cotangent flows back from or that does not live here, or it has
    /// another shape, element type or device.
    Cotangent { output: u32 },
    /// A mesh operation ran outside a region.
    NoPlan,
    /// The value belongs to another region.
    ForeignValue,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputFault {
    /// A state name is empty or repeated, or its gradient view disagrees with tracking.
    Binding,
    /// A requested view cannot be formed, or the update is not a cut of the replica.
    Placement,
    /// A named input would have an empty shard in storage, gradient, update or compute.
    EmptyShard(MeshAxis),
    /// A sharded update would have more than one owner along this axis.
    ReplicatedUpdate(MeshAxis),
    /// It lives on another mesh than the region.
    OtherMesh,
    /// One of its piece maps does not cut the tensor axis it names.
    Shape,
    /// It is a partial. A region starts from whole values.
    Partial,
    /// It is tracked, and its format has no cotangent or its local tensor declares another
    /// element type for its own than the row gives it.
    Cotangent,
    /// The plan has another number of inputs. This is the first one without a counterpart.
    Count,
    /// Its local tensor is missing where the value lives, present where it does not, on
    /// another device than the run's, or not of the shape and format its label gives this
    /// coordinate.
    Payload,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrawFault {
    /// Its label lives on another mesh than the region.
    OtherMesh,
    /// One of its piece maps does not cut the tensor axis it names.
    Shape,
    /// Its label is a partial. A draw is a whole value.
    Partial,
    /// Its format is not dense F32, F64 or BF16.
    Format,
    /// The parameters are not a distribution in the precision the format is sampled in.
    Parameters,
    /// The global shape has more elements than a stream can address.
    Extent,
    /// The row already has a draw with this site.
    Site,
}

/// The layout rule an operation broke.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    /// An operation that is not linear was applied to contributions before their reduction.
    NonlinearOnPartial,
    /// A whole value was added to every contribution, or whole weights were summed beside the
    /// contributions they weigh, so the reduction would count the whole operand once for each
    /// coordinate.
    BiasOnContribution,
    /// Two partials were multiplied: the product of sums is not the sum of the products.
    ProductOfPartials,
    /// The operands are spread differently along the axis.
    SpreadsDisagree,
    /// The operation does not take an operand cut this way along the axis: a reduction whose
    /// contracted tensor axes are already cut along another mesh axis, or a quotient or a
    /// choice among candidates whose last axis is cut.
    UnsupportedCut,
    /// The operands live at different indices of the axis.
    SubmeshesDiffer,
    /// Two partials of different kinds were added: their contributions belong to different
    /// reductions.
    KindsDisagree,
    /// A partial was given to an operation its kind does not pass through. A weighted mean and
    /// a maximum take no arithmetic before their reduction, and the candidates of a maximum are
    /// collected before any piece of the result is taken.
    KindPassesNothing,
    /// A use sends back a cotangent in a layout the mesh cannot turn into the declared one.
    CotangentSpreads,
}

/// The step that would make a refused operation legal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lowering {
    /// Apply this transition to the operand first.
    Before { operand: usize, transition: TransitionKind },
    /// No sequence of transitions makes it legal: the algorithm does not exist here.
    Missing(Algorithm),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Algorithm {
    /// Moving a shard from one piece map to another.
    Reshard,
    /// A matrix product whose operands are sharded along axes the product does not contract
    /// together.
    DistributedMatMul,
}

impl From<Cause> for Refusal {
    fn from(cause: Cause) -> Self {
        Self { at: None, cause }
    }
}

impl From<MeshError> for Cause {
    fn from(error: MeshError) -> Self {
        Self::Label(error)
    }
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.at {
            Some(RefusedAt { step, op }) => write!(f, "step {step} ({}) is refused: {}", op.key, self.cause),
            None => write!(f, "refused: {}", self.cause),
        }
    }
}

impl fmt::Display for Cause {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Illegal {
                rule,
                operand,
                axis,
                lowering,
            } => write!(
                f,
                "{rule:?} at operand {operand} along the {axis:?} axis; missing step: {lowering:?}"
            ),
            Self::WrongOutcome { expected_partial: true } => f.write_str("the result is whole, not a partial"),
            Self::WrongOutcome {
                expected_partial: false,
            } => f.write_str("the result is a partial, not a whole value"),
            Self::WrongSource { transition, axis } => {
                write!(
                    f,
                    "{transition:?} does not consume how the value is spread along the {axis:?} axis"
                )
            }
            Self::Operands { expected } => write!(f, "the operation takes {expected} operands"),
            Self::Shape { operand } => write!(f, "the global shape of operand {operand} does not fit"),
            Self::Format { operand } => write!(f, "the operation does not accept the format of operand {operand}"),
            Self::Mesh { operand } => write!(f, "operand {operand} lives on another mesh"),
            Self::Label(error) => write!(f, "the result has no layout: {error}"),
            Self::Input { input, fault } => write!(f, "a region cannot start from input {input}: {fault:?}"),
            Self::Draw(fault) => write!(f, "a region cannot make this draw: {fault:?}"),
            Self::Local(reason) => write!(f, "invalid local operation: {reason}"),
            Self::EmptyShard { value, axis } => {
                write!(
                    f,
                    "a coordinate holds no piece of value {value} along the {axis:?} axis"
                )
            }
            Self::Strayed => f.write_str("the run left its plan"),
            Self::Tape => {
                f.write_str("the local result's shape, format, device, tracking or cotangent type differs from the row")
            }
            Self::Cotangent { output } => write!(f, "output {output} does not take this cotangent here"),
            Self::NoPlan => f.write_str("a mesh operation ran outside a region"),
            Self::ForeignValue => f.write_str("the value belongs to another region"),
        }
    }
}

impl core::error::Error for Cause {}

impl core::error::Error for Refusal {}
