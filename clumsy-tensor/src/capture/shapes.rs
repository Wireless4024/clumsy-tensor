//! Explicit axis provenance over the existing forward trace.
//!
//! Analysis owns metadata only and never executes a Tensor operation. An input
//! axis becomes symbolic only when the caller declares it; equal observed sizes
//! do not imply a relationship. State geometry remains fixed. Operation owners
//! supply typed rules, independently of serialized numerical configuration.
//!
//! This describes the recorded Rust execution path, not arbitrary host control
//! flow. Callers must preserve that path when using a specialization. Literal
//! reshape/broadcast targets can hide host shape reads, so an analysis with any
//! declared symbols requires explicit shape helpers for those relationships.
use super::{
    Node,
    Trace,
    ValueInfo,
};
use crate::{
    DynLayout,
    Result,
};
use anyhow::{
    Context,
    bail,
    ensure,
};
use std::{
    collections::{
        BTreeMap,
        BTreeSet,
    },
    fmt,
};

#[cfg(test)]
mod tests;

/// Native logical-layout semantics supplied by the numerical operation owner.
/// Input indexes refer to numerical inputs, except `reference`, which indexes
/// [`Node::shape_inputs`]. These rules currently describe one-output operations.
/// A custom owner is responsible for declaring its actual contract; analysis
/// verifies that contract against the captured metadata before returning it.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum ShapeRule {
    #[default]
    Opaque,
    /// Fresh contiguous output with the selected input's logical dimensions.
    Preserve {
        input: usize,
    },
    /// Fresh output with the selected input's dimensions and strides, offset zero.
    PreserveLayout {
        input: usize,
    },
    /// Ordinary right-aligned broadcasting into a fresh contiguous output.
    Elementwise,
    /// Equal-rank, equal-dimension inputs, with equality guards on rebindings.
    SameShape,
    /// Input zero has a feature axis; remaining inputs are vectors of that size.
    Normalize,
    /// Broadcasted `[..., M, K] x [..., K, N]` with optional `[N]` bias.
    Matmul,
    /// Preserve the exact input layout and offset.
    Alias,
    /// Preserve an already-contiguous layout or copy a noncontiguous input,
    /// guarding the observed choice when dimensions change.
    Contiguous,
    Permute {
        axes: Vec<usize>,
    },
    ReshapeLiteral,
    BroadcastLiteral,
    Flatten {
        start: usize,
        end: usize,
    },
    Unsqueeze {
        axis: usize,
    },
    Squeeze {
        axis: usize,
    },
    SqueezeAll,
    ReshapeLike {
        reference: usize,
    },
    UnflattenLike {
        axis: usize,
        reference: usize,
        start: usize,
        end: usize,
    },
    BroadcastLike {
        reference: usize,
    },
}

/// Bind one named input axis to a symbol. Reusing a symbol on another input
/// declares equality, and therefore requires equal observed extents.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InputAxis {
    pub input: String,
    pub axis: usize,
    pub name: String,
}

/// A dimension or element-stride expression. Products are normalized without
/// inferring equality from observed values and evaluated with checked arithmetic.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum DimExpr {
    Constant(usize),
    Symbol(String),
    Product(Vec<DimExpr>),
}
impl DimExpr {
    pub fn depends_on(&self, name: &str) -> bool {
        match self {
            Self::Constant(_) => false,
            Self::Symbol(symbol) => symbol == name,
            Self::Product(factors) => factors.iter().any(|factor| factor.depends_on(name)),
        }
    }
    fn product(factors: impl IntoIterator<Item = Self>) -> Result<Self> {
        fn flatten(expr: DimExpr, flat: &mut Vec<DimExpr>) {
            match expr {
                DimExpr::Product(factors) => {
                    for factor in factors {
                        flatten(factor, flat);
                    }
                }
                expr => flat.push(expr),
            }
        }
        let mut flat = Vec::new();
        for factor in factors {
            flatten(factor, &mut flat);
        }
        if flat.contains(&Self::Constant(0)) {
            return Ok(Self::Constant(0));
        }
        let mut constant = 1usize;
        let mut symbolic = Vec::new();
        for factor in flat {
            if let Self::Constant(value) = factor {
                constant = constant
                    .checked_mul(value)
                    .context("shape expression product overflow")?;
            } else {
                symbolic.push(factor);
            }
        }
        if constant != 1 || symbolic.is_empty() {
            symbolic.push(Self::Constant(constant));
        }
        symbolic.sort();
        if symbolic.len() == 1 {
            Ok(symbolic.pop().unwrap())
        } else {
            Ok(Self::Product(symbolic))
        }
    }
    fn evaluate(&self, bindings: &BTreeMap<String, usize>) -> Result<usize> {
        match self {
            Self::Constant(value) => Ok(*value),
            Self::Symbol(name) => bindings
                .get(name)
                .copied()
                .with_context(|| format!("missing shape symbol {name:?}")),
            Self::Product(factors) => {
                let values = factors
                    .iter()
                    .map(|factor| factor.evaluate(bindings))
                    .collect::<Result<Vec<_>>>()?;
                if values.contains(&0) {
                    return Ok(0);
                }
                values.into_iter().try_fold(1usize, |product, value| {
                    product
                        .checked_mul(value)
                        .with_context(|| format!("shape expression {self} overflow"))
                })
            }
        }
    }
}
impl fmt::Display for DimExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Constant(value) => write!(f, "{value}"),
            Self::Symbol(name) => f.write_str(name),
            Self::Product(factors) => {
                f.write_str("(")?;
                for (index, factor) in factors.iter().enumerate() {
                    if index != 0 {
                        f.write_str(" * ")?;
                    }
                    write!(f, "{factor}")?;
                }
                f.write_str(")")
            }
        }
    }
}

/// The original boundary or node that prevents a value from specializing.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum ShapeBlocker {
    /// An input value index whose layout cannot be parameterized safely.
    Input(usize),
    /// An operation index in the original [`Trace::nodes`].
    Node(usize),
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ShapeProvenance {
    /// Proven from declared inputs, fixed state and typed operation contracts.
    Symbolic,
    /// Observed metadata only; downstream values retain this original blocker.
    ObservedOnly { blocked_by: ShapeBlocker, reason: String },
}

/// Metadata for the value at the same index in [`Trace::values`]. Expressions
/// are usable for specialization only when provenance is `Symbolic`.
#[derive(Clone, Debug)]
pub struct ShapeValue {
    pub observed: ValueInfo,
    pub shape: Vec<DimExpr>,
    pub strides: Vec<DimExpr>,
    pub offset: DimExpr,
    pub provenance: ShapeProvenance,
}
impl ShapeValue {
    fn fixed(observed: &ValueInfo) -> Self {
        Self {
            observed: observed.clone(),
            shape: observed.shape.iter().copied().map(DimExpr::Constant).collect(),
            strides: observed.strides.iter().copied().map(DimExpr::Constant).collect(),
            offset: DimExpr::Constant(observed.offset),
            provenance: ShapeProvenance::Symbolic,
        }
    }
    fn blocked(observed: &ValueInfo, blocked_by: ShapeBlocker, reason: impl Into<String>) -> Self {
        Self {
            provenance: ShapeProvenance::ObservedOnly {
                blocked_by,
                reason: reason.into(),
            },
            ..Self::fixed(observed)
        }
    }
    fn evaluate(&self, bindings: &BTreeMap<String, usize>) -> Result<ValueInfo> {
        let value = ValueInfo {
            dtype: self.observed.dtype,
            shape: self
                .shape
                .iter()
                .map(|dim| dim.evaluate(bindings))
                .collect::<Result<_>>()?,
            strides: self
                .strides
                .iter()
                .map(|stride| stride.evaluate(bindings))
                .collect::<Result<_>>()?,
            offset: self.offset.evaluate(bindings)?,
        };
        validate_metadata(&value)?;
        Ok(value)
    }
}

#[derive(Clone, Debug)]
enum Guard {
    Equal(DimExpr, DimExpr, String),
    NotEqual(DimExpr, DimExpr, String),
    Contiguous(usize, bool, String),
}
impl Guard {
    fn check(&self, bindings: &BTreeMap<String, usize>, values: &[ValueInfo]) -> Result<()> {
        match self {
            Self::Equal(lhs, rhs, reason) => ensure!(
                lhs.evaluate(bindings)? == rhs.evaluate(bindings)?,
                "shape guard failed ({reason}): {lhs} must equal {rhs}"
            ),
            Self::NotEqual(lhs, rhs, reason) => ensure!(
                lhs.evaluate(bindings)? != rhs.evaluate(bindings)?,
                "shape guard failed ({reason}): {lhs} must differ from {rhs}"
            ),
            Self::Contiguous(value, expected, reason) => {
                let value = &values[*value];
                ensure!(
                    DynLayout::strided(&value.shape, &value.strides)?.is_contiguous() == *expected,
                    "shape guard failed ({reason}): source contiguity must remain {expected}"
                );
            }
        }
        Ok(())
    }
}

/// A metadata-only analysis of one captured execution path. Unknown operations
/// block their dependent values rather than guessing axis relationships.
#[derive(Clone, Debug)]
pub struct ShapeAnalysis {
    values: Vec<ShapeValue>,
    symbols: BTreeMap<String, usize>,
    guards: Vec<Guard>,
}
impl ShapeAnalysis {
    pub fn value(&self, id: usize) -> Result<&ShapeValue> {
        self.values
            .get(id)
            .with_context(|| format!("shape value {id} is outside the trace"))
    }
    pub fn values(&self) -> &[ShapeValue] {
        &self.values
    }
    /// Declared symbol names and their captured extents, sorted by name.
    pub fn symbols(&self) -> impl ExactSizeIterator<Item = (&str, usize)> {
        self.symbols.iter().map(|(name, &extent)| (name.as_str(), extent))
    }
    /// Evaluate metadata under new symbol values. Omitted symbols retain their
    /// captured extents. Unknown or duplicate bindings, overflow and violated
    /// operation/layout guards are errors. No Tensor storage is allocated and
    /// no numerical operation executes.
    ///
    /// Native empty-layout and singleton-dependent view decisions are guarded;
    /// a specialization cannot cross such a captured decision unless its rule
    /// proves the same metadata representation. Unaffected supported branches
    /// remain available when another branch is `ObservedOnly`.
    pub fn specialize(&self, bindings: &[(&str, usize)]) -> Result<SpecializedShapes> {
        let mut bound = self.symbols.clone();
        let mut supplied = BTreeSet::new();
        for &(name, extent) in bindings {
            ensure!(supplied.insert(name), "duplicate shape binding {name:?}");
            let target = bound
                .get_mut(name)
                .with_context(|| format!("unknown shape symbol {name:?}"))?;
            *target = extent;
        }
        let values = self
            .values
            .iter()
            .enumerate()
            .map(|(id, value)| match value.provenance {
                ShapeProvenance::Symbolic => value
                    .evaluate(&bound)
                    .with_context(|| format!("specializing shape value {id}")),
                ShapeProvenance::ObservedOnly { .. } => Ok(value.observed.clone()),
            })
            .collect::<Result<Vec<_>>>()?;
        for guard in &self.guards {
            guard.check(&bound, &values)?;
        }
        Ok(SpecializedShapes {
            values,
            provenance: self.values.iter().map(|value| value.provenance.clone()).collect(),
        })
    }
}

/// Specialized metadata indexed exactly like the original trace. Blocked values
/// remain diagnosable, but [`Self::value`] refuses to expose their observations
/// as if they were a proven specialization.
#[derive(Clone, Debug)]
pub struct SpecializedShapes {
    values: Vec<ValueInfo>,
    provenance: Vec<ShapeProvenance>,
}
impl SpecializedShapes {
    pub fn value(&self, id: usize) -> Result<&ValueInfo> {
        match self.provenance(id)? {
            ShapeProvenance::Symbolic => Ok(&self.values[id]),
            ShapeProvenance::ObservedOnly { blocked_by, reason } => {
                bail!("shape value {id} is observed-only, blocked by {blocked_by:?}: {reason}")
            }
        }
    }
    pub fn provenance(&self, id: usize) -> Result<&ShapeProvenance> {
        self.provenance
            .get(id)
            .with_context(|| format!("shape value {id} is outside the trace"))
    }
    pub fn blocked_by(&self, id: usize) -> Result<Option<ShapeBlocker>> {
        Ok(match self.provenance(id)? {
            ShapeProvenance::Symbolic => None,
            ShapeProvenance::ObservedOnly { blocked_by, .. } => Some(*blocked_by),
        })
    }
}

impl Trace {
    /// Infer logical shapes, element strides and offsets from explicit input
    /// axes and the rules recorded by native operation owners. Dynamic input
    /// layouts currently require canonical row-major strides, including size-one
    /// axes. Other input layouts produce an `ObservedOnly` diagnostic. Fixed
    /// state keeps its original strided metadata.
    ///
    /// Every supported derived value is checked against the capture point.
    /// This does not change numerical replay, trace serialization or dispatch,
    /// and does not prove unrecorded Rust branches or arbitrary host shape math.
    pub fn infer_shapes(&self, axes: &[InputAxis]) -> Result<ShapeAnalysis> {
        for (id, value) in self.values.iter().enumerate() {
            validate_metadata(value).with_context(|| format!("invalid captured metadata for value {id}"))?;
        }
        let mut input_names = BTreeMap::new();
        for input in &self.inputs {
            ensure!(
                input.value < self.values.len(),
                "input {:?} has an invalid value index",
                input.name
            );
            ensure!(
                input_names.insert(input.name.as_str(), input.value).is_none(),
                "duplicate input name {:?}",
                input.name
            );
        }
        let mut declarations = BTreeMap::new();
        let mut symbols = BTreeMap::new();
        for axis in axes {
            ensure!(!axis.name.is_empty(), "shape symbol names must be nonempty");
            let &id = input_names
                .get(axis.input.as_str())
                .with_context(|| format!("unknown shape input {:?}", axis.input))?;
            let &extent = self.values[id]
                .shape
                .get(axis.axis)
                .with_context(|| format!("axis {} is outside input {:?}", axis.axis, axis.input))?;
            ensure!(
                declarations.insert((id, axis.axis), axis.name.clone()).is_none(),
                "input {:?} axis {} was declared twice",
                axis.input,
                axis.axis
            );
            if let Some(previous) = symbols.insert(axis.name.clone(), extent) {
                ensure!(
                    previous == extent,
                    "shape symbol {:?} has conflicting captured extents",
                    axis.name
                );
            }
        }
        let mut values: Vec<Option<ShapeValue>> = vec![None; self.values.len()];
        let mut guards = Vec::new();
        for boundary in self.inputs.iter().chain(&self.state) {
            let observed = self
                .values
                .get(boundary.value)
                .context("capture boundary has an invalid value index")?;
            ensure!(
                values[boundary.value].is_none(),
                "capture value {} has multiple boundaries",
                boundary.value
            );
            let mut value = ShapeValue::fixed(observed);
            let mut dynamic = false;
            for (axis, dim) in value.shape.iter_mut().enumerate() {
                if let Some(name) = declarations.get(&(boundary.value, axis)) {
                    *dim = DimExpr::Symbol(name.clone());
                    dynamic = true;
                }
            }
            if dynamic {
                let canonical = DynLayout::contiguous(&observed.shape)?;
                if canonical.strides().eq(observed.strides.iter().copied()) {
                    value.strides = contiguous_strides(&value.shape, &symbols, &mut guards, "dynamic input layout")?;
                } else {
                    value.provenance = ShapeProvenance::ObservedOnly {
                        blocked_by: ShapeBlocker::Input(boundary.value),
                        reason: format!(
                            "dynamic input {:?} requires canonical row-major strides; arbitrary strided input relations are not inferred",
                            boundary.name
                        ),
                    };
                }
            }
            values[boundary.value] = Some(value);
        }
        for (index, node) in self.nodes.iter().enumerate() {
            let inputs = node
                .inputs
                .iter()
                .map(|&id| known_value(&values, id, index))
                .collect::<Result<Vec<_>>>()?;
            let references = node
                .shape_inputs
                .iter()
                .map(|&id| known_value(&values, id, index))
                .collect::<Result<Vec<_>>>()?;
            let inherited = inputs
                .iter()
                .chain(&references)
                .filter_map(|value| match &value.provenance {
                    ShapeProvenance::Symbolic => None,
                    ShapeProvenance::ObservedOnly { blocked_by, reason } => Some((*blocked_by, reason.clone())),
                })
                .min_by_key(|(blocked_by, _)| *blocked_by);
            let mut inferred = Vec::with_capacity(node.outputs.len());
            for &id in &node.outputs {
                let observed = self
                    .values
                    .get(id)
                    .with_context(|| format!("node {index} has invalid output value {id}"))?;
                ensure!(values[id].is_none(), "node {index} overwrites captured value {id}");
                let value = if let Some((blocked_by, reason)) = &inherited {
                    ShapeValue::blocked(observed, *blocked_by, reason.clone())
                } else if node.outputs.len() != 1 {
                    ShapeValue::blocked(
                        observed,
                        ShapeBlocker::Node(index),
                        "multiple-output shape rules are not supported",
                    )
                } else {
                    let guard_start = guards.len();
                    let value = derive(index, node, &inputs, &references, observed, &symbols, &mut guards)?;
                    if matches!(value.provenance, ShapeProvenance::ObservedOnly { .. }) {
                        guards.truncate(guard_start);
                    }
                    value
                };
                inferred.push((id, value));
            }
            for (id, value) in inferred {
                ensure!(values[id].is_none(), "node {index} repeats output value {id}");
                values[id] = Some(value);
            }
        }
        let values = values
            .into_iter()
            .enumerate()
            .map(|(id, value)| value.with_context(|| format!("captured value {id} has no boundary or producer")))
            .collect::<Result<Vec<_>>>()?;
        for output in &self.outputs {
            ensure!(
                output.value < values.len(),
                "output {:?} has an invalid value index",
                output.name
            );
        }
        let analysis = ShapeAnalysis {
            values,
            symbols,
            guards,
        };
        let captured = analysis
            .specialize(&[])
            .context("shape rules do not hold at the captured bindings")?;
        for (id, value) in analysis.values.iter().enumerate() {
            if value.provenance == ShapeProvenance::Symbolic {
                let derived = captured.value(id)?;
                ensure!(
                    derived.shape == value.observed.shape
                        && derived.strides == value.observed.strides
                        && derived.offset == value.observed.offset,
                    "shape rule metadata mismatch for value {id}: inferred {derived:?}, observed {:?}",
                    value.observed
                );
            }
        }
        Ok(analysis)
    }
}

fn validate_metadata(value: &ValueInfo) -> Result<()> {
    let layout = DynLayout::strided(&value.shape, &value.strides)?;
    value
        .offset
        .checked_add(layout.span_elements())
        .context("shape offset/span overflow")?;
    Ok(())
}
fn known_value(values: &[Option<ShapeValue>], id: usize, node: usize) -> Result<&ShapeValue> {
    values
        .get(id)
        .and_then(Option::as_ref)
        .with_context(|| format!("node {node} depends on value {id} without an earlier boundary or producer"))
}
fn equal(guards: &mut Vec<Guard>, lhs: DimExpr, rhs: DimExpr, reason: &str) {
    if lhs != rhs {
        guards.push(Guard::Equal(lhs, rhs, reason.into()));
    }
}
fn not_equal(guards: &mut Vec<Guard>, lhs: DimExpr, rhs: DimExpr, reason: &str) {
    guards.push(Guard::NotEqual(lhs, rhs, reason.into()));
}
fn contiguous_strides(
    shape: &[DimExpr],
    symbols: &BTreeMap<String, usize>,
    guards: &mut Vec<Guard>,
    reason: &str,
) -> Result<Vec<DimExpr>> {
    let numel = DimExpr::product(shape.iter().cloned())?;
    if numel.evaluate(symbols)? == 0 {
        equal(guards, numel, DimExpr::Constant(0), reason);
        return Ok(vec![DimExpr::Constant(0); shape.len()]);
    }
    // DynLayout canonically uses all-zero strides for empty domains. Keeping
    // this branch explicit avoids inventing stride expressions across zero.
    not_equal(guards, numel, DimExpr::Constant(0), reason);
    (0..shape.len())
        .map(|axis| DimExpr::product(shape[axis + 1..].iter().cloned()))
        .collect()
}
fn contiguous_output(
    observed: &ValueInfo,
    shape: Vec<DimExpr>,
    offset: DimExpr,
    symbols: &BTreeMap<String, usize>,
    guards: &mut Vec<Guard>,
) -> Result<ShapeValue> {
    Ok(ShapeValue {
        strides: contiguous_strides(&shape, symbols, guards, "contiguous output layout")?,
        shape,
        offset,
        observed: observed.clone(),
        provenance: ShapeProvenance::Symbolic,
    })
}
fn alias(observed: &ValueInfo, input: &ShapeValue) -> ShapeValue {
    ShapeValue {
        observed: observed.clone(),
        shape: input.shape.clone(),
        strides: input.strides.clone(),
        offset: input.offset.clone(),
        provenance: ShapeProvenance::Symbolic,
    }
}
fn broadcast_shapes(lhs: &[DimExpr], rhs: &[DimExpr]) -> Option<Vec<DimExpr>> {
    let rank = lhs.len().max(rhs.len());
    let one = DimExpr::Constant(1);
    (0..rank)
        .map(|axis| {
            let left = axis.checked_sub(rank - lhs.len()).map_or(&one, |axis| &lhs[axis]);
            let right = axis.checked_sub(rank - rhs.len()).map_or(&one, |axis| &rhs[axis]);
            if left == right || *right == DimExpr::Constant(1) {
                Some(left.clone())
            } else if *left == DimExpr::Constant(1) {
                Some(right.clone())
            } else {
                None
            }
        })
        .collect()
}

fn derive(
    index: usize,
    node: &Node,
    inputs: &[&ShapeValue],
    references: &[&ShapeValue],
    observed: &ValueInfo,
    symbols: &BTreeMap<String, usize>,
    guards: &mut Vec<Guard>,
) -> Result<ShapeValue> {
    let blocked = |reason: &str| ShapeValue::blocked(observed, ShapeBlocker::Node(index), reason);
    let input = |position: usize| {
        inputs
            .get(position)
            .copied()
            .with_context(|| format!("node {index} shape rule needs input {position}"))
    };
    let reference = |position: usize| {
        references
            .get(position)
            .copied()
            .with_context(|| format!("node {index} shape rule needs shape input {position}"))
    };
    let fresh =
        |shape, guards: &mut Vec<Guard>| contiguous_output(observed, shape, DimExpr::Constant(0), symbols, guards);
    let require_contiguous = |guards: &mut Vec<Guard>| {
        guards.push(Guard::Contiguous(node.inputs[0], true, format!("node {index} reshape")));
    };
    match &node.operation.shape {
        ShapeRule::Opaque => Ok(blocked("operation owner did not declare a native shape rule")),
        ShapeRule::Preserve { input: position } => fresh(input(*position)?.shape.clone(), guards),
        ShapeRule::PreserveLayout { input: position } => Ok(ShapeValue {
            offset: DimExpr::Constant(0),
            ..alias(observed, input(*position)?)
        }),
        ShapeRule::Elementwise => {
            let mut shape = input(0)?.shape.clone();
            for value in &inputs[1..] {
                let Some(broadcast) = broadcast_shapes(&shape, &value.shape) else {
                    return Ok(blocked(
                        "broadcast axes require the same expression or a constant one; equal observed sizes do not prove a relationship",
                    ));
                };
                shape = broadcast;
            }
            fresh(shape, guards)
        }
        ShapeRule::SameShape => {
            let shape = &input(0)?.shape;
            for value in &inputs[1..] {
                ensure!(
                    value.shape.len() == shape.len(),
                    "node {index} same-shape input ranks differ"
                );
                for (lhs, rhs) in shape.iter().zip(&value.shape) {
                    equal(guards, lhs.clone(), rhs.clone(), "same-shape input dimensions");
                }
            }
            fresh(shape.clone(), guards)
        }
        ShapeRule::Normalize => {
            let shape = &input(0)?.shape;
            let feature = shape
                .last()
                .context("normalization shape rule requires a feature axis")?;
            for value in &inputs[1..] {
                ensure!(
                    value.shape.len() == 1,
                    "node {index} normalization parameters must be vectors"
                );
                equal(
                    guards,
                    value.shape[0].clone(),
                    feature.clone(),
                    "normalization feature dimension",
                );
            }
            fresh(shape.clone(), guards)
        }
        ShapeRule::Matmul => {
            ensure!(
                matches!(inputs.len(), 2 | 3),
                "node {index} matmul shape rule requires two matrices and an optional bias"
            );
            let lhs = &input(0)?.shape;
            let rhs = &input(1)?.shape;
            ensure!(
                lhs.len() >= 2 && rhs.len() >= 2,
                "node {index} matmul inputs require rank at least two"
            );
            let Some(mut shape) = broadcast_shapes(&lhs[..lhs.len() - 2], &rhs[..rhs.len() - 2]) else {
                return Ok(blocked(
                    "matmul batch axes require the same expression or a constant one",
                ));
            };
            equal(
                guards,
                lhs[lhs.len() - 1].clone(),
                rhs[rhs.len() - 2].clone(),
                "matmul contracted dimensions",
            );
            if let Some(bias) = inputs.get(2) {
                ensure!(bias.shape.len() == 1, "node {index} matmul bias must be a vector");
                equal(
                    guards,
                    bias.shape[0].clone(),
                    rhs[rhs.len() - 1].clone(),
                    "matmul bias width",
                );
            }
            shape.push(lhs[lhs.len() - 2].clone());
            shape.push(rhs[rhs.len() - 1].clone());
            fresh(shape, guards)
        }
        rule => {
            ensure!(
                inputs.len() == 1,
                "node {index} view shape rule requires one numerical input"
            );
            let source = input(0)?;
            let mut shape = source.shape.clone();
            match rule {
                ShapeRule::Alias => return Ok(alias(observed, source)),
                ShapeRule::Contiguous => {
                    let contiguous =
                        DynLayout::strided(&source.observed.shape, &source.observed.strides)?.is_contiguous();
                    guards.push(Guard::Contiguous(
                        node.inputs[0],
                        contiguous,
                        format!("node {index} contiguous choice"),
                    ));
                    return if contiguous {
                        Ok(alias(observed, source))
                    } else {
                        fresh(shape, guards)
                    };
                }
                ShapeRule::Permute { axes } => {
                    ensure!(axes.len() == shape.len(), "node {index} permutation rank mismatch");
                    for (position, &axis) in axes.iter().enumerate() {
                        ensure!(
                            axis < shape.len() && !axes[..position].contains(&axis),
                            "node {index} has an invalid permutation"
                        );
                    }
                    return Ok(ShapeValue {
                        shape: axes.iter().map(|&axis| source.shape[axis].clone()).collect(),
                        strides: axes.iter().map(|&axis| source.strides[axis].clone()).collect(),
                        ..alias(observed, source)
                    });
                }
                ShapeRule::ReshapeLiteral | ShapeRule::BroadcastLiteral if !symbols.is_empty() => {
                    return Ok(blocked(
                        "literal target dimensions can hide host shape dependencies; use a structural or *_like shape helper",
                    ));
                }
                ShapeRule::ReshapeLiteral => {
                    shape = observed.shape.iter().copied().map(DimExpr::Constant).collect();
                    equal(
                        guards,
                        DimExpr::product(source.shape.clone())?,
                        DimExpr::product(shape.clone())?,
                        "reshape element count",
                    );
                }
                ShapeRule::ReshapeLike { reference: position } => {
                    shape = reference(*position)?.shape.clone();
                    equal(
                        guards,
                        DimExpr::product(source.shape.clone())?,
                        DimExpr::product(shape.clone())?,
                        "reshape-like element count",
                    );
                }
                ShapeRule::UnflattenLike {
                    axis,
                    reference: position,
                    start,
                    end,
                } => {
                    let target = &reference(*position)?.shape;
                    ensure!(
                        *axis < shape.len() && start <= end && *end < target.len(),
                        "node {index} unflatten axes are invalid"
                    );
                    let replacement = &target[*start..=*end];
                    equal(
                        guards,
                        shape[*axis].clone(),
                        DimExpr::product(replacement.iter().cloned())?,
                        "unflatten-like axis extent",
                    );
                    shape.splice(*axis..=*axis, replacement.iter().cloned());
                }
                ShapeRule::Flatten { start, end } => {
                    ensure!(
                        start <= end && *end < shape.len(),
                        "node {index} flatten axes are invalid"
                    );
                    if start == end {
                        return Ok(alias(observed, source));
                    }
                    let extent = DimExpr::product(shape[*start..=*end].iter().cloned())?;
                    shape.splice(*start..=*end, [extent]);
                }
                ShapeRule::Unsqueeze { axis } => {
                    ensure!(*axis <= shape.len(), "node {index} unsqueeze axis is invalid");
                    shape.insert(*axis, DimExpr::Constant(1));
                }
                ShapeRule::Squeeze { axis } => {
                    ensure!(*axis < shape.len(), "node {index} squeeze axis is invalid");
                    if source.observed.shape[*axis] != 1 {
                        not_equal(
                            guards,
                            shape[*axis].clone(),
                            DimExpr::Constant(1),
                            "skipped squeeze axis",
                        );
                        return Ok(alias(observed, source));
                    }
                    equal(
                        guards,
                        shape[*axis].clone(),
                        DimExpr::Constant(1),
                        "removed squeeze axis",
                    );
                    shape.remove(*axis);
                }
                ShapeRule::SqueezeAll => {
                    let mut retained = Vec::new();
                    for (axis, dim) in shape.iter().enumerate() {
                        if source.observed.shape[axis] == 1 {
                            equal(guards, dim.clone(), DimExpr::Constant(1), "removed squeeze-all axis");
                        } else {
                            not_equal(guards, dim.clone(), DimExpr::Constant(1), "retained squeeze-all axis");
                            retained.push(dim.clone());
                        }
                    }
                    if retained.len() == shape.len() {
                        return Ok(alias(observed, source));
                    }
                    shape = retained;
                }
                ShapeRule::BroadcastLiteral | ShapeRule::BroadcastLike { .. } => {
                    let target = match rule {
                        ShapeRule::BroadcastLike { reference: position } => reference(*position)?.shape.clone(),
                        _ => observed.shape.iter().copied().map(DimExpr::Constant).collect(),
                    };
                    ensure!(
                        target.len() >= shape.len(),
                        "node {index} broadcast target rank is too small"
                    );
                    let leading = target.len() - shape.len();
                    let mut strides = vec![DimExpr::Constant(0); target.len()];
                    for (axis, dim) in shape.iter().enumerate() {
                        if *dim == DimExpr::Constant(1) {
                            continue;
                        }
                        if dim != &target[leading + axis] {
                            return Ok(blocked(
                                "broadcast-like source axes require the target expression or a constant one",
                            ));
                        }
                        // Tensor::broadcast_as zeroes the stride of every
                        // observed singleton, even when its target is also one.
                        if source.observed.shape[axis] == 1 {
                            equal(guards, dim.clone(), DimExpr::Constant(1), "broadcast singleton stride");
                        } else {
                            not_equal(guards, dim.clone(), DimExpr::Constant(1), "broadcast retained stride");
                            strides[leading + axis] = source.strides[axis].clone();
                        }
                    }
                    return Ok(ShapeValue {
                        shape: target,
                        strides,
                        ..alias(observed, source)
                    });
                }
                _ => unreachable!("non-view rules are handled above"),
            }
            require_contiguous(guards);
            contiguous_output(observed, shape, source.offset.clone(), symbols, guards)
        }
    }
}
