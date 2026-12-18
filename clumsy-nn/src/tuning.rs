//! Model construction scopes and explicit input-axis workload planning.
//!
//! Profiles collect the families actually reached by ordinary forward execution.
//! An axis sweep separately uses the native capture trace to establish which
//! coordinates vary. Neither mechanism replays the trace or walks it in dispatch.
use crate::{
    Result,
    Tensor,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_tensor::capture::{
    Boundary,
    ShapeRule,
    Trace,
    shapes::{
        DimExpr,
        InputAxis,
        ShapeAnalysis,
        ShapeBlocker,
        ShapeProvenance,
        SpecializedShapes,
    },
};
use core::{
    future::Future,
    ops::RangeInclusive,
};
use std::collections::BTreeSet;

pub use clumsy_tensor::tuning::{
    ModelProfile,
    ModelProfileReport,
    ModelProfileStats,
    ModelTuning,
    PackedRowBinding,
    ProfileContext,
    ProfileSite,
    WorkloadLimits,
    WorkloadPartition,
    WorkloadProfile,
    WorkloadStep,
    with_default_workload,
    with_workload_step,
};

clumsy_runtime::task_local! { static CONSTRUCTION_PROFILE: ProfileContext; }

/// Attach an optional profile to builders created while this construction future
/// is polled. Derived builders and constructed modules retain their own handles
/// after the scope ends. Explicit `VarBuilder::with_tuning_profile` overrides it.
///
/// Construction is independent of execution effort: loading under tuning bypass
/// still retains an explicitly requested profile for later forwards. Separately
/// scheduled worker tasks need their own construction scope.
pub async fn with_tuning_profile<F: Future>(profile: &ModelProfile, build: impl FnOnce() -> F) -> F::Output {
    CONSTRUCTION_PROFILE
        .scope(profile.context(), async { build().await })
        .await
}

pub(crate) fn construction_context() -> Option<ProfileContext> {
    CONSTRUCTION_PROFILE.try_with(Clone::clone)
}

/// Proven dependencies of one operation port on the selected input symbol.
/// Axes retain their original rank and order; a leading batch is never folded
/// into the matrix row coordinate. Strides and offsets are measured in elements.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AxisDependency {
    pub port: usize,
    pub value: usize,
    pub dimensions: Vec<usize>,
    pub strides: Vec<usize>,
    pub offset: bool,
}

/// A value whose observed metadata cannot establish its axis relationship.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BlockedAxisValue {
    pub value: usize,
    pub blocked_by: ShapeBlocker,
    pub reason: String,
}

/// Axis facts for one node in the original native trace. Operation names are
/// diagnostic labels; typed shape rules and expressions determine dependence.
/// Blocked values remain separate from proven fixed or varying coordinates.
#[derive(Clone, Debug)]
pub struct OperationAxes {
    pub node: usize,
    pub operation: String,
    pub rule: ShapeRule,
    /// Retained construction identity, independent of this trace's node order.
    pub site: Option<ProfileSite>,
    pub input_values: Vec<usize>,
    pub output_values: Vec<usize>,
    pub inputs: Vec<AxisDependency>,
    pub shape_inputs: Vec<AxisDependency>,
    pub outputs: Vec<AxisDependency>,
    pub blocked: Vec<BlockedAxisValue>,
}
impl OperationAxes {
    /// Includes consumed dimensions that disappear from the output, as well as
    /// dependencies carried only through layout metadata or shape references.
    pub fn is_affected(&self) -> bool {
        !self.inputs.is_empty() || !self.shape_inputs.is_empty() || !self.outputs.is_empty()
    }

    /// An empty affected set proves fixed metadata only when this is true.
    pub fn is_proven(&self) -> bool {
        self.blocked.is_empty()
    }
}

/// A checked one-symbol sweep over an existing observed execution path.
/// Other declared input symbols retain their captured extents. Use separate
/// sweeps or captures for distinct batch/context coordinates or host branches.
/// Each requested point checks the original native shape and layout guards.
///
/// The caller supplies real workload values using the specialized input shapes;
/// this planner retains metadata only and does not allocate tensors, benchmark
/// kernels, freeze weight contents, or change an executable graph recipe.
#[derive(Clone, Debug)]
pub struct AxisSweep {
    symbol: String,
    domain: RangeInclusive<usize>,
    anchors: Vec<usize>,
    inputs: Vec<Boundary>,
    analysis: ShapeAnalysis,
    operations: Vec<OperationAxes>,
}
impl AxisSweep {
    /// Declare input-axis identity, select one varying symbol, and validate every
    /// anchor before numerical warmup. Anchor order is retained. Domain membership
    /// alone does not prove a point: `specialize` still checks its native guards.
    pub fn new(
        trace: &Trace,
        declarations: &[InputAxis],
        symbol: impl Into<String>,
        domain: RangeInclusive<usize>,
        anchors: Vec<usize>,
    ) -> Result<Self> {
        let symbol = symbol.into();
        ensure!(
            !domain.is_empty() && *domain.start() > 0,
            "axis sweep needs a positive, nonempty domain"
        );
        ensure!(!anchors.is_empty(), "axis sweep needs at least one anchor");
        let analysis = trace.infer_shapes(declarations)?;
        ensure!(
            analysis.symbols().any(|(name, _)| name == symbol),
            "axis sweep symbol {symbol:?} has no declared input axis"
        );
        let mut unique = BTreeSet::new();
        for &extent in &anchors {
            ensure!(unique.insert(extent), "duplicate axis sweep anchor {extent}");
            ensure!(
                domain.contains(&extent),
                "axis sweep anchor {extent} is outside {domain:?}"
            );
            analysis
                .specialize(&[(&symbol, extent)])
                .with_context(|| format!("axis sweep anchor {symbol}={extent}"))?;
        }
        let operations = trace
            .nodes
            .iter()
            .enumerate()
            .map(|(node, operation)| {
                let mut blocked = Vec::new();
                for &value in operation
                    .inputs
                    .iter()
                    .chain(&operation.shape_inputs)
                    .chain(&operation.outputs)
                {
                    if let ShapeProvenance::ObservedOnly { blocked_by, reason } = &analysis.value(value)?.provenance
                        && !blocked.iter().any(|entry: &BlockedAxisValue| entry.value == value)
                    {
                        blocked.push(BlockedAxisValue {
                            value,
                            blocked_by: *blocked_by,
                            reason: reason.clone(),
                        });
                    }
                }
                Ok(OperationAxes {
                    node,
                    operation: operation.operation.kind.clone(),
                    rule: operation.operation.shape.clone(),
                    site: operation.profile_site,
                    input_values: operation.inputs.clone(),
                    output_values: operation.outputs.clone(),
                    inputs: dependencies(&analysis, &operation.inputs, &symbol)?,
                    shape_inputs: dependencies(&analysis, &operation.shape_inputs, &symbol)?,
                    outputs: dependencies(&analysis, &operation.outputs, &symbol)?,
                    blocked,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            symbol,
            domain,
            anchors,
            inputs: trace.inputs.clone(),
            analysis,
            operations,
        })
    }

    pub fn symbol(&self) -> &str {
        &self.symbol
    }
    pub fn domain(&self) -> &RangeInclusive<usize> {
        &self.domain
    }
    pub fn anchors(&self) -> &[usize] {
        &self.anchors
    }
    /// Input names and value IDs in the original trace.
    pub fn inputs(&self) -> &[Boundary] {
        &self.inputs
    }
    pub fn analysis(&self) -> &ShapeAnalysis {
        &self.analysis
    }
    /// Every original node, including fixed and explicitly blocked operations.
    pub fn operations(&self) -> &[OperationAxes] {
        &self.operations
    }

    /// Evaluate one permitted point without executing a forward. Blocked values
    /// retain their diagnostics through `SpecializedShapes::value`.
    pub fn specialize(&self, extent: usize) -> Result<SpecializedShapes> {
        ensure!(
            self.domain.contains(&extent),
            "axis sweep extent {extent} is outside {:?}",
            self.domain
        );
        self.analysis.specialize(&[(&self.symbol, extent)])
    }

    /// Bind proven matrix-row relationships to retained construction sites.
    /// Workload observations use the declared root coordinate. A prefill at
    /// 100 tokens therefore consults that prefill workload's token anchors even
    /// when an operation has `M = 2 * tokens`. Fixed input geometry and other
    /// declared symbols join the caller's phase/context partition once here.
    ///
    /// Only a structurally proven, unbatched `M = scale * root` relation enrolls
    /// sparse packed rows. Other operations retain ordinary family selection and
    /// explicit coverage. No relation is inferred from equal observed numbers.
    pub fn bind(&self, profile: &ModelProfile, mut partition: WorkloadPartition) -> Result<BoundAxisSweep> {
        for (name, extent) in self.analysis.symbols().filter(|(name, _)| *name != self.symbol) {
            partition
                .context
                .push((format!("clumsy.fixed:{name}"), extent.to_string()));
        }
        for (index, input) in self.inputs.iter().enumerate() {
            let metadata = self.analysis.value(input.value)?;
            ensure!(
                metadata.provenance == ShapeProvenance::Symbolic,
                "axis sweep input {:?} lacks a proven layout",
                input.name
            );
            partition.context.push((
                format!("clumsy.input:{index}"),
                format!(
                    "{}: {:?}; shape={:?}; strides={:?}; offset={:?}",
                    input.name, metadata.observed.dtype, metadata.shape, metadata.strides, metadata.offset,
                ),
            ));
        }
        let mut rows = Vec::new();
        for operation in &self.operations {
            if !operation.is_proven() || !matches!(operation.rule, ShapeRule::Matmul) {
                continue;
            }
            let Some(site) = operation.site else {
                continue;
            };
            // A matmul's varying row coordinate must be the first dimension of
            // an actual rank-two input, not a leading batch that happens to have
            // the same captured extent. Dependencies retain original value IDs.
            let [lhs, rhs, ..] = operation.input_values.as_slice() else {
                continue;
            };
            let [output] = operation.output_values.as_slice() else {
                continue;
            };
            let shape = &self.analysis.value(*lhs)?.shape;
            if shape.len() != 2
                || self.analysis.value(*rhs)?.shape.len() != 2
                || self.analysis.value(*output)?.shape.len() != 2
            {
                continue;
            }
            let (scale, degree) = root_product(&shape[0], &self.symbol, &self.analysis)?;
            if degree == 1 && scale > 0 {
                rows.push(PackedRowBinding { site, scale });
            }
        }
        let domain = u64::try_from(*self.domain.start())?..=u64::try_from(*self.domain.end())?;
        let workload = profile.workload(self.symbol.clone(), domain, partition, &rows)?;
        Ok(BoundAxisSweep {
            sweep: self.clone(),
            workload,
            rows,
        })
    }
}

/// A retained workload and its native input contract. `scope_at` checks each
/// requested point once at the outer forward boundary, then ordinary numerical
/// dispatch uses the retained workload/site handles. Trace node order is unused.
#[derive(Clone, Debug)]
pub struct BoundAxisSweep {
    sweep: AxisSweep,
    workload: WorkloadProfile,
    rows: Vec<PackedRowBinding>,
}
impl BoundAxisSweep {
    pub fn sweep(&self) -> &AxisSweep {
        &self.sweep
    }
    pub fn workload(&self) -> &WorkloadProfile {
        &self.workload
    }
    pub fn row_bindings(&self) -> &[PackedRowBinding] {
        &self.rows
    }

    /// Inputs follow the original trace's boundary order. Their current storage
    /// addresses and contents are unrestricted; dtype, shape, strides and offset
    /// must match this checked specialization. Native preparation still checks
    /// the current operation arguments, resources and family compatibility.
    /// Explicit tuning bypass executes the ordinary forward immediately, without
    /// profile metadata validation or bookkeeping.
    pub async fn scope_at<T, F: Future<Output = Result<T>>>(
        &self,
        extent: usize,
        inputs: &[Tensor],
        forward: impl FnOnce() -> F,
    ) -> Result<T> {
        if matches!(
            clumsy_tensor::tuning::requested_policy(),
            clumsy_tensor::TuningPolicy::Bypass
        ) {
            // The lower bypass branch skips point construction and validation,
            // but still suspends a stale enclosing workload coordinate.
            return self.workload.scope_at(extent as u64, forward).await;
        }
        let point = self.sweep.specialize(extent)?;
        ensure!(
            inputs.len() == self.sweep.inputs.len(),
            "axis sweep input count mismatch"
        );
        for (boundary, actual) in self.sweep.inputs.iter().zip(inputs) {
            let expected = point.value(boundary.value)?;
            ensure!(
                actual.dtype() == expected.dtype
                    && actual.layout().dims().eq(expected.shape.iter().copied())
                    && actual.layout().strides().eq(expected.strides.iter().copied())
                    && actual.start_offset() == expected.offset,
                "axis sweep input {:?} differs from {}={extent} specialization",
                boundary.name,
                self.sweep.symbol
            );
        }
        self.workload.scope_at(u64::try_from(extent)?, forward).await
    }
}

fn root_product(expression: &DimExpr, symbol: &str, analysis: &ShapeAnalysis) -> Result<(u64, usize)> {
    match expression {
        DimExpr::Constant(value) => Ok((u64::try_from(*value)?, 0)),
        DimExpr::Symbol(name) if name == symbol => Ok((1, 1)),
        DimExpr::Symbol(name) => {
            let extent = analysis
                .symbols()
                .find_map(|(candidate, extent)| (candidate == name).then_some(extent))
                .with_context(|| format!("undeclared shape symbol {name:?}"))?;
            Ok((u64::try_from(extent)?, 0))
        }
        DimExpr::Product(factors) => {
            let mut scale = 1u64;
            let mut degree = 0usize;
            for factor in factors {
                let (next_scale, next_degree) = root_product(factor, symbol, analysis)?;
                scale = scale.checked_mul(next_scale).context("axis row scale overflow")?;
                degree = degree.checked_add(next_degree).context("axis row degree overflow")?;
            }
            Ok((scale, degree))
        }
    }
}

fn dependencies(analysis: &ShapeAnalysis, values: &[usize], symbol: &str) -> Result<Vec<AxisDependency>> {
    let mut result = Vec::new();
    for (port, &value) in values.iter().enumerate() {
        let metadata = analysis.value(value)?;
        if metadata.provenance != ShapeProvenance::Symbolic {
            continue;
        }
        let dimensions: Vec<_> = metadata
            .shape
            .iter()
            .enumerate()
            .filter_map(|(axis, expression)| expression.depends_on(symbol).then_some(axis))
            .collect();
        let strides: Vec<_> = metadata
            .strides
            .iter()
            .enumerate()
            .filter_map(|(axis, expression)| expression.depends_on(symbol).then_some(axis))
            .collect();
        let offset = metadata.offset.depends_on(symbol);
        if !dimensions.is_empty() || !strides.is_empty() || offset {
            result.push(AxisDependency {
                port,
                value,
                dimensions,
                strides,
                offset,
            });
        }
    }
    Ok(result)
}
