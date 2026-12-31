//! A local operation owns the arithmetic between exchanges. The mesh owns the
//! correspondence between its logical units and the pieces at each coordinate.

use std::sync::Arc;

use clumsy_compute::ops::OperationConfig;

use super::canon::{
    Canon,
    Sink,
};
use super::rules::{
    Slot,
    before,
    illegal,
    slot,
};
use super::{
    Cause,
    MeshAxis,
    MeshCoord,
    MeshLayout,
    PieceMap,
    PieceSet,
    ReduceKind,
    Rule,
    Spread,
    TransitionKind,
    ValueLabel,
};
use crate::{
    Result,
    StorageFormat,
    Tensor,
};

/// One operation over explicit tensor ports, with no placement decisions in its model code.
/// [`local`](fn@super::local) reconstructs the operation from its agreed configuration. Put
/// every numerical setting there, never a tensor, device or source of per-coordinate state.
/// The configuration must round-trip through JSON; use bits for exact floating-point settings.
pub trait LocalOperation: OperationConfig<Config: PartialEq> + Sized {
    /// Keep only the declared ports and recompute the operation for its VJP.
    /// A borrowed replica shard always requires replay: the gathered weight
    /// lives for one local operation, never until backward. Keep `forward`
    /// repeatable and free of nested checkpoints in either case.
    const CHECKPOINT: bool = false;

    /// Validate the logical inputs in `Operation::INPUTS` order, without running any math.
    /// The result for each unit may depend only on that unit of each carrying input and
    /// the shared inputs. Check that promise against one owner, including every gradient.
    fn declare(&self, inputs: &[LogicalTensor]) -> Result<LocalDeclaration>;

    /// Compute on just the held pieces, with ordinary differentiable tensor operations.
    /// `units` maps local indices to global units in declaration order. For a summed
    /// family return this holder's sum, not a bias or residual shared by all holders.
    /// BF16 results can end in a BF16 cotangent (e.g. an F32-to-BF16 cast).
    /// The mesh accumulates in F32 and returns that seed through the cast
    /// once, after combining contributions.
    async fn forward(self, inputs: &[Tensor], units: &[PieceSet]) -> Result<Tensor>;
}

/// A tensor as seen by the operation, independent of its placement and tracking.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogicalTensor {
    pub dims: Box<[usize]>,
    pub format: StorageFormat,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalDeclaration {
    pub output: LogicalTensor,
    /// Independent families, e.g. samples and groups of heads. Only declared axes may be cut.
    pub families: Box<[UnitFamily]>,
}

/// One family of `count` independent units. A tensor axis can belong to only one family.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitFamily {
    pub count: usize,
    /// One entry per input. `None` means every unit reads the entire operand along this family.
    pub inputs: Box<[Option<UnitAxis>]>,
    pub output: UnitOutput,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UnitOutput {
    /// Keep units separate on this output axis.
    /// Reuse the pieces of the first carrier with the same section widths.
    /// For new widths, project the first carrier's first section onto each output section.
    Keep(UnitAxis),
    /// Sum the contributions; the mesh adds the holders' results before returning a value.
    /// A sum across multiple coordinates requires Tensor addition in the output dtype.
    Sum,
}

/// An axis in section-major order. With widths `[2, 1]` and three units its elements are
/// `aa bb cc | a b c`: both sections of `a` must go to the same holder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitAxis {
    pub tensor_axis: usize,
    pub sections: Box<[usize]>,
}

impl UnitAxis {
    fn extent(&self, count: usize) -> Option<usize> {
        if count == 0 || self.sections.is_empty() || self.sections.contains(&0) {
            return None;
        }
        self.sections
            .iter()
            .try_fold(0usize, |n, width| n.checked_add(width.checked_mul(count)?))
    }

    /// Project a cut of the units onto this tensor. Holders keep their pieces in global order.
    pub fn shard(&self, units: &PieceMap) -> Result<Spread, Cause> {
        let extent = self
            .extent(units.extent())
            .ok_or_else(|| Cause::Local("invalid unit count or section widths".into()))?;
        let mut cuts = Vec::new();
        let mut holders = Vec::new();
        let mut offset = 0;
        for &width in &self.sections {
            for piece in 0..units.piece_count() {
                let range = units.range(piece).unwrap();
                if offset != 0 {
                    cuts.push(offset);
                }
                holders.push(units.holder(piece).unwrap());
                offset += range.len() * width;
            }
        }
        let pieces = PieceMap::new(extent, 1, &cuts, &holders, units.holder_extent())?;
        Ok(Spread::Shard {
            tensor_axis: self.tensor_axis,
            pieces: Arc::new(pieces),
        })
    }

    // Keep the first section's piece boundaries for projection. Other sections
    // must give each unit to the same holder. No section may cut inside a unit.
    fn units(&self, count: usize, pieces: &PieceMap) -> Option<PieceMap> {
        let mut first = None;
        let mut start = 0;
        for &width in &self.sections {
            let end = start + width * count;
            let mut cuts = Vec::new();
            let mut holders = Vec::new();
            let mut pos = start;
            while pos < end {
                let piece = pieces.piece_of(pos)?;
                let holder = pieces.holder(piece)?;
                if pos != start {
                    cuts.push((pos - start) / width);
                }
                holders.push(holder);
                pos = pieces.range(piece)?.end.min(end);
                if !(pos - start).is_multiple_of(width) {
                    return None;
                }
            }
            let map = PieceMap::new(count, 1, &cuts, &holders, pieces.holder_extent()).ok()?;
            match &first {
                Some(held) if !map.same_holders(held) => return None,
                Some(_) => {}
                None => first = Some(map),
            }
            start = end;
        }
        first
    }
}

/// Plain data in a plan step. The key, version and operand IDs live on [`Step`](super::Step).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalStep {
    pub inputs: &'static [&'static str],
    pub output: &'static str,
    pub config: Box<[u8]>,
    pub declaration: LocalDeclaration,
}

pub(super) struct LocalLayout {
    pub label: ValueLabel,
    pub back: Box<[MeshLayout]>,
    cuts: Box<[Units]>,
}

enum Units {
    Whole(usize),
    Cut(MeshAxis, PieceMap),
}

impl LocalLayout {
    pub(super) fn held(&self, coord: MeshCoord) -> Box<[PieceSet]> {
        self.cuts
            .iter()
            .map(|cut| match cut {
                Units::Cut(axis, pieces) => pieces.held_by(coord.index(*axis)),
                Units::Whole(count) => PieceMap::whole(*count).held_by(0),
            })
            .collect()
    }
}

impl LocalStep {
    pub(super) fn bind<Op: LocalOperation>(op: &Op, operands: &[&ValueLabel]) -> Result<(Self, Op), Cause> {
        let [output] = Op::OUTPUTS else {
            return Err(Cause::Local("a local operation has one output".into()));
        };
        if Op::KEY.is_empty() || Op::INPUTS.is_empty() {
            return Err(Cause::Local("a local operation needs a key and inputs".into()));
        }
        if operands.len() != Op::INPUTS.len() {
            return Err(Cause::Operands {
                expected: Op::INPUTS.len(),
            });
        }
        Self::describe(op, operands, output).map_err(|error| Cause::Local(format!("{error:#}").into()))
    }

    fn describe<Op: LocalOperation>(op: &Op, operands: &[&ValueLabel], output: &'static str) -> Result<(Self, Op)> {
        // Neither the declaration nor the computation sees the caller's instance. A tensor
        // captured in it would be invisible to plan agreement and to the backward ports.
        let original = op.config();
        let mut config = serde_json::to_value(&original)?;
        config.sort_all_objects();
        let bytes = serde_json::to_vec(&config)?;
        let decoded: Op::Config = serde_json::from_slice(&bytes)?;
        anyhow::ensure!(original == decoded, "{} config does not round-trip", Op::KEY);
        let bound = Op::from_config(decoded)?;
        let inputs: Box<[_]> = operands
            .iter()
            .map(|label| LogicalTensor {
                dims: label.dims.clone(),
                format: label.format,
            })
            .collect();
        let declaration = bound.declare(&inputs)?;
        Ok((
            Self {
                inputs: Op::INPUTS,
                output,
                config: bytes.into(),
                declaration,
            },
            bound,
        ))
    }

    fn validate(&self, operands: &[&ValueLabel]) -> Result<(), Cause> {
        let LocalDeclaration { output, families } = &self.declaration;
        if operands.len() != self.inputs.len() || operands.is_empty() {
            return Err(Cause::Operands {
                expected: self.inputs.len(),
            });
        }
        let mesh = operands[0].layout.mesh();
        for (operand, label) in operands.iter().enumerate() {
            if label.layout.mesh() != mesh {
                return Err(Cause::Mesh { operand });
            }
            if !label.local_format() {
                return Err(Cause::Format { operand });
            }
            if label.layout.empty_shard().is_some()
                || !label.layout.shards_fit(&label.dims)
                || label.format.bytes_for_shape(&label.dims).is_err()
            {
                return Err(Cause::Shape { operand });
            }
        }
        if !matches!(output.format, StorageFormat::Dense(_)) || output.format.bytes_for_shape(&output.dims).is_err() {
            return Err(Cause::Local("invalid output shape or format".into()));
        }
        let mut axes = vec![Vec::new(); operands.len() + 1];
        for family in families {
            if family.inputs.len() != operands.len() || family.inputs.iter().all(Option::is_none) {
                return Err(Cause::Local(
                    "each family must name all inputs and have at least one carrier".into(),
                ));
            }
            let mut check = |port: usize, axis: &UnitAxis, dims: &[usize]| {
                let extent = axis
                    .extent(family.count)
                    .ok_or_else(|| Cause::Local("invalid unit count or section widths".into()))?;
                if dims.get(axis.tensor_axis) != Some(&extent) || axes[port].contains(&axis.tensor_axis) {
                    return Err(Cause::Local("unit axis repeated or sections do not cover it".into()));
                }
                axes[port].push(axis.tensor_axis);
                Ok(())
            };
            for (i, input) in family.inputs.iter().enumerate() {
                if let Some(axis) = input {
                    check(i, axis, &operands[i].dims)?;
                }
            }
            if let UnitOutput::Keep(axis) = &family.output {
                check(operands.len(), axis, &output.dims)?;
            }
        }
        Ok(())
    }

    pub(super) fn resolve(&self, operands: &[&ValueLabel]) -> Result<LocalLayout, Cause> {
        self.validate(operands)?;
        let LocalDeclaration { output, families } = &self.declaration;
        let mesh = operands[0].layout.mesh();
        let mut layout = MeshLayout::at(mesh, MeshCoord::ORIGIN)?;
        let mut back: Box<[_]> = operands.iter().map(|label| label.layout.clone()).collect();
        let mut cuts: Box<[_]> = families.iter().map(|family| Units::Whole(family.count)).collect();
        for axis in MeshAxis::ALL {
            let refuse = |i, rule, transition| illegal(rule, i, axis, before(i, transition));
            let mut pin = None;
            let mut cut = None;
            for (i, label) in operands.iter().enumerate() {
                match slot(&label.layout, axis) {
                    Slot::Partial(_) => return Err(refuse(i, Rule::NonlinearOnPartial, TransitionKind::AllReduce)),
                    Slot::At(root) => {
                        if pin.is_some_and(|(_, other)| root != other) || cut.is_some() {
                            return Err(refuse(i, Rule::SubmeshesDiffer, TransitionKind::BroadcastFrom));
                        }
                        pin = Some((i, root));
                    }
                    Slot::Replica => {}
                    Slot::Shard { tensor_axis, pieces } => {
                        let unsupported = || refuse(i, Rule::UnsupportedCut, TransitionKind::AllGather);
                        let (index, units) = families
                            .iter()
                            .enumerate()
                            .find_map(|(index, family)| {
                                let carrier = family.inputs[i].as_ref().filter(|a| a.tensor_axis == tensor_axis)?;
                                Some((index, carrier.units(family.count, pieces)?))
                            })
                            .ok_or_else(unsupported)?;
                        if pin.is_some()
                            || cut
                                .as_ref()
                                .is_some_and(|(other, map)| index != *other || !units.same_holders(map))
                        {
                            return Err(refuse(i, Rule::SpreadsDisagree, TransitionKind::AllGather));
                        }
                        cut.get_or_insert((index, units));
                    }
                }
            }
            if let Some((index, units)) = cut {
                let family = &families[index];
                let mut matching = None;
                for (i, carrier) in family.inputs.iter().enumerate() {
                    let Some(carrier) = carrier else {
                        back[i] = back[i].clone().across(axis, Spread::Partial(ReduceKind::Sum))?;
                        continue;
                    };
                    let Slot::Shard { pieces, .. } = slot(&operands[i].layout, axis) else {
                        return Err(refuse(i, Rule::SpreadsDisagree, TransitionKind::TakeShard));
                    };
                    // Reuse an identically packed carrier, including any boundaries
                    // that differ between sections. A residual needs those exact pieces.
                    if let UnitOutput::Keep(out) = &family.output
                        && out.sections == carrier.sections
                    {
                        matching.get_or_insert(pieces);
                    }
                }
                let spread = match (&family.output, matching) {
                    (UnitOutput::Keep(out), Some(pieces)) => Spread::Shard {
                        tensor_axis: out.tensor_axis,
                        pieces: pieces.clone(),
                    },
                    (UnitOutput::Keep(out), None) => out.shard(&units)?,
                    (UnitOutput::Sum, _) => Spread::Partial(ReduceKind::Sum),
                };
                cuts[index] = Units::Cut(axis, units);
                layout = layout.across(axis, spread)?;
            } else if let Some((i, _)) = pin {
                layout = layout.placed_like(axis, &operands[i].layout)?;
                for operand in &mut back {
                    *operand = operand.clone().placed_like(axis, &layout)?;
                }
            } else {
                layout = layout.placed_like(axis, &operands[0].layout)?;
            }
        }
        let label = ValueLabel {
            layout,
            dims: output.dims.clone(),
            format: output.format,
        };
        Ok(LocalLayout { label, back, cuts })
    }
}

impl Canon for UnitAxis {
    fn canon(&self, out: &mut Sink) {
        let Self { tensor_axis, sections } = self;
        out.size(*tensor_axis);
        out.put(&sections[..]);
    }
}

impl Canon for UnitFamily {
    fn canon(&self, out: &mut Sink) {
        let Self { count, inputs, output } = self;
        out.size(*count);
        out.put(&inputs[..]);
        match output {
            UnitOutput::Keep(axis) => {
                out.u8(0);
                out.put(axis);
            }
            UnitOutput::Sum => out.u8(1),
        }
    }
}

impl Canon for LocalStep {
    fn canon(&self, out: &mut Sink) {
        let Self {
            inputs,
            output,
            config,
            declaration,
        } = self;
        out.size(inputs.len());
        for name in *inputs {
            out.bytes(name.as_bytes());
        }
        out.bytes(output.as_bytes());
        out.bytes(config);
        let LocalDeclaration {
            output: LogicalTensor { dims, format },
            families,
        } = declaration;
        out.put(&dims[..]);
        out.put(format);
        out.put(&families[..]);
    }
}
