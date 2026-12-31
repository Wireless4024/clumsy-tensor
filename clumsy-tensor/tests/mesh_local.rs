//! One model function on whole tensors and on uneven, non-adjacent units.

use std::convert::Infallible;
use std::rc::Rc;
use std::sync::Arc;

use clumsy_compute::ops::{
    Operation,
    OperationConfig,
};
use clumsy_tensor::mesh::{
    Cause,
    Declared,
    GradientPlacement,
    InputBinding,
    LocalDeclaration,
    LocalExchange,
    LocalOperation,
    LogicalTensor,
    MeshAxis,
    MeshCoord,
    MeshLayout,
    MeshShape,
    MeshValue,
    OpClass,
    PieceMap,
    PieceSet,
    Refusal,
    RegionOutput,
    Rule,
    Spread,
    UnitAxis,
    UnitFamily,
    UnitOutput,
    ValueLabel,
    compose,
    dry_run,
    follow,
    local,
};
use clumsy_tensor::operation::shape::cat;
use clumsy_tensor::{
    DType,
    Device,
    Error,
    Result,
    StorageFormat,
    Tensor,
};
use futures_util::future::try_join_all;
use serde::{
    Deserialize,
    Serialize,
};

use MeshAxis::{
    Replica,
    Slice,
    Stage,
};

const F64: StorageFormat = StorageFormat::Dense(DType::F64);
const SHAPES: [&[usize]; 4] = [&[3, 3], &[9], &[3, 1], &[1]];

fn axis(tensor_axis: usize, sections: &[usize]) -> UnitAxis {
    UnitAxis {
        tensor_axis,
        sections: sections.into(),
    }
}

#[derive(Clone, Copy, Serialize, Deserialize, PartialEq)]
enum Mode {
    Keep,
    SumHeads,
    SumHeadsFp4,
    SumBoth,
    Double,
    WrongShape,
    Detached,
}

struct Mixer<const V: u32, const SAMPLES: bool>(Mode);
type Mix = Mixer<1, true>;

impl<const V: u32, const SAMPLES: bool> Operation for Mixer<V, SAMPLES> {
    const KEY: &'static str = "fixture.mix";
    const VERSION: u32 = V;
    const INPUTS: &'static [&'static str] = &["x", "packed", "offset", "gain"];
}

impl<const V: u32, const SAMPLES: bool> OperationConfig for Mixer<V, SAMPLES> {
    type Config = Mode;
    type Error = Infallible;
    fn config(&self) -> Mode {
        self.0
    }
    fn from_config(mode: Mode) -> Result<Self, Infallible> {
        Ok(Self(mode))
    }
}

impl<const V: u32, const SAMPLES: bool> LocalOperation for Mixer<V, SAMPLES> {
    fn declare(&self, inputs: &[LogicalTensor]) -> Result<LocalDeclaration> {
        for (input, shape) in inputs.iter().zip(SHAPES) {
            anyhow::ensure!(&*input.dims == shape && input.format == F64, "wrong mixer input");
        }
        let mut dims = inputs[0].dims.clone();
        let mut result = |i, sum| {
            if sum {
                dims[i] = 1;
                UnitOutput::Sum
            } else {
                UnitOutput::Keep(axis(i, &[1]))
            }
        };
        let mut families = vec![UnitFamily {
            count: 3,
            inputs: [Some(axis(1, &[1])), Some(axis(0, &[2, 1])), None, None].into(),
            output: result(1, matches!(self.0, Mode::SumHeads | Mode::SumHeadsFp4 | Mode::SumBoth)),
        }];
        if SAMPLES {
            families.push(UnitFamily {
                count: 3,
                inputs: [Some(axis(0, &[1])), None, Some(axis(0, &[1])), None].into(),
                output: result(0, self.0 == Mode::SumBoth),
            });
        }
        let format = if self.0 == Mode::SumHeadsFp4 {
            StorageFormat::Dense(DType::F4E2M1FN)
        } else {
            F64
        };
        Ok(LocalDeclaration {
            output: LogicalTensor { dims, format },
            families: families.into(),
        })
    }

    async fn forward(self, inputs: &[Tensor], units: &[PieceSet]) -> Result<Tensor> {
        let [x, packed, offset, gain] = inputs else {
            unreachable!()
        };
        let heads = units[0].len();
        let pairs = packed.narrow(0, 0, 2 * heads)?.reshape(&[heads, 2])?;
        let weights = pairs
            .sum(1, false)
            .await?
            .add(&packed.narrow(0, 2 * heads, heads)?)
            .await?;
        let mixed = x.add(offset).await?.mul(&weights).await?.mul(gain).await?;
        match self.0 {
            Mode::Keep => Ok(mixed),
            Mode::SumHeads => mixed.sum(1, true).await,
            Mode::SumHeadsFp4 => mixed.sum(1, true).await?.to_dtype(DType::F4E2M1FN).await,
            Mode::SumBoth => mixed.sum(.., true).await,
            Mode::Double => mixed.add(&mixed).await,
            Mode::WrongShape => mixed.sum(0, false).await,
            Mode::Detached => Ok(mixed.detach()),
        }
    }
}

async fn model(op: &impl LocalOperation, [x, packed, offset, gain]: [MeshValue; 4]) -> Result<[RegionOutput; 1]> {
    Ok([local(op, &[&x, &packed, &offset, &gain]).await?.into()])
}

fn inputs(mesh: MeshShape) -> Result<[Declared; 4]> {
    let heads = PieceMap::new(3, 1, &[1, 2], &[0, 1, 0], 2)?;
    let samples = PieceMap::new(3, 1, &[1], &[1, 0], 2)?;
    let mut inputs = SHAPES.map(|dims| {
        Declared::new(
            ValueLabel {
                layout: MeshLayout::at(mesh, MeshCoord::ORIGIN).unwrap(),
                dims: dims.into(),
                format: F64,
            },
            true,
        )
    });
    for (i, input) in inputs.iter_mut().enumerate() {
        let mut layout = input.label.layout.clone();
        if mesh.extent(Slice) > 1 {
            layout = layout.across(
                Slice,
                match i {
                    0 => axis(1, &[1]).shard(&heads)?,
                    1 => axis(0, &[2, 1]).shard(&heads)?,
                    _ => Spread::Replica,
                },
            )?;
        }
        if mesh.extent(Replica) > 1 {
            layout = layout.across(
                Replica,
                match i {
                    0 | 2 => axis(0, &[1]).shard(&samples)?,
                    _ => Spread::Replica,
                },
            )?;
        }
        // With two stages, x pins the computation to stage zero. Other stages
        // have no local tape but still participate in the backward route.
        if mesh.extent(Stage) > 1 && i != 0 {
            layout = layout.across(Stage, Spread::Replica)?;
        }
        input.label.layout = layout;
    }
    Ok(inputs)
}

fn ramp(dims: &[usize]) -> Tensor {
    let values: Vec<f64> = (1..=dims.iter().product::<usize>()).map(|n| n as f64).collect();
    Tensor::from_slice(&values, dims).unwrap()
}

async fn held(whole: &Tensor, label: &ValueLabel, coord: MeshCoord) -> Result<Option<Tensor>> {
    if !label.layout.holds(coord) {
        return Ok(None);
    }
    let mut tensor = whole.clone();
    for axis in MeshAxis::ALL {
        if let Some(Spread::Shard { tensor_axis, pieces }) = label.layout.spread(axis) {
            let parts = pieces
                .held_by(coord.index(axis))
                .ranges()
                .map(|(global, _)| tensor.narrow(*tensor_axis, global.start, global.len()))
                .collect::<Result<Vec<_>>>()?;
            tensor = cat(&parts[..], *tensor_axis).await?;
        }
    }
    Ok(Some(tensor))
}

#[clumsy_compute_macros::test]
async fn same_forward_and_all_four_cotangents_on_whole_and_split_units() -> Result<()> {
    let whole = SHAPES.map(ramp);
    for mode in [Mode::Keep, Mode::SumHeads, Mode::SumBoth] {
        let op = Mixer::<1, true>(mode);
        let region = async |inputs| model(&op, inputs).await;
        let reference = Rc::new(dry_run(MeshShape::ONE, inputs(MeshShape::ONE)?, region).await?);
        assert!(reference.entries().is_empty());
        let run = follow(
            &reference,
            MeshCoord::ORIGIN,
            0,
            &Device::Cpu,
            Rc::new(LocalExchange::new()),
            whole.clone().map(Some),
            region,
        )
        .await?;
        let output = run.outputs()[0].clone().unwrap();
        let seed = ramp(&output.shape());
        let gradients = run.backward([Some(seed.clone())]).await?.map(Option::unwrap);
        for gradient in &gradients {
            assert!(gradient.as_slice::<f64>()?.iter().all(|&g| g > 0.));
        }

        for mesh in [MeshShape::new(1, 1, 2)?, MeshShape::new(2, 2, 2)?] {
            let plan = Rc::new(dry_run(mesh, inputs(mesh)?, region).await?);
            let sums = usize::from(mode != Mode::Keep) + usize::from(mode == Mode::SumBoth && mesh.extent(Replica) > 1);
            assert_eq!(plan.forward_entries().len(), sums);
            let result = &plan.value(plan.outputs()[0]).unwrap().label;
            assert_eq!(&*result.dims, output.shape());
            assert!(result.layout.partial_kind().is_none());
            let exchange = Rc::new(LocalExchange::new());
            let check = async |coord| {
                let mut parts = [const { None }; 4];
                for (i, part) in parts.iter_mut().enumerate() {
                    *part = held(&whole[i], &plan.values()[i].label, coord).await?;
                }
                let run = follow(&plan, coord, 0, &Device::Cpu, exchange.clone(), parts, region).await?;
                let values = |part: &Option<Tensor>| part.as_ref().map(|t| t.as_slice::<f64>().unwrap().to_vec());
                assert_eq!(
                    values(&run.outputs()[0]),
                    values(&held(&output, result, coord).await?),
                    "output at {coord}"
                );
                let got = run.backward([held(&seed, result, coord).await?]).await?;
                for (i, gradient) in gradients.iter().enumerate() {
                    let expected = held(gradient, &plan.values()[i].label, coord).await?;
                    assert_eq!(values(&got[i]), values(&expected), "{} at {coord}", Mix::INPUTS[i]);
                }
                Ok::<_, Error>(())
            };
            try_join_all(mesh.coords().map(check)).await?;
            assert_eq!(exchange.pending(), 0);
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn an_unseeded_replica_still_supplies_a_local_weight_and_receives_its_gradient() -> Result<()> {
    let mesh = MeshShape::new(2, 1, 1)?;
    let mut row = inputs(mesh)?;
    let packed = &mut row[1];
    let compute = packed.label.layout.clone();
    packed.label.layout = compute.clone().across(
        Replica,
        Spread::Shard {
            tensor_axis: 0,
            pieces: PieceMap::from_shares(9, &[1, 1])?.into(),
        },
    )?;
    packed.binding = Some(InputBinding {
        name: "packed".into(),
        compute,
        gradient: GradientPlacement::Via(packed.label.layout.clone()),
    });
    let region = async |ports| model(&Mixer::<1, true>(Mode::Keep), ports).await;
    let plan = Rc::new(dry_run(mesh, row, region).await?);
    let exchange = Rc::new(LocalExchange::new());
    let check = async |coord: MeshCoord| {
        let mut parts = [const { None }; 4];
        for (i, part) in parts.iter_mut().enumerate() {
            *part = held(&ramp(SHAPES[i]), &plan.values()[i].label, coord).await?;
        }
        let run = follow(&plan, coord, 0, &Device::Cpu, exchange.clone(), parts, region).await?;
        // Only sample zero, on replica 1. Its x + offset is [2, 3, 4]. Each
        // head uses a pair and a singleton in separate packed sections.
        let seed = (coord.index(Replica) == 1)
            .then(|| Tensor::from_slice(&[1f64; 3], &[1, 3]))
            .transpose()?;
        let [_, gradient, _, _] = run.backward([seed]).await?;
        let expected = Tensor::from_slice(&[2f64, 2., 3., 3., 4., 4., 2., 3., 4.], &[9])?;
        let part = held(&expected, &plan.values()[1].label, coord).await?.unwrap();
        assert_eq!(gradient.unwrap().as_slice::<f64>()?, part.as_slice::<f64>()?);
        Ok::<_, Error>(())
    };
    try_join_all(mesh.coords().map(check)).await?;
    assert_eq!(exchange.pending(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn kept_units_still_line_up_with_the_residual() -> Result<()> {
    let mesh = MeshShape::new(1, 1, 2)?;
    let mut inputs = inputs(mesh)?;
    let heads = PieceMap::new(3, 1, &[1, 2], &[0, 0, 1], 2)?;
    let x = &mut inputs[0].label.layout;
    *x = x.clone().across(Slice, axis(1, &[1]).shard(&heads)?)?;
    // The packed rows put the same heads on each slice. Only the second
    // section marks the boundary between the two heads on slice zero.
    let packed = &mut inputs[1].label.layout;
    let packed_pieces = Arc::new(PieceMap::new(9, 1, &[4, 6, 7, 8], &[0, 1, 0, 0, 1], 2)?);
    *packed = packed.clone().across(
        Slice,
        Spread::Shard {
            tensor_axis: 0,
            pieces: packed_pieces.clone(),
        },
    )?;
    let plan = dry_run(mesh, inputs, async |[x, packed, offset, gain]: [MeshValue; 4]| {
        let projected = local(&Mixer::<1, true>(Mode::Keep), &[&x, &packed, &offset, &gain]).await?;
        Ok([RegionOutput::from(projected.add(&x).await?)])
    })
    .await?;
    assert_eq!(plan.values()[plan.inputs()].label, plan.values()[0].label);

    // Keeping heads in packed form preserves both sections. A new width
    // instead projects the first carrier's cut, including the adjacent heads.
    let labels: Vec<_> = plan.values()[..plan.inputs()].iter().map(|v| &v.label).collect();
    let OpClass::Local(step) = &plan.steps()[0].class else {
        unreachable!()
    };
    for (widths, pieces) in [
        (&[2, 1][..], packed_pieces),
        (&[2][..], Arc::new(PieceMap::new(6, 1, &[2, 4], &[0, 0, 1], 2)?)),
    ] {
        let mut projection = step.clone();
        projection.declaration.families[0].output = UnitOutput::Keep(axis(1, widths));
        projection.declaration.output.dims[1] = pieces.extent();
        let label = compose(&OpClass::Local(projection), &labels)?;
        assert_eq!(
            label.layout.spread(Slice),
            Some(&Spread::Shard { tensor_axis: 1, pieces })
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_cut_sum_requires_addition_in_the_output_format() -> Result<()> {
    let op = Mixer::<1, true>(Mode::SumHeadsFp4);
    let region = async |inputs| model(&op, inputs).await;
    let one = Rc::new(dry_run(MeshShape::ONE, inputs(MeshShape::ONE)?, region).await?);
    let run = follow(
        &one,
        MeshCoord::ORIGIN,
        0,
        &Device::Cpu,
        Rc::new(LocalExchange::new()),
        SHAPES.map(|dims| Some(ramp(dims))),
        region,
    )
    .await?;
    assert_eq!(run.outputs()[0].as_ref().unwrap().dtype(), DType::F4E2M1FN);

    let mesh = MeshShape::new(1, 1, 2)?;
    let err = dry_run(mesh, inputs(mesh)?, region).await.unwrap_err();
    let refused = err.downcast_ref::<Refusal>().unwrap();
    assert_eq!(refused.at.unwrap().op.key, "clumsy.mesh.all_reduce");
    assert_eq!(refused.cause, Cause::Format { operand: 0 });
    Ok(())
}

#[clumsy_compute_macros::test]
async fn dry_run_refuses_split_misplaced_missing_and_undeclared_units() -> Result<()> {
    let mesh = MeshShape::new(1, 1, 2)?;
    let op = Mixer::<1, true>(Mode::Keep);
    let region = async |inputs| model(&op, inputs).await;
    let shard = |extent, cuts: &[usize], holders: &[u32]| Spread::Shard {
        tensor_axis: 0,
        pieces: Arc::new(PieceMap::new(extent, 1, cuts, holders, 2).unwrap()),
    };
    for (index, spread, expected) in [
        (1, shard(9, &[1], &[0, 1]), Rule::UnsupportedCut),
        (1, shard(9, &[2, 4, 6, 7, 8], &[0, 1, 0, 1, 0, 1]), Rule::UnsupportedCut),
        (
            1,
            shard(9, &[2, 4, 6, 7, 8], &[1, 0, 1, 1, 0, 1]),
            Rule::SpreadsDisagree,
        ),
        (1, Spread::Replica, Rule::SpreadsDisagree),
        (2, shard(3, &[1], &[0, 1]), Rule::SpreadsDisagree),
    ] {
        let mut inputs = inputs(mesh)?;
        let layout = &mut inputs[index].label.layout;
        *layout = layout.clone().across(Slice, spread)?;
        let err = dry_run(mesh, inputs, region).await.unwrap_err();
        let refused = err.downcast_ref::<Refusal>().unwrap();
        assert_eq!(refused.at.unwrap().op.key, Mix::KEY);
        assert!(
            matches!(refused.cause, Cause::Illegal { rule, operand, .. } if rule == expected && operand == index),
            "{err}"
        );
    }
    let missing = dry_run(mesh, inputs(mesh)?, async |[x, packed, offset, _]: [MeshValue; 4]| {
        Ok([RegionOutput::from(local(&op, &[&x, &packed, &offset]).await?)])
    })
    .await
    .unwrap_err();
    assert_eq!(
        missing.downcast_ref::<Refusal>().unwrap().cause,
        Cause::Operands { expected: 4 }
    );

    let samples = MeshShape::new(2, 1, 1)?;
    let undeclared = dry_run(samples, inputs(samples)?, async |inputs| {
        model(&Mixer::<1, false>(Mode::Keep), inputs).await
    })
    .await
    .unwrap_err();
    assert!(matches!(
        undeclared.downcast_ref::<Refusal>().unwrap().cause,
        Cause::Illegal {
            rule: Rule::UnsupportedCut,
            operand: 0,
            axis: Replica,
            ..
        }
    ));

    let plan = dry_run(mesh, inputs(mesh)?, region).await?;
    let mut class = plan.steps()[0].class.clone();
    let OpClass::Local(step) = &mut class else {
        unreachable!()
    };
    step.declaration.families[0].count = usize::MAX;
    let labels: Vec<_> = plan.values()[..4].iter().map(|v| &v.label).collect();
    assert!(matches!(compose(&class, &labels).unwrap_err().cause, Cause::Local(_)));
    Ok(())
}

#[clumsy_compute_macros::test]
async fn agreement_binds_version_config_and_declaration_even_when_labels_match() -> Result<()> {
    let mesh = MeshShape::ONE;
    let row = async |op: Mix| dry_run(mesh, inputs(mesh)?, async |inputs| model(&op, inputs).await).await;
    let plan = Rc::new(row(Mixer(Mode::Keep)).await?);
    let version = Mixer::<2, true>(Mode::Keep);
    let declaration = Mixer::<1, false>(Mode::Keep);
    for other in [
        row(Mixer(Mode::Double)).await?,
        dry_run(mesh, inputs(mesh)?, async |inputs| model(&version, inputs).await).await?,
        dry_run(mesh, inputs(mesh)?, async |inputs| model(&declaration, inputs).await).await?,
    ] {
        assert_eq!(plan.values(), other.values());
        assert_ne!(plan.digest(), other.digest());
    }
    let check = async |mode, cause| {
        let op = Mixer::<1, true>(mode);
        let plan = if mode == Mode::Double {
            plan.clone()
        } else {
            Rc::new(row(op).await?)
        };
        let err = follow(
            &plan,
            MeshCoord::ORIGIN,
            0,
            &Device::Cpu,
            Rc::new(LocalExchange::new()),
            SHAPES.map(|dims| Some(ramp(dims))),
            async |inputs| model(&Mixer::<1, true>(mode), inputs).await,
        )
        .await
        .unwrap_err();
        assert_eq!(err.downcast_ref::<Refusal>().unwrap().cause, cause);
        Ok::<_, Error>(())
    };
    check(Mode::Double, Cause::Strayed).await?;
    check(Mode::WrongShape, Cause::Tape).await?;
    check(Mode::Detached, Cause::Tape).await?;
    Ok(())
}
