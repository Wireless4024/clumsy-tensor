//! Dry runs: a region recorded as a plan row from labels alone.

use std::sync::Arc;

use clumsy_tensor::mesh::{
    Cause,
    Declared,
    ExchangeEntry,
    InputFault,
    Lowering,
    MeshAxis,
    MeshCoord,
    MeshLayout,
    MeshShape,
    MeshValue,
    OpKey,
    PieceMap,
    ReduceKind,
    Refusal,
    RefusedAt,
    RegionOutput,
    Rule,
    Spread,
    Transition,
    TransitionKind,
    Use,
    ValueId,
    ValueLabel,
    dry_run,
};
use clumsy_tensor::{
    DType,
    Error,
    Result,
    Silu,
    StorageFormat,
    no_grad,
};

const SLICE: MeshAxis = MeshAxis::Slice;
const ROWS: usize = 3;
const WIDTH: usize = 4;
const INNER: usize = 6;

fn slices(count: u32) -> MeshShape {
    MeshShape::new(1, 1, count).unwrap()
}

fn declared(layout: MeshLayout, dims: &[usize]) -> Declared {
    let label = ValueLabel {
        layout,
        dims: dims.into(),
        format: StorageFormat::Dense(DType::F32),
    };
    Declared { label, tracked: true }
}

/// The inner axis of the MLP, cut evenly over the slices of `mesh`.
fn inner_pieces(mesh: MeshShape) -> Arc<PieceMap> {
    let count = mesh.extent(SLICE);
    let cuts: Vec<usize> = (1..count as usize)
        .map(|slice| slice * INNER / count as usize)
        .collect();
    let holders: Vec<u32> = (0..count).collect();
    Arc::new(PieceMap::new(INNER, 1, &cuts, &holders, count).unwrap())
}

/// The inputs of a gated MLP on `mesh`: the input and a gain as replicas, the gate and up
/// weights `[INNER, WIDTH]` sharded along their output axis, and the down weight
/// `[WIDTH, INNER]` sharded along its input axis.
fn mlp_inputs(mesh: MeshShape) -> [Declared; 5] {
    let pieces = inner_pieces(mesh);
    let across = |dims: &[usize], spread: Spread| {
        let layout = MeshLayout::at(mesh, MeshCoord::ORIGIN).unwrap();
        declared(layout.across(SLICE, spread).unwrap(), dims)
    };
    let shard = |tensor_axis| Spread::Shard {
        tensor_axis,
        pieces: pieces.clone(),
    };
    [
        across(&[ROWS, WIDTH], Spread::Replica),
        across(&[WIDTH], Spread::Replica),
        across(&[INNER, WIDTH], shard(0)),
        across(&[INNER, WIDTH], shard(0)),
        across(&[WIDTH, INNER], shard(1)),
    ]
}

async fn mlp([input, gain, gate, up, down]: [MeshValue; 5]) -> Result<[RegionOutput; 1]> {
    let scaled = input.mul(&gain).await?;
    let gate = scaled.linear(&gate).await?;
    let up = scaled.linear(&up).await?;
    let hidden = gate.silu().await?.mul(&up).await?;
    let contributions = hidden.linear_partial(&down).await?;
    Ok([contributions.all_reduce(SLICE).await?.into()])
}

fn refusal(error: &Error) -> &Refusal {
    error.downcast_ref().expect("a refusal")
}

fn at(step: u32, key: &'static str) -> Option<RefusedAt> {
    Some(RefusedAt {
        step,
        op: OpKey { key, version: 1 },
    })
}

fn all_reduce_of(value: u32, uses: &[(u32, u8)]) -> ExchangeEntry {
    ExchangeEntry::Backward {
        value: ValueId(value),
        transition: Transition::AllReduce { axis: SLICE },
        uses: uses.iter().map(|&(step, operand)| Use { step, operand }).collect(),
    }
}

/// How each value is spread along the slice axis.
fn spreads(values: &[clumsy_tensor::mesh::PlannedValue]) -> Vec<String> {
    values
        .iter()
        .map(|value| match value.label.layout.spread(SLICE) {
            Some(Spread::Replica) => "replica".to_owned(),
            Some(Spread::Shard { tensor_axis, .. }) => format!("shard {tensor_axis}"),
            Some(Spread::Partial(kind)) => format!("partial {kind:?}"),
            None => "pinned".to_owned(),
        })
        .collect()
}

#[clumsy_compute_macros::test]
async fn both_coordinates_derive_the_same_mlp_row() -> Result<()> {
    let mesh = slices(2);
    let plan = dry_run(mesh, MeshCoord::new(0, 0, 0), mlp_inputs(mesh), mlp).await?;
    let other = dry_run(mesh, MeshCoord::new(0, 0, 1), mlp_inputs(mesh), mlp).await?;
    assert_eq!(plan, other);

    assert_eq!(plan.mesh(), mesh);
    assert_eq!(plan.inputs(), 5);
    let steps: Vec<(&str, Vec<u32>)> = plan
        .steps()
        .iter()
        .map(|step| (step.op.key, step.operands.iter().map(|operand| operand.0).collect()))
        .collect();
    assert_eq!(
        steps,
        [
            ("clumsy.mesh.mul", vec![0, 1]),
            ("clumsy.mesh.linear", vec![5, 2]),
            ("clumsy.mesh.linear", vec![5, 3]),
            ("clumsy.math.silu", vec![6]),
            ("clumsy.mesh.mul", vec![8, 7]),
            ("clumsy.mesh.linear", vec![9, 4]),
            ("clumsy.mesh.all_reduce", vec![10]),
        ]
    );
    assert_eq!(plan.steps()[3].op, OpKey::of::<Silu>());
    assert_eq!(
        spreads(&plan.values()[5..]),
        [
            "replica",
            "shard 1",
            "shard 1",
            "shard 1",
            "shard 1",
            "partial Sum",
            "replica"
        ]
    );
    assert_eq!(*plan.values()[6].label.dims, [ROWS, INNER]);
    assert_eq!(*plan.values()[11].label.dims, [ROWS, WIDTH]);
    assert!(plan.values().iter().all(|value| value.tracked));
    assert_eq!(plan.outputs(), [ValueId(11)]);

    // The forward reduction, then the one exchange the backward pass owes: both projections
    // send a partial cotangent back to the replicated value they read. No forward step
    // mirrors it.
    assert_eq!(plan.forward_entries(), [ExchangeEntry::Forward { step: 6 }]);
    assert_eq!(plan.backward_entries(), [all_reduce_of(5, &[(1, 0), (2, 0)])]);
    assert_eq!(plan.entries().len(), 2);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_world_of_one_has_the_same_steps_and_entries() -> Result<()> {
    let one = dry_run(MeshShape::ONE, MeshCoord::ORIGIN, mlp_inputs(MeshShape::ONE), mlp).await?;
    let two = dry_run(slices(2), MeshCoord::ORIGIN, mlp_inputs(slices(2)), mlp).await?;
    assert_eq!(*inner_pieces(MeshShape::ONE), PieceMap::whole(INNER));
    assert_eq!(one.steps(), two.steps());
    assert_eq!(one.entries(), two.entries());
    assert_eq!(spreads(one.values()), spreads(two.values()));
    assert_ne!(one, two);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_value_is_refused_outside_its_region() -> Result<()> {
    let mesh = slices(2);
    let mut kept = None;
    let plan = dry_run(
        mesh,
        MeshCoord::ORIGIN,
        mlp_inputs(mesh),
        async |inputs: [MeshValue; 5]| {
            kept = Some(inputs[0].clone());
            Ok([inputs[4].clone().into()])
        },
    )
    .await?;
    assert!(plan.steps().is_empty());
    assert!(plan.entries().is_empty());
    assert_eq!(plan.outputs(), [ValueId(4)]);

    let kept = kept.expect("the region ran");
    let outside = kept.silu().await.unwrap_err();
    assert_eq!(*refusal(&outside), Refusal::from(Cause::NoPlan));

    let foreign = dry_run(
        mesh,
        MeshCoord::ORIGIN,
        mlp_inputs(mesh),
        async |inputs: [MeshValue; 5]| {
            let scaled = inputs[0].mul(&inputs[1]).await?;
            Ok([scaled.mul(&kept).await?.into()])
        },
    )
    .await
    .unwrap_err();
    let expected = Refusal {
        at: at(1, "clumsy.mesh.mul"),
        cause: Cause::ForeignValue,
    };
    assert_eq!(*refusal(&foreign), expected);

    let returned = dry_run(mesh, MeshCoord::ORIGIN, mlp_inputs(mesh), async |_: [MeshValue; 5]| {
        Ok([kept.clone().into()])
    })
    .await
    .unwrap_err();
    assert_eq!(*refusal(&returned), Refusal::from(Cause::ForeignValue));
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_refusal_names_its_step_and_the_missing_transition() -> Result<()> {
    let mesh = slices(2);
    let pieces = inner_pieces(mesh);
    let inputs = || {
        let layout = MeshLayout::at(mesh, MeshCoord::ORIGIN).unwrap();
        let shard = Spread::Shard {
            tensor_axis: 1,
            pieces: pieces.clone(),
        };
        [
            declared(layout.clone().across(SLICE, shard).unwrap(), &[ROWS, INNER]),
            declared(layout.across(SLICE, Spread::Replica).unwrap(), &[ROWS, INNER]),
        ]
    };

    let refused = dry_run(
        mesh,
        MeshCoord::ORIGIN,
        inputs(),
        async |[hidden, wide]: [MeshValue; 2]| {
            let active = hidden.silu().await?;
            Ok([active.add(&wide).await?.into()])
        },
    )
    .await
    .unwrap_err();
    let take = Lowering::Before {
        operand: 1,
        transition: TransitionKind::TakeShard,
    };
    let expected = Refusal {
        at: at(1, "clumsy.mesh.add"),
        cause: Cause::Illegal {
            rule: Rule::SpreadsDisagree,
            operand: 1,
            axis: SLICE,
            lowering: take,
        },
    };
    assert_eq!(*refusal(&refused), expected);

    // With the named transition the region is legal. Taking a shard exchanges nothing forward,
    // and the replica it read is owed the gathered cotangent.
    let plan = dry_run(
        mesh,
        MeshCoord::ORIGIN,
        inputs(),
        async |[hidden, wide]: [MeshValue; 2]| {
            let active = hidden.silu().await?;
            let wide = wide.take_shard(SLICE, 1, pieces.clone()).await?;
            Ok([active.add(&wide).await?.into()])
        },
    )
    .await?;
    assert!(plan.forward_entries().is_empty());
    let gather = ExchangeEntry::Backward {
        value: ValueId(1),
        transition: Transition::AllGather { axis: SLICE },
        uses: [Use { step: 1, operand: 0 }].into(),
    };
    assert_eq!(plan.backward_entries(), [gather]);

    // The return type states the outcome, and the rulebook holds the author to it.
    let whole = dry_run(
        mesh,
        MeshCoord::ORIGIN,
        mlp_inputs(mesh),
        async |inputs: [MeshValue; 5]| {
            let hidden = inputs[0].linear(&inputs[2]).await?;
            Ok([hidden.linear(&inputs[4]).await?.into()])
        },
    )
    .await
    .unwrap_err();
    let expected = Refusal {
        at: at(1, "clumsy.mesh.linear"),
        cause: Cause::WrongOutcome {
            expected_partial: false,
        },
    };
    assert_eq!(*refusal(&whole), expected);
    let partial = dry_run(
        mesh,
        MeshCoord::ORIGIN,
        mlp_inputs(mesh),
        async |inputs: [MeshValue; 5]| Ok([inputs[0].linear_partial(&inputs[2]).await?.into()]),
    )
    .await
    .unwrap_err();
    let expected = Refusal {
        at: at(0, "clumsy.mesh.linear"),
        cause: Cause::WrongOutcome { expected_partial: true },
    };
    assert_eq!(*refusal(&partial), expected);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn without_recording_no_backward_exchange_is_owed() -> Result<()> {
    let mesh = slices(2);
    let plan = no_grad(dry_run(mesh, MeshCoord::ORIGIN, mlp_inputs(mesh), mlp)).await?;
    assert_eq!(plan.entries(), [ExchangeEntry::Forward { step: 6 }]);
    assert!(plan.values()[..5].iter().all(|value| value.tracked));
    assert!(plan.values()[5..].iter().all(|value| !value.tracked));

    // Nor when no cotangent flows to the inputs.
    let constants = mlp_inputs(mesh).map(|input| Declared {
        tracked: false,
        ..input
    });
    let plan = dry_run(mesh, MeshCoord::ORIGIN, constants, mlp).await?;
    assert_eq!(plan.entries(), [ExchangeEntry::Forward { step: 6 }]);

    // A cotangent that reaches only the down weight stays where its shard is.
    let mut inputs = mlp_inputs(mesh).map(|input| Declared {
        tracked: false,
        ..input
    });
    inputs[4].tracked = true;
    let plan = dry_run(mesh, MeshCoord::ORIGIN, inputs, mlp).await?;
    assert!(plan.backward_entries().is_empty());
    assert_eq!(
        plan.values().iter().map(|value| value.tracked).collect::<Vec<_>>(),
        [
            false, false, false, false, true, false, false, false, false, false, true, true
        ]
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn only_the_uses_that_spread_a_cotangent_join_its_exchange() -> Result<()> {
    let mesh = slices(2);
    let plan = dry_run(
        mesh,
        MeshCoord::ORIGIN,
        mlp_inputs(mesh),
        async |inputs: [MeshValue; 5]| {
            let [input, _, gate, _, down] = inputs;
            let hidden = input.linear(&gate).await?;
            let chain = hidden.linear_partial(&down).await?.all_reduce(SLICE).await?;
            Ok([input.add(&chain).await?.into()])
        },
    )
    .await?;
    // The input is read by the projection, which sends back a partial, and by the sum, which
    // sends back a replica that is added where it is.
    assert_eq!(plan.forward_entries(), [ExchangeEntry::Forward { step: 2 }]);
    assert_eq!(plan.backward_entries(), [all_reduce_of(0, &[(0, 0)])]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_region_starts_from_whole_values_this_coordinate_holds() -> Result<()> {
    let mesh = slices(2);
    let origin = MeshLayout::at(mesh, MeshCoord::ORIGIN).unwrap();
    let identity = async |[value]: [MeshValue; 1]| Ok([RegionOutput::from(value)]);
    let fault = |error: Error| match &refusal(&error).cause {
        Cause::Input { input: 0, fault } => *fault,
        other => panic!("not an input fault: {other:?}"),
    };

    let contributions = origin.clone().across(SLICE, Spread::Partial(ReduceKind::Sum)).unwrap();
    let refused = dry_run(mesh, MeshCoord::ORIGIN, [declared(contributions, &[ROWS])], identity).await;
    assert_eq!(fault(refused.unwrap_err()), InputFault::Partial);

    let elsewhere = MeshLayout::at(slices(3), MeshCoord::ORIGIN).unwrap();
    let refused = dry_run(mesh, MeshCoord::ORIGIN, [declared(elsewhere, &[ROWS])], identity).await;
    assert_eq!(fault(refused.unwrap_err()), InputFault::OtherMesh);

    let misfit = Spread::Shard {
        tensor_axis: 0,
        pieces: inner_pieces(mesh),
    };
    let misfit = origin.clone().across(SLICE, misfit).unwrap();
    let refused = dry_run(mesh, MeshCoord::ORIGIN, [declared(misfit, &[ROWS])], identity).await;
    assert_eq!(fault(refused.unwrap_err()), InputFault::Shape);

    // A value at one slice is an input only for the coordinate there.
    let far = MeshCoord::new(0, 0, 1);
    let pinned = || [declared(MeshLayout::at(mesh, far).unwrap(), &[ROWS])];
    let refused = dry_run(mesh, MeshCoord::ORIGIN, pinned(), identity).await;
    assert_eq!(fault(refused.unwrap_err()), InputFault::NotHeld);
    let plan = dry_run(mesh, far, pinned(), async |[value]: [MeshValue; 1]| {
        Ok([value.broadcast_from(SLICE, 1).await?.into()])
    })
    .await?;
    assert_eq!(plan.forward_entries(), [ExchangeEntry::Forward { step: 0 }]);
    assert!(plan.backward_entries().is_empty());

    let outside = dry_run(mesh, MeshCoord::new(0, 0, 2), [declared(origin, &[ROWS])], identity).await;
    assert!(matches!(refusal(&outside.unwrap_err()).cause, Cause::Label(_)));
    Ok(())
}
