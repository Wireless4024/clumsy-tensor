//! Dry runs: a region recorded as a plan row from labels alone.

use std::sync::Arc;

use clumsy_tensor::mesh::{
    Cause,
    Declared,
    ExchangeEntry,
    GradientPlacement,
    InputBinding,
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
    Declared::new(label, true)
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

/// The gated MLP with its two projections, which have one label, taken in either order and
/// one of them given out beside the result.
async fn mlp_beside(
    up_first: bool,
    up_out: bool,
    [input, gain, gate, up, down]: [MeshValue; 5],
) -> Result<[RegionOutput; 2]> {
    let scaled = input.mul(&gain).await?;
    let (gate, up) = if up_first {
        let up = scaled.linear(&up).await?;
        (scaled.linear(&gate).await?, up)
    } else {
        let gate = scaled.linear(&gate).await?;
        (gate, scaled.linear(&up).await?)
    };
    let hidden = gate.silu().await?.mul(&up).await?;
    let contributions = hidden.linear_partial(&down).await?;
    let reduced = contributions.all_reduce(SLICE).await?;
    let beside = if up_out { up } else { gate };
    Ok([reduced.into(), beside.into()])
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

fn all_reduce_of(value: u32, uses: &[(u32, usize)]) -> ExchangeEntry {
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
    // Each coordinate builds its own labels and derives the row without the other.
    let plan = dry_run(mesh, mlp_inputs(mesh), mlp).await?;
    let other = dry_run(mesh, mlp_inputs(mesh), mlp).await?;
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
            ("clumsy.math.mul", vec![0, 1]),
            ("clumsy.mesh.linear", vec![5, 2]),
            ("clumsy.mesh.linear", vec![5, 3]),
            ("clumsy.math.silu", vec![6]),
            ("clumsy.math.mul", vec![8, 7]),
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
    let one = dry_run(MeshShape::ONE, mlp_inputs(MeshShape::ONE), mlp).await?;
    let two = dry_run(slices(2), mlp_inputs(slices(2)), mlp).await?;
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
    let plan = dry_run(mesh, mlp_inputs(mesh), async |inputs: [MeshValue; 5]| {
        kept = Some(inputs[0].clone());
        Ok([inputs[4].clone().into()])
    })
    .await?;
    assert!(plan.steps().is_empty());
    assert!(plan.entries().is_empty());
    assert_eq!(plan.outputs(), [ValueId(4)]);

    let kept = kept.expect("the region ran");
    let outside = kept.silu().await.unwrap_err();
    assert_eq!(*refusal(&outside), Refusal::from(Cause::NoPlan));

    let foreign = dry_run(mesh, mlp_inputs(mesh), async |inputs: [MeshValue; 5]| {
        let scaled = inputs[0].mul(&inputs[1]).await?;
        Ok([scaled.mul(&kept).await?.into()])
    })
    .await
    .unwrap_err();
    let expected = Refusal {
        at: at(1, "clumsy.math.mul"),
        cause: Cause::ForeignValue,
    };
    assert_eq!(*refusal(&foreign), expected);

    let returned = dry_run(mesh, mlp_inputs(mesh), async |_: [MeshValue; 5]| {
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

    let refused = dry_run(mesh, inputs(), async |[hidden, wide]: [MeshValue; 2]| {
        let active = hidden.silu().await?;
        Ok([active.add(&wide).await?.into()])
    })
    .await
    .unwrap_err();
    let take = Lowering::Before {
        operand: 1,
        transition: TransitionKind::TakeShard,
    };
    let expected = Refusal {
        at: at(1, "clumsy.math.add"),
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
    let plan = dry_run(mesh, inputs(), async |[hidden, wide]: [MeshValue; 2]| {
        let active = hidden.silu().await?;
        let wide = wide.take_shard(SLICE, 1, pieces.clone()).await?;
        Ok([active.add(&wide).await?.into()])
    })
    .await?;
    assert!(plan.forward_entries().is_empty());
    let gather = ExchangeEntry::Backward {
        value: ValueId(1),
        transition: Transition::AllGather { axis: SLICE },
        uses: [Use { step: 1, operand: 0 }].into(),
    };
    assert_eq!(plan.backward_entries(), [gather]);

    // The return type states the outcome, and the rulebook holds the author to it.
    let whole = dry_run(mesh, mlp_inputs(mesh), async |inputs: [MeshValue; 5]| {
        let hidden = inputs[0].linear(&inputs[2]).await?;
        Ok([hidden.linear(&inputs[4]).await?.into()])
    })
    .await
    .unwrap_err();
    let expected = Refusal {
        at: at(1, "clumsy.mesh.linear"),
        cause: Cause::WrongOutcome {
            expected_partial: false,
        },
    };
    assert_eq!(*refusal(&whole), expected);
    let partial = dry_run(mesh, mlp_inputs(mesh), async |inputs: [MeshValue; 5]| {
        Ok([inputs[0].linear_partial(&inputs[2]).await?.into()])
    })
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
    let plan = no_grad(dry_run(mesh, mlp_inputs(mesh), mlp)).await?;
    assert_eq!(plan.entries(), [ExchangeEntry::Forward { step: 6 }]);
    assert!(plan.values()[..5].iter().all(|value| value.tracked));
    assert!(plan.values()[5..].iter().all(|value| !value.tracked));

    // Nor when no cotangent flows to the inputs.
    let constants = mlp_inputs(mesh).map(|input| Declared {
        tracked: false,
        ..input
    });
    let plan = dry_run(mesh, constants, mlp).await?;
    assert_eq!(plan.entries(), [ExchangeEntry::Forward { step: 6 }]);

    // A cotangent that reaches only the down weight stays where its shard is.
    let mut inputs = mlp_inputs(mesh).map(|input| Declared {
        tracked: false,
        ..input
    });
    inputs[4].tracked = true;
    let plan = dry_run(mesh, inputs, mlp).await?;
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
    let plan = dry_run(mesh, mlp_inputs(mesh), async |inputs: [MeshValue; 5]| {
        let [input, _, gate, _, down] = inputs;
        let hidden = input.linear(&gate).await?;
        let chain = hidden.linear_partial(&down).await?.all_reduce(SLICE).await?;
        Ok([input.add(&chain).await?.into()])
    })
    .await?;
    // The input is read by the projection, which sends back a partial, and by the sum, which
    // sends back a replica that is added where it is.
    assert_eq!(plan.forward_entries(), [ExchangeEntry::Forward { step: 2 }]);
    assert_eq!(plan.backward_entries(), [all_reduce_of(0, &[(0, 0)])]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_region_starts_from_whole_values_on_its_mesh() -> Result<()> {
    let mesh = slices(2);
    let origin = MeshLayout::at(mesh, MeshCoord::ORIGIN).unwrap();
    let identity = async |[value]: [MeshValue; 1]| Ok([RegionOutput::from(value)]);
    let fault = |error: Error| match &refusal(&error).cause {
        Cause::Input { input: 0, fault } => *fault,
        other => panic!("not an input fault: {other:?}"),
    };

    let contributions = origin.clone().across(SLICE, Spread::Partial(ReduceKind::Sum)).unwrap();
    let refused = dry_run(mesh, [declared(contributions, &[ROWS])], identity).await;
    assert_eq!(fault(refused.unwrap_err()), InputFault::Partial);

    let elsewhere = MeshLayout::at(slices(3), MeshCoord::ORIGIN).unwrap();
    let refused = dry_run(mesh, [declared(elsewhere, &[ROWS])], identity).await;
    assert_eq!(fault(refused.unwrap_err()), InputFault::OtherMesh);

    let misfit = Spread::Shard {
        tensor_axis: 0,
        pieces: inner_pieces(mesh),
    };
    let misfit = origin.across(SLICE, misfit).unwrap();
    let refused = dry_run(mesh, [declared(misfit, &[ROWS])], identity).await;
    assert_eq!(fault(refused.unwrap_err()), InputFault::Shape);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_value_at_one_slice_owes_broadcasts_both_ways() -> Result<()> {
    let mesh = slices(2);
    let inputs = || {
        let replica = MeshLayout::at(mesh, MeshCoord::ORIGIN).unwrap();
        [
            declared(MeshLayout::at(mesh, MeshCoord::new(0, 0, 1)).unwrap(), &[ROWS]),
            declared(replica.across(SLICE, Spread::Replica).unwrap(), &[ROWS]),
        ]
    };
    // The row names no coordinate, so the slice that only receives the broadcast derives the
    // entry its sender derives.
    let plan = dry_run(mesh, inputs(), async |[pinned, replica]: [MeshValue; 2]| {
        let product = pinned.mul(&replica).await?;
        Ok([product.broadcast_from(SLICE, 1).await?.into()])
    })
    .await?;
    assert_eq!(spreads(plan.values()), ["pinned", "replica", "pinned", "replica"]);
    assert_eq!(plan.forward_entries(), [ExchangeEntry::Forward { step: 1 }]);
    // The replica met the pinned value at slice 1 only, so its cotangent starts there.
    let back = ExchangeEntry::Backward {
        value: ValueId(1),
        transition: Transition::BroadcastFrom { axis: SLICE, root: 1 },
        uses: [Use { step: 0, operand: 1 }].into(),
    };
    assert_eq!(plan.backward_entries(), [back]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_cotangent_spread_over_two_axes_sums_locally_before_crossing_replicas() -> Result<()> {
    let mesh = MeshShape::new(2, 1, 2).unwrap();
    let rows = Arc::new(PieceMap::new(ROWS, 1, &[1], &[0, 1], 2).unwrap());
    let columns = Arc::new(PieceMap::new(WIDTH, 1, &[2], &[0, 1], 2).unwrap());
    let inputs = |gain_tracked| {
        let layout = MeshLayout::at(mesh, MeshCoord::ORIGIN).unwrap();
        let sharded = layout
            .clone()
            .across(
                MeshAxis::Replica,
                Spread::Shard {
                    tensor_axis: 0,
                    pieces: rows.clone(),
                },
            )
            .unwrap()
            .across(
                SLICE,
                Spread::Shard {
                    tensor_axis: 1,
                    pieces: columns.clone(),
                },
            )
            .unwrap();
        let replica = layout
            .across(MeshAxis::Replica, Spread::Replica)
            .unwrap()
            .across(SLICE, Spread::Replica)
            .unwrap();
        let mut gain = declared(replica, &[]);
        gain.tracked = gain_tracked;
        [declared(sharded, &[ROWS, WIDTH]), gain]
    };
    let scale = async |[value, gain]: [MeshValue; 2]| Ok([RegionOutput::from(value.mul(&gain).await?)]);

    let plan = dry_run(mesh, inputs(true), scale).await?;
    assert!(plan.forward_entries().is_empty());
    assert_eq!(plan.backward_entries().len(), 2);
    let used = Use { step: 0, operand: 1 };
    assert_eq!(plan.backward_entry(used), Some(0));
    let mut layout = inputs(true)[1]
        .label
        .layout
        .clone()
        .across(MeshAxis::Replica, Spread::Partial(ReduceKind::Sum))?
        .across(SLICE, Spread::Partial(ReduceKind::Sum))?;
    for (entry, axis) in [SLICE, MeshAxis::Replica].into_iter().enumerate() {
        assert_eq!(plan.contribution(entry as u32).unwrap().layout, layout);
        assert_eq!(
            plan.entries()[entry],
            ExchangeEntry::Backward {
                value: ValueId(1),
                transition: Transition::AllReduce { axis },
                uses: [used].into(),
            }
        );
        layout = layout.across(axis, Spread::Replica)?;
    }

    // An untracked gain needs neither hop.
    let plan = dry_run(mesh, inputs(false), scale).await?;
    assert!(plan.entries().is_empty());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn only_what_reaches_an_output_owes_an_exchange() -> Result<()> {
    let mesh = slices(2);
    // A projection whose result is dropped sends nothing back.
    let plan = dry_run(mesh, mlp_inputs(mesh), async |inputs: [MeshValue; 5]| {
        let [input, gain, gate, ..] = inputs;
        input.linear(&gate).await?;
        let scaled = input.mul(&gain).await?;
        Ok([scaled.mul(&scaled).await?.into()])
    })
    .await?;
    assert_eq!(*plan.steps()[2].operands, [ValueId(6), ValueId(6)]);
    assert!(plan.values().iter().all(|value| value.tracked));
    assert!(plan.entries().is_empty());

    // A region may hand back contributions. Nothing was exchanged forward, and the input still
    // gets its partial cotangent from the projection.
    let plan = dry_run(mesh, mlp_inputs(mesh), async |inputs: [MeshValue; 5]| {
        let [input, _, gate, _, down] = inputs;
        let hidden = input.linear(&gate).await?;
        Ok([RegionOutput::from(hidden.linear_partial(&down).await?)])
    })
    .await?;
    assert_eq!(spreads(&plan.values()[6..]), ["partial Sum"]);
    assert_eq!(plan.outputs(), [ValueId(6)]);
    assert_eq!(plan.entries(), [all_reduce_of(0, &[(0, 0)])]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_nested_region_keeps_its_own_row() -> Result<()> {
    let mesh = slices(2);
    let alone = dry_run(mesh, mlp_inputs(mesh), mlp).await?;
    let mut inner = None;
    let outer = dry_run(mesh, mlp_inputs(mesh), async |inputs: [MeshValue; 5]| {
        let scaled = inputs[0].mul(&inputs[1]).await?;
        inner = Some(dry_run(mesh, mlp_inputs(mesh), mlp).await?);
        // A value of the outer region is foreign inside the inner one.
        let crossed = dry_run(mesh, mlp_inputs(mesh), async |_: [MeshValue; 5]| {
            Ok([RegionOutput::from(scaled.silu().await?)])
        })
        .await
        .unwrap_err();
        assert_eq!(refusal(&crossed).cause, Cause::ForeignValue);
        // The outer region goes on recording once the inner ones are done.
        Ok([scaled.silu().await?.into()])
    })
    .await?;
    assert_eq!(inner, Some(alone));
    assert_eq!(outer.steps().len(), 2);
    assert_eq!(outer.outputs(), [ValueId(6)]);
    Ok(())
}

fn hex(digest: [u8; 32]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[clumsy_compute_macros::test]
async fn placement_at_the_only_index_is_a_replica_in_both_directions() -> Result<()> {
    let pin = MeshLayout::world_of_one();
    let replica = pin.clone().across(SLICE, Spread::Replica)?;
    for (storage, gradient) in [(&pin, &replica), (&replica, &pin)] {
        let mut input = declared(storage.clone(), &[WIDTH]);
        input.binding = Some(InputBinding {
            name: "scale".into(),
            gradient: GradientPlacement::Via(gradient.clone()),
            compute: storage.clone(),
        });
        let plan = dry_run(slices(1), [input], async |[weight]: [MeshValue; 1]| {
            Ok([RegionOutput::from(weight)])
        })
        .await?;
        assert!(plan.steps().is_empty());
        assert!(plan.entries().is_empty());
    }
    Ok(())
}

#[test]
fn a_sharded_update_cannot_be_replicated_across_slices() -> Result<()> {
    let mesh = MeshShape::new(2, 1, 2)?;
    let storage = MeshLayout::at(mesh, MeshCoord::ORIGIN)?.across(MeshAxis::Replica, Spread::Replica)?;
    let compute = storage.clone().across(SLICE, Spread::Replica)?;
    let cut = Spread::Shard {
        tensor_axis: 0,
        pieces: Arc::new(PieceMap::from_shares(WIDTH, &[3, 1])?),
    };
    let scale = |layout: &MeshLayout, gradient| {
        let mut input = declared(layout.clone(), &[WIDTH]);
        input.binding = Some(InputBinding {
            name: "scale".into(),
            gradient,
            compute: compute.clone(),
        });
        input.check()
    };
    let duplicated = compute.clone().across(MeshAxis::Replica, cut.clone())?;
    for placement in [
        |update| GradientPlacement::Replicated { update },
        |update| GradientPlacement::Sharded { update },
    ] {
        assert_eq!(
            scale(&compute, placement(duplicated.clone())),
            Err(InputFault::ReplicatedUpdate(SLICE))
        );
        assert_eq!(
            scale(
                &storage,
                placement(storage.clone().across(MeshAxis::Replica, cut.clone())?)
            ),
            Ok(())
        );
        assert_eq!(scale(&storage, placement(storage.clone())), Err(InputFault::Placement));
    }
    assert_eq!(scale(&compute, GradientPlacement::Via(compute.clone())), Ok(()));
    Ok(())
}

#[clumsy_compute_macros::test]
async fn agreement_includes_a_cut_that_only_affects_commit() -> Result<()> {
    let mesh = MeshShape::new(2, 1, 1)?;
    let layout = MeshLayout::at(mesh, MeshCoord::ORIGIN)?.across(MeshAxis::Replica, Spread::Replica)?;
    let row = async |shares: [u32; 2]| {
        let mut input = declared(layout.clone(), &[WIDTH]);
        let update = layout.clone().across(
            MeshAxis::Replica,
            Spread::Shard {
                tensor_axis: 0,
                pieces: Arc::new(PieceMap::from_shares(WIDTH, &shares)?),
            },
        )?;
        input.binding = Some(InputBinding {
            name: "scale".into(),
            gradient: GradientPlacement::Replicated { update },
            compute: layout.clone(),
        });
        dry_run(mesh, [input], async |[value]: [MeshValue; 1]| {
            Ok([RegionOutput::from(value)])
        })
        .await
    };
    let a = row([1, 3]).await?;
    let b = row([3, 1]).await?;
    assert_eq!(a.entries(), b.entries());
    assert_eq!(a.cotangent(ValueId(0)), b.cotangent(ValueId(0)));
    assert_ne!(a.digest(), b.digest());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn agreement_includes_names_and_the_gradient_boundary_even_for_identical_steps() -> Result<()> {
    let mesh = slices(2);
    let owner = MeshLayout::at(mesh, MeshCoord::ORIGIN)?;
    let compute = owner.clone().across(SLICE, Spread::Replica)?;
    let bound = |name: &str, gradient: &MeshLayout| {
        let mut input = declared(owner.clone(), &[WIDTH]);
        input.binding = Some(InputBinding {
            name: name.into(),
            gradient: GradientPlacement::Via(gradient.clone()),
            compute: compute.clone(),
        });
        input
    };
    let region = async |[value]: [MeshValue; 1]| Ok([RegionOutput::from(value.silu().await?)]);
    let plan = dry_run(mesh, [bound("a", &owner)], region).await?;
    for other in [bound("b", &owner), bound("a", &compute)] {
        let other = dry_run(mesh, [other], region).await?;
        assert_eq!(plan.steps(), other.steps());
        assert_ne!(plan.digest(), other.digest());
    }
    let repeated = [bound("a", &owner), bound("a", &compute)];
    let refused = dry_run(mesh, repeated, async |[a, _]: [MeshValue; 2]| {
        Ok([RegionOutput::from(a)])
    })
    .await
    .unwrap_err();
    assert_eq!(
        refused.downcast_ref::<Refusal>().unwrap().cause,
        Cause::Input {
            input: 1,
            fault: InputFault::Binding
        }
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_row_has_one_digest() -> Result<()> {
    let mesh = slices(2);
    let plan = dry_run(mesh, mlp_inputs(mesh), mlp).await?;
    // Derived again, the row is the same and so is its digest.
    assert_eq!(dry_run(mesh, mlp_inputs(mesh), mlp).await?.digest(), plan.digest());
    // The bytes under the digest are part of what coordinates agree on. This value moves when
    // the encoding, the rulebook, a key or version of an operation in the row, or the
    // serialised form or cotangent type of its element type moves.
    assert_eq!(
        hex(plan.digest()),
        "a92d7d54300bf0e5724abd506e86f969586d1675fe1d3a1beb9831166c6f8fb8"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn rows_that_differ_have_different_digests() -> Result<()> {
    let mesh = slices(2);
    let mut digests = vec![dry_run(mesh, mlp_inputs(mesh), mlp).await?.digest()];
    // Recorded with nothing tracked past the inputs.
    digests.push(no_grad(dry_run(mesh, mlp_inputs(mesh), mlp)).await?.digest());
    // One input that takes no cotangent.
    let mut inputs = mlp_inputs(mesh);
    inputs[1].tracked = false;
    digests.push(dry_run(mesh, inputs, mlp).await?.digest());
    // Another mesh, and with it another cut of the inner axis.
    let wider = slices(3);
    digests.push(dry_run(wider, mlp_inputs(wider), mlp).await?.digest());
    // Another element type.
    let inputs = mlp_inputs(mesh).map(|input| {
        let format = StorageFormat::Dense(DType::F64);
        let label = ValueLabel { format, ..input.label };
        Declared { label, ..input }
    });
    digests.push(dry_run(mesh, inputs, mlp).await?.digest());
    // Rows with the same values: the second gives out another of two like values, and the
    // third reaches the second's outputs with its steps on other operands.
    let mut like = Vec::new();
    for (up_first, up_out) in [(false, false), (false, true), (true, false)] {
        let region = |inputs| mlp_beside(up_first, up_out, inputs);
        like.push(dry_run(mesh, mlp_inputs(mesh), region).await?);
    }
    assert!(like.iter().all(|plan| plan.values() == like[0].values()));
    assert!(like[0].steps() == like[1].steps() && like[0].outputs() != like[1].outputs());
    assert!(like[1].outputs() == like[2].outputs() && like[1].steps() != like[2].steps());
    digests.extend(like.iter().map(|plan| plan.digest()));
    for (row, digest) in digests.iter().enumerate() {
        assert!(!digests[..row].contains(digest), "row {row} repeats a digest");
    }
    Ok(())
}
