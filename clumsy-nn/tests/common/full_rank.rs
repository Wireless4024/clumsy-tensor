//! The same two updates with one owner, one gang and two gangs. A compute copy
//! lives for one forward, not in the checkpoint.
use std::collections::BTreeSet;
use std::convert::Infallible;

use clumsy_compute::ops::{
    Operation,
    OperationConfig,
};
use clumsy_tensor::mesh::{
    Declared,
    GradientPlacement,
    LocalDeclaration,
    LocalOperation,
    LogicalTensor,
    MeshValue,
    PieceSet,
    RegionOutput,
    UnitAxis,
    UnitFamily,
    UnitOutput,
    ValueId,
    local,
};

use super::*;

const NORM: &str = "model.layers.0.norm.weight";
const FROZEN: &str = "model.layers.1.expand.weight";
const OUT: &str = "model.layers.2.out.weight";

struct Norm;

impl Operation for Norm {
    const KEY: &'static str = "fixture.rms_norm";
    const VERSION: u32 = 1;
    const INPUTS: &'static [&'static str] = &["x", "weight"];
}

impl OperationConfig for Norm {
    type Config = ();
    type Error = Infallible;
    fn config(&self) {}
    fn from_config(_: ()) -> Result<Self, Infallible> {
        Ok(Self)
    }
}

impl LocalOperation for Norm {
    fn declare(&self, inputs: &[LogicalTensor]) -> Result<LocalDeclaration> {
        let rows = UnitAxis {
            tensor_axis: 0,
            sections: [1].into(),
        };
        Ok(LocalDeclaration {
            output: inputs[0].clone(),
            families: [UnitFamily {
                count: inputs[0].dims[0],
                inputs: [Some(rows.clone()), None].into(),
                output: UnitOutput::Keep(rows),
            }]
            .into(),
        })
    }

    async fn forward(self, inputs: &[Tensor], _: &[PieceSet]) -> Result<Tensor> {
        clumsy_tensor::operation::normalization::rms_norm(&inputs[0], &inputs[1], 1e-5).await
    }
}

async fn forward([x, norm, frozen, out]: [MeshValue; 4]) -> Result<[RegionOutput; 1]> {
    let h = local(&Norm, &[&x, &norm]).await?;
    let expanded = h.linear(&frozen).await?.silu().await?;
    Ok([expanded.linear_partial(&out).await?.all_reduce(SLICE).await?.into()])
}

pub(super) async fn train(world: &World, directory: Option<&std::path::Path>) -> Result<Left> {
    let mesh = world.mesh();
    let cut = |axis, size| -> Result<_> {
        Ok(Arc::new(if mesh.extent(axis) == 1 {
            PieceMap::whole(size)
        } else {
            PieceMap::new(size, 1, &[2], &[0, 1], 2)?
        }))
    };
    let rows = cut(REPLICA, SAMPLES)?;
    let inner = cut(SLICE, INNER)?;
    let [samples, scale, expand, _, down] = labels(mesh, &rows, &inner, DType::F64);
    let mut inventory = [(NORM, &scale), (FROZEN, &expand), (OUT, &down)].map(|(name, label)| mesh::Parameter {
        name: name.into(),
        dims: label.dims.clone(),
        dtype: DType::F64,
        policy: ParameterPolicy::default(),
    });
    FullRank {
        subtrees: ["model.layers.0".into()].into(),
        matrices: ["model.layers.2.out".into()].into(),
        ..Default::default()
    }
    .select(&mut inventory, &StateAliases::new())?;
    let [norm, frozen, out] = inventory;
    let owner = MeshLayout::at(mesh, MeshCoord::ORIGIN)?;
    let columns = owner
        .clone()
        .across(SLICE, down.layout.spread(SLICE).unwrap().clone())?;
    let weights = [
        norm.place(owner.clone(), GradientPlacement::Via(owner), scale.layout)?,
        frozen.place(expand.layout.clone(), GradientPlacement::Frozen, expand.layout)?,
        out.place(columns.clone(), GradientPlacement::Via(columns), down.layout)?,
    ];
    let [norm, frozen, out] = weights.each_ref().map(mesh::PlacedParameter::declared);
    let inputs = [Declared::new(samples.clone(), false), norm, frozen, out];
    let plan = Rc::new(dry_run(mesh, inputs, forward).await?);
    assert!(plan.cotangent(ValueId(2)).is_none());
    world.agree(&plan).await?;
    let mut seats = Vec::new();
    for &coord in world.coords().iter() {
        let model = VarStore::for_training()?;
        for (i, weight) in weights.iter().enumerate() {
            weight
                .load(coord, &model, async |held| {
                    let data = wave(held.whole(), 1.4 + i as f64);
                    TensorMut::from_slice(&part(&data, held), &held.dims())
                })
                .await?;
        }
        assert!(!model.get(FROZEN)?.requires_grad());
        assert_eq!(model.contains(NORM)?, coord == MeshCoord::ORIGIN);
        assert_eq!(model.contains(OUT)?, coord.index(REPLICA) == 0);
        let state = VarStore::new();
        // With beta1 zero the first moment is exactly the applied gradient on every step.
        let config = AdamWConfig {
            beta1: 0.,
            ..config::<f64>()
        };
        let schedules = StepSchedules {
            learning_rate: Some(Schedule::Linear {
                start: 0.01,
                end: 0.005,
                start_step: 0,
                transition_steps: 1,
            }),
            ..Default::default()
        };
        let adam = AdamW::for_seat(
            model.parameters(),
            config,
            schedules,
            Default::default(),
            builder::<f64>(&state),
        )
        .await?;
        assert!(adam.moments(FROZEN).is_err());
        seats.push(Seat::new(coord, model, state, adam)?);
    }
    let mut trainer = if directory.is_some() || world.lineage().is_some() {
        let lineage = Lineage::enter(world, directory)?;
        Trainer::resume(world, seats, &samples, 0, &lineage).await?
    } else {
        Trainer::new(world, seats, &samples, 0, Position::default())?
    };
    world.start().await?;
    let outputs = RefCell::new(Vec::new());
    let data = wave(&[2 * SAMPLES, WIDTH], 0.4);
    let each = async |at: &At<'_, f64>| {
        let range = at.samples();
        let rows = range.start as usize..range.end as usize;
        let x = tensor::<f64>(&data[rows.start * WIDTH..rows.end * WIDTH], &[rows.len(), WIDTH])?;
        let inputs = at.inputs(|_| Ok(Some(x.clone())))?;
        let run = follow(
            &plan,
            at.coord(),
            at.pass(),
            &Device::Cpu,
            world.exchange(),
            inputs,
            forward,
        )
        .await?;
        let y = run.outputs()[0].clone().unwrap();
        let values = bits::<f64>(&y).await?;
        outputs.borrow_mut().push((range, values));
        at.backward(run, [Some(y)], 0).await
    };
    let until = Position {
        version: 2,
        cursor: 2 * SAMPLES as u64,
    };
    let mut held = Vec::new();
    if trainer.position().version != 0 {
        assert_eq!(
            trainer.position(),
            Position {
                version: 1,
                cursor: SAMPLES as u64
            }
        );
        held.push(holds(&trainer).await?);
    }
    while let Some(step) = trainer.step(until, &plan, &each).await? {
        assert_eq!(step.verdict, Commit);
        for seat in trainer.seats() {
            let adam = seat.optimizer();
            assert_eq!(adam.step_count()?, step.at.version);
            assert_eq!(adam.parameter_update_count(FROZEN)?, 0);
            for name in [NORM, OUT] {
                if seat.model().contains(name)? {
                    assert_eq!(adam.parameter_update_count(name)?, step.at.version);
                    let (gradient, _) = adam.moments(name)?;
                    assert!(read::<f64>(gradient)?.iter().any(|v| *v != 0.));
                } else {
                    assert!(adam.moments(name).is_err());
                }
            }
        }
        held.push(holds(&trainer).await?);
        if world.lineage().is_some() && step.at.version == 1 {
            let saved = trainer.checkpoint(Duration::from_secs(30)).await?.unwrap();
            saved.kept.map_err(|cause| anyhow::anyhow!("checkpoint: {cause}"))?;
        }
    }
    assert_eq!(trainer.position(), until);
    world.finish().await?;
    Ok(Left {
        outputs: outputs.into_inner(),
        held,
        settled: Vec::new(),
        parameters: Vec::new(),
        saved: Vec::new(),
    })
}

#[test]
fn replicated_norm_has_one_update_through_a_frozen_projection() -> Result<()> {
    let owner = clumsy_runtime::run(async {
        let world = World::enter(MeshShape::ONE, &Device::Cpu).await?;
        train(&world, None).await
    })?;
    for gangs in [1, 2] {
        let directory = scratch("full-rank");
        let (end, seen) = job(
            "full-rank",
            &[
                ("gangs", gangs.to_string()),
                ("full_rank", String::new()),
                ("log", directory.display().to_string()),
            ],
            0,
        );
        assert_eq!(end, End::Finished, "{}", said(&seen, 0, 0));
        let resumed = clumsy_runtime::run(async {
            let world = World::enter(MeshShape::ONE, &Device::Cpu).await?;
            train(&world, Some(&directory)).await
        })?;
        assert_eq!(resumed.outputs.len(), 1);
        assert_eq!(resumed.held.len(), 2);
        let mut worst = [0f64; 3];
        let mut compare = |field: usize, value, reference| {
            let delta = (f64::from_bits(value) - f64::from_bits(reference)).abs();
            assert!(delta <= 1e-12, "field {field} differs by {delta:e} with {gangs} gangs");
            worst[field] = worst[field].max(delta);
        };
        assert_eq!(resumed.outputs[0].0, owner.outputs[1].0);
        assert_eq!(resumed.outputs[0].1.len(), owner.outputs[1].1.len());
        for (&here, &there) in resumed.outputs[0].1.iter().zip(&owner.outputs[1].1) {
            compare(0, here, there);
        }
        let mut coverage = BTreeSet::new();
        for gang in 0..gangs {
            for slot in 0..2 {
                let left = member(&seen, gang, slot);
                assert_eq!(left.outputs.len(), 2);
                assert_eq!(left.held.len(), 2);
                for (window, (range, values)) in left.outputs.iter().enumerate() {
                    let (whole, reference) = &owner.outputs[window];
                    let start = (range.start - whole.start) as usize * WIDTH;
                    assert_eq!(values.len(), (range.end - range.start) as usize * WIDTH);
                    for (&here, &there) in values.iter().zip(&reference[start..]) {
                        compare(0, here, there);
                    }
                    for (store, name, places, bits) in &left.held[window][0] {
                        let full = owner.held[window][0]
                            .iter()
                            .find(|v| (&v.0, &v.1) == (store, name))
                            .unwrap();
                        assert_eq!(bits.len(), places.len());
                        let restored = resumed.held[window][0]
                            .iter()
                            .find(|v| (&v.0, &v.1) == (store, name))
                            .unwrap();
                        for (&place, &value) in places.iter().zip(bits) {
                            if window == 0 {
                                assert_eq!(value, restored.3[place], "restore {name} at {place}");
                            } else {
                                compare(
                                    if name.contains("first_moment") { 1 } else { 2 },
                                    restored.3[place],
                                    full.3[place],
                                );
                            }
                            if name != FROZEN {
                                assert!(
                                    coverage.insert((window, store.clone(), name.clone(), place)),
                                    "duplicate update owner for {name}"
                                );
                            }
                            compare(if name.contains("first_moment") { 1 } else { 2 }, value, full.3[place]);
                        }
                    }
                }
            }
        }
        let expected: usize = owner
            .held
            .iter()
            .flatten()
            .flatten()
            .filter(|v| v.1 != FROZEN)
            .map(|v| v.3.len())
            .sum();
        assert_eq!(coverage.len(), expected);
        eprintln!("{gangs} × 2 vs one owner: max |Δ| [output, gradient, weights + second moments] = {worst:?}");
    }
    Ok(())
}
