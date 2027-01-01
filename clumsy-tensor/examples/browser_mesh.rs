//! A two-replica ZeRO-1 window. The native test prints the reference for the
//! standalone browser check. Only the choice of World depends on the host.
#![cfg(any(test, target_arch = "wasm32"))]

#[cfg(target_arch = "wasm32")]
#[path = "browser_mesh/worker.rs"]
mod worker;

use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::mesh::{
    At,
    Decision,
    Parameter,
    Position,
    Seat,
    Trainer,
};
use clumsy_nn::{
    AdamW,
    AdamWOptions,
    MomentPolicy,
    ParameterPolicy,
    VarBuilder,
    VarStore,
};
use clumsy_tensor::mesh::{
    Declared,
    GradientPlacement,
    MeshAxis::Replica,
    MeshCoord,
    MeshLayout,
    MeshShape,
    MeshValue,
    PieceMap,
    RegionOutput,
    Spread,
    ValueLabel,
    World,
    dry_run,
    follow,
};
use clumsy_tensor::{
    DType,
    Device,
    Result,
    StorageFormat,
    Tensor,
    TensorMut,
};
use serde::Serialize;
use std::{
    rc::Rc,
    sync::Arc,
};

#[derive(Debug, PartialEq, Serialize)]
struct State {
    replica: u32,
    weights: [f32; 2],
    first: f32,
    second: f32,
    steps: u64,
}

fn snapshot(seat: &Seat<f32>) -> Result<State> {
    let (first, second) = seat.optimizer().moments("scale")?;
    ensure!(first.numel() == 1 && second.numel() == 1, "expected one moment shard");
    Ok(State {
        replica: seat.coord().index(Replica),
        weights: seat.model().get("scale")?.as_slice::<f32>()?[..].try_into()?,
        first: first.as_slice::<f32>()?[0],
        second: second.as_slice::<f32>()?[0],
        steps: seat.optimizer().step_count()?,
    })
}

async fn scale([samples, weight]: [MeshValue; 2]) -> Result<[RegionOutput; 1]> {
    Ok([samples.mul(&weight).await?.into()])
}

async fn train(world: World) -> Result<Box<[State]>> {
    let mesh = MeshShape::new(2, 1, 1)?;
    let split = Spread::Shard {
        tensor_axis: 0,
        pieces: Arc::new(PieceMap::from_shares(2, &[1, 1])?),
    };
    let both = MeshLayout::at(mesh, MeshCoord::ORIGIN)?.across(Replica, Spread::Replica)?;
    let cut = both.clone().across(Replica, split)?;
    let samples = ValueLabel {
        layout: cut.clone(),
        dims: [2, 2].into(),
        format: StorageFormat::Dense(DType::F32),
    };
    let weight = Parameter {
        name: "scale".into(),
        dims: [2].into(),
        dtype: DType::F32,
        policy: ParameterPolicy::default(),
    }
    .place(both.clone(), GradientPlacement::Replicated { update: cut }, both)?;
    let plan = Rc::new(dry_run(mesh, [Declared::new(samples.clone(), false), weight.declared()], scale).await?);
    world.agree(&plan).await?;
    let mut seats = Vec::new();
    for &coord in world.coords().iter() {
        let model = VarStore::new();
        model.insert_parameter("scale", TensorMut::from_slice(&[1f32, -2.0], &[2])?)?;
        let state = VarStore::new();
        let builder = VarBuilder::from_store(state.clone(), DType::F32, Device::Cpu).pp("optimizer");
        let options = AdamWOptions {
            moments: MomentPolicy::Dense,
            ..Default::default()
        };
        let adam = AdamW::<f32>::for_mesh(
            model.parameters(),
            Default::default(),
            Default::default(),
            options,
            builder,
            &plan,
            coord,
        )
        .await?;
        seats.push(Seat::new(coord, model, state, adam)?);
    }
    let mut trainer = Trainer::new(&world, seats, &samples, 0, Position::default())?;
    world.start().await?;
    let states = |seats: &[Seat<f32>]| seats.iter().map(snapshot).collect::<Result<Box<[_]>>>();
    let before = states(trainer.seats())?;
    let each = async |at: &At<'_, f32>| -> Result<()> {
        let row = [[1f32, 2.0], [3.0, 1.0]][at.coord().index(Replica) as usize];
        let inputs = at.inputs(|_| Ok(Some(Tensor::from_slice(&row, &[1, 2])?)))?;
        let run = follow(
            &plan,
            at.coord(),
            at.pass(),
            &Device::Cpu,
            world.exchange(),
            inputs,
            scale,
        )
        .await?;
        // The derivative of half the squared norm is the output itself.
        let seed = run.outputs().clone();
        let output = seed[0].as_ref().context("missing local output")?;
        let loss = output
            .as_slice::<f32>()?
            .iter()
            .map(|&v| 0.5 * f64::from(v).powi(2))
            .sum();
        // Only the second replica vetoes the first window. Neither may update.
        at.loss(if at.samples().start == 1 { f64::NAN } else { loss });
        at.backward(run, seed, 0).await
    };
    let until = Position { version: 1, cursor: 4 };
    let skipped = trainer.step(until, &plan, &each).await?.context("missing veto")?;
    ensure!(
        skipped.verdict == Decision::Skip && skipped.at.cursor == 2 && states(trainer.seats())? == before,
        "a veto changed state"
    );
    let committed = trainer.step(until, &plan, &each).await?.context("missing commit")?;
    ensure!(
        committed.verdict == Decision::Commit && committed.at == until && committed.loss == Some((15., 2)),
        "wrong update: {committed:?}"
    );
    let result = states(trainer.seats())?;
    for state in &result {
        ensure!(
            state.steps == 1 && state.weights[0] < 1. && state.weights[1] > -2. && state.second > 0.,
            "incomplete update: {state:?}"
        );
    }
    world.finish().await?;
    Ok(result)
}

#[test]
fn native_reference() -> Result<()> {
    clumsy_runtime::run(async {
        let result = train(World::enter(MeshShape::new(2, 1, 1)?, &Device::Cpu).await?).await?;
        assert_eq!(result[0].weights, result[1].weights);
        assert!(result[0].first > 0. && result[1].first < 0.);
        println!("MESH_REFERENCE={}", serde_json::to_string(&result)?);
        Ok(())
    })
}
