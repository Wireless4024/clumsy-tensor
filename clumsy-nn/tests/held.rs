//! Stores that hold a part of their values, and the optimizers over them.
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;

use clumsy_nn::*;
use clumsy_tensor::mesh::GradientPlacement::{
    Frozen,
    Via,
};
use clumsy_tensor::mesh::{
    Declared,
    Exchange,
    LocalExchange,
    MeshCoord,
    MeshLayout,
    MeshShape,
    PieceMap,
    SemanticPlan,
    Spread,
    ValueLabel,
    World,
    dry_run,
    exit_status,
    follow,
};
use futures_util::future::try_join_all;

#[path = "common/mesh_block.rs"]
mod mesh_block;
use mesh_block::*;

fn parameter(input: usize) -> mesh::Parameter {
    mesh::Parameter {
        name: NAMES[input].into(),
        dims: DIMS[input].into(),
        dtype: DType::F64,
        policy: ParameterPolicy {
            enabled: input != 4,
            ..Default::default()
        },
    }
}

#[test]
fn placement_checks_each_view_before_loading() -> Result<()> {
    let mesh = MeshShape::new(1, 1, 2)?;
    let root = MeshLayout::at(mesh, MeshCoord::ORIGIN)?;
    let replica = root.clone().across(SLICE, Spread::Replica)?;
    let shard = root.clone().across(
        SLICE,
        Spread::Shard {
            tensor_axis: 0,
            pieces: Arc::new(PieceMap::new(INNER, 1, &[2], &[0, 1], 2)?),
        },
    )?;
    let wrong = |gradient, compute| {
        parameter(1)
            .place(root.clone(), gradient, compute)
            .unwrap_err()
            .to_string()
    };
    assert!(wrong(Via(shard.clone()), replica.clone()).contains("Shape"));
    assert!(wrong(Via(replica.clone()), shard).contains("Shape"));
    assert!(wrong(Via(root.clone()), MeshLayout::world_of_one()).contains("OtherMesh"));
    assert!(wrong(Via(replica.clone()), root.clone()).contains("Placement"));
    assert!(wrong(Frozen, replica.clone()).contains("Binding"));
    let empty = root.clone().across(
        SLICE,
        Spread::Shard {
            tensor_axis: 0,
            pieces: Arc::new(PieceMap::new(WIDTH, 1, &[], &[0], 2)?),
        },
    )?;
    assert!(wrong(Via(empty), replica.clone()).contains("EmptyShard"));
    let partial = root
        .clone()
        .across(SLICE, Spread::Partial(clumsy_tensor::mesh::ReduceKind::Sum))?;
    assert!(wrong(Via(root.clone()), partial).contains("Partial"));
    assert!(
        parameter(1)
            .place(replica.clone(), Via(replica.clone()), replica.clone())
            .unwrap_err()
            .to_string()
            .contains("more than one updater")
    );
    assert!(parameter(4).place(replica.clone(), Frozen, replica).is_ok());
    Ok(())
}

#[cfg(feature = "ggml")]
#[test]
fn frozen_encoding_needs_local_whole_rows() -> Result<()> {
    let mesh = MeshShape::new(1, 1, 2)?;
    let root = MeshLayout::at(mesh, MeshCoord::ORIGIN)?;
    let columns = root.clone().across(
        SLICE,
        Spread::Shard {
            tensor_axis: 1,
            pieces: Arc::new(PieceMap::new(64, 1, &[32], &[0, 1], 2)?),
        },
    )?;
    let matrix = |enabled, width| mesh::Parameter {
        dims: [2, width].into(),
        dtype: DType::BF16,
        policy: ParameterPolicy {
            enabled,
            ..Default::default()
        },
        ..parameter(4)
    };
    let encode = |p: mesh::Parameter, storage: MeshLayout, compute| {
        let gradient = if p.policy.enabled { Via(storage.clone()) } else { Frozen };
        p.place(storage, gradient, compute)?.encode_frozen_rows()
    };
    assert!(encode(matrix(true, 64), root.clone(), root.clone()).is_err());
    assert!(encode(matrix(false, 48), root.clone(), root.clone()).is_err());
    assert!(encode(matrix(false, 64), columns.clone(), columns.clone()).is_err());
    assert!(encode(matrix(false, 64), root.clone(), columns).is_err());
    encode(matrix(false, 64), root.clone(), root)
}

/// The same block and windows, changing only the cuts. The scale lives on the last slice;
/// `gate` is stored by column, has a replicated gradient and is computed by row. The frozen
/// down projection still has to send a gradient back to both trainable input projections.
async fn placed_block(slices: u32) -> Result<(Vec<Vec<f64>>, Box<[mesh::Seat<f64>]>)> {
    let shape = MeshShape::new(1, 1, slices)?;
    let world = World::enter(shape, &Device::Cpu).await?;
    let (inner, columns) = if slices == 1 {
        (PieceMap::whole(INNER), PieceMap::whole(WIDTH))
    } else {
        (
            PieceMap::new(INNER, 1, &[2], &[0, 1], 2)?,
            PieceMap::new(WIDTH, 1, &[1, 2, 3], &[0, 1, 0, 1], 2)?,
        )
    };
    let [samples, scale, gate, up, down] =
        labels(shape, &Arc::new(PieceMap::whole(SAMPLES)), &Arc::new(inner), DType::F64);
    let owner = MeshLayout::at(shape, MeshCoord::new(0, 0, slices - 1))?.across(REPLICA, Spread::Replica)?;
    let by_column = scale.layout.clone().across(
        SLICE,
        Spread::Shard {
            tensor_axis: 1,
            pieces: Arc::new(columns),
        },
    )?;
    let weights = [
        parameter(1).place(owner.clone(), Via(owner), scale.layout.clone())?,
        parameter(2).place(by_column, Via(scale.layout), gate.layout)?,
        parameter(3).place(up.layout.clone(), Via(up.layout.clone()), up.layout)?,
        parameter(4).place(down.layout.clone(), Frozen, down.layout)?,
    ];
    let [scale, gate, up, down] = weights.each_ref().map(mesh::PlacedParameter::declared);
    let plan = Rc::new(
        dry_run(
            shape,
            [Declared::new(samples.clone(), false), scale, gate, up, down],
            block,
        )
        .await?,
    );
    world.agree(&plan).await?;
    let mut seats = Vec::new();
    for coord in shape.coords() {
        let model = VarStore::for_training()?;
        let slice = coord.index(SLICE);
        let shared = weights[0].local(coord)?;
        assert_eq!(shared.compute, Some(Held::entire(DIMS[1])));
        assert_eq!(shared.storage, shared.gradient);
        assert_eq!(shared.storage.is_some(), slice + 1 == slices);
        let gate = weights[1].local(coord)?;
        assert_eq!(gate.gradient, Some(Held::entire(DIMS[2])));
        if slices == 2 {
            let start = slice as usize;
            assert_eq!(
                gate.storage,
                Some(Held::new(DIMS[2], [(1, start..start + 1), (1, start + 2..start + 3)])?)
            );
            assert_eq!(
                gate.compute,
                Some(Held::new(DIMS[2], [(0, if slice == 0 { 0..2 } else { 2..5 })])?)
            );
        }
        assert!(weights[3].local(coord)?.gradient.is_none());
        for (index, weight) in weights.iter().enumerate() {
            weight
                .load(coord, &model, async |held| {
                    assert!(index != 0 || slice + 1 == slices);
                    let whole = wave(held.whole(), 1.4 + index as f64);
                    TensorMut::from_slice(&part(&whole, held), &held.dims())
                })
                .await?;
        }
        assert!(!model.get("down")?.requires_grad());
        assert!(model.get("gate")?.requires_grad());
        assert_eq!(model.contains("scale")?, shared.storage.is_some());
        let state = VarStore::new();
        // With beta1 = 0 the first moment is exactly the last window's mean gradient.
        let config = AdamWConfig {
            beta1: 0.,
            ..config::<f64>()
        };
        let adam = AdamW::new_typed(model.parameters(), config, builder::<f64>(&state)).await?;
        assert!(adam.moments("down").is_err());
        assert_eq!(adam.moments("scale").is_ok(), shared.storage.is_some());
        seats.push(mesh::Seat::new(coord, model, state, adam)?);
    }
    if slices == 2 {
        // The two stores hold equal shapes of gate but disjoint global columns.
        let mut swapped = plan.values()[2].label.clone();
        let pieces = Arc::new(PieceMap::new(WIDTH, 1, &[1, 2, 3], &[1, 0, 1, 0], 2)?);
        swapped.layout = swapped.layout.across(SLICE, Spread::Shard { tensor_axis: 1, pieces })?;
        let wrong = VarStore::for_training()?;
        let part = mesh::held(&swapped, MeshCoord::ORIGIN)?;
        wrong.insert_parameter("gate", TensorMut::from_slice(&[0f64; 10], &part.dims())?)?;
        // A local tensor of the right shape, without ranges, denotes a whole value.
        let bind = || mesh::inputs::<[_; 5]>(&plan, MeshCoord::ORIGIN, &wrong, |_| Ok(None)).unwrap_err();
        let refused = bind();
        assert_eq!(exit_status(&refused), 78, "{refused:#}");
        assert!(refused.to_string().contains("wrong ranges of gate"), "{refused:#}");
        wrong.declare_held("gate", part)?;
        let refused = bind();
        assert_eq!(exit_status(&refused), 78, "{refused:#}");
        assert!(refused.to_string().contains("wrong ranges of gate"), "{refused:#}");

        let aliased = VarStore::for_training()?;
        aliased.insert_parameter("shared", TensorMut::from_slice(&[0f64; 10], &[5, 2])?)?;
        aliased.alias("gate", "shared")?;
        let coord = MeshCoord::ORIGIN;
        let refused = mesh::inputs::<[_; 5]>(&plan, coord, &aliased, |_| Ok(None)).unwrap_err();
        assert_eq!(exit_status(&refused), 78, "{refused:#}");
        assert!(
            refused
                .to_string()
                .contains(&format!("input 2 at {coord}: gate is not a canonical name")),
            "{refused:#}"
        );
    }
    let mut trainer = mesh::Trainer::new(&world, seats, &samples, 0, mesh::Position::default())?;
    world.start().await?;
    let outputs = std::cell::RefCell::new(Vec::new());
    let x = tensor::<f64>(&wave(DIMS[0], 0.4), DIMS[0])?;
    let each = async |at: &mesh::At<'_, f64>| {
        let inputs = at.inputs(|_| Ok(Some(x.clone())))?;
        let run = follow(
            &plan,
            at.coord(),
            at.pass(),
            &Device::Cpu,
            world.exchange(),
            inputs,
            block,
        )
        .await?;
        let output = run.outputs()[0].clone().unwrap();
        outputs.borrow_mut().push(read::<f64>(&output)?);
        at.backward(run, [Some(output)], 0).await
    };
    let until = mesh::Position {
        version: 2,
        cursor: 2 * SAMPLES as u64,
    };
    while let Some(step) = trainer.step(until, &plan, &each).await? {
        assert_eq!(step.verdict, mesh::Decision::Commit);
    }
    assert_eq!(trainer.position(), until);
    world.finish().await?;
    Ok((outputs.into_inner(), trainer.into_seats()))
}

#[clumsy_compute_macros::test]
async fn the_placement_returns_gradients_and_steps_only_the_owners() -> Result<()> {
    let (whole, owner) = placed_block(1).await?;
    let (outputs, slices) = placed_block(2).await?;
    let close = |seen: &[f64], expected: &[f64]| {
        assert_eq!(seen.len(), expected.len());
        for (a, b) in seen.iter().zip(expected) {
            assert!((a - b).abs() <= 1e-12, "{a} vs {b}");
        }
    };
    assert_eq!((whole.len(), outputs.len()), (2, 4));
    assert_ne!(whole[0], whole[1]);
    for (at, output) in outputs.iter().enumerate() {
        close(output, &whole[at / 2]);
    }
    for seat in &slices {
        for p in seat.optimizer().parameters().iter() {
            let (name, held) = (p.name(), p.variable().held().unwrap());
            let value = read::<f64>(p.variable().tensor())?;
            let expected = read::<f64>(&owner[0].model().get(name)?)?;
            close(&value, &part(&expected, held));
            if name == "down" {
                assert_eq!(value, part(&wave(DIMS[4], 4.4), held));
                assert_eq!(seat.optimizer().parameter_update_count(name)?, 0);
                continue;
            }
            assert_eq!(seat.optimizer().parameter_update_count(name)?, 2);
            let (gradient, second) = seat.optimizer().moments(name)?;
            let (expected, squared) = owner[0].optimizer().moments(name)?;
            assert!(read::<f64>(gradient)?.iter().any(|v| *v != 0.));
            close(&read::<f64>(gradient)?, &part(&read::<f64>(expected)?, held));
            close(&read::<f64>(second)?, &part(&read::<f64>(squared)?, held));
        }
    }
    Ok(())
}

/// A store that holds `held` of each whole value in `wholes`, and says so.
fn holder<T: Real>(wholes: &[(&str, Vec<f64>, Held)]) -> Result<VarStore> {
    let store = VarStore::new();
    for (name, values, held) in wholes {
        let values: Vec<T> = part(values, held).into_iter().map(T::of).collect();
        store.insert_parameter(name, TensorMut::from_slice(&values, &held.dims())?)?;
        store.declare_held(name, held.clone())?;
    }
    Ok(store)
}

/// What an optimizer wrote of itself into `state`.
fn record(state: &VarStore) -> BTreeMap<String, Rc<str>> {
    state.metadata().clone()
}

const STEPS: usize = 5;

// These tiny projections split a single BNB8 block. Choose dense moments on every holder.
async fn dense_adam<T: Real>(model: &VarStore, state: &VarStore) -> Result<AdamW<T>> {
    let options = AdamWOptions {
        moments: MomentPolicy::Dense,
        ..Default::default()
    };
    AdamW::new_with_options(
        model.parameters(),
        config(),
        StepSchedules::default(),
        options,
        builder::<T>(state),
    )
    .await
}

/// AdamW over the parts of a value against AdamW over all of it, with the same cotangents.
async fn the_parts_take_the_steps_of_the_whole<T: Real>() -> Result<()> {
    let whole = [6, 4];
    let weights = wave(&whole, 0.4);
    // Two holders: one lists rows that are apart, and one a run inside them.
    let cuts = [
        Held::entire(&whole),
        Held::new(&whole, [(0, 0..2), (0, 4..6)])?,
        Held::new(&whole, [(0, 2..3), (0, 3..4)])?,
    ];
    let mut stores = Vec::new();
    for held in &cuts {
        let model = holder::<T>(&[("weight", weights.clone(), held.clone())])?;
        let state = VarStore::new();
        let adam = dense_adam::<T>(&model, &state).await?;
        stores.push((model, state, adam));
    }
    for step in 0..STEPS {
        // A cotangent that is zero in a row now and then, as a mesh sends zeros and not nothing.
        let mut cotangent = wave(&whole, 1.3 + step as f64);
        cotangent[4 * (step % whole[0])..][..4].fill(0.);
        for ((_, _, adam), held) in stores.iter_mut().zip(&cuts) {
            let cotangent = tensor::<T>(&part(&cotangent, held), &held.dims())?;
            assert_eq!(adam.step_with(async |_| Ok(Some(cotangent.clone()))).await?, 1);
        }
    }
    let (owner, owner_state, _) = &stores[0];
    let trained = read::<T>(&owner.get("weight")?)?;
    assert_ne!(trained, weights);
    for ((model, state, _), held) in stores.iter().zip(&cuts) {
        // An element is updated alone: a holder of a part has the bits the owner has there.
        let (seen, expected) = (read::<T>(&model.get("weight")?)?, part(&trained, held));
        let bits = |values: &[f64]| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&seen), bits(&expected), "{held:?}");
        // The record names the whole value, so every holder writes the same one.
        assert_eq!(record(state), record(owner_state), "{held:?}");
        // State is dense and is described as the parameter is.
        let moments: Vec<_> = (state.info().into_iter())
            .filter(|info| info.name.contains("moment"))
            .collect();
        assert_eq!(moments.len(), 2, "{moments:?}");
        for info in moments {
            assert_eq!((info.shape, info.held), (held.dims(), Some(held.clone())));
        }
    }

    // A record goes with a store that holds another part of the same values: the state of one
    // holder under the record of another is taken up again.
    let (model, state, _) = &stores[1];
    let (_, other, _) = &stores[2];
    let resumed = VarStore::from_safetensors(&state.to_safetensors().await?, Device::Cpu, LoadMode::Inference).await?;
    for (key, value) in record(other) {
        resumed.put_metadata(key, value.to_string())?;
    }
    let adam = AdamW::<T>::new_typed(model.parameters(), config(), builder::<T>(&resumed)).await?;
    assert_eq!(adam.step_count()?, STEPS as u64);
    // A record of a value of other dims is refused, although the tensors have one shape.
    let taller = Held::new(&[8, 4], [(0, 0..2), (0, 4..6)])?;
    let model = holder::<T>(&[("weight", wave(&[8, 4], 0.4), taller)])?;
    assert!(
        AdamW::<T>::new_typed(model.parameters(), config(), builder::<T>(&resumed))
            .await
            .is_err()
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn adamw_on_the_parts_of_a_value_is_adamw_on_the_whole() -> Result<()> {
    the_parts_take_the_steps_of_the_whole::<f64>().await?;
    the_parts_take_the_steps_of_the_whole::<f32>().await
}

#[clumsy_compute_macros::test]
async fn placement_of_whole_inputs_preserves_bnb8_and_optimizer_exclusions() -> Result<()> {
    let shape = MeshShape::ONE;
    let world = World::enter(shape, &Device::Cpu).await?;
    let labels = labels(
        shape,
        &Arc::new(PieceMap::whole(SAMPLES)),
        &Arc::new(PieceMap::whole(INNER)),
        DType::F32,
    );
    let plan = Rc::new(dry_run(shape, replicated(&labels), block).await?);
    world.agree(&plan).await?;
    let mut unknown = replicated(&labels);
    unknown[1].binding.as_mut().unwrap().name = "missing".into();
    let unknown = dry_run(shape, unknown, block).await?;

    let model = VarStore::for_training()?;
    for input in 1..5 {
        let values: Vec<f32> = wave(DIMS[input], 0.4 + input as f64)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        model.insert_parameter(NAMES[input], TensorMut::from_slice(&values, DIMS[input])?)?;
    }
    let before = |name| read::<f32>(&model.get(name)?);
    let (scale, gate) = (before("scale")?, before("gate")?);
    let mut parameters = model.parameters();
    parameters.exclude_names(&["scale"])?;
    let state = VarStore::new();
    let adam = AdamW::new_typed(parameters, config(), builder::<f32>(&state)).await?;
    let coord = MeshCoord::ORIGIN;
    let bad = mesh::inputs::<[_; 5]>(&unknown, coord, &model, |_| Ok(None)).unwrap_err();
    assert_eq!(exit_status(&bad), 78, "{bad:#}");
    assert!(
        bad.to_string()
            .contains(&format!("input 1 at {coord}: unknown parameter missing")),
        "{bad:#}"
    );
    let seat = mesh::Seat::new(MeshCoord::ORIGIN, model, state, adam)?;
    let mut trainer = mesh::Trainer::new(&world, vec![seat], &labels[0], 0, mesh::Position::default())?;
    world.start().await?;
    let x = tensor::<f32>(&wave(DIMS[0], 0.4), DIMS[0])?;
    let each = async |at: &mesh::At<'_, f32>| {
        let transient = at
            .inputs::<[_; 5]>(|_| anyhow::bail!("sample read failed"))
            .unwrap_err();
        assert_eq!(exit_status(&transient), 1, "{transient:#}");
        let inputs = at.inputs(|_| Ok(Some(x.clone())))?;
        let run = follow(
            &plan,
            at.coord(),
            at.pass(),
            &Device::Cpu,
            world.exchange(),
            inputs,
            block,
        )
        .await?;
        let seed = run.outputs()[0].clone();
        at.backward(run, [seed], 0).await
    };
    let until = mesh::Position {
        version: 1,
        cursor: SAMPLES as u64,
    };
    assert_eq!(
        trainer.step(until, &plan, each).await?.unwrap().verdict,
        mesh::Decision::Commit
    );
    let seat = &trainer.seats()[0];
    assert!(seat.optimizer().encoded_moments("gate").is_ok());
    assert_eq!(seat.optimizer().parameter_update_count("gate")?, 1);
    assert_ne!(read::<f32>(&seat.model().get("gate")?)?, gate);
    assert!(seat.optimizer().encoded_moments("scale").is_err());
    assert!(seat.optimizer().moments("scale").is_err());
    assert_eq!(seat.optimizer().parameter_update_count("scale")?, 0);
    assert_eq!(read::<f32>(&seat.model().get("scale")?)?, scale);
    world.finish().await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn bnb8_policy_and_block_boundaries_use_global_positions() -> Result<()> {
    let whole = [2, 768];
    let weights = wave(&whole, 0.4);
    let model = |held| holder::<f32>(&[("weight", weights.clone(), held)]);
    let columns = |range| Held::new(&whole, [(1, range)]);
    let options = AdamWOptions {
        moments: MomentPolicy::Bnb8 { min_elements: 1024 },
        ..Default::default()
    };
    let make = async |held, state: &VarStore, options| {
        AdamW::new_with_options(
            model(held)?.parameters(),
            config::<f32>(),
            StepSchedules::default(),
            options,
            builder::<f32>(state),
        )
        .await
    };

    // 512 local elements, but 1,536 in the parameter. The middle block of
    // each row is held here: two disjoint ranges of both codes and scales.
    let state = VarStore::new();
    let adam = make(columns(256..512)?, &state, options).await?;
    assert_eq!(adam.encoded_moments("weight")?.first_scale.numel(), 2);
    let full = VarStore::new();
    make(Held::entire(&whole), &full, options).await?;
    assert_eq!(record(&state), record(&full));
    let codes = Held::new(&[1536], [(0, 256..512), (0, 1024..1280)])?;
    let scales = Held::new(&[6], [(0, 1..2), (0, 4..5)])?;
    for info in state.info() {
        let expected = if info.dtype == DType::U8 { &codes } else { &scales };
        assert_eq!(info.held.as_ref(), Some(expected), "{}", info.name);
    }
    // Equal local shapes are not interchangeable on direct state lookup.
    assert!(make(columns(0..256)?, &state, options).await.is_err());

    // Even a multiple of 256 elements can contain pieces of different blocks.
    for (cut, options) in [(0..128, AdamWOptions::default()), (128..384, options)] {
        let state = VarStore::new();
        let error = make(columns(cut)?, &state, options).await.err().expect("split block");
        assert!(format!("{error:#}").contains("splits"), "{error:#}");
        assert!(state.is_empty() && state.metadata().is_empty());
    }
    let dense = AdamWOptions {
        moments: MomentPolicy::Bnb8 { min_elements: 1537 },
        ..options
    };
    let adam = make(columns(0..128)?, &VarStore::new(), dense).await?;
    assert!(adam.moments("weight").is_ok());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_checkpoint_goes_back_into_a_store_that_holds_the_same_part() -> Result<()> {
    let whole = [4, 4];
    let weights = wave(&whole, 0.4);
    let low = Held::new(&whole, [(0, 0..2)])?;
    let high = Held::new(&whole, [(0, 2..4)])?;
    let saved = holder::<f64>(&[("weight", weights.clone(), low.clone())])?;
    let bytes = saved.to_safetensors().await?;

    // A checkpoint says what it holds, and a store that is read from it says the same.
    let loaded = VarStore::from_safetensors(&bytes, Device::Cpu, LoadMode::Inference).await?;
    assert_eq!(loaded.info(), saved.info());
    assert_eq!(loaded.info()[0].held, Some(low.clone()));

    // The same part is restored. Another part is refused, although its tensor has the shape.
    let same = holder::<f64>(&[("weight", wave(&whole, 2.), low.clone())])?;
    same.restore_safetensors(&bytes).await?;
    assert_eq!(read::<f64>(&same.get("weight")?)?, part(&weights, &low));
    let other = holder::<f64>(&[("weight", weights.clone(), high.clone())])?;
    assert!(other.restore_safetensors(&bytes).await.is_err());
    assert_eq!(read::<f64>(&other.get("weight")?)?, part(&weights, &high));
    // So is a store that does not say what it holds.
    let plain = VarStore::new();
    plain.insert_parameter("weight", TensorMut::from_slice(&part(&weights, &low), &low.dims())?)?;
    assert!(plain.restore_safetensors(&bytes).await.is_err());

    // A value is described once, and as its tensor is.
    assert!(same.declare_held("weight", low).is_ok());
    assert!(same.declare_held("weight", high).is_err());
    assert!(plain.declare_held("weight", Held::entire(&whole)).is_err());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn an_optimizer_of_whole_values_refuses_a_part() -> Result<()> {
    let whole = [4, 4];
    let part = Held::new(&whole, [(1, 0..3)])?;
    let cut = holder::<f32>(&[("weight", wave(&whole, 0.4), part)])?;
    let entire = holder::<f32>(&[("weight", wave(&whole, 0.4), Held::entire(&whole))])?;

    let sgd = |model: &VarStore| {
        Sgd::<f32>::new_typed(model.parameters(), Default::default(), builder::<f32>(&VarStore::new()))
    };
    let refused = sgd(&cut).await.err().expect("SGD over a part");
    assert!(refused.to_string().contains("a part of a larger value"), "{refused:#}");
    sgd(&entire).await?;

    // Muon takes the matrices that are declared as such.
    let matrix = ParameterPolicy {
        geometry: ParameterGeometry::DenseMatrix,
        ..Default::default()
    };
    cut.declare_parameter_policy("weight", matrix)?;
    let muon = Muon::<f32>::new_typed(cut.parameters(), Default::default(), builder::<f32>(&VarStore::new()));
    let refused = muon.await.err().expect("Muon over a part");
    assert!(refused.to_string().contains("a part of a larger value"), "{refused:#}");

    // A norm is of whole values, whatever gradients came back.
    let none = clumsy_tensor::autograd::GradStore::new();
    let clipped = optim::clip_grad_norm(&cut.parameters(), &none, 1.0).await;
    let refused = clipped.err().expect("a norm over a part");
    assert!(refused.to_string().contains("a part of a larger value"), "{refused:#}");
    assert_eq!(
        optim::clip_grad_norm(&entire.parameters(), &none, 1.0).await?.norm(),
        0.0
    );
    Ok(())
}

/// What one coordinate of a program keeps: its part of the samples, its store and optimizer.
struct Seat<T> {
    coord: MeshCoord,
    samples: Tensor,
    model: VarStore,
    state: VarStore,
    adam: AdamW<T>,
    held: [Held; 5],
}

/// Train [`block`] on `mesh` for [`STEPS`] windows with every coordinate a task of this thread,
/// and give each coordinate's seat as it is left.
async fn trained<T: Real>(mesh: MeshShape, samples: &[usize], inner: &[usize]) -> Result<Vec<Seat<T>>> {
    let holders = |extent: u32| (0..extent).collect::<Vec<_>>();
    let (replicas, slices) = (mesh.extent(REPLICA), mesh.extent(SLICE));
    let samples = Arc::new(PieceMap::new(SAMPLES, 1, samples, &holders(replicas), replicas)?);
    let inner = Arc::new(PieceMap::new(INNER, 1, inner, &holders(slices), slices)?);
    let labels = labels(mesh, &samples, &inner, T::DTYPE);
    let declared = replicated(&labels);
    let plan: Rc<SemanticPlan> = Rc::new(dry_run(mesh, declared, block).await?);

    let mut seats = Vec::new();
    for coord in mesh.coords() {
        let held = [0, 1, 2, 3, 4].map(|input| clumsy_nn::mesh::held(&labels[input], coord).unwrap());
        let wholes: Vec<_> = (1..5)
            .map(|input| (NAMES[input], wave(DIMS[input], 0.4 + input as f64), held[input].clone()))
            .collect();
        let model = holder::<T>(&wholes)?;
        let state = VarStore::new();
        let adam = dense_adam::<T>(&model, &state).await?;
        let samples = tensor::<T>(&part(&wave(DIMS[0], 0.4), &held[0]), &held[0].dims())?;
        seats.push(Seat {
            coord,
            samples,
            model,
            state,
            adam,
            held,
        });
    }
    let exchange: Rc<dyn Exchange> = Rc::new(LocalExchange::new());
    for pass in 0..STEPS as u64 {
        let step = async |seat: &mut Seat<T>| -> Result<()> {
            let inputs = mesh::inputs(&plan, seat.coord, &seat.model, |_| Ok(Some(seat.samples.clone())))?;
            let run = follow(&plan, seat.coord, pass, &Device::Cpu, exchange.clone(), inputs, block).await?;
            // The loss is half the square of the output, so its cotangent is the output.
            let output = run.outputs()[0].clone().expect("every coordinate has its samples");
            let cotangents = run.backward([Some(output)]).await?;
            let of = |name: &str| {
                (0..plan.inputs())
                    .find(|&i| plan.binding(i).is_some_and(|b| &*b.name == name))
                    .unwrap()
            };
            // What the mesh sends back is handed on as it is, zeros too.
            let taken = (seat.adam)
                .step_with(async |parameter| Ok(cotangents[of(parameter.name())].clone()))
                .await?;
            assert_eq!(taken, 4);
            Ok(())
        };
        try_join_all(seats.iter_mut().map(step)).await?;
    }
    Ok(seats)
}

#[clumsy_compute_macros::test]
async fn the_coordinates_of_a_mesh_train_what_a_world_of_one_trains() -> Result<()> {
    let one = trained::<f64>(MeshShape::new(1, 1, 1)?, &[], &[]).await?;
    let six = trained::<f64>(MeshShape::new(3, 1, 2)?, &[1, 3], &[2]).await?;
    assert_eq!((one.len(), six.len()), (1, 6));
    let alone = &one[0];
    let mut apart: f64 = 0.;
    for seat in &six {
        for input in 1..5 {
            // A World of one holds every value whole, and the mesh holds parts of some.
            assert_eq!(alone.held[input], Held::entire(DIMS[input]));
            assert_eq!(seat.held[input].is_cut(), CUT[input].is_some());
            let whole = read::<f64>(&alone.model.get(NAMES[input])?)?;
            let expected = part(&whole, &seat.held[input]);
            let seen = read::<f64>(&seat.model.get(NAMES[input])?)?;
            assert_eq!(seen.len(), expected.len());
            for (seen, expected) in seen.iter().zip(&expected) {
                // A distance that is not a number stays one: `f64::max` would drop it.
                let further = (seen - expected).abs() / expected.abs().max(1.);
                if further.is_nan() || further > apart {
                    apart = further;
                }
            }
        }
        // One record, whichever part of the values a coordinate holds.
        assert_eq!(record(&seat.state), record(&alone.state), "{:?}", seat.coord);
        assert_eq!(seat.adam.step_count()?, STEPS as u64);
    }
    // The sums of a mesh are added in another order than one owner adds them.
    assert!(apart <= 1e-12, "the parameters are {apart} apart");
    // The values moved: what is compared is not what they began as.
    let began = wave(DIMS[2], 2.4);
    assert_ne!(read::<f64>(&alone.model.get(NAMES[2])?)?, began);

    // The F32 record must also agree between the world of one and the mesh.
    let one = trained::<f32>(MeshShape::new(1, 1, 1)?, &[], &[]).await?;
    let six = trained::<f32>(MeshShape::new(3, 1, 2)?, &[1, 3], &[2]).await?;
    for seat in &six {
        assert_eq!(record(&seat.state), record(&one[0].state), "{:?}", seat.coord);
    }
    Ok(())
}

#[test]
fn a_label_says_what_a_coordinate_holds() {
    let mesh = MeshShape::new(3, 1, 2).unwrap();
    let samples = Arc::new(PieceMap::new(SAMPLES, 1, &[1, 3], &[0, 1, 2], 3).unwrap());
    let inner = Arc::new(PieceMap::new(INNER, 1, &[2], &[0, 1], 2).unwrap());
    let labels = labels(mesh, &samples, &inner, DType::F64);
    let at = |replica, slice| MeshCoord::new(replica, 0, slice);
    let held = |input: usize, coord| clumsy_nn::mesh::held(&labels[input], coord).unwrap();
    // The samples are cut along the replicas, whichever slice asks.
    assert_eq!(held(0, at(1, 0)), Held::new(DIMS[0], [(0, 1..3)]).unwrap());
    assert_eq!(held(0, at(1, 1)), held(0, at(1, 0)));
    // A copy is all of the value, and a shard along the slices is the same in every replica.
    assert_eq!(held(1, at(2, 1)), Held::entire(DIMS[1]));
    assert_eq!(held(4, at(0, 1)), Held::new(DIMS[4], [(1, 2..5)]).unwrap());
    assert_eq!(held(4, at(2, 1)), held(4, at(0, 1)));

    // A pinned value lives on its submesh only.
    let pinned = ValueLabel {
        layout: MeshLayout::at(mesh, MeshCoord::ORIGIN)
            .unwrap()
            .across(REPLICA, Spread::Replica)
            .unwrap(),
        ..labels[1].clone()
    };
    assert_eq!(mesh::held(&pinned, at(0, 0)).unwrap(), Held::entire(DIMS[1]));
    assert!(mesh::held(&pinned, at(0, 1)).is_err());
    // Nor is a coordinate outside the mesh one that holds anything.
    assert!(clumsy_nn::mesh::held(&labels[1], at(3, 0)).is_err());
}
