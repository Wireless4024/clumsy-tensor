//! Stores that hold a part of their values, and the optimizers over them.
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;

use clumsy_nn::*;
use clumsy_tensor::StorageFormat;
use clumsy_tensor::mesh::{
    Declared,
    Exchange,
    LocalExchange,
    MeshAxis,
    MeshCoord,
    MeshLayout,
    MeshShape,
    MeshValue,
    PieceMap,
    RegionOutput,
    SemanticPlan,
    Spread,
    ValueLabel,
    dry_run,
    follow,
};
use clumsy_tensor::optim::OptimizerElement;
use futures_util::future::try_join_all;
use serde::Serialize;
use serde::de::DeserializeOwned;

/// A working element type of an optimizer that the tests read as `f64`.
trait Real: OptimizerElement + Serialize + DeserializeOwned {
    fn of(value: f64) -> Self;
    fn wide(self) -> f64;
}
impl Real for f64 {
    fn of(value: f64) -> Self {
        value
    }
    fn wide(self) -> f64 {
        self
    }
}
impl Real for f32 {
    fn of(value: f64) -> Self {
        value as f32
    }
    fn wide(self) -> f64 {
        self.into()
    }
}

/// The elements of a whole value of dims `whole`, in row-major order: a wave that no two
/// values share.
fn wave(whole: &[usize], phase: f64) -> Vec<f64> {
    let count: usize = whole.iter().product();
    (0..count).map(|at| (0.37 * at as f64 + phase).sin() * 0.5).collect()
}

/// The elements `held` lists of the whole `values`, in the order its tensor lists them.
fn part(values: &[f64], held: &Held) -> Vec<f64> {
    let whole = held.whole();
    let listed = |at: usize| {
        // The index of the element along each axis, from its place in row-major order.
        let mut rest = at;
        let mut index = vec![0; whole.len()];
        for (axis, extent) in whole.iter().enumerate().rev() {
            index[axis] = rest % extent;
            rest /= extent;
        }
        (held.cuts().iter()).all(|cut| cut.ranges().any(|range| range.contains(&index[cut.axis()])))
    };
    (values.iter().enumerate())
        .filter(|(at, _)| listed(*at))
        .map(|(_, value)| *value)
        .collect()
}

fn tensor<T: Real>(values: &[f64], dims: &[usize]) -> Result<Tensor> {
    let values: Vec<T> = values.iter().map(|value| T::of(*value)).collect();
    Tensor::from_vec(values, dims)
}

fn read<T: Real>(value: &Tensor) -> Result<Vec<f64>> {
    Ok(value.as_slice::<T>()?.iter().map(|value| value.wide()).collect())
}

fn builder<T: Real>(state: &VarStore) -> VarBuilder {
    VarBuilder::from_store(state.clone(), T::DTYPE, Device::Cpu).pp("optimizer")
}

fn config<T: Real>() -> AdamWConfig<T> {
    AdamWConfig {
        learning_rate: T::of(1e-2),
        weight_decay: T::of(1e-2),
        ..Default::default()
    }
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
        let adam = AdamW::<T>::new_typed(model.parameters(), config(), builder::<T>(&state)).await?;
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
async fn a_value_that_is_described_keeps_dense_moments() -> Result<()> {
    let whole = [300, 4];
    let weights = wave(&whole, 0.4);
    let moments = |state: &VarStore| {
        let names = state.info().into_iter().map(|info| info.name.to_string());
        names
            .filter(|name| name.contains("parameters.weight."))
            .collect::<Vec<_>>()
    };
    // A plain F32 value takes the compressed moments by default.
    let plain = VarStore::new();
    let values: Vec<f32> = weights.iter().map(|value| *value as f32).collect();
    plain.insert_parameter("weight", TensorMut::from_slice(&values, &whole)?)?;
    let state = VarStore::new();
    AdamW::<f32>::new_typed(plain.parameters(), config(), builder::<f32>(&state)).await?;
    assert!(moments(&state).iter().any(|name| name.ends_with("first_codes")));

    // A described value has dense ones, held whole or in part, and its holders write one record.
    let mut records = Vec::new();
    for held in [Held::entire(&whole), Held::new(&whole, [(0, 100..300)])?] {
        let model = holder::<f32>(&[("weight", weights.clone(), held.clone())])?;
        let state = VarStore::new();
        AdamW::<f32>::new_typed(model.parameters(), config(), builder::<f32>(&state)).await?;
        let names = moments(&state);
        assert!(names.iter().any(|name| name.ends_with("first_moment")), "{names:?}");
        assert!(!names.iter().any(|name| name.ends_with("first_codes")), "{names:?}");
        records.push(record(&state));

        // Asking for the compressed moments by name is refused.
        let options = AdamWOptions {
            moments: MomentPolicy::Bnb8 { min_elements: 0 },
            ..Default::default()
        };
        let state = VarStore::new();
        let asked = AdamW::<f32>::new_with_options(
            model.parameters(),
            config(),
            StepSchedules::default(),
            options,
            builder::<f32>(&state),
        );
        let refused = asked.await.err().expect("compressed moments of a described value");
        assert!(refused.to_string().contains("dense moments"), "{refused:#}");
    }
    assert_eq!(records[0], records[1]);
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
    Ok(())
}

const REPLICA: MeshAxis = MeshAxis::Replica;
const SLICE: MeshAxis = MeshAxis::Slice;
const SAMPLES: usize = 6;
const WIDTH: usize = 4;
const INNER: usize = 5;
/// The whole dims of the inputs of [`block`]: the samples, then what is trained.
const DIMS: [&[usize]; 5] = [
    &[SAMPLES, WIDTH],
    &[WIDTH],
    &[INNER, WIDTH],
    &[INNER, WIDTH],
    &[WIDTH, INNER],
];
/// The tensor axis each trained input is cut on along the slices, if it is cut.
const CUT: [Option<usize>; 5] = [None, None, Some(0), Some(0), Some(1)];
const NAMES: [&str; 5] = ["samples", "scale", "gate", "up", "down"];

/// `down(silu(gate(h)) * up(h)) + h` with `h = x * scale`: the gate and up weights are cut by
/// output row and the down weight by input column.
async fn block([x, scale, gate, up, down]: [MeshValue; 5]) -> anyhow::Result<[RegionOutput; 1]> {
    let hidden = x.mul(&scale).await?;
    let gated = hidden.linear(&gate).await?.silu().await?;
    let inner = gated.mul(&hidden.linear(&up).await?).await?;
    let sum = inner.linear_partial(&down).await?.all_reduce(SLICE).await?;
    Ok([sum.add(&hidden).await?.into()])
}

/// The labels of the inputs of [`block`] on `mesh`: the replicas hold the samples by
/// `samples` and a copy of what is trained, and the slices hold the inner axis by `inner`.
fn labels(mesh: MeshShape, samples: &Arc<PieceMap>, inner: &Arc<PieceMap>, dtype: DType) -> [ValueLabel; 5] {
    core::array::from_fn(|input| {
        let (along_replica, along_slice) = match (input, CUT[input]) {
            (0, _) => {
                let pieces = samples.clone();
                (Spread::Shard { tensor_axis: 0, pieces }, Spread::Replica)
            }
            (_, Some(tensor_axis)) => {
                let pieces = inner.clone();
                (Spread::Replica, Spread::Shard { tensor_axis, pieces })
            }
            (_, None) => (Spread::Replica, Spread::Replica),
        };
        let layout = MeshLayout::at(mesh, MeshCoord::ORIGIN).unwrap();
        let layout = layout.across(SLICE, along_slice).unwrap();
        ValueLabel {
            layout: layout.across(REPLICA, along_replica).unwrap(),
            dims: DIMS[input].into(),
            format: StorageFormat::Dense(dtype),
        }
    })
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
    let declared = labels.clone().map(|label| Declared { label, tracked: true });
    let plan: Rc<SemanticPlan> = Rc::new(dry_run(mesh, declared, block).await?);

    let mut seats = Vec::new();
    for coord in mesh.coords() {
        let held = [0, 1, 2, 3, 4].map(|input| clumsy_nn::mesh::held(&labels[input], coord).unwrap());
        let wholes: Vec<_> = (1..5)
            .map(|input| (NAMES[input], wave(DIMS[input], 0.4 + input as f64), held[input].clone()))
            .collect();
        let model = holder::<T>(&wholes)?;
        let state = VarStore::new();
        let adam = AdamW::<T>::new_typed(model.parameters(), config(), builder::<T>(&state)).await?;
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
            let mut inputs = vec![Some(seat.samples.clone())];
            for name in &NAMES[1..] {
                inputs.push(Some(seat.model.get(name)?));
            }
            let inputs = <[Option<Tensor>; 5]>::try_from(inputs).expect("five inputs");
            let run = follow(&plan, seat.coord, pass, &Device::Cpu, exchange.clone(), inputs, block).await?;
            // The loss is half the square of the output, so its cotangent is the output.
            let output = run.outputs()[0].clone().expect("every coordinate has its samples");
            let cotangents = run.backward([Some(output)]).await?;
            let of = |name: &str| NAMES.iter().position(|known| *known == name).expect("a trained input");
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

    // In F32 moments that were dense only where a value is cut would give the World of one,
    // which holds every value whole, another record than the mesh. A described value has dense
    // ones wherever it is held, so the records of the two worlds are one.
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

    // A value that lives at one slice is not one that every coordinate holds.
    let pinned = ValueLabel {
        layout: MeshLayout::at(mesh, MeshCoord::ORIGIN)
            .unwrap()
            .across(REPLICA, Spread::Replica)
            .unwrap(),
        ..labels[1].clone()
    };
    let refused = clumsy_nn::mesh::held(&pinned, at(0, 0)).unwrap_err();
    assert!(refused.to_string().contains("every coordinate holds"), "{refused:#}");
    // Nor is a coordinate outside the mesh one that holds anything.
    assert!(clumsy_nn::mesh::held(&labels[1], at(3, 0)).is_err());
}
