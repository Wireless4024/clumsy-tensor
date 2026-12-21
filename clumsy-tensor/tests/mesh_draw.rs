//! Draws: random values addressed by seed, site, stream and global element index.

use std::rc::Rc;
use std::sync::Arc;

use clumsy_compute::rng;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::mesh::{
    Cause,
    Declared,
    Distribution,
    DrawFault,
    DrawKey,
    LocalExchange,
    MeshAxis,
    MeshCoord,
    MeshLayout,
    MeshShape,
    MeshValue,
    OpClass,
    PieceMap,
    PieceSet,
    ReduceKind,
    Refusal,
    RegionOutput,
    SemanticPlan,
    Spread,
    ValueLabel,
    adjoint,
    compose,
    dry_run,
    follow,
    normal,
    uniform,
};
use clumsy_tensor::operation::shape::cat;
use clumsy_tensor::{
    DType,
    Device,
    Error,
    Result,
    Rng,
    StorageFormat,
    Tensor,
};
use futures_util::future::try_join;

const SLICE: MeshAxis = MeshAxis::Slice;
const PASS: u64 = 3;
const KEY: DrawKey = DrawKey {
    seed: 20_261_221,
    site: 5,
    stream: 3,
};
const UNIT: Distribution = Distribution::Uniform { min: 0., max: 1. };

fn two() -> MeshShape {
    MeshShape::new(1, 1, 2).unwrap()
}

fn at(slice: u32) -> MeshCoord {
    MeshCoord::new(0, 0, slice)
}

fn label(layout: MeshLayout, dims: &[usize], dtype: DType) -> ValueLabel {
    ValueLabel {
        layout,
        dims: dims.into(),
        format: StorageFormat::Dense(dtype),
    }
}

/// Along the slices of a mesh of two.
fn over(spread: Spread) -> MeshLayout {
    let layout = MeshLayout::at(two(), MeshCoord::ORIGIN).unwrap();
    layout.across(SLICE, spread).unwrap()
}

fn shard(tensor_axis: usize, pieces: &Arc<PieceMap>) -> Spread {
    Spread::Shard {
        tensor_axis,
        pieces: pieces.clone(),
    }
}

fn refusal(error: &Error) -> &Refusal {
    error.downcast_ref().expect("a refusal")
}

/// The words of block `index` of the stream `key` addresses, by the scalar generator.
fn words(key: DrawKey, index: u64) -> [u32; 4] {
    let derived = rng::block(key.seed, u64::from_be_bytes(*b"meshdraw"), key.site);
    rng::block(rng::join(derived[0], derived[1]), key.stream, index)
}

/// Element `index` of the uniform draw over `[0, 1)` that `key` addresses.
fn unit_f64(key: DrawKey, index: u64) -> f64 {
    let (words, lane) = (words(key, index / 2), (index % 2) as usize);
    rng::uniform_f64(rng::join(words[2 * lane], words[2 * lane + 1]))
}

fn unit_f32(key: DrawKey, index: u64) -> f32 {
    rng::uniform_f32(words(key, index / 4)[(index % 4) as usize])
}

/// The global row-major index of every element `coord` holds of `label`, in the row-major order
/// of its local tensor.
fn held_indices(label: &ValueLabel, coord: MeshCoord) -> Vec<u64> {
    let local = label.local_dims(coord).expect("the value lives here");
    let mut sets: Vec<Option<PieceSet>> = vec![None; local.len()];
    for axis in MeshAxis::ALL {
        if let Some(Spread::Shard { tensor_axis, .. }) = label.layout.spread(axis) {
            sets[*tensor_axis] = label.layout.piece_set(axis, coord);
        }
    }
    let count: usize = local.iter().product();
    let global = |flat: usize| {
        let (mut rest, mut index, mut stride) = (flat, 0, 1);
        for axis in (0..local.len()).rev() {
            let at = rest % local[axis];
            rest /= local[axis];
            let at = sets[axis].as_ref().map_or(at, |set| set.to_global(at).unwrap());
            index += at as u64 * stride;
            stride *= label.dims[axis] as u64;
        }
        index
    };
    (0..count).map(global).collect()
}

async fn f64s(tensor: &Tensor) -> Result<Vec<f64>> {
    Ok(tensor.contiguous().await?.as_slice::<f64>()?.to_vec())
}

async fn f32s(tensor: &Tensor) -> Result<Vec<f32>> {
    Ok(tensor.contiguous().await?.as_slice::<f32>()?.to_vec())
}

/// The bits of every element, whatever the element type.
async fn bits(tensor: &Tensor) -> Result<Vec<u64>> {
    Ok(match tensor.dtype() {
        DType::F64 => f64s(tensor).await?.into_iter().map(f64::to_bits).collect(),
        DType::F32 => f32s(tensor)
            .await?
            .into_iter()
            .map(|value| value.to_bits().into())
            .collect(),
        _ => {
            let wide = f32s(&tensor.to_dtype(DType::F32).await?).await?;
            wide.into_iter().map(|value| value.to_bits().into()).collect()
        }
    })
}

/// The pieces one holder has of a whole tensor.
async fn held(whole: &Tensor, tensor_axis: usize, pieces: &PieceMap, holder: u32) -> Result<Tensor> {
    let parts = pieces
        .held_by(holder)
        .ranges()
        .map(|(global, _)| whole.narrow(tensor_axis, global.start, global.len()))
        .collect::<Result<Vec<_>>>()?;
    cat(&parts[..], tensor_axis).await
}

/// The row of a region that draws one value and hands it out.
async fn row(mesh: MeshShape, key: DrawKey, label: &ValueLabel, distribution: Distribution) -> Result<SemanticPlan> {
    dry_run(mesh, [], async |[]: [MeshValue; 0]| one(key, label, distribution).await).await
}

async fn one(key: DrawKey, label: &ValueLabel, distribution: Distribution) -> Result<[RegionOutput; 1]> {
    let value = match distribution {
        Distribution::Uniform { min, max } => uniform(key, label.clone(), min, max).await?,
        Distribution::Normal { mean, std } => normal(key, label.clone(), mean, std).await?,
    };
    Ok([value.into()])
}

/// What one coordinate draws, alone: no draw waits for another coordinate.
async fn drawn(
    mesh: MeshShape,
    coord: MeshCoord,
    key: DrawKey,
    label: &ValueLabel,
    distribution: Distribution,
) -> Result<Option<Tensor>> {
    let plan = Rc::new(row(mesh, key, label, distribution).await?);
    let exchange = Rc::new(LocalExchange::new());
    let region = async |[]: [MeshValue; 0]| one(key, label, distribution).await;
    let run = follow(&plan, coord, PASS, &Device::Cpu, exchange, [], region).await?;
    let [local] = run.into_outputs();
    Ok(local)
}

/// The whole value one owner of everything draws.
async fn whole(key: DrawKey, dims: &[usize], dtype: DType, distribution: Distribution) -> Result<Tensor> {
    let label = label(MeshLayout::world_of_one(), dims, dtype);
    let local = drawn(MeshShape::ONE, MeshCoord::ORIGIN, key, &label, distribution).await?;
    Ok(local.expect("one owner holds everything"))
}

#[clumsy_compute_macros::test]
async fn a_shard_draws_the_elements_it_holds() -> Result<()> {
    let map = |extent, cuts: &[usize], holders: &[u32]| Arc::new(PieceMap::new(extent, 1, cuts, holders, 2).unwrap());
    let cases: [(&[usize], usize, Arc<PieceMap>); 5] = [
        // Columns {0} and {4, 5} against {1, 2, 3}.
        (&[2, 6], 1, map(6, &[1, 4], &[0, 1, 0])),
        // Columns 4..8: indices 4..8 and 12..16, not eight in a row from 4.
        (&[2, 8], 1, map(8, &[4], &[0, 1])),
        // A middle axis: every held range is a block of three.
        (&[2, 5, 3], 1, map(5, &[2, 3], &[0, 1, 0])),
        // Rows {0, 2} against {1, 3}.
        (&[4, 3], 0, map(4, &[1, 2, 3], &[0, 1, 0, 1])),
        // Two pieces of one holder that meet.
        (&[2, 5], 1, map(5, &[1, 2, 4], &[0, 0, 1, 0])),
    ];
    for (dims, tensor_axis, pieces) in cases {
        for slice in 0..2 {
            let wide = label(over(shard(tensor_axis, &pieces)), dims, DType::F64);
            let indices = held_indices(&wide, at(slice));
            let local = drawn(two(), at(slice), KEY, &wide, UNIT).await?.unwrap();
            assert_eq!(*local.shape(), *wide.local_dims(at(slice)).unwrap());
            let expected: Vec<f64> = indices.iter().map(|&index| unit_f64(KEY, index)).collect();
            assert_eq!(f64s(&local).await?, expected, "{dims:?} at slice {slice}");

            let single = label(over(shard(tensor_axis, &pieces)), dims, DType::F32);
            let local = drawn(two(), at(slice), KEY, &single, UNIT).await?.unwrap();
            let expected: Vec<f32> = indices.iter().map(|&index| unit_f32(KEY, index)).collect();
            assert_eq!(f32s(&local).await?, expected, "{dims:?} at slice {slice}");
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn shards_along_two_mesh_axes_draw_their_own_elements() -> Result<()> {
    // Samples are cut along the replicas and features along the slices, so every coordinate
    // draws other numbers and none of them is told which.
    let mesh = MeshShape::new(2, 1, 2).unwrap();
    let rows = Arc::new(PieceMap::new(4, 1, &[1, 3], &[0, 1, 0], 2).unwrap());
    let columns = Arc::new(PieceMap::new(6, 1, &[1, 4], &[0, 1, 0], 2).unwrap());
    let origin = MeshLayout::at(mesh, MeshCoord::ORIGIN)?;
    // Which mesh axis cuts which tensor axis does not matter, nor the order they come in.
    let layouts = [
        origin
            .clone()
            .across(MeshAxis::Replica, shard(0, &rows))?
            .across(SLICE, shard(1, &columns))?,
        origin
            .across(MeshAxis::Replica, shard(1, &columns))?
            .across(SLICE, shard(0, &rows))?,
    ];
    for layout in layouts {
        let label = label(layout, &[4, 6], DType::F64);
        let mut seen = Vec::new();
        for (replica, slice) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let coord = MeshCoord::new(replica, 0, slice);
            let indices = held_indices(&label, coord);
            let local = drawn(mesh, coord, KEY, &label, UNIT).await?.unwrap();
            let expected: Vec<f64> = indices.iter().map(|&index| unit_f64(KEY, index)).collect();
            assert_eq!(f64s(&local).await?, expected);
            seen.extend(indices);
        }
        // Together they hold every element once.
        seen.sort_unstable();
        assert_eq!(seen, (0..24).collect::<Vec<u64>>());
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn long_runs_are_cut_from_the_whole_draw() -> Result<()> {
    // The first slice holds two runs of more than three hundred elements in each row of 701,
    // and over the three rows they start at every residue of the generator's blocks.
    let pieces = Arc::new(PieceMap::new(701, 1, &[1, 302, 304, 607], &[1, 0, 1, 0, 1], 2).unwrap());
    cut_from_the_whole(&[3, 701], &pieces).await?;
    // A whole draw that starts on a block, against short runs: the first slice's start on a
    // block and the second's inside one.
    let pieces = Arc::new(PieceMap::new(8, 1, &[1, 4], &[0, 1, 0], 2).unwrap());
    cut_from_the_whole(&[4, 8], &pieces).await
}

/// Each slice's shard along the last axis is the held pieces of what one owner draws.
async fn cut_from_the_whole(dims: &[usize], pieces: &Arc<PieceMap>) -> Result<()> {
    let distributions = [
        Distribution::Normal { mean: 0.5, std: 2. },
        Distribution::Uniform { min: -1., max: 3. },
    ];
    for dtype in [DType::F64, DType::F32, DType::BF16] {
        for distribution in distributions {
            let reference = whole(KEY, dims, dtype, distribution).await?;
            assert_eq!(reference.dtype(), dtype);
            let label = label(over(shard(1, pieces)), dims, dtype);
            for slice in 0..2 {
                let local = drawn(two(), at(slice), KEY, &label, distribution).await?.unwrap();
                let expected = held(&reference, 1, pieces, slice).await?;
                assert_eq!(*local.shape(), *expected.shape());
                assert_eq!(
                    bits(&local).await?,
                    bits(&expected).await?,
                    "{dtype:?} at slice {slice}"
                );
            }
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn the_address_is_the_seed_the_site_the_stream_and_the_index() -> Result<()> {
    let dims = [3, 5];
    let replica = label(over(Spread::Replica), &dims, DType::F64);
    let before = Rng::thread_default().position();
    let values = async |key| f64s(&drawn(two(), at(0), key, &replica, UNIT).await?.unwrap()).await;

    let drawn = values(KEY).await?;
    let expected: Vec<f64> = (0..15).map(|index| unit_f64(KEY, index)).collect();
    assert_eq!(drawn, expected);
    // Each part of the key selects other numbers, and a site is not a stream.
    let other = |seed, site, stream| values(DrawKey { seed, site, stream });
    assert_ne!(other(KEY.seed + 1, KEY.site, KEY.stream).await?, drawn);
    assert_ne!(other(KEY.seed, KEY.site + 1, KEY.stream).await?, drawn);
    assert_ne!(other(KEY.seed, KEY.site, KEY.stream + 1).await?, drawn);
    assert_ne!(other(KEY.seed, 1, 0).await?, other(KEY.seed, 0, 1).await?);

    // No generator moved, and none of the same seed gives these numbers.
    assert_eq!(Rng::thread_default().position(), before);
    let generator = Rng::new(KEY.seed);
    for _ in 0..=KEY.stream {
        let plain = generator.uniform(&dims, DType::F64, &Device::Cpu, 0., 1.).await?;
        assert_ne!(f64s(&plain.into_tensor()).await?, drawn);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn copies_of_a_replica_are_one_draw_and_a_pinned_value_has_one_holder() -> Result<()> {
    let dims = [4, 3];
    let bell = Distribution::Normal { mean: -1., std: 0.25 };
    let reference = bits(&whole(KEY, &dims, DType::F32, bell).await?).await?;
    let replica = label(over(Spread::Replica), &dims, DType::F32);
    for slice in 0..2 {
        let local = drawn(two(), at(slice), KEY, &replica, bell).await?.unwrap();
        assert_eq!(bits(&local).await?, reference);
    }
    let pinned = label(MeshLayout::at(two(), at(1))?, &dims, DType::F32);
    assert!(drawn(two(), at(0), KEY, &pinned, bell).await?.is_none());
    let local = drawn(two(), at(1), KEY, &pinned, bell).await?.unwrap();
    assert_eq!(bits(&local).await?, reference);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_draw_does_not_depend_on_the_draws_around_it() -> Result<()> {
    let dims = [2, 3];
    let first = DrawKey { site: 1, ..KEY };
    let second = DrawKey { site: 2, ..KEY };
    let pinned = label(MeshLayout::at(two(), at(0))?, &dims, DType::F64);
    let replica = label(over(Spread::Replica), &dims, DType::F64);
    // The second slice never draws the first site.
    let region = async |[]: [MeshValue; 0]| {
        let alone = uniform(first, pinned.clone(), 0., 1.).await?;
        let shared = uniform(second, replica.clone(), 0., 1.).await?;
        Ok([RegionOutput::from(alone), shared.into()])
    };
    let swapped = async |[]: [MeshValue; 0]| {
        let shared = uniform(second, replica.clone(), 0., 1.).await?;
        let alone = uniform(first, pinned.clone(), 0., 1.).await?;
        Ok([RegionOutput::from(alone), shared.into()])
    };
    let expected = f64s(&whole(second, &dims, DType::F64, UNIT).await?).await?;
    let exchange = Rc::new(LocalExchange::new());
    let plan = Rc::new(dry_run(two(), [], region).await?);
    for slice in 0..2 {
        let run = follow(&plan, at(slice), PASS, &Device::Cpu, exchange.clone(), [], region).await?;
        let [alone, shared] = run.into_outputs();
        assert_eq!(alone.is_some(), slice == 0);
        assert_eq!(f64s(&shared.unwrap()).await?, expected);
    }
    let plan = Rc::new(dry_run(two(), [], swapped).await?);
    let run = follow(&plan, at(0), PASS, &Device::Cpu, exchange.clone(), [], swapped).await?;
    let [alone, shared] = run.into_outputs();
    assert_eq!(f64s(&shared.unwrap()).await?, expected);
    let expected = f64s(&whole(first, &dims, DType::F64, UNIT).await?).await?;
    assert_eq!(f64s(&alone.unwrap()).await?, expected);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_late_row_is_drawn_without_the_rows_before_it() -> Result<()> {
    // The second slice holds the last two of 2^33 rows. Nobody holds the value whole.
    let rows = 1usize << 33;
    let pieces = Arc::new(PieceMap::new(rows, 1, &[rows - 2], &[0, 1], 2).unwrap());
    let label = label(over(shard(0, &pieces)), &[rows, 3], DType::F64);
    let local = drawn(two(), at(1), KEY, &label, UNIT).await?.unwrap();
    assert_eq!(*local.shape(), [2, 3]);
    let first = (rows as u64 - 2) * 3;
    let expected: Vec<f64> = (first..first + 6).map(|index| unit_f64(KEY, index)).collect();
    assert_eq!(f64s(&local).await?, expected);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_value_without_elements_or_without_randomness_draws_nothing() -> Result<()> {
    let pieces = Arc::new(PieceMap::new(6, 1, &[1, 4], &[0, 1, 0], 2).unwrap());
    let empty = label(over(shard(1, &pieces)), &[0, 6], DType::F32);
    let local = drawn(two(), at(0), KEY, &empty, UNIT).await?.unwrap();
    assert_eq!(*local.shape(), [0, 3]);

    let scalar = label(over(Spread::Replica), &[], DType::F64);
    let local = drawn(two(), at(1), KEY, &scalar, UNIT).await?.unwrap();
    assert_eq!(f64s(&local).await?, [unit_f64(KEY, 0)]);

    let still = Distribution::Normal { mean: 1.5, std: 0. };
    let constant = label(over(shard(1, &pieces)), &[2, 6], DType::BF16);
    let local = drawn(two(), at(0), KEY, &constant, still).await?.unwrap();
    assert_eq!((local.dtype(), *local.shape() == [2, 3]), (DType::BF16, true));
    assert_eq!(bits(&local).await?, vec![u64::from(1.5f32.to_bits()); 6]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_draw_that_cannot_be_made_is_refused_in_the_dry_run() -> Result<()> {
    let pieces = Arc::new(PieceMap::new(6, 1, &[3], &[0, 1], 2).unwrap());
    let fine = label(over(Spread::Replica), &[2, 6], DType::F32);
    let fault = async |label: &ValueLabel, distribution| {
        let error = row(two(), KEY, label, distribution).await.unwrap_err();
        let refused = refusal(&error).clone();
        assert_eq!(
            refused.at.map(|at| (at.step, at.op.key)),
            Some((0, op_key(distribution)))
        );
        Ok::<_, Error>(refused.cause)
    };
    let cases = [
        (
            label(MeshLayout::world_of_one(), &[2, 6], DType::F32),
            UNIT,
            DrawFault::OtherMesh,
        ),
        (
            label(over(shard(0, &pieces)), &[2, 6], DType::F32),
            UNIT,
            DrawFault::Shape,
        ),
        (
            label(over(Spread::Partial(ReduceKind::Sum)), &[2, 6], DType::F32),
            UNIT,
            DrawFault::Partial,
        ),
        (
            label(over(Spread::Replica), &[2, 6], DType::I32),
            UNIT,
            DrawFault::Format,
        ),
        (
            label(over(Spread::Replica), &[2, 6], DType::F16),
            UNIT,
            DrawFault::Format,
        ),
        (
            fine.clone(),
            Distribution::Uniform { min: 1., max: 1. },
            DrawFault::Parameters,
        ),
        (
            fine.clone(),
            Distribution::Normal { mean: 0., std: -1. },
            DrawFault::Parameters,
        ),
        // A deviation that is positive in F64 and zero in the F32 the value is sampled in.
        (
            fine.clone(),
            Distribution::Normal { mean: 0., std: 1e-50 },
            DrawFault::Parameters,
        ),
        (
            label(over(Spread::Replica), &[1 << 33, 1 << 31], DType::F32),
            UNIT,
            DrawFault::Extent,
        ),
    ];
    for (label, distribution, expected) in cases {
        assert_eq!(fault(&label, distribution).await?, Cause::Draw(expected));
    }
    // The same deviation is a distribution in F64.
    let wide = label(over(Spread::Replica), &[2, 6], DType::F64);
    row(two(), KEY, &wide, Distribution::Normal { mean: 0., std: 1e-50 }).await?;

    // A row has one draw for each site.
    let twice = async |[]: [MeshValue; 0]| {
        uniform(KEY, fine.clone(), 0., 1.).await?;
        Ok([RegionOutput::from(normal(KEY, fine.clone(), 0., 1.).await?)])
    };
    let error = dry_run(two(), [], twice).await.unwrap_err();
    let refused = refusal(&error);
    assert_eq!(
        (&refused.cause, refused.at.map(|at| at.step)),
        (&Cause::Draw(DrawFault::Site), Some(1))
    );

    // Outside a region there is no row to record a draw in.
    let error = uniform(KEY, fine.clone(), 0., 1.).await.unwrap_err();
    assert_eq!(refusal(&error).cause, Cause::NoPlan);
    Ok(())
}

fn op_key(distribution: Distribution) -> &'static str {
    match distribution {
        Distribution::Uniform { .. } => "clumsy.mesh.uniform",
        Distribution::Normal { .. } => "clumsy.mesh.normal",
    }
}

#[clumsy_compute_macros::test]
async fn a_run_draws_what_its_row_says() -> Result<()> {
    let pieces = Arc::new(PieceMap::new(6, 1, &[3], &[0, 1], 2).unwrap());
    let swapped = Arc::new(PieceMap::new(6, 1, &[3], &[1, 0], 2).unwrap());
    let planned = label(over(shard(1, &pieces)), &[2, 6], DType::F64);
    let plan = Rc::new(row(two(), KEY, &planned, UNIT).await?);
    let class = OpClass::Draw {
        site: KEY.site,
        label: planned.clone(),
        distribution: UNIT,
    };
    assert_eq!(plan.steps()[0].class, class);
    assert!(plan.steps()[0].operands.is_empty() && plan.entries().is_empty());

    // The rulebook gives a draw its declared label, and no operand a cotangent.
    assert_eq!(compose(&class, &[]).unwrap(), planned);
    assert!(adjoint(&class, &[]).unwrap().is_empty());
    assert_eq!(
        compose(&class, &[&planned]).unwrap_err().cause,
        Cause::Operands { expected: 0 }
    );

    let strays = async |key: DrawKey, label: &ValueLabel, distribution| {
        let exchange = Rc::new(LocalExchange::new());
        let region = async |[]: [MeshValue; 0]| one(key, label, distribution).await;
        let error = follow(&plan, at(0), PASS, &Device::Cpu, exchange, [], region)
            .await
            .unwrap_err();
        Ok::<_, Error>((refusal(&error).cause.clone(), refusal(&error).at.map(|at| at.step)))
    };
    let strayed = (Cause::Strayed, Some(0));
    // Another site, other holders, another element type, another parameter, another law.
    assert_eq!(strays(DrawKey { site: 6, ..KEY }, &planned, UNIT).await?, strayed);
    let other = label(over(shard(1, &swapped)), &[2, 6], DType::F64);
    assert_eq!(strays(KEY, &other, UNIT).await?, strayed);
    let other = label(over(shard(1, &pieces)), &[2, 6], DType::F32);
    assert_eq!(strays(KEY, &other, UNIT).await?, strayed);
    let wider = Distribution::Uniform { min: 0., max: 2. };
    assert_eq!(strays(KEY, &planned, wider).await?, strayed);
    let bell = Distribution::Normal { mean: 0., std: 1. };
    assert_eq!(strays(KEY, &planned, bell).await?, strayed);

    // The seed and the stream are the run's, not the row's.
    let later = DrawKey { stream: 4, ..KEY };
    let exchange = Rc::new(LocalExchange::new());
    let region = async |[]: [MeshValue; 0]| one(later, &planned, UNIT).await;
    let run = follow(&plan, at(1), PASS, &Device::Cpu, exchange, [], region).await?;
    let [local] = run.into_outputs();
    let expected: Vec<f64> = held_indices(&planned, at(1))
        .into_iter()
        .map(|index| unit_f64(later, index))
        .collect();
    assert_eq!(f64s(&local.unwrap()).await?, expected);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_drawn_value_takes_no_cotangent() -> Result<()> {
    let pieces = Arc::new(PieceMap::new(6, 1, &[1, 4], &[0, 1, 0], 2).unwrap());
    let spread = || over(shard(1, &pieces));
    let noise = label(spread(), &[2, 6], DType::F64);
    let input = Declared {
        label: label(spread(), &[2, 6], DType::F64),
        tracked: true,
    };
    let region = async |[value]: [MeshValue; 1]| {
        let noise = normal(KEY, noise.clone(), 0., 1.).await?;
        Ok([RegionOutput::from(value.mul(&noise).await?), noise.into()])
    };
    let plan = Rc::new(dry_run(two(), [input], region).await?);
    assert!(plan.backward_entries().is_empty());
    let exchange = Rc::new(LocalExchange::new());
    let ones = Tensor::from_slice(&[1f64; 12], &[2, 6])?;
    let run = async |slice| {
        let local = held(&ones, 1, &pieces, slice).await?;
        follow(
            &plan,
            at(slice),
            PASS,
            &Device::Cpu,
            exchange.clone(),
            [Some(local)],
            region,
        )
        .await
    };
    let (first, second) = try_join(run(0), run(1)).await?;
    for (slice, run) in [(0, first), (1, second)] {
        let [scaled, noise] = run.outputs().clone().map(Option::unwrap);
        assert!(scaled.requires_grad() && !noise.requires_grad());
        // The product with ones is the noise, and so is the cotangent of the ones.
        let seed = held(&ones, 1, &pieces, slice).await?;
        let read = backward(&scaled.add(&scaled).await?, Some(&seed), BackwardMode::Detached).await?;
        let cotangent = read.get(&scaled)?.expect("the output is a leaf").clone();
        let [returned] = run.backward([Some(cotangent), None]).await?;
        let doubled: Vec<f64> = f64s(&noise).await?.iter().map(|value| 2. * value).collect();
        assert_eq!(f64s(&returned.unwrap()).await?, doubled);
    }
    Ok(())
}
