//! A gated feed-forward block whose inner axis is shared out over the two slices of a mesh.
//! Run with: CLUMSY_DEVICE=cpu cargo run --locked -p clumsy-tensor --no-default-features --example mesh_mlp
use std::rc::Rc;
use std::sync::Arc;

use clumsy_tensor::mesh::{
    Declared,
    DrawKey,
    Exchange,
    LocalExchange,
    MeshAxis,
    MeshCoord,
    MeshLayout,
    MeshShape,
    MeshValue,
    PieceMap,
    RegionOutput,
    Run,
    Spread,
    ValueLabel,
    dry_run,
    follow,
    normal,
};
use clumsy_tensor::operation::creation;
use clumsy_tensor::{
    DType,
    Device,
    Result,
    Rng,
    StorageFormat,
    Tensor,
};
use futures_util::future::try_join;

const SLICE: MeshAxis = MeshAxis::Slice;
/// The width of the activations.
const WIDTH: usize = 8;
/// The width of the inner axis, the one the slices share out.
const INNER: usize = 6;

fn mesh() -> MeshShape {
    MeshShape::new(1, 1, 2).unwrap()
}

/// The label of an F32 value with the global shape `dims`: whole at both slices, or cut along
/// the tensor axis that runs over the inner axis.
fn label(dims: &[usize], cut: Option<usize>) -> ValueLabel {
    // Three pieces of two elements. The first slice holds the outer two and the second the one
    // between them: the pieces of a slice need not be neighbours.
    let pieces = Arc::new(PieceMap::new(INNER, 2, &[2, 4], &[0, 1, 0], 2).unwrap());
    let spread = match cut {
        Some(tensor_axis) => Spread::Shard { tensor_axis, pieces },
        None => Spread::Replica,
    };
    let layout = MeshLayout::at(mesh(), MeshCoord::ORIGIN).unwrap();
    ValueLabel {
        layout: layout.across(SLICE, spread).unwrap(),
        dims: dims.into(),
        format: StorageFormat::Dense(DType::F32),
    }
}

/// The gate, up and down weights. Each slice draws the rows or columns it holds and finds the
/// numbers one owner of the whole weight would find there.
async fn weights([]: [MeshValue; 0]) -> Result<[RegionOutput; 3]> {
    let draw = |site, dims: &[usize], cut| {
        let key = DrawKey {
            seed: 7,
            site,
            stream: 0,
        };
        normal(key, label(dims, cut), 0., 0.5)
    };
    let gate = draw(0, &[INNER, WIDTH], Some(0)).await?;
    let up = draw(1, &[INNER, WIDTH], Some(0)).await?;
    let down = draw(2, &[WIDTH, INNER], Some(1)).await?;
    Ok([gate.into(), up.into(), down.into()])
}

/// `down(silu(gate(x)) * up(x))`. Every slice runs this one function on what it holds.
async fn block([x, gate, up, down]: [MeshValue; 4]) -> Result<[RegionOutput; 1]> {
    let gated = x.linear(&gate).await?.silu().await?;
    let inner = gated.mul(&x.linear(&up).await?).await?;
    // Each slice has one contribution to the sum over the inner axis. A contribution has no
    // activation and takes no bias until the reduction makes it a whole value again.
    let contribution = inner.linear_partial(&down).await?;
    Ok([contribution.all_reduce(SLICE).await?.into()])
}

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let device = Device::from_env()?;
    let at = |slice| MeshCoord::new(0, 0, slice);
    // The two slices are tasks of this thread and hand bytes to each other in memory.
    let exchange: Rc<dyn Exchange> = Rc::new(LocalExchange::new());

    // A dry run computes nothing: it checks the region on labels and gives the row that every
    // slice follows.
    let drawn = Rc::new(dry_run(mesh(), [], weights).await?);
    let draw = |slice| follow(&drawn, at(slice), 0, &device, exchange.clone(), [], weights);
    let (first, second) = try_join(draw(0), draw(1)).await?;
    let [first, second] = [first, second].map(Run::into_outputs);

    let declared = |dims: &[usize], cut| Declared {
        label: label(dims, cut),
        tracked: true,
    };
    let inputs = [
        declared(&[2, WIDTH], None),
        declared(&[INNER, WIDTH], Some(0)),
        declared(&[INNER, WIDTH], Some(0)),
        declared(&[WIDTH, INNER], Some(1)),
    ];
    let plan = Rc::new(dry_run(mesh(), inputs.clone(), block).await?);
    let (forward, backward) = (plan.forward_entries().len(), plan.backward_entries().len());
    println!("the block exchanges {forward} value forward and {backward} backward");

    // The activations are whole at both slices. Each slice passes its own pieces of the weights.
    let x = Rng::new(3).normal(&[2, WIDTH], DType::F32, &device, 0., 1.).await?;
    let x = x.into_tensor();
    let run = |slice, [gate, up, down]: [Option<Tensor>; 3]| {
        let local = [Some(x.clone()), gate, up, down];
        follow(&plan, at(slice), 1, &device, exchange.clone(), local, block)
    };
    let (first, second) = try_join(run(0, first), run(1, second)).await?;
    let output = first.outputs()[0].clone().expect("a replica lives at every slice");
    assert_eq!(output.shape(), [2, WIDTH]);

    // Each slice sends the cotangent of its output back: here that of the sum of its elements.
    // The activations get their whole cotangent at both slices, once each slice has sent the
    // other its share, and a weight gets the cotangent of the pieces its slice holds.
    let ones = creation::full(1f32, &[2, WIDTH], &device).await?;
    let back = try_join(first.backward([Some(ones.clone())]), second.backward([Some(ones)])).await?;
    for (slice, cotangents) in [back.0, back.1].iter().enumerate() {
        let shapes: Vec<_> = cotangents.iter().flatten().map(Tensor::shape).collect();
        println!("slice {slice} gets cotangents of the shapes {shapes:?}");
    }

    // The dry run is also where a region that does not fit is refused, before any tensor
    // exists. Here the down weight is cut along the axis its product contracts, and the
    // gathered activations are not.
    let misplaced = async |[x, gate, _, down]: [MeshValue; 4]| {
        let gathered = x.linear(&gate).await?.all_gather(SLICE).await?;
        Ok([RegionOutput::from(gathered.linear(&down).await?)])
    };
    let refused = dry_run(mesh(), inputs, misplaced).await.unwrap_err();
    println!("refused: {refused}");
    Ok(())
}
