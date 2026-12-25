//! A gated feed-forward block whose inner axis is shared out over the two slices of a mesh.
//! Run with: CLUMSY_DEVICE=cpu cargo run --locked -p clumsy-tensor --no-default-features --example mesh_mlp
//! As two processes, once it and `clumsy-gang` are built:
//! CLUMSY_DEVICE=cpu target/debug/clumsy-gang --slots 2 -- target/debug/examples/mesh_mlp
//! With a device for each process, in a build that has both:
//! target/debug/clumsy-gang --slots 2 --member 0:device=cuda --member 1:device=hip -- target/debug/examples/mesh_mlp
use std::process::ExitCode;
use std::rc::Rc;
use std::sync::Arc;

use clumsy_tensor::mesh::{
    Declared,
    DrawKey,
    MeshAxis,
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
    leave,
    normal,
};
use clumsy_tensor::operation::creation;
use clumsy_tensor::{
    DType,
    Device,
    DeviceSelector,
    Result,
    Rng,
    StorageFormat,
    Tensor,
};
use futures_util::future::try_join_all;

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

fn main() -> ExitCode {
    // Asked to with `CLUMSY_GANG_SPANS`, this process writes its spans to a file of its own.
    #[cfg(feature = "fastrace")]
    if let Err(error) = clumsy_runtime::gang::report_spans_from_env() {
        eprintln!("its spans are not written: {error}");
    }
    // A refusal leaves with a status of its own, so a launcher does not start the gang again.
    // The launcher is told why inside the program, before anything waits for spans.
    let left = clumsy_tensor::block_on(async { leave(program().await) });
    #[cfg(feature = "fastrace")]
    clumsy_runtime::gang::flush_spans();
    left
}

async fn program() -> Result<()> {
    // Started on its own, this process runs both slices as tasks of one thread, which hand
    // bytes to each other in memory. Started by `clumsy-gang --slots 2`, it is one member of a
    // gang and runs the slice of its slot, in session with the other member.
    // A launcher can name a device for each member, which the program asks before it enters:
    // it names the device it runs on as it does. Two members whose cards lend each other
    // memory hand chunks of 1 MiB or more over from card to card. Everything else, and so
    // each short tensor of this block, leaves its device for host memory and lands on the
    // device of the member that receives it.
    let device = match World::told("device")? {
        // Opened as the environment's device is, with the kernel images it names.
        Some(device) => device.parse::<DeviceSelector>()?.open_with_env_images()?,
        None => Device::from_env()?,
    };
    let world = World::enter(mesh(), &device).await?;

    // A dry run computes nothing: it checks the region on labels and gives the row that every
    // slice follows.
    let drawn = Rc::new(dry_run(mesh(), [], weights).await?);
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

    // Every member derived the rows itself. They start only once they hold the same rows.
    world.agree(&drawn).await?;
    world.agree(&plan).await?;
    world.start().await?;

    let slice = async |coord: MeshCoord| -> Result<()> {
        let at = coord.index(SLICE);
        // Each slice draws its own pieces of the weights. The activations are whole at both.
        let weights = follow(&drawn, coord, 0, &device, world.exchange(), [], weights).await?;
        let [gate, up, down] = weights.into_outputs();
        let x = Rng::new(3).normal(&[2, WIDTH], DType::F32, &device, 0., 1.).await?;
        let local = [Some(x.into_tensor()), gate, up, down];
        let run = follow(&plan, coord, 1, &device, world.exchange(), local, block).await?;
        let output = run.outputs()[0].clone().expect("a replica lives at every slice");
        assert_eq!(output.shape(), [2, WIDTH]);
        let host = output.to_device(&Device::Cpu).await?;
        let sum: f32 = host.as_slice::<f32>()?.iter().sum();
        println!("slice {at} holds an output that sums to {sum}");

        // Each slice sends the cotangent of its output back: here that of the sum of its
        // elements. The activations get their whole cotangent at both slices, once each slice
        // has sent the other its share, and a weight gets the cotangent of the pieces its
        // slice holds.
        let ones = creation::full(1f32, &[2, WIDTH], &device).await?;
        let cotangents = run.backward([Some(ones)]).await?;
        let shapes: Vec<_> = cotangents.iter().flatten().map(Tensor::shape).collect();
        println!("slice {at} gets cotangents of the shapes {shapes:?}");
        Ok(())
    };
    try_join_all(world.coords().iter().map(|coord| slice(*coord))).await?;
    world.finish().await?;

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
