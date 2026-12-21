//! Runs: a region computed at every coordinate by following its plan row.

use std::future::pending;
use std::rc::Rc;
use std::sync::Arc;

use clumsy_tensor::mesh::{
    Cause,
    Declared,
    InputFault,
    LocalExchange,
    MeshAxis,
    MeshCoord,
    MeshError,
    MeshLayout,
    MeshShape,
    MeshValue,
    PieceMap,
    Refusal,
    RegionOutput,
    Run,
    Spread,
    ValueLabel,
    dry_run,
    follow,
};
use clumsy_tensor::operation::shape::cat;
use clumsy_tensor::{
    DType,
    Device,
    Error,
    Result,
    StorageFormat,
    Tensor,
    TensorMut,
};
use futures_util::future::{
    join,
    try_join,
    try_join4,
};
use futures_util::{
    FutureExt,
    TryFutureExt,
};

const SLICE: MeshAxis = MeshAxis::Slice;
const PASS: u64 = 7;

fn two() -> MeshShape {
    MeshShape::new(1, 1, 2).unwrap()
}

fn at(slice: u32) -> MeshCoord {
    MeshCoord::new(0, 0, slice)
}

fn declared(layout: MeshLayout, dims: &[usize]) -> Declared {
    let label = ValueLabel {
        layout,
        dims: dims.into(),
        format: StorageFormat::Dense(DType::F64),
    };
    Declared { label, tracked: false }
}

fn across(dims: &[usize], spread: Spread) -> Declared {
    let layout = MeshLayout::at(two(), MeshCoord::ORIGIN).unwrap();
    declared(layout.across(SLICE, spread).unwrap(), dims)
}

/// 1, 2, 3, ... times `scale`, in row-major order.
fn ramp(dims: &[usize], scale: f64) -> Tensor {
    let count: usize = dims.iter().product();
    let values: Vec<f64> = (1..=count).map(|index| scale * index as f64).collect();
    Tensor::from_slice(&values, dims).unwrap()
}

async fn values(tensor: &Tensor) -> Result<Vec<f64>> {
    let dense = cat(&[tensor.clone()][..], 0).await?;
    Ok(dense.as_slice::<f64>()?.to_vec())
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

fn refusal(error: &Error) -> &Refusal {
    error.downcast_ref().expect("a refusal")
}

#[clumsy_compute_macros::test]
async fn gathered_shards_give_the_original() -> Result<()> {
    // The first slice holds two pieces that are not adjacent.
    let pieces = Arc::new(PieceMap::new(6, 1, &[1, 4], &[0, 1, 0], 2).unwrap());
    let whole = ramp(&[2, 6], 1.);
    let region = async |[value]: [MeshValue; 1]| {
        let shard = value.take_shard(SLICE, 1, pieces.clone()).await?;
        let gathered = shard.all_gather(SLICE).await?;
        Ok([RegionOutput::from(shard), gathered.into()])
    };
    let plan = Rc::new(dry_run(two(), [across(&[2, 6], Spread::Replica)], region).await?);
    let exchange = Rc::new(LocalExchange::new());
    let run = |slice| {
        let inputs = [Some(whole.clone())];
        follow(&plan, at(slice), PASS, &Device::Cpu, exchange.clone(), inputs, region).map_ok(Run::into_outputs)
    };
    let outputs = try_join(run(0), run(1)).await?;
    for (slice, [shard, gathered]) in [(0, outputs.0), (1, outputs.1)] {
        let expected = held(&whole, 1, &pieces, slice).await?;
        assert_eq!(values(&shard.unwrap()).await?, values(&expected).await?);
        assert_eq!(values(&gathered.unwrap()).await?, values(&whole).await?);
    }
    assert_eq!(exchange.pending(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_reduction_matches_the_single_owner_product() -> Result<()> {
    let pieces = Arc::new(PieceMap::new(4, 1, &[2], &[0, 1], 2).unwrap());
    let shard = |tensor_axis| Spread::Shard {
        tensor_axis,
        pieces: pieces.clone(),
    };
    let input = ramp(&[3, 4], 0.5);
    let weight = ramp(&[2, 4], 0.25);
    let expected = input.matmul(&weight.transpose(-2, -1)?, None).await?;
    let region = async |[input, weight]: [MeshValue; 2]| {
        let sum = input.linear_partial(&weight).await?.all_reduce(SLICE).await?;
        Ok([RegionOutput::from(sum)])
    };
    let inputs = [across(&[3, 4], shard(1)), across(&[2, 4], shard(1))];
    let plan = Rc::new(dry_run(two(), inputs, region).await?);
    let exchange = Rc::new(LocalExchange::new());
    let local = async |slice| {
        let input = held(&input, 1, &pieces, slice).await?.with_grad()?;
        let weight = held(&weight, 1, &pieces, slice).await?;
        Ok::<_, Error>([Some(input), Some(weight)])
    };
    let run = |slice, inputs| {
        follow(&plan, at(slice), PASS, &Device::Cpu, exchange.clone(), inputs, region).map_ok(Run::into_outputs)
    };
    let (first, second) = try_join(run(0, local(0).await?), run(1, local(1).await?)).await?;
    let [first, second] = [first, second].map(|[sum]| sum.unwrap());
    // The row tracks no input, so the history the caller's tensor came with ends at the run.
    assert!(!first.requires_grad() && !second.requires_grad());
    // Every coordinate adds the same terms in the same order.
    assert_eq!(values(&first).await?, values(&second).await?);
    assert_eq!(values(&first).await?, values(&expected).await?);

    // A run that takes another step than its row has is refused before it computes.
    let strayed = async |[input, weight]: [MeshValue; 2]| {
        let sum = input.mul(&weight).await?;
        Ok([RegionOutput::from(sum)])
    };
    let error = run_alone(&plan, local(0).await?, strayed).await.unwrap_err();
    assert_eq!(refusal(&error).cause, Cause::Strayed);
    assert_eq!(refusal(&error).at.map(|at| at.step), Some(0));
    Ok(())
}

async fn run_alone(
    plan: &Rc<clumsy_tensor::mesh::SemanticPlan>,
    inputs: [Option<Tensor>; 2],
    region: impl AsyncFnOnce([MeshValue; 2]) -> Result<[RegionOutput; 1]>,
) -> Result<[Option<Tensor>; 1]> {
    let exchange = Rc::new(LocalExchange::new());
    follow(plan, at(0), PASS, &Device::Cpu, exchange, inputs, region)
        .map_ok(Run::into_outputs)
        .await
}

#[clumsy_compute_macros::test]
async fn a_hand_off_is_a_copy() -> Result<()> {
    let region = async |[value]: [MeshValue; 1]| Ok([RegionOutput::from(value.broadcast_from(SLICE, 1).await?)]);
    let pinned = declared(MeshLayout::at(two(), at(1)).unwrap(), &[3]);
    let plan = Rc::new(dry_run(two(), [pinned], region).await?);
    let exchange = Rc::new(LocalExchange::new());

    // The root hands its value over, then overwrites its own tensor.
    let mut source = TensorMut::from_slice(&[1f64, 2., 3.], &[3])?;
    let inputs = [Some(source.to_tensor())];
    let [sent] = follow(&plan, at(1), PASS, &Device::Cpu, exchange.clone(), inputs, region)
        .map_ok(Run::into_outputs)
        .await?;
    assert_eq!(exchange.pending(), 1);
    source.fill(0f64).await?;
    assert_eq!(values(&sent.unwrap()).await?, [0., 0., 0.]);

    // The slice that does not hold the value still follows the row and receives what was sent.
    let [received] = follow(&plan, at(0), PASS, &Device::Cpu, exchange.clone(), [None], region)
        .map_ok(Run::into_outputs)
        .await?;
    assert_eq!(values(&received.unwrap()).await?, [1., 2., 3.]);
    assert_eq!(exchange.pending(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_scattered_reduction_gives_each_slice_its_pieces() -> Result<()> {
    let pieces = Arc::new(PieceMap::new(4, 1, &[2], &[0, 1], 2).unwrap());
    let rows = Arc::new(PieceMap::new(3, 1, &[1], &[0, 1], 2).unwrap());
    let shard = Spread::Shard {
        tensor_axis: 1,
        pieces: pieces.clone(),
    };
    let input = ramp(&[3, 4], 0.5);
    let weight = ramp(&[2, 4], 0.25);
    let expected = input.matmul(&weight.transpose(-2, -1)?, None).await?;
    let region = async |[input, weight]: [MeshValue; 2]| {
        let contributions = input.linear_partial(&weight).await?;
        Ok([RegionOutput::from(
            contributions.reduce_scatter(SLICE, 0, rows.clone()).await?,
        )])
    };
    let inputs = [across(&[3, 4], shard.clone()), across(&[2, 4], shard)];
    let plan = Rc::new(dry_run(two(), inputs, region).await?);
    let exchange = Rc::new(LocalExchange::new());
    let local = async |slice| {
        let input = held(&input, 1, &pieces, slice).await?;
        let weight = held(&weight, 1, &pieces, slice).await?;
        Ok::<_, Error>([Some(input), Some(weight)])
    };
    let run = |slice, inputs| {
        follow(&plan, at(slice), PASS, &Device::Cpu, exchange.clone(), inputs, region).map_ok(Run::into_outputs)
    };
    let outputs = try_join(run(0, local(0).await?), run(1, local(1).await?)).await?;
    for (slice, [scattered]) in [(0, outputs.0), (1, outputs.1)] {
        let expected = held(&expected, 0, &rows, slice).await?;
        assert_eq!(values(&scattered.unwrap()).await?, values(&expected).await?);
    }

    // A local tensor must be the one the label gives this coordinate.
    let whole = [Some(input.clone()), Some(weight.clone())];
    let error = run(0, whole).await.unwrap_err();
    let payload = Cause::Input {
        input: 0,
        fault: InputFault::Payload,
    };
    assert_eq!(refusal(&error).cause, payload);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_slice_without_a_piece_is_refused() -> Result<()> {
    // Every piece of the axis belongs to the first slice.
    let pieces = Arc::new(PieceMap::new(4, 1, &[2], &[0, 0], 2).unwrap());
    let region = async |[value]: [MeshValue; 1]| {
        let shard = value.take_shard(SLICE, 0, pieces.clone()).await?;
        Ok([RegionOutput::from(shard)])
    };
    let plan = Rc::new(dry_run(two(), [across(&[4], Spread::Replica)], region).await?);
    let exchange = Rc::new(LocalExchange::new());
    let inputs = [Some(ramp(&[4], 1.))];
    let error = follow(&plan, at(0), PASS, &Device::Cpu, exchange, inputs, region)
        .map_ok(Run::into_outputs)
        .await
        .unwrap_err();
    assert_eq!(refusal(&error).cause, Cause::EmptyShard { value: 1, axis: SLICE });
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_run_ends_where_its_row_ends() -> Result<()> {
    let row = async |[value]: [MeshValue; 1]| {
        let squashed = value.silu().await?;
        Ok([RegionOutput::from(squashed.mul(&value).await?)])
    };
    let plan = Rc::new(dry_run(two(), [across(&[3], Spread::Replica)], row).await?);
    let run = async |region| {
        let exchange = Rc::new(LocalExchange::new());
        let inputs = [Some(ramp(&[3], 1.))];
        let error = follow(&plan, at(0), PASS, &Device::Cpu, exchange, inputs, region)
            .map_ok(Run::into_outputs)
            .await
            .unwrap_err();
        Ok::<_, Error>(refusal(&error).clone())
    };
    type Region = fn([MeshValue; 1]) -> std::pin::Pin<Box<dyn Future<Output = Result<[RegionOutput; 1]>>>>;

    // Fewer steps, and other outputs after every step: the run is refused when it ends.
    let short: Region = |[value]| Box::pin(async move { Ok([RegionOutput::from(value.silu().await?)]) });
    let other: Region = |[value]| {
        Box::pin(async move {
            let squashed = value.silu().await?;
            squashed.mul(&value).await?;
            Ok([RegionOutput::from(squashed)])
        })
    };
    for region in [short, other] {
        let refused = run(region).await?;
        assert_eq!((refused.cause, refused.at), (Cause::Strayed, None));
    }

    // One step more than the row has is refused where it starts.
    let long: Region = |[value]| {
        Box::pin(async move {
            let product = value.silu().await?.mul(&value).await?;
            Ok([RegionOutput::from(product.silu().await?)])
        })
    };
    let refused = run(long).await?;
    assert_eq!((refused.cause, refused.at.map(|at| at.step)), (Cause::Strayed, Some(2)));

    // The last step of this row feeds no output. Stopping before it hands back the same
    // outputs, and the run is refused all the same.
    let unused = Rc::new(dry_run(two(), [across(&[3], Spread::Replica)], other).await?);
    let exchange = Rc::new(LocalExchange::new());
    let inputs = [Some(ramp(&[3], 1.))];
    let error = follow(&unused, at(0), PASS, &Device::Cpu, exchange, inputs, short)
        .map_ok(Run::into_outputs)
        .await
        .unwrap_err();
    let refused = refusal(&error).clone();
    assert_eq!((refused.cause, refused.at), (Cause::Strayed, None));

    // A region with another number of inputs, and a coordinate the mesh does not have.
    let exchange = Rc::new(LocalExchange::new());
    let pair = async |[value, _]: [MeshValue; 2]| Ok([RegionOutput::from(value)]);
    let inputs = [Some(ramp(&[3], 1.)), None];
    let error = follow(&plan, at(0), PASS, &Device::Cpu, exchange.clone(), inputs, pair)
        .map_ok(Run::into_outputs)
        .await
        .unwrap_err();
    let count = Cause::Input {
        input: 1,
        fault: InputFault::Count,
    };
    assert_eq!(refusal(&error).cause, count);
    let inputs = [Some(ramp(&[3], 1.))];
    let error = follow(&plan, at(2), PASS, &Device::Cpu, exchange, inputs, row)
        .map_ok(Run::into_outputs)
        .await
        .unwrap_err();
    assert!(error.downcast_ref::<MeshError>().is_some());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_run_keeps_the_outcome_its_row_states() -> Result<()> {
    let pieces = Arc::new(PieceMap::new(4, 1, &[2], &[0, 1], 2).unwrap());
    let shard = Spread::Shard {
        tensor_axis: 1,
        pieces: pieces.clone(),
    };
    let contributions =
        async |[input, weight]: [MeshValue; 2]| Ok([RegionOutput::from(input.linear_partial(&weight).await?)]);
    let inputs = [across(&[3, 4], shard.clone()), across(&[2, 4], shard)];
    let plan = Rc::new(dry_run(two(), inputs, contributions).await?);
    let local = async || {
        let input = held(&ramp(&[3, 4], 0.5), 1, &pieces, 0).await?;
        let weight = held(&ramp(&[2, 4], 0.25), 1, &pieces, 0).await?;
        Ok::<_, Error>([Some(input), Some(weight)])
    };

    // The same product stated as a whole value is the same step with another outcome.
    let whole = async |[input, weight]: [MeshValue; 2]| Ok([RegionOutput::from(input.linear(&weight).await?)]);
    let error = run_alone(&plan, local().await?, whole).await.unwrap_err();
    let outcome = Cause::WrongOutcome {
        expected_partial: false,
    };
    assert_eq!(refusal(&error).cause, outcome);
    assert_eq!(refusal(&error).at.map(|at| at.step), Some(0));

    // A partial handed back is this coordinate's term of the sum.
    let [term] = run_alone(&plan, local().await?, contributions).await?;
    let [input, weight] = local().await?.map(Option::unwrap);
    let expected = input.matmul(&weight.transpose(-2, -1)?, None).await?;
    assert_eq!(values(&term.unwrap()).await?, values(&expected).await?);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_coordinate_without_the_value_still_follows_the_row() -> Result<()> {
    // The activation runs where the value lives. The other slice records the step and waits.
    let region = async |[value]: [MeshValue; 1]| {
        let squashed = value.silu().await?;
        Ok([RegionOutput::from(squashed.broadcast_from(SLICE, 1).await?)])
    };
    let pinned = declared(MeshLayout::at(two(), at(1)).unwrap(), &[3]);
    let plan = Rc::new(dry_run(two(), [pinned], region).await?);
    let exchange = Rc::new(LocalExchange::new());
    let source = ramp(&[3], 0.5);
    let run = |slice, input| {
        follow(&plan, at(slice), PASS, &Device::Cpu, exchange.clone(), [input], region).map_ok(Run::into_outputs)
    };
    let (absent, root) = try_join(run(0, None), run(1, Some(source.clone()))).await?;
    let expected = values(&source.silu().await?).await?;
    for [received] in [absent, root] {
        assert_eq!(values(&received.unwrap()).await?, expected);
    }
    assert_eq!(exchange.pending(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn an_exchange_stays_inside_its_line_of_the_axis() -> Result<()> {
    let mesh = MeshShape::new(2, 1, 2).unwrap();
    let pieces = Arc::new(PieceMap::new(4, 1, &[2], &[0, 1], 2).unwrap());
    let shard = Spread::Shard {
        tensor_axis: 1,
        pieces: pieces.clone(),
    };
    let label = |dims: &[usize]| {
        let layout = MeshLayout::at(mesh, MeshCoord::ORIGIN).unwrap();
        let layout = layout.across(MeshAxis::Replica, Spread::Replica).unwrap();
        declared(layout.across(SLICE, shard.clone()).unwrap(), dims)
    };
    let region = async |[input, weight]: [MeshValue; 2]| {
        let sum = input.linear_partial(&weight).await?.all_reduce(SLICE).await?;
        Ok([RegionOutput::from(sum)])
    };
    let plan = Rc::new(dry_run(mesh, [label(&[3, 4]), label(&[2, 4])], region).await?);
    let exchange = Rc::new(LocalExchange::new());
    let weight = ramp(&[2, 4], 0.25);
    // The two replicas are given different numbers, which copies never hold, so a payload that
    // crossed from one to the other would show in the sums.
    let input = |replica: u32| ramp(&[3, 4], 0.5 * f64::from(replica + 1));
    let local = async |replica, slice| {
        let input = held(&input(replica), 1, &pieces, slice).await?;
        let weight = held(&weight, 1, &pieces, slice).await?;
        Ok::<_, Error>([Some(input), Some(weight)])
    };
    let run = |replica, slice, inputs| {
        let coord = MeshCoord::new(replica, 0, slice);
        follow(&plan, coord, PASS, &Device::Cpu, exchange.clone(), inputs, region).map_ok(Run::into_outputs)
    };
    let sums = try_join4(
        run(0, 0, local(0, 0).await?),
        run(0, 1, local(0, 1).await?),
        run(1, 0, local(1, 0).await?),
        run(1, 1, local(1, 1).await?),
    )
    .await?;
    for (replica, [sum]) in [(0, sums.0), (0, sums.1), (1, sums.2), (1, sums.3)] {
        let expected = input(replica).matmul(&weight.transpose(-2, -1)?, None).await?;
        assert_eq!(values(&sum.unwrap()).await?, values(&expected).await?);
    }
    assert_eq!(exchange.pending(), 0);
    Ok(())
}

/// A value pinned at the second slice, handed to the first.
async fn handed_over([value]: [MeshValue; 1]) -> Result<[RegionOutput; 1]> {
    Ok([RegionOutput::from(value.broadcast_from(SLICE, 1).await?)])
}

fn pinned() -> Declared {
    declared(MeshLayout::at(two(), at(1)).unwrap(), &[3])
}

/// What a coordinate is told when the hand-off it waits on has ended.
fn ended(error: &Error) -> String {
    let told = format!("{error:#}");
    assert_eq!(told.matches("carries nothing any more").count(), 1, "{told}");
    told
}

#[clumsy_compute_macros::test]
async fn a_refused_coordinate_ends_the_wait_of_its_peer() -> Result<()> {
    let plan = Rc::new(dry_run(two(), [pinned()], handed_over).await?);
    let exchange = Rc::new(LocalExchange::new());
    let run = |slice, inputs| {
        follow(
            &plan,
            at(slice),
            PASS,
            &Device::Cpu,
            exchange.clone(),
            inputs,
            handed_over,
        )
    };

    // The first slice waits for the value. The second, which holds it, comes without it.
    let (waited, refused) = join(run(0, [None]), run(1, [None])).await;
    let refused = refused.unwrap_err();
    let fault = InputFault::Payload;
    assert_eq!(refusal(&refused).cause, Cause::Input { input: 0, fault });
    let told = ended(&waited.unwrap_err());
    assert!(told.contains(&format!("{refused:#}")), "{told}");

    // Nothing is carried afterwards either, and the first cause stays the one that is told.
    for _ in 0..2 {
        let late = run(1, [Some(ramp(&[3], 1.))]).await.unwrap_err();
        let told = ended(&late);
        assert!(told.contains(&format!("{refused:#}")), "{told}");
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_dropped_run_ends_the_wait_of_its_peer() -> Result<()> {
    let plan = Rc::new(dry_run(two(), [pinned()], handed_over).await?);
    let exchange = Rc::new(LocalExchange::new());
    let waiting = follow(&plan, at(0), PASS, &Device::Cpu, exchange.clone(), [None], handed_over);

    // The second slice holds the value, stalls before it hands it over and is given up on.
    let stalled = async |held: [MeshValue; 1]| {
        pending::<()>().await;
        handed_over(held).await
    };
    let given_up = async {
        let inputs = [Some(ramp(&[3], 1.))];
        let run = follow(&plan, at(1), PASS, &Device::Cpu, exchange.clone(), inputs, stalled);
        assert!(run.now_or_never().is_none());
    };
    let (waited, ()) = join(waiting, given_up).await;
    let told = ended(&waited.unwrap_err());
    assert!(told.contains("dropped its run"), "{told}");
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_refused_cotangent_ends_the_wait_of_its_peer() -> Result<()> {
    let pieces = Arc::new(PieceMap::new(6, 1, &[3], &[0, 1], 2).unwrap());
    // Each slice computes on its half of a replica, so the halves' cotangents are gathered back.
    let region = async |[value]: [MeshValue; 1]| {
        let shard = value.take_shard(SLICE, 1, pieces.clone()).await?;
        Ok([RegionOutput::from(shard)])
    };
    let tracked = Declared {
        tracked: true,
        ..across(&[2, 6], Spread::Replica)
    };
    let plan = Rc::new(dry_run(two(), [tracked], region).await?);
    assert_eq!(plan.backward_entries().len(), 1);
    let exchange = Rc::new(LocalExchange::new());
    let run = |slice| {
        let inputs = [Some(ramp(&[2, 6], 1.))];
        follow(&plan, at(slice), PASS, &Device::Cpu, exchange.clone(), inputs, region)
    };
    let (first, second) = try_join(run(0), run(1)).await?;

    // The second slice waits for the first one's half; the first comes with a whole.
    let back = join(
        second.backward([Some(ramp(&[2, 3], 1.))]),
        first.backward([Some(ramp(&[2, 6], 1.))]),
    );
    let (waited, refused) = back.await;
    assert_eq!(refusal(&refused.unwrap_err()).cause, Cause::Cotangent { output: 0 });
    ended(&waited.unwrap_err());
    // The half the second slice handed over was never taken.
    assert_eq!(exchange.pending(), 1);
    Ok(())
}
