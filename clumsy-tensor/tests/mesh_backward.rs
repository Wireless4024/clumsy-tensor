//! Backward passes: cotangents sent back along the plan row a run followed.

use std::rc::Rc;
use std::sync::Arc;

use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::mesh::{
    Cause,
    Declared,
    GradientPlacement,
    InputBinding,
    InputFault,
    LocalExchange,
    MeshAxis,
    MeshCoord,
    MeshLayout,
    MeshShape,
    MeshValue,
    PieceMap,
    Refusal,
    RegionOutput,
    Spread,
    ValueLabel,
    dry_run,
    follow,
};
use clumsy_tensor::operation::reduction::{
    max_with_index,
    sum_squares_to_shape,
    weighted_mean_to_shape,
};
use clumsy_tensor::operation::shape::cat;
use clumsy_tensor::{
    DType,
    Device,
    Error,
    Result,
    StorageFormat,
    Tensor,
    no_grad,
};
use futures_util::future::try_join;

const SLICE: MeshAxis = MeshAxis::Slice;
const PASS: u64 = 11;

fn two() -> MeshShape {
    MeshShape::new(1, 1, 2).unwrap()
}

fn at(slice: u32) -> MeshCoord {
    MeshCoord::new(0, 0, slice)
}

fn over(spread: Spread) -> MeshLayout {
    let layout = MeshLayout::at(two(), MeshCoord::ORIGIN).unwrap();
    layout.across(SLICE, spread).unwrap()
}

/// A tracked F64 input spread over the slice axis.
fn tracked(dims: &[usize], spread: Spread) -> Declared {
    declared(over(spread), dims, true)
}

fn declared(layout: MeshLayout, dims: &[usize], tracked: bool) -> Declared {
    let label = ValueLabel {
        layout,
        dims: dims.into(),
        format: StorageFormat::Dense(DType::F64),
    };
    Declared::new(label, tracked)
}

/// What one owner of everything gets for `input` and `weight` when `seed` is the cotangent of
/// `input · weightᵀ`.
async fn product_cotangents(input: &Tensor, weight: &Tensor, seed: &Tensor) -> Result<[Tensor; 2]> {
    let (input, weight) = (input.with_grad()?, weight.with_grad()?);
    let product = input.matmul(&weight.transpose(-2, -1)?, None).await?;
    let grads = backward(&product, Some(seed), BackwardMode::Detached).await?;
    let input = grads.get(&input)?.expect("an input cotangent").clone();
    let weight = grads.get(&weight)?.expect("a weight cotangent").clone();
    Ok([input, weight])
}

fn refusal(error: &Error) -> &Refusal {
    error.downcast_ref().expect("a refusal")
}

/// The element-wise sum of two tensors.
async fn sum(left: &Tensor, right: &Tensor) -> Result<Vec<f64>> {
    let (left, right) = (values(left).await?, values(right).await?);
    Ok(left.iter().zip(&right).map(|(left, right)| left + right).collect())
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

async fn indices(tensor: &Tensor) -> Result<Vec<u32>> {
    let dense = cat(&[tensor.clone()][..], 0).await?;
    Ok(dense.as_slice::<u32>()?.to_vec())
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

#[clumsy_compute_macros::test]
async fn completed_input_leaves_the_tape_while_the_next_vjp_runs() -> Result<()> {
    let mesh = MeshShape::ONE;
    let label = declared(MeshLayout::at(mesh, MeshCoord::ORIGIN)?, &[1], true);
    // Give the last weight the lowest ID. Even the first weight has two
    // uses: neither a reverse-ID walk nor handing off the first term works.
    let region = async |[last, first]: [MeshValue; 2]| {
        let hidden = first.mul(&first).await?;
        Ok([RegionOutput::from(hidden.mul(&last).await?)])
    };
    let plan = Rc::new(dry_run(mesh, [label.clone(), label], region).await?);
    let first = ramp(&[1], 3.);
    let last = ramp(&[1], 2.);
    let run = follow(
        &plan,
        MeshCoord::ORIGIN,
        PASS,
        &Device::Cpu,
        Rc::new(LocalExchange::new()),
        [Some(last.clone()), Some(first.clone())],
        region,
    )
    .await?;
    let mut seen = Vec::new();
    run.backward_with([Some(ramp(&[1], 1.))], async |i, gradient| {
        assert!(gradient.is_storage_unique(), "the tape kept a completed gradient");
        seen.push((i, gradient.as_slice::<f64>()?[0]));
        if i == 0 {
            assert!(last.is_storage_unique());
            assert!(!first.is_storage_unique(), "backward finished before handoff");
            // Hold the transfer until the independent VJP releases its
            // primal. CPU kernels can themselves yield to the worker pool.
            clumsy_runtime::time::timeout(std::time::Duration::from_secs(5), async {
                while !first.is_storage_unique() {
                    clumsy_runtime::yield_now().await;
                }
            })
            .await
            .expect("backward waited for the transfer");
        }
        Ok(())
    })
    .await?;
    assert_eq!(seen, [(0, 9.), (1, 12.)]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_split_stage_holds_activations_through_the_weight_vjp() -> Result<()> {
    let mesh = MeshShape::new(1, 2, 1)?;
    let coord = MeshCoord::new(0, 1, 0);
    let storage = MeshLayout::at(mesh, coord)?;
    let compute = storage.clone().across(SLICE, Spread::Replica)?;
    let x = declared(compute.clone(), &[1, 1], true);
    let mut w = declared(storage.clone(), &[1, 1], true);
    w.binding = Some(InputBinding {
        name: "w".into(),
        gradient: GradientPlacement::Via(storage),
        compute,
    });
    let region = async |[x, w]: [MeshValue; 2]| {
        let hidden = x.linear(&w).await?;
        Ok([RegionOutput::from(hidden.mul(&w).await?)])
    };
    let plan = Rc::new(dry_run(mesh, [x, w], region).await?);
    let activation = ramp(&[1, 1], 2.);
    let run = follow(
        &plan,
        coord,
        PASS,
        &Device::Cpu,
        Rc::new(LocalExchange::new()),
        [Some(activation.clone()), Some(ramp(&[1, 1], 3.))],
        region,
    )
    .await?;
    let (dx, weights) = run.backward_input([Some(ramp(&[1, 1], 1.))]).await?;
    assert_eq!(values(&dx.unwrap()).await?, [9.]);
    assert!(!activation.is_storage_unique());
    let mut seen = Vec::new();
    weights
        .finish(async |i, dw| {
            seen.push((i, dw.as_slice::<f64>()?[0]));
            Ok(())
        })
        .await?;
    assert_eq!(seen, [(1, 12.)]);
    assert!(activation.is_storage_unique());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_split_stage_can_read_a_weight_sharded_on_one_replica() -> Result<()> {
    let mesh = MeshShape::new(1, 2, 1)?;
    let coord = MeshCoord::new(0, 1, 0);
    let here = MeshLayout::at(mesh, coord)?;
    let shard = here.clone().across(
        MeshAxis::Replica,
        Spread::Shard {
            tensor_axis: 0,
            pieces: Arc::new(PieceMap::whole(1)),
        },
    )?;
    let x = declared(shard.clone(), &[1, 1], true);
    let mut w = declared(shard.clone(), &[1, 1], true);
    w.binding = Some(InputBinding {
        name: "w".into(),
        gradient: GradientPlacement::Via(shard),
        compute: here.across(MeshAxis::Replica, Spread::Replica)?,
    });
    let region = async |[x, w]: [MeshValue; 2]| Ok([RegionOutput::from(x.linear(&w).await?)]);
    let plan = Rc::new(dry_run(mesh, [x, w], region).await?);
    let run = follow(
        &plan,
        coord,
        PASS,
        &Device::Cpu,
        Rc::new(LocalExchange::new()),
        [Some(ramp(&[1, 1], 2.)), Some(ramp(&[1, 1], 3.))],
        region,
    )
    .await?;
    let (dx, weights) = run.backward_input([Some(ramp(&[1, 1], 1.))]).await?;
    assert_eq!(values(&dx.unwrap()).await?, [3.]);
    let mut seen = Vec::new();
    weights
        .finish(async |i, dw| {
            seen.push((i, dw.as_slice::<f64>()?[0]));
            Ok(())
        })
        .await?;
    assert_eq!(seen, [(1, 2.)]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_reduction_hands_its_cotangent_to_every_share() -> Result<()> {
    let pieces = Arc::new(PieceMap::new(4, 1, &[2], &[0, 1], 2).unwrap());
    let shard = |tensor_axis| Spread::Shard {
        tensor_axis,
        pieces: pieces.clone(),
    };
    let input = ramp(&[3, 4], 0.5);
    let weight = ramp(&[2, 4], 0.25);
    let seed = ramp(&[3, 2], 1.);

    let [input_reference, weight_reference] = product_cotangents(&input, &weight, &seed).await?;

    let region = async |[input, weight]: [MeshValue; 2]| {
        let sum = input.linear_partial(&weight).await?.all_reduce(SLICE).await?;
        Ok([RegionOutput::from(sum)])
    };
    let inputs = [tracked(&[3, 4], shard(1)), tracked(&[2, 4], shard(1))];
    let plan = Rc::new(dry_run(two(), inputs, region).await?);
    let exchange = Rc::new(LocalExchange::new());
    let local = async |slice| {
        let input = held(&input, 1, &pieces, slice).await?;
        let weight = held(&weight, 1, &pieces, slice).await?;
        Ok::<_, Error>([Some(input), Some(weight)])
    };
    let run = |slice, inputs| follow(&plan, at(slice), PASS, &Device::Cpu, exchange.clone(), inputs, region);
    let (first, second) = try_join(run(0, local(0).await?), run(1, local(1).await?)).await?;
    // The sum handed back is a leaf of the caller's own history.
    assert!(first.outputs()[0].as_ref().is_some_and(Tensor::requires_grad));
    // A replica's cotangent is the whole of it, the same at every coordinate.
    let cotangents = try_join(
        first.backward([Some(seed.clone())]),
        second.backward([Some(seed.clone())]),
    )
    .await?;
    for (slice, [input, weight]) in [(0, cotangents.0), (1, cotangents.1)] {
        let expected = held(&input_reference, 1, &pieces, slice).await?;
        assert_eq!(values(&input.unwrap()).await?, values(&expected).await?);
        let expected = held(&weight_reference, 1, &pieces, slice).await?;
        assert_eq!(values(&weight.unwrap()).await?, values(&expected).await?);
    }
    assert_eq!(exchange.pending(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn shards_and_their_gathering_send_one_whole_back() -> Result<()> {
    // The first slice holds two pieces that are not adjacent.
    let pieces = Arc::new(PieceMap::new(6, 1, &[1, 4], &[0, 1, 0], 2).unwrap());
    let whole = ramp(&[2, 6], 1.);
    let (to_shard, to_gathered) = (ramp(&[2, 6], 0.5), ramp(&[2, 6], 0.125));
    let region = async |[value]: [MeshValue; 1]| {
        let shard = value.take_shard(SLICE, 1, pieces.clone()).await?;
        let gathered = shard.all_gather(SLICE).await?;
        Ok([RegionOutput::from(shard), gathered.into()])
    };
    let plan = Rc::new(dry_run(two(), [tracked(&[2, 6], Spread::Replica)], region).await?);
    let exchange = Rc::new(LocalExchange::new());
    let run = |slice| {
        let inputs = [Some(whole.clone())];
        follow(&plan, at(slice), PASS, &Device::Cpu, exchange.clone(), inputs, region)
    };
    let (first, second) = try_join(run(0), run(1)).await?;
    let seeds = async |slice| {
        let shard = held(&to_shard, 1, &pieces, slice).await?;
        Ok::<_, Error>([Some(shard), Some(to_gathered.clone())])
    };
    let cotangents = try_join(first.backward(seeds(0).await?), second.backward(seeds(1).await?)).await?;
    // Each slice put in the cotangent of its own pieces, and each gets the whole of it.
    let expected = sum(&to_shard, &to_gathered).await?;
    for [cotangent] in [cotangents.0, cotangents.1] {
        assert_eq!(values(&cotangent.unwrap()).await?, expected);
    }
    assert_eq!(exchange.pending(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_replicated_use_returns_the_distinct_terms_via_the_requested_gradient_shards() -> Result<()> {
    let shard = |extent| Spread::Shard {
        tensor_axis: 0,
        pieces: Arc::new(PieceMap::new(extent, 1, &[1], &[0, 1], 2).unwrap()),
    };
    let samples = declared(over(shard(3)), &[3, 4], false);
    let gradient = over(shard(4));
    let mut gain = declared(MeshLayout::at(two(), at(1))?, &[4], true);
    gain.binding = Some(InputBinding {
        name: "gain".into(),
        gradient: GradientPlacement::Via(gradient.clone()),
        compute: over(Spread::Replica),
    });
    let region = async |[x, gain]: [MeshValue; 2]| Ok([RegionOutput::from(x.mul(&gain).await?)]);
    let plan = Rc::new(dry_run(two(), [samples, gain], region).await?);
    // Inputs 0 and 1, then broadcast, take the gradient cut, gather and multiply. Going
    // straight from storage to compute would miss the middle view and its return exchange.
    assert_eq!(
        plan.cotangent(clumsy_tensor::mesh::ValueId(3)).unwrap().layout,
        gradient
    );
    assert_eq!(plan.backward_entries().len(), 2);
    let exchange = Rc::new(LocalExchange::new());
    let run = async |slice| {
        let rows = if slice == 0 { 1 } else { 2 };
        let x = Tensor::from_slice(&vec![1. + f64::from(slice); rows * 4], &[rows, 4])?;
        let gain = (slice == 1).then(|| ramp(&[4], 1.));
        let run = follow(
            &plan,
            at(slice),
            PASS,
            &Device::Cpu,
            exchange.clone(),
            [Some(x), gain],
            region,
        )
        .await?;
        let seed = Tensor::from_slice(&vec![1f64; rows * 4], &[rows, 4])?;
        run.backward([Some(seed)]).await
    };
    let ([first, absent], [second, gain]) = try_join(run(0), run(1)).await?;
    assert!(first.is_none() && second.is_none() && absent.is_none());
    assert_eq!(values(&gain.unwrap()).await?, [5.; 4]);
    assert_eq!(exchange.pending(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn two_ways_of_sharding_one_value_are_gathered_apart() -> Result<()> {
    let ascending = Arc::new(PieceMap::new(4, 1, &[2], &[0, 1], 2).unwrap());
    let descending = Arc::new(PieceMap::new(4, 1, &[2], &[1, 0], 2).unwrap());
    let whole = ramp(&[2, 4], 1.);
    let (to_first, to_second) = (ramp(&[2, 4], 0.5), ramp(&[2, 4], 8.));
    let region = async |[value]: [MeshValue; 1]| {
        let first = value.take_shard(SLICE, 1, ascending.clone()).await?;
        let second = value.take_shard(SLICE, 1, descending.clone()).await?;
        Ok([RegionOutput::from(first), second.into()])
    };
    let plan = Rc::new(dry_run(two(), [tracked(&[2, 4], Spread::Replica)], region).await?);
    assert_eq!(plan.backward_entries().len(), 2);
    let exchange = Rc::new(LocalExchange::new());
    let run = |slice| {
        let inputs = [Some(whole.clone())];
        follow(&plan, at(slice), PASS, &Device::Cpu, exchange.clone(), inputs, region)
    };
    let (first, second) = try_join(run(0), run(1)).await?;
    let seeds = async |slice| {
        let first = held(&to_first, 1, &ascending, slice).await?;
        let second = held(&to_second, 1, &descending, slice).await?;
        Ok::<_, Error>([Some(first), Some(second)])
    };
    let cotangents = try_join(first.backward(seeds(0).await?), second.backward(seeds(1).await?)).await?;
    let expected = sum(&to_first, &to_second).await?;
    for [cotangent] in [cotangents.0, cotangents.1] {
        assert_eq!(values(&cotangent.unwrap()).await?, expected);
    }
    assert_eq!(exchange.pending(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_slice_with_nothing_to_send_sends_zeros() -> Result<()> {
    let pieces = Arc::new(PieceMap::new(4, 1, &[2], &[0, 1], 2).unwrap());
    let whole = ramp(&[2, 4], 1.);
    let region = async |[value]: [MeshValue; 1]| {
        let shard = value.take_shard(SLICE, 1, pieces.clone()).await?;
        Ok([RegionOutput::from(shard)])
    };
    let plan = Rc::new(dry_run(two(), [tracked(&[2, 4], Spread::Replica)], region).await?);
    let exchange = Rc::new(LocalExchange::new());
    let run = |slice| {
        let inputs = [Some(whole.clone())];
        follow(&plan, at(slice), PASS, &Device::Cpu, exchange.clone(), inputs, region)
    };
    let (first, second) = try_join(run(0), run(1)).await?;
    // Only the second slice has a cotangent for its pieces. The first still takes part.
    let seed = Tensor::from_slice(&[1.5f64, 2., 3.5, 4.], &[2, 2])?;
    let cotangents = try_join(first.backward([None]), second.backward([Some(seed)])).await?;
    for [cotangent] in [cotangents.0, cotangents.1] {
        assert_eq!(values(&cotangent.unwrap()).await?, [0., 0., 1.5, 2., 0., 0., 3.5, 4.]);
    }
    assert_eq!(exchange.pending(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_scattered_reduction_gathers_its_cotangent_first() -> Result<()> {
    let pieces = Arc::new(PieceMap::new(4, 1, &[2], &[0, 1], 2).unwrap());
    let rows = Arc::new(PieceMap::new(3, 1, &[1], &[1, 0], 2).unwrap());
    let shard = |tensor_axis| Spread::Shard {
        tensor_axis,
        pieces: pieces.clone(),
    };
    let input = ramp(&[3, 4], 0.5);
    let weight = ramp(&[2, 4], 0.25);
    let seed = ramp(&[3, 2], 1.);
    let [input_reference, weight_reference] = product_cotangents(&input, &weight, &seed).await?;

    let region = async |[input, weight]: [MeshValue; 2]| {
        let partial = input.linear_partial(&weight).await?;
        Ok([RegionOutput::from(
            partial.reduce_scatter(SLICE, 0, rows.clone()).await?,
        )])
    };
    let inputs = [tracked(&[3, 4], shard(1)), tracked(&[2, 4], shard(1))];
    let plan = Rc::new(dry_run(two(), inputs, region).await?);
    let exchange = Rc::new(LocalExchange::new());
    let local = async |slice| {
        let input = held(&input, 1, &pieces, slice).await?;
        let weight = held(&weight, 1, &pieces, slice).await?;
        Ok::<_, Error>([Some(input), Some(weight)])
    };
    let run = |slice, inputs| follow(&plan, at(slice), PASS, &Device::Cpu, exchange.clone(), inputs, region);
    let (first, second) = try_join(run(0, local(0).await?), run(1, local(1).await?)).await?;
    let seeds = async |slice| Ok::<_, Error>([Some(held(&seed, 0, &rows, slice).await?)]);
    let cotangents = try_join(first.backward(seeds(0).await?), second.backward(seeds(1).await?)).await?;
    for (slice, [input, weight]) in [(0, cotangents.0), (1, cotangents.1)] {
        let expected = held(&input_reference, 1, &pieces, slice).await?;
        assert_eq!(values(&input.unwrap()).await?, values(&expected).await?);
        let expected = held(&weight_reference, 1, &pieces, slice).await?;
        assert_eq!(values(&weight.unwrap()).await?, values(&expected).await?);
    }
    assert_eq!(exchange.pending(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_replica_used_with_shards_gets_the_sum_of_what_they_send() -> Result<()> {
    // The weight is sharded over its rows, so each slice computes some columns of the product.
    let rows = Arc::new(PieceMap::new(2, 1, &[1], &[0, 1], 2).unwrap());
    let by_row = Spread::Shard {
        tensor_axis: 0,
        pieces: rows.clone(),
    };
    let input = ramp(&[3, 4], 0.5);
    let weight = ramp(&[2, 4], 0.25);
    let seed = ramp(&[3, 2], 1.);
    let [input_reference, weight_reference] = product_cotangents(&input, &weight, &seed).await?;

    let region = async |[input, weight]: [MeshValue; 2]| Ok([RegionOutput::from(input.linear(&weight).await?)]);
    let inputs = [tracked(&[3, 4], Spread::Replica), tracked(&[2, 4], by_row)];
    let plan = Rc::new(dry_run(two(), inputs, region).await?);
    assert_eq!(plan.backward_entries().len(), 1);
    let exchange = Rc::new(LocalExchange::new());
    let local = async |slice| Ok::<_, Error>([Some(input.clone()), Some(held(&weight, 0, &rows, slice).await?)]);
    let run = |slice, inputs| follow(&plan, at(slice), PASS, &Device::Cpu, exchange.clone(), inputs, region);
    let (first, second) = try_join(run(0, local(0).await?), run(1, local(1).await?)).await?;
    let seeds = async |slice| Ok::<_, Error>([Some(held(&seed, 1, &rows, slice).await?)]);
    let cotangents = try_join(first.backward(seeds(0).await?), second.backward(seeds(1).await?)).await?;
    for (slice, [input, weight]) in [(0, cotangents.0), (1, cotangents.1)] {
        assert_eq!(values(&input.unwrap()).await?, values(&input_reference).await?);
        let expected = held(&weight_reference, 0, &rows, slice).await?;
        assert_eq!(values(&weight.unwrap()).await?, values(&expected).await?);
    }
    assert_eq!(exchange.pending(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_root_gets_the_cotangent_of_what_it_handed_out() -> Result<()> {
    let rows = Arc::new(PieceMap::new(2, 1, &[1], &[0, 1], 2).unwrap());
    let by_row = Spread::Shard {
        tensor_axis: 0,
        pieces: rows.clone(),
    };
    let input = ramp(&[3, 4], 0.5);
    let weight = ramp(&[2, 4], 0.25);
    let seed = ramp(&[3, 2], 1.);
    let [input_reference, _] = product_cotangents(&input, &weight, &seed).await?;

    let region = async |[input, weight]: [MeshValue; 2]| {
        let copy = input.broadcast_from(SLICE, 0).await?;
        Ok([RegionOutput::from(copy.linear(&weight).await?)])
    };
    let pinned = declared(MeshLayout::at(two(), at(0)).unwrap(), &[3, 4], true);
    let plan = Rc::new(dry_run(two(), [pinned, declared(over(by_row), &[2, 4], false)], region).await?);
    let exchange = Rc::new(LocalExchange::new());
    let local = async |slice| {
        let weight = held(&weight, 0, &rows, slice).await?;
        Ok::<_, Error>([(slice == 0).then(|| input.clone()), Some(weight)])
    };
    let run = |slice, inputs| follow(&plan, at(slice), PASS, &Device::Cpu, exchange.clone(), inputs, region);
    let (root, other) = try_join(run(0, local(0).await?), run(1, local(1).await?)).await?;
    let seeds = async |slice| Ok::<_, Error>([Some(held(&seed, 1, &rows, slice).await?)]);
    // The other slice tracks no input of its own and still sends its share of the sum.
    let (root, other) = try_join(root.backward(seeds(0).await?), other.backward(seeds(1).await?)).await?;
    let [cotangent, untracked] = root;
    assert_eq!(values(&cotangent.unwrap()).await?, values(&input_reference).await?);
    assert!(untracked.is_none() && other.iter().all(Option::is_none));
    assert_eq!(exchange.pending(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn the_row_says_what_is_tracked() -> Result<()> {
    let whole = ramp(&[3], 0.5);
    let seed = ramp(&[3], 1.);
    let region = async |[value]: [MeshValue; 1]| Ok([RegionOutput::from(value.silu().await?)]);
    let input = || [tracked(&[3], Spread::Replica)];
    let recorded = Rc::new(dry_run(two(), input(), region).await?);
    let silent = Rc::new(no_grad(dry_run(two(), input(), region)).await?);
    let exchange = Rc::new(LocalExchange::new());

    // Recording is off around the run, and the row still asks for a history.
    let inputs = [Some(whole.clone())];
    let run = no_grad(follow(
        &recorded,
        at(0),
        PASS,
        &Device::Cpu,
        exchange.clone(),
        inputs,
        region,
    ))
    .await?;
    assert!(run.outputs()[0].as_ref().is_some_and(Tensor::requires_grad));
    let [cotangent] = run.backward([Some(seed.clone())]).await?;
    let leaf = whole.with_grad()?;
    let reference = backward(&leaf.silu().await?, Some(&seed), BackwardMode::Detached).await?;
    let expected = reference.get(&leaf)?.expect("a cotangent");
    assert_eq!(values(&cotangent.unwrap()).await?, values(expected).await?);

    // A row planned with recording off tracks no step, whatever the caller's tensor carries.
    let run = || {
        let inputs = [Some(leaf.clone())];
        follow(&silent, at(0), PASS, &Device::Cpu, exchange.clone(), inputs, region)
    };
    let quiet = run().await?;
    assert!(
        quiet.outputs()[0]
            .as_ref()
            .is_some_and(|output| !output.requires_grad())
    );
    // Its output takes no cotangent, and the tracked input gets the zero nothing sent back.
    let error = run().await?.backward([Some(seed)]).await.unwrap_err();
    assert_eq!(refusal(&error).cause, Cause::Cotangent { output: 0 });
    let [cotangent] = quiet.backward([None]).await?;
    assert_eq!(values(&cotangent.unwrap()).await?, [0.; 3]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_cotangent_that_does_not_fit_is_refused_before_anything_is_sent() -> Result<()> {
    let pieces = Arc::new(PieceMap::new(4, 1, &[2], &[0, 1], 2).unwrap());
    let whole = ramp(&[2, 4], 1.);
    let region = async |[value]: [MeshValue; 1]| {
        let shard = value.take_shard(SLICE, 1, pieces.clone()).await?;
        Ok([RegionOutput::from(value), shard.into()])
    };
    let plan = Rc::new(dry_run(two(), [tracked(&[2, 4], Spread::Replica)], region).await?);
    let exchange = Rc::new(LocalExchange::new());
    let run = |input: &Tensor| {
        let inputs = [Some(input.clone())];
        follow(&plan, at(0), PASS, &Device::Cpu, exchange.clone(), inputs, region)
    };
    // The second output is this slice's pieces, not the whole.
    let seeds = [Some(whole.clone()), Some(whole.clone())];
    let error = run(&whole).await?.backward(seeds).await.unwrap_err();
    assert_eq!(refusal(&error).cause, Cause::Cotangent { output: 1 });
    // Nor does a cotangent of another element type fit.
    let narrow = whole.to_dtype(DType::F32).await?;
    let error = run(&whole).await?.backward([Some(narrow), None]).await.unwrap_err();
    assert_eq!(refusal(&error).cause, Cause::Cotangent { output: 0 });
    assert_eq!(exchange.pending(), 0);

    // A caller's tensor that wants its cotangent in another type is turned down at the start.
    let Err(error) = run(&whole.with_grad_dtype(DType::F32)?).await else {
        panic!("the input declares another cotangent type");
    };
    let fault = InputFault::Cotangent;
    assert_eq!(refusal(&error).cause, Cause::Input { input: 0, fault });
    Ok(())
}

#[clumsy_compute_macros::test]
async fn half_precision_values_send_single_precision_cotangents() -> Result<()> {
    let rows = Arc::new(PieceMap::new(2, 1, &[1], &[0, 1], 2).unwrap());
    let by_row = Spread::Shard {
        tensor_axis: 0,
        pieces: rows.clone(),
    };
    let input = ramp(&[3, 4], 0.5).to_dtype(DType::BF16).await?;
    let weight = ramp(&[2, 4], 0.25).to_dtype(DType::BF16).await?;
    let seed = ramp(&[3, 2], 1.).to_dtype(DType::F32).await?;
    let [input_reference, weight_reference] = product_cotangents(&input, &weight, &seed).await?;
    let floats = async |tensor: &Tensor| {
        let dense = cat(&[tensor.clone()][..], 0).await?;
        Ok::<_, Error>(dense.as_slice::<f32>()?.to_vec())
    };

    let region = async |[input, weight]: [MeshValue; 2]| Ok([RegionOutput::from(input.linear(&weight).await?)]);
    let half = |declared: Declared| Declared {
        label: ValueLabel {
            format: StorageFormat::Dense(DType::BF16),
            ..declared.label
        },
        ..declared
    };
    let inputs = [tracked(&[3, 4], Spread::Replica), tracked(&[2, 4], by_row)].map(half);
    let plan = Rc::new(dry_run(two(), inputs, region).await?);
    let exchange = Rc::new(LocalExchange::new());
    let local = async |slice| Ok::<_, Error>([Some(input.clone()), Some(held(&weight, 0, &rows, slice).await?)]);
    let run = |slice, inputs| follow(&plan, at(slice), PASS, &Device::Cpu, exchange.clone(), inputs, region);
    let (first, second) = try_join(run(0, local(0).await?), run(1, local(1).await?)).await?;
    assert_eq!(first.outputs()[0].as_ref().map(Tensor::dtype), Some(DType::BF16));
    let seeds = async |slice| Ok::<_, Error>([Some(held(&seed, 1, &rows, slice).await?)]);
    let cotangents = try_join(first.backward(seeds(0).await?), second.backward(seeds(1).await?)).await?;
    for (slice, [input, weight]) in [(0, cotangents.0), (1, cotangents.1)] {
        let (input, weight) = (input.unwrap(), weight.unwrap());
        assert_eq!((input.dtype(), weight.dtype()), (DType::F32, DType::F32));
        assert_eq!(floats(&input).await?, floats(&input_reference).await?);
        let expected = held(&weight_reference, 0, &rows, slice).await?;
        assert_eq!(floats(&weight).await?, floats(&expected).await?);
    }
    assert_eq!(exchange.pending(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_sum_of_squares_adds_its_terms_and_sends_twice_the_value_back() -> Result<()> {
    // The first slice holds two pieces that are not adjacent, and four of the seven columns.
    let pieces = Arc::new(PieceMap::new(7, 1, &[1, 4], &[0, 1, 0], 2).unwrap());
    // The scattered sum goes the other way round: the second slice holds its first row.
    let rows = Arc::new(PieceMap::new(3, 1, &[1], &[1, 0], 2).unwrap());
    let shard = Spread::Shard {
        tensor_axis: 1,
        pieces: pieces.clone(),
    };
    // Every term is a multiple of a quarter, so the sums are exact in any order.
    let input = ramp(&[3, 7], 0.5);
    let (to_whole, to_rows) = (ramp(&[3, 1], 1.), ramp(&[3, 1], 0.25));

    let leaf = input.with_grad()?;
    let reference = sum_squares_to_shape(&leaf, &[3, 1]).await?;
    let seed = to_whole.add(&to_rows).await?;
    let grads = backward(&reference, Some(&seed), BackwardMode::Detached).await?;
    let cotangent = grads.get(&leaf)?.expect("an input cotangent").clone();

    let region = async |[input]: [MeshValue; 1]| {
        let squares = input.sum_squares(&[1]).await?;
        let whole = squares.all_reduce(SLICE).await?;
        let scattered = squares.reduce_scatter(SLICE, 0, rows.clone()).await?;
        Ok([RegionOutput::from(whole), scattered.into()])
    };
    let plan = Rc::new(dry_run(two(), [tracked(&[3, 7], shard)], region).await?);
    let exchange = Rc::new(LocalExchange::new());
    let local = async |slice| Ok::<_, Error>([Some(held(&input, 1, &pieces, slice).await?)]);
    let run = |slice, inputs| follow(&plan, at(slice), PASS, &Device::Cpu, exchange.clone(), inputs, region);
    let (first, second) = try_join(run(0, local(0).await?), run(1, local(1).await?)).await?;
    for (slice, run) in [(0, &first), (1, &second)] {
        let [whole, scattered] = run.outputs();
        assert_eq!(values(whole.as_ref().unwrap()).await?, values(&reference).await?);
        let expected = held(&reference, 0, &rows, slice).await?;
        assert_eq!(values(scattered.as_ref().unwrap()).await?, values(&expected).await?);
    }
    let seeds = async |slice| {
        let scattered = held(&to_rows, 0, &rows, slice).await?;
        Ok::<_, Error>([Some(to_whole.clone()), Some(scattered)])
    };
    let cotangents = try_join(first.backward(seeds(0).await?), second.backward(seeds(1).await?)).await?;
    for (slice, [share]) in [(0, cotangents.0), (1, cotangents.1)] {
        let expected = held(&cotangent, 1, &pieces, slice).await?;
        assert_eq!(values(&share.unwrap()).await?, values(&expected).await?);
    }
    assert_eq!(exchange.pending(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_weighted_mean_divides_what_its_owners_add_up() -> Result<()> {
    // The first slice holds two pieces that are not adjacent, and four of the seven columns.
    let pieces = Arc::new(PieceMap::new(7, 1, &[1, 4], &[0, 1, 0], 2).unwrap());
    let rows = Arc::new(PieceMap::new(3, 1, &[1], &[1, 0], 2).unwrap());
    let shard = || Spread::Shard {
        tensor_axis: 1,
        pieces: pieces.clone(),
    };
    // Every value is a short binary fraction and the weights of a row add up to a power of
    // two, so no step rounds, in whichever order the shares are added.
    let input = ramp(&[3, 7], 0.5);
    let row = [1., 1., 1., 1., 1., 1., 2.];
    let weights: Vec<f64> = [1., 2., 0.5]
        .iter()
        .flat_map(|scale| row.map(|weight| scale * weight))
        .collect();
    let weights = Tensor::from_slice(&weights, &[3, 7])?;
    let (to_whole, to_rows) = (ramp(&[3, 1], 1.), ramp(&[3, 1], 0.25));

    let (leaf, weight_leaf) = (input.with_grad()?, weights.with_grad()?);
    let reference = weighted_mean_to_shape(&leaf, &weight_leaf, &[3, 1]).await?;
    let seed = to_whole.add(&to_rows).await?;
    let grads = backward(&reference, Some(&seed), BackwardMode::Detached).await?;
    let input_reference = grads.get(&leaf)?.expect("an input cotangent").clone();
    let weight_reference = grads.get(&weight_leaf)?.expect("a weight cotangent").clone();

    let region = async |[input, weights]: [MeshValue; 2]| {
        let mean = input.weighted_mean(&weights, &[1]).await?;
        let whole = mean.all_reduce(SLICE).await?;
        let scattered = mean.reduce_scatter(SLICE, 0, rows.clone()).await?;
        Ok([RegionOutput::from(whole), scattered.into()])
    };
    let inputs = [tracked(&[3, 7], shard()), tracked(&[3, 7], shard())];
    let plan = Rc::new(dry_run(two(), inputs, region).await?);
    // One exchange for each reduction, and one to gather what the scattered mean sends back.
    assert_eq!(plan.forward_entries().len(), 2);
    assert_eq!(plan.backward_entries().len(), 1);
    let exchange = Rc::new(LocalExchange::new());
    let local = async |slice| {
        let input = held(&input, 1, &pieces, slice).await?;
        let weights = held(&weights, 1, &pieces, slice).await?;
        Ok::<_, Error>([Some(input), Some(weights)])
    };
    let run = |slice, inputs| follow(&plan, at(slice), PASS, &Device::Cpu, exchange.clone(), inputs, region);
    let (first, second) = try_join(run(0, local(0).await?), run(1, local(1).await?)).await?;
    for (slice, run) in [(0, &first), (1, &second)] {
        let [whole, scattered] = run.outputs();
        assert_eq!(values(whole.as_ref().unwrap()).await?, values(&reference).await?);
        let expected = held(&reference, 0, &rows, slice).await?;
        assert_eq!(values(scattered.as_ref().unwrap()).await?, values(&expected).await?);
    }
    let seeds = async |slice| {
        let scattered = held(&to_rows, 0, &rows, slice).await?;
        Ok::<_, Error>([Some(to_whole.clone()), Some(scattered)])
    };
    let cotangents = try_join(first.backward(seeds(0).await?), second.backward(seeds(1).await?)).await?;
    for (slice, [input, weight]) in [(0, cotangents.0), (1, cotangents.1)] {
        let expected = held(&input_reference, 1, &pieces, slice).await?;
        assert_eq!(values(&input.unwrap()).await?, values(&expected).await?);
        let expected = held(&weight_reference, 1, &pieces, slice).await?;
        assert_eq!(values(&weight.unwrap()).await?, values(&expected).await?);
    }
    assert_eq!(exchange.pending(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn weights_that_are_not_tracked_get_nothing_back() -> Result<()> {
    let pieces = Arc::new(PieceMap::new(4, 1, &[1], &[0, 1], 2).unwrap());
    let shard = || Spread::Shard {
        tensor_axis: 0,
        pieces: pieces.clone(),
    };
    // Four rows that count for one, three, two and two samples: eight in all, so the mean is
    // exact.
    let input = ramp(&[4, 2], 0.5);
    let counts = Tensor::from_slice(&[1., 1., 3., 3., 2., 2., 2., 2.], &[4, 2])?;
    let seed = ramp(&[1, 2], 1.);

    let leaf = input.with_grad()?;
    let reference = weighted_mean_to_shape(&leaf, &counts, &[1, 2]).await?;
    let grads = backward(&reference, Some(&seed), BackwardMode::Detached).await?;
    let cotangent = grads.get(&leaf)?.expect("an input cotangent").clone();

    let region = async |[input, counts]: [MeshValue; 2]| {
        let mean = input.weighted_mean(&counts, &[0]).await?;
        Ok([RegionOutput::from(mean.all_reduce(SLICE).await?)])
    };
    let inputs = [tracked(&[4, 2], shard()), declared(over(shard()), &[4, 2], false)];
    let plan = Rc::new(dry_run(two(), inputs, region).await?);
    let exchange = Rc::new(LocalExchange::new());
    let local = async |slice| {
        let input = held(&input, 0, &pieces, slice).await?;
        let counts = held(&counts, 0, &pieces, slice).await?;
        Ok::<_, Error>([Some(input), Some(counts)])
    };
    let run = |slice, inputs| follow(&plan, at(slice), PASS, &Device::Cpu, exchange.clone(), inputs, region);
    let (first, second) = try_join(run(0, local(0).await?), run(1, local(1).await?)).await?;
    for run in [&first, &second] {
        let [mean] = run.outputs();
        assert_eq!(values(mean.as_ref().unwrap()).await?, values(&reference).await?);
    }
    let cotangents = try_join(
        first.backward([Some(seed.clone())]),
        second.backward([Some(seed.clone())]),
    )
    .await?;
    for (slice, [input, counts]) in [(0, cotangents.0), (1, cotangents.1)] {
        let expected = held(&cotangent, 0, &pieces, slice).await?;
        assert_eq!(values(&input.unwrap()).await?, values(&expected).await?);
        assert!(counts.is_none());
    }
    assert_eq!(exchange.pending(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn the_reductions_keep_a_narrower_format() -> Result<()> {
    let pieces = Arc::new(PieceMap::new(4, 1, &[1], &[0, 1], 2).unwrap());
    let shard = || Spread::Shard {
        tensor_axis: 0,
        pieces: pieces.clone(),
    };
    // Multiples of a half weighed by counts that add up to eight: every result is exact in F32.
    let input = ramp(&[4, 2], 0.5).to_dtype(DType::F32).await?;
    let counts = Tensor::from_slice(&[1f32, 1., 3., 3., 2., 2., 2., 2.], &[4, 2])?;
    let squares = sum_squares_to_shape(&input, &[1, 2]).await?;
    let mean = weighted_mean_to_shape(&input, &counts, &[1, 2]).await?;

    let region = async |[input, counts]: [MeshValue; 2]| {
        let squares = input.sum_squares(&[0]).await?.all_reduce(SLICE).await?;
        let mean = input.weighted_mean(&counts, &[0]).await?.all_reduce(SLICE).await?;
        Ok([RegionOutput::from(squares), mean.into()])
    };
    let narrow = || {
        let mut declared = declared(over(shard()), &[4, 2], false);
        declared.label.format = StorageFormat::Dense(DType::F32);
        declared
    };
    let plan = Rc::new(dry_run(two(), [narrow(), narrow()], region).await?);
    let exchange = Rc::new(LocalExchange::new());
    let local = async |slice| {
        let input = held(&input, 0, &pieces, slice).await?;
        let counts = held(&counts, 0, &pieces, slice).await?;
        Ok::<_, Error>([Some(input), Some(counts)])
    };
    let run = |slice, inputs| follow(&plan, at(slice), PASS, &Device::Cpu, exchange.clone(), inputs, region);
    let (first, second) = try_join(run(0, local(0).await?), run(1, local(1).await?)).await?;
    let single =
        async |tensor: &Tensor| Ok::<_, Error>(cat(&[tensor.clone()][..], 0).await?.as_slice::<f32>()?.to_vec());
    for run in [&first, &second] {
        let [summed, divided] = run.outputs();
        let (summed, divided) = (summed.as_ref().unwrap(), divided.as_ref().unwrap());
        assert_eq!(single(summed).await?, single(&squares).await?);
        assert_eq!(single(divided).await?, single(&mean).await?);
    }
    assert_eq!(exchange.pending(), 0);
    Ok(())
}

/// Seven columns of which the second slice holds the first and the last three, so the lower
/// of two columns is not always at the lower slice.
fn crossed() -> Arc<PieceMap> {
    Arc::new(PieceMap::new(7, 1, &[1, 4], &[1, 0, 1], 2).unwrap())
}

#[clumsy_compute_macros::test]
async fn a_maximum_is_chosen_among_what_its_owners_hold() -> Result<()> {
    let pieces = crossed();
    let rows = Arc::new(PieceMap::new(3, 1, &[1], &[1, 0], 2).unwrap());
    let shard = Spread::Shard {
        tensor_axis: 1,
        pieces: pieces.clone(),
    };
    // The first row has its maximum in columns 0 and 2, which the second and the first slice
    // hold. The second row has it in columns 3 and 5, the other way round.
    #[rustfmt::skip]
    let input = Tensor::from_slice(&[
        5., 1., 5., 2., 0., 3., 4.,
        1., 2., 0., 7., 3., 7., 6.,
        0., 1., 2., 3., 4., 5., 9.,
    ], &[3, 7])?;
    let (to_whole, to_rows) = (ramp(&[3, 1], 1.), ramp(&[3, 1], 0.25));

    let leaf = input.with_grad()?;
    let (reference, selected) = max_with_index(&leaf, 1).await?;
    assert_eq!(indices(&selected).await?, [0, 3, 6]);
    let seed = to_whole.add(&to_rows).await?;
    let grads = backward(&reference, Some(&seed), BackwardMode::Detached).await?;
    let cotangent = grads.get(&leaf)?.expect("an input cotangent").clone();

    let region = async |[input]: [MeshValue; 1]| {
        let maximum = input.max_with_index(1).await?;
        let (whole, index) = maximum.all_reduce(SLICE).await?;
        let (scattered, scattered_index) = maximum.reduce_scatter(SLICE, 0, rows.clone()).await?;
        Ok([
            RegionOutput::from(whole),
            index.into(),
            scattered.into(),
            scattered_index.into(),
        ])
    };
    let plan = Rc::new(dry_run(two(), [tracked(&[3, 7], shard)], region).await?);
    // Each reduction collects the candidates and their indices, and the scattered maximum
    // gathers what its pieces send back.
    assert_eq!(plan.forward_entries().len(), 4);
    assert_eq!(plan.backward_entries().len(), 1);
    let exchange = Rc::new(LocalExchange::new());
    let local = async |slice| Ok::<_, Error>([Some(held(&input, 1, &pieces, slice).await?)]);
    let run = |slice, inputs| follow(&plan, at(slice), PASS, &Device::Cpu, exchange.clone(), inputs, region);
    let (first, second) = try_join(run(0, local(0).await?), run(1, local(1).await?)).await?;
    for (slice, run) in [(0, &first), (1, &second)] {
        let [whole, index, scattered, scattered_index] = run.outputs();
        let (whole, index) = (whole.as_ref().unwrap(), index.as_ref().unwrap());
        assert!(whole.requires_grad() && !index.requires_grad());
        assert_eq!(values(whole).await?, values(&reference).await?);
        assert_eq!(indices(index).await?, indices(&selected).await?);
        let expected = held(&reference, 0, &rows, slice).await?;
        assert_eq!(values(scattered.as_ref().unwrap()).await?, values(&expected).await?);
        let expected = held(&selected, 0, &rows, slice).await?;
        assert_eq!(
            indices(scattered_index.as_ref().unwrap()).await?,
            indices(&expected).await?
        );
    }
    let seeds = async |slice| {
        let scattered = held(&to_rows, 0, &rows, slice).await?;
        Ok::<_, Error>([Some(to_whole.clone()), None, Some(scattered), None])
    };
    let cotangents = try_join(first.backward(seeds(0).await?), second.backward(seeds(1).await?)).await?;
    // Only the selected element gets a cotangent, at the slice that holds it.
    for (slice, [share]) in [(0, cotangents.0), (1, cotangents.1)] {
        let expected = held(&cotangent, 1, &pieces, slice).await?;
        assert_eq!(values(&share.unwrap()).await?, values(&expected).await?);
    }
    assert_eq!(exchange.pending(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_maximum_takes_a_nan_and_the_lowest_index_as_one_owner_does() -> Result<()> {
    let pieces = crossed();
    let (nan, low) = (f64::NAN, f64::NEG_INFINITY);
    // A NaN at both slices, a NaN at one slice beside a greater number at the other, and a row
    // where every element is the least there is.
    #[rustfmt::skip]
    let exact = Tensor::from_slice(&[
        1., nan, 9., 2., nan, 0., 3.,
        1., 9., 2., 3., nan, 0., 0.,
        low, low, low, low, low, low, low,
    ], &[3, 7])?;
    let region = async |[input]: [MeshValue; 1]| {
        let (maximum, index) = input.max_with_index(1).await?.all_reduce(SLICE).await?;
        Ok([RegionOutput::from(maximum), index.into()])
    };
    let bits = async |tensor: &Tensor| {
        let wide = tensor.to_dtype(DType::F64).await?;
        Ok::<_, Error>(values(&wide).await?.into_iter().map(f64::to_bits).collect::<Vec<_>>())
    };
    // Every element is exact in each format the maximum takes.
    for dtype in [DType::F64, DType::F32, DType::BF16] {
        let input = exact.to_dtype(dtype).await?;
        let (reference, selected) = max_with_index(&input, 1).await?;
        assert_eq!(indices(&selected).await?, [1, 4, 0]);

        let shard = Spread::Shard {
            tensor_axis: 1,
            pieces: pieces.clone(),
        };
        let mut declared = declared(over(shard), &[3, 7], false);
        declared.label.format = StorageFormat::Dense(dtype);
        let plan = Rc::new(dry_run(two(), [declared], region).await?);
        let exchange = Rc::new(LocalExchange::new());
        let local = async |slice| Ok::<_, Error>([Some(held(&input, 1, &pieces, slice).await?)]);
        let run = |slice, inputs| follow(&plan, at(slice), PASS, &Device::Cpu, exchange.clone(), inputs, region);
        let (first, second) = try_join(run(0, local(0).await?), run(1, local(1).await?)).await?;
        for run in [&first, &second] {
            let [maximum, index] = run.outputs();
            let maximum = maximum.as_ref().unwrap();
            assert_eq!(maximum.dtype(), dtype);
            assert_eq!(bits(maximum).await?, bits(&reference).await?);
            assert_eq!(indices(index.as_ref().unwrap()).await?, indices(&selected).await?);
        }
        assert_eq!(exchange.pending(), 0);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_half_precision_maximum_sends_its_cotangent_to_the_winner() -> Result<()> {
    let pieces = crossed();
    let shard = Spread::Shard {
        tensor_axis: 1,
        pieces: pieces.clone(),
    };
    // Equal maxima at different slices, as in double precision: every element is exact in BF16.
    #[rustfmt::skip]
    let exact = Tensor::from_slice(&[
        5., 1., 5., 2., 0., 3., 4.,
        1., 2., 0., 7., 3., 7., 6.,
        0., 1., 2., 3., 4., 5., 9.,
    ], &[3, 7])?;
    let input = exact.to_dtype(DType::BF16).await?;
    let seed = ramp(&[3, 1], 1.).to_dtype(DType::F32).await?;

    let leaf = input.with_grad()?;
    let (reference, selected) = max_with_index(&leaf, 1).await?;
    assert_eq!(indices(&selected).await?, [0, 3, 6]);
    let grads = backward(&reference, Some(&seed), BackwardMode::Detached).await?;
    let cotangent = grads.get(&leaf)?.expect("an input cotangent").clone();
    let floats = async |tensor: &Tensor| {
        let single = tensor.to_dtype(DType::F32).await?;
        Ok::<_, Error>(cat(&[single][..], 0).await?.as_slice::<f32>()?.to_vec())
    };

    let region = async |[input]: [MeshValue; 1]| {
        let (maximum, index) = input.max_with_index(1).await?.all_reduce(SLICE).await?;
        Ok([RegionOutput::from(maximum), index.into()])
    };
    let mut declared = tracked(&[3, 7], shard);
    declared.label.format = StorageFormat::Dense(DType::BF16);
    let plan = Rc::new(dry_run(two(), [declared], region).await?);
    let exchange = Rc::new(LocalExchange::new());
    let local = async |slice| Ok::<_, Error>([Some(held(&input, 1, &pieces, slice).await?)]);
    let run = |slice, inputs| follow(&plan, at(slice), PASS, &Device::Cpu, exchange.clone(), inputs, region);
    let (first, second) = try_join(run(0, local(0).await?), run(1, local(1).await?)).await?;
    for run in [&first, &second] {
        let [maximum, index] = run.outputs();
        let maximum = maximum.as_ref().unwrap();
        assert_eq!(maximum.dtype(), DType::BF16);
        assert_eq!(floats(maximum).await?, floats(&reference).await?);
        assert_eq!(indices(index.as_ref().unwrap()).await?, indices(&selected).await?);
    }
    let seeds = || [Some(seed.clone()), None];
    let cotangents = try_join(first.backward(seeds()), second.backward(seeds())).await?;
    // The cotangent is single precision and reaches the selected element only.
    for (slice, [share]) in [(0, cotangents.0), (1, cotangents.1)] {
        let share = share.unwrap();
        assert_eq!(share.dtype(), DType::F32);
        let expected = held(&cotangent, 1, &pieces, slice).await?;
        assert_eq!(floats(&share).await?, floats(&expected).await?);
    }
    assert_eq!(exchange.pending(), 0);
    Ok(())
}
