//! A gated feed-forward block whose inner axis is shared out over the slices of a mesh, against
//! one owner computing the same block with plain tensors.

use std::rc::Rc;
use std::sync::Arc;

use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::mesh::{
    Declared,
    Exchange,
    ExchangeEntry,
    ExchangeKey,
    GangExchange,
    Landing,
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
use clumsy_tensor::operation::shape::cat;
use clumsy_tensor::{
    DType,
    Device,
    Error,
    Result,
    StorageFormat,
    Tensor,
};
use futures_util::FutureExt as _;
use futures_util::future::{
    LocalBoxFuture,
    try_join_all,
};

#[path = "common/gang.rs"]
mod gang;

const SLICE: MeshAxis = MeshAxis::Slice;
const PASS: u64 = 23;
/// The width of the activations the block reads and writes.
const WIDTH: usize = 4;
/// The width of the inner axis, the one the slices share out.
const INNER: usize = 5;
/// The dimensions of the block's inputs: activations, scale, and the gate, up and down weights.
const DIMS: [&[usize]; 5] = [
    &[2, 3, WIDTH],
    &[WIDTH],
    &[INNER, WIDTH],
    &[INNER, WIDTH],
    &[WIDTH, INNER],
];
/// The tensor axis of each input that runs along the inner axis.
const CUT: [Option<usize>; 5] = [None, None, Some(0), Some(0), Some(1)];
/// The element types the block is checked in, each with how far a sum split between owners may
/// land from the same sum added by one.
const CASES: [(DType, f64); 2] = [(DType::F64, 1e-12), (DType::F32, 1e-5)];

/// `down(silu(gate(h)) * up(h)) + h` with `h = x * scale`.
///
/// The activations and the scale are whole at every slice. The gate and up weights are cut by
/// output row and the down weight by input column, so each slice computes its part of the inner
/// axis and a contribution to the sum the down projection ends in.
async fn block([x, scale, gate, up, down]: [MeshValue; 5]) -> Result<[RegionOutput; 1]> {
    let hidden = x.mul(&scale).await?;
    let gated = hidden.linear(&gate).await?.silu().await?;
    let inner = gated.mul(&hidden.linear(&up).await?).await?;
    let sum = inner.linear_partial(&down).await?.all_reduce(SLICE).await?;
    Ok([sum.add(&hidden).await?.into()])
}

/// What one owner of everything computes from the whole inputs.
async fn plain([x, scale, gate, up, down]: &[Tensor; 5]) -> Result<Tensor> {
    let hidden = x.mul(scale).await?;
    let gated = hidden.matmul(&gate.transpose(-2, -1)?, None).await?.silu().await?;
    let inner = gated.mul(&hidden.matmul(&up.transpose(-2, -1)?, None).await?).await?;
    inner.matmul(&down.transpose(-2, -1)?, None).await?.add(&hidden).await
}

/// A caller's use of the block's output: its cotangent there is `seed` twice.
async fn used_twice(output: &Tensor, seed: &Tensor) -> Result<clumsy_tensor::autograd::GradStore> {
    backward(&output.add(output).await?, Some(seed), BackwardMode::Detached).await
}

/// The output of one owner of everything, and the cotangent of each whole input.
async fn single_owner(wholes: &[Tensor; 5], seed: &Tensor) -> Result<(Tensor, [Tensor; 5])> {
    let leaves = wholes.each_ref().map(|whole| whole.with_grad().unwrap());
    let output = plain(&leaves).await?;
    let grads = used_twice(&output, seed).await?;
    let cotangents = leaves
        .each_ref()
        .map(|leaf| grads.get(leaf).unwrap().expect("a cotangent").clone());
    Ok((output.detach(), cotangents))
}

/// Values between -1 and 1 of both signs, in row-major order.
async fn wave(dims: &[usize], phase: f64, dtype: DType) -> Result<Tensor> {
    let count: usize = dims.iter().product();
    let values: Vec<f64> = (0..count).map(|index| (0.7 * index as f64 + phase).sin()).collect();
    Tensor::from_slice(&values, dims)?.to_dtype(dtype).await
}

async fn wholes(dtype: DType) -> Result<[Tensor; 5]> {
    let mut wholes = Vec::new();
    for (input, dims) in DIMS.into_iter().enumerate() {
        wholes.push(wave(dims, 0.4 + input as f64, dtype).await?);
    }
    Ok(wholes.try_into().expect("five inputs"))
}

async fn values(tensor: &Tensor) -> Result<Vec<f64>> {
    let dense = tensor.to_dtype(DType::F64).await?.contiguous().await?;
    Ok(dense.as_slice::<f64>()?.to_vec())
}

/// How far `actual` is from `expected` where they differ most, in units of the expected
/// element or of one, whichever is larger.
async fn distance(actual: &Tensor, expected: &Tensor) -> Result<f64> {
    assert_eq!(actual.shape(), expected.shape());
    let (actual, expected) = (values(actual).await?, values(expected).await?);
    let apart = |(actual, expected): (&f64, &f64)| (actual - expected).abs() / expected.abs().max(1.);
    // A distance that is not a number stays one: `f64::max` would drop it.
    let further = |most: f64, apart: f64| if apart.is_nan() || apart > most { apart } else { most };
    Ok(actual.iter().zip(&expected).map(apart).fold(0., further))
}

/// What the slice `holder` has of the whole `input`: all of a replica, its pieces of a shard.
async fn held(whole: &Tensor, input: usize, pieces: &PieceMap, holder: u32) -> Result<Tensor> {
    let Some(tensor_axis) = CUT[input] else {
        return Ok(whole.clone());
    };
    let parts = pieces
        .held_by(holder)
        .ranges()
        .map(|(global, _)| whole.narrow(tensor_axis, global.start, global.len()))
        .collect::<Result<Vec<_>>>()?;
    cat(&parts[..], tensor_axis).await
}

/// The row of [`block`] on `mesh`, with every input tracked and the inner axis cut by `pieces`
/// along the slices.
async fn row(mesh: MeshShape, pieces: &Arc<PieceMap>, dtype: DType) -> Result<Rc<SemanticPlan>> {
    let inputs = core::array::from_fn(|input| {
        let spread = match CUT[input] {
            Some(tensor_axis) => Spread::Shard {
                tensor_axis,
                pieces: pieces.clone(),
            },
            None => Spread::Replica,
        };
        let layout = MeshLayout::at(mesh, MeshCoord::ORIGIN).unwrap();
        let label = ValueLabel {
            layout: layout.across(SLICE, spread).unwrap(),
            dims: DIMS[input].into(),
            format: StorageFormat::Dense(dtype),
        };
        Declared { label, tracked: true }
    });
    Ok(Rc::new(dry_run(mesh, inputs, block).await?))
}

/// One slice follows `plan` over `exchange`, uses its output as the single owner does and sends
/// the cotangent back. Gives the slice's output and the cotangents of what it holds of the
/// inputs.
async fn slice(
    plan: &Rc<SemanticPlan>,
    pieces: &PieceMap,
    wholes: &[Tensor; 5],
    seed: &Tensor,
    at: u32,
    exchange: Rc<dyn Exchange>,
) -> Result<(Tensor, [Tensor; 5])> {
    let mut local = Vec::new();
    for (input, whole) in wholes.iter().enumerate() {
        local.push(Some(held(whole, input, pieces, at).await?));
    }
    let local = <[Option<Tensor>; 5]>::try_from(local).expect("five inputs");
    let coord = MeshCoord::new(0, 0, at);
    let run = follow(plan, coord, PASS, &Device::Cpu, exchange, local, block).await?;
    // The output is where the block's history ends: the caller's gradient stops there.
    let output = run.outputs()[0].clone().expect("a replica lives at every slice");
    let read = used_twice(&output, seed).await?;
    let cotangent = read.get(&output)?.expect("the output is a leaf").clone();
    assert_eq!(values(&cotangent).await?, values(&seed.add(seed).await?).await?);
    let returned = run.backward([Some(cotangent)]).await?;
    Ok((
        output,
        returned.map(|cotangent| cotangent.expect("every input is tracked")),
    ))
}

/// Every slice of the row runs [`slice`] over the one `exchange`.
async fn slices(
    plan: &Rc<SemanticPlan>,
    pieces: &PieceMap,
    wholes: &[Tensor; 5],
    seed: &Tensor,
    exchange: &Rc<dyn Exchange>,
) -> Result<Vec<(Tensor, [Tensor; 5])>> {
    let count = plan.mesh().extent(SLICE);
    try_join_all((0..count).map(|at| slice(plan, pieces, wholes, seed, at, exchange.clone()))).await
}

/// The values of what each slice saw: its output, then its five cotangents.
async fn seen_values(seen: &[(Tensor, [Tensor; 5])]) -> Result<Vec<Vec<Vec<f64>>>> {
    let mut all = Vec::new();
    for (output, cotangents) in seen {
        let mut one = vec![values(output).await?];
        for cotangent in cotangents {
            one.push(values(cotangent).await?);
        }
        all.push(one);
    }
    Ok(all)
}

/// A hand-off with nobody on the other side: it carries nothing.
struct Nobody;

impl Exchange for Nobody {
    fn send<'a>(&'a self, key: ExchangeKey, _: &'a Tensor) -> LocalBoxFuture<'a, Result<()>> {
        async move { Err(Error::msg(format!("{key:?} has no receiver"))) }.boxed_local()
    }

    fn receive<'a>(&'a self, key: ExchangeKey, _: Landing<'a>) -> LocalBoxFuture<'a, Result<Tensor>> {
        async move { Err(Error::msg(format!("{key:?} has no sender"))) }.boxed_local()
    }

    fn poison(&self, _: &str) {}
}

/// The first slice holds the two outer pieces of the inner axis and the second the one between.
fn two_owners() -> (MeshShape, Arc<PieceMap>) {
    let pieces = PieceMap::new(INNER, 1, &[1, 3], &[0, 1, 0], 2).unwrap();
    (MeshShape::new(1, 1, 2).unwrap(), Arc::new(pieces))
}

#[clumsy_compute_macros::test]
async fn a_world_of_one_computes_the_plain_block() -> Result<()> {
    for (dtype, split) in CASES {
        let wholes = wholes(dtype).await?;
        let seed = wave(DIMS[0], 9., dtype).await?;
        let (output, cotangents) = single_owner(&wholes, &seed).await?;

        // The row keeps its exchanges, and with one coordinate none of them has a peer.
        let pieces = Arc::new(PieceMap::whole(INNER));
        let plan = row(MeshShape::ONE, &pieces, dtype).await?;
        assert_eq!((plan.forward_entries().len(), plan.backward_entries().len()), (1, 1));
        let exchange: Rc<dyn Exchange> = Rc::new(Nobody);
        let seen = slices(&plan, &pieces, &wholes, &seed, &exchange).await?;
        let [(alone, returned)] = &seen[..] else {
            panic!("a World of one has one slice");
        };
        // The same operations on the same operands in the same order.
        assert_eq!(values(alone).await?, values(&output).await?);
        // The way back adds what reaches a value in an order of its own.
        for (returned, expected) in returned.iter().zip(&cotangents) {
            assert_eq!(returned.dtype(), dtype);
            assert!(distance(returned, expected).await? <= split);
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn two_slices_match_one_owner_forward_and_backward() -> Result<()> {
    for (dtype, split) in CASES {
        let wholes = wholes(dtype).await?;
        let seed = wave(DIMS[0], 9., dtype).await?;
        let (output, cotangents) = single_owner(&wholes, &seed).await?;

        let (mesh, pieces) = two_owners();
        let plan = row(mesh, &pieces, dtype).await?;
        // The sum of the down projection goes forward. Backward, both projections of the hidden
        // value send their shares of its cotangent through one exchange, and the skip adds its
        // own where the value is.
        assert_eq!(plan.forward_entries().len(), 1);
        let shared = |entry: &ExchangeEntry| matches!(entry, ExchangeEntry::Backward { uses, .. } if uses.len() == 2);
        assert!(matches!(plan.backward_entries(), [entry] if shared(entry)));

        let carrier = Rc::new(LocalExchange::new());
        let exchange: Rc<dyn Exchange> = carrier.clone();
        let seen = slices(&plan, &pieces, &wholes, &seed, &exchange).await?;
        assert_eq!(carrier.pending(), 0);
        // Every slice adds the same contributions in the same order, on the way forward and
        // on the way back to a value they all hold.
        assert_eq!(values(&seen[0].0).await?, values(&seen[1].0).await?);
        for input in (0..CUT.len()).filter(|&input| CUT[input].is_none()) {
            assert_eq!(values(&seen[0].1[input]).await?, values(&seen[1].1[input]).await?);
        }
        for (slice, (distributed, returned)) in (0..).zip(&seen) {
            assert_eq!(distributed.dtype(), dtype);
            assert!(distance(distributed, &output).await? <= split);
            // The activations and the scale get their whole cotangent at every slice, and each
            // weight the rows or columns the slice holds.
            for (input, (returned, whole)) in returned.iter().zip(&cotangents).enumerate() {
                let expected = held(whole, input, &pieces, slice).await?;
                assert_eq!(returned.dtype(), dtype);
                let apart = distance(returned, &expected).await?;
                assert!(apart <= split, "input {input} at slice {slice} is {apart} away");
            }
        }
    }
    Ok(())
}

/// A hand-off that loses what a backward exchange sends: the receiver gets zeros.
struct Severed {
    carrier: LocalExchange,
    /// The entries of the row that go forward. The backward ones come after them.
    forward: usize,
}

impl Exchange for Severed {
    fn send<'a>(&'a self, key: ExchangeKey, payload: &'a Tensor) -> LocalBoxFuture<'a, Result<()>> {
        async move {
            if (key.entry() as usize) < self.forward {
                return self.carrier.send(key, payload).await;
            }
            let nothing = payload.sub(payload).await?;
            self.carrier.send(key, &nothing).await
        }
        .boxed_local()
    }

    fn receive<'a>(&'a self, key: ExchangeKey, landing: Landing<'a>) -> LocalBoxFuture<'a, Result<Tensor>> {
        self.carrier.receive(key, landing)
    }

    fn poison(&self, cause: &str) {
        self.carrier.poison(cause);
    }
}

#[clumsy_compute_macros::test]
async fn without_the_way_back_only_the_shards_match() -> Result<()> {
    let (dtype, split) = CASES[0];
    let wholes = wholes(dtype).await?;
    let seed = wave(DIMS[0], 9., dtype).await?;
    let (output, cotangents) = single_owner(&wholes, &seed).await?;

    let (mesh, pieces) = two_owners();
    let plan = row(mesh, &pieces, dtype).await?;
    let exchange: Rc<dyn Exchange> = Rc::new(Severed {
        carrier: LocalExchange::new(),
        forward: plan.forward_entries().len(),
    });
    let seen = slices(&plan, &pieces, &wholes, &seed, &exchange).await?;
    for (slice, (distributed, returned)) in (0..).zip(&seen) {
        // Forward nothing is lost.
        assert!(distance(distributed, &output).await? <= split);
        for (input, (returned, whole)) in returned.iter().zip(&cotangents).enumerate() {
            let expected = held(whole, input, &pieces, slice).await?;
            let apart = distance(returned, &expected).await?;
            match CUT[input] {
                // A weight's cotangent is made of what its own slice computes.
                Some(_) => assert!(apart <= split, "input {input} at slice {slice} is {apart} away"),
                // A value every slice reads is owed a share by each of them, and the other
                // slice's share never arrived.
                None => assert!(apart > 1e-2, "input {input} at slice {slice} is only {apart} away"),
            }
        }
    }
    Ok(())
}

#[test]
fn the_members_of_a_gang_compute_what_the_slices_of_one_thread_do() {
    // Two members in F64, then three in F32: every member of the three adds two contributions
    // to its own. The gang is held against the same slices on one thread, which the tests above
    // hold against a single owner for two slices.
    let three = PieceMap::new(INNER, 1, &[1, 3], &[0, 1, 2], 3).unwrap();
    let three = (MeshShape::new(1, 1, 3).unwrap(), Arc::new(three));
    for ((mesh, pieces), (dtype, _)) in [two_owners(), three].into_iter().zip(CASES) {
        let on_one_thread = clumsy_runtime::run(async {
            let (wholes, seed) = (wholes(dtype).await?, wave(DIMS[0], 9., dtype).await?);
            let plan = row(mesh, &pieces, dtype).await?;
            let exchange: Rc<dyn Exchange> = Rc::new(LocalExchange::new());
            seen_values(&slices(&plan, &pieces, &wholes, &seed, &exchange).await?).await
        });
        let on_one_thread = on_one_thread.unwrap();

        // Each member derives the row itself and runs its own slice over its own sessions.
        let members = gang::gang_of(mesh, async |exchange: Rc<GangExchange>| {
            let (wholes, seed) = (wholes(dtype).await?, wave(DIMS[0], 9., dtype).await?);
            let plan = row(mesh, &pieces, dtype).await?;
            exchange.agree(&plan).await?;
            exchange.start().await?;
            let at = exchange.coord().index(SLICE);
            let seen = slice(&plan, &pieces, &wholes, &seed, at, exchange).await?;
            seen_values(&[seen]).await
        });
        assert_eq!(members.len(), mesh.extent(SLICE) as usize);
        // The same operations on the same bytes in the same order.
        for (member, alone) in members.into_iter().zip(on_one_thread) {
            assert_eq!(member.unwrap(), [alone]);
        }
    }
}
