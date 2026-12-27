//! A gated feed-forward block whose inner axis is shared out over the slices of a mesh, against
//! one owner computing the same block with plain tensors.

use std::io::{
    self,
    Read as _,
    Write as _,
};
use std::process::{
    Command,
    Stdio,
};
use std::rc::Rc;
use std::sync::Arc;
use std::time::{
    Duration,
    Instant,
};

use clumsy_runtime::gang::{
    End,
    Entries,
    Fabric,
    Finding,
    Invitation,
    Job,
    Verdict,
    arrive,
    launch,
};
use clumsy_runtime::net::{
    TcpListener,
    TcpStream,
};
use clumsy_runtime::time::sleep;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::mesh::{
    Decided,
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
    OpClass,
    PieceMap,
    RegionOutput,
    SemanticPlan,
    Spread,
    Transition,
    ValueLabel,
    World,
    dry_run,
    exit_status,
    follow,
    leaving,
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
    try_join,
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
/// The bytes of F32 elements that fill the slots of a route twice over.
const FULL: usize = 32 << 20;
/// As many F32 elements, and three more, so that the value is no whole number of slots.
const LONG: usize = FULL / 4 + 3;
/// The F32 elements of a value that is shorter than a slot of a route, an eighth of [`FULL`],
/// and so lands in no memory that a card lends for it.
const MIDDLE: usize = FULL / 64 + 3;
/// The shortest chunk this build sends through the memory of a card.
const SHORTEST: usize =
    clumsy_compute::clumsy_config_literal!("clumsy.mesh.card.min_chunk_bytes", [0..=9223372036854775807], 1048576);

/// Whether this build sends a chunk of `length` bytes through the memory of a card.
// A build may set the length to 0, and it sends every chunk there then.
#[allow(clippy::absurd_extreme_comparisons)]
const fn carded(length: usize) -> bool {
    length >= SHORTEST
}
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
    let host = on(tensor, &Device::Cpu).await?;
    let dense = host.to_dtype(DType::F64).await?.contiguous().await?;
    Ok(dense.as_slice::<f64>()?.to_vec())
}

/// `tensor` on `device`. A tensor that is there already stays the one it is.
async fn on(tensor: &Tensor, device: &Device) -> Result<Tensor> {
    match (tensor.device(), device) {
        (clumsy_tensor::DeviceRef::Cpu, Device::Cpu) => Ok(tensor.clone()),
        _ => tensor.to_device(device).await,
    }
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
fn row(mesh: MeshShape, pieces: &Arc<PieceMap>, dtype: DType) -> impl Future<Output = Result<Rc<SemanticPlan>>> {
    declared(mesh, pieces, dtype, true)
}

/// The row of [`block`] on `mesh`, with the inner axis cut by `pieces` along the slices. Its
/// inputs are all `tracked` or none of them is, and then the row has no way back.
async fn declared(mesh: MeshShape, pieces: &Arc<PieceMap>, dtype: DType, tracked: bool) -> Result<Rc<SemanticPlan>> {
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
        Declared { label, tracked }
    });
    Ok(Rc::new(dry_run(mesh, inputs, block).await?))
}

/// One slice follows `plan` on `device` over `exchange`, uses its output as the single owner
/// does and sends the cotangent back. Gives the slice's output and the cotangents of what it
/// holds of the inputs.
async fn slice(
    plan: &Rc<SemanticPlan>,
    pieces: &PieceMap,
    wholes: &[Tensor; 5],
    seed: &Tensor,
    at: u32,
    device: &Device,
    exchange: Rc<dyn Exchange>,
) -> Result<(Tensor, [Tensor; 5])> {
    let mut local = Vec::new();
    for (input, whole) in wholes.iter().enumerate() {
        let held = held(whole, input, pieces, at).await?;
        local.push(Some(on(&held, device).await?));
    }
    let local = <[Option<Tensor>; 5]>::try_from(local).expect("five inputs");
    let coord = MeshCoord::new(0, 0, at);
    let run = follow(plan, coord, PASS, device, exchange, local, block).await?;
    // The output is where the block's history ends: the caller's gradient stops there.
    let output = run.outputs()[0].clone().expect("a replica lives at every slice");
    let seed = &on(seed, device).await?;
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
    let slice = |at| slice(plan, pieces, wholes, seed, at, &Device::Cpu, exchange.clone());
    try_join_all((0..count).map(slice)).await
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

/// The gangs the block is run by: two members in F64, and three in F32, where every member adds
/// two contributions to its own.
fn gang_case(members: u32) -> ((MeshShape, Arc<PieceMap>), DType) {
    match members {
        2 => (two_owners(), CASES[0].0),
        3 => {
            let pieces = PieceMap::new(INNER, 1, &[1, 3], &[0, 1, 2], 3).unwrap();
            ((MeshShape::new(1, 1, 3).unwrap(), Arc::new(pieces)), CASES[1].0)
        }
        _ => panic!("the block has no pieces for a gang of {members}"),
    }
}

/// What each slice of the block sees when the slices are tasks of this thread. The tests above
/// hold two such slices against a single owner.
async fn on_one_thread(mesh: MeshShape, pieces: &Arc<PieceMap>, dtype: DType) -> Result<Vec<Vec<Vec<f64>>>> {
    let (wholes, seed) = (wholes(dtype).await?, wave(DIMS[0], 9., dtype).await?);
    let plan = row(mesh, pieces, dtype).await?;
    let exchange: Rc<dyn Exchange> = Rc::new(LocalExchange::new());
    seen_values(&slices(&plan, pieces, &wholes, &seed, &exchange).await?).await
}

#[test]
fn the_members_of_a_gang_compute_what_the_slices_of_one_thread_do() {
    for members in [2, 3] {
        let ((mesh, pieces), dtype) = gang_case(members);
        let alone = clumsy_runtime::run(on_one_thread(mesh, &pieces, dtype)).unwrap();

        // Each member derives the row itself and runs its own slice over its own sessions.
        let members = gang::gang_of(mesh, async |exchange: Rc<GangExchange>| {
            let (wholes, seed) = (wholes(dtype).await?, wave(DIMS[0], 9., dtype).await?);
            let plan = row(mesh, &pieces, dtype).await?;
            exchange.agree(&plan).await?;
            exchange.start().await?;
            let at = exchange.coord().index(SLICE);
            let seen = slice(&plan, &pieces, &wholes, &seed, at, &Device::Cpu, exchange).await?;
            seen_values(&[seen]).await
        });
        assert_eq!(members.len(), mesh.extent(SLICE) as usize);
        // The same operations on the same bytes in the same order.
        for (member, alone) in members.into_iter().zip(alone) {
            assert_eq!(member.unwrap(), [alone]);
        }
    }
}

/// The test a launcher runs this binary for, once per member of a gang.
const MEMBER: &str = "a_member_of_a_gang_of_processes";

#[test]
fn a_member_of_a_gang_of_processes() {
    // Only a launcher invites this process. In a run of the tests it is alone and there is
    // nothing to do.
    let Some(bootstrap) = arrive().unwrap() else {
        return;
    };
    #[cfg(feature = "fastrace")]
    clumsy_runtime::gang::report_spans_from_env().unwrap();
    // A member whose spans go to a reporter that takes the first of them and never answers,
    // as a file system that has stopped answering does. It joins its gang and parts from it
    // in the runtime a Tensor program runs in, which waits for the spans as it returns.
    #[cfg(feature = "fastrace")]
    if bootstrap.job.get("stalls").is_some() {
        struct Stalled;
        impl fastrace::collector::Reporter for Stalled {
            fn report(&mut self, _: Vec<fastrace::collector::SpanRecord>) {
                loop {
                    std::thread::park();
                }
            }
        }
        fastrace::set_reporter(Stalled, fastrace::collector::Config::default());
        let ((mesh, _), _) = gang_case(bootstrap.gang.slots);
        let parted = clumsy_tensor::block_on(async {
            let world = World::enter(mesh, &Device::Cpu).await?;
            world.start().await?;
            world.finish().await
        });
        return parted.unwrap();
    }
    // The mesh the member seats, which is the gang's size unless the launcher says otherwise.
    let seats = bootstrap.job.get("seats").map(|seats| seats.parse().unwrap());
    let ((mesh, pieces), dtype) = gang_case(seats.unwrap_or(bootstrap.gang.slots));
    let member = async {
        // A member its launcher named a device runs its slice there, and names it as it
        // enters. It is held against the slices of one thread on the CPU, a reference from
        // another backend, and the approved bound for such a reference is the F32 one.
        let named = World::told("device")?.map(|device| device.parse::<Device>());
        let named = named.transpose()?;
        let world = World::enter(mesh, named.as_ref().unwrap_or(&Device::Cpu)).await?;
        let dtype = if named.is_some() { DType::F32 } else { dtype };
        let alone = on_one_thread(mesh, &pieces, dtype).await?;

        let (wholes, seed) = (wholes(dtype).await?, wave(DIMS[0], 9., dtype).await?);
        let plan = row(mesh, &pieces, dtype).await?;
        world.agree(&plan).await?;
        world.start().await?;
        let [coord] = *world.coords() else {
            panic!("a member runs one coordinate");
        };
        let at = coord.index(SLICE);
        let device = named.as_ref().unwrap_or(&Device::Cpu);
        // One gang of several processes has no windows, and no member of it opens them.
        assert!(!world.opens());
        if world.setting("window").is_some() {
            world.open(0, b"").await?;
        }
        // The member a job names is killed in the first incarnation of its gang, while it
        // holds an input on its device and its peers wait to hear from it.
        let dies = world.setting("dies").map(|slot| slot.parse::<u32>().unwrap());
        if dies == Some(bootstrap.slot) && bootstrap.gang.incarnation == 1 {
            let _held = on(&wholes[0], device).await?;
            die();
        }
        // The member a job names announces the pass, and the others wait to hear of it.
        let announces = world.setting("announces").map(|slot| slot.parse::<u32>().unwrap());
        match announces {
            Some(announcer) if announcer == bootstrap.slot => world.begin(PASS, b"").await?,
            Some(announcer) => {
                let announced = world.announced().await?.expect("a pass");
                assert_eq!((announced.pass, announced.from), (PASS, announcer));
            }
            None => {}
        }
        let seen = slice(&plan, &pieces, &wholes, &seed, at, device, world.exchange()).await?;
        // Two members whose cards lend each other memory also hand each other longer
        // values, both ways at once, and what lands is the value bit for bit.
        if world.setting("cards") == Some("linked") {
            // The values of the block are far shorter than a page: a card takes them only in
            // a build that sends it chunks that short.
            let short = world.card_bytes();
            if carded(0) {
                assert!(short > 0, "no short value crossed from card to card");
            } else if !carded(4095) {
                assert_eq!(short, 0, "a short value crossed from card to card");
            }
            let other = mesh.coords().find(|other| *other != coord).expect("another slice");
            let exchange = world.exchange();
            let value = |slice: u32, elements: usize, round: usize| -> Vec<f32> {
                let sign = if slice == 0 { 1. } else { -1. };
                (1..=elements).map(|at| sign * (at + round) as f32).collect()
            };
            // What crosses each way lands on the card and is what the other slice sent.
            let handed = async |elements: usize, round: usize, from: &Device| -> Result<()> {
                let stream = PASS + 1 + round as u64;
                let mine = Tensor::from_vec(value(at, elements, round), &[elements])?;
                let mine = mine.to_device(from).await?;
                let landing = Landing {
                    dtype: DType::F32,
                    dims: &[elements],
                    device,
                };
                let sent = exchange.send(ExchangeKey::new(stream, 0, coord, other), &mine);
                let came = exchange.receive(ExchangeKey::new(stream, 0, other, coord), landing);
                let ((), theirs) = try_join(sent, came).await?;
                assert!(theirs.device().same_device(&device.as_ref()), "{:?}", theirs.device());
                let host = theirs.to_device(&Device::Cpu).await?;
                assert!(
                    host.as_slice::<f32>()? == value(other.index(SLICE), elements, round),
                    "the value of {elements} elements differs in round {round}"
                );
                Ok(())
            };
            // A value of a slot or more lands in memory that this card lent for it: the
            // other card wrote all of it there, the first chunk as long as a slot and the
            // rest as one, and this end copied nothing. The tensor of the first round is
            // dropped before the second, whose value lands in memory lent before or anew.
            const ROUNDS: usize = 2;
            for round in 0..ROUNDS {
                handed(LONG, round, device).await?;
            }
            let long = (ROUNDS * 4 * LONG) as u64;
            assert_eq!(world.block_bytes(), long, "the long values landed in other memory");
            assert_eq!(world.card_bytes() - short, 2 * long);
            // A value shorter than a slot is lent none: it went into the memory the two
            // cards lent each other at this end and came out of it at this end, where the
            // build sends a card a chunk that short.
            handed(MIDDLE, ROUNDS, device).await?;
            let middle = if carded(4 * MIDDLE) { 4 * MIDDLE as u64 } else { 0 };
            assert_eq!(world.block_bytes(), long);
            assert_eq!(world.card_bytes() - short, 2 * (long + middle));
            // A long value that the sender holds in host memory lands in memory this card
            // lent for it all the same: no card wrote it, so each chunk came in a slot and
            // this card took it from there.
            handed(LONG, ROUNDS + 1, &Device::Cpu).await?;
            assert_eq!(world.block_bytes(), long);
            assert_eq!(world.card_bytes() - short, 2 * (long + middle));
        }
        world.finish().await?;
        // A job says whether the cards of its members lend each other memory, and then what
        // they handed over crossed there or did not.
        match world.setting("cards") {
            Some("linked") => assert!(world.card_bytes() > 0, "nothing crossed from card to card"),
            Some(_) => assert_eq!(world.card_bytes(), 0),
            None => {}
        }
        // What the slice computed and what came back to it are where the launcher said.
        for tensor in core::iter::once(&seen.0).chain(&seen.1) {
            let host = matches!(tensor.device(), clumsy_tensor::DeviceRef::Cpu);
            assert_eq!(host, named.is_none(), "{:?}", tensor.device());
            assert_eq!(tensor.dtype(), dtype);
        }
        let [seen] = <[_; 1]>::try_from(seen_values(&[seen]).await?).expect("one slice");
        let alone = &alone[at as usize];
        if named.is_none() {
            // The same operations on the same bytes in the same order, with the other slices
            // in other processes.
            assert_eq!(&seen, alone);
        } else {
            // The F32 predicate of a reference comparison, element by element.
            let near = |(seen, alone): (&f64, &f64)| (seen - alone).abs() <= 3e-5 + 3e-5 * alone.abs();
            assert_eq!(seen.len(), alone.len());
            for (seen, alone) in seen.iter().zip(alone) {
                assert_eq!(seen.len(), alone.len());
                assert!(seen.iter().zip(alone).all(near), "{seen:?} is not {alone:?}");
            }
        }
        Result::<()>::Ok(())
    };
    let ran = clumsy_runtime::run(member);
    // A member that fails tells its launcher why before it waits for its spans.
    let left = ran.as_ref().err().map(leaving);
    #[cfg(feature = "fastrace")]
    clumsy_runtime::gang::flush_spans();
    if let Some(status) = left {
        std::process::exit(status.into());
    }
}

/// The text of the field `key` of `span`, one line of a file of spans.
#[cfg(feature = "fastrace")]
fn field<'a>(span: &'a str, key: &str) -> &'a str {
    let opens = format!("\"{key}\":\"");
    let from = span.find(&opens).unwrap_or_else(|| panic!("no {key} in {span}")) + opens.len();
    &span[from..from + span[from..].find('"').unwrap()]
}

/// The property `key` of `span`, one line of a file of spans.
#[cfg(feature = "fastrace")]
fn property<'a>(span: &'a str, key: &str) -> &'a str {
    let opens = format!("[\"{key}\",\"");
    let from = span.find(&opens).unwrap_or_else(|| panic!("no {key} in {span}")) + opens.len();
    &span[from..from + span[from..].find('"').unwrap()]
}

/// A member whose spans are never taken does not hold its job once it has finished: the
/// runtime a Tensor program runs in waits thirty seconds for them and returns. A launcher
/// leaves a member that has finished and still shows signs of life alone, so a wait without
/// end there would be a job without end.
#[cfg(feature = "fastrace")]
#[test]
#[ignore = "waits the thirty seconds a member gives its spans"]
fn a_member_that_has_finished_does_not_wait_for_its_spans_without_end() {
    let job = Job {
        name: "mesh stalled".into(),
        rendezvous_deadline: Duration::from_secs(60),
        pass_deadline: Duration::from_secs(60),
        settings: Entries::new([("stalls", "1")]).unwrap(),
        members: vec![Entries::default(); 2].into(),
        gangs: 1,
        starts: None,
        memory_node_per_run: false,
        fabric: Fabric::LOOPBACK,
        record: false,
        restarts: 0,
        lineage: None,
        base: None,
        holds: Box::default(),
        trace: None,
    };
    let mut program = Command::new(std::env::current_exe().unwrap());
    program.args(["--exact", MEMBER, "--nocapture"]).stdout(Stdio::null());
    let began = Instant::now();
    let (ended, waited) = std::sync::mpsc::channel();
    std::thread::spawn(move || ended.send(launch(&job, &mut program).unwrap()));
    let ended = waited.recv_timeout(Duration::from_secs(75));
    let ended = ended.expect("the job is held by members that wait for their spans");
    assert_eq!(ended, End::Finished);
    // The members did wait: their reporter had not answered.
    let took = began.elapsed();
    assert!(took >= Duration::from_secs(30), "{took:?}");
}

/// A pass of a gang of two processes is one trace. One member announces the pass in a span
/// under the span its incarnation began with, each direction of the pass at a member is
/// under that announcement, each transition under its direction, and what one member sends
/// for a transition is what the other receives: the two spans have one label, and each has
/// its bytes and its wait.
#[cfg(feature = "fastrace")]
#[test]
fn a_pass_of_a_gang_of_processes_is_one_trace() {
    let spans = std::env::temp_dir().join(format!("clumsy-mesh-spans-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&spans);
    // The launcher runs in this process, which writes its spans beside its members'.
    let launcher = clumsy_runtime::gang::report_spans_into(&spans).unwrap();
    let job = Job {
        name: "mesh trace".into(),
        rendezvous_deadline: Duration::from_secs(60),
        pass_deadline: Duration::from_secs(60),
        settings: Entries::new([("announces", "1")]).unwrap(),
        members: vec![Entries::default(); 2].into(),
        gangs: 1,
        starts: None,
        memory_node_per_run: false,
        fabric: Fabric::LOOPBACK,
        record: false,
        restarts: 0,
        lineage: None,
        base: None,
        holds: Box::default(),
        trace: None,
    };
    let mut program = Command::new(std::env::current_exe().unwrap());
    program
        .args(["--exact", MEMBER, "--nocapture"])
        .stdout(Stdio::null())
        .env(clumsy_runtime::gang::SPANS_ENV, &spans);
    assert_eq!(launch(&job, &mut program).unwrap(), End::Finished);
    clumsy_runtime::gang::flush_spans();

    let read = |file: std::io::Result<std::fs::DirEntry>| {
        let path = file.unwrap().path();
        (*path == *launcher, std::fs::read_to_string(path).unwrap())
    };
    let files: Vec<(bool, String)> = std::fs::read_dir(&spans).unwrap().map(read).collect();
    // Other tests of this binary write to the launcher's file while it is read: a last line
    // that is not whole yet is none of this job's.
    let named = |file: &str, name: &str| -> Vec<String> {
        let whole = file.lines().filter(|span| span.ends_with('}'));
        let spans = whole.filter(|span| field(span, "name") == name);
        spans.map(str::to_owned).collect()
    };
    let own = &files
        .iter()
        .find(|(launcher, _)| *launcher)
        .expect("the launcher's file")
        .1;
    let members: Vec<&str> = files
        .iter()
        .filter(|(launcher, _)| !launcher)
        .map(|(_, file)| &**file)
        .collect();
    assert_eq!(members.len(), 2, "{files:?}");

    // The trace is the job's, and the members are under the span the incarnation of its gang
    // began with.
    let job = named(own, "gang.job.begins")
        .into_iter()
        .find(|job| property(job, "job") == "mesh trace");
    let job = job.expect("the span the job began with");
    let trace = field(&job, "trace_id");
    let incarnations = named(own, "gang.incarnation.begins");
    let incarnation = incarnations.iter().find(|span| field(span, "trace_id") == trace);
    let incarnation = field(incarnation.expect("the span the incarnation began with"), "span_id");

    // The member the job names announced the pass, under the span its incarnation began with.
    let pass = PASS.to_string();
    let announced = members.iter().flat_map(|member| named(member, "gang.announce"));
    let [announce] = &*announced.collect::<Vec<_>>() else {
        panic!("not one announcement: {files:?}");
    };
    assert_eq!(field(announce, "trace_id"), trace, "{announce}");
    assert_eq!(field(announce, "parent_id"), incarnation, "{announce}");
    assert_eq!((property(announce, "pass"), property(announce, "slot")), (&*pass, "1"));
    let announce = field(announce, "span_id");

    let mut moved = Vec::new();
    for member in &members {
        let (forward, backward) = (named(member, "mesh.forward"), named(member, "mesh.backward"));
        let directions: Vec<String> = forward.into_iter().chain(backward).collect();
        for direction in &directions {
            assert_eq!(field(direction, "trace_id"), trace, "{direction}");
            assert_eq!(property(direction, "pass"), pass, "{direction}");
        }
        // The member's part of the pass of its gang is under the announcement, one span each
        // way. Before its gang started it also ran every slice as tasks of its one thread, to
        // hold its own slice against: no member had announced a pass then, so those are
        // under the incarnation, and they hand their bytes over in memory.
        let of_gang = |direction: &&String| field(direction, "parent_id") == announce;
        let (of_gang, alone): (Vec<&String>, Vec<&String>) = directions.iter().partition(of_gang);
        let ways: Vec<&str> = of_gang.iter().map(|direction| field(direction, "name")).collect();
        assert_eq!(ways, ["mesh.forward", "mesh.backward"], "{member}");
        assert!(!alone.is_empty(), "{member}");
        for direction in alone {
            assert_eq!(field(direction, "parent_id"), incarnation, "{direction}");
        }
        // Every transition is under a direction, and some are under those of the gang's pass.
        let transitions = named(member, "mesh.transition");
        let under = |directions: &[&String], transition: &String| {
            let above = |direction: &&String| field(direction, "span_id") == field(transition, "parent_id");
            directions.iter().any(above)
        };
        let every: Vec<&String> = directions.iter().collect();
        for transition in &transitions {
            assert!(under(&every, transition), "{transition}");
        }
        let transitions: Vec<&String> = transitions
            .iter()
            .filter(|transition| under(&of_gang, transition))
            .collect();
        assert!(!transitions.is_empty(), "{member}");
        // Every transfer of the member is under a transition of the pass of its gang.
        for way in ["gang.send", "gang.receive"] {
            for transfer in named(member, way) {
                assert_eq!(field(&transfer, "trace_id"), trace, "{transfer}");
                let above = |transition: &&String| field(transition, "span_id") == field(&transfer, "parent_id");
                assert!(transitions.iter().any(above), "{transfer}");
                assert_eq!(property(&transfer, "ended"), "done", "{transfer}");
                assert_eq!(property(&transfer, "moved"), property(&transfer, "bytes"), "{transfer}");
                property(&transfer, "wait_ns").parse::<u64>().unwrap();
                let (label, bytes) = (property(&transfer, "label"), property(&transfer, "bytes"));
                moved.push((
                    way,
                    label.to_owned(),
                    bytes.to_owned(),
                    property(&transfer, "here").to_owned(),
                ));
            }
        }
    }
    // Each send has its receive at the other member, under the same label with the same bytes.
    let sent = moved.iter().filter(|(way, ..)| *way == "gang.send");
    let mut sends = 0;
    for (_, label, bytes, here) in sent {
        let received = |(way, its, moved, there): &&(&str, String, String, String)| {
            *way == "gang.receive" && its == label && moved == bytes && there != here
        };
        assert_eq!(moved.iter().filter(received).count(), 1, "{label}: {moved:?}");
        sends += 1;
    }
    assert!(sends >= 2, "{moved:?}");
    assert_eq!(moved.len(), 2 * sends, "{moved:?}");
    std::fs::remove_dir_all(&spans).unwrap();
}

#[test]
fn the_processes_of_a_gang_compute_what_the_slices_of_one_thread_do() {
    for members in [2, 3] {
        let job = Job {
            name: "mesh block".into(),
            rendezvous_deadline: Duration::from_secs(60),
            pass_deadline: Duration::from_secs(60),
            settings: Entries::default(),
            members: vec![Entries::default(); members].into(),
            gangs: 1,
            starts: None,
            memory_node_per_run: false,
            fabric: Fabric::LOOPBACK,
            record: false,
            restarts: 0,
            lineage: None,
            base: None,
            holds: Box::default(),
            trace: None,
        };
        // Each member is this binary again, and holds its slice against the slices of one
        // thread itself: it leaves well only when they are the same.
        let mut program = Command::new(std::env::current_exe().unwrap());
        program.args(["--exact", MEMBER, "--nocapture"]).stdout(Stdio::null());
        assert_eq!(launch(&job, &mut program).unwrap(), End::Finished);

        // A member that is killed part-way ends its gang, and the gang started again as new
        // processes computes the same.
        if members == 2 {
            let settings = Entries::new([("dies", "1")]).unwrap();
            let (job, mut quiet) = (
                Job {
                    settings,
                    ..job.clone()
                },
                Command::new(std::env::current_exe().unwrap()),
            );
            quiet
                .args(["--exact", MEMBER, "--nocapture"])
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            let End::Failed(reason) = launch(&job, &mut quiet).unwrap() else {
                panic!("a gang outlived its member");
            };
            assert!(reason.contains("slot 1 left with signal: 9 (SIGKILL)"), "{reason}");
            let job = Job { restarts: 1, ..job };
            assert_eq!(launch(&job, &mut quiet).unwrap(), End::Finished);
        }

        // A program that seats another mesh than the gang was started for is refused.
        if members == 3 {
            let settings = Entries::new([("seats", "2")]).unwrap();
            let job = Job { settings, ..job };
            program.stderr(Stdio::null());
            let ended = launch(&job, &mut program).unwrap();
            assert!(matches!(ended, End::Refused { .. }), "{ended:?}");
        } else {
            // So is a program that opens a window in one gang: its members have no way to
            // tell each other what they found, and another attempt would have none either.
            let settings = Entries::new([("window", "open")]).unwrap();
            let job = Job {
                settings,
                restarts: 1,
                lineage: None,
                base: None,
                holds: Box::default(),
                trace: None,
                ..job
            };
            program.stderr(Stdio::null());
            let ended = launch(&job, &mut program).unwrap();
            assert!(matches!(ended, End::Refused { .. }), "{ended:?}");
        }
    }
}

/// A process alone opens its own windows and decides them by what it found: it is every
/// replica of its mesh, and nobody can be lost to it.
#[test]
fn a_process_alone_opens_and_decides_its_windows() {
    if Invitation::from_env().unwrap().is_some() {
        return;
    }
    let alone = async {
        let (mesh, _, _) = replicas();
        let world = World::enter(mesh, &Device::Cpu).await?;
        assert!(world.opens());
        assert_eq!(world.epoch(), 0);
        let found = [
            (0, Finding::Holds, Verdict::Commit),
            (1, Finding::Veto, Verdict::Skip),
            // A window that was computed from another state than it was opened on is skipped.
            (7, Finding::Holds, Verdict::Skip),
        ];
        for (number, (state, finding, verdict)) in (0..).zip(found) {
            let window = world.open(1.min(number), b"go").await?;
            assert_eq!(
                (window.number, window.generation, &*window.note),
                (number, 0, &b"go"[..])
            );
            assert!(window.sealed.is_empty());
            assert_eq!(*world.replicas(&window), [0, 1, 2]);
            // A window is closed before the next is opened and before the process parts, and
            // nobody else opens one. A program that gets it wrong does in every attempt.
            let refused = |told: Option<Error>| {
                let told = told.expect("a window is open");
                assert_eq!(exit_status(&told), 78, "{told:#}");
            };
            refused(world.open(0, b"").await.err());
            refused(world.opened().await.err());
            refused(world.finish().await.err());
            let record = async |decided: &Decided<'_>| {
                // The record is handed the verdict and what this process said.
                assert_eq!(decided.verdict(), verdict);
                assert_eq!(decided.notes().collect::<Vec<_>>(), [(0, 0, &b"mine"[..])]);
                Ok(b"written".to_vec())
            };
            let outcome = world.close(&window, state, finding, b"mine", record).await?;
            assert_eq!(
                (outcome.window, outcome.verdict, &*outcome.note),
                (number, verdict, &b"written"[..])
            );
            // A window is closed once.
            let again = world.close(&window, state, finding, b"", async |_| Ok(Vec::new()));
            refused(again.await.err());
        }
        // A note is as long as a job of one gang for each replica could say it.
        use clumsy_runtime::gang::{
            OUTCOME_NOTE_MAX,
            report_note_max,
            window_note_max,
        };
        let longest = [window_note_max(3), report_note_max(3), OUTCOME_NOTE_MAX];
        let window = world.open(1, &vec![0; longest[0]]).await?;
        let record = async |_: &Decided<'_>| Ok(vec![0; longest[2]]);
        let said = vec![0; longest[1]];
        world.close(&window, 1, Finding::Holds, &said, record).await?;

        // A record that cannot be made ends the windows of the process: the window stays
        // undecided, its record is not asked for again and no window is opened after it.
        let window = world.open(2, b"").await?;
        let full = async |_: &Decided<'_>| Err(Error::msg("the disk is full"));
        let told = world.close(&window, 2, Finding::Holds, b"", full).await.unwrap_err();
        assert!(told.to_string().contains("the disk is full"), "{told}");
        let never = async |_: &Decided<'_>| -> Result<Vec<u8>> { panic!("a record is asked for once") };
        let again = world.close(&window, 2, Finding::Holds, b"", never).await.unwrap_err();
        let next = world.open(2, b"").await.unwrap_err();
        for told in [again, next] {
            assert!(told.to_string().contains("the disk is full"), "{told}");
        }
        world.finish().await?;

        // So does a note that a job could not say: of a window, of a report or of an outcome.
        for long in 0..3 {
            let world = World::enter(mesh, &Device::Cpu).await?;
            let over = |note: usize| vec![0; longest[note] + usize::from(note == long)];
            let closed = match world.open(0, &over(0)).await {
                Ok(window) => {
                    let record = async |_: &Decided<'_>| Ok(over(2));
                    let closed = world.close(&window, 0, Finding::Holds, &over(1), record).await;
                    closed.map(drop)
                }
                Err(refused) => Err(refused),
            };
            let told = closed.unwrap_err().to_string();
            assert!(told.contains("bytes, and with 3 replicas it holds"), "{told}");
            let ended = world.open(0, b"").await.unwrap_err().to_string();
            assert!(ended.contains("the windows of this process ended"), "{ended}");
        }
        Ok::<_, Error>(())
    };
    clumsy_runtime::run(alone).unwrap();
}

/// CUDA runs one slice and HIP the other. What one sends leaves its card for host memory and
/// lands on the other's card.
#[cfg(all(feature = "cuda", feature = "hip"))]
#[test]
#[ignore = "requires a CUDA and a HIP owner and matching images"]
fn a_gang_on_two_kinds_of_card_computes_what_the_slices_of_one_thread_do() {
    let on = |device| Entries::new([("device", device)]).unwrap();
    // A member opens its card before the gang starts. A card that another job holds is waited
    // for, and the rendezvous deadline leaves room for that.
    let job = Job {
        name: "mesh block on two cards".into(),
        rendezvous_deadline: Duration::from_secs(300),
        pass_deadline: Duration::from_secs(60),
        // Cards of two vendors lend each other nothing.
        settings: Entries::new([("cards", "apart")]).unwrap(),
        members: [on("cuda"), on("hip")].into(),
        gangs: 1,
        starts: None,
        memory_node_per_run: false,
        fabric: Fabric::LOOPBACK,
        record: false,
        restarts: 0,
        lineage: None,
        base: None,
        holds: Box::default(),
        trace: None,
    };
    let mut program = Command::new(std::env::current_exe().unwrap());
    program.args(["--exact", MEMBER, "--nocapture"]).stdout(Stdio::null());
    assert_eq!(launch(&job, &mut program).unwrap(), End::Finished);

    // The member on either card is killed while it holds an input there. The gang ends, and
    // started again on the same two cards it computes the same.
    for dies in ["0", "1"] {
        let settings = Entries::new([("cards", "apart"), ("dies", dies)]).unwrap();
        let job = Job {
            settings,
            ..job.clone()
        };
        let End::Failed(reason) = launch(&job, &mut program).unwrap() else {
            panic!("a gang outlived its member at slot {dies}");
        };
        assert!(
            reason.contains(&format!("slot {dies} left with signal: 9 (SIGKILL)")),
            "{reason}"
        );
        let job = Job { restarts: 1, ..job };
        assert_eq!(
            launch(&job, &mut program).unwrap(),
            End::Finished,
            "slot {dies} was killed"
        );
    }
}

/// Both slices run on the one card `device` names, each in a process of its own. The two
/// lend each other memory of that card. The values of the block are short and cross in host
/// memory. A value of a slot or more that each then hands the other is written by the
/// sender into memory that the receiver lent for that tensor, and one shorter than a slot
/// crosses from its tensor into the memory the two lent each other and out into the other's
/// tensor. A build that sends a card every chunk (`clumsy.mesh.card.min_chunk_bytes=0`)
/// moves the short values there too, and the counts follow the build. A build that sends a
/// card no chunk as short as a slot sends it nothing, and one whose
/// `clumsy.mesh.card.idle_block_bytes` is less than the three long values a member receives
/// may lend no memory for some of them where its runtime keeps what it borrowed, as HIP's
/// does before ROCm 7.12.0: this test is for neither.
///
/// Two processes open the card at once, so neither takes the development lock: whoever runs
/// this holds it around the run.
#[cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]
fn two_members_on_one_card(device: &str) {
    let on = || Entries::new([("device", device)]).unwrap();
    let job = Job {
        name: "mesh block on one card".into(),
        rendezvous_deadline: Duration::from_secs(300),
        pass_deadline: Duration::from_secs(60),
        settings: Entries::new([("cards", "linked")]).unwrap(),
        members: [on(), on()].into(),
        gangs: 1,
        starts: None,
        memory_node_per_run: false,
        fabric: Fabric::LOOPBACK,
        record: false,
        restarts: 0,
        lineage: None,
        base: None,
        holds: Box::default(),
        trace: None,
    };
    let mut program = Command::new(std::env::current_exe().unwrap());
    program.args(["--exact", MEMBER, "--nocapture"]).stdout(Stdio::null());
    program.env("CLUMSY_DEVICE_LOCK", "off");
    assert_eq!(launch(&job, &mut program).unwrap(), End::Finished);
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
#[test]
#[ignore = "requires a CUDA owner that the runner holds the lock of, and matching images"]
fn two_members_on_one_cuda_card_hand_over_in_its_memory() {
    two_members_on_one_card("cuda");
}

#[cfg(all(target_os = "linux", feature = "hip"))]
#[test]
#[ignore = "requires a HIP owner that the runner holds the lock of, and matching images"]
fn two_members_on_one_hip_card_hand_over_in_its_memory() {
    two_members_on_one_card("hip");
}

/// The test a launcher runs this binary for, once per member of a gang that serves requests.
const SERVER: &str = "a_member_of_a_gang_that_serves_requests";
/// The passes a request takes, and the frames of its response: one for each pass.
const FRAMES: u64 = 2;
/// What a client asks for: a response about the activations of a phase, or the gang to part.
const ASK: u8 = b'a';
const PART: u8 = b'p';
/// What a frame of a response begins with, and what stands at the end of a whole response.
const FRAME: u8 = 1;
const END: u8 = 0;
/// A request: what is asked for, then the phase.
const REQUEST: usize = 1 + 8;
/// The bytes of a frame after its first: the elements of the block's output.
const ANSWER: usize = 8 * 2 * 3 * WIDTH;

/// What the slice `at` of a row that serves keeps between requests: its part of the scale and
/// of the three weights, on `device`.
async fn kept(pieces: &PieceMap, dtype: DType, at: u32, device: &Device) -> Result<Vec<Tensor>> {
    let wholes = wholes(dtype).await?;
    let mut kept = Vec::new();
    for (input, whole) in wholes.iter().enumerate().skip(1) {
        kept.push(on(&held(whole, input, pieces, at).await?, device).await?);
    }
    Ok(kept)
}

/// One pass of a request at the slice `at`: the block on the activations of `phase`, forward
/// only. Gives the elements of its output, which every slice holds whole.
async fn answer(
    plan: &Rc<SemanticPlan>,
    kept: &[Tensor],
    (pass, phase): (u64, f64),
    at: u32,
    device: &Device,
    exchange: Rc<dyn Exchange>,
) -> Result<Vec<f64>> {
    let activations = wave(DIMS[0], phase, kept[0].dtype()).await?;
    let mut local = vec![Some(on(&activations, device).await?)];
    local.extend(kept.iter().cloned().map(Some));
    let local = <[Option<Tensor>; 5]>::try_from(local).expect("five inputs");
    let run = follow(plan, MeshCoord::new(0, 0, at), pass, device, exchange, local, block).await?;
    let [output] = run.into_outputs();
    values(&output.expect("a replica lives at every slice")).await
}

/// The frames of the response to a request about `phase`, as the first of the slices of one
/// thread computes them.
async fn answered_on_one_thread(
    mesh: MeshShape,
    pieces: &Arc<PieceMap>,
    dtype: DType,
    phase: f64,
) -> Result<Vec<Vec<f64>>> {
    let plan = declared(mesh, pieces, dtype, false).await?;
    let exchange: Rc<dyn Exchange> = Rc::new(LocalExchange::new());
    let mut kepts = Vec::new();
    for at in 0..mesh.extent(SLICE) {
        kepts.push(kept(pieces, dtype, at, &Device::Cpu).await?);
    }
    let mut frames = Vec::new();
    for frame in 0..FRAMES {
        let pass = (frame + 1, phase + frame as f64);
        let slices = (0..).zip(&kepts);
        let slices = slices.map(|(at, kept)| answer(&plan, kept, pass, at, &Device::Cpu, exchange.clone()));
        frames.push(try_join_all(slices).await?.swap_remove(0));
    }
    Ok(frames)
}

/// The request `client` sends. Nothing when it leaves first.
async fn asked(client: &TcpStream) -> Option<[u8; REQUEST]> {
    let mut request = Vec::with_capacity(REQUEST);
    while request.len() < REQUEST {
        let (read, part) = client.read(Vec::with_capacity(REQUEST - request.len())).await;
        if !read.is_ok_and(|read| read > 0) {
            return None;
        }
        request.extend(part);
    }
    request.try_into().ok()
}

/// Serve the clients that come to `listener`, one request at a time, until one asks the gang
/// to part. A request takes [`FRAMES`] passes, which `pass` runs at this member, and each pass
/// is a frame of the response, sent as soon as the pass is done.
async fn accept(
    world: &World,
    listener: &TcpListener,
    pass: impl AsyncFn((u64, f64)) -> Result<Vec<f64>>,
) -> Result<()> {
    let mut passes = 0;
    loop {
        // A client may be long in coming and in asking. One that leaves before it has asked
        // has asked for nothing.
        let came = async {
            loop {
                let (client, _) = listener.accept().await?;
                client.set_nodelay(true)?;
                if let Some(request) = asked(&client).await {
                    return io::Result::Ok((client, request));
                }
            }
        };
        let (client, [asked, phase @ ..]) = world.idle(came).await??;
        if asked == PART {
            let _ = world.idle(client.write_all(vec![END])).await?;
            return Ok(());
        }
        let phase = f64::from_le_bytes(phase);
        let mut frames = 0..FRAMES;
        let left = loop {
            let Some(frame) = frames.next() else {
                break false;
            };
            passes += 1;
            // The other members read from the note what the pass is about.
            let phase = phase + frame as f64;
            world.begin(passes, &phase.to_le_bytes()).await?;
            let mut frame = vec![FRAME];
            let answer = pass((passes, phase)).await?;
            frame.extend(answer.iter().flat_map(|element| element.to_le_bytes()));
            // A client is waited for as a request is: it may read as slowly as it likes.
            if world.idle(client.write_all(frame)).await?.0.is_err() {
                break true;
            }
        };
        // A client that has left ends its request and nothing else: the gang serves the next.
        if !left {
            let _ = world.idle(client.write_all(vec![END])).await?;
        }
    }
}

#[test]
fn a_member_of_a_gang_that_serves_requests() {
    // Only a launcher invites this process. In a run of the tests it is alone and there is
    // nothing to do.
    let Some(bootstrap) = arrive().unwrap() else {
        return;
    };
    let ((mesh, pieces), dtype) = gang_case(bootstrap.gang.slots);
    let member = async {
        let named = World::told("device")?.map(|device| device.parse::<Device>());
        let named = named.transpose()?;
        let world = World::enter(mesh, named.as_ref().unwrap_or(&Device::Cpu)).await?;
        // The test finds the member it kills by the process each says it is.
        let own = world.setting("processes");
        let own = own.map(|seen| format!("{seen}/{}-{}", bootstrap.gang.incarnation, bootstrap.slot));
        if let Some(own) = &own {
            std::fs::write(own, std::process::id().to_string())?;
        }
        let dtype = if named.is_some() { DType::F32 } else { dtype };
        let device = named.as_ref().unwrap_or(&Device::Cpu);
        let plan = declared(mesh, &pieces, dtype, false).await?;
        world.agree(&plan).await?;
        let [coord] = *world.coords() else {
            panic!("a member runs one coordinate");
        };
        let at = coord.index(SLICE);
        let kept = kept(&pieces, dtype, at, device).await?;
        // The member that is told where to listen accepts the requests. It listens before the
        // gang starts, so a client it lets in finds a gang that answers.
        let listener = match world.setting("listen") {
            Some(address) => Some(TcpListener::bind(address).await?),
            None => None,
        };
        world.start().await?;
        // A member that is told so parks in the second pass of one incarnation of its gang,
        // once that pass has begun for it. It says that it has parked and is killed there.
        let parks = world.setting("parks").map(|incarnation| incarnation.parse().unwrap());
        let parks = parks == Some(bootstrap.gang.incarnation);
        let pass = async |(pass, phase): (u64, f64)| {
            if parks && pass == 2 {
                if let Some(own) = &own {
                    std::fs::write(format!("{own}-parked"), "")?;
                }
                sleep(Duration::from_secs(30)).await;
                return Err(Error::msg("the member outlived its kill"));
            }
            answer(&plan, &kept, (pass, phase), at, device, world.exchange()).await
        };
        match &listener {
            Some(listener) => accept(&world, listener, &pass).await?,
            None => {
                while let Some(announced) = world.announced().await? {
                    let phase = f64::from_le_bytes(announced.note[..].try_into().expect("a phase"));
                    pass((announced.pass, phase)).await?;
                }
            }
        }
        world.finish().await
    };
    if let Err(error) = clumsy_runtime::run(member) {
        let _ = io::stderr().write_all(format!("{error:#}\n").as_bytes());
        std::process::exit(leaving(&error).into());
    }
}

/// A client of a gang that serves, with one request under way.
struct Client(std::net::TcpStream);

impl Client {
    /// Come to the gang at `address`, once one listens there, and ask it for `asked` about
    /// `phase`.
    fn ask(address: &str, asked: u8, phase: f64, patience: Duration) -> Self {
        let began = Instant::now();
        let mut gang = loop {
            match std::net::TcpStream::connect(address) {
                Ok(gang) => break gang,
                Err(error) => {
                    assert!(began.elapsed() < patience, "no gang listens at {address}: {error}");
                    std::thread::sleep(Duration::from_millis(20));
                }
            }
        };
        gang.set_read_timeout(Some(patience)).unwrap();
        let mut request = vec![asked];
        request.extend(phase.to_le_bytes());
        // A gang that is gone takes no request, and its client reads that off the stream.
        let _ = gang.write_all(&request);
        Self(gang)
    }

    /// The next frame of the response. Nothing at its end, and an error when the stream ends
    /// before that.
    fn frame(&mut self) -> io::Result<Option<Vec<f64>>> {
        let mut mark = [END];
        self.0.read_exact(&mut mark)?;
        if mark[0] == END {
            return Ok(None);
        }
        let mut frame = [0; ANSWER];
        self.0.read_exact(&mut frame)?;
        let elements = frame.as_chunks::<8>().0.iter();
        Ok(Some(elements.map(|element| f64::from_le_bytes(*element)).collect()))
    }
}

/// A gang of two serves requests to the block as streams, `members` being what its launcher
/// tells each besides. A client's request is interrupted twice, by the death of either member
/// with the second pass in flight, and answered whole the third time it is asked. Then a
/// client leaves in the middle of its response, and the same gang answers the next.
///
/// A frame is held against what the slices of one thread compute on the CPU: it is the same
/// when the gang is `exact`, and within the bound of an F32 reference otherwise.
fn serves(name: &str, members: [Entries; 2], dtype: DType, exact: bool, patience: Duration) {
    let ((mesh, pieces), _) = gang_case(2);
    let (interrupted, left) = (0.25, 1.5);
    let expected = clumsy_runtime::run(async {
        let interrupted = answered_on_one_thread(mesh, &pieces, dtype, interrupted).await?;
        Result::<_>::Ok([interrupted, answered_on_one_thread(mesh, &pieces, dtype, left).await?])
    });
    let expected = expected.unwrap();
    let near = |(seen, expected): (&f64, &f64)| match exact {
        true => seen == expected,
        false => (seen - expected).abs() <= 3e-5 + 3e-5 * expected.abs(),
    };
    let same = |seen: &[f64], expected: &[f64]| seen.len() == expected.len() && seen.iter().zip(expected).all(near);

    let address = {
        let free = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        free.local_addr().unwrap().to_string()
    };
    let seen = format!("clumsy-{}-{}", std::process::id(), name.replace(' ', "-"));
    let seen = std::env::temp_dir().join(seen);
    std::fs::create_dir_all(&seen).unwrap();
    // The member that does not accept parks in the first incarnation of the gang, and the one
    // that accepts in the second.
    let told = [vec![("listen", &*address), ("parks", "2")], vec![("parks", "1")]];
    let members = members.into_iter().zip(told);
    let members = members.map(|(member, told)| member.and(&Entries::new(told).unwrap()).unwrap());
    let job = Job {
        name: name.into(),
        rendezvous_deadline: patience,
        pass_deadline: Duration::from_secs(60),
        settings: Entries::new([("processes", seen.to_str().unwrap())]).unwrap(),
        members: members.collect(),
        gangs: 1,
        starts: None,
        memory_node_per_run: false,
        fabric: Fabric::LOOPBACK,
        record: false,
        restarts: 2,
        lineage: None,
        base: None,
        holds: Box::default(),
        trace: None,
    };
    // What the members write of their own ends is kept: it says why each one ended.
    let said = std::fs::File::options()
        .append(true)
        .create(true)
        .open(seen.join("said"));
    let said = said.unwrap();
    let launcher = std::thread::spawn(move || {
        let mut program = Command::new(std::env::current_exe().unwrap());
        let quiet = program.args(["--exact", SERVER, "--nocapture"]).stdout(Stdio::null());
        launch(&job, quiet.stderr(said))
    });

    let began = Instant::now();
    let mut ended = 0;
    let answered = loop {
        let mut client = Client::ask(&address, ASK, interrupted, patience);
        // A gang that has ended lets a client in until its last member is gone and answers
        // nothing. The client asks again.
        let Ok(first) = client.frame() else {
            assert!(began.elapsed() < 3 * patience, "no gang answers at {address}");
            std::thread::sleep(Duration::from_millis(20));
            continue;
        };
        let first = first.expect("a response begins with a frame");
        assert!(same(&first, &expected[0][0]), "{first:?} is not {:?}", expected[0][0]);
        if ended == 2 {
            let second = client.frame().unwrap().expect("a response has two frames");
            assert_eq!(client.frame().unwrap(), None);
            break second;
        }
        // The first frame has arrived. The member that parks in this incarnation says so once
        // the second pass has begun for it, and is killed then.
        let member = format!("{}-{}", ended + 1, 1 - ended);
        let (parked, waited) = (seen.join(format!("{member}-parked")), Instant::now());
        while !parked.exists() {
            assert!(waited.elapsed() < Duration::from_secs(10), "{member} has not parked");
            std::thread::sleep(Duration::from_millis(5));
        }
        let process = std::fs::read_to_string(seen.join(member)).unwrap();
        let killed = Command::new("kill").args(["-KILL", &process]).status();
        assert!(killed.expect("this host has a `kill`").success());
        // The request ends there, long before a wait on the dead member would have run out:
        // its stream closes with no frame more and no end. The client asks again, and that is
        // a new request to a new incarnation of the gang.
        client.0.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        let closed = client.frame().expect_err("a request outlived a member of its gang");
        let waited = matches!(closed.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut);
        assert!(!waited, "{closed}");
        ended += 1;
    };
    assert!(
        same(&answered, &expected[0][1]),
        "{answered:?} is not {:?}",
        expected[0][1]
    );

    // A client that leaves after the first frame of its response ends its request and nothing
    // else: the gang answers the next client whole.
    let mut leaves = Client::ask(&address, ASK, left, patience);
    let first = leaves.frame().unwrap().expect("a response begins with a frame");
    assert!(same(&first, &expected[1][0]), "{first:?} is not {:?}", expected[1][0]);
    drop(leaves);
    let mut stays = Client::ask(&address, ASK, left, patience);
    for expected in &expected[1] {
        let frame = stays.frame().unwrap().expect("a response has two frames");
        assert!(same(&frame, expected), "{frame:?} is not {expected:?}");
    }
    assert_eq!(stays.frame().unwrap(), None);

    let mut last = Client::ask(&address, PART, 0., patience);
    assert_eq!(last.frame().unwrap(), None);
    assert_eq!(launcher.join().unwrap().unwrap(), End::Finished);
    // The member that was left when its peer was killed ended its attempt over that peer.
    let said = std::fs::read_to_string(seen.join("said")).unwrap();
    for (incarnation, killed) in [(1, 1), (2, 0)] {
        let left = format!("incarnation {incarnation} slot {} ends its attempt: ", 1 - killed);
        let cause = said.lines().find_map(|line| Some(line.split_once(&left)?.1));
        let named = cause.is_some_and(|cause| cause.contains(&format!("slot {killed}")));
        assert!(named, "{said}");
    }
    // Two incarnations were ended, each with a member parked, and the third was the gang to
    // the last request.
    let mut written: Vec<String> = std::fs::read_dir(&seen)
        .unwrap()
        .map(|written| written.unwrap().file_name().into_string().unwrap())
        .collect();
    written.sort();
    let members = ["1-0", "1-1", "1-1-parked", "2-0", "2-0-parked", "2-1", "3-0", "3-1"];
    assert_eq!(written, [&members[..], &["said"]].concat());
    std::fs::remove_dir_all(&seen).unwrap();
}

#[test]
fn a_request_that_is_interrupted_is_replayed_as_a_new_request() {
    let members = [Entries::default(), Entries::default()];
    serves("mesh block served", members, CASES[0].0, true, Duration::from_secs(60));
}

/// The member that accepts runs on CUDA and its peer on HIP.
#[cfg(all(feature = "cuda", feature = "hip"))]
#[test]
#[ignore = "requires a CUDA and a HIP owner and matching images"]
fn a_request_to_a_gang_on_two_kinds_of_card_is_replayed_when_it_is_interrupted() {
    let on = |device| Entries::new([("device", device)]).unwrap();
    let members = [on("cuda"), on("hip")];
    // A member opens its card before the gang starts, and waits for one that another job holds.
    serves(
        "mesh block served on two cards",
        members,
        DType::F32,
        false,
        Duration::from_secs(300),
    );
}

const REPLICA: MeshAxis = MeshAxis::Replica;
/// How many samples the replicas share out.
const SAMPLES: usize = 6;

/// Three replicas of two slices each. The replicas hold one, two and three of the samples, and
/// the slices cut the inner axis in two and three.
fn replicas() -> (MeshShape, Arc<PieceMap>, Arc<PieceMap>) {
    let samples = PieceMap::new(SAMPLES, 1, &[1, 3], &[0, 1, 2], 3).unwrap();
    let inner = PieceMap::new(INNER, 1, &[2], &[0, 1], 2).unwrap();
    (MeshShape::new(3, 1, 2).unwrap(), Arc::new(samples), Arc::new(inner))
}

/// The dimensions of the block's inputs when its activations are [`SAMPLES`] samples and have
/// `rank` axes.
fn sampled(rank: usize) -> [&'static [usize]; 5] {
    let activations: &[usize] = match rank {
        2 => &[SAMPLES, WIDTH],
        3 => &[SAMPLES, 3, WIDTH],
        _ => panic!("the block has no activations of rank {rank}"),
    };
    [activations, DIMS[1], DIMS[2], DIMS[3], DIMS[4]]
}

/// The whole inputs of the block on [`sampled`] activations, and the cotangent of its output.
async fn sampled_wholes(rank: usize, dtype: DType) -> Result<([Tensor; 5], Tensor)> {
    let dims = sampled(rank);
    let mut wholes = Vec::new();
    for (input, dims) in dims.into_iter().enumerate() {
        wholes.push(wave(dims, 0.4 + input as f64, dtype).await?);
    }
    let seed = wave(dims[0], 2.5, dtype).await?;
    Ok((wholes.try_into().expect("five inputs"), seed))
}

/// The label of [`sampled`] activations: every replica holds its samples, whole at each slice.
fn samples_of(rank: usize, dtype: DType) -> ValueLabel {
    let (mesh, samples, _) = replicas();
    let shard = Spread::Shard {
        tensor_axis: 0,
        pieces: samples,
    };
    let layout = MeshLayout::at(mesh, MeshCoord::ORIGIN).unwrap();
    let layout = layout.across(SLICE, Spread::Replica).unwrap();
    ValueLabel {
        layout: layout.across(REPLICA, shard).unwrap(),
        dims: sampled(rank)[0].into(),
        format: StorageFormat::Dense(dtype),
    }
}

/// The row of [`block`] on the mesh of [`replicas`], with every input tracked: the activations
/// are cut by sample along the replicas, and everything else is whole at each replica and cut
/// along the slices as before.
async fn replicated_row(rank: usize, dtype: DType) -> Result<Rc<SemanticPlan>> {
    let (mesh, _, inner) = replicas();
    let dims = sampled(rank);
    let inputs = core::array::from_fn(|input| {
        if input == 0 {
            let label = samples_of(rank, dtype);
            return Declared { label, tracked: true };
        }
        let along_slice = match CUT[input] {
            Some(tensor_axis) => Spread::Shard {
                tensor_axis,
                pieces: inner.clone(),
            },
            None => Spread::Replica,
        };
        let layout = MeshLayout::at(mesh, MeshCoord::ORIGIN).unwrap();
        let layout = layout.across(SLICE, along_slice).unwrap();
        let label = ValueLabel {
            layout: layout.across(REPLICA, Spread::Replica).unwrap(),
            dims: dims[input].into(),
            format: StorageFormat::Dense(dtype),
        };
        Declared { label, tracked: true }
    });
    Ok(Rc::new(dry_run(mesh, inputs, block).await?))
}

/// The samples of `whole` the replica `replica` holds.
async fn of_samples(whole: &Tensor, samples: &PieceMap, replica: u32) -> Result<Tensor> {
    let parts = samples
        .held_by(replica)
        .ranges()
        .map(|(global, _)| whole.narrow(0, global.start, global.len()))
        .collect::<Result<Vec<_>>>()?;
    cat(&parts[..], 0).await
}

/// The coordinate `coord` of the [`replicas`] follows `plan` under `pass` over `exchange` and
/// sends the cotangent of its samples back, twice `seed`. Gives its output and the cotangents
/// of what it holds of the inputs.
async fn replica_slice(
    plan: &Rc<SemanticPlan>,
    wholes: &[Tensor; 5],
    seed: &Tensor,
    coord: MeshCoord,
    pass: u64,
    exchange: Rc<dyn Exchange>,
) -> Result<(Tensor, [Tensor; 5])> {
    let (_, samples, inner) = replicas();
    let (replica, slice) = (coord.index(REPLICA), coord.index(SLICE));
    let mut local = Vec::new();
    for (input, whole) in wholes.iter().enumerate() {
        local.push(Some(if input == 0 {
            of_samples(whole, &samples, replica).await?
        } else {
            held(whole, input, &inner, slice).await?
        }));
    }
    let local = <[Option<Tensor>; 5]>::try_from(local).expect("five inputs");
    let run = follow(plan, coord, pass, &Device::Cpu, exchange, local, block).await?;
    let output = run.outputs()[0].clone().expect("every coordinate has its samples");
    let seed = of_samples(seed, &samples, replica).await?;
    let returned = run.backward([Some(seed.add(&seed).await?)]).await?;
    Ok((
        output,
        returned.map(|cotangent| cotangent.expect("every input is tracked")),
    ))
}

/// What each coordinate of the [`replicas`] sees when they are all tasks of this thread, in the
/// order of the mesh's coordinates.
async fn replicas_on_one_thread(rank: usize, dtype: DType) -> Result<Vec<(Tensor, [Tensor; 5])>> {
    let (mesh, ..) = replicas();
    let (wholes, seed) = sampled_wholes(rank, dtype).await?;
    let plan = replicated_row(rank, dtype).await?;
    let exchange: Rc<dyn Exchange> = Rc::new(LocalExchange::new());
    let one = |coord| replica_slice(&plan, &wholes, &seed, coord, PASS, exchange.clone());
    try_join_all(mesh.coords().map(one)).await
}

#[clumsy_compute_macros::test]
async fn the_replicas_of_one_thread_match_one_owner() -> Result<()> {
    let (dtype, split) = CASES[0];
    let (mesh, samples, inner) = replicas();
    for rank in [2, 3] {
        let (wholes, seed) = sampled_wholes(rank, dtype).await?;
        let (output, cotangents) = single_owner(&wholes, &seed).await?;

        // Nothing crosses between replicas on the way forward. On the way back the cotangent
        // of each input that every replica holds is added along the replicas.
        let plan = replicated_row(rank, dtype).await?;
        let along = |entry: &ExchangeEntry| match entry {
            ExchangeEntry::Forward { step } => match &plan.steps()[*step as usize].class {
                OpClass::Transition(transition) => transition.axis(),
                class => panic!("{class:?} exchanges nothing"),
            },
            ExchangeEntry::Backward { transition, .. } => transition.axis(),
        };
        assert!(plan.forward_entries().iter().all(|entry| along(entry) == SLICE));
        let summed: Vec<u32> = (plan.backward_entries().iter())
            .filter(|entry| along(entry) == REPLICA)
            .map(|entry| match entry {
                ExchangeEntry::Backward {
                    value,
                    transition: Transition::AllReduce { .. },
                    ..
                } => value.0,
                entry => panic!("{entry:?} is no sum"),
            })
            .collect();
        assert_eq!(summed.len(), 4, "{summed:?}");
        assert!(summed.iter().all(|value| (1..5).contains(value)), "{summed:?}");

        let seen = replicas_on_one_thread(rank, dtype).await?;
        for (coord, (distributed, returned)) in mesh.coords().zip(&seen) {
            let (replica, slice) = (coord.index(REPLICA), coord.index(SLICE));
            let expected = of_samples(&output, &samples, replica).await?;
            assert!(distance(distributed, &expected).await? <= split);
            for (input, (returned, whole)) in returned.iter().zip(&cotangents).enumerate() {
                let expected = if input == 0 {
                    of_samples(whole, &samples, replica).await?
                } else {
                    held(whole, input, &inner, slice).await?
                };
                let apart = distance(returned, &expected).await?;
                assert!(apart <= split, "input {input} at {coord:?} is {apart} away");
            }
        }
    }
    Ok(())
}

/// The squares of the samples, added along the replicas on the way forward.
async fn reduced([samples]: [MeshValue; 1]) -> Result<[RegionOutput; 1]> {
    let squares = samples.sum_squares(&[0]).await?;
    Ok([squares.all_reduce(REPLICA).await?.into()])
}

/// An activation of a value every coordinate holds whole: nothing is handed off.
async fn activated([value]: [MeshValue; 1]) -> Result<[RegionOutput; 1]> {
    Ok([value.silu().await?.into()])
}

/// What one owner of everything computes when the samples of the replica `absent` send no
/// cotangent back: its output, and the cotangent of each whole input.
async fn owner_without(rank: usize, dtype: DType, absent: u32) -> Result<(Tensor, [Tensor; 5])> {
    let (mesh, samples, _) = replicas();
    let (wholes, seed) = sampled_wholes(rank, dtype).await?;
    let mut sent = Vec::new();
    for replica in 0..mesh.extent(REPLICA) {
        let part = of_samples(&seed, &samples, replica).await?;
        sent.push(if replica == absent {
            part.sub(&part).await?
        } else {
            part
        });
    }
    single_owner(&wholes, &cat(&sent[..], 0).await?).await
}

/// Leave as a process that is killed does, with whatever it holds.
fn die() -> ! {
    let kill = Command::new("kill")
        .args(["-KILL", &std::process::id().to_string()])
        .status();
    kill.expect("this host has a `kill`");
    std::thread::sleep(Duration::from_secs(10));
    panic!("the member outlived its kill");
}

/// The test a launcher runs this binary for, once per member of each gang of a job.
const REPLICA_MEMBER: &str = "a_member_of_a_job_of_gangs";
/// The activations the gangs of a job compute.
const RANK: usize = 3;
/// How many windows a job commits.
const WINDOWS: u64 = 2;

#[test]
fn a_member_of_a_job_of_gangs() {
    // Only a launcher invites this process. In a run of the tests it is alone and there is
    // nothing to do.
    let Some(bootstrap) = arrive().unwrap() else {
        return;
    };
    let (dtype, split) = CASES[0];
    let member = async {
        let (mesh, _, inner) = replicas();
        // A job may seat another number of replicas than it has gangs.
        let seats = bootstrap.job.get("replicas").map(|seats| seats.parse().unwrap());
        let mesh = seats.map_or(mesh, |seats| MeshShape::new(seats, 1, 2).unwrap());
        let world = World::enter(mesh, &Device::Cpu).await?;
        let plan = match bootstrap.job.get("row") {
            Some("reduced") => {
                let label = samples_of(2, dtype);
                Rc::new(dry_run(mesh, [Declared { label, tracked: false }], reduced).await?)
            }
            // The row of a mesh with one replica more than the job has gangs.
            Some("wide") => {
                let wide = MeshShape::new(4, 1, 2).unwrap();
                let layout = MeshLayout::at(wide, MeshCoord::ORIGIN).unwrap();
                let layout = layout.across(SLICE, Spread::Replica).unwrap();
                let label = ValueLabel {
                    layout: layout.across(REPLICA, Spread::Replica).unwrap(),
                    dims: sampled(2)[0].into(),
                    format: StorageFormat::Dense(dtype),
                };
                Rc::new(dry_run(wide, [Declared { label, tracked: false }], activated).await?)
            }
            _ => replicated_row(RANK, dtype).await?,
        };
        world.agree(&plan).await?;
        // What a job has its program get wrong, in every member and in every attempt alike.
        let misuse = bootstrap.job.get("misuse");
        // A window is opened or awaited once the World has started.
        match misuse {
            Some("early") if world.opens() => drop(world.open(0, b"").await?),
            Some("early") => drop(world.opened().await?),
            _ => {}
        }
        world.start().await?;
        let [coord] = *world.coords() else {
            panic!("a member runs one coordinate");
        };
        let (replica, slice) = (coord.index(REPLICA), coord.index(SLICE));
        assert_eq!(replica, bootstrap.gang.gang);
        let at = mesh.coords().position(|seated| seated == coord).unwrap();
        let alone = seen_values(&replicas_on_one_thread(RANK, dtype).await?[at..=at]).await?;
        // The gang a job names loses its last member inside the first window.
        let lost = bootstrap.job.get("dies").map(|gang| gang.parse::<u32>().unwrap());
        let dies = lost == Some(replica) && bootstrap.slot + 1 == bootstrap.gang.slots;

        let (wholes, seed) = sampled_wholes(RANK, dtype).await?;
        // A coordinate of another gang, and a value to hand it.
        let abroad = mesh.coords().find(|other| other.index(REPLICA) != replica);
        let abroad = abroad.expect("a job has several gangs");
        let term = wave(&[1], 0.0, dtype).await?;
        let (mut voided, mut committed) = (0, 0);
        loop {
            // The version of the state is the number of windows that were applied to it.
            let window = match world.opens() {
                true if committed == WINDOWS => break,
                true => world.open(committed, b"").await?,
                false => match world.opened().await? {
                    Some(window) => window,
                    None => break,
                },
            };
            assert_eq!(window.state, committed);
            if dies {
                die();
            }
            match misuse {
                // A window is closed before the next is opened or awaited, and before the
                // member parts.
                Some("opens") if world.opens() => drop(world.open(committed, b"").await?),
                Some("opens") => drop(world.opened().await?),
                Some("parts") => world.finish().await?,
                // The process that opens the windows does not await them, and no other
                // opens one.
                Some("awaits") if world.opens() => drop(world.opened().await?),
                Some("intrudes") if !world.opens() => drop(world.open(committed, b"").await?),
                // Nothing but the sum of an input's cotangent goes to another gang, and a
                // gang gives that sum the term of its own replica.
                Some("crosses") => {
                    let key = ExchangeKey::new(window.number, 0, coord, abroad);
                    world.exchange().send(key, &term).await?;
                }
                Some("strays") => {
                    let landing = Landing {
                        dtype,
                        dims: &[1],
                        device: &Device::Cpu,
                    };
                    let exchange = world.exchange();
                    let sum = exchange.sum(window.number, 0, abroad, REPLICA, &term, landing);
                    drop(sum.expect("a job adds the terms of its gangs in one place").await?);
                }
                // A World starts once.
                Some("starts") => world.start().await?,
                _ => {}
            }
            // A sum crosses the gangs inside the window of its number.
            let pass = window.number + u64::from(misuse == Some("sums"));
            let seen = replica_slice(&plan, &wholes, &seed, coord, pass, world.exchange()).await?;
            // Every member says where it sits, and the one that decides puts what it was told
            // on the outcome: one note from each member of each gang that stands.
            let said = [replica as u8, slice as u8];
            let record = async |decided: &Decided<'_>| {
                let notes = decided.notes().flat_map(|(gang, slot, note)| {
                    assert_eq!(note, [gang as u8, slot as u8]);
                    note.to_vec()
                });
                Ok(notes.collect())
            };
            let outcome = world.close(&window, committed, Finding::Holds, &said, record).await?;
            if misuse == Some("closes") {
                // A window is closed once.
                let again = async |_: &Decided<'_>| Ok(Vec::new());
                world.close(&window, committed, Finding::Holds, &said, again).await?;
            }
            if outcome.verdict == Verdict::Commit {
                let stand = world.replicas(&window);
                assert_eq!(stand.len(), window.sealed.len());
                let all = stand.iter().flat_map(|gang| [[*gang as u8, 0], [*gang as u8, 1]]);
                assert_eq!(*outcome.note, *all.flatten().collect::<Vec<u8>>());
            }
            match (outcome.verdict, window.sealed.len()) {
                // The same operations on the same bytes in the same order, with the other
                // replicas in other gangs: the member of gang 0 adds the terms as each
                // coordinate would.
                (Verdict::Commit, 3) => assert_eq!(seen_values(&[seen]).await?, alone),
                // The sums of a window that is sealed without a gang have no term of its
                // replica: they are those of an owner whose samples of that replica send
                // nothing back.
                (Verdict::Commit, 2) => {
                    let (output, cotangents) = owner_without(RANK, dtype, lost.unwrap()).await?;
                    let (_, samples, _) = replicas();
                    let mut expected = vec![of_samples(&output, &samples, replica).await?];
                    for (input, whole) in cotangents.iter().enumerate() {
                        expected.push(if input == 0 {
                            of_samples(whole, &samples, replica).await?
                        } else {
                            held(whole, input, &inner, slice).await?
                        });
                    }
                    let seen = core::iter::once(&seen.0).chain(&seen.1);
                    for (at, (seen, expected)) in seen.zip(&expected).enumerate() {
                        let apart = distance(seen, expected).await?;
                        assert!(apart <= split, "tensor {at} at {coord:?} is {apart} away");
                    }
                }
                // A window that lost a gang is nobody's to apply, and is computed again.
                (Verdict::Void, _) => {
                    assert!(lost.is_some(), "window {} is void", window.number);
                    voided += 1;
                    continue;
                }
                other => panic!("window {} came to {other:?}", window.number),
            }
            committed += 1;
        }
        world.finish().await?;
        // A member of a job that loses a gang says what it saw where its launcher looks.
        if let Some(seen) = bootstrap.job.get("seen") {
            let said = format!("{voided} void and {committed} committed");
            std::fs::write(format!("{seen}/gang-{replica}-slot-{}", bootstrap.slot), said)?;
        }
        Ok(())
    };
    if let Err(error) = clumsy_runtime::run(member) {
        let said = format!("{error:#}");
        // A member that leaves with an error says it where its launcher looks, too.
        if let Some(seen) = bootstrap.job.get("seen") {
            let (gang, slot) = (bootstrap.gang.gang, bootstrap.slot);
            let _ = std::fs::write(format!("{seen}/gang-{gang}-slot-{slot}"), &said);
        }
        let _ = io::stderr().write_all(format!("{said}\n").as_bytes());
        std::process::exit(leaving(&error).into());
    }
}

/// A job of three gangs of two members, each of which is this binary again.
fn job_of_gangs(settings: Entries) -> (Job, Command) {
    let job = Job {
        name: "mesh replicas".into(),
        rendezvous_deadline: Duration::from_secs(60),
        pass_deadline: Duration::from_secs(60),
        settings,
        members: vec![Entries::default(); 2].into(),
        gangs: 3,
        starts: None,
        memory_node_per_run: false,
        fabric: Fabric::LOOPBACK,
        record: false,
        restarts: 0,
        lineage: None,
        base: None,
        holds: Box::default(),
        trace: None,
    };
    let mut program = Command::new(std::env::current_exe().unwrap());
    program
        .args(["--exact", REPLICA_MEMBER, "--nocapture"])
        .stdout(Stdio::null());
    (job, program)
}

#[test]
fn the_gangs_of_a_job_compute_what_the_replicas_of_one_thread_do() {
    // Each member holds what its coordinate sees against the same coordinate of one thread
    // itself: it leaves well only when they are the same.
    let (job, mut program) = job_of_gangs(Entries::default());
    assert_eq!(launch(&job, &mut program).unwrap(), End::Finished);

    // A mesh of more replicas than the job has gangs is refused, and so are a row of such a
    // mesh and a row that adds anything along the replicas on the way forward. So is what a
    // program gets wrong about its windows: one that it opens or awaits before the World
    // has started, or with a window open, a member that parts with one open, one that awaits
    // a window it is to open, one that opens a window it is to await, a second start, a window
    // that is closed twice, a payload for another gang, a term of another gang's replica, and
    // a sum across the gangs outside the window of its number. The member the job ends for
    // says which of them it was refused for.
    let refused = [
        ("replicas", "4", "the mesh has 4 replicas and the job has 3 gangs"),
        (
            "row",
            "wide",
            "the row is of a mesh of 4x1x2 and the World is of a mesh of 3x1x2",
        ),
        ("row", "reduced", "along the replica axis on the way forward"),
        ("misuse", "early", "the World has not started"),
        ("misuse", "opens", "window 0 is open and was not closed"),
        (
            "misuse",
            "awaits",
            "the member in slot 0 of gang 0 opens the windows of a job itself",
        ),
        (
            "misuse",
            "intrudes",
            "the member in slot 0 of gang 0 opens the windows of a job",
        ),
        (
            "misuse",
            "crosses",
            "crosses between gangs, where only the sum of an input's cotangent does",
        ),
        (
            "misuse",
            "strays",
            "across gangs: a gang sends the term of its own replica",
        ),
        ("misuse", "starts", "a World starts once"),
        ("misuse", "parts", "window 0 is open and was not closed"),
        ("misuse", "closes", "window 0 is not the window that is open"),
        (
            "misuse",
            "sums",
            "adds a cotangent across gangs outside a window of its number",
        ),
    ];
    for (name, value, cause) in refused {
        let seen = std::env::temp_dir().join(format!("clumsy-mesh-refused-{value}-{}", std::process::id()));
        std::fs::create_dir_all(&seen).unwrap();
        let settings = [(name, value.to_owned()), ("seen", seen.to_str().unwrap().to_owned())];
        let (job, mut program) = job_of_gangs(Entries::new(settings).unwrap());
        program.stderr(Stdio::null());
        let ended = launch(&job, &mut program).unwrap();
        let End::Refused { gang, slot } = ended else {
            panic!("{name} {value}: {ended:?}");
        };
        let said = std::fs::read_to_string(seen.join(format!("gang-{gang}-slot-{slot}"))).unwrap();
        assert!(said.contains(cause), "{name} {value}: {said}");
        std::fs::remove_dir_all(&seen).unwrap();
    }
}

#[test]
fn a_gang_lost_inside_a_window_adds_no_term_to_the_windows_that_follow() {
    let seen = std::env::temp_dir().join(format!("clumsy-mesh-replicas-{}", std::process::id()));
    std::fs::create_dir_all(&seen).unwrap();
    let settings = [("dies", "1".to_owned()), ("seen", seen.to_str().unwrap().to_owned())];
    let (job, mut program) = job_of_gangs(Entries::new(settings).unwrap());
    program.stderr(Stdio::null());
    // The lost gang starts again alone and waits at the hub, which takes no gang back: the
    // job ends for it once the gangs that were left have finished.
    let job = Job { restarts: 1, ..job };
    let End::Failed(reason) = launch(&job, &mut program).unwrap() else {
        panic!("a job outlived its gang");
    };
    assert!(reason.starts_with("gang 1: "), "{reason}");
    // Every member of the gangs that were left saw the window void, computed it again without
    // the lost replica and applied what the job commits.
    for (gang, slot) in [(0, 0), (0, 1), (2, 0), (2, 1)] {
        let said = std::fs::read_to_string(seen.join(format!("gang-{gang}-slot-{slot}")));
        let said = said.unwrap_or_else(|error| panic!("gang {gang} slot {slot} said nothing: {error}"));
        assert_eq!(
            said,
            format!("1 void and {WINDOWS} committed"),
            "gang {gang} slot {slot}"
        );
    }
    std::fs::remove_dir_all(&seen).unwrap();
}
