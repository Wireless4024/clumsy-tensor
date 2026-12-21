//! A gated feed-forward block whose inner axis is shared out over the slices of a mesh, against
//! one owner computing the same block with plain tensors.

use std::process::{
    Command,
    Stdio,
};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use clumsy_runtime::gang::{
    Bootstrap,
    End,
    Entries,
    Job,
    launch,
};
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
    World,
    dry_run,
    exit_status,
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
    // Only a launcher hands this process a bootstrap. In a run of the tests it is alone and
    // there is nothing to do.
    let Some(bootstrap) = Bootstrap::from_env().unwrap() else {
        return;
    };
    // The mesh the member seats, which is the gang's size unless the launcher says otherwise.
    let seats = bootstrap.job.get("seats").map(|seats| seats.parse().unwrap());
    let ((mesh, pieces), dtype) = gang_case(seats.unwrap_or(bootstrap.gang.slots));
    let member = async {
        let world = World::enter(mesh).await?;
        // A member its launcher named a device runs its slice there. It is held against the
        // slices of one thread on the CPU, a reference from another backend, and the approved
        // bound for such a reference is the F32 one.
        let named = world.setting("device").map(str::parse::<Device>).transpose()?;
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
        // The member a job names is killed in the first incarnation of its gang, while it
        // holds an input on its device and its peers wait to hear from it.
        let dies = world.setting("dies").map(|slot| slot.parse::<u32>().unwrap());
        if dies == Some(bootstrap.slot) && bootstrap.gang.incarnation == 1 {
            let _held = on(&wholes[0], device).await?;
            let kill = Command::new("kill")
                .args(["-KILL", &std::process::id().to_string()])
                .status();
            kill.expect("this host has a `kill`");
            std::thread::sleep(Duration::from_secs(10));
            panic!("the member outlived its kill");
        }
        let seen = slice(&plan, &pieces, &wholes, &seed, at, device, world.exchange()).await?;
        world.finish().await?;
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
    if let Err(error) = clumsy_runtime::run(member) {
        std::process::exit(exit_status(&error).into());
    }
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
            restarts: 0,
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
        }
    }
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
        settings: Entries::default(),
        members: [on("cuda"), on("hip")].into(),
        restarts: 0,
    };
    let mut program = Command::new(std::env::current_exe().unwrap());
    program.args(["--exact", MEMBER, "--nocapture"]).stdout(Stdio::null());
    assert_eq!(launch(&job, &mut program).unwrap(), End::Finished);

    // The member on either card is killed while it holds an input there. The gang ends, and
    // started again on the same two cards it computes the same.
    for dies in ["0", "1"] {
        let settings = Entries::new([("dies", dies)]).unwrap();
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
