//! Measure one two-slice Qwen3.5 text training job, not inference or a dry run.
use anyhow::{
    Context,
    Result,
    ensure,
};
use clap::Parser;
use clumsy_nn::{
    AdamW,
    AdamWConfig,
    AdamWOptions,
    DType,
    Device,
    MomentPolicy,
    Tensor,
    TensorMut,
    U24,
    VarBuilder,
    VarStore,
    mesh::{
        At,
        Decision,
        Position,
        Seat,
        Trainer,
    },
};
use clumsy_runtime::gang::{
    End,
    Entries,
    Fabric,
    Job,
    arrive,
    launch,
};
use clumsy_tensor::{
    DeviceSelector,
    bytes,
    mesh::{
        MeshShape,
        MeshValue,
        PieceMap,
        World,
        follow,
    },
    operation::reduction::sum_squares_f64,
    quantized,
};
use clumsy_transformer::qwen::qwen3_5::{
    Config,
    mesh::{
        Slices,
        Training,
        Weights,
    },
};
use serde::{
    Deserialize,
    Serialize,
};
use serde_json::json;
use sha2::{
    Digest,
    Sha256,
};
use std::{
    cell::Cell,
    path::PathBuf,
    process::Command,
    time::{
        Duration,
        Instant,
    },
};

const UPDATES: u64 = 4;

/// One warm-up and three measured AdamW updates on CUDA 0 and HIP 0.
#[derive(Parser)]
struct Args {
    /// Local HF safetensors directory.
    model: PathBuf,
    /// Complete decoder layers to train, zero-based and comma-separated.
    #[arg(long, required = true, value_delimiter = ',')]
    layers: Vec<usize>,
    /// Input tokens per window (one synthetic sequence).
    #[arg(long, default_value_t = 64)]
    length: usize,
    /// Lossy Q8_0 storage of frozen row projections (requires ggml).
    #[arg(long)]
    q8_frozen_rows: bool,
    /// Use two CPU members for a small fixture instead of cards.
    #[arg(long)]
    cpu: bool,
}

fn halves(n: usize) -> Result<PieceMap> {
    ensure!(n.is_multiple_of(2), "cannot divide {n} units equally");
    Ok(PieceMap::new(n, 1, &[n / 2], &[0, 1], 2)?)
}

async fn load(args: &Args, world: &World, device: &Device) -> Result<(Training, Seat<f32>, usize)> {
    let [coord] = *world.coords() else {
        anyhow::bail!("expected one local seat")
    };
    let (config, mut file) = clumsy_transformer::open_archive::<Config>(&args.model).await?;
    if matches!(device, Device::Cpu) {
        let elements = file
            .tensors()
            .values()
            .map(|t| t.shape.iter().product::<usize>())
            .sum::<usize>();
        ensure!(elements <= 800_000_000, "models above 800M parameters require GPUs");
    }
    let vocab = config.embedding.vocab_size;
    ensure!(
        vocab <= U24::MAX as usize && args.length >= 2,
        "need U24 IDs and at least two tokens"
    );
    let cuts = Slices {
        vocabulary: halves(vocab)?,
        attention: halves(config.attention.num_key_value_heads)?,
        delta: halves(config.delta.linear_num_key_heads)?,
        mlp: halves(config.mlp.intermediate_size)?,
    };
    let mut weights = Weights::for_layers(&file, &args.layers)?;
    weights.q8_frozen_rows = args.q8_frozen_rows;
    let decoder = Training::declare(
        config,
        &file,
        world.mesh(),
        PieceMap::whole(1),
        args.length,
        &cuts,
        &weights,
    )
    .await?;
    world.agree(decoder.plan()).await?;
    let store = decoder.load(coord, &mut file, device).await?;
    let state = VarStore::new();
    let adam = AdamW::for_seat(
        store.parameters(),
        AdamWConfig::default(),
        Default::default(),
        AdamWOptions {
            moments: MomentPolicy::Bnb8 { min_elements: 0 },
            ..Default::default()
        },
        VarBuilder::from_store(state.clone(), DType::F32, device.clone()).pp("optimizer"),
    )
    .await?;
    Ok((decoder, Seat::new(coord, store, state, adam)?, vocab))
}

#[derive(Serialize, Deserialize)]
struct Resident {
    device: Box<str>,
    weight_bytes: usize,
    trainable_elements: usize,
    bnb8_bytes: usize,
    setup_peak_bytes: Option<usize>,
}

fn inventory(decoder: &Training, seat: &Seat<f32>, device: &Device) -> Result<Resident> {
    let mut resident = Resident {
        device: device.to_string().into(),
        weight_bytes: 0,
        trainable_elements: 0,
        bnb8_bytes: 0,
        setup_peak_bytes: device.take_allocation_peak(),
    };
    for placed in decoder.parameters() {
        if placed.local(seat.coord())?.storage.is_none() {
            continue;
        }
        let p = placed.parameter();
        let value = seat.model().get(&p.name)?;
        resident.weight_bytes += value.storage().num_bytes();
        if p.policy.enabled {
            resident.trainable_elements += value.numel();
            let adam = seat.optimizer();
            ensure!(adam.master_weight(&p.name)?.is_none(), "unexpected master: {}", p.name);
            for component in adam.encoded_moments(&p.name)?.components() {
                resident.bnb8_bytes += component.storage().num_bytes();
            }
        }
    }
    Ok(resident)
}

// Encoded frozen rows aren't optimizer parameters. Walk the placement in the
// same order both times and hash the actual bytes, not decoded approximations.
async fn frozen(decoder: &Training, seat: &Seat<f32>) -> Result<[u8; 32]> {
    let mut hash = Sha256::new();
    let mut room = Vec::new();
    for placed in decoder.parameters() {
        let p = placed.parameter();
        if p.policy.enabled || placed.local(seat.coord())?.storage.is_none() {
            continue;
        }
        let value = seat.model().get(&p.name)?;
        room = if value.quantization().is_some() {
            quantized::encoded_bytes(&value).await?
        } else {
            bytes::read_le_bytes(&value, room).await?
        };
        hash.update(&room);
    }
    Ok(hash.finalize().into())
}

async fn verify(seat: &Seat<f32>, version: u64) -> Result<()> {
    let adam = seat.optimizer();
    ensure!(adam.step_count()? == version, "wrong optimizer step at {version}");
    for p in &seat.model().parameters() {
        let name = p.name();
        if version == UPDATES {
            let expected = if p.options().enabled { version } else { 0 };
            ensure!(
                adam.parameter_update_count(name)? == expected,
                "wrong update count: {name}"
            );
        }
        if p.options().enabled {
            // The codes are bytes. Only the weights and scales can go nonfinite.
            let [_, _, a, b] = adam.encoded_moments(name)?.components();
            for value in [p.variable().tensor(), a, b] {
                let sum = sum_squares_f64(&value.detach()).await?.to_device(&Device::Cpu).await?;
                ensure!(
                    sum.as_slice::<f64>()?[0].is_finite(),
                    "nonfinite update {version}: {name}"
                );
            }
        }
    }
    Ok(())
}

#[derive(Default, Clone, Copy, Serialize, Deserialize)]
struct Window {
    forward_peak_bytes: Option<usize>,
    backward_peak_bytes: Option<usize>,
    update_peak_bytes: Option<usize>,
    peak_bytes: Option<usize>,
    host_gradient_bytes: usize,
}

async fn peer(world: &World, pass: u64) -> Result<Box<[u8]>> {
    let message = world.announced().await?.context("peer left before reporting")?;
    ensure!(message.pass == pass, "unexpected peer report for pass {}", message.pass);
    Ok(message.note)
}

async fn measure(args: &Args, device: Device) -> Result<()> {
    let world = World::enter(MeshShape::new(1, 1, 2)?, &device).await?;
    let (decoder, seat, vocab) = load(args, &world, &device).await?;
    let resident = inventory(&decoder, &seat, &device)?;
    let initial = frozen(&decoder, &seat).await?;
    let mut trainer = Trainer::new(&world, vec![seat], decoder.samples(), 0, Position::default())?;
    device.synchronize().await?;
    world.start().await?;
    if world.opens() {
        let other: Resident = serde_json::from_slice(&peer(&world, 0).await?)?;
        println!(
            "{}",
            json!({
                "layers": args.layers, "q8_frozen_rows": args.q8_frozen_rows, "batch": 1, "length": args.length,
                "slices": [resident, other],
            })
        );
    } else {
        world.begin(0, &serde_json::to_vec(&resident)?).await?;
    }

    let reading = Cell::new(Window::default());
    let each = async |at: &At<'_, f32>| {
        let first = at.samples().start * args.length as u64;
        let row: Box<[_]> = (first..first + args.length as u64)
            .map(|i| U24::new(((i * 7919 + 1) % vocab as u64) as u32))
            .collect();
        let tokens = Tensor::from_slice_on(&row, &[1, args.length], &device).await?;
        // Unshifted labels are the tokens themselves. The loss shifts them.
        let plan = decoder.plan();
        let inputs = at.inputs(plan, |_| Ok(Some(tokens.clone())))?;
        let run = follow(
            plan,
            at.coord(),
            at.pass(),
            &device,
            world.exchange(),
            inputs,
            async |ports: Box<[MeshValue]>| decoder.forward(ports).await,
        )
        .await?;
        let [_, Some(loss)] = run.outputs() else {
            anyhow::bail!("missing decoder loss")
        };
        let loss = loss.detach().to_device(&Device::Cpu).await?;
        at.loss(f64::from(loss.as_slice::<f32>()?[0]));
        let forward_peak_bytes = device.take_allocation_peak();
        let seed = TensorMut::full(1f32, &[1], &device).await?.into_tensor();
        at.backward(run, [None, Some(seed)]).await?;
        reading.set(Window {
            forward_peak_bytes,
            backward_peak_bytes: device.take_allocation_peak(),
            host_gradient_bytes: at.staged_gradient_bytes(),
            ..Default::default()
        });
        Ok(())
    };
    for version in 1..=UPDATES {
        let end = Position {
            version,
            cursor: version,
        };
        let before = (world.payload_bytes(), world.card_bytes());
        device.take_allocation_peak(); // exclude validation between windows
        let start = Instant::now();
        if world.opens() {
            world.begin(version, &[]).await?;
        } else {
            peer(&world, version).await?;
        }
        let step = trainer.step(end, &each).await?.context("missing window")?;
        device.synchronize().await?;
        // Neither member starts validation until both updates have drained.
        world.begin(version, &[]).await?;
        peer(&world, version).await?;
        let seconds = start.elapsed().as_secs_f64();
        let mut local = reading.get();
        local.update_peak_bytes = device.take_allocation_peak();
        local.peak_bytes = local
            .forward_peak_bytes
            .max(local.backward_peak_bytes)
            .max(local.update_peak_bytes);
        let payload = world.payload_bytes() - before.0;
        let direct = world.card_bytes() - before.1;
        ensure!(
            step.verdict == Decision::Commit && step.at == end,
            "window {version}: {:?}",
            step.verdict
        );
        let (loss, count) = step.loss.context("missing loss")?;
        ensure!(count == 1 && loss.is_finite(), "invalid loss for window {version}");
        ensure!(
            local.host_gradient_bytes == 4 * resident.trainable_elements,
            "incomplete gradient staging"
        );
        verify(&trainer.seats()[0], version).await?;
        // The report also tells slot zero that its peer is ready for the next start.
        if world.opens() {
            let (other, sent, card): (Window, u64, u64) = serde_json::from_slice(&peer(&world, version).await?)?;
            ensure!((payload, direct) == (sent, card), "peer transfer counts differ");
            println!(
                "{}",
                json!({
                    "update": version, "warmup": version == 1, "seconds": seconds, "loss": loss,
                    "tokens_per_second": args.length as f64 / seconds, "slices": [local, other],
                    "payload_bytes": payload, "direct_card_bytes": direct, "host_routed_bytes": payload - direct,
                })
            );
        } else {
            world
                .begin(version, &serde_json::to_vec(&(local, payload, direct))?)
                .await?;
        }
    }
    ensure!(
        initial == frozen(&decoder, &trainer.seats()[0]).await?,
        "frozen weights changed"
    );
    world.finish().await
}

fn main() -> Result<()> {
    let args = Args::parse();
    if let Some(member) = arrive()? {
        let selector: DeviceSelector = member.member.get("device").context("missing device")?.parse()?;
        return clumsy_runtime::run(async { measure(&args, selector.open_with_env_images()?).await });
    }
    let devices = if args.cpu { ["cpu", "cpu"] } else { ["cuda:0", "hip:0"] };
    let job = Job {
        name: "Qwen3.5 training measurement".into(),
        rendezvous_deadline: Duration::from_secs(1800),
        pass_deadline: Duration::from_secs(1800),
        settings: Entries::default(),
        members: devices
            .into_iter()
            .map(|d| Entries::new([("device", d)]))
            .collect::<std::io::Result<_>>()?,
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
    let mut command = Command::new(std::env::current_exe()?);
    command.args(std::env::args_os().skip(1));
    let end = launch(&job, &mut command)?;
    ensure!(end == End::Finished, "measurement failed: {end:?}");
    println!("{}", json!({"verified_updates": UPDATES, "frozen_unchanged": true}));
    Ok(())
}
