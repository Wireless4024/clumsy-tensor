//! Two members of a gang time how tensors cross between them. The member at the first slice
//! sends the other tensors of one size after another from its device, and the other lands
//! each on its own, then prints how fast they landed, how many of their bytes crossed from
//! card to card, and how many of those it received in the tensor they are.
//! To time TCP instead of shared slots, build this example with `CLUMSY_CONFIG_SET=clumsy.gang.route=Staged`.
//! For comparable timings, keep both members on cores sharing one last-level cache
//! and memory node, even for tensors on a card. On Linux with CPUs 2 and 3 in that group:
//! taskset -c 2,3 target/debug/clumsy-gang --slots 2 --setting device=cuda -- target/debug/examples/mesh_rate
//!
//! The setting `device` names the device a member's tensors lie on, for the whole job or for
//! one member. `sizes` names the lengths in bytes, with a colon between them, and `budget`
//! the bytes that cross for each. With `enters=host` a member names no card as it enters its
//! World, so the same tensors cross in the host memory of its routes: what card memory is
//! held against, in one build.
//!
//! A tensor shorter than 1 MiB crosses in host memory either way, and adds nothing to the
//! bytes counted from card to card, unless this example was built with
//! `CLUMSY_CONFIG_SET=clumsy.mesh.card.min_chunk_bytes=0`. That build is the one that times
//! a short tensor through the memory of a card.
//!
//! The time of a landing includes the memory it lands in, which its device allocates or lends
//! for it and does not write first. The check at the end of a size is of its last tensor,
//! which holds another value than the tensors of that size before it: bytes that an earlier
//! one left in the memory it lands in do not pass for it.
use std::process::ExitCode;
use std::time::{
    Duration,
    Instant,
};

use anyhow::{
    Context as _,
    bail,
    ensure,
};
use clumsy_tensor::mesh::{
    ExchangeKey,
    Landing,
    MeshAxis,
    MeshShape,
    World,
    leave,
};
use clumsy_tensor::operation::creation;
use clumsy_tensor::{
    DType,
    Device,
    DeviceSelector,
    Result,
};

/// The sizes a gang times when the launcher names none, in bytes.
const SIZES: &str = "65536:1048576:4194304:33554432:268435456";
/// The bytes that cross for each size when the launcher sets no `budget`.
const BUDGET: u64 = 2 << 30;

fn number(text: &str, name: &str) -> Result<u64> {
    text.parse()
        .with_context(|| format!("the setting {name} holds `{text}`, which is no number"))
}

/// How many transfers of `bytes` a size is timed over.
fn rounds(budget: u64, bytes: u64) -> u64 {
    (budget / bytes.max(1)).clamp(8, 2000)
}

fn micros(time: Duration) -> f64 {
    time.as_secs_f64() * 1e6
}

async fn program() -> Result<()> {
    let device = match World::told("device")? {
        Some(device) => device.parse::<DeviceSelector>()?.open_with_env_images()?,
        None => Device::from_env()?,
    };
    // The device a member names as it enters decides what its routes may cross in, and the
    // tensors lie on `device` either way.
    let named = match World::told("enters")?.as_deref() {
        None | Some("card") => device.clone(),
        Some("host") => Device::Cpu,
        Some(other) => bail!("the setting enters holds `{other}`"),
    };
    let mesh = MeshShape::new(1, 1, 2)?;
    let world = World::enter(mesh, &named).await?;
    let [coord] = *world.coords() else {
        println!("no launcher invited this process: it is alone and times nothing");
        return Ok(());
    };
    let slice = coord.index(MeshAxis::Slice);
    if let Ok(cpus) = clumsy_runtime::topology::CpuSet::of_current_thread() {
        println!("slice {slice}: allowed CPUs {cpus}; keep a local TCP pair in one cache domain for comparisons");
    }
    world.start().await?;
    let sizes = world.setting("sizes").unwrap_or(SIZES).split(':');
    let sizes = sizes.map(|size| number(size, "sizes")).collect::<Result<Vec<_>>>()?;
    let budget = world.setting("budget");
    let budget = budget.map_or(Ok(BUDGET), |budget| number(budget, "budget"))?;
    let other = mesh.coords().find(|other| *other != coord);
    let other = other.context("the mesh has one slice")?;
    let (sender, receiver) = if slice == 0 { (coord, other) } else { (other, coord) };
    let exchange = world.exchange();
    for (index, bytes) in sizes.iter().copied().enumerate() {
        ensure!(bytes > 0 && bytes % 4 == 0, "{bytes} bytes are no F32 tensor");
        let (rounds, elements) = (rounds(budget, bytes), (bytes / 4) as usize);
        let key = |round| ExchangeKey::new(round, index as u32, sender, receiver);
        // Every element of a size says which size it is of, and whether its tensor is the last.
        let (marked, closing) = (index as f32 + 1., index as f32 + 1.5);
        if slice == 0 {
            let block = creation::full(marked, &[elements], &device).await?;
            let last = creation::full(closing, &[elements], &device).await?;
            for round in 0..rounds {
                let sent = if round + 1 == rounds { &last } else { &block };
                exchange.send(key(round), sent).await?;
            }
            continue;
        }
        let landing = Landing {
            dtype: DType::F32,
            dims: &[elements],
            device: &device,
        };
        let mut took = Vec::with_capacity(rounds as usize);
        let mut last = None;
        for round in 0..rounds {
            let began = Instant::now();
            let landed = exchange.receive(key(round), landing).await?;
            took.push(began.elapsed());
            last = Some(landed);
        }
        let last = last.context("a size is timed over no transfer")?;
        let last = last.to_device(&Device::Cpu).await?;
        let whole = last.as_slice::<f32>()?.iter().all(|value| *value == closing);
        ensure!(
            whole,
            "a tensor of {bytes} bytes is not the last one the first slice sends"
        );
        took.sort_unstable();
        let (least, median) = (took[0], took[took.len() / 2]);
        let rate = bytes as f64 / median.as_secs_f64() / (1u64 << 30) as f64;
        println!(
            "slice {slice}: {rounds} tensors of {bytes} bytes: {:.1} us at least, {:.1} us at the median, {rate:.2} GiB/s",
            micros(least),
            micros(median),
        );
    }
    world.finish().await?;
    let (crossed, landed) = (world.card_bytes(), world.block_bytes());
    println!(
        "slice {slice}: {crossed} bytes crossed from card to card at this end, {landed} of them received in the tensor they are"
    );
    Ok(())
}

fn main() -> ExitCode {
    // A refusal leaves with a status of its own, so a launcher does not start the gang again.
    clumsy_tensor::block_on(async { leave(program().await) })
}
