//! Members of a gang that time their routes: slot 0 sends every other slot transfers of one
//! size after another, and each receiver prints how its route carries chunks and how fast
//! the transfers landed.
//! To time TCP instead of shared slots, build this example with `CLUMSY_CONFIG_SET=clumsy.gang.route=Staged`.
//! On Linux, choose two physical cores sharing one last-level
//! cache and memory node (here CPUs 2 and 3). The launcher and both members inherit this mask:
//! taskset -c 2,3 target/debug/clumsy-gang --slots 2 --setting sizes=4096:4194304 -- target/debug/examples/gang_rate
//!
//! The job-wide setting `sizes` names the lengths in bytes, with a colon between them, and `budget` the bytes that
//! cross for each. With `landing=kept` a receiver lands every transfer of a size in one buffer, which
//! times the route apart from what new memory for each transfer costs.
use clumsy_runtime::{
    IoBufMut as _,
    gang::{
        Bootstrap,
        Chunk,
        EXIT_REFUSED,
        Entries,
        HostLanding,
        Landing,
        Lane,
        arrive,
        join,
        leaving,
        refusal,
    },
};
use std::{
    io,
    process::ExitCode,
    time::Instant,
};

/// The sizes a gang times when the launcher names none, in bytes.
const SIZES: &str = "4096:65536:1048576:4194304:33554432:268435456";
/// The bytes that cross for each size when the launcher sets no `budget`.
const BUDGET: u64 = 1 << 30;

/// Lands every transfer over the last one, in memory that is there already.
struct Kept(Option<Vec<u8>>);

impl Landing for Kept {
    async fn land(&mut self, _: &Lane, offset: usize, chunk: Chunk<'_>) -> io::Result<()> {
        let gone = || io::Error::other("a chunk before this one did not land");
        let buffer = self.0.take().ok_or_else(gone)?;
        if offset + chunk.len() > buffer.len() {
            return Err(io::Error::other("a chunk is past the end of its transfer"));
        }
        let range = offset..offset + chunk.len();
        self.0 = Some(chunk.into(buffer.slice_mut(range)).await?.into_inner());
        Ok(())
    }
}

fn number(text: &str, name: &str) -> io::Result<u64> {
    text.parse()
        .map_err(|_| io::Error::other(format!("the setting {name} holds `{text}`, which is no number")))
}

/// How many transfers of `bytes` a size is timed over.
fn rounds(budget: u64, bytes: u64) -> u64 {
    (budget / bytes.max(1)).clamp(4, 4000)
}

async fn member(bootstrap: &Bootstrap) -> io::Result<()> {
    let sizes = bootstrap.job.get("sizes").unwrap_or(SIZES);
    let sizes: Vec<u64> = sizes
        .split(':')
        .map(|size| number(size, "sizes"))
        .collect::<io::Result<_>>()?;
    let budget = bootstrap
        .job
        .get("budget")
        .map_or(Ok(BUDGET), |budget| number(budget, "budget"))?;
    let kept = match bootstrap.job.get("landing").unwrap_or("fresh") {
        "fresh" => false,
        "kept" => true,
        other => return Err(io::Error::other(format!("the setting landing holds `{other}`"))),
    };
    let attempt = join(bootstrap, &Entries::default(), None).await?;
    let slot = attempt.slot();
    let peers = || (0..attempt.gang().slots).filter(move |peer| *peer != slot);
    if let Ok(cpus) = clumsy_runtime::topology::CpuSet::of_current_thread() {
        println!("slot {slot}: allowed CPUs {cpus}; keep a local TCP pair in one cache domain for comparisons");
    }
    attempt.start().await?;
    if slot != 0 {
        let route = attempt.route(0)?;
        match (route.staged(), route.fabric()) {
            (None, _) => println!("slot {slot}: chunks from slot 0 cross in memory both map"),
            (Some(why), None) => println!("slot {slot}: chunks from slot 0 cross as bytes in the session: {why}"),
            (Some(why), Some(fabric)) => println!(
                "slot {slot}: chunks from slot 0 cross as bytes over the fabric {}: {why}",
                fabric.provider
            ),
        }
    }
    for (index, bytes) in sizes.iter().copied().enumerate() {
        let (rounds, length) = (rounds(budget, bytes), bytes as usize);
        let label = |round: u64| [(index as u64).to_be_bytes(), round.to_be_bytes()].concat();
        if slot == 0 {
            let block = vec![index as u8; length];
            for peer in peers() {
                for round in 0..rounds {
                    attempt.route(peer)?.send(&label(round), &block).await?;
                }
            }
            continue;
        }
        let mut again = Kept(Some(vec![0; if kept { length } else { 0 }]));
        let began = Instant::now();
        for round in 0..rounds {
            let label = label(round);
            let last = if kept {
                attempt.route(0)?.receive(&label, length, &mut again).await?;
                again.0.as_ref().and_then(|landed| landed.last().copied())
            } else {
                let mut landing = HostLanding::new(length);
                attempt.route(0)?.receive(&label, length, &mut landing).await?;
                landing.into_bytes().last().copied()
            };
            if last != Some(index as u8) {
                return Err(io::Error::other("a block is not the one slot 0 sends"));
            }
        }
        let took = began.elapsed();
        let rate = (bytes * rounds) as f64 / took.as_secs_f64() / (1 << 20) as f64;
        let each = took.as_secs_f64() * 1e6 / rounds as f64;
        println!("slot {slot}: {rounds} transfers of {bytes} bytes: {rate:.1} MiB/s, {each:.1} us each");
    }
    attempt.finish().await
}

fn main() -> ExitCode {
    let bootstrap = match arrive() {
        Ok(Some(bootstrap)) => bootstrap,
        Ok(None) => {
            println!("no launcher invited this process: it is alone and times nothing");
            return ExitCode::SUCCESS;
        }
        Err(error) => {
            eprintln!("no member: {error}");
            return ExitCode::from(if refusal(&error).is_some() { EXIT_REFUSED } else { 1 });
        }
    };
    let Err(error) = clumsy_runtime::run(member(&bootstrap)) else {
        return ExitCode::SUCCESS;
    };
    eprintln!("slot {}: {error}", bootstrap.slot);
    let refused = refusal(&error).is_some();
    leaving(refused, &error.to_string());
    ExitCode::from(if refused { EXIT_REFUSED } else { 1 })
}
