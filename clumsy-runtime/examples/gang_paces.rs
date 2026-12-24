//! A member of a gang that moves bytes for a while: round after round, every member sends each
//! of its peers a block and receives one. It runs long enough for a fault to find it.
//! As a gang, once it and `clumsy-gang` are built:
//! target/debug/clumsy-gang --slots 2 --setting rounds=50 --setting pause-ms=100 -- target/debug/examples/gang_paces
use clumsy_runtime::{
    gang::{
        Bootstrap,
        EXIT_REFUSED,
        Entries,
        HostLanding,
        arrive,
        join,
        leaving,
        refusal,
    },
    time::sleep,
};
use futures_util::future::{
    try_join,
    try_join_all,
};
use std::{
    io,
    process::ExitCode,
    time::Duration,
};

/// The bytes of one block.
const BLOCK: usize = 1024;

/// A number the launcher hands every member as the setting `name`.
fn setting(bootstrap: &Bootstrap, name: &str, default: u64) -> io::Result<u64> {
    let Some(value) = bootstrap.job.get(name) else {
        return Ok(default);
    };
    value
        .parse()
        .map_err(|_| io::Error::other(format!("the setting {name}={value} is no number")))
}

async fn member(bootstrap: &Bootstrap) -> io::Result<()> {
    let rounds = setting(bootstrap, "rounds", 50)?;
    let pause = Duration::from_millis(setting(bootstrap, "pause-ms", 100)?);
    let attempt = join(bootstrap, &Entries::default(), None).await?;
    let slot = attempt.slot();
    let peers = || (0..attempt.gang().slots).filter(move |peer| *peer != slot);
    for peer in peers() {
        attempt.route(peer)?.agree("rounds", &rounds.to_be_bytes()).await?;
    }
    attempt.start().await?;
    println!("slot {slot} is process {} and runs {rounds} rounds", std::process::id());
    let block = vec![slot as u8; BLOCK];
    for round in 0..rounds {
        let label = round.to_be_bytes();
        let told = try_join_all(peers().map(|peer| {
            let (attempt, block, label) = (&attempt, &block, &label);
            async move { attempt.route(peer)?.send(label, block).await }
        }));
        let heard = async {
            for peer in peers() {
                let mut landing = HostLanding::new(BLOCK);
                attempt.route(peer)?.receive(&label, BLOCK, &mut landing).await?;
                if landing.into_bytes() != vec![peer as u8; BLOCK] {
                    return Err(io::Error::other(format!(
                        "slot {peer} sent a block that is not its own"
                    )));
                }
            }
            Ok(())
        };
        try_join(told, heard).await?;
        sleep(pause).await;
    }
    attempt.finish().await?;
    println!("slot {slot} finished {rounds} rounds");
    Ok(())
}

fn main() -> ExitCode {
    let bootstrap = match arrive() {
        Ok(Some(bootstrap)) => bootstrap,
        Ok(None) => {
            println!("no launcher invited this process: it is alone and moves nothing");
            return ExitCode::SUCCESS;
        }
        Err(error) => {
            eprintln!("no member: {error}");
            return ExitCode::from(if refusal(&error).is_some() { EXIT_REFUSED } else { 1 });
        }
    };
    #[cfg(feature = "fastrace")]
    if let Err(error) = clumsy_runtime::gang::report_spans_from_env() {
        // A member that cannot report its spans still runs.
        eprintln!("slot {}: its spans are not reported: {error}", bootstrap.slot);
    }
    let Err(error) = clumsy_runtime::run(member(&bootstrap)) else {
        #[cfg(feature = "fastrace")]
        clumsy_runtime::gang::flush_spans();
        return ExitCode::SUCCESS;
    };
    eprintln!("slot {}: {error}", bootstrap.slot);
    // The launcher hears how this member leaves from the member, wherever it runs.
    let refused = refusal(&error).is_some();
    leaving(refused, &error.to_string());
    // The launcher has heard why before this process waits for its spans to be written.
    #[cfg(feature = "fastrace")]
    clumsy_runtime::gang::flush_spans();
    ExitCode::from(if refused { EXIT_REFUSED } else { 1 })
}
