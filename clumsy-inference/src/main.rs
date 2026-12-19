//! Transformer generation and diagnostics over the existing model/device owners.
use anyhow::{
    Context,
    Result,
    ensure,
};
use clap::{
    Args,
    CommandFactory,
    FromArgMatches,
    Parser,
    Subcommand,
};
use clumsy_nn::{
    LoadMode,
    VarStore,
};
use clumsy_tensor::{
    DType,
    Device,
    DeviceSelector,
    Tensor,
    TensorMut,
    TuningLevel,
    do_tuning,
};
use std::{
    fs,
    future::Future,
    panic::{
        AssertUnwindSafe,
        catch_unwind,
        resume_unwind,
    },
    path::{
        Path,
        PathBuf,
    },
};
#[cfg(any(feature = "audio-io", test))]
mod audio_input;
mod export;
mod observability;
mod server;
mod synthesize;
mod transcribe;

#[derive(Parser)]
// The build script appends the source revision to the package version.
#[command(
    version = env!("CLUMSY_INFERENCE_VERSION"),
    about = "Clumsy transformer inference and device/weight diagnostics"
)]
struct Cli {
    #[command(flatten)]
    observability: observability::Options,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
// Parsed once at startup; boxing options would only add allocation and indirection.
#[allow(clippy::large_enum_variant)]
enum Command {
    /// List devices visible to the backends compiled into this executable.
    Devices,
    /// Check transfers and Safetensors weight save/load, without model inference.
    SelfTest(SelfTest),
    /// Serve a supported transformer through a local, single-thread Responses HTTP endpoint.
    Serve(server::Serve),
    /// Package a supported model and its chat assets into one native file using CPU RAM.
    Export(export::Export),
    /// Transcribe one bounded WAV/WebM recording with Whisper or Qwen3-ASR.
    Transcribe(transcribe::Options),
    /// Synthesize bounded CustomVoice speech into a native mono 24-kHz F32 WAV.
    Synthesize(synthesize::Options),
}

#[derive(Args)]
struct SelfTest {
    /// Select a device, e.g. cpu or cuda(0); repeat to select several. Default: all discovered devices.
    #[arg(long)]
    device: Vec<DeviceSelector>,
    /// New directory for the synthetic checkpoint and per-device round trips. Must not already exist.
    #[arg(long)]
    output: PathBuf,
}

const WEIGHTS: [(&str, &[usize], &[f32]); 2] =
    [("weight", &[2, 2], &[1., -2., 3.5, 4.]), ("bias", &[2], &[0.25, -0.5])];

fn main() -> std::process::ExitCode {
    let matches = Cli::command().get_matches();
    let cli = Cli::from_arg_matches(&matches).unwrap_or_else(|error| error.exit());
    let _observability = match observability::init(&cli.observability) {
        Ok(guard) => guard,
        Err(error) => {
            eprintln!("Error: {error:#}");
            return std::process::ExitCode::FAILURE;
        }
    };
    // Runtime teardown drops pending task spans before this guard flushes them.
    match run(cli.command, matches) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            #[cfg(feature = "logforth")]
            log::error!("command_failed error={error:#}");
            #[cfg(not(feature = "logforth"))]
            eprintln!("Error: {error:#}");
            std::process::ExitCode::FAILURE
        }
    }
}
fn run(command: Command, matches: clap::ArgMatches) -> Result<()> {
    // The executor also polls spawned workers. Serving permits measurement only
    // in explicit preparation scopes, irrespective of the command-line process's
    // general kernel effort setting.
    let effort = if matches!(&command, Command::Serve(_)) {
        Some(TuningLevel::Heuristic)
    } else {
        TuningLevel::from_env()?
    };
    run_inference(effort, async_main(command, matches))
}

fn run_inference<T>(effort: Option<TuningLevel>, future: impl Future<Output = Result<T>>) -> Result<T> {
    let level = effort.unwrap_or(TuningLevel::Heuristic);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("create inference Tokio runtime")?;
    let result = catch_unwind(AssertUnwindSafe(|| {
        // Scope the nested executor, not just its root future: it also polls
        // the separately spawned model workers on this thread.
        runtime.block_on(do_tuning(level, || clumsy_runtime::nested(future)))
    }));
    // A cancelled Hub cache-lock job may still be blocked inside spawn_blocking.
    // Clumsy's accepted I/O has drained before this outer runtime is shut down.
    runtime.shutdown_background();
    result.unwrap_or_else(|panic| resume_unwind(panic))
}

async fn async_main(command: Command, matches: clap::ArgMatches) -> Result<()> {
    let name = match &command {
        Command::Devices => "devices",
        Command::SelfTest(_) => "self-test",
        Command::Serve(_) => "serve",
        Command::Export(_) => "export",
        Command::Transcribe(_) => "transcribe",
        Command::Synthesize(_) => "synthesize",
    };
    log::info!(
        "command_started command={name} version={} revision={}",
        env!("CARGO_PKG_VERSION"),
        env!("CLUMSY_INFERENCE_REVISION")
    );
    if let Command::Serve(options) = command {
        return server::run(options, matches.subcommand_matches("serve").expect("serve arguments")).await;
    }
    if let Command::Export(options) = command {
        return observability::trace("inference.export", export::run(options)).await;
    }
    if let Command::Transcribe(options) = command {
        return observability::trace("inference.transcribe", transcribe::run(options)).await;
    }
    if let Command::Synthesize(options) = command {
        return observability::trace("inference.synthesize", synthesize::run(options)).await;
    }
    let cuda = DeviceSelector::Cuda(0).is_compiled();
    let hip = DeviceSelector::Hip(0).is_compiled();
    let backends = [("cpu", true), ("cuda", cuda), ("hip", hip)];
    println!(
        "Compiled backends: {}",
        backends
            .into_iter()
            .filter_map(|(name, enabled)| enabled.then_some(name))
            .collect::<Vec<_>>()
            .join(", ")
    );
    match command {
        Command::Devices => {
            print!("{}", Device::list());
            Ok(())
        }
        Command::SelfTest(options) => {
            let (devices, unavailable) = if options.device.is_empty() {
                ensure!(
                    !(cuda || hip) || std::env::var_os("CLUMSY_DEVICE_LOCK").is_none_or(|mode| mode == "off"),
                    "pass --device when using CLUMSY_DEVICE_LOCK: automatic discovery would initialize GPU drivers before admission"
                );
                let listing = Device::list();
                print!("{listing}");
                (
                    listing.devices.into_iter().map(|info| info.selector).collect(),
                    listing.unavailable.len().to_string(),
                )
            } else {
                (options.device, "not_probed".to_owned())
            };
            observability::trace("inference.self_test", self_test(&devices, &options.output)).await?;
            println!(
                "SELF_TEST_PASS checked_devices={} unavailable_backends={} output={}",
                devices.len(),
                unavailable,
                options.output.display()
            );
            Ok(())
        }
        Command::Serve(_) | Command::Export(_) | Command::Transcribe(_) | Command::Synthesize(_) => {
            unreachable!("model commands are handled before device listing")
        }
    }
}

async fn self_test(devices: &[DeviceSelector], output: &Path) -> Result<()> {
    log::debug!(
        "checkpoint_self_test devices={} output={}",
        devices.len(),
        output.display()
    );
    ensure!(!devices.is_empty(), "no devices selected");
    if let Some(parent) = output.parent().filter(|path| !path.as_os_str().is_empty()) {
        fs::create_dir_all(parent).context("create checkpoint parent directory")?;
    }
    fs::create_dir(output).with_context(|| {
        format!(
            "create {}; choose a new output directory to avoid overwriting weights",
            output.display()
        )
    })?;
    let source = VarStore::new();
    for (name, shape, values) in WEIGHTS {
        source.insert_parameter(name, TensorMut::from_slice(values, shape)?)?;
    }
    source.alias("tied_weight", "weight")?;
    let checkpoint = output.join("source.safetensors");
    source.save(&checkpoint).await.context("save source weights")?;
    let mut failed = Vec::new();
    for &selector in devices {
        match check_device(selector, &source, &checkpoint, output).await {
            Ok(path) => println!(
                "PASS {selector}: transfer, weight save/load, values and alias; {}",
                path.display()
            ),
            Err(error) => {
                let error = format!("{selector}: {error:#}");
                log::warn!("checkpoint_self_test_failed device_error={error}");
                failed.push(error);
            }
        }
    }
    ensure!(
        failed.is_empty(),
        "{} device check(s) failed:\n{}",
        failed.len(),
        failed.join("\n")
    );
    log::info!("checkpoint_self_test_completed devices={}", devices.len());
    Ok(())
}

async fn check_device(
    selector: DeviceSelector,
    source: &VarStore,
    checkpoint: &Path,
    output: &Path,
) -> Result<PathBuf> {
    let device = selector.open().context("open device")?;
    for (name, shape, values) in WEIGHTS {
        let transferred = source
            .get(name)?
            .to_device(&device)
            .await
            .context("transfer CPU weights to device")?;
        check_tensor(&transferred, &device, shape, values).await?;
    }
    let loaded = VarStore::load(checkpoint, device.clone(), LoadMode::Inference)
        .await
        .context("load weights on device")?;
    check_store(&loaded, &device).await?;
    let filename = selector.to_string().replace('(', "-").replace(')', "");
    let saved = output.join(format!("{filename}.safetensors"));
    loaded.save(&saved).await.context("save device weights")?;
    let reloaded = VarStore::load(&saved, device.clone(), LoadMode::Inference)
        .await
        .context("reload saved weights on device")?;
    check_store(&reloaded, &device).await?;
    device.synchronize().await?;
    Ok(saved)
}

/// Waits for the device's accepted work, then releases this handle, so the
/// caller's next phase does not keep the execution owner alive.
#[cfg(any(feature = "audio-io", feature = "image-io"))]
async fn drain(device: Device) -> Result<()> {
    device.synchronize().await
}

async fn check_store(store: &VarStore, device: &Device) -> Result<()> {
    ensure!(store.len() == WEIGHTS.len(), "checkpoint changed the number of weights");
    for (name, shape, values) in WEIGHTS {
        check_tensor(&store.get(name)?, device, shape, values)
            .await
            .with_context(|| format!("verify {name}"))?;
    }
    ensure!(
        store.get("weight")?.shares_storage(&store.get("tied_weight")?),
        "checkpoint lost the tied-weight alias"
    );
    Ok(())
}

async fn check_tensor(tensor: &Tensor, device: &Device, shape: &[usize], values: &[f32]) -> Result<()> {
    ensure!(
        tensor.device().same_device(&device.as_ref()),
        "weight is on the wrong execution owner"
    );
    ensure!(
        tensor.dtype() == DType::F32 && tensor.layout().dims().eq(shape.iter().copied()),
        "weight dtype or shape changed"
    );
    let cpu = tensor
        .to_device(&Device::Cpu)
        .await
        .context("transfer weights back to CPU")?;
    ensure!(cpu.as_slice::<f32>()? == values, "weight values changed");
    Ok(())
}

#[cfg(test)]
mod tuning_policy_tests {
    use super::*;
    use clumsy_tensor::{
        TuningPolicy,
        tuning::{
            requested_policy,
            without_tuning,
        },
    };

    #[test]
    fn inference_executor_scopes_default_and_explicit_effort_in_workers() -> Result<()> {
        for effort in [
            None,
            Some(TuningLevel::Heuristic),
            Some(TuningLevel::Plans),
            Some(TuningLevel::Parameters),
        ] {
            let expected = TuningPolicy::Enabled(effort.unwrap_or(TuningLevel::Heuristic));
            run_inference(effort, async move {
                assert_eq!(requested_policy(), expected);
                clumsy_runtime::spawn(async move {
                    clumsy_runtime::yield_now().await;
                    assert_eq!(requested_policy(), expected);
                    without_tuning(|| async {
                        clumsy_runtime::yield_now().await;
                        assert_eq!(requested_policy(), TuningPolicy::Bypass);
                    })
                    .await;
                    assert_eq!(requested_policy(), expected);
                    do_tuning(TuningLevel::Parameters, || async {
                        clumsy_runtime::yield_now().await;
                        assert_eq!(requested_policy(), TuningPolicy::Enabled(TuningLevel::Parameters));
                    })
                    .await;
                    assert_eq!(requested_policy(), expected);
                    Ok::<_, anyhow::Error>(())
                })
                .await??;
                Ok(())
            })?;
        }
        Ok(())
    }
}
