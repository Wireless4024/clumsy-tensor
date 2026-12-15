//! Share a CPU budget across native targets, with one Cargo graph per target's families.
use anyhow::{
    Context,
    Result,
    ensure,
};
use std::process::Command;

/// Each stage can use the available CPUs or a smaller Cargo job limit.
pub(crate) fn worker_limit() -> Result<usize> {
    let cpus = std::thread::available_parallelism().map_or(1, usize::from);
    let Some(value) = std::env::var_os("CARGO_BUILD_JOBS") else {
        return Ok(cpus);
    };
    if value == "default" {
        return Ok(cpus);
    }
    let jobs = value
        .to_string_lossy()
        .parse::<isize>()
        .context("invalid CARGO_BUILD_JOBS")?;
    ensure!(jobs != 0, "CARGO_BUILD_JOBS must not be zero");
    Ok(if jobs < 0 {
        cpus.saturating_add_signed(jobs).max(1)
    } else {
        cpus.min(jobs as usize)
    })
}

/// Cargo counts its first job as implicit. Reserve that slot for the lifetime
/// of the target, including setup, and give its Cargo commands the same server
/// for additional jobs. Completion order must not change archive member order.
pub(crate) fn compile_targets<T: Sync, R: Send>(
    jobs: usize,
    targets: &[T],
    build: impl Fn(&T, &jobserver::Client) -> Result<R> + Sync,
) -> Result<Vec<R>> {
    let server = jobserver::Client::new(jobs).context("create native build jobserver")?;
    crate::toolchain::pooled(jobs, targets, |target| {
        let _slot = server.acquire().context("reserve native target job")?;
        build(target, &server)
    })
    .into_iter()
    .collect()
}

pub(crate) fn select_cuda(cargo: &mut Command, package: &str, features: &[String]) {
    cargo.arg("-p").arg(package);
    qualify(cargo, package, package, features);
}

pub(crate) fn select_hip(cargo: &mut Command, package: &str, features: &[String]) -> Result<()> {
    let family = package
        .strip_prefix("clumsy-kernels-")
        .context("expected a catalogue package")?;
    let image = format!("image-{family}");
    cargo.arg("--features").arg(&image);
    qualify(cargo, package, &image, features);
    Ok(())
}

/// Keep a family's selectors local, using the name by which Cargo selected it.
fn qualify(cargo: &mut Command, package: &str, selected: &str, features: &[String]) {
    for feature in features {
        cargo.arg("--features");
        match feature.split_once('/') {
            Some((owner, name)) if owner == package => cargo.arg(format!("{selected}/{name}")),
            Some(_) => cargo.arg(feature),
            None => cargo.arg(format!("{selected}/{feature}")),
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrent_targets_reserve_their_implicit_cargo_jobs() {
        let both = std::sync::Barrier::new(2);
        let results = compile_targets(2, &["first", "second"], |&target, server| {
            both.wait();
            let free = server.available();
            both.wait();
            Ok((target, free?))
        })
        .unwrap();
        assert_eq!(results, [("first", 0), ("second", 0)]);
    }

    #[test]
    fn one_build_selects_packages_and_scopes_their_features() {
        let mut cargo = Command::new("cargo");
        select_cuda(&mut cargo, "clumsy-kernels-unary", &[]);
        select_cuda(&mut cargo, "clumsy-kernels-nn", &["ggml".into(), "dep/feature".into()]);
        select_cuda(&mut cargo, "clumsy-kernels-optim", &[]);
        assert!(cargo.get_args().eq([
            "-p",
            "clumsy-kernels-unary",
            "-p",
            "clumsy-kernels-nn",
            "--features",
            "clumsy-kernels-nn/ggml",
            "--features",
            "dep/feature",
            "-p",
            "clumsy-kernels-optim",
        ]));
        let mut cargo = Command::new("cargo");
        select_hip(&mut cargo, "clumsy-kernels-unary", &[]).unwrap();
        select_hip(&mut cargo, "clumsy-kernels-nn", &["ggml".into()]).unwrap();
        assert!(cargo.get_args().eq([
            "--features",
            "image-unary",
            "--features",
            "image-nn",
            "--features",
            "image-nn/ggml",
        ]));
    }
}
