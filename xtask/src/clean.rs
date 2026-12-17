//! Clean standard Cargo build directories within this checkout, including
//! standalone/excluded crates, or prune their stale compilation units. Do not
//! follow symlinks or enter Git metadata.
use anyhow::{
    Context,
    Result,
};
use clap::Args;
use std::{
    fs,
    io,
    path::{
        Path,
        PathBuf,
    },
    time::{
        Duration,
        SystemTime,
    },
};

#[derive(Args, Debug)]
pub struct Options {
    /// List build directories without removing anything.
    #[arg(long)]
    dry_run: bool,
    /// Instead of whole build directories, remove compilation units under
    /// `target/<profile>/build/<package>/<hash>` (and `<triple>/<profile>/build`
    /// for device targets) whose fingerprint files were last written more than
    /// this many days ago. Cargo keeps one unit per feature set and target and
    /// never prunes them. A build run with `-Z mtime-on-use`, which this
    /// checkout's `.cargo/config.toml` enables, touches the fingerprint of each
    /// unit it reuses, so the age is the unit's last use; a build without that
    /// flag records only compilation, and a quiet dependency then looks as old
    /// as its last compile.
    #[arg(long, value_name = "DAYS")]
    stale_units: Option<u64>,
}

fn collect(directory: &Path, targets: &mut Vec<PathBuf>) -> Result<()> {
    let cargo = directory.join("Cargo.toml").is_file();
    let entries = match fs::read_dir(directory) {
        Ok(entries) => entries,
        // Another user's directory, such as a container's data root, holds no
        // build output this user can remove.
        Err(error) if error.kind() == io::ErrorKind::PermissionDenied => {
            eprintln!("Skipping {}: {error}", directory.display());
            return Ok(());
        }
        Err(error) => return Err(error).with_context(|| format!("read {}", directory.display())),
    };
    for entry in entries {
        let entry = entry?;
        if !entry.file_type()?.is_dir() || entry.file_name() == ".git" {
            continue;
        }
        let path = entry.path();
        if entry.file_name() == "target" {
            if cargo {
                targets.push(path);
            }
            // Removing an outer build directory already removes nested builds.
            // Unrecognized target directories are not Cargo cleanup candidates.
            continue;
        }
        collect(&path, targets)?;
    }
    Ok(())
}

/// Compilation units under every discovered target directory whose fingerprint
/// files were all last written before `cutoff`. Units without fingerprint files
/// are kept: their age is unknown, and Cargo would rebuild them anyway.
fn stale_units(targets: &[PathBuf], cutoff: SystemTime) -> Result<Vec<PathBuf>> {
    let mut units = Vec::new();
    for target in targets {
        for build in build_dirs(target)? {
            for package in read_dirs(&build)? {
                for unit in read_dirs(&package)? {
                    let name = unit.file_name().and_then(|n| n.to_str()).unwrap_or_default();
                    if name.len() != 16 || !name.bytes().all(|b| b.is_ascii_hexdigit()) {
                        continue;
                    }
                    if newest_fingerprint(&unit.join("fingerprint"))?.is_some_and(|newest| newest < cutoff) {
                        units.push(unit);
                    }
                }
            }
        }
    }
    units.sort();
    Ok(units)
}

/// `<profile>/build` directories directly under a target directory, plus those
/// one level deeper under a cross-compilation target triple. A symlinked `build`
/// is not a Cargo output of this checkout and is skipped.
fn build_dirs(target: &Path) -> Result<Vec<PathBuf>> {
    let mut builds = Vec::new();
    for profile in read_dirs(target)? {
        let build = profile.join("build");
        if is_real_dir(&build) {
            builds.push(build);
            continue;
        }
        for nested in read_dirs(&profile)? {
            let build = nested.join("build");
            if is_real_dir(&build) {
                builds.push(build);
            }
        }
    }
    Ok(builds)
}

/// Whether `path` is a directory itself, not a symlink to one.
fn is_real_dir(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|metadata| metadata.is_dir())
}

/// Latest modification time among the files in a unit's fingerprint directory,
/// or `None` when it has none.
fn newest_fingerprint(directory: &Path) -> Result<Option<SystemTime>> {
    let Ok(entries) = fs::read_dir(directory) else {
        return Ok(None);
    };
    let mut newest: Option<SystemTime> = None;
    for entry in entries {
        let entry = entry?;
        if entry.file_type()?.is_file() {
            let modified = entry.metadata()?.modified()?;
            newest = Some(newest.map_or(modified, |n| n.max(modified)));
        }
    }
    Ok(newest)
}

/// Immediate subdirectories, without following symlinks.
fn read_dirs(directory: &Path) -> Result<Vec<PathBuf>> {
    let mut directories = Vec::new();
    for entry in fs::read_dir(directory).with_context(|| format!("read {}", directory.display()))? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            directories.push(entry.path());
        }
    }
    Ok(directories)
}

/// Remove complete target directories, including generated kernels and saved
/// benchmark/test evidence, or with `--stale-units` only compilation units whose
/// fingerprints are older than that many days. Call only when no builds or runs
/// need these files.
/// Custom target paths and other checkouts are intentionally outside this scope.
pub fn run(root: &Path, options: Options) -> Result<()> {
    let mut targets = Vec::new();
    // Finish discovery before deleting anything, so traversal errors are harmless.
    collect(root, &mut targets)?;
    targets.sort();
    if let Some(days) = options.stale_units {
        let age = days.checked_mul(24 * 60 * 60).map(Duration::from_secs);
        let cutoff = age
            .and_then(|age| SystemTime::now().checked_sub(age))
            .with_context(|| format!("--stale-units {days}: too many days to express as a time"))?;
        let units = stale_units(&targets, cutoff)?;
        let action = if options.dry_run { "Would remove" } else { "Removing" };
        for unit in &units {
            println!("{action} {}", unit.display());
            if !options.dry_run {
                fs::remove_dir_all(unit).with_context(|| format!("remove {}", unit.display()))?;
            }
        }
        println!(
            "{} compilation units unused for {days} days {}",
            units.len(),
            if options.dry_run { "would be removed" } else { "removed" }
        );
        return Ok(());
    }
    let action = if options.dry_run { "Would remove" } else { "Removing" };
    for path in &targets {
        println!("{action} {}", path.display());
        if !options.dry_run {
            fs::remove_dir_all(path).with_context(|| format!("remove {}", path.display()))?;
        }
    }
    println!(
        "{} Cargo target directories {}",
        targets.len(),
        if options.dry_run { "would be removed" } else { "removed" }
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use std::time::{
        SystemTime,
        UNIX_EPOCH,
    };

    struct Fixture(PathBuf);
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// A directory its owner cannot list, made listable again on drop so the
    /// fixture around it can be removed.
    #[cfg(unix)]
    struct Unreadable(PathBuf);
    #[cfg(unix)]
    impl Unreadable {
        fn create(path: PathBuf) -> Self {
            use std::os::unix::fs::PermissionsExt;
            fs::create_dir(&path).unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(0o000)).unwrap();
            Self(path)
        }
    }
    #[cfg(unix)]
    impl Drop for Unreadable {
        fn drop(&mut self) {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&self.0, fs::Permissions::from_mode(0o700));
        }
    }

    #[test]
    fn stale_units_are_selected_by_their_newest_fingerprint_write() {
        let parent = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join("target");
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let path = parent.join(format!("xtask-stale-test-{}-{stamp}", std::process::id()));
        fs::create_dir_all(&parent).unwrap();
        fs::create_dir(&path).unwrap();
        let fixture = Fixture(path);
        let root = fixture.0.join("repo");
        fn fs_write(path: PathBuf) {
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, "fixture").unwrap();
        }
        let old = root.join("target/debug/build/alpha/0123456789abcdef");
        let fresh = root.join("target/debug/build/alpha/fedcba9876543210");
        // Compiled long ago, reused by a recent build (`-Z mtime-on-use` touches the hash file).
        let used = root.join("target/debug/build/alpha/1111222233334444");
        let device = root.join("target/nvptx64-nvidia-cuda/release/build/beta/0011223344556677");
        let unstamped = root.join("target/debug/build/alpha/00000000deadbeef");
        let not_a_unit = root.join("target/debug/build/alpha/out");
        for unit in [&old, &fresh, &used, &device] {
            fs_write(unit.join("fingerprint/invoked.timestamp"));
            fs_write(unit.join("out/artifact"));
        }
        fs_write(unstamped.join("out/artifact"));
        fs_write(not_a_unit.join("artifact"));
        fs_write(root.join("Cargo.toml"));
        let week_ago = SystemTime::now() - std::time::Duration::from_secs(7 * 24 * 60 * 60);
        for unit in [&old, &used, &device] {
            fs::File::options()
                .write(true)
                .open(unit.join("fingerprint/invoked.timestamp"))
                .unwrap()
                .set_modified(week_ago)
                .unwrap();
        }
        fs_write(used.join("fingerprint/lib-alpha"));
        // Units behind a symlinked build directory, at either level, are not this checkout's.
        let outside = fixture.0.join("outside/build/gamma/89abcdef01234567");
        fs_write(outside.join("fingerprint/invoked.timestamp"));
        fs::File::options()
            .write(true)
            .open(outside.join("fingerprint/invoked.timestamp"))
            .unwrap()
            .set_modified(week_ago)
            .unwrap();
        #[cfg(unix)]
        for link in ["target/linked-profile", "target/some-triple/linked-profile"] {
            fs::create_dir_all(root.join(link)).unwrap();
            std::os::unix::fs::symlink(fixture.0.join("outside/build"), root.join(link).join("build")).unwrap();
        }
        let cutoff = SystemTime::now() - std::time::Duration::from_secs(3 * 24 * 60 * 60);
        let targets = vec![root.join("target")];
        let mut expected = vec![old.clone(), device.clone()];
        expected.sort();
        assert_eq!(stale_units(&targets, cutoff).unwrap(), expected);
        let Some(crate::Task::Clean(options)) = crate::Cli::try_parse_from(["xtask", "clean", "--stale-units", "3"])
            .unwrap()
            .task
        else {
            panic!("expected clean");
        };
        run(&root, options).unwrap();
        assert!(!old.exists() && !device.exists());
        assert!(fresh.exists() && used.exists() && unstamped.exists() && not_a_unit.exists() && outside.exists());
        assert!(root.join("target/debug/build").is_dir());
        assert!(root.join("target/nvptx64-nvidia-cuda/release/build/beta").is_dir());
    }
    #[test]
    fn clean_previews_then_removes_only_checkout_cargo_targets() {
        let parent = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join("target");
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let path = parent.join(format!("xtask-clean-test-{}-{stamp}", std::process::id()));
        fs::create_dir_all(&parent).unwrap();
        fs::create_dir(&path).unwrap();
        let fixture = Fixture(path);
        let root = fixture.0.join("repo");
        let removed = ["target", "tools/example/target", "vendor/excluded/target"];
        for file in [
            "Cargo.toml",
            "target/generated/Cargo.toml",
            "target/generated/target/artifact",
            "tools/example/Cargo.toml",
            "tools/example/target/artifact",
            "tools/example/src/lib.rs",
            "vendor/excluded/Cargo.toml",
            "vendor/excluded/target/artifact",
            "ordinary/target/keep",
            ".git/Cargo.toml",
            ".git/target/keep",
        ] {
            let path = root.join(file);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, "fixture").unwrap();
        }
        let outside = fixture.0.join("outside");
        fs::create_dir_all(outside.join("target")).unwrap();
        fs::write(outside.join("Cargo.toml"), "fixture").unwrap();
        fs::write(outside.join("target/keep"), "fixture").unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&outside, root.join("linked-repo")).unwrap();
            fs::create_dir(root.join("linked-target")).unwrap();
            fs::write(root.join("linked-target/Cargo.toml"), "fixture").unwrap();
            std::os::unix::fs::symlink(outside.join("target"), root.join("linked-target/target")).unwrap();
        }
        #[cfg(unix)]
        let _unreadable = Unreadable::create(root.join("unreadable"));
        #[cfg(unix)]
        if fs::read_dir(root.join("unreadable")).is_ok() {
            eprintln!("this user lists a mode-000 directory, so the unreadable-directory case is not exercised");
        }
        for dry_run in [true, false] {
            let args = if dry_run {
                vec!["xtask", "clean", "--dry-run"]
            } else {
                vec!["xtask", "clean"]
            };
            let Some(crate::Task::Clean(options)) = crate::Cli::try_parse_from(args).unwrap().task else {
                panic!("clean command");
            };
            run(&root, options).unwrap();
            for directory in removed {
                assert_eq!(root.join(directory).exists(), dry_run, "{directory}");
            }
            for file in [
                "Cargo.toml",
                "tools/example/Cargo.toml",
                "tools/example/src/lib.rs",
                "vendor/excluded/Cargo.toml",
                "ordinary/target/keep",
                ".git/target/keep",
            ] {
                assert_eq!(fs::read_to_string(root.join(file)).unwrap(), "fixture");
            }
            assert_eq!(fs::read_to_string(outside.join("target/keep")).unwrap(), "fixture");
            #[cfg(unix)]
            {
                assert!(root.join("unreadable").is_dir());
                assert!(root.join("linked-repo").is_symlink());
                assert!(root.join("linked-target/target").is_symlink());
            }
        }
        run(
            &root,
            Options {
                dry_run: false,
                stale_units: None,
            },
        )
        .unwrap();
    }
}
