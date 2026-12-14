//! Prepare native scheduler executables before any concurrent device linking.
use crate::toolchain::capture;
use anyhow::{
    Context,
    Result,
};
use std::{
    ffi::OsStr,
    fs,
    path::{
        Path,
        PathBuf,
    },
    process::Command,
    time::SystemTime,
};

fn fresh(path: &Path, source_time: SystemTime) -> bool {
    fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .is_ok_and(|modified| modified >= source_time)
}

/// Used by the sourced CUDA setup; ordinary wrapper preparation needs no SDK.
pub fn prepare_plugin(root: &Path, rustc: &OsStr) -> Result<PathBuf> {
    let root = if root.is_absolute() {
        root.to_owned()
    } else {
        std::env::current_dir()?.join(root)
    };
    let directory = root.join("target/nvptx-linker");
    fs::create_dir_all(&directory)?;
    let version = capture(
        Command::new(rustc).current_dir(&root).arg("-vV"),
        &directory,
        "plugin-rustc",
    )?;
    let version = clumsy_simd::utf8::from_utf8_owned(version.stdout)?;
    crate::native::prepare_plugin(&directory, &version, Command::new(rustc).current_dir(&root))
}

pub fn prepare(root: &Path, rustc: &OsStr) -> Result<PathBuf> {
    prepare_source(root, rustc, include_str!("nvptx_linker/driver.rs"))
}
fn prepare_source(root: &Path, rustc: &OsStr, packaged: &str) -> Result<PathBuf> {
    let root = if root.is_absolute() {
        root.to_owned()
    } else {
        std::env::current_dir()?.join(root)
    };
    let directory = root.join("target/nvptx-linker");
    let shims = directory.join("nvptx-scheduler");
    fs::create_dir_all(&shims)?;
    let lock = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(directory.join("prepare.lock"))?;
    lock.lock().context("lock native NVPTX wrapper preparation")?;
    let source = directory.join("nvptx-linker.rs");
    if fs::read_to_string(&source).ok().as_deref() != Some(packaged) {
        fs::write(&source, packaged)?;
    }
    let source_time = fs::metadata(&source)?.modified()?;
    let suffix = std::env::consts::EXE_SUFFIX;
    let linker = directory.join(format!("nvptx-linker{suffix}"));
    let shim = shims.join(format!("llc{suffix}"));
    let opt = shims.join(format!("opt{suffix}"));
    let host = format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS);
    let stamp = directory.join("host.txt");
    if fs::read_to_string(&stamp).ok().as_deref() == Some(host.as_str())
        && fresh(&linker, source_time)
        && fresh(&shim, source_time)
        && fresh(&opt, source_time)
    {
        return Ok(linker);
    }

    let staged = directory.join(format!("nvptx-linker-{}.tmp{suffix}", std::process::id()));
    let staged_shim = shims.join(format!("llc-{}.tmp{suffix}", std::process::id()));
    let staged_opt = shims.join(format!("opt-{}.tmp{suffix}", std::process::id()));
    let result = (|| {
        capture(
            Command::new(rustc)
                .current_dir(&root)
                .args([
                    "--edition=2024",
                    "--crate-name=clumsy_nvptx_linker",
                    "-Copt-level=2",
                    "-Cstrip=debuginfo",
                ])
                .arg(&source)
                .arg("-o")
                .arg(&staged),
            &directory,
            "rustc",
        )?;
        // Copy and rename executables; publishing byte buffers loses execute bits.
        fs::copy(&staged, &staged_shim)?;
        fs::copy(&staged, &staged_opt)?;
        fs::rename(&staged, &linker)
            .context("publish native NVPTX linker (an older executable may still be in use)")?;
        fs::rename(&staged_shim, &shim).context("publish native llc shim (an older executable may still be in use)")?;
        fs::rename(&staged_opt, &opt).context("publish native opt shim (an older executable may still be in use)")?;
        fs::write(&stamp, host)?;
        Ok(linker)
    })();
    if result.is_err() {
        let _ = fs::remove_file(staged);
        let _ = fs::remove_file(staged_shim);
        let _ = fs::remove_file(staged_opt);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrent_preparation_reuses_the_tools_and_repairs_missing_shims() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join(format!("native linker preparation {}", std::process::id()));
        let rustc = crate::toolchain::tool("RUSTC", "rustc");
        let prepare = |root: &Path, rustc: &OsStr| prepare_source(root, rustc, "fn main() {}\n");
        let (first, second) = std::thread::scope(|scope| {
            let first = scope.spawn(|| prepare(&root, &rustc).unwrap());
            let second = scope.spawn(|| prepare(&root, &rustc).unwrap());
            (first.join().unwrap(), second.join().unwrap())
        });
        assert_eq!(first, second);
        let modified = fs::metadata(&first).unwrap().modified().unwrap();
        assert_eq!(prepare(&root, &rustc).unwrap(), first);
        assert_eq!(fs::metadata(&first).unwrap().modified().unwrap(), modified);
        let shim = first
            .parent()
            .unwrap()
            .join("nvptx-scheduler")
            .join(format!("llc{}", std::env::consts::EXE_SUFFIX));
        fs::remove_file(&shim).unwrap();
        prepare(&root, &rustc).unwrap();
        assert!(shim.is_file());
        assert!(Command::new(&first).status().unwrap().success());
        assert!(Command::new(&shim).status().unwrap().success());
        let opt = shim.with_file_name(format!("opt{}", std::env::consts::EXE_SUFFIX));
        fs::remove_file(&opt).unwrap();
        prepare(&root, &rustc).unwrap();
        assert!(Command::new(&opt).status().unwrap().success());
        fs::remove_dir_all(root).unwrap();
    }
}
