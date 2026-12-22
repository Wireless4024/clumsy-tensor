//! LLVM SDK mechanics; each backend keeps its own compatibility and linking policy.
mod command;
pub use crate::image_build::{
    compile_targets,
    worker_limit,
};
use anyhow::{
    Context,
    Result,
};
pub(crate) use command::publish;
pub use command::{
    capture,
    tool,
};
use std::{
    ffi::OsStr,
    fs,
    path::{
        Path,
        PathBuf,
    },
    process::Command,
};

/// [`publish`] unless the file already holds `bytes`: an unchanged output
/// keeps its timestamp, so nothing that watches it runs again.
#[cfg(any(feature = "spirv", feature = "archive"))]
pub(crate) fn publish_changed(path: &Path, bytes: &[u8]) -> Result<()> {
    if fs::read(path).is_ok_and(|current| current == bytes) {
        return Ok(());
    }
    publish(path, bytes)
}

/// Leading major of rustc's `LLVM version: 23.1.3` or llvm-config's `23.1.2`.
pub(crate) fn llvm_major(text: &str, prefix: &str) -> Option<u32> {
    let line = text.lines().find_map(|line| line.trim().strip_prefix(prefix))?;
    let digits: String = line.trim_start().chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

pub(crate) fn llvm_config(executable: &OsStr, directory: &Path, args: &[&str], label: &str) -> Result<String> {
    let output = capture(Command::new(executable).args(args), directory, label)?;
    Ok(clumsy_simd::utf8::from_utf8_owned(output.stdout)?.trim().to_owned())
}

pub(crate) fn llvm_flags(executable: &OsStr, directory: &Path, args: &[&str], label: &str) -> Result<Vec<String>> {
    let mut args = args.to_vec();
    args.push("--quote-paths");
    shlex::split(&llvm_config(executable, directory, &args, label)?).context("parse quoted llvm-config flags")
}

pub(crate) fn compile_plugin(
    directory: &Path,
    source_name: &str,
    source: &str,
    library_name: &str,
    configure: impl FnOnce(&mut Command, &Path),
) -> Result<PathBuf> {
    let source_path = directory.join(source_name);
    fs::write(&source_path, source)?;
    let plugin = directory.join(library_name);
    let mut cxx = Command::new(tool("CXX", "clang++"));
    configure(&mut cxx, &source_path);
    cxx.arg("-o").arg(&plugin);
    capture(&mut cxx, directory, "plugin-build")?;
    Ok(plugin)
}

/// Run `work` once per item on at most `jobs` threads and return the results
/// in item order. A panic in any item is raised again here.
pub(crate) fn pooled<T: Sync, R: Send>(jobs: usize, items: &[T], work: impl Fn(&T) -> R + Sync) -> Vec<R> {
    use std::sync::{
        Mutex,
        atomic::{
            AtomicUsize,
            Ordering,
        },
    };
    let next = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<R>>> = items.iter().map(|_| Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..jobs.clamp(1, items.len().max(1)))
            .map(|_| {
                scope.spawn(|| {
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let Some(item) = items.get(index) else { break };
                        *slots[index].lock().unwrap() = Some(work(item));
                    }
                })
            })
            .collect();
        for worker in workers {
            worker.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        }
    });
    slots
        .into_iter()
        .map(|slot| slot.into_inner().unwrap().expect("every item ran"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compiler_major_parsing_keeps_backend_compatibility_explicit() {
        assert_eq!(
            llvm_major("rustc nightly\nLLVM version: 23.1.3", "LLVM version:"),
            Some(23)
        );
        assert_eq!(llvm_major("23.1.2\n", ""), Some(23));
        assert_eq!(llvm_major("LLVM version: 24.0.0", "LLVM version:"), Some(24));
        assert_eq!(llvm_major("rustc nightly", "LLVM version:"), None);
        assert_eq!(llvm_major("unknown", ""), None);
    }

    #[test]
    fn the_pool_keeps_item_order_for_any_job_count() {
        let items: Vec<u32> = (0..37).collect();
        for jobs in [0, 1, 4, 64] {
            assert_eq!(
                pooled(jobs, &items, |item| item * 2),
                (0..37).map(|item| item * 2).collect::<Vec<_>>()
            );
        }
        assert!(pooled(8, &[] as &[u32], |item| *item).is_empty());
    }
}
