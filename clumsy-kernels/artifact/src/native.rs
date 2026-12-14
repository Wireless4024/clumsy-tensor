//! Shared LLVM-23 lowering used by native source builds.
#[cfg(windows)]
use crate::toolchain::capture;
use crate::toolchain::{
    compile_plugin,
    llvm_config,
    llvm_flags,
    llvm_major,
    tool,
};
use anyhow::{
    Context,
    Result,
    ensure,
};
#[cfg(windows)]
use std::ffi::OsStr;
use std::{
    fs,
    path::{
        Path,
        PathBuf,
    },
    process::Command,
};

pub(crate) const PLUGIN_LLVM_MAJOR: u32 = 23;
pub(crate) const READ_ONLY_INPUTS: &str = include_str!("native/noalias.h");

pub(crate) fn check_plugin_llvm(rustc: Option<u32>, host: Option<u32>) -> Result<()> {
    let rustc = rustc.context("Native LLVM plugin: rustc did not report its LLVM version")?;
    ensure!(
        rustc == PLUGIN_LLVM_MAJOR,
        "Native LLVM plugin: rustc uses LLVM {rustc} but the plugin ABI is written for LLVM {PLUGIN_LLVM_MAJOR}"
    );
    let host = host.context("Native LLVM plugin: no usable llvm-config (set LLVM_CONFIG)")?;
    ensure!(
        rustc == host,
        "Native LLVM plugin: host LLVM {host} differs from rustc's LLVM {rustc}"
    );
    Ok(())
}
#[cfg(windows)]
fn rustc_llvm_dll(directory: &Path, rustc_version: &str, rustc: &mut Command) -> Result<PathBuf> {
    let host = rustc_version
        .lines()
        .find_map(|line| line.strip_prefix("host:"))
        .map(str::trim)
        .context("Native LLVM plugin: rustc did not report its host")?;
    ensure!(
        host.ends_with("-windows-gnullvm"),
        "Native LLVM plugin: Windows requires a gnullvm Rust host with shared LLVM; selected {host}. Stock MSVC rustc does not export LLVM C++ symbols. Select --toolchain nightly-x86_64-pc-windows-gnullvm and its matching LLVM development tools"
    );
    let sysroot = capture(rustc.args(["--print", "sysroot"]), directory, "plugin-rustc-sysroot")?;
    let bin = PathBuf::from(clumsy_simd::utf8::from_utf8_owned(sysroot.stdout)?.trim()).join("bin");
    let libraries: Vec<_> = fs::read_dir(&bin)
        .with_context(|| format!("read Rust LLVM directory {}", bin.display()))?
        .collect::<std::io::Result<Vec<_>>>()?
        .into_iter()
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_file()
                && path.file_name().and_then(OsStr::to_str).is_some_and(|name| {
                    name.starts_with("libLLVM-") && name.contains("-rust-") && name.ends_with(".dll")
                })
        })
        .collect();
    ensure!(
        libraries.len() == 1,
        "Native LLVM plugin: expected one Rust LLVM DLL in {}, found {}",
        bin.display(),
        libraries.len()
    );
    Ok(libraries.into_iter().next().unwrap())
}
/// Prepare the native load-lowering plugin for the selected Rust compiler.
/// The LLVM SDK major must match rustc; this is a compiler dependency, not a
/// best-effort runtime optimization. No device is opened.
pub fn prepare_plugin(directory: &Path, rustc_version: &str, rustc: &mut Command) -> Result<PathBuf> {
    prepare(
        directory,
        rustc_version,
        rustc,
        &format!("{READ_ONLY_INPUTS}\n{}", include_str!("native/plugin.cpp")),
        "clumsy_native",
    )
}

pub(crate) fn prepare(
    directory: &Path,
    rustc_version: &str,
    _rustc: &mut Command,
    source: &str,
    name: &str,
) -> Result<PathBuf> {
    fs::create_dir_all(directory)?;
    let lock = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(directory.join("native-plugin.lock"))?;
    lock.lock().context("lock native plugin preparation")?;
    let sdk = tool("LLVM_CONFIG", "llvm-config-23");
    let host = llvm_config(&sdk, directory, &["--version"], "llvm-version")
        .ok()
        .and_then(|text| llvm_major(&text, ""));
    check_plugin_llvm(llvm_major(rustc_version, "LLVM version:"), host)?;
    #[cfg(windows)]
    let llvm_dll = Some(rustc_llvm_dll(directory, rustc_version, _rustc)?);
    #[cfg(not(windows))]
    let llvm_dll: Option<PathBuf> = None;
    let flags = llvm_flags(&sdk, directory, &["--cxxflags"], "llvm-cxxflags")?
        .into_iter()
        .filter(|flag| !flag.starts_with("-std="))
        .collect::<Vec<_>>();
    let library = if llvm_dll.is_some() {
        format!("{name}.dll")
    } else {
        format!("lib{name}.so")
    };
    let staged = format!("{}-{library}", std::process::id());
    let built = compile_plugin(directory, &format!("{name}.cpp"), source, &staged, |cxx, path| {
        cxx.arg("-std=c++20");
        if llvm_dll.is_some() {
            cxx.args(["-fuse-ld=lld", "-static-libstdc++", "-static-libgcc"]);
        } else {
            cxx.arg("-fPIC");
        }
        // LLVM's Darwin modules resolve C++ symbols from the loading compiler.
        #[cfg(target_os = "macos")]
        cxx.args(["-Wl,-flat_namespace", "-Wl,-undefined,dynamic_lookup"]);
        cxx.arg("-shared").args(&flags).arg(path);
        // Link to the selected Rust DLL, not another SDK LLVM instance.
        if let Some(library) = &llvm_dll {
            cxx.arg(library);
        }
    });
    let path = match built {
        Ok(path) => path,
        Err(error) => {
            let _ = fs::remove_file(directory.join(&staged));
            return Err(error);
        }
    };
    let published = directory.join(library);
    fs::rename(&path, &published).context("publish native LLVM plugin (an older library may still be in use)")?;
    Ok(published)
}
