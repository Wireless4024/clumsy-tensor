//! Native NVPTX linker and opt/llc shims; ordinary rustc and std suffice.
//! Install copies named `opt[.exe]` and `llc[.exe]` in `nvptx-scheduler/`.
//! The bitcode linker owns argument parsing, including Windows response files.
use std::{
    env,
    ffi::{
        OsStr,
        OsString,
    },
    fs,
    io,
    path::{
        Path,
        PathBuf,
    },
    process::Command,
};

const FLAGS: &[&str] = &[
    "-pre-RA-sched=list-ilp",
    "-enable-misched=true",
    "-misched-prera-direction=topdown",
];
const REAL_LLC: &str = "CLUMSY_NVPTX_LLC";
const REAL_OPT: &str = "CLUMSY_NVPTX_OPT";
const OPT_PLUGIN: &str = "CLUMSY_NVPTX_OPT_PLUGIN";
const BITCODE_LINKER: &str = "CLUMSY_NVPTX_BITCODE_LINKER";

fn executable(name: &OsStr) -> OsString {
    let mut result = name.to_owned();
    let suffix = env::consts::EXE_SUFFIX;
    if !suffix.is_empty() && !name.to_string_lossy().to_ascii_lowercase().ends_with(suffix) {
        result.push(suffix);
    }
    result
}

fn is_executable(path: &Path) -> bool {
    let Ok(metadata) = fs::metadata(path) else {
        return false;
    };
    if !metadata.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        metadata.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn resolve(program: &OsStr) -> io::Result<PathBuf> {
    let path = Path::new(program);
    if path.is_absolute() || path.components().count() > 1 {
        return path.canonicalize();
    }
    let name = executable(program);
    if let Some(path) = env::var_os("PATH") {
        for directory in env::split_paths(&path) {
            let candidate = directory.join(&name);
            if is_executable(&candidate) {
                return candidate.canonicalize();
            }
        }
    }
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        format!(
            "cannot find {} on PATH; install the selected Rust toolchain's llvm-tools",
            program.to_string_lossy()
        ),
    ))
}

fn command() -> io::Result<Command> {
    let invoked = env::args_os().next().map(PathBuf::from);
    let role = invoked.as_deref().and_then(Path::file_stem);
    let llc_role = role == Some(OsStr::new("llc"));
    if llc_role || role == Some(OsStr::new("opt")) {
        let (key, name) = if llc_role { (REAL_LLC, "llc") } else { (REAL_OPT, "opt") };
        let tool = env::var_os(key)
            .ok_or_else(|| io::Error::other(format!("invoke the {name} shim through nvptx-linker")))?;
        let mut command = Command::new(tool);
        if llc_role {
            command.args(FLAGS);
        } else if let Some(plugin) = env::var_os(OPT_PLUGIN) {
            command.arg("-load-pass-plugin").arg(plugin);
        }
        command.args(env::args_os().skip(1));
        return Ok(command);
    }

    // rustc prepends its selected LLVM tools. Resolve them before exposing the
    // shim, so unrelated system installations cannot replace that selection.
    let llc = resolve(OsStr::new("llc"))?;
    let opt = resolve(OsStr::new("opt"))?;
    let linker = resolve(&env::var_os(BITCODE_LINKER).unwrap_or_else(|| "llvm-bitcode-linker".into()))?;
    let current = env::current_exe()?;
    let directory = current
        .parent()
        .ok_or_else(|| io::Error::other("linker has no parent directory"))?;
    let shims = directory.join("nvptx-scheduler");
    let llc_shim = shims.join(executable(OsStr::new("llc")));
    let opt_shim = shims.join(executable(OsStr::new("opt")));
    for (name, path) in [("llc", &llc_shim), ("opt", &opt_shim)] {
        if !is_executable(path) {
            return Err(io::Error::other(format!(
                "native {name} shim is missing at {}; run cargo xtask nvptx-linker or install the documented executable copies",
                path.display(),
            )));
        }
    }
    let wrappers = [current.canonicalize()?, llc_shim.canonicalize()?, opt_shim.canonicalize()?];
    if [&llc, &opt, &linker].iter().any(|path| wrappers.contains(path)) {
        return Err(io::Error::other(
            "LLVM tool selection resolves back to a scheduler wrapper",
        ));
    }
    // Windows Command searches its own executable directory before inherited
    // PATH. A flat LLVM installation would silently bypass our native shim.
    #[cfg(windows)]
    if linker.parent().is_some_and(|parent| parent.join("llc.exe").is_file() || parent.join("opt.exe").is_file()) {
        return Err(io::Error::other(
            "the bitcode linker's directory contains llc.exe or opt.exe, which would bypass scheduling or native lowering; use rustup's self-contained linker or install the response-aware delegate in a separate directory",
        ));
    }
    let inherited = env::var_os("PATH").unwrap_or_default();
    let path = env::join_paths(std::iter::once(shims).chain(env::split_paths(&inherited))).map_err(io::Error::other)?;
    let mut command = Command::new(linker);
    command
        .env(REAL_LLC, llc)
        .env(REAL_OPT, opt)
        .env("PATH", path)
        .args(env::args_os().skip(1));
    Ok(command)
}

fn run(mut command: Command) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        Err(command.exec())
    }
    #[cfg(not(unix))]
    {
        let status = command.status()?;
        std::process::exit(status.code().unwrap_or(1));
    }
}

fn main() {
    if let Err(error) = command().and_then(run) {
        eprintln!("nvptx-linker: {error}");
        std::process::exit(1);
    }
}
