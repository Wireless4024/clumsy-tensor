//! Build for another platform from this machine. Check what the target needs, say
//! where to get whatever is missing, then run Cargo with the target's linker.
use anyhow::{
    Context,
    Result,
    bail,
    ensure,
};
use clap::{
    Args,
    ValueEnum,
};
use std::{
    env,
    ffi::OsString,
    fmt::Write,
    fs,
    path::{
        Component,
        Path,
        PathBuf,
    },
    process::Command,
};

/// Common target and feature selection for linting and building the book's CPU libraries.
pub(super) const WASM32_BOOK: &[&str] = &[
    "-Zbuild-std=std,panic_abort",
    "--target",
    "wasm32-unknown-unknown",
    "-p",
    "clumsy-tensor",
    "-p",
    "clumsy-nn",
    "--features",
    "clumsy-tensor/fast-cpu-compile,clumsy-nn/fast-cpu-compile",
];

/// llvm-mingw supplies the linker driver, the MinGW runtime, compiler-rt and
/// libunwind that the `windows-gnullvm` target links against.
const LLVM_MINGW_RELEASE: &str = "https://github.com/mstorsjo/llvm-mingw/releases/tag/20251104";
const LLVM_MINGW_LINUX_X86_64: &str = "https://github.com/mstorsjo/llvm-mingw/releases/download/20251104/llvm-mingw-20251104-ucrt-ubuntu-22.04-x86_64.tar.xz";
const LLVM_MINGW_LINUX_X86_64_SHA256: &str = "3aed6fa47be909884cb3e5634d6b7254604d7104832d6312f8435fb23d5a9bab";
const WINDOWS_LINKER: &str = "x86_64-w64-mingw32-clang";
const WINDOWS_LINKER_VARIABLE: &str = "CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_LINKER";

/// The macOS system libraries a build may import from, with the symbols it may
/// name. It stands in for an Apple SDK at link time.
const LINK_SURFACE: &str = include_str!("../macos/link-surface.tsv");
/// Stand-ins for the C library headers of the SDK: only what the C compiled into
/// a covered binary includes, which today is zstd's.
const C_HEADERS: [(&str, &str); 5] = [
    ("assert.h", include_str!("../macos/include/assert.h")),
    ("stdio.h", include_str!("../macos/include/stdio.h")),
    ("stdlib.h", include_str!("../macos/include/stdlib.h")),
    ("string.h", include_str!("../macos/include/string.h")),
    ("time.h", include_str!("../macos/include/time.h")),
];
/// Minimum macOS version of the stub libraries; rustc's default for Apple Silicon.
const MACOS_MINIMUM: &str = "11.0";
pub(super) const MACOS_TARGET: &str = "aarch64-apple-darwin";
/// The variables by which cc-rs lets a user name the C compiler for the macOS target.
const MACOS_CC_VARIABLES: [&str; 3] = ["CC_aarch64-apple-darwin", "CC_aarch64_apple_darwin", "TARGET_CC"];

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Platform {
    /// Windows x86-64 with the GNU ABI and LLVM runtime libraries.
    Windows,
    /// macOS on Apple Silicon.
    Macos,
}

impl Platform {
    const fn triple(self) -> &'static str {
        match self {
            Self::Windows => "x86_64-pc-windows-gnullvm",
            Self::Macos => MACOS_TARGET,
        }
    }
}

#[derive(Args, Debug)]
pub struct Options {
    /// Platform to build for.
    #[arg(value_enum)]
    platform: Platform,
    /// Report the prerequisites and stop without building.
    #[arg(long)]
    check: bool,
    /// Arguments for `cargo build`, such as `--release -p clumsy-tensor`.
    #[arg(last = true)]
    cargo: Vec<OsString>,
}

/// What this machine offers for one platform.
#[derive(Debug, Default)]
struct Found {
    target: bool,
    /// Windows: the llvm-mingw linker driver.
    linker: Option<PathBuf>,
    /// macOS: the code generator and linker inside the Rust toolchain.
    llc: Option<PathBuf>,
    lld: Option<PathBuf>,
}

struct Requirement {
    name: String,
    found: Option<String>,
    remedy: String,
}

fn rustc(arguments: &[&str]) -> Option<String> {
    let output = Command::new(super::tool("RUSTC", "rustc"))
        .args(arguments)
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| clumsy_simd::utf8::from_utf8_lossy(&output.stdout).into_owned())
}

fn on_path(name: &str) -> Option<PathBuf> {
    let file = format!("{name}{}", env::consts::EXE_SUFFIX);
    env::split_paths(&env::var_os("PATH")?)
        .map(|directory| directory.join(&file))
        .find(|path| path.is_file())
}

/// `rustc` prints the library directory of any target it knows; the directory
/// exists only once that target's standard library is installed.
fn target_installed(triple: &str) -> bool {
    rustc(&["--print", "target-libdir", "--target", triple]).is_some_and(|path| Path::new(path.trim()).is_dir())
}

/// A tool that ships inside the Rust toolchain: `rust-lld` with rustc itself, `llc`
/// with the `llvm-tools` component.
fn toolchain_tool(name: &str) -> Option<PathBuf> {
    let sysroot = rustc(&["--print", "sysroot"])?;
    let version = rustc(&["-vV"])?;
    let host = version.lines().find_map(|line| line.strip_prefix("host: "))?;
    let path = Path::new(sysroot.trim())
        .join("lib/rustlib")
        .join(host)
        .join("bin")
        .join(format!("{name}{}", env::consts::EXE_SUFFIX));
    path.is_file().then_some(path)
}

fn probe(platform: Platform) -> Found {
    let target = target_installed(platform.triple());
    match platform {
        Platform::Windows => Found {
            target,
            linker: env::var_os(WINDOWS_LINKER_VARIABLE)
                .map(PathBuf::from)
                .or_else(|| on_path(WINDOWS_LINKER)),
            ..Found::default()
        },
        Platform::Macos => Found {
            target,
            llc: toolchain_tool("llc"),
            lld: toolchain_tool("rust-lld"),
            ..Found::default()
        },
    }
}

fn llvm_mingw_source(linux_x86_64: bool) -> String {
    if linux_x86_64 {
        format!("download {LLVM_MINGW_LINUX_X86_64}\nsha256 {LLVM_MINGW_LINUX_X86_64_SHA256}")
    } else {
        format!("download the llvm-mingw `ucrt` build for this machine from {LLVM_MINGW_RELEASE}")
    }
}

fn requirements(platform: Platform, found: &Found, linux_x86_64: bool) -> Vec<Requirement> {
    let triple = platform.triple();
    let path = |path: &Option<PathBuf>| path.as_ref().map(|path| path.display().to_string());
    let mut requirements = vec![Requirement {
        name: format!("Rust target {triple}"),
        found: found.target.then(|| "installed".to_owned()),
        remedy: format!("rustup target add {triple}"),
    }];
    match platform {
        Platform::Windows => requirements.push(Requirement {
            name: format!("linker {WINDOWS_LINKER}"),
            found: path(&found.linker),
            remedy: format!(
                "{}\nunpack it, then add its bin directory to PATH or set {WINDOWS_LINKER_VARIABLE}",
                llvm_mingw_source(linux_x86_64)
            ),
        }),
        Platform::Macos => requirements.extend([
            Requirement {
                name: "llc from the Rust toolchain".to_owned(),
                found: path(&found.llc),
                remedy: "rustup component add llvm-tools".to_owned(),
            },
            Requirement {
                name: "rust-lld from the Rust toolchain".to_owned(),
                found: path(&found.lld),
                remedy: "it ships with rustc; reinstall the toolchain named in rust-toolchain.toml".to_owned(),
            },
        ]),
    }
    requirements
}

fn report(platform: Platform, requirements: &[Requirement]) -> String {
    let mut text = format!("cross build for {}\n", platform.triple());
    for requirement in requirements {
        match &requirement.found {
            Some(found) => writeln!(text, "  found    {}: {found}", requirement.name),
            None => writeln!(
                text,
                "  missing  {}\n           {}",
                requirement.name,
                requirement.remedy.replace('\n', "\n           ")
            ),
        }
        .expect("write to a string");
    }
    text
}

#[derive(Debug)]
struct Library {
    name: String,
    output: PathBuf,
    install_name: String,
    current_version: String,
    compatibility_version: String,
    symbols: Vec<String>,
}

impl Library {
    /// Every listed symbol becomes one byte of data under its exact Mach-O name.
    fn ir(&self) -> String {
        if self.symbols.is_empty() {
            // A library that is only named on the link line still needs a module.
            return "@clumsy_stub_anchor = internal global i8 0\n".to_owned();
        }
        self.symbols
            .iter()
            .map(|symbol| format!("@\"\\01{symbol}\" = global i8 0\n"))
            .collect()
    }
}

#[derive(Debug)]
struct Surface {
    libraries: Vec<Library>,
    aliases: Vec<(PathBuf, PathBuf)>,
}

/// A surface path names a file below the stub root and nothing else.
fn below_root(path: &str, line: usize) -> Result<PathBuf> {
    let path = Path::new(path);
    ensure!(
        path.components().next().is_some()
            && path
                .components()
                .all(|component| matches!(component, Component::Normal(_))),
        "link surface line {line}: path must stay below the stub root"
    );
    Ok(path.to_owned())
}

impl Surface {
    fn parse(text: &str) -> Result<Self> {
        let mut surface = Self {
            libraries: Vec::new(),
            aliases: Vec::new(),
        };
        for (index, line) in text.lines().enumerate() {
            let number = index + 1;
            if line.trim().is_empty() || line.starts_with('#') {
                continue;
            }
            match *line.split('\t').collect::<Vec<_>>() {
                [
                    "library",
                    name,
                    output,
                    install_name,
                    current_version,
                    compatibility_version,
                ] => {
                    ensure!(
                        below_root(name, number)?.components().count() == 1,
                        "link surface line {number}: library name must be a single file name"
                    );
                    ensure!(
                        surface.libraries.iter().all(|library| library.name != name),
                        "link surface line {number}: duplicate library {name}"
                    );
                    surface.libraries.push(Library {
                        name: name.to_owned(),
                        output: below_root(output, number)?,
                        install_name: install_name.to_owned(),
                        current_version: current_version.to_owned(),
                        compatibility_version: compatibility_version.to_owned(),
                        symbols: Vec::new(),
                    });
                }
                ["symbol", library, symbol] => {
                    ensure!(
                        !symbol.is_empty() && !symbol.contains(['"', '\\']),
                        "link surface line {number}: invalid symbol"
                    );
                    surface
                        .libraries
                        .iter_mut()
                        .find(|candidate| candidate.name == library)
                        .with_context(|| format!("link surface line {number}: unknown library {library}"))?
                        .symbols
                        .push(symbol.to_owned());
                }
                ["alias", alias, target] => surface
                    .aliases
                    .push((below_root(alias, number)?, below_root(target, number)?)),
                _ => bail!("link surface line {number}: unrecognized record"),
            }
        }
        ensure!(!surface.libraries.is_empty(), "link surface declares no libraries");
        Ok(surface)
    }
}

fn succeed(command: &mut Command, what: &str) -> Result<()> {
    let output = command.output().with_context(|| format!("start {what}"))?;
    ensure!(
        output.status.success(),
        "{what} failed ({}):\n{}",
        output.status,
        clumsy_simd::utf8::from_utf8_lossy(&output.stderr)
    );
    Ok(())
}

/// Writes one stub per surface library below `root` and returns the directory
/// they sit in, laid out as an SDK. A stub defines the listed symbols and carries
/// the real library's install name, so the linker resolves imports against it and
/// dyld binds the same names in the real libraries on the Mac.
fn generate_stubs(surface: &Surface, root: &Path, llc: &Path, lld: &Path) -> Result<PathBuf> {
    let objects = root.join("objects");
    let sysroot = root.join("sysroot");
    // A stub left by another surface must not satisfy a link this one cannot.
    for directory in [&objects, &sysroot] {
        if directory.exists() {
            fs::remove_dir_all(directory).with_context(|| format!("remove {}", directory.display()))?;
        }
    }
    fs::create_dir_all(&objects).with_context(|| format!("create {}", objects.display()))?;
    for library in &surface.libraries {
        let source = objects.join(format!("{}.ll", library.name));
        let object = objects.join(format!("{}.o", library.name));
        let output = sysroot.join(&library.output);
        fs::write(&source, library.ir()).with_context(|| format!("write {}", source.display()))?;
        if let Some(directory) = output.parent() {
            fs::create_dir_all(directory).with_context(|| format!("create {}", directory.display()))?;
        }
        succeed(
            Command::new(llc)
                .arg(format!("-mtriple=arm64-apple-macosx{MACOS_MINIMUM}"))
                .arg("-filetype=obj")
                .arg(&source)
                .arg("-o")
                .arg(&object),
            "llc",
        )?;
        succeed(
            Command::new(lld)
                .args(["-flavor", "darwin", "-dylib", "-arch", "arm64"])
                .args(["-platform_version", "macos", MACOS_MINIMUM, MACOS_MINIMUM])
                .args(["-install_name", &library.install_name])
                .args(["-current_version", &library.current_version])
                .args(["-compatibility_version", &library.compatibility_version])
                .arg("-o")
                .arg(&output)
                .arg(&object),
            "rust-lld",
        )?;
    }
    for (alias, target) in &surface.aliases {
        let (alias, target) = (sysroot.join(alias), sysroot.join(target));
        if let Some(directory) = alias.parent() {
            fs::create_dir_all(directory).with_context(|| format!("create {}", directory.display()))?;
        }
        fs::copy(&target, &alias).with_context(|| format!("copy {} to {}", target.display(), alias.display()))?;
    }
    Ok(sysroot)
}

fn default_macos_cc() -> bool {
    MACOS_CC_VARIABLES.iter().all(|name| env::var_os(name).is_none())
}

pub(super) fn missing_macos_cc() -> bool {
    !cfg!(target_vendor = "apple") && default_macos_cc() && on_path("clang").is_none()
}

/// Even metadata-only checks compile the WGPU provider's C dependencies. Only
/// a cross build that actually links needs the stub libraries alongside them.
pub(super) fn configure_macos_c(command: &mut Command, sysroot: &Path) -> Result<()> {
    if cfg!(target_vendor = "apple") {
        return Ok(()); // Use the real SDK, including for host build scripts.
    }
    let include = sysroot.join("usr/include");
    fs::create_dir_all(&include).with_context(|| format!("create {}", include.display()))?;
    for (name, text) in C_HEADERS {
        let header = include.join(name);
        fs::write(&header, text).with_context(|| format!("write {}", header.display()))?;
    }
    command.env("SDKROOT", sysroot);
    // The host's GNU cc rejects the Apple flags cc-rs adds for the target.
    if default_macos_cc() {
        command.env("CC_aarch64_apple_darwin", "clang");
    }
    Ok(())
}

/// The rustflags a caller exported, in Cargo's order of preference.
fn exported_rustflags(encoded: Option<&str>, plain: Option<&str>) -> Vec<String> {
    match (encoded, plain) {
        (Some(encoded), _) => encoded
            .split('\x1f')
            .filter(|flag| !flag.is_empty())
            .map(str::to_owned)
            .collect(),
        (None, Some(plain)) => plain.split_whitespace().map(str::to_owned).collect(),
        (None, None) => Vec::new(),
    }
}

fn exported(name: &str) -> Result<Option<String>> {
    env::var_os(name)
        .map(|value| value.into_string().ok().with_context(|| format!("{name} is not UTF-8")))
        .transpose()
}

fn build(root: &Path, platform: Platform, found: &Found, arguments: &[OsString]) -> Result<()> {
    let mut command = Command::new(super::tool("CARGO", "cargo"));
    command.arg("build");
    match platform {
        Platform::Windows => {
            let linker = found.linker.as_ref().context("the linker was checked")?;
            if env::var_os(WINDOWS_LINKER_VARIABLE).is_none() {
                command.env(WINDOWS_LINKER_VARIABLE, linker);
            }
        }
        Platform::Macos => {
            let llc = found.llc.as_ref().context("llc was checked")?;
            let lld = found.lld.as_ref().context("rust-lld was checked")?;
            let sysroot = generate_stubs(
                &Surface::parse(LINK_SURFACE)?,
                &root.join("target/cross/macos"),
                llc,
                lld,
            )?;
            configure_macos_c(&mut command, &sysroot)?;
            // rustc drives its own lld, so no Apple SDK or cross linker takes part.
            // Cargo reads rustflags from one source and the environment outranks a
            // target table, so exported flags join this target's table; left in the
            // environment they would replace the link setup. The table in turn
            // displaces the workspace's `[build]` flags, which select the build
            // machine's CPU.
            let encoded = exported("CARGO_ENCODED_RUSTFLAGS")?;
            let plain = exported("RUSTFLAGS")?;
            let mut flags = exported_rustflags(encoded.as_deref(), plain.as_deref());
            flags.push(format!("-Clinker={}", lld.display()));
            flags.push("-Clinker-flavor=ld64.lld".to_owned());
            command
                .env_remove("CARGO_ENCODED_RUSTFLAGS")
                .env_remove("RUSTFLAGS")
                .arg("--config")
                .arg(format!(
                    "target.{}.rustflags={}",
                    platform.triple(),
                    serde_json::to_string(&flags)?
                ));
        }
    }
    command
        .args(["--locked", "--target", platform.triple()])
        .args(arguments);
    eprintln!("cross: {command:?}");
    let status = command.status().context("start cargo")?;
    ensure!(status.success(), "cargo failed ({status})");
    Ok(())
}

pub fn run(root: &Path, options: Options) -> Result<()> {
    // The stubs reach rustc as the SDK, and on a Mac the build scripts and proc
    // macros of the same build would link against them as well.
    if matches!(options.platform, Platform::Macos) && cfg!(target_vendor = "apple") {
        bail!(
            "cross macos stands in for the Apple SDK and linker; on a Mac, run `cargo build --target {}`",
            options.platform.triple()
        );
    }
    let found = probe(options.platform);
    let requirements = requirements(
        options.platform,
        &found,
        cfg!(all(target_os = "linux", target_arch = "x86_64")),
    );
    eprint!("{}", report(options.platform, &requirements));
    let missing = requirements
        .iter()
        .filter(|requirement| requirement.found.is_none())
        .count();
    ensure!(
        missing == 0,
        "{missing} prerequisite(s) missing for {}",
        options.platform.triple()
    );
    if options.check {
        return Ok(());
    }
    build(root, options.platform, &found, &options.cargo)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    fn complete() -> Found {
        Found {
            target: true,
            linker: Some("/tools/llvm-mingw/bin/x86_64-w64-mingw32-clang".into()),
            llc: Some("/rust/bin/llc".into()),
            lld: Some("/rust/bin/rust-lld".into()),
        }
    }
    fn missing(platform: Platform, found: &Found) -> usize {
        requirements(platform, found, true)
            .iter()
            .filter(|requirement| requirement.found.is_none())
            .count()
    }

    #[test]
    fn missing_prerequisites_are_reported_together_with_their_source() {
        let windows = report(
            Platform::Windows,
            &requirements(Platform::Windows, &Found::default(), true),
        );
        assert!(windows.contains("rustup target add x86_64-pc-windows-gnullvm"));
        assert!(windows.contains(LLVM_MINGW_LINUX_X86_64) && windows.contains(LLVM_MINGW_LINUX_X86_64_SHA256));
        assert!(windows.contains(WINDOWS_LINKER_VARIABLE));

        let other_host = report(
            Platform::Windows,
            &requirements(Platform::Windows, &Found::default(), false),
        );
        assert!(other_host.contains(LLVM_MINGW_RELEASE) && !other_host.contains("sha256"));

        let macos = report(Platform::Macos, &requirements(Platform::Macos, &Found::default(), true));
        assert!(macos.contains("rustup target add aarch64-apple-darwin"));
        assert!(macos.contains("rustup component add llvm-tools"));
        assert_eq!(macos.matches("missing").count(), 3);
    }

    #[test]
    fn each_platform_asks_only_for_its_own_tools() {
        assert_eq!(missing(Platform::Windows, &complete()), 0);
        assert_eq!(missing(Platform::Macos, &complete()), 0);
        let no_toolchain_tools = Found {
            llc: None,
            lld: None,
            ..complete()
        };
        assert_eq!(missing(Platform::Windows, &no_toolchain_tools), 0);
        assert_eq!(missing(Platform::Macos, &no_toolchain_tools), 2);
        let no_linker = Found {
            linker: None,
            ..complete()
        };
        assert_eq!(missing(Platform::Windows, &no_linker), 1);
        assert_eq!(missing(Platform::Macos, &no_linker), 0);
    }

    #[test]
    fn arguments_after_the_separator_reach_cargo_unparsed() {
        let cli = crate::Cli::try_parse_from([
            "xtask",
            "cross",
            "windows",
            "--check",
            "--",
            "--release",
            "-p",
            "clumsy-tensor",
        ])
        .unwrap();
        let Some(crate::Task::Cross(options)) = cli.task else {
            panic!("expected the cross task");
        };
        assert_eq!(options.platform, Platform::Windows);
        assert!(options.check);
        assert_eq!(options.cargo, ["--release", "-p", "clumsy-tensor"]);
        assert!(crate::Cli::try_parse_from(["xtask", "cross", "linux"]).is_err());
    }

    #[test]
    fn committed_link_surface_names_system_libraries_and_exact_symbols() {
        let surface = Surface::parse(LINK_SURFACE).unwrap();
        let system = surface
            .libraries
            .iter()
            .find(|library| library.name == "libSystem")
            .unwrap();
        assert_eq!(system.install_name, "/usr/lib/libSystem.B.dylib");
        assert!(system.symbols.iter().any(|symbol| symbol == "_strlen"));
        assert!(system.ir().contains("@\"\\01_strlen\" = global i8 0\n"));
        // Rust's standard library links `c` and `m` by name.
        for alias in ["usr/lib/libc.dylib", "usr/lib/libm.dylib"] {
            assert!(
                surface
                    .aliases
                    .iter()
                    .any(|(name, target)| name == Path::new(alias) && target == &system.output)
            );
        }
    }

    #[test]
    fn exported_rustflags_keep_cargo_precedence() {
        let flags = |flags: &[&str]| flags.iter().map(|&flag| flag.to_owned()).collect::<Vec<_>>();
        assert!(exported_rustflags(None, None).is_empty());
        assert!(exported_rustflags(Some(""), Some("-Dwarnings")).is_empty());
        assert_eq!(
            exported_rustflags(Some("-C\x1fdebuginfo=0"), Some("-Dwarnings")),
            flags(&["-C", "debuginfo=0"])
        );
        assert_eq!(
            exported_rustflags(None, Some(" -C  debuginfo=0 ")),
            flags(&["-C", "debuginfo=0"])
        );
    }

    #[test]
    fn link_surface_rejects_what_it_cannot_place() {
        for (text, message) in [
            (
                "library\tbad\t../bad.dylib\t/usr/lib/bad.dylib\t1\t1\n",
                "below the stub root",
            ),
            (
                "library\tbad\t/bad.dylib\t/usr/lib/bad.dylib\t1\t1\n",
                "below the stub root",
            ),
            (
                "library\ta/b\tusr/lib/b.dylib\t/usr/lib/b.dylib\t1\t1\n",
                "single file name",
            ),
            ("symbol\tlibSystem\t_strnlen\n", "unknown library"),
            (
                "library\tok\tusr/lib/ok.dylib\t/usr/lib/ok.dylib\t1\t1\nsymbol\tok\t_a\"b\n",
                "invalid symbol",
            ),
            (
                "library\tok\tusr/lib/ok.dylib\t/usr/lib/ok.dylib\t1\t1\nextra\tfield\n",
                "unrecognized record",
            ),
            ("# only a comment\n", "declares no libraries"),
        ] {
            let error = Surface::parse(text).unwrap_err().to_string();
            assert!(error.contains(message), "{error}");
        }
    }
}
