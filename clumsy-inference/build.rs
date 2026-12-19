//! Names the source revision in the executable's version.
//!
//! The first source that has a revision wins:
//! 1. `CLUMSY_BUILD_REVISION` and `CLUMSY_BUILD_DATE`, for a build that has no Git directory to ask, such as the
//!    inference Dockerfile. Both are used as given.
//! 2. `.cargo_vcs_info.json`, which Cargo writes into a published package. It records the commit and whether the
//!    packaged tree differed from it, but no date.
//! 3. Git, when its repository tracks this package.
//!
//! A build with none of them reports an unknown revision.

use std::{
    env,
    fs,
    path::Path,
    process::Command,
};

/// Hexadecimal digits of a commit shown in the version.
const SHORT: usize = 12;

struct Revision {
    /// The commit, followed by `-dirty` when the source differed from it.
    name: Box<str>,
    date: Option<Box<str>>,
}

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    let package = env::var_os("CARGO_MANIFEST_DIR").expect("Cargo sets the package directory");
    let package = Path::new(&package);
    let revision = supplied().or_else(|| packaged(package)).or_else(|| checkout(package));
    let release = env::var("CARGO_PKG_VERSION").expect("Cargo sets the package version");
    let version = match &revision {
        Some(Revision { name, date: Some(date) }) => format!("{release} ({name}, {date})"),
        Some(Revision { name, date: None }) => format!("{release} ({name})"),
        None => format!("{release} (unknown revision)"),
    };
    let name = revision.map_or_else(|| Box::from("unknown"), |revision| revision.name);
    println!("cargo::rustc-env=CLUMSY_INFERENCE_VERSION={version}");
    println!("cargo::rustc-env=CLUMSY_INFERENCE_REVISION={name}");
}

fn supplied() -> Option<Revision> {
    let read = |name: &str| {
        println!("cargo::rerun-if-env-changed={name}");
        let value = env::var(name).ok()?;
        let value = value.trim();
        // A value becomes one line of this script's instructions to Cargo.
        assert!(
            !value.contains(['\n', '\r']),
            "{name} must be a single line, found {value:?}"
        );
        (!value.is_empty()).then(|| Box::<str>::from(value))
    };
    let name = read("CLUMSY_BUILD_REVISION");
    let date = read("CLUMSY_BUILD_DATE");
    Some(Revision { name: name?, date })
}

fn packaged(package: &Path) -> Option<Revision> {
    let text = fs::read_to_string(package.join(".cargo_vcs_info.json")).ok()?;
    let info: serde_json::Value = serde_json::from_str(&text).ok()?;
    let git = info.get("git")?;
    let commit = git.get("sha1")?.as_str()?;
    let dirty = git.get("dirty").and_then(serde_json::Value::as_bool) == Some(true);
    Some(Revision {
        name: named(commit.get(..SHORT).unwrap_or(commit), dirty),
        date: None,
    })
}

fn checkout(package: &Path) -> Option<Revision> {
    let git = |arguments: &[&str]| {
        let output = Command::new("git")
            .arg("-C")
            .arg(package)
            .args(arguments)
            .output()
            .ok()?;
        let text = String::from_utf8(output.stdout).ok()?;
        output.status.success().then(|| text.trim().to_owned())
    };
    // A package unpacked inside an unrelated repository must not take that
    // repository's revision, so Git is asked only when it tracks this manifest.
    git(&["ls-files", "--error-unmatch", "Cargo.toml"])?;
    let commit = git(&["rev-parse", &format!("--short={SHORT}"), "HEAD"])?;
    // Untracked files are not part of a commit and do not make the tree differ from
    // it. The status query must not refresh the index, which is watched below.
    let dirty = !git(&["--no-optional-locks", "status", "--porcelain", "--untracked-files=no"])?.is_empty();
    // Git rewrites these when a commit, checkout or staging changes the answer. An
    // edit Git has not seen changes none of them, so the mark can lag behind the
    // source until Git next looks. Cargo reruns a script that watches a missing path
    // on every build, so only existing files are watched. Git answers relative to
    // the package directory unless its own directory is given as an absolute path.
    for file in ["HEAD", "index", "logs/HEAD"] {
        if let Some(path) = git(&["rev-parse", "--git-path", file]).map(|path| package.join(path))
            && path.exists()
        {
            println!("cargo::rerun-if-changed={}", path.display());
        }
    }
    Some(Revision {
        name: named(&commit, dirty),
        date: git(&["show", "-s", "--format=%cs", "HEAD"])
            .filter(|date| !date.is_empty())
            .map(String::into_boxed_str),
    })
}

fn named(commit: &str, dirty: bool) -> Box<str> {
    format!("{commit}{}", if dirty { "-dirty" } else { "" }).into()
}
