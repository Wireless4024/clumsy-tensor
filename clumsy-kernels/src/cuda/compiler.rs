//! PTX assembly adapter using CudaForge's upstream BuildCache API.
//! Its KernelBuilder emits PTX/static libraries, not standalone cubins; reuse
//! its incremental cache while invoking ptxas directly, as Candle's loader does.
use anyhow::{
    Context,
    Result,
    ensure,
};
use cudaforge::BuildCache;
use sha2::{
    Digest,
    Sha256,
};
use std::fmt::Write as _;
use std::{
    ffi::{
        OsStr,
        OsString,
    },
    fs::{
        self,
        OpenOptions,
    },
    path::PathBuf,
    process::Command,
    string::String,
    vec::Vec,
};

pub(super) struct Compiler {
    executable: OsString,
    root: PathBuf,
    identity: String,
    split_compile: bool,
    jobs: usize,
}
const DEFAULT_JOBS: usize = 4;
fn job_limit(setting: Option<&OsStr>) -> usize {
    let Some(value) = setting else { return DEFAULT_JOBS };
    match value.to_str().and_then(|text| text.parse::<usize>().ok()) {
        Some(0) => std::thread::available_parallelism().map_or(1, usize::from),
        Some(limit) => limit,
        None => {
            log::warn!("invalid CLUMSY_PTXAS_JOBS={value:?}; using {DEFAULT_JOBS}");
            DEFAULT_JOBS
        }
    }
}
pub struct Image {
    pub bytes: Vec<u8>,
    pub cached: bool,
}

/// Only failures that prevent offline assembly may request driver PTX instead.
/// Reading or publishing the output of a successful assembly is not such a failure.
#[derive(Debug)]
pub(super) struct AssemblyUnavailable;
impl core::fmt::Display for AssemblyUnavailable {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("offline PTX assembly is unavailable")
    }
}

fn hash(parts: &[&[u8]]) -> String {
    let mut hash = Sha256::new();
    for part in parts {
        hash.update((part.len() as u64).to_le_bytes());
        hash.update(part);
    }
    // Keep the 64-character cache key; sha2 0.11's output has no LowerHex impl.
    let mut output = String::with_capacity(64);
    for byte in hash.finalize() {
        write!(output, "{byte:02x}").expect("writing to a String cannot fail");
    }
    output
}

use clumsy_kernels_artifact::PtxModule;

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::{
        os::unix::fs::PermissionsExt,
        sync::{
            Barrier,
            Mutex,
            atomic::{
                AtomicUsize,
                Ordering,
            },
        },
    };

    // Do not create/rewrite executable fixtures while another fixture is spawning
    // child processes. The same-key test still runs four compiler requests in
    // parallel; this lock isolates fake-tool installation, not production workers.
    static FIXTURES: Mutex<()> = Mutex::new(());
    const PTX_A: &str = ".version 8.8\n.target sm_89\n.entry a() { ret; }\0";
    const PTX_B: &str = ".version 8.8\n.target sm_89\n.entry b() { ret; }\0";

    #[test]
    fn hash_preserves_framed_sha256_encoding() {
        // Python hashlib over the same u64 little-endian length-prefixed parts.
        assert_eq!(
            hash(&[]),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hash(&[b""]),
            "af5570f5a1810b7af78caf4bc70a660f0df51e42baf91d4de5b2328de0e83dfc"
        );
        assert_eq!(
            hash(&[b"hello", b"world"]),
            "306a0d104017a29193be6c7464b1fd5ee65495353a7ccad7dd2928e5fb9731fd"
        );
        assert_eq!(
            hash(&[b"hello world"]),
            "9fbc31964e86c79e0e3fffbcf8afafcedfbdd2a9e189cf93bdc608df5bcaa0a8"
        );
    }

    struct Directory(PathBuf);
    impl Directory {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path = std::env::temp_dir().join(std::format!(
                "clumsy-cubin-test-{}-{stamp}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
        fn compiler(&self, version: &str, help: Option<&str>) -> Compiler {
            let path = self.0.join("ptxas");
            let help = help.map_or_else(
                || String::from("exit 1"),
                |text| std::format!("echo '{text}' >&2; exit 0"),
            );
            fs::write(&path, std::format!("#!/bin/sh\nif [ \"$1\" = --version ]; then echo '{version}'; exit 0; fi\nif [ \"$1\" = --help ]; then {help}; fi\nprintf 'compile\\n' >> \"$(dirname \"$0\")/calls\"\nprintf '%s\\n' \"$@\" > \"$(dirname \"$0\")/args\"\nwhile [ \"$#\" -gt 0 ]; do if [ \"$1\" = -o ]; then printf '\\177ELFfixture' > \"$2\"; exit 0; fi; shift; done\nexit 1\n")).unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
            Compiler::new(path.into_os_string(), self.0.join("cache"), DEFAULT_JOBS).unwrap()
        }
        fn calls(&self) -> usize {
            fs::read_to_string(self.0.join("calls")).unwrap().lines().count()
        }
    }
    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn cache_reuses_content_and_invalidates_sm_source_compiler_and_corruption() {
        let _fixture = FIXTURES.lock().unwrap();
        let directory = Directory::new();
        let compiler = directory.compiler("test-v1", None);
        assert!(!compiler.split_compile);
        assert!(!compiler.compile(PTX_A, 89).unwrap().cached);
        assert!(compiler.compile(PTX_A, 89).unwrap().cached);
        assert_eq!(directory.calls(), 1);
        // Change one variable per request; each receives an independent key.
        assert!(!compiler.compile(PTX_B, 89).unwrap().cached);
        assert!(!compiler.compile(PTX_A, 90).unwrap().cached);
        assert_eq!(directory.calls(), 3);
        let changed = directory.compiler("test-v2", None);
        assert!(!changed.compile(PTX_A, 89).unwrap().cached);
        assert_eq!(directory.calls(), 4);
        // Every cache entry is under the exact temporary root created by this test.
        for entry in fs::read_dir(&compiler.root).unwrap() {
            let path = entry.unwrap().path();
            assert!(path.join(".cudaforge_cache.json").is_file());
            fs::write(path.join("module.cubin"), b"\x7fELFdamaged").unwrap();
        }
        assert!(!changed.compile(PTX_A, 89).unwrap().cached);
        assert_eq!(directory.calls(), 5);
        assert!(changed.compile(PTX_A, 89).unwrap().cached);
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn preload_does_not_jit_after_cache_publication_fails() {
        use super::super::{
            CudaContext,
            Modules,
        };
        let _fixture = FIXTURES.lock().unwrap();
        let directory = Directory::new();
        let compiler = directory.compiler("test-v1", None);
        let mut modules = Modules::lazy(CudaContext::new(0).unwrap()).unwrap();
        let ptx = ".version 7.0\n.target sm_70\n.address_size 64\n.visible .entry present() { ret; }\0";
        let module = crate::Module::new("cache_publication")
            .with_variant(crate::Variant::new(crate::BackendKey::CUDA).with_ptx(ptx));
        // The fixture emits truncated ELF. Force another successful assembly but
        // prevent publication of its checksum, independent of filesystem permissions.
        assert_eq!(
            compiler.compile(ptx, modules.state.sm).unwrap().bytes,
            b"\x7fELFfixture"
        );
        let entry = fs::read_dir(&compiler.root).unwrap().next().unwrap().unwrap().path();
        let checksum = entry.join("image.sha256");
        fs::remove_file(&checksum).unwrap();
        fs::create_dir(checksum).unwrap();
        assert!(modules.state.compiler.set(Some(compiler)).is_ok());
        modules
            .preload(&module)
            .expect_err("must not replace assembled bytes with PTX");
        assert_eq!(directory.calls(), 2);
        assert_eq!(modules.source(&module), None);
    }

    #[test]
    fn same_key_parallel_requests_publish_once() {
        let _fixture = FIXTURES.lock().unwrap();
        let directory = Directory::new();
        let compiler = directory.compiler("test-v1", None);
        let barrier = Barrier::new(4);
        let images = super::super::prepare_modules(4, compiler.module_workers(), |_| {
            barrier.wait();
            compiler.compile(PTX_A, 89)
        })
        .unwrap();
        assert_eq!(images.iter().filter(|i| !i.cached).count(), 1);
        assert_eq!(directory.calls(), 1);
        assert!(images.iter().all(|i| i.bytes == b"\x7fELFfixture"));
    }

    #[test]
    fn split_compile_selects_sequential_work_and_participates_in_cache_identity() {
        let _fixture = FIXTURES.lock().unwrap();
        let directory = Directory::new();
        let compiler = directory.compiler("test-v1", Some("--opt-level <N>"));
        assert!(!compiler.split_compile);
        assert!(!compiler.compile(PTX_A, 89).unwrap().cached);
        assert!(
            !fs::read_to_string(directory.0.join("args"))
                .unwrap()
                .contains("--split-compile")
        );
        let mut compiler = directory.compiler("test-v1", Some("--split-compile <N>"));
        compiler.jobs = 2;
        assert!(compiler.split_compile);
        let caller = std::thread::current().id();
        let images = super::super::prepare_modules(2, compiler.module_workers(), |index| {
            assert_eq!(std::thread::current().id(), caller);
            compiler.compile([PTX_A, PTX_B][index], 89)
        })
        .unwrap();
        assert!(images.iter().all(|image| !image.cached));
        assert_eq!(directory.calls(), 3);
        assert!(
            fs::read_to_string(directory.0.join("args"))
                .unwrap()
                .lines()
                .any(|arg| arg == "--split-compile=2")
        );
        assert!(compiler.compile(PTX_A, 89).unwrap().cached);
        assert_eq!(directory.calls(), 3);
        compiler.jobs = 3;
        assert!(!compiler.compile(PTX_A, 89).unwrap().cached);
    }

    #[test]
    fn runtime_job_limit_handles_default_explicit_and_auto() {
        assert_eq!(job_limit(None), 4);
        assert_eq!(job_limit(Some(OsStr::new("7"))), 7);
        assert_eq!(
            job_limit(Some(OsStr::new("0"))),
            std::thread::available_parallelism().map_or(1, usize::from)
        );
        assert_eq!(job_limit(Some(OsStr::new("invalid"))), 4);
    }

    #[test]
    #[ignore = "requires ptxas; run explicitly with --ignored"]
    fn native_ptxas_assembles_and_reuses_cached_image() {
        let directory = Directory::new();
        let compiler = Compiler::new(
            clumsy_gpu_driver::environment::cuda_tool("PTXAS", "ptxas"),
            directory.0.join("cache"),
            job_limit(std::env::var_os("CLUMSY_PTXAS_JOBS").as_deref()),
        )
        .unwrap();
        let ptx = concat!(
            ".version 7.0\n.target sm_75\n.address_size 64\n.visible .entry test_ptxas() {\n",
            "// LAUNCH_BOUNDS: max_threads=256 target_registers_per_thread=128\nret; }\0"
        );
        let image = compiler.compile(ptx, 75).unwrap();
        assert!(!image.cached);
        let prepared = PtxModule::parse(ptx).unwrap();
        let cached = compiler.compile(prepared.source(), 75).unwrap();
        assert!(cached.cached);
        assert_eq!(image.bytes, cached.bytes);
    }
}

impl Compiler {
    pub(super) fn module_workers(&self) -> usize {
        if self.split_compile { 1 } else { self.jobs }
    }
    pub(super) fn detect_optional() -> Option<Self> {
        if cfg!(clumsy_portable_cuda) {
            return None;
        }
        static WARNED: std::sync::Once = std::sync::Once::new();
        Self::detect()
            .inspect_err(|error| {
                WARNED.call_once(|| {
                    log::warn!("offline PTX assembler detection failed: {error:#}; using driver PTX fallback");
                });
            })
            .ok()
    }

    pub(super) fn detect() -> Result<Self> {
        let executable = clumsy_gpu_driver::environment::cuda_tool("PTXAS", "ptxas");
        // Same base-directory policy as the vendored cudaforge cache. Selecting
        // an explicit directory does not scan any filesystem or require a GPU.
        let root = std::env::var_os("CUDAFORGE_HOME")
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("CARGO_HOME")
                    .map(PathBuf::from)
                    .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cargo")))
                    .map(|home| home.join("cudaforge"))
            })
            .context("set CUDAFORGE_HOME to select a cubin cache directory")?;
        Self::new(
            executable,
            root.join("clumsy-cubins-v1"),
            job_limit(std::env::var_os("CLUMSY_PTXAS_JOBS").as_deref()),
        )
    }

    fn new(executable: OsString, root: PathBuf, jobs: usize) -> Result<Self> {
        let version = Command::new(&executable)
            .arg("--version")
            .output()
            .context("query ptxas version")?;
        ensure!(
            version.status.success(),
            "ptxas --version failed: {}",
            clumsy_simd::utf8::from_utf8_lossy(&version.stderr)
        );
        let split_compile = Command::new(&executable).arg("--help").output().is_ok_and(|help| {
            help.status.success()
                && [&help.stdout, &help.stderr].into_iter().any(|text| {
                    text.split(|byte| byte.is_ascii_whitespace())
                        .any(|word| word == b"--split-compile")
                })
        });
        let identity = hash(&[
            executable.as_encoded_bytes(),
            &version.stdout,
            &version.stderr,
            b"ptx-profile-v2",
        ]);
        Ok(Self {
            executable,
            root,
            identity,
            split_compile,
            jobs,
        })
    }

    pub(super) fn compile(&self, ptx: &str, sm: u32) -> Result<Image> {
        let module = PtxModule::parse(ptx).map_err(anyhow::Error::msg)?;
        let source = module.source();
        let arch = std::format!("sm_{sm}");
        let mut flags = module.header().ptxas_flags().to_vec();
        let split_flag;
        if self.split_compile {
            split_flag = std::format!("--split-compile={}", self.jobs);
            flags.push(&split_flag);
        }
        let key = hash(&[
            b"clumsy-cubin-v1",
            source.as_bytes(),
            arch.as_bytes(),
            self.identity.as_bytes(),
            flags.join(" ").as_bytes(),
        ]);
        let directory = self.root.join(key);
        fs::create_dir_all(&directory)
            .context("create cubin cache directory")
            .context(AssemblyUnavailable)?;
        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(directory.join("lock"))
            .context(AssemblyUnavailable)?;
        // Per-content-key locking: separate families compile concurrently, while
        // identical requests across threads/processes cannot publish partial files.
        lock.lock()
            .context("lock cubin cache entry")
            .context(AssemblyUnavailable)?;
        let input = directory.join("source.ptx");
        let output = directory.join("module.cubin");
        let checksum = directory.join("image.sha256");
        if fs::read(&input).ok().as_deref() != Some(source.as_bytes()) {
            fs::write(&input, source).context(AssemblyUnavailable)?;
        }
        let mut cache = BuildCache::load(&directory);
        if !cache.needs_rebuild(&input, &output, &arch, &self.identity, "")
            && let (Ok(bytes), Ok(digest)) = (fs::read(&output), fs::read_to_string(&checksum))
            && bytes.starts_with(b"\x7fELF")
            && digest == hash(&[&bytes])
        {
            return Ok(Image { bytes, cached: true });
        }
        let temporary = directory.join("module.cubin.tmp");
        let result = Command::new(&self.executable)
            .args(flags)
            .arg(std::format!("-arch={arch}"))
            .arg(&input)
            .arg("-o")
            .arg(&temporary)
            .output()
            .context("assemble PTX with ptxas")
            .context(AssemblyUnavailable)?;
        if !result.status.success() {
            let _ = fs::remove_file(&temporary);
            return Err(anyhow::anyhow!(
                "ptxas {}: {}",
                result.status,
                clumsy_simd::utf8::from_utf8_lossy(&result.stderr)
            )
            .context(AssemblyUnavailable));
        }
        let bytes = fs::read(&temporary).context("read compiled cubin")?;
        // Do not publish malformed output, even if the assembler exited successfully.
        if !bytes.starts_with(b"\x7fELF") {
            let _ = fs::remove_file(&temporary);
            anyhow::bail!("ptxas produced a non-ELF cubin");
        }
        fs::rename(&temporary, &output).context("publish complete cubin")?;
        fs::write(checksum, hash(&[&bytes])).context("write cubin cache checksum")?;
        cache.update(&input, &output, &arch, &self.identity, "")?;
        cache.save(&directory)?;
        Ok(Image { bytes, cached: false })
    }
}
