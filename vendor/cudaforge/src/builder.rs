//! Main kernel builder implementation

use crate::cache::{
    compiler_fingerprint, global_cache_root, BuildIdentity, BuildInput, CacheEntry,
    CachedLibrary,
};
use crate::compute_cap::ComputeCapability;
use crate::dependency::DependencyManager;
use crate::error::{Error, Result};
use crate::hash::{hash_args, hash_paths, BuildCache};
use crate::parallel::ParallelConfig;
use crate::source::SourceSelector;
use crate::toolkit::{select_ccbin, select_executable, CudaToolkit, SelectedExecutable};

use rayon::prelude::*;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};

const MAX_CACHE_INPUT_RETRIES: usize = 3;

/// Main builder for CUDA kernel compilation
#[derive(Debug)]
pub struct KernelBuilder {
    /// CUDA toolkit configuration
    toolkit: Option<CudaToolkit>,
    /// NVCC path selected before canonical resolution
    toolkit_selector: Option<SelectedExecutable>,
    /// Invalid explicit CUDA toolkit configuration
    toolkit_error: Option<String>,
    /// Compute capability configuration
    compute_cap: ComputeCapability,
    /// Source file selection
    sources: SourceSelector,
    /// External dependencies
    dependencies: DependencyManager,
    /// Parallel build configuration
    parallel: ParallelConfig,
    /// Output directory
    out_dir: PathBuf,
    /// Extra nvcc arguments
    extra_args: Vec<String>,
    /// Whether to use incremental builds
    incremental: bool,
}

impl Default for KernelBuilder {
    fn default() -> Self {
        let out_dir = std::env::var("OUT_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("target/debug"));

        Self {
            toolkit: None,
            toolkit_selector: None,
            toolkit_error: None,
            compute_cap: ComputeCapability::default(),
            sources: SourceSelector::default(),
            dependencies: DependencyManager::default(),
            parallel: ParallelConfig::default(),
            out_dir,
            extra_args: Vec::new(),
            incremental: true,
        }
    }
}

impl KernelBuilder {
    /// Create a new kernel builder with default settings
    pub fn new() -> Self {
        Self::default()
    }

    // ========== Source Selection ==========

    /// Add a directory to search for .cu files (recursive)
    pub fn source_dir<P: AsRef<Path>>(mut self, dir: P) -> Self {
        self.sources = self.sources.add_directory(dir);
        self
    }

    /// Add specific kernel files
    pub fn source_files<I, P>(mut self, files: I) -> Self
    where
        I: IntoIterator<Item = P>,
        P: AsRef<Path>,
    {
        self.sources = self.sources.add_files(files);
        self
    }

    /// Add kernel files matching a glob pattern
    pub fn source_glob(mut self, pattern: &str) -> Self {
        self.sources = self.sources.add_glob(pattern);
        self
    }

    /// Exclude files matching patterns
    pub fn exclude(mut self, patterns: &[&str]) -> Self {
        self.sources = self.sources.exclude(patterns);
        self
    }

    /// Add paths to watch for changes (headers, etc.)
    pub fn watch<I, P>(mut self, paths: I) -> Self
    where
        I: IntoIterator<Item = P>,
        P: AsRef<Path>,
    {
        self.sources = self.sources.watch(paths);
        self
    }

    // ========== Compute Capability ==========

    /// Set the default compute capability (numeric, auto-selects 'a' suffix for sm_90+)
    pub fn compute_cap(mut self, cap: usize) -> Self {
        self.compute_cap = self.compute_cap.with_default(cap);
        self
    }

    /// Set the default compute capability with explicit arch string (e.g., "90a", "100a", "80")
    ///
    /// Use this when you need explicit control over the architecture suffix.
    pub fn compute_cap_arch(mut self, arch: &str) -> Self {
        self.compute_cap = self.compute_cap.with_default_arch(arch);
        self
    }

    /// Set compute cap override for specific kernels (numeric)
    ///
    /// Pattern can use wildcards: "sm90_*.cu", "*_hopper.cu"
    pub fn with_compute_override(mut self, pattern: &str, cap: usize) -> Self {
        self.compute_cap = self.compute_cap.with_override(pattern, cap);
        self
    }

    /// Set compute cap override with explicit arch string (e.g., "90a", "100a")
    pub fn with_compute_override_arch(mut self, pattern: &str, arch: &str) -> Self {
        self.compute_cap = self.compute_cap.with_override_arch(pattern, arch);
        self
    }

    /// Get the current default compute capability (base number only)
    pub fn get_compute_cap(&self) -> Option<usize> {
        self.compute_cap.get_default().ok().map(|a| a.base)
    }

    /// Set compute capability (mutable reference version)
    pub fn set_compute_cap(&mut self, cap: usize) {
        self.compute_cap = ComputeCapability::new().with_default(cap);
    }

    /// Require explicit compute capability (fail fast if not set)
    ///
    /// Use this for Docker builds or CI environments where nvidia-smi is unavailable.
    /// The build will fail immediately if CUDA_COMPUTE_CAP is not set and no
    /// compute capability was explicitly configured via `.compute_cap()`.
    ///
    /// # Example
    /// ```no_run
    /// use cudaforge::KernelBuilder;
    ///
    /// // For Docker builds, require explicit compute cap
    /// KernelBuilder::new()
    ///     .require_explicit_compute_cap()?  // Fails if CUDA_COMPUTE_CAP not set
    ///     .source_dir("src/kernels")
    ///     .build_lib("libkernels.a")?;
    /// # Ok::<(), cudaforge::Error>(())
    /// ```
    pub fn require_explicit_compute_cap(self) -> Result<Self> {
        // Check if compute cap is already set
        if self.compute_cap.get_default().is_ok() {
            return Ok(self);
        }

        // Check environment variable
        if std::env::var("CUDA_COMPUTE_CAP").is_ok() {
            return Ok(self);
        }

        Err(Error::ComputeCapDetectionFailed(
            "Explicit compute capability required but not set. \
            Either call .compute_cap(N) on the builder or set CUDA_COMPUTE_CAP environment variable. \
            This is required for Docker builds where nvidia-smi is unavailable.".to_string()
        ))
    }

    // ========== External Dependencies ==========

    /// Add CUTLASS dependency
    pub fn with_cutlass(mut self, commit: Option<&str>) -> Self {
        self.dependencies = self.dependencies.with_cutlass(commit);
        self
    }

    /// Add a custom git dependency
    /// If `recurse_submodules` is false, clone/fetch adds --no-recurse-submodules.
    pub fn with_git_dependency(
        mut self,
        name: &str,
        repo: &str,
        commit: &str,
        include_paths: Vec<&str>,
        extra_paths: Vec<&str>,
        recurse_submodules: bool,
    ) -> Self {
        self.dependencies = self.dependencies.with_git_dependency(
            name,
            repo,
            commit,
            include_paths,
            extra_paths,
            recurse_submodules,
        );
        self
    }

    /// Fetch a configured git dependency and return its checkout root.
    pub fn fetch_git_dependency(&self, name: &str) -> Result<PathBuf> {
        self.dependencies.fetch_dependency(name, &self.out_dir)
    }

    /// Add a local include path
    pub fn include_path<P: Into<PathBuf>>(mut self, path: P) -> Self {
        self.dependencies = self.dependencies.with_local_include(path);
        self
    }

    // ========== Parallel Configuration ==========

    /// Set the percentage of available threads to use (0.0 - 1.0)
    pub fn thread_percentage(mut self, percentage: f32) -> Self {
        self.parallel = self.parallel.with_percentage(percentage);
        self
    }

    /// Set the maximum number of threads
    pub fn max_threads(mut self, max: usize) -> Self {
        self.parallel = self.parallel.with_max_threads(max);
        self
    }

    /// Set patterns for files that should use nvcc threads
    ///
    /// This replaces the default patterns ("flash_api", "cutlass").
    /// `num_nvcc_threads` controls the `--threads=N` argument passed to nvcc for matching files.
    pub fn nvcc_thread_patterns<S: AsRef<str>>(
        mut self,
        patterns: &[S],
        num_nvcc_threads: usize,
    ) -> Self {
        self.parallel = self
            .parallel
            .with_nvcc_thread_patterns(patterns, num_nvcc_threads);
        self
    }

    // ========== Build Configuration ==========

    /// Set the output directory
    pub fn out_dir<P: Into<PathBuf>>(mut self, dir: P) -> Self {
        self.out_dir = dir.into();
        self
    }

    /// Add an extra nvcc argument
    pub fn arg(mut self, arg: &str) -> Self {
        self.extra_args.push(arg.to_string());
        self
    }

    /// Add multiple extra nvcc arguments
    pub fn args<I, S>(mut self, args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        for arg in args {
            self.extra_args.push(arg.as_ref().to_string());
        }
        self
    }

    /// Disable incremental builds
    pub fn no_incremental(mut self) -> Self {
        self.incremental = false;
        self
    }

    /// Set explicit CUDA toolkit path
    ///
    /// Resolution errors are retained and returned by the next build operation
    /// rather than silently falling back to another toolkit.
    pub fn cuda_root<P: AsRef<Path>>(mut self, path: P) -> Self {
        let nvcc = path.as_ref().join("bin").join(if cfg!(target_os = "windows") {
            "nvcc.exe"
        } else {
            "nvcc"
        });
        match CudaToolkit::from_nvcc_path_with_selector(nvcc) {
            Ok((toolkit, selector)) => {
                self.toolkit = Some(toolkit);
                self.toolkit_selector = Some(selector);
                self.toolkit_error = None;
            }
            Err(error) => {
                self.toolkit = None;
                self.toolkit_selector = None;
                self.toolkit_error = Some(error.to_string());
            }
        }
        self
    }

    // ========== Build Methods ==========

    /// Build a static library from all kernel sources
    pub fn build_lib<P: Into<PathBuf>>(&self, out_file: P) -> Result<()> {
        let out_file = out_file.into();
        let (toolkit, nvcc) = self.detect_toolkit()?;
        let kernel_files = self.sources.resolve()?;
        let ccbin = std::env::var("NVCC_CCBIN").ok();
        let ccbin_tool = ccbin
            .as_deref()
            .and_then(|ccbin| select_ccbin(Path::new(ccbin)));
        self.emit_rerun_directives(
            &kernel_files,
            &nvcc,
            ccbin.as_deref().map(Path::new),
            ccbin_tool.as_ref(),
        );
        if kernel_files.is_empty() {
            println!("cargo:warning=No kernel files found");
            return Ok(());
        }
        let dep_args = self.dependencies.fetch_all(&self.out_dir)?;
        let target = std::env::var("TARGET").unwrap_or_default();
        let inputs =
            self.prepare_build_inputs(&kernel_files, &dep_args, &target, ccbin.as_deref())?;
        self.build_lib_prepared(
            &self.out_dir,
            &out_file,
            &toolkit,
            ccbin.as_deref(),
            &inputs,
        )
    }

    /// Build or reuse a profile-independent static library in the global Cudaforge cache.
    ///
    /// The cache key includes CUDA sources, watched paths, per-source compiler
    /// arguments, target architecture, verified dependency checkout contents, and
    /// compiler contents. Inputs are rechecked under the cache lock and after
    /// compilation. A complete library is published by atomically renaming a locked
    /// staging directory, so interrupted or concurrent builds never expose partial
    /// objects or archives.
    ///
    /// If `NVCC_CCBIN` is set, it must resolve to a compiler executable rather
    /// than a compiler directory so its contents can be fingerprinted exactly.
    pub fn build_cached_lib(
        &self,
        namespace: &str,
        library_name: &str,
    ) -> Result<CachedLibrary> {
        let cache_root = global_cache_root()?;
        let (toolkit, nvcc) = self.detect_toolkit()?;
        let kernel_files = self.sources.resolve()?;
        let ccbin = std::env::var("NVCC_CCBIN").ok();
        let ccbin_tool = ccbin
            .as_deref()
            .map(|ccbin| {
                select_executable(Path::new(ccbin)).ok_or_else(|| {
                    Error::InvalidConfig(format!(
                        "NVCC_CCBIN must resolve to a compiler executable for cached builds: {ccbin}"
                    ))
                })
            })
            .transpose()?;
        self.emit_rerun_directives(
            &kernel_files,
            &nvcc,
            ccbin.as_deref().map(Path::new),
            ccbin_tool.as_ref(),
        );
        if kernel_files.is_empty() {
            return Err(Error::InvalidConfig(
                "cannot cache a library with no kernel sources".to_string(),
            ));
        }

        let target = std::env::var("TARGET").unwrap_or_default();
        let prepare_inputs = || -> Result<(Vec<BuildInput>, Vec<String>)> {
            let dependencies = self.dependencies.fetch_all_for_cache(&cache_root)?;
            let kernel_files = self.sources.resolve()?;
            if kernel_files.is_empty() {
                return Err(Error::InvalidConfig(
                    "cannot cache a library with no kernel sources".to_string(),
                ));
            }
            let inputs = self.prepare_build_inputs(
                &kernel_files,
                &dependencies.include_args,
                &target,
                ccbin.as_deref(),
            )?;
            Ok((inputs, dependencies.identity))
        };
        let key_for = |inputs: &[BuildInput], dependency_identity: &[String]| {
            BuildIdentity {
                namespace,
                library_name,
                toolkit: &toolkit,
                ccbin: ccbin.as_deref(),
                target: &target,
                dependency_identity,
                inputs,
                watch_paths: self.sources.watch_paths(),
            }
            .key()
        };

        for _ in 0..MAX_CACHE_INPUT_RETRIES {
            let (inputs, dependency_identity) = prepare_inputs()?;
            let key = key_for(&inputs, &dependency_identity)?;
            let entry =
                CacheEntry::new(&cache_root, namespace, key.clone(), library_name, &target)?;
            let _lock = entry.lock()?;
            let (inputs, dependency_identity) = prepare_inputs()?;
            if key_for(&inputs, &dependency_identity)? != key {
                continue;
            }
            if let Some(library) = entry.completed_library()? {
                let (current_inputs, current_dependency_identity) = prepare_inputs()?;
                if key_for(&current_inputs, &current_dependency_identity)? == key {
                    println!(
                        "cargo:warning=Using cached CUDA library at {}",
                        library.archive_path().display()
                    );
                    return Ok(library);
                }
                continue;
            }

            let staging = entry.staging()?;
            let out_file = entry.archive_path_in(staging.path());
            if let Err(error) =
                self.build_lib_prepared(
                    staging.path(),
                    &out_file,
                    &toolkit,
                    ccbin.as_deref(),
                    &inputs,
                )
            {
                let (current_inputs, current_dependency_identity) = prepare_inputs()?;
                if key_for(&current_inputs, &current_dependency_identity)? != key {
                    continue;
                }
                return Err(error);
            }
            let (current_inputs, current_dependency_identity) = prepare_inputs()?;
            if key_for(&current_inputs, &current_dependency_identity)? != key {
                continue;
            }
            return entry.publish(staging);
        }

        Err(Error::CacheError(format!(
            "CUDA inputs changed during {} cached build attempts",
            MAX_CACHE_INPUT_RETRIES
        )))
    }

    fn detect_toolkit(&self) -> Result<(CudaToolkit, SelectedExecutable)> {
        if let Some(error) = &self.toolkit_error {
            return Err(Error::InvalidConfig(format!(
                "invalid explicit CUDA root: {error}"
            )));
        }
        match &self.toolkit {
            Some(toolkit) => {
                let selector = self.toolkit_selector.clone().ok_or_else(|| {
                    Error::InvalidConfig(
                        "explicit CUDA toolkit is missing its selected NVCC path".to_string(),
                    )
                })?;
                Ok((toolkit.clone(), selector))
            }
            None => CudaToolkit::detect_with_selector(),
        }
    }

    fn emit_rerun_directives(
        &self,
        kernel_files: &[PathBuf],
        nvcc: &SelectedExecutable,
        ccbin_path: Option<&Path>,
        ccbin: Option<&SelectedExecutable>,
    ) {
        for path in self.sources.rerun_paths() {
            println!("cargo:rerun-if-changed={}", path.display());
        }
        for file in kernel_files {
            println!("cargo:rerun-if-changed={}", file.display());
        }
        for path in self.sources.watch_paths() {
            println!("cargo:rerun-if-changed={}", path.display());
        }
        Self::emit_tool_rerun_directives(nvcc);
        if let Some(ccbin) = ccbin {
            Self::emit_tool_rerun_directives(ccbin);
        } else if let Some(ccbin_path) = ccbin_path {
            println!("cargo:rerun-if-changed={}", ccbin_path.display());
            if ccbin_path.components().count() > 1 && !ccbin_path.is_dir() {
                if let Some(parent) = ccbin_path
                    .parent()
                    .filter(|parent| !parent.as_os_str().is_empty())
                {
                    println!("cargo:rerun-if-changed={}", parent.display());
                }
            }
        }
        println!("cargo:rerun-if-env-changed=CUDA_COMPUTE_CAP");
        println!("cargo:rerun-if-env-changed=NVCC");
        println!("cargo:rerun-if-env-changed=NVCC_CCBIN");
        println!("cargo:rerun-if-env-changed=PATH");
        println!("cargo:rerun-if-env-changed=PATHEXT");
        println!("cargo:rerun-if-env-changed=CUDA_HOME");
        println!("cargo:rerun-if-env-changed=CUDA_PATH");
        println!("cargo:rerun-if-env-changed=TARGET");
        println!("cargo:rerun-if-env-changed=CUDAFORGE_HOME");
        println!("cargo:rerun-if-env-changed=HOME");
        println!("cargo:rerun-if-env-changed=CARGO_HOME");
    }

    fn emit_tool_rerun_directives(executable: &SelectedExecutable) {
        for path in executable.rerun_paths() {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }

    fn prepare_build_inputs(
        &self,
        kernel_files: &[PathBuf],
        dep_args: &[String],
        target: &str,
        ccbin: Option<&str>,
    ) -> Result<Vec<BuildInput>> {
        kernel_files
            .iter()
            .map(|kernel_file| {
                let filename = kernel_file
                    .file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or("");
                let gpu_arch = self.compute_cap.get_for_file(filename)?;
                let arguments =
                    self.compile_arguments(kernel_file, dep_args, target, ccbin);
                Ok(BuildInput {
                    path: kernel_file.clone(),
                    gpu_arch,
                    arguments,
                })
            })
            .collect()
    }

    fn compile_arguments(
        &self,
        kernel_file: &Path,
        dep_args: &[String],
        target: &str,
        ccbin: Option<&str>,
    ) -> Vec<String> {
        let mut arguments = vec![
            "--default-stream".to_string(),
            "per-thread".to_string(),
        ];
        arguments.extend_from_slice(&self.extra_args);
        arguments.extend_from_slice(dep_args);
        if self.dependencies.has_cutlass() {
            arguments.push("-DUSE_CUTLASS".to_string());
        }
        if let Some(ccbin) = ccbin {
            arguments.push("-allow-unsupported-compiler".to_string());
            arguments.push("-ccbin".to_string());
            arguments.push(ccbin.to_string());
        }
        if target.contains("msvc") {
            arguments.push("-D_USE_MATH_DEFINES".to_string());
        } else {
            arguments.push("-Xcompiler".to_string());
            arguments.push("-fPIC".to_string());
        }
        if let Some(threads) = self.parallel.nvcc_threads() {
            let path = kernel_file.to_string_lossy();
            if self.parallel.should_use_nvcc_threads(&path) {
                arguments.push(format!("--threads={threads}"));
            }
        }
        arguments
    }

    fn incremental_args_hash(arguments: &[String], compiler_identity: Option<&str>) -> String {
        let mut cache_arguments = arguments.to_vec();
        if let Some(compiler_identity) = compiler_identity {
            cache_arguments.push(format!(
                "cudaforge-compiler-fingerprint={compiler_identity}"
            ));
        }
        hash_args(&cache_arguments)
    }

    fn build_lib_prepared(
        &self,
        out_dir: &Path,
        out_file: &Path,
        toolkit: &CudaToolkit,
        ccbin: Option<&str>,
        inputs: &[BuildInput],
    ) -> Result<()> {
        let _ = self.parallel.init_thread_pool();
        println!(
            "cargo:warning=Using {} threads for compilation",
            self.parallel.thread_count()
        );
        std::fs::create_dir_all(out_dir)?;

        // Load build cache
        let mut cache = if self.incremental {
            BuildCache::load(out_dir)
        } else {
            BuildCache::default()
        };

        // Calculate watch hash for cache
        let watch_hash = hash_paths(self.sources.watch_paths());
        let compiler_identity = self
            .incremental
            .then(|| compiler_fingerprint(toolkit, ccbin))
            .transpose()?;

        // Determine which files need compilation
        let mut compile_jobs = Vec::new();
        let mut all_obj_files: Vec<PathBuf> = Vec::new();

        for input in inputs {
            // Generate unique object file name
            let obj_file = self.object_file_path(out_dir, &input.path);
            all_obj_files.push(obj_file.clone());
            let args_hash =
                Self::incremental_args_hash(&input.arguments, compiler_identity.as_deref());

            if self.incremental
                && !cache.needs_rebuild(
                    &input.path,
                    &obj_file,
                    &input.gpu_arch.to_nvcc_arch(),
                    &args_hash,
                    &watch_hash,
                )
            {
                continue;
            }

            compile_jobs.push((input, obj_file, args_hash));
        }

        if compile_jobs.is_empty() && out_file.exists() {
            println!("cargo:warning=All library kernels up-to-date, skipping compilation");
            return Ok(());
        }

        println!(
            "cargo:warning=Compiling {} of {} kernels",
            compile_jobs.len(),
            inputs.len()
        );

        // Compile in parallel
        let had_error = AtomicBool::new(false);

        compile_jobs.par_iter().try_for_each(
            |(input, obj_file, _args_hash)| -> Result<()> {
                if had_error.load(Ordering::Relaxed) {
                    return Ok(());
                }

                let gencode_arg = input.gpu_arch.to_gencode_arg();

                let mut command = Command::new(&toolkit.nvcc_path);
                command
                    .arg(&gencode_arg)
                    .arg("-c")
                    .arg("-o")
                    .arg(obj_file)
                    .args(&input.arguments)
                    .arg(&input.path);

                let output = command
                    .spawn()
                    .map_err(|e| Error::NvccNotFound(format!("Failed to spawn nvcc: {}", e)))?
                    .wait_with_output()
                    .map_err(|e| Error::CompilationFailed {
                        path: input.path.clone(),
                        message: e.to_string(),
                    })?;

                if !output.status.success() {
                    had_error.store(true, Ordering::Relaxed);
                    return Err(Error::CompilationFailed {
                        path: input.path.clone(),
                        message: format!(
                            "nvcc error:\n{}\n{}",
                            String::from_utf8_lossy(&output.stdout),
                            String::from_utf8_lossy(&output.stderr)
                        ),
                    });
                }

                Ok(())
            },
        )?;

        // Update cache for compiled files
        if self.incremental {
            for (input, obj_file, args_hash) in &compile_jobs {
                cache.update(
                    &input.path,
                    obj_file,
                    &input.gpu_arch.to_nvcc_arch(),
                    args_hash,
                    &watch_hash,
                )?;
            }
            cache.save(out_dir)?;
        }

        // Link into static library
        let mut command = Command::new(&toolkit.nvcc_path);
        command
            .arg("--lib")
            .arg("-o")
            .arg(out_file)
            .args(&all_obj_files);

        let output = command
            .spawn()
            .map_err(|e| Error::NvccNotFound(format!("Failed to spawn nvcc for linking: {}", e)))?
            .wait_with_output()
            .map_err(|e| Error::LinkingFailed(e.to_string()))?;

        if !output.status.success() {
            return Err(Error::LinkingFailed(format!(
                "nvcc linking error:\n{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            )));
        }

        Ok(())
    }

    /// Build PTX files from all kernel sources
    pub fn build_ptx(&self) -> Result<PtxOutput> {
        let (toolkit, nvcc) = self.detect_toolkit()?;

        let _ = self.parallel.init_thread_pool();
        std::fs::create_dir_all(&self.out_dir)?;

        let kernel_files = self.sources.resolve()?;
        let ccbin_env = std::env::var("NVCC_CCBIN").ok();
        let ccbin_tool = ccbin_env
            .as_deref()
            .and_then(|ccbin| select_ccbin(Path::new(ccbin)));
        self.emit_rerun_directives(
            &kernel_files,
            &nvcc,
            ccbin_env.as_deref().map(Path::new),
            ccbin_tool.as_ref(),
        );

        // Set CUDA include dir
        println!(
            "cargo:rustc-env=CUDA_INCLUDE_DIR={}",
            toolkit.include_dir.display()
        );

        let dep_args = self.dependencies.fetch_all(&self.out_dir)?;
        let nvcc_threads = self.parallel.nvcc_threads();
        let watch_hash = hash_paths(self.sources.watch_paths());
        let mut cache = BuildCache::load(&self.out_dir);
        let compiler_identity = self
            .incremental
            .then(|| compiler_fingerprint(&toolkit, ccbin_env.as_deref()))
            .transpose()?;

        let mut all_args = self.extra_args.clone();
        all_args.extend(dep_args.clone());
        let args_hash = Self::incremental_args_hash(&all_args, compiler_identity.as_deref());

        let mut compile_jobs = Vec::new();
        for kernel_file in &kernel_files {
            let filename = kernel_file
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("");
            let gpu_arch = self.compute_cap.get_for_file(filename)?;

            let output_file = self
                .out_dir
                .join(kernel_file.with_extension("ptx").file_name().unwrap());

            // Check if output is current using BuildCache
            if self.incremental
                && !cache.needs_rebuild(
                    kernel_file,
                    &output_file,
                    &gpu_arch.to_nvcc_arch(),
                    &args_hash,
                    &watch_hash,
                )
            {
                continue;
            }

            compile_jobs.push((kernel_file, output_file, gpu_arch));
        }

        if compile_jobs.is_empty() {
            println!("cargo:warning=All PTX kernels up-to-date, skipping compilation");
            return Ok(PtxOutput {
                paths: kernel_files,
                out_dir: self.out_dir.clone(),
            });
        }

        println!(
            "cargo:warning=Compiling {} of {} PTX kernels",
            compile_jobs.len(),
            kernel_files.len()
        );

        // Compile in parallel
        compile_jobs.par_iter().try_for_each(
            |(kernel_file, _output_file, gpu_arch)| -> Result<()> {
                let gencode_arg = gpu_arch.to_gencode_arg();

                let mut command = Command::new(&toolkit.nvcc_path);
                command
                    .arg(&gencode_arg)
                    .arg("--ptx")
                    .args(["--default-stream", "per-thread"])
                    .args(["--output-directory", &self.out_dir.to_string_lossy()]);

                for arg in &self.extra_args {
                    command.arg(arg);
                }
                for arg in &dep_args {
                    command.arg(arg);
                }
                if let Some(ccbin) = &ccbin_env {
                    command
                        .arg("-allow-unsupported-compiler")
                        .args(["-ccbin", ccbin]);
                }

                // Add nvcc threads for certain files
                if let Some(threads) = nvcc_threads {
                    let file_path = kernel_file.to_string_lossy();
                    if self.parallel.should_use_nvcc_threads(&file_path) {
                        command.arg(format!("--threads={}", threads));
                    }
                }

                command.arg(kernel_file);

                let output = command
                    .spawn()
                    .map_err(|e| Error::NvccNotFound(format!("Failed to spawn nvcc: {}", e)))?
                    .wait_with_output()
                    .map_err(|e| Error::CompilationFailed {
                        path: kernel_file.to_path_buf(),
                        message: e.to_string(),
                    })?;

                if !output.status.success() {
                    return Err(Error::CompilationFailed {
                        path: kernel_file.to_path_buf(),
                        message: format!(
                            "nvcc error:\n{}\n{}",
                            String::from_utf8_lossy(&output.stdout),
                            String::from_utf8_lossy(&output.stderr)
                        ),
                    });
                }

                Ok(())
            },
        )?;

        // Update cache for PTX files
        if self.incremental {
            for kernel_file in &kernel_files {
                let filename = kernel_file
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("");
                let gpu_arch = self.compute_cap.get_for_file(filename)?;
                let output_file = self
                    .out_dir
                    .join(kernel_file.with_extension("ptx").file_name().unwrap());

                cache.update(
                    kernel_file,
                    &output_file,
                    &gpu_arch.to_nvcc_arch(),
                    &args_hash,
                    &watch_hash,
                )?;
            }
            cache.save(&self.out_dir)?;
        }

        Ok(PtxOutput {
            paths: kernel_files,
            out_dir: self.out_dir.clone(),
        })
    }

    /// Generate unique object file path for a kernel
    fn object_file_path(&self, out_dir: &Path, kernel_file: &Path) -> PathBuf {
        let mut hasher = DefaultHasher::new();
        kernel_file.display().to_string().hash(&mut hasher);
        let hash = hasher.finish();

        let stem = kernel_file
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("kernel");

        out_dir.join(format!("{}-{:x}.o", stem, hash))
    }
}

/// Output from PTX compilation
pub struct PtxOutput {
    paths: Vec<PathBuf>,
    #[allow(dead_code)]
    out_dir: PathBuf,
}

impl PtxOutput {
    /// Write a Rust source file with `const` declarations for each PTX file
    pub fn write<P: AsRef<Path>>(&self, out: P) -> Result<()> {
        let mut file = std::fs::File::create(out.as_ref())?;

        for kernel_path in &self.paths {
            let name = kernel_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("KERNEL");

            writeln!(
                file,
                r#"pub const {}: &str = include_str!(concat!(env!("OUT_DIR"), "/{}.ptx"));"#,
                name.to_uppercase().replace(['.', '-'], "_"),
                name
            )?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::Duration;

    #[test]
    fn test_incremental_rebuild_on_header_change() {
        // Skip test if nvcc is not available (e.g. in some CI environments)
        if crate::toolkit::CudaToolkit::detect().is_err() {
            return;
        }

        // Use a semi-unique directory in the system temp folder
        let mut root = std::env::temp_dir();
        root.push(format!("cudaforge-test-{}", std::process::id()));

        // Ensure clean state
        if root.exists() {
            let _ = fs::remove_dir_all(&root);
        }
        fs::create_dir_all(&root).unwrap();

        let out_dir = root.join("out");
        let src_dir = root.join("src");
        fs::create_dir_all(&out_dir).unwrap();
        fs::create_dir_all(&src_dir).unwrap();

        let cu_file = src_dir.join("kernel.cu");
        let cuh_file = src_dir.join("header.cuh");
        let lib_file = out_dir.join("libkernels.a");

        // Create initial version
        fs::write(
            &cu_file,
            "#include \"header.cuh\"\nextern \"C\" __global__ void add() {}",
        )
        .unwrap();
        fs::write(&cuh_file, "// version 1").unwrap();

        let builder = KernelBuilder::new()
            .source_files(vec![&cu_file])
            .watch(vec![&cuh_file])
            .out_dir(&out_dir);

        // First build
        builder.build_lib(&lib_file).expect("First build failed");
        let mtime1 = fs::metadata(&lib_file)
            .expect("Lib file should exist")
            .modified()
            .unwrap();

        std::thread::sleep(Duration::from_millis(1100));

        // Modify the watched header
        fs::write(&cuh_file, "// version 2").unwrap();

        // Second build - should trigger recompilation
        builder.build_lib(&lib_file).expect("Second build failed");
        let mtime2 = fs::metadata(&lib_file)
            .expect("Lib file should exist after second build")
            .modified()
            .unwrap();

        let recompiled = mtime2 > mtime1;

        // Cleanup BEFORE assertion so we don't leave mess on failure
        let _ = fs::remove_dir_all(&root);

        assert!(
            recompiled,
            "Recompilation was NOT triggered by header change!"
        );
    }
}
