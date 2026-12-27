//! Bundle typed BF16 conversions and link device helpers and vendor bitcode.
use std::{
    env,
    fs,
    path::{
        Path,
        PathBuf,
    },
    process::Command,
};

use clumsy_rustflags::{
    CodegenFlags,
    TargetProfile,
};

#[allow(dead_code, reason = "Rust callers read the codes; the generator reads the tables")]
#[path = "src/memory/atomic/codes.rs"]
mod atomic_codes;
#[path = "build/atomic_ir.rs"]
mod atomic_ir;

fn variable(name: &str) -> Option<std::ffi::OsString> {
    println!("cargo::rerun-if-env-changed={name}");
    env::var_os(name)
}
// First nonempty SDK root wins; an invalid explicit root is not skipped.
fn sdk_root(variables: &[&str], fallback: &str) -> PathBuf {
    variables
        .iter()
        .find_map(|name| variable(name).filter(|value| !value.is_empty()).map(PathBuf::from))
        .unwrap_or_else(|| fallback.into())
}
fn rustc_output(args: &[&str]) -> String {
    let result = Command::new(env::var_os("RUSTC").unwrap())
        .args(args)
        .output()
        .expect("run Cargo's rustc");
    assert!(
        result.status.success(),
        "rustc {args:?}: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    String::from_utf8(result.stdout).expect("UTF-8 rustc output")
}

fn llvm_tools() -> PathBuf {
    Path::new(rustc_output(&["--print", "sysroot"]).trim())
        .join("lib/rustlib")
        .join(env::var_os("HOST").unwrap())
        .join("bin")
}

fn run_llvm(bin: &Path, tool: &str, args: &[&str], input: &Path, output: &Path) {
    let exe = bin.join(format!("{tool}{}", env::consts::EXE_SUFFIX));
    let mut cmd = Command::new(&exe);
    cmd.args(args);
    if tool == "llvm-ar" {
        cmd.arg(output).arg(input);
    } else {
        cmd.arg(input).arg("-o").arg(output);
    }
    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("cannot run {}: {e}; install rustup component llvm-tools", exe.display()));
    assert!(status.success(), "{cmd:?} failed: {status}");
}

fn cpu_codegen_args(target: &str) -> Vec<String> {
    // Rust target names need not be LLVM triples (e.g. riscv64gc), and the triple
    // alone doesn't say whether floating arguments use integer or FP registers.
    // These target-spec fields are single-line LLVM identifiers / feature lists.
    let spec = rustc_output(&["--target", target, "-Zunstable-options", "--print", "target-spec-json"]);
    let field = |key: &str| {
        spec.lines().find_map(|line| {
            let (name, value) = line.trim().split_once(':')?;
            (name.trim_matches('"') == key).then(|| value.trim().trim_end_matches(',').trim_matches('"'))
        })
    };
    let mut args = vec![format!("-mtriple={}", field("llvm-target").expect("rustc LLVM triple"))];
    for (key, flag) in [
        ("cpu", "-mcpu"),
        ("features", "-mattr"),
        ("llvm-abiname", "-target-abi"),
        ("llvm-floatabi", "-float-abi"),
    ] {
        if let Some(value) = field(key) {
            args.push(format!("{flag}={value}"));
        }
    }
    args
}

fn bfloat(out: &Path, bin: &Path, device: bool) -> Option<PathBuf> {
    let input = Path::new("llvm/bfloat.ll");
    println!("cargo::rerun-if-changed={}", input.display());
    let target = env::var("TARGET").unwrap();
    if device {
        // Give the device bitcode linker's IR module the matching triple and layout.
        let bc = out.join("clumsy_bfloat.bc");
        run_llvm(
            bin,
            "opt",
            &[&format!("-mtriple={target}"), "-passes=no-op-module"],
            input,
            &bc,
        );
        Some(bc)
    } else {
        // Bundle native code so downstream applications need neither a bitcode-aware
        // host linker nor LTO. Compile for the target baseline, not the build machine.
        let obj = out.join("clumsy_bfloat.o");
        let target_args = cpu_codegen_args(&target);
        let mut args: Vec<_> = target_args.iter().map(String::as_str).collect();
        args.extend(["-O3", "-filetype=obj", "-relocation-model=pic"]);
        run_llvm(bin, "llc", &args, input, &obj);
        let lib = if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
            "clumsy_bfloat.lib"
        } else {
            "libclumsy_bfloat.a"
        };
        let lib = out.join(lib);
        // Rust's `llvm-ar` for a `windows-gnullvm` host updates an archive but fails
        // to create one, so that host starts from an empty archive.
        if cfg!(all(windows, target_env = "gnu", target_abi = "llvm")) && !lib.exists() {
            fs::write(&lib, "!<arch>\n").unwrap();
        }
        run_llvm(bin, "llvm-ar", &["crs"], &obj, &lib);
        println!("cargo::rustc-link-search=native={}", out.display());
        println!("cargo::rustc-link-lib=static=clumsy_bfloat");
        None
    }
}
/// Generate and assemble the atomic leaves `src/memory/atomic.rs` declares.
fn atomic_leaves(out: &Path, bin: &Path, target: &atomic_ir::Target) -> PathBuf {
    for source in ["build/atomic_ir.rs", "src/memory/atomic/codes.rs"] {
        println!("cargo::rerun-if-changed={source}");
    }
    let ir = out.join("clumsy_atomic.ll");
    fs::write(&ir, atomic_ir::generate(target)).unwrap();
    // As for bfloat: the device link's IR module gets the matching triple and
    // layout. The leaves name no processor or features, so they inline only into
    // callers whose features match the device link's; the AMD wave flags of
    // xtask and the Cargo config reach both.
    let bc = out.join("clumsy_atomic.bc");
    run_llvm(
        bin,
        "opt",
        &[&format!("-mtriple={}", target.triple), "-passes=no-op-module"],
        &ir,
        &bc,
    );
    bc
}
fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(clumsy_noalias_plugin)");
    let alloc = env::var_os("CARGO_FEATURE_ALLOC").is_some();
    let target = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let portable = match variable("CLUMSY_CUDA_PORTABLE").as_deref() {
        None => false,
        Some(v) if v == "0" => false,
        Some(v) if v == "1" => true,
        _ => panic!("CLUMSY_CUDA_PORTABLE must be 0 or 1"),
    };
    if portable {
        for key in [
            "CLUMSY_LIBDEVICE",
            "PTXAS",
            "NVCC",
            "CUDA_HOME",
            "CUDA_PATH",
            "CUDA_ROOT",
            "CUDA_TOOLKIT_ROOT_DIR",
        ] {
            assert!(
                variable(key).is_none(),
                "CLUMSY_CUDA_PORTABLE=1 conflicts with {key}; unset the NVIDIA SDK override"
            );
        }
        assert!(
            variable("CLUMSY_CUDA_PORTABLE_MATH").is_none_or(|v| v == "1"),
            "CLUMSY_CUDA_PORTABLE=1 requires portable NVPTX math"
        );
    }
    // Cargo can enable vendor-math for a dual-backend consumer. Resolve it for
    // this device once, so Rust calls and linked bitcode cannot disagree.
    let math = env::var_os("CARGO_FEATURE_VENDOR_MATH").is_some()
        && match target.as_str() {
            "nvptx64" if portable => false,
            "nvptx64" => match variable("CLUMSY_CUDA_PORTABLE_MATH").as_deref() {
                None => true,
                Some(v) if v == "0" => true,
                Some(v) if v == "1" => false,
                _ => panic!("CLUMSY_CUDA_PORTABLE_MATH must be 0 or 1"),
            },
            "amdgpu" => true,
            _ => false,
        };
    println!("cargo::rustc-check-cfg=cfg(clumsy_vendor_math)");
    if math {
        println!("cargo::rustc-cfg=clumsy_vendor_math");
    }
    if matches!(target.as_str(), "nvptx64" | "amdgpu")
        && let Some(plugin) = variable("CLUMSY_NATIVE_PLUGIN")
    {
        println!("cargo::rerun-if-changed={}", Path::new(&plugin).display());
    }
    // Only a device compilation reads its flags; host flags stay opaque.
    let device_flags = || {
        variable("CARGO_ENCODED_RUSTFLAGS")
            .unwrap_or_default()
            .into_string()
            .expect("UTF-8 Rust flags")
    };
    let encoded = if matches!(target.as_str(), "nvptx64" | "amdgpu") {
        device_flags()
    } else {
        String::new()
    };
    let features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let profile = TargetProfile::from_rustflags(
        &target,
        &encoded,
        &features,
        env::var_os("CARGO_CFG_CLUMSY_SPIRV").is_some(),
    );
    print!("{}", profile.emit_cfgs());
    if target == "nvptx64" {
        let encoded = device_flags();
        let flags = CodegenFlags::from_encoded(&encoded);
        if let Err(error) = flags.nvptx_cpu() {
            panic!("{error}");
        }
        // Every minimum up to the level the flags leave enabled holds. Flags
        // that leave none enabled hand the choice to the compiler, where the
        // gates cannot follow it, so they stop the build as a missing processor
        // does.
        flags.ptx_level().unwrap_or_else(|| {
            panic!(
                "NVPTX device code needs an explicit PTX level, `-C target-feature=+ptx<NN>` \
                 (`+ptx88` is PTX 8.8), but the rustflags leave none enabled. The level \
                 decides which instructions clumsy-compute emits, and the one the compiler \
                 would pick for the processor is not visible to this build. Name a level \
                 beside `-C target-cpu` in the [target.nvptx64-nvidia-cuda] rustflags, and \
                 check that no later flag turns it off: \
                 CARGO_TARGET_NVPTX64_NVIDIA_CUDA_RUSTFLAGS is appended to that block, so a \
                 `-ptx<NN>` there wins. Or build with `cargo xtask cuda`."
            )
        });
    }
    if matches!(target.as_str(), "nvptx64" | "amdgpu") {
        let encoded = device_flags();
        let flags = CodegenFlags::from_encoded(&encoded);
        let cpu = flags
            .target_cpu()
            .expect("device image manifest requires an explicit target-cpu; use cargo xtask cuda or amdgpu");
        let (ptx, wave) = if target == "nvptx64" {
            (flags.ptx_level(), 32)
        } else {
            assert!(cpu.starts_with("gfx"), "AMD image manifest requires a gfx target-cpu");
            let wave64 = flags
                .amdgpu_wave64()
                .expect("AMD image manifest requires one explicit wavefront size; use cargo xtask amdgpu");
            (None, if wave64 { 64 } else { 32 })
        };
        // Record rustc's cfg inventory, including CPU-implied features. The
        // separate PTX field records the level explicitly enabled by rustflags.
        let target_features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
        let compute_features = env::var("CARGO_CFG_FEATURE").expect("Cargo's exact activated feature names");
        let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
        fs::write(out.join("image_manifest.rs"), format!(
            "const COMPILED_CPU: &str = {cpu:?};\nconst COMPILED_PTX: Option<u32> = {ptx:?};\nconst COMPILED_WAVE: u8 = {wave};\nconst COMPILED_TARGET_FEATURES: &str = {target_features:?};\nconst COMPILED_COMPUTE_FEATURES: &str = {compute_features:?};\n"
        )).expect("write image compile facts");
    }
    let spirv = env::var_os("CARGO_CFG_CLUMSY_SPIRV").is_some();
    assert!(
        !spirv || target == "wasm32",
        "clumsy_spirv requires the wasm32 LLVM donor target"
    );
    // LLVM cannot lower bfloat casts to WebAssembly. The shader donor still
    // needs the bitcode link inputs below, not a WebAssembly object.
    if target == "wasm32" && !spirv {
        return;
    }
    let mut libraries = match target.as_str() {
        "nvptx64" if math => {
            let override_path = variable("CLUMSY_LIBDEVICE");
            let cuda = sdk_root(
                &["CUDA_HOME", "CUDA_PATH", "CUDA_ROOT", "CUDA_TOOLKIT_ROOT_DIR"],
                "/usr/local/cuda",
            );
            vec![
                override_path
                    .map(PathBuf::from)
                    .unwrap_or_else(|| cuda.join("nvvm/libdevice/libdevice.10.bc")),
            ]
        }
        "nvptx64" => vec![],
        "amdgpu" if math || alloc => {
            let override_path = variable("CLUMSY_ROCM_BITCODE");
            let rocm = sdk_root(&["ROCM_HOME", "ROCM_PATH", "HIP_PATH"], "/opt/rocm");
            let root = override_path
                .map(PathBuf::from)
                .unwrap_or_else(|| rocm.join("amdgcn/bitcode"));
            let encoded = device_flags();
            let flags = CodegenFlags::from_encoded(&encoded);
            assert!(
                flags.linker_plugin_lto(),
                "HIP alloc/vendor-math requires device linker LTO; use cargo xtask amdgpu or amdgpu"
            );
            let gpu = flags
                .amdgpu_cpu()
                .expect("HIP device libraries require an explicit gfx target-cpu");
            let mut libraries = vec![root.join(format!("oclc_isa_version_{gpu}.bc"))];
            if math {
                libraries.extend(
                    ["ocml.bc", "oclc_finite_only_off.bc", "oclc_unsafe_math_off.bc"].map(|name| root.join(name)),
                );
            }
            if alloc {
                let wave64 = flags.amdgpu_wave64().expect(
                    "HIP alloc requires exactly one of the wavefrontsize32 and wavefrontsize64 target features",
                );
                // The supported LLVM toolchain emits HSA code object v6.
                libraries.extend(
                    [
                        "ockl.bc",
                        "oclc_abi_version_600.bc",
                        if wave64 {
                            "oclc_wavefrontsize64_on.bc"
                        } else {
                            "oclc_wavefrontsize64_off.bc"
                        },
                    ]
                    .map(|name| root.join(name)),
                );
            }
            libraries
        }
        _ => vec![],
    };
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    for path in &libraries {
        println!("cargo::rerun-if-changed={}", path.display());
    }
    let bin = llvm_tools();
    if let Some(bc) = bfloat(&out, &bin, matches!(&*target, "nvptx64" | "amdgpu") || spirv) {
        libraries.push(bc);
    } else {
        return;
    }
    if target == "nvptx64" {
        let src = Path::new("llvm/clumsy_nvptx.ll");
        println!("cargo::rerun-if-changed={}", src.display());
        let bc = out.join("clumsy_nvptx.bc");
        run_llvm(&bin, "llvm-as", &[], src, &bc);
        libraries.push(bc);
        libraries.push(atomic_leaves(&out, &bin, &atomic_ir::NVPTX));
    } else if target == "amdgpu" {
        let device_local = env::var_os("CARGO_CFG_CLUMSY_AMDGPU_PLUGIN").is_some();
        libraries.push(atomic_leaves(&out, &bin, &atomic_ir::amdgpu(device_local)));
    } else if spirv {
        let src = Path::new("llvm/clumsy_spirv.ll");
        println!("cargo::rerun-if-changed={}", src.display());
        let bc = out.join("clumsy_spirv.bc");
        run_llvm(&bin, "llvm-as", &[], src, &bc);
        libraries.push(bc);
    }
    let libraries: Vec<_> = libraries.into_iter().map(|path| {
        path.canonicalize().unwrap_or_else(|error|panic!("device libraries: cannot read {}: {error}; set CLUMSY_LIBDEVICE or CUDA_HOME/CUDA_PATH/CUDA_ROOT/CUDA_TOOLKIT_ROOT_DIR, or CLUMSY_ROCM_BITCODE or ROCM_HOME/ROCM_PATH/HIP_PATH",path.display()))
    }).collect();
    let mut source = String::new();
    for path in &libraries {
        source.push_str(&format!(
            "#[link(name={:?},kind=\"link-arg\")]\nunsafe extern \"C\" {{}}\n",
            path.to_str().expect("UTF-8 device library path")
        ));
    }
    fs::write(out.join("device-link.rs"), source).unwrap();
    // `--emit=llvm-bc` bypasses native linking, so its artifact builder consumes
    // the same declared inputs explicitly. Cargo's build-script-executed JSON
    // supplies OUT_DIR; no generated-IR parsing or build-directory glob is needed.
    let manifest = serde_json::json!({
        "version": 1,
        "target": env::var("TARGET").unwrap(),
        "libraries": libraries,
    });
    fs::write(
        out.join("device-libraries.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();
}
