#![cfg(feature = "cli")]
use std::process::Command;

#[test]
fn print_config_needs_no_compiler_or_hardware_probe() {
    let output = Command::new(env!("CARGO_BIN_EXE_clumsy-kernels-artifact"))
        .args(["print-config", "--sm", "89", "--ptx", "8.8"])
        .env("CARGO", "/clumsy/nonexistent-cargo")
        .env("RUSTC", "/clumsy/nonexistent-rustc")
        .env("PATH", "")
        .env("CUDA_VISIBLE_DEVICES", "")
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    assert!(output.stderr.is_empty(), "{output:?}");
    let config = String::from_utf8(output.stdout).unwrap();
    assert!(config.starts_with("[unstable]\nbindeps = true\n"));
    assert!(config.contains("[target.nvptx64-nvidia-cuda]"));
    assert!(config.contains("\"target-cpu=sm_89\""));
    assert!(config.contains("\"target-feature=+ptx88\""));
    assert!(config.contains("\"panic=abort\""));
}

#[test]
fn rocm_arch_environment_is_a_fallback_not_an_override() {
    let command = || {
        let mut c = Command::new(env!("CARGO_BIN_EXE_clumsy-kernels-artifact"));
        c.args(["build-hsa", "--manifest-path", "/clumsy/nonexistent-kernel/Cargo.toml"])
            .env_remove("OUT_DIR")
            .env_remove("PYTORCH_ROCM_ARCH");
        c
    };
    let missing = command().output().unwrap();
    assert!(!missing.status.success());
    assert!(clumsy_simd::utf8::from_utf8_lossy(&missing.stderr).contains("--gpu"));
    let listed = command().env("PYTORCH_ROCM_ARCH", "gfx1201;gfx1036").output().unwrap();
    assert!(clumsy_simd::utf8::from_utf8_lossy(&listed.stderr).contains("resolve --manifest-path"));
    let invalid = command().env("PYTORCH_ROCM_ARCH", "sm_89").output().unwrap();
    assert!(clumsy_simd::utf8::from_utf8_lossy(&invalid.stderr).contains("expected an AMD gfx processor"));
    let explicit = command()
        .env("PYTORCH_ROCM_ARCH", "sm_89")
        .args(["--gpu", "gfx1201"])
        .output()
        .unwrap();
    assert!(clumsy_simd::utf8::from_utf8_lossy(&explicit.stderr).contains("resolve --manifest-path"));
}
