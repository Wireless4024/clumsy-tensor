//! Parse LLVM TableGen on the build host and generate the device ABI in OUT_DIR.
mod codegen;
use clumsy_rustflags::{
    CodegenFlags,
    capabilities::{
        AmdCapabilities,
        TargetCapabilities,
    },
};

/// LLVM's assembler resolves processor defaults and feature overrides. The same
/// integer WMMA mnemonic has incompatible two- and four-register operand ABIs.
fn i8_wmma_words(flags: &str, output: &std::path::Path) -> Result<u8, Box<dyn std::error::Error>> {
    use std::{
        path::Path,
        process::Command,
    };
    let flags = CodegenFlags::from_encoded(flags);
    let cpu = flags.target_cpu().unwrap_or("");
    let features: std::collections::BTreeMap<_, _> = flags.target_features().collect();
    if cpu.is_empty()
        || features.get("wavefrontsize32") != Some(&true)
        || features.get("wavefrontsize64") == Some(&true)
    {
        return Ok(0);
    }
    let config = std::env::var_os("LLVM_CONFIG").unwrap_or_else(|| "llvm-config-23".into());
    let bindir = Command::new(&config).arg("--bindir").output().map_err(|error| {
        format!("AMDGPU integer WMMA ABI probe for {cpu}: could not run {config:?} --bindir: {error}")
    })?;
    if !bindir.status.success() {
        return Err(format!(
            "AMDGPU integer WMMA ABI probe for {cpu}: {config:?} --bindir failed with {}: {}",
            bindir.status,
            String::from_utf8_lossy(&bindir.stderr).trim()
        )
        .into());
    }
    let directory = std::str::from_utf8(&bindir.stdout).map_err(|error| {
        format!("AMDGPU integer WMMA ABI probe for {cpu}: {config:?} --bindir returned non-UTF-8 output: {error}")
    })?;
    let assembler = Path::new(directory.trim()).join("llvm-mc");
    let mattr = features
        .iter()
        .map(|(name, enabled)| format!("{}{name}", if *enabled { '+' } else { '-' }))
        .collect::<Vec<_>>()
        .join(",");
    let probe = output.join("i8-wmma.s");
    for (words, operands) in [(2, "v[8:9], v[12:13]"), (4, "v[8:11], v[12:15]")] {
        std::fs::write(&probe, format!("v_wmma_i32_16x16x16_iu8 v[0:7], {operands}, v[0:7]\n")).map_err(|error| {
            format!(
                "AMDGPU integer WMMA ABI probe for {cpu}: could not write {} for {words}-word operands: {error}",
                probe.display()
            )
        })?;
        let assembled = Command::new(&assembler)
            .args([
                "-triple=amdgcn-amd-amdhsa",
                &format!("-mcpu={cpu}"),
                &format!("-mattr={mattr}"),
            ])
            .arg(&probe)
            .output()
            .map_err(|error| {
                format!(
                    "AMDGPU integer WMMA ABI probe for {cpu}: could not run {} for {words}-word operands: {error}",
                    assembler.display()
                )
            })?;
        if assembled.status.success() {
            return Ok(words);
        }
    }
    Ok(0)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    for path in ["build.rs", "codegen.rs"] {
        println!("cargo:rerun-if-changed={path}");
    }
    for path in codegen::INPUTS {
        println!("cargo:rerun-if-changed=tablegen/{path}");
    }
    let generated = codegen::generate(std::path::Path::new("tablegen"))?;
    let amdgpu = codegen::generate_amdgpu(std::path::Path::new("tablegen"))?;
    let output = std::path::PathBuf::from(std::env::var_os("OUT_DIR").ok_or("OUT_DIR is missing")?);
    std::fs::write(output.join("generated-nvvm.rs"), generated)?;
    std::fs::write(output.join("generated-amdgpu.rs"), amdgpu)?;
    println!("cargo:rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");
    let flags = std::env::var("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default();
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let amd = arch == "amdgpu";
    println!("cargo:rerun-if-env-changed=LLVM_CONFIG");
    let i8_words = if amd { i8_wmma_words(&flags, &output)? } else { 0 };
    let AmdCapabilities {
        half_arithmetic: half,
        ocp_fp8_conversion: fp8,
        gfx12_wave32_wmma: wmma,
        bf16_matrix,
    } = TargetCapabilities::new(&arch, CodegenFlags::from_encoded(&flags), "").amdgpu();
    let matrix = bf16_matrix as u8;
    std::fs::write(
        output.join("amdgpu-capabilities.rs"),
        format!(
            "/// Native half arithmetic for the explicitly compiled AMD processor.\npub const FP16_NATIVE:bool={half};\n\
        /// Native OCP FP8 conversions for the explicitly compiled AMD processor.\npub const FP8_NATIVE_CONVERSION:bool={fp8};\n\
        /// FP16 or BF16 inputs with FP32 accumulation and eight elements per operand in gfx12 wave32.\npub const HALF_WMMA_NATIVE:bool={wmma};\n\
        /// Integer 16x16x16 WMMA with eight packed bytes per operand in gfx12 wave32.\npub const I8_WMMA_NATIVE:bool={wmma};\n\
        /// Packed u32 words per integer WMMA operand per lane in the compiled wave32 image; zero if unavailable.\npub const I8_WMMA_WORDS:u8={i8_words};\n\
        /// OCP FP8/F32 16x16x16 WMMA with eight encodings per operand in gfx12 wave32.\npub const FP8_WMMA_NATIVE:bool={wmma};\n\
        /// BF16 matrix ABI: 0=ALU, 1=gfx11 wave32, 2=gfx12 wave32, 3=BF16-1k MFMA wave64.\npub const BF16_MATRIX_KIND:u8={matrix};\n"
        ),
    )?;
    Ok(())
}
