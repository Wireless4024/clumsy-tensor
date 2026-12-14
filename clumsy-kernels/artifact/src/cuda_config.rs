//! Cargo configuration for downstream CUDA artifact dependencies.
use anyhow::Result;
use clap::Args;
use clumsy_rustflags::{
    Codegen,
    Ptx,
    Sm,
    TargetProfile,
};

/// Print explicit Cargo target settings without inspecting the host toolchain or GPU.
#[derive(Args, Debug)]
pub struct PrintConfig {
    /// GPU architecture, e.g. 89 or sm_90a.
    #[arg(long, value_name = "SM", value_parser = parse_sm)]
    sm: String,
    /// PTX ISA version, e.g. 8.8 or ptx88.
    #[arg(long, value_name = "PTX", value_parser = parse_ptx)]
    ptx: String,
}

/// Normalize a CUDA compiler target, preserving architecture and family suffixes.
pub fn parse_sm(value: &str) -> Result<String> {
    Ok(value.parse::<Sm>()?.to_string())
}

/// Normalize a PTX ISA version for rustc's target-feature flag.
pub fn parse_ptx(value: &str) -> Result<String> {
    Ok(value.parse::<Ptx>()?.to_string())
}

impl PrintConfig {
    fn rustflags(&self) -> Vec<String> {
        // Cargo artifact dependencies use the installed NVPTX core. Unlike the
        // standalone builder, they do not rebuild it with immediate-abort.
        TargetProfile::cuda(
            self.sm.parse().expect("validated SM"),
            self.ptx.parse().expect("validated PTX"),
        )
        .rustflags(&Codegen::Cuda {
            panic: "abort",
            debug_assertions: false,
            debuginfo: Some("line-directives-only"),
            strip: None,
            installed_core: true,
            ptx_features: None,
        })
        .to_string()
        .split('\x1f')
        .map(str::to_owned)
        .collect()
    }

    /// Render standalone Cargo TOML. Existing configurations should merge these tables.
    pub fn render(&self) -> String {
        let mut config = String::from("[unstable]\nbindeps = true\n\n[target.nvptx64-nvidia-cuda]\nrustflags = [\n");
        // Argument values are validated ASCII identifiers; the remaining flags
        // are fixed, so Rust's quoted strings are also valid TOML strings here.
        for [flag, value] in self.rustflags().as_chunks::<2>().0 {
            config.push_str(&format!("    {flag:?}, {value:?},\n"));
        }
        config.push_str("]\n");
        config
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use clumsy_rustflags::CodegenFlags;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        options: PrintConfig,
    }

    #[test]
    fn explicit_targets_normalize_without_losing_suffixes() {
        for (sm, ptx, expected_sm, expected_ptx) in [
            ("89", "8.8", "sm_89", 88),
            ("sm_89", "ptx88", "sm_89", 88),
            ("90a", "8.7", "sm_90a", 87),
            ("sm_100f", "ptx88", "sm_100f", 88),
            ("89", "0.8", "sm_89", 8),
            ("89", "08", "sm_89", 8),
        ] {
            let options = Cli::try_parse_from(["print-config", "--sm", sm, "--ptx", ptx])
                .unwrap()
                .options;
            let encoded = options.rustflags().join("\x1f");
            let flags = CodegenFlags::from_encoded(&encoded);
            assert_eq!(flags.nvptx_cpu(), Ok(expected_sm));
            assert_eq!(flags.ptx_level(), Some(expected_ptx));
            for (name, value) in [
                ("panic", "abort"),
                ("unsafe-allow-abi-mismatch", "target-cpu"),
                ("opt-level", "3"),
                ("codegen-units", "1"),
                ("overflow-checks", "off"),
                ("debug-assertions", "off"),
                ("debuginfo", "line-directives-only"),
            ] {
                assert_eq!(flags.option(name), Some(Some(value)), "{name}");
            }
        }
    }

    #[test]
    fn missing_malformed_or_repeated_targets_are_rejected() {
        for args in [
            vec![],
            vec!["--sm", "89"],
            vec!["--ptx", "8.8"],
            vec!["--sm", "89aa", "--ptx", "8.8"],
            vec!["--sm", "89", "--ptx", "8.88"],
            vec!["--sm", "native", "--ptx", "8.8"],
            vec!["--sm", "89", "--ptx", "8.8", "--sm", "90"],
            vec!["--sm", "89", "--ptx", "8.8", "--ptx", "8.7"],
        ] {
            assert!(
                Cli::try_parse_from(std::iter::once("print-config").chain(args.iter().copied())).is_err(),
                "{args:?}"
            );
        }
    }
}
