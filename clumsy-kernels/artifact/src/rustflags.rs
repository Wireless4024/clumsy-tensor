//! Explicit device compiler flags without inspecting a toolchain, GPU or filesystem.
use anyhow::{
    Result,
    ensure,
};
use clap::{
    Args,
    Subcommand,
    ValueEnum,
};
use clumsy_rustflags::{
    Codegen,
    Gfx,
    HipLink,
    TargetProfile,
    Wave,
};

use crate::cuda_config::{
    parse_ptx,
    parse_sm,
};

/// Print argv as JSON, or as raw CARGO_ENCODED_RUSTFLAGS, for an explicit target.
#[derive(Args, Debug)]
pub struct PrintRustflags {
    #[command(subcommand)]
    target: Target,
    /// Output encoding; encoded output has no trailing newline.
    #[arg(long, global = true, value_enum, default_value_t = Format::Json)]
    format: Format,
}

#[derive(Subcommand, Debug)]
enum Target {
    /// CUDA flags with an explicit installed- or rebuilt-core policy.
    Cuda(Cuda),
    /// HIP flags with an explicit wave ABI, or an unresolved compiler prefix.
    Hip(Hip),
}

#[derive(Args, Debug)]
struct Cuda {
    /// GPU architecture, e.g. 89 or sm_90a.
    #[arg(long, value_name = "SM", value_parser = parse_sm)]
    sm: String,
    /// PTX ISA version, e.g. 8.7 or ptx88.
    #[arg(long, value_name = "PTX", value_parser = parse_ptx)]
    ptx: String,
    /// Whether this compilation uses installed core or rebuilds it.
    #[arg(long, value_enum)]
    core: Core,
    /// Defaults to abort for installed core and immediate-abort for rebuilt core.
    #[arg(long, value_enum)]
    panic: Option<Panic>,
    /// Enable device debug assertions independently of debug information.
    #[arg(long)]
    debug_assertions: bool,
    /// Explicit rustc debuginfo value; omit to emit no debuginfo flag.
    #[arg(long, value_name = "VALUE")]
    debuginfo: Option<String>,
    /// Explicit rustc strip value; omit to emit no strip flag.
    #[arg(long, value_name = "VALUE")]
    strip: Option<String>,
}

#[derive(Args, Debug)]
struct Hip {
    /// AMD processor spelling, e.g. gfx90a or gfx1036.
    #[arg(long, value_name = "GFX", value_parser = parse_gfx)]
    gpu: String,
    /// Unresolved emits no wave ABI and requires --link none or --link lto.
    #[arg(long, value_enum)]
    wave: HipWave,
    #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u32).range(0..=3))]
    opt_level: u32,
    #[arg(long, value_enum, default_value_t = Panic::ImmediateAbort)]
    panic: Panic,
    /// Enable device debug assertions independently of line information.
    #[arg(long)]
    debug_assertions: bool,
    /// Keep line tables and explicitly disable stripping.
    #[arg(long)]
    line_info: bool,
    /// Linker suffix; image requires a resolved wave ABI.
    #[arg(long, value_enum, default_value_t = Link::Image)]
    link: Link,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Format {
    Json,
    Encoded,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Core {
    Installed,
    Rebuilt,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Panic {
    Abort,
    ImmediateAbort,
}

impl Panic {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Abort => "abort",
            Self::ImmediateAbort => "immediate-abort",
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum HipWave {
    #[value(name = "32")]
    Wave32,
    #[value(name = "64")]
    Wave64,
    Unresolved,
}

impl HipWave {
    const fn resolved(self) -> Option<Wave> {
        match self {
            Self::Wave32 => Some(Wave::Wave32),
            Self::Wave64 => Some(Wave::Wave64),
            Self::Unresolved => None,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Link {
    None,
    Lto,
    Image,
}

impl Link {
    const fn policy(self) -> HipLink {
        match self {
            Self::None => HipLink::None,
            Self::Lto => HipLink::Lto,
            Self::Image => HipLink::Image,
        }
    }
}

fn parse_gfx(value: &str) -> Result<String> {
    Ok(Gfx::parse(value)?.as_str().to_owned())
}

impl PrintRustflags {
    fn rustflags(&self) -> Result<Vec<String>> {
        let (encoded, link) = match &self.target {
            Target::Cuda(options) => {
                let installed_core = matches!(options.core, Core::Installed);
                let panic = options.panic.unwrap_or(if installed_core {
                    Panic::Abort
                } else {
                    Panic::ImmediateAbort
                });
                ensure!(
                    !installed_core || matches!(panic, Panic::Abort),
                    "installed CUDA core requires --panic abort; immediate-abort requires --core rebuilt"
                );
                let flags = TargetProfile::cuda(options.sm.parse()?, options.ptx.parse()?)
                    .rustflags(&Codegen::Cuda {
                        panic: panic.as_str(),
                        debug_assertions: options.debug_assertions,
                        debuginfo: options.debuginfo.as_deref(),
                        strip: options.strip.as_deref(),
                        installed_core,
                        ptx_features: None,
                    })
                    .to_string();
                (flags, HipLink::None)
            }
            Target::Hip(options) => {
                ensure!(
                    !matches!(options.wave, HipWave::Unresolved) || !matches!(options.link, Link::Image),
                    "--wave unresolved requires --link none or --link lto; image flags need --wave 32 or 64"
                );
                let flags = TargetProfile::hip(Gfx::parse(&options.gpu)?, options.wave.resolved())
                    .rustflags(&Codegen::Hip {
                        opt_level: options.opt_level,
                        panic: options.panic.as_str(),
                        debug_assertions: options.debug_assertions,
                        line_info: options.line_info,
                    })
                    .to_string();
                (flags, options.link.policy())
            }
        };
        let mut flags: Vec<_> = encoded.split('\x1f').map(str::to_owned).collect();
        flags.extend(link.rustflags().iter().copied().map(str::to_owned));
        Ok(flags)
    }

    /// Serialize the shared policy without running a compiler or creating files.
    pub fn render(&self) -> Result<String> {
        let flags = self.rustflags()?;
        match self.format {
            Format::Json => Ok(serde_json::to_string(&flags)?),
            Format::Encoded => Ok(flags.join("\x1f")),
        }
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
        options: PrintRustflags,
    }

    fn parse(args: &[&str]) -> PrintRustflags {
        Cli::try_parse_from(std::iter::once("rustflags").chain(args.iter().copied()))
            .unwrap()
            .options
    }

    fn argv(encoded: String) -> Vec<String> {
        encoded.split('\x1f').map(str::to_owned).collect()
    }

    fn assert_no_plugin(flags: &[String]) {
        for flag in flags {
            assert!(!flag.contains("clumsy_amdgpu_plugin"), "{flag}");
            assert!(!flag.starts_with("-Zllvm-plugins"), "{flag}");
            assert!(!flag.starts_with("-Cpasses"), "{flag}");
        }
    }

    #[test]
    fn cuda_core_defaults_preserve_the_shared_order() {
        for (core, installed_core, panic) in [("installed", true, "abort"), ("rebuilt", false, "immediate-abort")] {
            let flags = parse(&["cuda", "--sm", "90a", "--ptx", "8.7", "--core", core])
                .rustflags()
                .unwrap();
            let expected = TargetProfile::cuda("sm_90a".parse().unwrap(), "ptx87".parse().unwrap())
                .rustflags(&Codegen::Cuda {
                    panic,
                    debug_assertions: false,
                    debuginfo: None,
                    strip: None,
                    installed_core,
                    ptx_features: None,
                })
                .to_string();
            assert_eq!(flags, argv(expected));
            let encoded = flags.join("\x1f");
            let parsed = CodegenFlags::from_encoded(&encoded);
            assert_eq!(parsed.nvptx_cpu(), Ok("sm_90a"));
            assert_eq!(parsed.ptx_level(), Some(87));
            assert_eq!(parsed.option("panic"), Some(Some(panic)));
            assert_eq!(parsed.option("debug-assertions"), Some(Some("off")));
            assert_eq!(parsed.option("debuginfo"), None);
            assert_eq!(parsed.option("strip"), None);
            assert_eq!(
                parsed.option("unsafe-allow-abi-mismatch"),
                installed_core.then_some(Some("target-cpu"))
            );
            assert_no_plugin(&flags);
        }
    }

    #[test]
    fn cuda_optional_values_and_rebuilt_abort_are_explicit() {
        for (debuginfo, strip) in [("0", "none"), ("line-directives-only", "debuginfo"), ("2", "symbols")] {
            let flags = parse(&[
                "cuda",
                "--sm",
                "sm_100f",
                "--ptx",
                "ptx88",
                "--core",
                "rebuilt",
                "--panic",
                "abort",
                "--debug-assertions",
                "--debuginfo",
                debuginfo,
                "--strip",
                strip,
            ])
            .rustflags()
            .unwrap();
            let encoded = flags.join("\x1f");
            let parsed = CodegenFlags::from_encoded(&encoded);
            assert_eq!(parsed.nvptx_cpu(), Ok("sm_100f"));
            assert_eq!(parsed.option("panic"), Some(Some("abort")));
            assert_eq!(parsed.option("debug-assertions"), Some(Some("on")));
            assert_eq!(parsed.option("debuginfo"), Some(Some(debuginfo)));
            assert_eq!(parsed.option("strip"), Some(Some(strip)));
            assert_eq!(parsed.option("unsafe-allow-abi-mismatch"), None);
        }
    }

    #[test]
    fn hip_wave_and_link_choices_preserve_the_shared_order_without_a_plugin() {
        for (wave_name, wave) in [
            ("32", Some(Wave::Wave32)),
            ("64", Some(Wave::Wave64)),
            ("unresolved", None),
        ] {
            for (link_name, link) in [
                ("none", HipLink::None),
                ("lto", HipLink::Lto),
                ("image", HipLink::Image),
            ] {
                if wave.is_none() && link_name == "image" {
                    continue;
                }
                let flags = parse(&["hip", "--gpu", "gfx90a", "--wave", wave_name, "--link", link_name])
                    .rustflags()
                    .unwrap();
                let mut expected = argv(
                    TargetProfile::hip(Gfx::parse("gfx90a").unwrap(), wave)
                        .rustflags(&Codegen::Hip {
                            opt_level: 3,
                            panic: "immediate-abort",
                            debug_assertions: false,
                            line_info: false,
                        })
                        .to_string(),
                );
                expected.extend(link.rustflags().iter().copied().map(str::to_owned));
                assert_eq!(flags, expected, "{wave_name}/{link_name}");
                assert_no_plugin(&flags);
                if wave.is_none() {
                    assert!(flags.iter().all(|flag| !flag.contains("wavefrontsize")));
                    assert!(flags.iter().all(|flag| !flag.contains("clumsy_amdgpu_wave")));
                }
            }
        }
    }

    #[test]
    fn hip_policy_overrides_are_independent_and_image_is_the_default_suffix() {
        let flags = parse(&[
            "hip",
            "--gpu",
            "gfx1036",
            "--wave",
            "64",
            "--opt-level",
            "2",
            "--panic",
            "abort",
            "--debug-assertions",
            "--line-info",
        ])
        .rustflags()
        .unwrap();
        let mut expected = argv(
            TargetProfile::hip(Gfx::parse("gfx1036").unwrap(), Some(Wave::Wave64))
                .rustflags(&Codegen::Hip {
                    opt_level: 2,
                    panic: "abort",
                    debug_assertions: true,
                    line_info: true,
                })
                .to_string(),
        );
        expected.extend(HipLink::Image.rustflags().iter().copied().map(str::to_owned));
        assert_eq!(flags, expected);
        assert_no_plugin(&flags);
    }

    #[test]
    fn json_and_encoded_round_trip_the_same_argv_without_newlines() {
        for args in [
            vec!["cuda", "--sm", "sm_90a", "--ptx", "8.7", "--core", "installed"],
            vec!["hip", "--gpu", "gfx90a", "--wave", "32"],
            vec!["hip", "--gpu", "gfx1036", "--wave", "unresolved", "--link", "lto"],
        ] {
            let options = parse(&args);
            let flags = options.rustflags().unwrap();
            let json = options.render().unwrap();
            assert_eq!(serde_json::from_str::<Vec<String>>(&json).unwrap(), flags);
            assert!(!json.ends_with('\n'));
            let mut encoded_args = args.clone();
            encoded_args.extend(["--format", "encoded"]);
            let encoded = parse(&encoded_args).render().unwrap();
            assert_eq!(encoded, flags.join("\x1f"));
            assert!(!encoded.ends_with('\n'));
            let mut global_format_args = vec!["--format", "encoded"];
            global_format_args.extend(args);
            assert_eq!(parse(&global_format_args).render().unwrap(), encoded);
        }
    }

    #[test]
    fn missing_malformed_and_repeated_inputs_fail_parsing() {
        for args in [
            vec![],
            vec!["cuda", "--sm", "89", "--ptx", "8.8"],
            vec!["cuda", "--sm", "89", "--core", "installed"],
            vec!["cuda", "--ptx", "8.8", "--core", "rebuilt"],
            vec!["cuda", "--sm", "native", "--ptx", "8.8", "--core", "installed"],
            vec!["cuda", "--sm", "sm_89aa", "--ptx", "8.8", "--core", "installed"],
            vec!["cuda", "--sm", "89", "--ptx", "8.88", "--core", "installed"],
            vec!["cuda", "--sm", "89", "--ptx", "8.8", "--core", "auto"],
            vec![
                "cuda",
                "--sm",
                "89",
                "--ptx",
                "8.8",
                "--core",
                "installed",
                "--sm",
                "90",
            ],
            vec!["hip", "--gpu", "gfx90a"],
            vec!["hip", "--wave", "32"],
            vec!["hip", "--gpu", "90a", "--wave", "32"],
            vec!["hip", "--gpu", "gfx", "--wave", "32"],
            vec!["hip", "--gpu", "gfx90a,gfx1036", "--wave", "32"],
            vec!["hip", "--gpu", "gfx90a", "--wave", "auto"],
            vec!["hip", "--gpu", "gfx90a", "--wave", "16"],
            vec!["hip", "--gpu", "gfx90a", "--wave", "32", "--opt-level", "4"],
            vec!["hip", "--gpu", "gfx90a", "--wave", "32", "--panic", "unwind"],
            vec!["hip", "--gpu", "gfx90a", "--wave", "32", "--format", "shell"],
            vec!["hip", "--gpu", "gfx90a", "--wave", "32", "--plugin-path", "plugin.so"],
        ] {
            assert!(
                Cli::try_parse_from(std::iter::once("rustflags").chain(args.iter().copied())).is_err(),
                "{args:?}"
            );
        }
    }

    #[test]
    fn incompatible_policy_inputs_fail_before_output() {
        for (args, message) in [
            (
                vec![
                    "cuda",
                    "--sm",
                    "89",
                    "--ptx",
                    "8.8",
                    "--core",
                    "installed",
                    "--panic",
                    "immediate-abort",
                ],
                "installed CUDA core requires --panic abort",
            ),
            (
                vec!["hip", "--gpu", "gfx90a", "--wave", "unresolved"],
                "--wave unresolved requires --link none or --link lto",
            ),
            (
                vec!["hip", "--gpu", "gfx90a", "--wave", "unresolved", "--link", "image"],
                "--wave unresolved requires --link none or --link lto",
            ),
        ] {
            assert!(parse(&args).render().unwrap_err().to_string().contains(message));
        }
    }
}
