//! Target facts of a device compilation, read from its rustflags.
//!
//! A device build script and every crate it configures must agree on the
//! processor, wave size and PTX level the kernels are compiled for. Cargo
//! hands a build script the compiler flags as `CARGO_ENCODED_RUSTFLAGS`;
//! [`CodegenFlags`] tokenizes that text the way rustc reads it, so each
//! consumer reads the same options out of the same flags.
//!
//! ```
//! use clumsy_rustflags::CodegenFlags;
//!
//! // A build script passes `std::env::var("CARGO_ENCODED_RUSTFLAGS")`.
//! let encoded = ["-C", "target-cpu=sm_80", "-Ctarget-cpu=sm_89", "--codegen=target_feature=+ptx88"].join("\x1f");
//! let flags = CodegenFlags::from_encoded(&encoded);
//! assert_eq!(flags.nvptx_cpu(), Ok("sm_89"));
//! assert_eq!(flags.ptx_level(), Some(88));
//! ```
#![no_std]

use core::fmt;

pub mod capabilities;
pub mod image;
mod profile;
pub use profile::{
    Codegen,
    Gfx,
    HipLink,
    Ptx,
    Sm,
    SmSuffix,
    TargetParseError,
    TargetProfile,
    Wave,
};

/// The codegen options of one compilation.
///
/// rustc accepts `-C name=value`, `-Cname=value`, `--codegen name=value` and
/// `--codegen=name=value`, reads `_` in a name as `-`, and honours the last
/// value of an option given more than once. Every query here follows those
/// rules; flags that are not codegen options are ignored.
#[derive(Clone, Copy, Debug)]
pub struct CodegenFlags<'a> {
    encoded: &'a str,
}

impl<'a> CodegenFlags<'a> {
    /// Read flags joined by the unit separator (U+001F), the encoding of
    /// `CARGO_ENCODED_RUSTFLAGS`. An empty string holds no flags.
    pub const fn from_encoded(encoded: &'a str) -> Self {
        Self { encoded }
    }

    /// Every codegen option in flag order, as its name as written and its
    /// optional value.
    pub fn options(self) -> impl Iterator<Item = (&'a str, Option<&'a str>)> {
        let mut flags = self.encoded.split('\x1f');
        core::iter::from_fn(move || {
            loop {
                let flag = flags.next()?;
                let option = if matches!(flag, "-C" | "--codegen") {
                    flags.next()?
                } else if let Some(option) = flag.strip_prefix("--codegen=") {
                    option
                } else if let Some(option) = flag.strip_prefix("-C") {
                    option
                } else {
                    continue;
                };
                return Some(match option.split_once('=') {
                    Some((name, value)) => (name, Some(value)),
                    None => (option, None),
                });
            }
        })
    }

    /// The last occurrence of an option. The outer `None` is an absent option,
    /// the inner one an option written without a value.
    pub fn option(self, name: &str) -> Option<Option<&'a str>> {
        self.options()
            .filter(|(written, _)| same_name(written, name))
            .last()
            .map(|(_, value)| value)
    }

    /// The processor rustc compiles for, when the flags name one.
    pub fn target_cpu(self) -> Option<&'a str> {
        self.option("target-cpu").flatten()
    }

    /// The `+feature` and `-feature` entries of every `target-feature` option,
    /// in flag order. A later entry overrides an earlier one for the same
    /// feature.
    pub fn target_features(self) -> impl Iterator<Item = (&'a str, bool)> {
        self.options()
            .filter(|(written, _)| same_name(written, "target-feature"))
            .flat_map(|(_, features)| features.unwrap_or("").split(','))
            .filter_map(|feature| {
                feature
                    .strip_prefix('+')
                    .map(|name| (name, true))
                    .or_else(|| feature.strip_prefix('-').map(|name| (name, false)))
            })
    }

    /// Whether the flags enable or disable a target feature; `None` when they
    /// do not mention it.
    pub fn target_feature(self, name: &str) -> Option<bool> {
        self.target_features()
            .filter(|(feature, _)| *feature == name)
            .last()
            .map(|(_, enabled)| enabled)
    }

    /// Whether the link runs LTO through the linker plugin.
    ///
    /// Flags without the option leave it off. Otherwise its last occurrence
    /// decides, as in rustc: `n`, `no`, `off` and `false` turn it off, the
    /// bare option, `y`, `yes`, `on` and `true` turn it on, and any other
    /// value names the plugin to load.
    pub fn linker_plugin_lto(self) -> bool {
        !matches!(
            self.option("linker-plugin-lto"),
            None | Some(Some("n" | "no" | "off" | "false"))
        )
    }

    /// The NVPTX processor of an explicit `sm_*` target CPU.
    ///
    /// Without one rustc compiles for its default processor, which turns the
    /// `sm_*` capability gates off without a diagnostic, so a device build
    /// script treats the error as fatal.
    pub fn nvptx_cpu(self) -> Result<&'a str, MissingNvptxCpu<'a>> {
        match self.target_cpu() {
            Some(cpu) if cpu.starts_with("sm_") => Ok(cpu),
            found => Err(MissingNvptxCpu { found }),
        }
    }

    /// The highest PTX ISA level the flags leave enabled, written as rustc
    /// spells it: 74 is PTX 7.4. rustc passes `+ptxNN` to LLVM without
    /// exposing it as a `target_feature` cfg, and LLVM emits the highest
    /// level left enabled: `-ptxNN` turns off that one level, not the lower
    /// ones. `None` when the flags leave no level enabled; the level the
    /// processor then implies is not read from them.
    pub fn ptx_level(self) -> Option<u32> {
        self.target_features()
            .filter(|(name, _)| self.target_feature(name) == Some(true))
            .filter_map(|(name, _)| name.strip_prefix("ptx")?.parse::<u32>().ok())
            .max()
    }

    /// The AMD processor name after `gfx`, such as `1201` or `90a`, of an
    /// explicit `gfx*` target CPU.
    pub fn amdgpu_cpu(self) -> Option<&'a str> {
        self.target_cpu()?.strip_prefix("gfx")
    }

    /// Whether the wavefront is 64 lanes, from the final state of the
    /// `wavefrontsize32` and `wavefrontsize64` features; `None` unless the
    /// flags leave exactly one of them enabled.
    pub fn amdgpu_wave64(self) -> Option<bool> {
        let enabled = |name| self.target_feature(name) == Some(true);
        match (enabled("wavefrontsize32"), enabled("wavefrontsize64")) {
            (false, true) => Some(true),
            (true, false) => Some(false),
            _ => None,
        }
    }
}

/// rustc reads `_` in an option name as `-`.
fn same_name(written: &str, name: &str) -> bool {
    let hyphen = |byte: u8| if byte == b'_' { b'-' } else { byte };
    written.len() == name.len() && written.bytes().zip(name.bytes()).all(|(w, n)| hyphen(w) == hyphen(n))
}

/// An NVPTX compilation whose flags lack an explicit `sm_*` target CPU.
///
/// `RUSTFLAGS` or `CARGO_ENCODED_RUSTFLAGS`, even when empty, replaces the
/// `[target.nvptx64-nvidia-cuda]` rustflags of a `.cargo/config.toml` instead
/// of adding to them, and a downstream workspace does not inherit that file
/// from a dependency. Flags for host code belong where Cargo reads the host's
/// own flags, which leaves the NVPTX block in effect: the host's target table
/// when the configuration has one, otherwise `build.rustflags`
/// (`CARGO_BUILD_RUSTFLAGS`). A matching target table makes Cargo ignore
/// `build.rustflags`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MissingNvptxCpu<'a> {
    /// The target CPU the flags name instead, if any.
    pub found: Option<&'a str>,
}

impl fmt::Display for MissingNvptxCpu<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("NVPTX device code needs an explicit `-C target-cpu=sm_<N>`, but the rustflags name ")?;
        match self.found {
            Some(cpu) => write!(f, "`{cpu}`")?,
            None => f.write_str("no target CPU")?,
        }
        f.write_str(
            ". RUSTFLAGS or CARGO_ENCODED_RUSTFLAGS, even when empty, replaces the \
             [target.nvptx64-nvidia-cuda] rustflags of .cargo/config.toml, and a downstream \
             workspace does not inherit that file. Unset the override or add the target block. \
             Generate the configuration with `clumsy-kernels-artifact print-config --sm <SM> --ptx <PTX>`. \
             Flags for host code belong in the host's target table when the configuration has \
             one, otherwise in build.rustflags (CARGO_BUILD_RUSTFLAGS); neither replaces the \
             NVPTX block.",
        )
    }
}

impl core::error::Error for MissingNvptxCpu<'_> {}

/// Compiles the README's build script example with the crate.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
