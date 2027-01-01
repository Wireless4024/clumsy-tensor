use std::borrow::Cow;

use crate::{
    Entry,
    launch_bounds::prepare_launch_bounds,
    ptx_words::words,
};

/// PTX text with a checked module header and entry launch bounds applied.
/// Instruction validation belongs to ptxas or the driver. Entry ABI validation
/// is explicit through [`Self::entries`], so assembly also accepts kernels with
/// no parameters. An optional final driver NUL is preserved.
#[derive(Debug)]
pub struct PtxModule<'a> {
    text: Cow<'a, str>,
    header: PtxHeader,
}

impl<'a> PtxModule<'a> {
    pub fn parse(text: &'a str) -> Result<Self, String> {
        if text.strip_suffix('\0').unwrap_or(text).contains('\0') {
            return Err("PTX contains an interior NUL".into());
        }
        let header = PtxHeader::parse(text.strip_suffix('\0').unwrap_or(text))?;
        let text = prepare_launch_bounds(text, header.target())?;
        Ok(Self { text, header })
    }

    pub fn header(&self) -> &PtxHeader {
        &self.header
    }

    /// Prepared assembly source without a driver NUL.
    pub fn source(&self) -> &str {
        self.text.strip_suffix('\0').unwrap_or(&self.text)
    }

    /// Prepared text, retaining the input's optional final driver NUL.
    pub fn into_text(self) -> Cow<'a, str> {
        self.text
    }

    /// Sorted entry declarations and their by-value argument layouts. Empty
    /// signatures are unsupported by the checked host entry API. Forward
    /// declarations count as declarations and therefore expose duplicate names.
    pub fn entries(&self) -> Result<Vec<Entry>, String> {
        crate::parse_entries(self.source())
    }
}

/// Facts declared by the PTX itself, independent of the assembly destination.
/// Processor suffixes are retained; assembling PTX for another compatible GPU
/// does not change the compiler target or instruction level recorded here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PtxHeader {
    version: u32,
    target: String,
    address_size: Option<u32>,
    debug: bool,
    debug_info: bool,
    locations: bool,
    exported_entries: usize,
}

impl PtxHeader {
    /// Read module facts without preparing launch bounds or validating entry ABIs.
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut tokens = words(text).peekable();
        let (mut version, mut target, mut address_size) = (None, None, None);
        let (mut debug, mut locations, mut depth) = (false, false, 0usize);
        let (mut debug_info, mut exported_entries) = (false, 0usize);
        while let Some(token) = tokens.next() {
            match token {
                "{" => depth += 1,
                "}" => depth = depth.saturating_sub(1),
                ".loc" => locations = true,
                ".debug_info" => debug_info = true,
                ".visible" if depth == 0 && tokens.peek() == Some(&".entry") => exported_entries += 1,
                ".version" if depth == 0 => {
                    if version.is_some() {
                        return Err("duplicate PTX .version".into());
                    }
                    let value = tokens.next().ok_or("missing PTX version")?;
                    let parsed = value.split_once('.').and_then(|(major, minor)| {
                        if major.is_empty()
                            || !major.bytes().all(|c| c.is_ascii_digit())
                            || minor.len() != 1
                            || !minor.as_bytes()[0].is_ascii_digit()
                        {
                            return None;
                        }
                        major
                            .parse::<u32>()
                            .ok()?
                            .checked_mul(10)?
                            .checked_add(minor.parse().ok()?)
                    });
                    version = Some(parsed.ok_or_else(|| format!("invalid PTX version {value:?}"))?);
                }
                ".target" if depth == 0 => {
                    if target.is_some() {
                        return Err("duplicate PTX .target".into());
                    }
                    let cpu = tokens.next().ok_or("missing PTX target")?;
                    if !identifier(cpu) || cpu.starts_with('.') {
                        return Err(format!("invalid PTX target {cpu:?}"));
                    }
                    target = Some(cpu.to_owned());
                    while tokens.next_if_eq(&",").is_some() {
                        let option = tokens.next().ok_or("missing PTX target option")?;
                        if !identifier(option) || option.starts_with('.') {
                            return Err(format!("invalid PTX target option {option:?}"));
                        }
                        debug |= option == "debug";
                    }
                }
                ".address_size" if depth == 0 => {
                    if address_size.is_some() {
                        return Err("duplicate PTX .address_size".into());
                    }
                    let bits = tokens.next().ok_or("missing PTX address size")?;
                    address_size = Some(bits.parse().map_err(|_| format!("invalid PTX address size {bits:?}"))?);
                }
                _ => {}
            }
        }
        Ok(Self {
            version: version.ok_or("PTX has no .version")?,
            target: target.ok_or("PTX has no .target")?,
            address_size,
            debug,
            debug_info,
            locations,
            exported_entries,
        })
    }

    /// PTX ISA level in the compiler flag convention: 8.8 is 88.
    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn target(&self) -> &str {
        &self.target
    }

    pub fn address_size(&self) -> Option<u32> {
        self.address_size
    }

    pub fn debug(&self) -> bool {
        self.debug
    }

    /// Whether an exact `.debug_info` token occurs outside comments or strings.
    pub fn debug_info(&self) -> bool {
        self.debug_info
    }

    pub fn locations(&self) -> bool {
        self.locations
    }

    /// Number of top-level `.visible .entry` declarations, without ABI validation.
    pub fn exported_entry_count(&self) -> usize {
        self.exported_entries
    }

    /// Full debug mode requires unoptimized assembly; source locations alone
    /// retain optimized assembly and line correlation.
    pub fn ptxas_flags(&self) -> &'static [&'static str] {
        if self.debug {
            &["-O0"]
        } else if self.locations {
            &["-O3", "--generate-line-info"]
        } else {
            &["-O3"]
        }
    }
}

pub(crate) fn identifier(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|c| c.is_ascii_alphanumeric() || b"_$.".contains(&c))
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEADER: &str = ".version 8.8\n.target sm_90a\n.address_size 64\n";

    #[test]
    fn construction_prepares_bounds_and_preserves_the_driver_terminator() {
        let source = format!(
            "{HEADER}.entry k(.param .u32 x) {{\n// LAUNCH_BOUNDS: max_threads=256 target_registers_per_thread=128\nret; }}\0"
        );
        let module = PtxModule::parse(&source).unwrap();
        assert!(module.source().contains(".maxntid 256, 1, 1\n.minnctapersm 2\n{"));
        assert!(!module.source().contains("LAUNCH_BOUNDS:"));
        assert_eq!(module.entries().unwrap()[0].parameter_bytes, 4);
        let prepared = module.into_text();
        assert!(prepared.ends_with('\0'));
        assert!(matches!(
            PtxModule::parse(&prepared).unwrap().into_text(),
            Cow::Borrowed(_)
        ));
        assert!(PtxModule::parse(&format!("{HEADER}\0\0")).is_err());
        assert!(PtxModule::parse(&format!("{HEADER}\0ret;")).is_err());
        assert!(PtxModule::parse(&format!("{HEADER}// LAUNCH_BOUNDS: max_threads=1")).is_err());
    }

    #[test]
    fn header_and_entries_ignore_comments_and_quoted_directives() {
        let source = format!(
            "// .version 1.0\n/* .target fake, debug */\n{HEADER}\
             .file 1 \".debug_info .loc .visible .entry fake(.param .u64 p) {{}}\"\n\
             .entry real(.param /* alignment */ .align 8 .b8 args[16]) {{\n\
             // .loc 1 2 3\n.local .b8 storage[8]; ret; }}\n"
        );
        let module = PtxModule::parse(&source).unwrap();
        let header = module.header();
        assert_eq!(header.version(), 88);
        assert_eq!(header.target(), "sm_90a");
        assert_eq!(header.address_size(), Some(64));
        assert!(!header.debug());
        assert!(!header.debug_info());
        assert!(!header.locations());
        assert_eq!(header.exported_entry_count(), 0);
        assert_eq!(header.ptxas_flags(), &["-O3"]);
        let entries = module.entries().unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!((entries[0].name.as_str(), entries[0].parameter_bytes), ("real", 16));
        let lines = source.replace("ret;", ".loc 1 2 3\nret;");
        assert_eq!(
            PtxModule::parse(&lines).unwrap().header().ptxas_flags(),
            &["-O3", "--generate-line-info"]
        );
        let debug = lines.replace("sm_90a", "sm_90a, debug");
        assert_eq!(PtxModule::parse(&debug).unwrap().header().ptxas_flags(), &["-O0"]);
        let exports = source.replace(".entry real", ".visible /* export */\n.entry real");
        let debug_info = format!("{exports}.section .debug_info {{}}");
        let header = PtxHeader::parse(&debug_info).unwrap();
        assert!(header.debug_info());
        assert!(!header.debug());
        assert_eq!(header.exported_entry_count(), 1);
    }

    #[test]
    fn header_rejects_ambiguous_or_missing_facts_without_restricting_kernel_abi() {
        for source in [
            "",
            ".version 8.8",
            ".target sm_89",
            ".version 8.88\n.target sm_89",
            ".version 8.8\n.version 8.7\n.target sm_89",
            ".version 8.8\n.target sm_89\n.target sm_90",
            ".version 8.8\n.target sm_89,\n.address_size 64",
        ] {
            assert!(PtxModule::parse(source).is_err(), "{source}");
        }
        let zero_args = format!("{HEADER}.entry empty() {{ ret; }}");
        let module = PtxModule::parse(&zero_args).unwrap();
        assert!(module.entries().unwrap_err().contains("empty: expected at least one"));
    }
}
