//! Read the stable image-manifest carrier from the selected executable bytes.
use crate::PtxModule;
#[cfg(feature = "elf")]
use clumsy_rustflags::image::SECTION;
use clumsy_rustflags::image::SYMBOL;
pub use clumsy_rustflags::image::{
    Capabilities,
    DenseMma,
    I8Mmq,
    ImageBackend,
    ImageManifest,
    MmaImplementation,
};

impl PtxModule<'_> {
    /// Decode the named byte global, checking its compile facts against the
    /// actual PTX header. Absence is valid for foreign images; a recognized but
    /// malformed carrier or unsupported schema is an error.
    pub fn manifest(&self) -> Result<Option<ImageManifest<String>>, String> {
        let Some(bytes) = self.manifest_bytes()? else {
            return Ok(None);
        };
        let manifest = ImageManifest::decode(&bytes).map_err(|e| e.to_string())?;
        if manifest.backend != ImageBackend::Cuda
            || manifest.cpu != self.header().target()
            || manifest.ptx != Some(self.header().version())
        {
            return Err("image manifest contradicts the emitted PTX header".into());
        }
        Ok(Some(manifest.map_strings(String::from)))
    }

    fn manifest_bytes(&self) -> Result<Option<Vec<u8>>, String> {
        if !self.source().contains(SYMBOL) {
            return Ok(None);
        }
        let mut tokens = crate::ptx_words::words(self.source()).peekable();
        let mut depth = 0usize;
        let mut found = None;
        while let Some(token) = tokens.next() {
            match token {
                "{" => depth += 1,
                "}" => depth = depth.saturating_sub(1),
                ".global" | ".const" if depth == 0 => {
                    let mut declaration = Vec::new();
                    let initialized = loop {
                        match tokens.next() {
                            Some("=") => break true,
                            Some(";") | None => break false,
                            Some(word) => declaration.push(word),
                        }
                    };
                    let Some(index) = declaration.iter().position(|word| *word == SYMBOL) else {
                        continue;
                    };
                    if found.is_some() {
                        return Err("duplicate image manifest carrier in PTX".into());
                    }
                    if !initialized || index == 0 || declaration[index - 1] != ".b8" {
                        return Err("image manifest must be an initialized PTX byte array".into());
                    }
                    let ["[", length, "]"] = declaration[index + 1..] else {
                        return Err("invalid PTX image manifest array bound".into());
                    };
                    let length = crate::ptx_uint(length).ok_or("invalid PTX image manifest array bound")?;
                    // A valid record ends in non-NUL text. Its explicit byte
                    // initializer cannot be larger than its PTX source; bound
                    // allocation before reading untrusted array dimensions.
                    if length > self.source().len() {
                        return Err("PTX image manifest array is too large".into());
                    }
                    if tokens.next() != Some("{") {
                        return Err("missing PTX image manifest initializer".into());
                    }
                    let mut bytes = Vec::new();
                    while tokens.peek() != Some(&"}") {
                        let value = tokens
                            .next()
                            .and_then(crate::ptx_uint)
                            .and_then(|value| u8::try_from(value).ok())
                            .ok_or("invalid PTX image manifest byte")?;
                        if bytes.len() == length {
                            return Err("PTX image manifest initializer exceeds its bound".into());
                        }
                        bytes.push(value);
                        if tokens.peek() != Some(&"}") && tokens.next() != Some(",") {
                            return Err("invalid PTX image manifest byte separator".into());
                        }
                    }
                    tokens.next();
                    if tokens.next() != Some(";") {
                        return Err("unterminated PTX image manifest declaration".into());
                    }
                    bytes.resize(length, 0);
                    found = Some(bytes);
                }
                _ => {}
            }
        }
        Ok(found)
    }
}

/// Read CUDA PTX/cubin or an AMD code object's named manifest. The result owns
/// its text so a loader can cache it beside, without borrowing, its image bytes.
/// An assembled CUDA image may target a newer GPU than its compiler input;
/// the manifest retains those original compile facts.
#[cfg(feature = "elf")]
pub fn image_manifest(bytes: &[u8], backend: ImageBackend) -> Result<Option<ImageManifest<String>>, String> {
    if backend == ImageBackend::Cuda && !bytes.starts_with(b"\x7fELF") {
        let text = clumsy_simd::utf8::from_utf8(bytes).map_err(|e| format!("PTX manifest input: {e}"))?;
        return PtxModule::parse(text)?.manifest();
    }
    use object::{
        Object,
        ObjectSection,
        ObjectSymbol,
        read::elf::FileHeader,
    };
    let file =
        object::read::elf::ElfFile64::<object::LittleEndian>::parse(bytes).map_err(|e| format!("manifest ELF: {e}"))?;
    let expected = match backend {
        ImageBackend::Cuda => object::elf::EM_CUDA,
        ImageBackend::Hip => object::elf::EM_AMDGPU,
    };
    if file.elf_header().e_machine(object::LittleEndian) != expected {
        return Err("image manifest ELF machine contradicts the selected backend".into());
    }
    let mut payload = None;
    match backend {
        ImageBackend::Cuda => {
            for symbol in file.symbols() {
                if symbol.name().map_err(|e| format!("manifest symbol: {e}"))? != SYMBOL {
                    continue;
                }
                if payload.is_some() {
                    return Err("duplicate image manifest symbol in cubin".into());
                }
                if symbol.is_undefined() || symbol.kind() != object::SymbolKind::Data {
                    return Err("cubin image manifest is not a defined data symbol".into());
                }
                let section = file
                    .section_by_index(symbol.section_index().ok_or("manifest symbol has no section")?)
                    .map_err(|e| format!("manifest symbol section: {e}"))?;
                let offset = symbol
                    .address()
                    .checked_sub(section.address())
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or("manifest symbol offset overflow")?;
                let size = usize::try_from(symbol.size()).map_err(|_| "manifest symbol size overflow")?;
                let end = offset.checked_add(size).ok_or("manifest symbol range overflow")?;
                payload = Some(
                    section
                        .data()
                        .map_err(|e| format!("manifest section bytes: {e}"))?
                        .get(offset..end)
                        .ok_or("manifest symbol exceeds its section")?,
                );
            }
        }
        ImageBackend::Hip => {
            for section in file.sections() {
                if section.name().map_err(|e| format!("manifest section: {e}"))? != SECTION {
                    continue;
                }
                if payload.is_some() {
                    return Err("duplicate image manifest section in HSA image".into());
                }
                payload = Some(section.data().map_err(|e| format!("manifest section bytes: {e}"))?);
            }
        }
    }
    payload
        .map(|payload| {
            let manifest = ImageManifest::decode(payload).map_err(|e| e.to_string())?;
            if manifest.backend != backend {
                return Err("image manifest backend contradicts its executable".into());
            }
            Ok(manifest.map_strings(String::from))
        })
        .transpose()
}

#[cfg(test)]
mod tests {
    use super::*;
    const RECORD: ImageManifest<&str> = ImageManifest {
        backend: ImageBackend::Cuda,
        cpu: "sm_89",
        ptx: Some(88),
        wave: 32,
        target_features: "sm_80,sm_89",
        compute_features: "",
        package_features: None,
        capabilities: Capabilities::NONE,
    };
    fn declaration(bytes: &[u8]) -> String {
        format!(
            ".visible .global .align 1 .b8 {SYMBOL}[{}] = {{{}}};\n",
            bytes.len(),
            bytes.iter().map(u8::to_string).collect::<Vec<_>>().join(", ")
        )
    }
    fn module(declarations: &str) -> String {
        format!(
            ".version 8.8\n.target sm_89\n.address_size 64\n{declarations}\n.entry actual(.param .u32 x) {{ret;}}\n"
        )
    }
    #[test]
    fn named_payload_is_separate_from_entries_and_ignores_comment_decoys() {
        let bytes = RECORD.encode::<{ RECORD.encoded_len() }>();
        let declaration = declaration(&bytes);
        let source = module(&format!("/* {declaration} */\n.file 1 \"{SYMBOL}\"\n{declaration}"));
        let parsed = PtxModule::parse(&source).unwrap();
        assert_eq!(
            parsed.manifest().unwrap(),
            Some(RECORD.clone().map_strings(String::from))
        );
        assert_eq!(
            parsed
                .entries()
                .unwrap()
                .iter()
                .map(|entry| entry.name.as_str())
                .collect::<Vec<_>>(),
            ["actual"]
        );
        let foreign = module(&format!("/* {declaration} */\n"));
        assert_eq!(PtxModule::parse(&foreign).unwrap().manifest().unwrap(), None);
    }
    #[test]
    fn recognized_invalid_carriers_and_header_contradictions_are_errors() {
        let bytes = RECORD.encode::<{ RECORD.encoded_len() }>();
        let good = declaration(&bytes);
        for bad in [
            format!("{good}{good}"),
            good.replace(".b8", ".b32"),
            good.replace(" = ", "; // "),
            good.replace(&format!("[{}]", bytes.len()), "[1]"),
            good.replace(", 76,", ", 256,"),
            good.replace("[", "[999999999999"),
        ] {
            assert!(PtxModule::parse(&module(&bad)).unwrap().manifest().is_err(), "{bad}");
        }
        assert!(
            PtxModule::parse(&module(&good).replace(".target sm_89", ".target sm_90"))
                .unwrap()
                .manifest()
                .is_err()
        );
        assert!(
            PtxModule::parse(&module(&good).replace(".version 8.8", ".version 8.7"))
                .unwrap()
                .manifest()
                .is_err()
        );
        let mut version = bytes;
        version[8] = 2;
        assert!(
            PtxModule::parse(&module(&declaration(&version)))
                .unwrap()
                .manifest()
                .unwrap_err()
                .contains("unsupported")
        );
    }
}
