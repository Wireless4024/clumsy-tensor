//! Decode the response files emitted by rustc's Llbc linker driver.
//!
//! That producer writes UTF-8, one argument per LF-terminated line, and escapes
//! only backslashes and ASCII spaces. Quotes, tabs and empty arguments are
//! literal. This is the producer's format even on a Windows host.

use std::{ffi::OsString, fs};

use anyhow::{Context, Result, bail};

pub fn expand_args(args: impl IntoIterator<Item = OsString>) -> Result<Vec<OsString>> {
    let mut expanded = Vec::new();
    for (index, arg) in args.into_iter().enumerate() {
        let response = (index != 0).then(|| arg.to_str().and_then(|s| s.strip_prefix('@'))).flatten();
        if let Some(path) = response {
            let text = fs::read_to_string(path)
                .with_context(|| format!("cannot read rustc response file {path}"))?;
            for (line_number, line) in text.split_terminator('\n').enumerate() {
                expanded.push(decode_line(line).with_context(|| {
                    format!("invalid rustc response file {path}, line {}", line_number + 1)
                })?);
            }
        } else {
            expanded.push(arg);
        }
    }
    Ok(expanded)
}

fn decode_line(line: &str) -> Result<OsString> {
    let mut decoded = String::with_capacity(line.len());
    let mut chars = line.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some(c @ ('\\' | ' ')) => decoded.push(c),
                Some(c) => bail!("unsupported escape \\{c}; rustc escapes only backslashes and spaces"),
                None => bail!("trailing backslash"),
            }
        } else {
            decoded.push(c);
        }
    }
    Ok(decoded.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{path::PathBuf, sync::atomic::{AtomicUsize, Ordering}};

    struct ResponseFile(PathBuf);

    impl ResponseFile {
        fn new(contents: &[u8]) -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!(
                "clumsy response café's {}-{}.rsp", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::write(&path, contents).unwrap();
            Self(path)
        }

        fn arg(&self) -> OsString {
            let mut arg = OsString::from("@");
            arg.push(&self.0);
            arg
        }
    }

    impl Drop for ResponseFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    #[test]
    fn preserves_windows_paths_and_literal_quotes() {
        let cases = [
            (r"F:\\build\ outputs\\O'Brien\\café.bc", r"F:\build outputs\O'Brien\café.bc"),
            (r"\\\\server\\share\ name\\a.bc", r"\\server\share name\a.bc"),
            (r"\\\\?\\F:\\trailing\\\ space\\", r"\\?\F:\trailing\ space\"),
            (r#""literal"\ 'quotes'\ #hash"#, r#""literal" 'quotes' #hash"#),
        ];
        for (encoded, expected) in cases {
            assert_eq!(decode_line(encoded).unwrap(), OsString::from(expected));
        }
    }

    #[test]
    fn expands_ordered_arguments_in_process() {
        let file = ResponseFile::new(b"--target\nnvptx64-nvidia-cuda\n\n--export-symbol\nkernel\n-o\nF:\\\\build\\ outputs\\\\kernel.ptx\n");
        let result = expand_args([OsString::from("linker"), OsString::from("-v"), file.arg()]).unwrap();
        let expected = ["linker", "-v", "--target", "nvptx64-nvidia-cuda", "", "--export-symbol", "kernel", "-o", r"F:\build outputs\kernel.ptx"];
        assert_eq!(result, expected.map(OsString::from));
    }

    #[test]
    fn preserves_direct_arguments_and_program_name() {
        let args = [OsString::from("@program"), OsString::from("--output"), OsString::from(r"F:\a b\é.ptx")];
        assert_eq!(expand_args(args.clone()).unwrap(), args);
    }

    #[test]
    fn preserves_empty_lines_and_literal_control_characters() {
        let file = ResponseFile::new(b"\n\t\r\n@literal-input\nlast");
        let result = expand_args([OsString::from("linker"), file.arg()]).unwrap();
        assert_eq!(result, ["linker", "", "\t\r", "@literal-input", "last"].map(OsString::from));
    }

    #[test]
    fn reports_malformed_escaping_with_file_and_line() {
        let file = ResponseFile::new(b"--output\nbad\\");
        let error = format!("{:#}", expand_args([OsString::from("linker"), file.arg()]).unwrap_err());
        assert!(error.contains(file.0.to_str().unwrap()));
        assert!(error.contains("line 2") && error.contains("trailing backslash"));
        assert!(decode_line(r"bad\q").is_err());
    }

    #[test]
    fn reports_unreadable_or_non_utf8_response_files() {
        let file = ResponseFile::new(&[0xff]);
        let error = format!("{:#}", expand_args([OsString::from("linker"), file.arg()]).unwrap_err());
        assert!(error.contains("cannot read rustc response file"));
        assert!(error.contains(file.0.to_str().unwrap()));
        fs::remove_file(&file.0).unwrap();
        assert!(expand_args([OsString::from("linker"), file.arg()]).is_err());
    }
}
