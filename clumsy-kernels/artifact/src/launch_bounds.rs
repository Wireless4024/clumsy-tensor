use std::borrow::Cow;

const MARKER: &str = "LAUNCH_BOUNDS:";

/// Lower each native marker into its own CUDA entry header. Unmarked input is
/// borrowed unchanged, including an optional driver NUL or already prepared PTX.
pub(super) fn prepare_launch_bounds<'a>(text: &'a str, target: &str) -> Result<Cow<'a, str>, String> {
    if !text.contains(MARKER) {
        return Ok(Cow::Borrowed(text));
    }
    let mut result = String::new();
    let (mut i, mut copied, mut depth) = (0, 0, 0usize);
    let (mut header, mut conflict, mut body) = (false, false, None);
    let bytes = text.as_bytes();
    while i < bytes.len() {
        let start = i;
        i += 1;
        match bytes[start] {
            b'/' if bytes.get(i) == Some(&b'/') => {
                i = start + text[start..].find(['\n', '\r', '\0']).unwrap_or(text.len() - start);
                if let Some(arguments) = text[start + 2..i].trim_start().strip_prefix(MARKER) {
                    let brace = body.ok_or("LAUNCH_BOUNDS outside a PTX entry body")?;
                    if conflict {
                        return Err("duplicate or conflicting launch bounds on PTX entry".into());
                    }
                    let (threads, registers) = parse(arguments).ok_or(
                        "expected LAUNCH_BOUNDS: max_threads=1..1024 [target_registers_per_thread=N] (positive integers)",
                    )?;
                    result.push_str(&text[copied..brace]);
                    result.push_str(&format!("\n.maxntid {threads}, 1, 1\n"));
                    if let Some(registers) = registers {
                        let blocks = blocks_per_sm(target, threads, registers)?;
                        result.push_str(&format!(".minnctapersm {blocks}\n"));
                    }
                    result.push_str(&text[brace..start]);
                    copied = i;
                    conflict = true;
                }
            }
            b'/' if bytes.get(i) == Some(&b'*') => {
                i += 1;
                i += text[i..].find("*/").ok_or("unterminated PTX block comment")? + 2;
            }
            b'"' => {
                while i < bytes.len() {
                    let ch = bytes[i];
                    i += 1;
                    if ch == b'"' {
                        break;
                    }
                    if ch == b'\\' && i < bytes.len() {
                        i += 1;
                    }
                }
            }
            b'{' => {
                if depth == 0 && header {
                    body = Some(start);
                    header = false;
                }
                depth += 1;
            }
            b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    body = None;
                }
            }
            b';' if depth == 0 => header = false,
            b'.' | b'_' | b'$' | b'0'..=b'9' | b'A'..=b'Z' | b'a'..=b'z' => {
                while bytes
                    .get(i)
                    .is_some_and(|b| b.is_ascii_alphanumeric() || b"_$.".contains(b))
                {
                    i += 1;
                }
                if depth == 0 {
                    match &text[start..i] {
                        ".entry" => {
                            header = true;
                            conflict = false;
                        }
                        ".maxntid" | ".reqntid" | ".minnctapersm" | ".maxnreg" if header => conflict = true,
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    if copied == 0 {
        return Ok(Cow::Borrowed(text));
    }
    result.push_str(&text[copied..]);
    Ok(Cow::Owned(result))
}

fn parse(arguments: &str) -> Option<(u32, Option<u32>)> {
    let positive = |s: &str| s.parse::<u32>().ok().filter(|&v| v != 0);
    let mut fields = arguments.split_ascii_whitespace();
    let threads = positive(fields.next()?.strip_prefix("max_threads=")?)?;
    let registers = match fields.next() {
        Some(field) => Some(positive(field.strip_prefix("target_registers_per_thread=")?)?),
        None => None,
    };
    (threads <= 1024 && fields.next().is_none()).then_some((threads, registers))
}

fn blocks_per_sm(target: &str, threads: u32, registers: u32) -> Result<u32, String> {
    // PTX can be packaged before a device is selected. Use its declared SM,
    // not the assembler's destination or the GPU on the build machine.
    let sm = target.parse::<clumsy_rustflags::Sm>().map_err(|e| e.to_string())?;
    let (warp_limit, block_limit) = match sm.number {
        75 => (32, 16),
        86..=88 => (48, 16),
        89 | 110 | 120 | 121 => (48, 24),
        70 | 72 | 80 | 90 | 100 | 101 | 103 => (64, 32),
        _ => return Err(format!("unknown register allocation limits for {target}")),
    };
    // Four partitions of 16,384 registers, in 256-register units per warp.
    // Count whole units within the budget and charge even a partial warp in full.
    let units_per_warp = (registers / 8).max(1);
    let warps = (4 * (64 / units_per_warp)).min(warp_limit);
    Ok((warps / threads.div_ceil(32)).clamp(1, block_limit))
}

#[cfg(test)]
mod tests {
    use super::*;
    const COMMENT: &str = "// LAUNCH_BOUNDS: max_threads=256 target_registers_per_thread=128";
    #[test]
    fn bounds_belong_only_to_the_containing_entry() {
        let source = format!(
            ".file 1 \"a{{b}}.rs\"\n/* .entry fake() {{ */\n.visible .entry k(\n.param .u32 x\n) {{\n{{ {COMMENT}\n}}\nret; }}\n.entry other() {{ret;}}\0"
        );
        let prepared = prepare_launch_bounds(&source, "sm_89").unwrap();
        let expected = source
            .replacen(") {\n", ") \n.maxntid 256, 1, 1\n.minnctapersm 2\n{\n", 1)
            .replace(COMMENT, "");
        assert_eq!(prepared, expected);
        assert!(matches!(
            prepare_launch_bounds(&prepared, "sm_89").unwrap(),
            Cow::Borrowed(_)
        ));
        assert_eq!(
            prepare_launch_bounds(&source.replace(" target_registers_per_thread=128", ""), "sm_89").unwrap(),
            expected.replace(".minnctapersm 2\n", "")
        );
    }
    #[test]
    fn register_budget_respects_warps_and_residency_limits() {
        for (sm, threads, registers, blocks) in [
            ("sm_89", 128, 128, 4),
            ("sm_89", 129, 128, 3),
            ("sm_89", 128, 168, 3),
            ("sm_89", 256, 256, 1),
            ("sm_89", 32, 32, 24),
            ("sm_75", 128, 32, 8),
            ("sm_90a", 128, 32, 16),
        ] {
            assert_eq!(blocks_per_sm(sm, threads, registers).unwrap(), blocks);
        }
    }
    #[test]
    fn invalid_markers_do_not_silently_change_launch_policy() {
        for source in [
            format!(".func f() {{ {COMMENT}\n}}"),
            format!(".entry k() .reqntid 256 {{ {COMMENT}\n}}"),
            format!(".entry k() {{ {COMMENT}\n{COMMENT}\n}}"),
            format!(".entry k() {{ {}\n}}", COMMENT.replace("256", "0")),
            format!(".entry k() {{ {}\n}}", COMMENT.replace("128", "0")),
            format!(".entry k() {{ {}\n}}", COMMENT.replace("256", "1025")),
            format!(
                ".entry k() {{ {}\n}}",
                COMMENT.replace("target_registers_per_thread", "min_blocks")
            ),
        ] {
            assert!(prepare_launch_bounds(&source, "sm_89").is_err(), "{source}");
        }
    }
}
