use std::borrow::Cow;

const MARKER: &str = "LAUNCH_BOUNDS:";

/// Move a `// LAUNCH_BOUNDS: maxntid=X,Y,Z [minnctapersm=N]` comment from a
/// CUDA entry body to its header. Unmarked input is borrowed unchanged; an
/// optional driver NUL is preserved. A prepared module can be passed again.
pub fn prepare_launch_bounds(text: &str) -> Result<Cow<'_, str>, String> {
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
                    let (dims, blocks) = parse(arguments)
                        .ok_or("expected LAUNCH_BOUNDS: maxntid=X,Y,Z [minnctapersm=N] (positive integers)")?;
                    result.push_str(&text[copied..brace]);
                    result.push_str(&format!("\n.maxntid {}, {}, {}\n", dims[0], dims[1], dims[2]));
                    if let Some(blocks) = blocks {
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

fn parse(arguments: &str) -> Option<([u32; 3], Option<u32>)> {
    let positive = |s: &str| s.parse::<u32>().ok().filter(|&v| v != 0);
    let mut fields = arguments.split_ascii_whitespace();
    let mut dims = fields.next()?.strip_prefix("maxntid=")?.split(',');
    let xyz = [
        positive(dims.next()?)?,
        positive(dims.next()?)?,
        positive(dims.next()?)?,
    ];
    let blocks = match fields.next() {
        Some(field) => Some(positive(field.strip_prefix("minnctapersm=")?)?),
        None => None,
    };
    (dims.next().is_none() && fields.next().is_none()).then_some((xyz, blocks))
}

#[cfg(test)]
mod tests {
    use super::*;
    const COMMENT: &str = "// LAUNCH_BOUNDS: maxntid=256,1,1 minnctapersm=2";
    #[test]
    fn bounds_belong_only_to_the_containing_entry() {
        let source = format!(
            ".file 1 \"a{{b}}.rs\"\n/* .entry fake() {{ */\n.visible .entry k(\n.param .u32 x\n) {{\n{{ {COMMENT}\n}}\nret; }}\n.entry other() {{ret;}}\0"
        );
        let prepared = prepare_launch_bounds(&source).unwrap();
        let expected = source
            .replacen(") {\n", ") \n.maxntid 256, 1, 1\n.minnctapersm 2\n{\n", 1)
            .replace(COMMENT, "");
        assert_eq!(prepared, expected);
        assert!(matches!(prepare_launch_bounds(&prepared).unwrap(), Cow::Borrowed(_)));
        assert_eq!(
            prepare_launch_bounds(&source.replace(" minnctapersm=2", "")).unwrap(),
            expected.replace(".minnctapersm 2\n", "")
        );
    }
    #[test]
    fn invalid_markers_do_not_silently_change_launch_policy() {
        for source in [
            format!(".func f() {{ {COMMENT}\n}}"),
            format!(".entry k() .reqntid 256 {{ {COMMENT}\n}}"),
            format!(".entry k() {{ {COMMENT}\n{COMMENT}\n}}"),
            format!(".entry k() {{ {}\n}}", COMMENT.replace("256", "0")),
        ] {
            assert!(prepare_launch_bounds(&source).is_err(), "{source}");
        }
    }
}
