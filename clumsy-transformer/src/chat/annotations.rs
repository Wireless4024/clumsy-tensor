//! HF generation blocks mark assistant spans. For text rendering they are
//! unconditional blocks; only the statement name changes, not whitespace control.

pub(super) fn for_rendering(template: &str) -> String {
    let mut output = String::with_capacity(template.len());
    let mut rest = template;
    let mut raw = false;
    while let Some((text, tag)) = rest.split_once('{') {
        output.push_str(text);
        output.push('{');
        rest = tag;
        if let Some(body) = tag.strip_prefix('%') {
            let name = body.strip_prefix(['-', '+']).unwrap_or(body).trim_start();
            let n = name.bytes().take_while(u8::is_ascii_alphabetic).count();
            let after = &name[n..];
            let close = after.trim_start();
            if close.strip_prefix(['-', '+']).unwrap_or(close).starts_with("%}") {
                match (&name[..n], raw) {
                    ("endraw", true) => raw = false,
                    ("raw", false) => raw = true,
                    (kind @ ("generation" | "endgeneration"), false) => {
                        output.push_str(&tag[..tag.len() - name.len()]);
                        output.push_str(if kind == "generation" { "if true" } else { "endif" });
                        rest = after;
                        continue;
                    }
                    _ => {}
                }
            }
            if !raw {
                let end = tag_end(body, b"%}");
                output.push_str(&tag[..1 + end]);
                rest = &body[end..];
            }
        } else if !raw {
            let end = if let Some(body) = tag.strip_prefix('{') {
                1 + tag_end(body, b"}}")
            } else if let Some(body) = tag.strip_prefix('#') {
                body.find("#}").map_or(tag.len(), |i| 1 + i + 2)
            } else {
                continue;
            };
            output.push_str(&tag[..end]);
            rest = &tag[end..];
        }
    }
    output.push_str(rest);
    output
}

// MiniJinja parses the tag itself. Find its end without treating delimiters
// inside string literals or dictionary expressions as template boundaries.
fn tag_end(body: &str, close: &[u8; 2]) -> usize {
    let b = body.as_bytes();
    let mut quote = None;
    let mut braces = 0usize;
    let mut i = 0;
    while i < b.len() {
        if let Some(q) = quote {
            if b[i] == b'\\' {
                i += 1;
            } else if b[i] == q {
                quote = None;
            }
        } else if braces == 0 && b[i..].starts_with(close) {
            return i + 2;
        } else {
            match b[i] {
                q @ (b'\'' | b'"') => quote = Some(q),
                b'{' => braces += 1,
                b'}' => braces = braces.saturating_sub(1),
                _ => {}
            }
        }
        i += 1;
    }
    body.len()
}
