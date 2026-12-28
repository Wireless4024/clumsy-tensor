//! Fixed query fields are single-use. Only text values are form-decoded;
//! numeric limits and field names use their literal wire spelling.
use super::ApiError;

pub(super) fn fields<'a, const N: usize>(
    raw: &'a str,
    names: [&str; N],
    malformed: impl Fn() -> ApiError,
    unexpected: impl Fn() -> ApiError,
) -> Result<[Option<&'a str>; N], ApiError> {
    let mut values = [None; N];
    for part in raw.split('&') {
        let (key, value) = part.split_once('=').ok_or_else(&malformed)?;
        let index = names.iter().position(|&name| name == key).ok_or_else(&unexpected)?;
        if values[index].replace(value).is_some() {
            return Err(unexpected());
        }
    }
    Ok(values)
}

pub(super) fn decode(value: &str) -> Option<String> {
    let mut decoded = Vec::with_capacity(value.len());
    let mut bytes = value.bytes();
    while let Some(byte) = bytes.next() {
        decoded.push(match byte {
            b'+' => b' ',
            b'%' => {
                let high = (bytes.next()? as char).to_digit(16)?;
                let low = (bytes.next()? as char).to_digit(16)?;
                (high * 16 + low) as u8
            }
            byte => byte,
        });
    }
    String::from_utf8(decoded).ok()
}

pub(super) fn text(value: &str) -> Result<String, ApiError> {
    decode(value).ok_or_else(|| ApiError::invalid("q", "the model search must be valid URL-encoded text"))
}
