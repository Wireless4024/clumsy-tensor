//! Optional controls carried by stock clients' per-request header support.
use super::*;
use serde::de::DeserializeOwned;

const HEADER: &str = "x-clumsy-options";
const MAX_BYTES: usize = 4096;

/// Endpoint-specific, strict JSON keeps native controls out of SDK request types.
/// Headers cannot change model selection, request bodies or admission policy.
pub(super) fn read<T: DeserializeOwned>(headers: &hyper::HeaderMap) -> Result<Option<T>, ApiError> {
    let mut values = headers.get_all(HEADER).iter();
    let Some(value) = values.next() else { return Ok(None) };
    if values.next().is_some() || value.as_bytes().len() > MAX_BYTES {
        return Err(ApiError::invalid(
            HEADER,
            "send one X-Clumsy-Options JSON object of at most 4096 bytes",
        ));
    }
    serde_json::from_slice(value.as_bytes())
        .map(Some)
        .map_err(|error| ApiError::invalid(HEADER, error.to_string()))
}

pub(super) fn merge<T: PartialEq>(
    field: &'static str,
    body: &mut Option<T>,
    header: Option<T>,
) -> Result<(), ApiError> {
    if let Some(header) = header {
        if body.as_ref().is_some_and(|body| body != &header) {
            return Err(ApiError::invalid(field, "body and X-Clumsy-Options values disagree"));
        }
        *body = Some(header);
    }
    Ok(())
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct TextOptions {
    pub seed: Option<u64>,
    pub thinking_budget: Option<u32>,
    pub answer_reserve_tokens: Option<u32>,
}

#[cfg(feature = "image-io")]
#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ImageOptions {
    pub seed: Option<u64>,
    pub steps: Option<usize>,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn strict_bounded_options_and_conflicts() {
        let mut headers = hyper::HeaderMap::new();
        assert!(read::<TextOptions>(&headers).unwrap().is_none());
        headers.insert(HEADER, r#"{"thinking_budget":32,"seed":721}"#.parse().unwrap());
        let options = read::<TextOptions>(&headers).unwrap().unwrap();
        assert_eq!(options.thinking_budget, Some(32));
        assert_eq!(options.seed, Some(721));
        for invalid in [r#"{"model":"other"}"#, r#"{"seed":1,"seed":2}"#, "[]", "null"] {
            headers.insert(HEADER, invalid.parse().unwrap());
            assert!(read::<TextOptions>(&headers).is_err());
        }
        headers.insert(HEADER, " ".repeat(MAX_BYTES + 1).parse().unwrap());
        assert!(read::<TextOptions>(&headers).is_err());
        headers.insert(HEADER, "{}".parse().unwrap());
        headers.append(HEADER, "{}".parse().unwrap());
        assert!(read::<TextOptions>(&headers).is_err());
        let mut value = Some(3);
        merge("seed", &mut value, Some(3)).unwrap();
        assert!(merge("seed", &mut value, Some(4)).is_err());
        assert_eq!(value, Some(3));
    }
}
