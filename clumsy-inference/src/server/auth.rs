//! Optional bearer authentication for the whole HTTP listener, not local stdin.
use super::*;
use hyper::header::{
    AUTHORIZATION,
    HeaderMap,
};
use sha2::{
    Digest,
    Sha256,
};

const ENV: &str = "CLUMSY_INFERENCE_API_KEY";

// Compare fixed-size digests, not secret prefixes. Never format the credential.
#[derive(Clone, Copy)]
pub(super) struct ApiKey([u8; 32]);

impl ApiKey {
    pub fn from_env() -> Result<Option<Self>> {
        let Some(key) = std::env::var_os(ENV) else {
            return Ok(None);
        };
        let key = key
            .to_str()
            .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_graphic()))
            .with_context(|| format!("{ENV} must be a nonempty ASCII token without whitespace"))?;
        Ok(Some(Self(Sha256::digest(key).into())))
    }

    pub fn authorize(&self, headers: &HeaderMap) -> Result<(), ApiError> {
        let mut values = headers.get_all(AUTHORIZATION).iter();
        if let Some((scheme, token)) = values
            .next()
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.split_once(' '))
            && values.next().is_none()
            && scheme.eq_ignore_ascii_case("Bearer")
            && Sha256::digest(token.trim_start_matches(' '))[..] == self.0
        {
            return Ok(());
        }
        Err(ApiError::new(
            StatusCode::UNAUTHORIZED,
            "unauthorized",
            "valid bearer token required",
        ))
    }
}
