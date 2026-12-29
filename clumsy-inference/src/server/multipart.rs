//! Bounded, wire-order parts. Endpoints validate scalar values and file types
//! as they arrive, before reading or retaining any later part.
use super::*;
use multer::{
    Constraints,
    Multipart,
    SizeLimit,
};
use std::collections::BTreeSet;

pub(super) struct Spec {
    pub body_limit: usize,
    pub file_limit: usize,
    pub file_error_param: &'static str,
    pub scalar_limit: u64,
    pub files: &'static [&'static str],
    pub scalars: &'static [&'static str],
}

impl Spec {
    pub async fn read(&self, request: Request<Incoming>) -> Result<Form, ApiError> {
        let content_type = request
            .headers()
            .get(hyper::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .ok_or_else(|| ApiError::invalid("body", "multipart Content-Type is required"))?;
        let boundary = multer::parse_boundary(content_type).map_err(body_error)?;
        self.parse(body_limit(request, self.body_limit).await?, &boundary)
    }

    pub fn parse(&self, bytes: Bytes, boundary: &str) -> Result<Form, ApiError> {
        if bytes.len() > self.body_limit {
            return Err(ApiError::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                "invalid_body",
                "multipart body exceeds its bounded limit",
            ));
        }
        let stream = futures_util::stream::once(async move { Ok::<_, Infallible>(bytes) });
        let mut limits = SizeLimit::new()
            .whole_stream(self.body_limit as u64)
            .per_field(self.scalar_limit);
        for &name in self.files {
            limits = limits.for_field(name, self.file_limit as u64);
        }
        let names: Vec<_> = self.files.iter().chain(self.scalars).copied().collect();
        let constraints = Constraints::new().allowed_fields(names).size_limit(limits);
        Ok(Form {
            parts: Multipart::with_constraints(stream, boundary, constraints),
            files: self.files,
            file_error_param: self.file_error_param,
        })
    }
}

pub(super) struct Form {
    parts: Multipart<'static>,
    files: &'static [&'static str],
    file_error_param: &'static str,
}
pub(super) struct Upload<F> {
    pub bytes: Vec<u8>,
    pub declared_format: F,
}
impl Form {
    pub async fn uploads<F>(
        mut self,
        mut format: impl FnMut(usize, &str, Option<&str>) -> Result<F, ApiError>,
        mut scalar: impl FnMut(&str, &str) -> Result<(), ApiError>,
    ) -> Result<Vec<Upload<F>>, ApiError> {
        let mut seen = BTreeSet::<Box<str>>::new();
        let mut uploads = Vec::new();
        while let Some(field) = self.parts.next_field().await.map_err(body_error)? {
            let name = field
                .name()
                .ok_or_else(|| ApiError::invalid("body", "every multipart field needs a name"))?
                .to_owned();
            if self.files.contains(&name.as_str()) {
                let declared_format = format(
                    uploads.len(),
                    &name,
                    field.content_type().map(|mime| mime.essence_str()),
                )?;
                let bytes = field
                    .bytes()
                    .await
                    .map_err(|error| ApiError::invalid(self.file_error_param, error.to_string()))?;
                if bytes.is_empty() {
                    return Err(ApiError::invalid(self.files[0], "uploaded file is empty"));
                }
                // Multer limits the field. Detach queued files from its whole-body backing.
                uploads.push(Upload {
                    bytes: bytes.to_vec(),
                    declared_format,
                });
                continue;
            }
            if field.file_name().is_some() || !seen.insert(name.as_str().into()) {
                return Err(ApiError::invalid("body", format!("{name} must be one scalar field")));
            }
            let bytes = field.bytes().await.map_err(body_error)?;
            let value = std::str::from_utf8(&bytes)
                .map_err(|_| ApiError::invalid("body", format!("{name} must be valid UTF-8")))?;
            scalar(&name, value)?;
        }
        Ok(uploads)
    }
}

fn body_error(error: multer::Error) -> ApiError {
    ApiError::invalid("body", error.to_string())
}
