//! Parse copied Hub locations without performing I/O or selecting a transport.
use anyhow::{
    Context,
    Result,
    ensure,
};

pub const MAX_SOURCE_BYTES: usize = 4096;
pub const MAX_REVISION_BYTES: usize = 256;

/// One owner or repository name, not a path or a partial search string.
pub fn is_repo_component(part: &str) -> bool {
    !part.is_empty()
        && !matches!(part, "." | "..")
        && part
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"-_.".contains(&byte))
}

/// Split an `owner/repository` prefix from an optional filename or completion
/// suffix. The caller decides whether to allow a partial path or require a file.
pub fn split_repository(value: &str) -> Option<(&str, &str)> {
    let mut parts = value.splitn(3, '/');
    let owner = parts.next()?;
    let name = parts.next()?;
    if !is_repo_component(owner) || !is_repo_component(name) {
        return None;
    }
    Some((&value[..owner.len() + 1 + name.len()], parts.next().unwrap_or_default()))
}

/// A complete owner/repository pair, with no file or trailing slash.
pub fn is_repository(value: &str) -> bool {
    split_repository(value).is_some_and(|(repository, _)| repository == value)
}

/// Hub refs can contain slashes (`refs/pr/42`), but also become paths under `refs/`.
pub fn is_revision(value: &str) -> bool {
    validate_revision(value).is_ok()
}

pub(super) fn validate_revision(value: &str) -> Result<()> {
    super::validate_relative(value)?;
    ensure!(value.len() <= MAX_REVISION_BYTES, "invalid Hub revision");
    Ok(())
}

/// A model repository and the location named by a public Hugging Face URL.
/// Paths are repository-relative. An empty folder explicitly selects the root,
/// including when a resolved file must clear an inherited folder preference.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HubReference {
    pub repository: Box<str>,
    pub revision: Option<Box<str>>,
    pub subfolder: Option<Box<str>>,
    pub file: Option<Box<str>>,
}

impl HubReference {
    /// Reconcile a copied URL with explicit request fields. Non-URLs are left
    /// to the caller's own grammar (local paths, registry IDs, partial input).
    pub fn resolve_url(
        value: &str,
        revision: Option<&str>,
        subfolder: Option<&str>,
    ) -> Result<Option<Self>, super::SourceError> {
        use super::SourceError::{
            Identifier,
            Revision,
            Subfolder,
        };
        let Some(mut reference) = Self::parse_url(value).map_err(Identifier)? else {
            return Ok(None);
        };
        reference.revision = reference.resolve_revision(revision).map_err(Revision)?.map(Into::into);
        reference.subfolder = reference
            .resolve_subfolder(subfolder)
            .map_err(Subfolder)?
            .map(Into::into);
        Ok(Some(reference))
    }

    /// Parse a copied model repository, tree, blob or resolve URL. Ordinary Hub
    /// IDs and local paths return `None`; other URLs fail instead of becoming
    /// arbitrary download targets. Queries and fragments do not identify files.
    pub fn parse_url(value: &str) -> Result<Option<Self>> {
        let value = value.trim();
        let Some((scheme, rest)) = value.split_once("://") else {
            return Ok(None);
        };
        if scheme.is_empty()
            || !scheme.as_bytes()[0].is_ascii_alphabetic()
            || !scheme
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || b"+.-".contains(&byte))
        {
            return Ok(None);
        }
        ensure!(
            value.len() <= MAX_SOURCE_BYTES && !value.chars().any(char::is_control),
            "Hub URL must be at most 4096 bytes without control characters"
        );
        ensure!(
            scheme.eq_ignore_ascii_case("https") || scheme.eq_ignore_ascii_case("http"),
            "use an HTTPS Hugging Face model URL"
        );
        let (host, path) = rest
            .split_once('/')
            .context("Hub URL must name an owner and repository")?;
        ensure!(
            host.eq_ignore_ascii_case("huggingface.co") || host.eq_ignore_ascii_case("hf.co"),
            "only huggingface.co model URLs are accepted"
        );
        let path = path.split(['?', '#']).next().unwrap_or_default();
        let path = path.strip_suffix('/').unwrap_or(path);
        let mut parts: Vec<_> = path.split('/').collect();
        if parts.first() == Some(&"models") && parts.len() > 2 {
            parts.remove(0);
        } else {
            ensure!(
                !parts.first().is_some_and(|part| matches!(
                    *part,
                    "models"
                        | "datasets"
                        | "spaces"
                        | "kernels"
                        | "buckets"
                        | "collections"
                        | "docs"
                        | "blog"
                        | "settings"
                        | "organizations"
                        | "api"
                )),
                "the URL must name a model repository"
            );
        }
        ensure!(
            parts.len() >= 2 && parts.iter().all(|part| !part.is_empty()),
            "Hub URL must name an owner and repository without empty path segments"
        );
        let owner = decode(parts[0])?;
        let name = decode(parts[1])?;
        ensure!(
            is_repo_component(&owner) && is_repo_component(&name),
            "Hub URL must name an owner and repository"
        );
        let mut result = Self {
            repository: format!("{owner}/{name}").into_boxed_str(),
            revision: None,
            subfolder: None,
            file: None,
        };
        if parts.len() == 2 {
            return Ok(Some(result));
        }
        let folder = parts[2] == "tree";
        ensure!(
            folder || matches!(parts[2], "blob" | "resolve" | "raw" | "blame"),
            "use a Hub repository, tree, blob or resolve URL"
        );
        ensure!(parts.len() >= 4, "Hub file and folder URLs must include a revision");
        let revision_parts = if parts[3] == "refs" && parts.get(4).is_some_and(|kind| matches!(*kind, "pr" | "convert"))
        {
            ensure!(parts.len() >= 6, "Hub special ref is incomplete");
            3
        } else {
            1
        };
        let revision = decode(&parts[3..3 + revision_parts].join("/"))?;
        valid_revision(&revision)?;
        result.revision = Some(revision.into_boxed_str());
        let location = decode(&parts[3 + revision_parts..].join("/"))?;
        if !location.is_empty() {
            valid_path(&location)?;
        }
        if folder {
            result.subfolder = Some(location.into_boxed_str());
        } else {
            ensure!(
                !location.is_empty(),
                "Hub file URL must include a repository-relative filename"
            );
            result.file = Some(location.into_boxed_str());
        }
        Ok(Some(result))
    }

    /// Canonical source identity. Folder selection is carried separately.
    pub fn source(&self) -> Box<str> {
        match &self.file {
            Some(file) => format!("{}/{file}", self.repository).into_boxed_str(),
            None => self.repository.clone(),
        }
    }

    /// Canonical completion query. A copied folder URL browses its children.
    pub fn completion_query(&self) -> Box<str> {
        match &self.file {
            Some(_) => self.source(),
            None => match self.subfolder.as_deref().filter(|path| !path.is_empty()) {
                Some(folder) => format!("{}/{folder}/", self.repository).into_boxed_str(),
                None => format!("{}/", self.repository).into_boxed_str(),
            },
        }
    }

    /// An explicit API selector may agree with the URL, but cannot silently
    /// redirect it. Pass `None` for an inherited/default selector.
    pub fn resolve_revision<'a>(&'a self, explicit: Option<&'a str>) -> Result<Option<&'a str>> {
        if let Some(revision) = explicit {
            valid_revision(revision)?;
        }
        if let (Some(embedded), Some(explicit)) = (self.revision.as_deref(), explicit) {
            ensure!(embedded == explicit, "revision conflicts with the Hugging Face URL");
        }
        Ok(self.revision.as_deref().or(explicit))
    }

    /// Exact files clear an inherited subfolder. Explicit folders may agree
    /// with a tree URL, but cannot redirect it or be added to a file URL.
    pub fn resolve_subfolder<'a>(&'a self, explicit: Option<&'a str>) -> Result<Option<&'a str>> {
        if let Some(folder) = explicit.filter(|folder| !folder.is_empty()) {
            valid_path(folder)?;
        }
        let embedded = if self.file.is_some() {
            Some("")
        } else {
            self.subfolder.as_deref()
        };
        if let (Some(embedded), Some(explicit)) = (embedded, explicit) {
            ensure!(embedded == explicit, "subfolder conflicts with the Hugging Face URL");
        }
        Ok(embedded.or(explicit))
    }
}

fn valid_revision(value: &str) -> Result<()> {
    ensure!(
        is_revision(value),
        "use a Hub revision of 1 to 256 bytes without control characters"
    );
    Ok(())
}

fn valid_path(value: &str) -> Result<()> {
    ensure!(
        !value.contains(['*', '?']) && clumsy_nn::is_asset_path(value),
        "use a relative Hub path without traversal or wildcards"
    );
    Ok(())
}

fn decode(value: &str) -> Result<String> {
    let mut bytes = Vec::with_capacity(value.len());
    let mut input = value.bytes();
    while let Some(byte) = input.next() {
        if byte == b'%' {
            let high = input.next().and_then(|digit| (digit as char).to_digit(16));
            let low = input.next().and_then(|digit| (digit as char).to_digit(16));
            let (Some(high), Some(low)) = (high, low) else {
                anyhow::bail!("invalid percent encoding in Hub URL");
            };
            bytes.push((high * 16 + low) as u8);
        } else {
            bytes.push(byte);
        }
    }
    String::from_utf8(bytes).context("Hub URL path must be UTF-8")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copied_hub_urls_keep_repository_revision_and_location() {
        for (url, repository, revision, folder, file) in [
            (
                "https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
                "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
                None,
                None,
                None,
            ),
            (
                " https://huggingface.co/org/repo/?view=files#card ",
                "org/repo",
                None,
                None,
                None,
            ),
            ("https://hf.co/org/repo", "org/repo", None, None, None),
            ("https://huggingface.co/models/org/repo", "org/repo", None, None, None),
            (
                "https://huggingface.co/org/repo/tree/release",
                "org/repo",
                Some("release"),
                Some(""),
                None,
            ),
            (
                "https://huggingface.co/org/repo/tree/release/vae/",
                "org/repo",
                Some("release"),
                Some("vae"),
                None,
            ),
            (
                "https://huggingface.co/org/repo/blob/main/Q4.gguf?download=true",
                "org/repo",
                Some("main"),
                None,
                Some("Q4.gguf"),
            ),
            (
                "https://huggingface.co/org/repo/resolve/v2/weights/Q8.gguf#L1",
                "org/repo",
                Some("v2"),
                None,
                Some("weights/Q8.gguf"),
            ),
            (
                "https://huggingface.co/org/repo/raw/feature%2Ftest/a%20b+%23.gguf",
                "org/repo",
                Some("feature/test"),
                None,
                Some("a b+#.gguf"),
            ),
            (
                "https://huggingface.co/org/repo/blob/refs/pr/42/config.json",
                "org/repo",
                Some("refs/pr/42"),
                None,
                Some("config.json"),
            ),
            (
                "https://huggingface.co/org/repo/tree/refs/convert/parquet/folder",
                "org/repo",
                Some("refs/convert/parquet"),
                Some("folder"),
                None,
            ),
        ] {
            let parsed = HubReference::parse_url(url).unwrap().unwrap();
            assert_eq!(&*parsed.repository, repository, "{url}");
            assert_eq!(parsed.revision.as_deref(), revision, "{url}");
            assert_eq!(parsed.subfolder.as_deref(), folder, "{url}");
            assert_eq!(parsed.file.as_deref(), file, "{url}");
        }
    }

    #[test]
    fn foreign_ambiguous_and_unsafe_urls_do_not_become_model_sources() {
        for value in [
            "org/repo",
            "org/repo/file.gguf",
            "/models/model",
            "./local",
            "@model/vae.safetensors",
            "/models/https://local",
        ] {
            assert_eq!(HubReference::parse_url(value).unwrap(), None);
        }
        for value in [
            "https://example.com/org/repo",
            "https://huggingface.co.evil/org/repo",
            "https://user@huggingface.co/org/repo",
            "file://huggingface.co/org/repo",
            "https://huggingface.co/org",
            "https://huggingface.co/datasets/org/repo",
            "https://huggingface.co/docs/transformers",
            "https://huggingface.co/settings/tokens",
            "https://huggingface.co/models/search",
            "https://huggingface.co/org/repo/commit/main",
            "https://huggingface.co/org/repo/blob/main",
            "https://huggingface.co/org/repo/tree/refs/pr",
            "https://huggingface.co/org/repo/tree/feature%2F..%2Fother",
            "https://huggingface.co/org/repo/tree/%2Fabsolute",
            "https://huggingface.co/org/repo/tree/feature%2F%2Fother",
            "https://huggingface.co/org/repo/blob/main/../file",
            "https://huggingface.co/org/repo/blob/main/%2e%2e/file",
            "https://huggingface.co/org/repo/blob/main/a%2f..%2ffile",
            "https://huggingface.co/org/repo/blob/main/%2ffile",
            "https://huggingface.co/org/repo/blob/main/a//file",
            "https://huggingface.co/org/repo/blob/main/%00file",
            "https://huggingface.co/org/repo/blob/main/%fffile",
            "https://huggingface.co/org/repo/blob/main/%2",
            "https://huggingface.co/org/repo/blob/main/a%5cfile",
            "https://huggingface.co/org/repo/blob/main/*.gguf",
        ] {
            assert!(HubReference::parse_url(value).is_err(), "accepted {value}");
        }
    }

    #[test]
    fn explicit_selectors_cannot_redirect_an_embedded_url_location() {
        use super::super::{
            PretrainedOptions,
            Source,
            SourceError,
        };
        let url = "https://huggingface.co/org/repo/tree/release/vae";
        let reference = HubReference::parse_url(url).unwrap().unwrap();
        assert_eq!(&*reference.source(), "org/repo");
        assert_eq!(&*reference.completion_query(), "org/repo/vae/");
        assert_eq!(reference.resolve_revision(None).unwrap(), Some("release"));
        assert_eq!(reference.resolve_revision(Some("release")).unwrap(), Some("release"));
        assert!(reference.resolve_revision(Some("main")).is_err());
        assert!(reference.resolve_subfolder(Some("transformer")).is_err());
        let parse = |revision, subfolder| {
            Source::parse(
                url,
                PretrainedOptions {
                    revision,
                    subfolder,
                    ..Default::default()
                },
            )
        };
        assert!(matches!(
            parse(Some("main".into()), None),
            Err(SourceError::Revision(_))
        ));
        assert!(matches!(parse(None, Some("".into())), Err(SourceError::Subfolder(_))));
        let file = HubReference::parse_url("https://huggingface.co/org/repo/resolve/main/Q4.gguf")
            .unwrap()
            .unwrap();
        assert_eq!(&*file.source(), "org/repo/Q4.gguf");
        assert_eq!(file.resolve_subfolder(None).unwrap(), Some(""));
        assert!(file.resolve_subfolder(Some("weights")).is_err());
    }
}
