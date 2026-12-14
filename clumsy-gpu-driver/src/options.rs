/// How an execution owner completes host waits for submitted GPU work.
///
/// This is a host completion policy. It does not change native context flags,
/// stream ordering, allocation policy or the ownership of submitted resources.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum CompletionMode {
    /// Query completion and yield cooperatively while work is pending.
    #[default]
    Cooperative,
    /// Wait for native completion on the calling thread.
    Blocking,
}

/// Immutable host behavior selected when an execution owner is created.
/// [`Default`] is deterministic and does not inspect the environment.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DeviceOptions {
    pub completion: CompletionMode,
}

impl DeviceOptions {
    /// Read `CLUMSY_GPU_COMPLETION` once. Accepted values are `cooperative`
    /// and `blocking`; an unset value selects [`CompletionMode::Cooperative`].
    /// Empty, unrecognized and non-Unicode values are errors.
    pub fn from_env() -> crate::Result<Self> {
        Self::from_env_value(std::env::var_os("CLUMSY_GPU_COMPLETION").as_deref())
    }

    fn from_env_value(value: Option<&std::ffi::OsStr>) -> crate::Result<Self> {
        let completion = match value.map(std::ffi::OsStr::to_str) {
            None | Some(Some("cooperative")) => CompletionMode::Cooperative,
            Some(Some("blocking")) => CompletionMode::Blocking,
            _ => {
                return Err(crate::Error::Invalid(
                    "CLUMSY_GPU_COMPLETION must be cooperative or blocking",
                ));
            }
        };
        Ok(Self { completion })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn defaults_and_environment_values_are_explicit() {
        assert_eq!(DeviceOptions::default().completion, CompletionMode::Cooperative);
        for (value, expected) in [
            (None, CompletionMode::Cooperative),
            (Some(OsStr::new("cooperative")), CompletionMode::Cooperative),
            (Some(OsStr::new("blocking")), CompletionMode::Blocking),
        ] {
            assert_eq!(DeviceOptions::from_env_value(value).unwrap().completion, expected);
        }
        for value in ["", "1", "0", "Blocking", "blocking ", "unknown"] {
            assert!(DeviceOptions::from_env_value(Some(OsStr::new(value))).is_err());
        }
    }

    #[cfg(unix)]
    #[test]
    fn non_unicode_environment_value_is_rejected() {
        use std::os::unix::ffi::OsStrExt;
        assert!(DeviceOptions::from_env_value(Some(OsStr::from_bytes(&[0xff]))).is_err());
    }

    #[cfg(windows)]
    #[test]
    fn non_unicode_environment_value_is_rejected() {
        use std::{
            ffi::OsString,
            os::windows::ffi::OsStringExt,
        };
        let value = OsString::from_wide(&[0xd800]);
        assert!(DeviceOptions::from_env_value(Some(&value)).is_err());
    }
}
