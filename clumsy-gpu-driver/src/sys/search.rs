//! Local runtime lookup, shared with the SDK-free native library probe.
use crate::environment::{
    CUDA,
    ROCM,
    Sdk,
};
use std::{
    env,
    ffi::OsString,
    path::PathBuf,
};

pub(super) struct Library {
    pub variable: &'static str,
    pub sdk: Option<&'static Sdk>,
    pub names: &'static [&'static str],
}

pub(super) const CUBLASLT: Library = Library {
    variable: "CLUMSY_CUBLASLT_LIBRARY",
    sdk: Some(&CUDA),
    names: if cfg!(windows) {
        &["cublasLt64_13.dll", "cublasLt64_12.dll"]
    } else {
        &["libcublasLt.so", "libcublasLt.so.13", "libcublasLt.so.12"]
    },
};
pub(super) const HIPBLASLT: Library = Library {
    variable: "CLUMSY_HIPBLASLT_LIBRARY",
    sdk: Some(&ROCM),
    names: if cfg!(windows) {
        &["libhipblaslt.dll"]
    } else {
        &["libhipblaslt.so.1", "libhipblaslt.so"]
    },
};

impl Library {
    /// Without an exact override or managed bundle, try every SDK root, then the system loader.
    pub fn defaults(&self) -> impl Iterator<Item = OsString> {
        self.sdk
            .into_iter()
            .flat_map(|sdk| {
                sdk.variables
                    .iter()
                    .filter_map(env::var_os)
                    .filter(|value| !value.is_empty())
                    .map(PathBuf::from)
                    .chain((!cfg!(windows)).then(|| PathBuf::from(sdk.fallback)))
            })
            .flat_map(|p| {
                if cfg!(windows) {
                    [p.join("bin"), p.join("bin/x64"), p]
                } else {
                    [p.join("lib"), p.join("lib64"), p]
                }
            })
            .flat_map(|p| self.names.iter().map(move |n| p.join(n).into_os_string()))
            .chain(self.names.iter().map(OsString::from))
    }
}
