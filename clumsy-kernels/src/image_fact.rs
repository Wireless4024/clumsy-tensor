//! Family-owned facts cached with one selected executable.
use crate::Target;
use anyhow::{
    Context,
    Result,
};
use clumsy_compute::image::ImageManifest;
use clumsy_compute::launch::Gpu;
use core::{
    any::{
        Any,
        TypeId,
    },
    ffi::CStr,
};
use std::{
    boxed::Box,
    cell::OnceCell,
    collections::{
        HashMap,
        hash_map::Entry,
    },
    string::String,
};

/// Decode an image property owned by a kernel family. Successful values,
/// including absence, are cached by the reader's type for this loaded image.
/// Errors retain their original context and are retried on the next request.
/// Values must depend only on the image and its device facts: direct descriptors
/// sharing an image also share this cache, even when their logical names differ.
pub trait ImageFact: 'static {
    type Value: 'static;
    fn read(image: &ImageReader<'_>) -> Result<Self::Value>;
}

type SectionReader<'a> = dyn Fn(&str) -> Result<Option<&'a [u8]>> + 'a;
type ManifestReader<'a> = dyn Fn() -> Result<Option<&'a ImageManifest<String>>> + 'a;

/// Read-only access to the selected image, without exposing native handles.
/// Backends supply format parsing and actual export discovery; a family owns
/// the meaning and validation of the data it reads.
pub struct ImageReader<'a> {
    pub(crate) module: &'static str,
    pub(crate) target: &'a Target,
    pub(crate) gpu: Gpu,
    pub(crate) bytes: &'a [u8],
    pub(crate) sections: Option<&'a SectionReader<'a>>,
    pub(crate) exports: &'a dyn Fn(&CStr) -> Result<bool>,
    pub(crate) manifest: &'a ManifestReader<'a>,
}
impl<'a> ImageReader<'a> {
    /// The requesting logical name, for diagnostics only; aliases may share facts.
    pub fn module(&self) -> &'static str {
        self.module
    }
    pub fn target(&self) -> &Target {
        self.target
    }
    /// Device limits with the selected image's compiled wave width.
    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }
    /// Exact retained image bytes (JIT input when CUDA loaded driver PTX).
    pub fn bytes(&self) -> &[u8] {
        self.bytes
    }
    /// Compilation facts decoded once from the selected executable. Foreign
    /// images may have no manifest; recognized malformed records are errors.
    pub fn manifest(&self) -> Result<Option<&'a ImageManifest<String>>> {
        (self.manifest)()
    }
    /// Read a raw section. An unsupported format is an error, not an absent note.
    pub fn section(&self, name: &str) -> Result<Option<&'a [u8]>> {
        self.sections
            .context("selected image format does not expose sections")?(name)
    }
    /// Check the selected executable, independent of host union symbol tables.
    /// CUDA maps the driver's NotFound category to false and retains other
    /// lookup errors. HIP checks the selected image's retained entry metadata.
    pub fn has_export(&self, name: &CStr) -> Result<bool> {
        (self.exports)(name)
    }
}

/// Internal cache passed through the sealed native loader interface. It owns
/// text rather than borrowing sibling image storage. Successful absence is a
/// value; a decoding failure does not initialize the cell.
#[doc(hidden)]
#[derive(Default)]
pub struct ManifestCache(OnceCell<Option<ImageManifest<String>>>);
impl ManifestCache {
    pub(crate) fn read(
        &self,
        decode: impl FnOnce() -> Result<Option<ImageManifest<String>>>,
    ) -> Result<Option<&ImageManifest<String>>> {
        if let Some(value) = self.0.get() {
            return Ok(value.as_ref());
        }
        let value = decode()?;
        Ok(self.0.get_or_init(|| value).as_ref())
    }
}

#[cfg(test)]
pub(crate) struct ManifestRecord<const READER: u8>;
#[cfg(test)]
impl<const READER: u8> ImageFact for ManifestRecord<READER> {
    type Value = (ImageManifest<String>, usize, bool);
    fn read(image: &ImageReader<'_>) -> Result<Self::Value> {
        let manifest = image.manifest()?.context("production fixture has no image manifest")?;
        Ok((
            manifest.clone(),
            core::ptr::from_ref(manifest) as usize,
            image.bytes().starts_with(b"\x7fELF"),
        ))
    }
}

#[derive(Default)]
pub(crate) struct ImageFacts(HashMap<TypeId, Box<dyn Any>>);
impl ImageFacts {
    pub(crate) fn get_or_try_insert<F: ImageFact>(
        &mut self,
        read: impl FnOnce() -> Result<F::Value>,
    ) -> Result<&F::Value> {
        let value = match self.0.entry(TypeId::of::<F>()) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(Box::new(read()?)),
        };
        Ok(value.downcast_ref().expect("image fact type matches its reader"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::Cell;
    struct First;
    struct Second;
    impl ImageFact for First {
        type Value = bool;
        fn read(_: &ImageReader<'_>) -> Result<bool> {
            unreachable!()
        }
    }
    impl ImageFact for Second {
        type Value = bool;
        fn read(_: &ImageReader<'_>) -> Result<bool> {
            unreachable!()
        }
    }

    #[test]
    fn image_fact_cache_keys_readers_caches_false_and_retries_errors() {
        let mut facts = ImageFacts::default();
        let attempts = Cell::new(0);
        let read = || {
            attempts.set(attempts.get() + 1);
            if attempts.get() == 1 {
                return Err(
                    anyhow::Error::new(std::io::Error::from(std::io::ErrorKind::Interrupted)).context("read fact"),
                );
            }
            Ok(false)
        };
        let error = facts.get_or_try_insert::<First>(read).unwrap_err();
        assert_eq!(
            error.downcast_ref::<std::io::Error>().unwrap().kind(),
            std::io::ErrorKind::Interrupted
        );
        assert!(!*facts.get_or_try_insert::<First>(read).unwrap());
        assert!(
            !*facts
                .get_or_try_insert::<First>(|| panic!("cached false must not be read again"))
                .unwrap()
        );
        assert_eq!(attempts.get(), 2);
        assert!(*facts.get_or_try_insert::<Second>(|| Ok(true)).unwrap());
        let mut other_image = ImageFacts::default();
        assert!(*other_image.get_or_try_insert::<First>(|| Ok(true)).unwrap());
    }

    #[test]
    fn manifest_cache_retries_errors_and_caches_absence_or_owned_facts() {
        let absent = ManifestCache::default();
        assert!(absent.read(|| Err(anyhow::anyhow!("decode failed"))).is_err());
        assert!(absent.read(|| Ok(None)).unwrap().is_none());
        assert!(absent.read(|| panic!("absence is cached")).unwrap().is_none());
        let present = ManifestCache::default();
        let manifest = ImageManifest {
            backend: clumsy_compute::image::ImageBackend::Cuda,
            cpu: String::from("sm_80"),
            ptx: Some(84),
            wave: 32,
            target_features: String::new(),
            compute_features: String::new(),
            package_features: None,
            capabilities: clumsy_compute::image::Capabilities::NONE,
        };
        let first = present.read(|| Ok(Some(manifest))).unwrap().unwrap();
        let second = present.read(|| panic!("successful decode is cached")).unwrap().unwrap();
        assert!(core::ptr::eq(first, second));
        assert_eq!(second.cpu, "sm_80");
    }
}
