//! Release collections are plain tars of the compressed modules and their receipts.
use super::{
    ImageStore,
    digest,
};
use std::{
    fs,
    io,
    path::Path,
};

impl ImageStore {
    /// Install one backend's release tar into this store. The caller supplies a trusted
    /// digest and, only on a cache miss, writes the download to the given staging path.
    /// Both the archives and the receipts must be authenticated before unpacking either.
    pub fn install_release(
        &self,
        cache: &Path,
        expected_sha256: &str,
        download: impl FnOnce(&Path) -> io::Result<()>,
    ) -> io::Result<()> {
        let unpack = |path: &Path| {
            let bytes = fs::read(path)?;
            let actual = digest(&bytes);
            if actual != expected_sha256 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{}: expected SHA-256 {expected_sha256}, got {actual}", cache.display()),
                ));
            }
            tar::Archive::new(&bytes[..]).unpack(self.directory())
        };
        if cache.try_exists()? {
            return unpack(cache);
        }
        let part = cache.with_extension("tar.part");
        download(&part)
            .and_then(|()| unpack(&part))
            .and_then(|()| fs::rename(&part, cache))
            .inspect_err(|_| {
                let _ = fs::remove_file(&part);
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_pinned_collections_can_populate_the_store_or_cache() -> io::Result<()> {
        let dir = std::env::temp_dir().join(format!("clumsy-release-{}", std::process::id()));
        fs::create_dir(&dir)?;
        let store = ImageStore::new(dir.join("images"));
        let cache = dir.join("cuda.tar");
        let member = "nn.cuda.receipt.json";
        let mut tar = tar::Builder::new(Vec::new());
        super::super::append(&mut tar, member, b"receipt")?;
        let bytes = tar.into_inner()?;
        let hash = digest(&bytes);
        let wrong = digest(b"wrong release");
        let error = store
            .install_release(&cache, &wrong, |path| fs::write(path, &bytes))
            .unwrap_err();
        assert!(error.to_string().contains(&wrong) && error.to_string().contains(&hash));
        assert!(!cache.exists() && !store.directory().exists());

        store.install_release(&cache, &hash, |path| fs::write(path, bytes))?;
        let receipt = store.directory().join(member);
        fs::remove_file(&receipt)?;
        store.install_release(&cache, &hash, |_| panic!("download on cache hit"))?;
        assert_eq!(fs::read(&receipt)?, b"receipt");

        fs::write(&cache, b"wrong release")?;
        let error = store
            .install_release(&cache, &hash, |_| panic!("replaced corrupt cache"))
            .unwrap_err();
        assert!(error.to_string().contains(&hash) && error.to_string().contains(&wrong));
        fs::remove_dir_all(dir)
    }
}
