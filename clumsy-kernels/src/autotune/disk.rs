//! Optional cross-process storage of configuration records, not invocation state.
use super::{
    AutotunableImpl,
    TuningLevel,
    TuningNamespace,
    TuningRecord,
};
use core::fmt::Write as _;
use sha2::{
    Digest,
    Sha256,
};
use std::{
    env,
    fs,
    io::{
        self,
        BufReader,
        Write,
    },
    path::{
        Path,
        PathBuf,
    },
    string::String,
    sync::atomic::{
        AtomicU64,
        Ordering,
    },
};

fn hex(bytes: &[u8]) -> String {
    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(text, "{byte:02x}").unwrap();
    }
    text
}

#[derive(Clone)]
pub(super) struct DiskCache(PathBuf);
impl DiskCache {
    pub(super) fn from_env(namespace: &TuningNamespace) -> Option<Self> {
        crate::profiling::tuning_disk_configured();
        let root = env::var_os("CLUMSY_KERNEL_AUTOTUNE_CACHE_DIR").filter(|p| !p.is_empty())?;
        Self::at(Path::new(&root), namespace)
    }

    pub(super) fn at(root: &Path, namespace: &TuningNamespace) -> Option<Self> {
        let compatibility = hex(&Sha256::digest(
            serde_json::to_vec(&(namespace.backend.name(), namespace.compatibility.as_ref())).ok()?,
        ));
        let module = namespace.module;
        // Catalogue names remain readable; external module names cannot escape the cache root.
        let name = if !module.is_empty()
            && module
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            String::from(module)
        } else {
            std::format!("~{}", hex(&Sha256::digest(module.as_bytes())))
        };
        // The v3 namespace requires searches to compare an inherited profile
        // recipe. Records from namespaces without that policy are incompatible.
        // Only the supplied namespace identities are hashed here.
        Some(Self(
            root.join("v3")
                .join(compatibility)
                .join(name)
                .join(hex(&Sha256::digest(&namespace.executable))),
        ))
    }

    pub(super) fn heap_bytes(&self) -> usize {
        self.0.capacity()
    }

    fn entry<I: AutotunableImpl>(&self, key: &I::Key) -> Option<PathBuf> {
        let signature = serde_json::to_vec(&(I::CACHE_FAMILY, key)).ok()?;
        Some(self.0.join(hex(&Sha256::digest(signature))))
    }

    pub(super) fn load<I: AutotunableImpl>(&self, key: &I::Key) -> Option<TuningRecord<I>> {
        crate::profiling::tuning_disk_read();
        let entry = self.entry::<I>(key)?;
        // Separate levels so a shallower search cannot overwrite a deeper winner.
        [TuningLevel::Parameters, TuningLevel::Plans]
            .into_iter()
            .find_map(|level| {
                let file = fs::File::open(entry.with_extension(std::format!("{}.json", level as u8))).ok()?;
                let (saved_key, record): (I::Key, TuningRecord<I>) =
                    serde_json::from_reader(BufReader::new(file)).ok()?;
                (saved_key == *key && record.searched_level == level).then_some(record)
            })
    }

    pub(super) fn save<I: AutotunableImpl>(&self, key: &I::Key, record: &TuningRecord<I>) {
        crate::profiling::tuning_disk_written();
        if let Some(entry) = self.entry::<I>(key)
            && let Ok(bytes) = serde_json::to_vec(&(key, record))
        {
            // Cache storage is best effort: a read-only/full directory must not fail a successful operation.
            let path = entry.with_extension(std::format!("{}.json", record.searched_level as u8));
            if let Err(error) = publish(&path, &bytes) {
                static WARNED: std::sync::Once = std::sync::Once::new();
                WARNED.call_once(|| {
                    log::warn!(
                        "kernel tuning cache publication failed at {}: {error}; continuing without persistence",
                        path.display()
                    );
                });
            }
        }
    }
}

fn publish(path: &Path, bytes: &[u8]) -> io::Result<()> {
    static SERIAL: AtomicU64 = AtomicU64::new(0);
    fs::create_dir_all(path.parent().unwrap())?;
    let temp = path.with_extension(std::format!(
        "{}.{}.tmp",
        std::process::id(),
        SERIAL.fetch_add(1, Ordering::Relaxed)
    ));
    let mut file = fs::File::create_new(&temp)?;
    let written = file.write_all(bytes);
    drop(file);
    let result = written.and_then(|()| fs::rename(&temp, path));
    if result.is_err() {
        let _ = fs::remove_file(temp);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        BackendKey,
        autotune::{
            NoMeasurement,
            TuningCache,
            TuningOptions,
            tests::Single,
        },
    };

    struct Root(PathBuf);
    impl Root {
        fn new() -> Self {
            static SERIAL: AtomicU64 = AtomicU64::new(0);
            let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/autotune-tests");
            fs::create_dir_all(&base).unwrap();
            loop {
                let path = base.join(std::format!(
                    "{}-{}",
                    std::process::id(),
                    SERIAL.fetch_add(1, Ordering::Relaxed)
                ));
                match fs::create_dir(&path) {
                    Ok(()) => return Self(path),
                    Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                    Err(error) => panic!("create test cache: {error}"),
                }
            }
        }
    }
    impl Drop for Root {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    fn namespace() -> TuningNamespace {
        TuningNamespace::new(BackendKey::new("host-test"), "logical", b"compat-v1", b"executable-v1")
    }
    fn key() -> <Single as AutotunableImpl>::Key {
        ([8, 8], [8, 1], clumsy_compute::DType::F32)
    }
    fn record(level: TuningLevel) -> TuningRecord<Single> {
        TuningRecord {
            searched_level: level,
            parameters: Single,
        }
    }

    #[test]
    fn persisted_namespace_separates_backend_module_compatibility_and_executable() {
        let root = Root::new();
        let original = namespace();
        let cache = DiskCache::at(&root.0, &original).unwrap();
        let winner = record(TuningLevel::Parameters);
        cache.save::<Single>(&key(), &winner);
        assert_eq!(
            DiskCache::at(&root.0, &original).unwrap().load::<Single>(&key()),
            Some(winner)
        );
        for changed in [
            TuningNamespace::new(BackendKey::new("other-host"), "logical", b"compat-v1", b"executable-v1"),
            TuningNamespace::new(BackendKey::new("host-test"), "alias", b"compat-v1", b"executable-v1"),
            TuningNamespace::new(BackendKey::new("host-test"), "logical", b"compat-v2", b"executable-v1"),
            TuningNamespace::new(BackendKey::new("host-test"), "logical", b"compat-v1", b"executable-v2"),
        ] {
            assert!(
                DiskCache::at(&root.0, &changed)
                    .unwrap()
                    .load::<Single>(&key())
                    .is_none()
            );
        }
        let unusual = TuningNamespace::new(BackendKey::new("../backend"), "../module", b"compat", b"code");
        let scoped = DiskCache::at(&root.0, &unusual).unwrap();
        assert!(scoped.0.starts_with(root.0.join("v3")));
        assert!(
            !scoped
                .0
                .components()
                .any(|part| part == std::path::Component::ParentDir)
        );
    }

    #[test]
    fn previous_selection_policy_is_a_cache_miss() {
        let root = Root::new();
        let cache = DiskCache::at(&root.0, &namespace()).unwrap();
        let winner = record(TuningLevel::Plans);
        cache.save::<Single>(&key(), &winner);
        fs::rename(root.0.join("v3"), root.0.join("v2")).unwrap();
        assert!(cache.load::<Single>(&key()).is_none());
        cache.save::<Single>(&key(), &winner);
        assert_eq!(cache.load::<Single>(&key()), Some(winner));
        assert!(root.0.join("v2").is_dir());
    }

    #[test]
    fn persisted_key_effort_and_invalid_json_are_checked() {
        let root = Root::new();
        let cache = DiskCache::at(&root.0, &namespace()).unwrap();
        let entry = cache.entry::<Single>(&key()).unwrap().with_extension("2.json");
        let mut wrong_key = key();
        wrong_key.0 = [4, 8];
        publish(
            &entry,
            &serde_json::to_vec(&(wrong_key, record(TuningLevel::Parameters))).unwrap(),
        )
        .unwrap();
        assert!(cache.load::<Single>(&key()).is_none());
        publish(
            &entry,
            &serde_json::to_vec(&(key(), record(TuningLevel::Plans))).unwrap(),
        )
        .unwrap();
        assert!(cache.load::<Single>(&key()).is_none());
        publish(&entry, b"invalid JSON").unwrap();
        assert!(cache.load::<Single>(&key()).is_none());
    }

    #[test]
    fn deeper_persisted_record_is_reused_without_a_timer() {
        let root = Root::new();
        let disk = DiskCache::at(&root.0, &namespace()).unwrap();
        disk.save::<Single>(&key(), &record(TuningLevel::Parameters));
        disk.save::<Single>(&key(), &record(TuningLevel::Plans));
        let mut cache = TuningCache::<Single> {
            disk: Some(disk),
            ..TuningCache::default()
        };
        let mut runs = 0;
        // The test family has no pointers or external side effects.
        unsafe {
            cache.execute(
                &mut runs,
                &key(),
                TuningOptions::new(TuningLevel::Parameters),
                &mut NoMeasurement,
            )
        }
        .unwrap();
        assert_eq!(runs, 1);
        assert_eq!(cache.get(&key()), Some(&record(TuningLevel::Parameters)));
    }

    #[test]
    fn failed_publication_preserves_execution_and_in_memory_winners() {
        let root = Root::new();
        let blocked = root.0.join("not-a-directory");
        fs::write(&blocked, b"unchanged").unwrap();
        let disk = DiskCache::at(&blocked, &namespace()).unwrap();
        let mut runs = 0;
        for _ in 0..2 {
            let mut cache = TuningCache::<Single> {
                disk: Some(disk.clone()),
                ..TuningCache::default()
            };
            // SAFETY: this test family only increments the supplied counter.
            let selected = unsafe {
                cache.execute_with(
                    &mut runs,
                    &key(),
                    TuningOptions::new(TuningLevel::Parameters),
                    |_, _, _, _| panic!("a singleton menu does not measure"),
                )
            }
            .unwrap();
            assert_eq!(selected, Single);
            assert_eq!(cache.get(&key()), Some(&record(TuningLevel::Parameters)));
        }
        assert_eq!(runs, 2);
        assert!(disk.load::<Single>(&key()).is_none());
        assert_eq!(fs::read(blocked).unwrap(), b"unchanged");
    }
}
