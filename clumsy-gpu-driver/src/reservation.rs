//! Optional single-machine development coordination before native device creation.
use crate::{
    Error,
    Result,
};
use std::{
    collections::BTreeMap,
    fs::{
        File,
        OpenOptions,
    },
    path::PathBuf,
    sync::{
        Arc,
        Mutex,
        Weak,
    },
};

// Independent owners (including on other threads) share one open file description.
// Only callers opening the same key may wait behind its operating-system lock.
type Slot = Mutex<Option<File>>;
static SLOTS: Mutex<BTreeMap<PathBuf, Weak<Slot>>> = Mutex::new(BTreeMap::new());
/// Optional single-machine development coordination shared by native and
/// independently registered execution owners. Normal workloads leave it off.
/// Retain this until queued work and device shutdown finish. See the
/// [development lock guide](https://github.com/Wireless4024/clumsy-tensor/blob/main/docs/src/getting-started/environment.md#queue-gpu-jobs-across-checkouts)
/// for configuration and multi-card limits.
pub struct DeviceReservation {
    slot: Option<Arc<Slot>>,
}

impl Drop for DeviceReservation {
    fn drop(&mut self) {
        // Serialize the last descriptor close with the next weak-slot lookup.
        // A weak ref alone expires before the old File has actually closed.
        let _registry = SLOTS.lock().unwrap();
        drop(self.slot.take());
    }
}

impl DeviceReservation {
    /// Apply `CLUMSY_DEVICE_LOCK` before opening a native execution owner.
    /// Unset/off performs no reservation; wait/fail use the configured absolute
    /// path or the backend/ordinal path under `/tmp` on Unix (the system
    /// temporary directory on other platforms).
    pub fn from_env(backend: &str, ordinal: i32) -> Result<Option<Self>> {
        let wait = match std::env::var_os("CLUMSY_DEVICE_LOCK").as_deref() {
            None => return Ok(None),
            Some(mode) => match mode.to_str() {
                Some("off") => return Ok(None),
                Some("wait") => true,
                Some("fail") => false,
                _ => return Err(Error::Invalid("CLUMSY_DEVICE_LOCK must be off, wait or fail")),
            },
        };
        let path = match std::env::var_os("CLUMSY_DEVICE_LOCK_PATH") {
            Some(path) => {
                let path = PathBuf::from(path);
                if !path.is_absolute() {
                    return Err(Error::Invalid("CLUMSY_DEVICE_LOCK_PATH must be an absolute file path"));
                }
                path
            }
            None => {
                // Build jobs often set a checkout-private TMPDIR on Unix.
                #[cfg(unix)]
                let dir = PathBuf::from("/tmp");
                #[cfg(not(unix))]
                let dir = std::env::temp_dir();
                dir.join(format!("clumsy-{}-{ordinal}.lock", backend.to_ascii_lowercase()))
            }
        };
        Self::acquire(path, wait).map(Some)
    }

    fn acquire(path: PathBuf, wait: bool) -> Result<Self> {
        let slot = {
            let mut slots = SLOTS.lock().unwrap();
            slots.retain(|_, weak| weak.strong_count() != 0);
            let entry = slots.entry(path.clone()).or_default();
            entry.upgrade().unwrap_or_else(|| {
                let slot = Arc::new(Mutex::new(None));
                *entry = Arc::downgrade(&slot);
                slot
            })
        };
        let owner = Self { slot: Some(slot) };
        let mut locked = owner.slot.as_ref().unwrap().lock().unwrap();
        if locked.is_none() {
            let io_error = |e: std::io::Error| Error::DeviceLock(format!("{}: {e}", path.display()));
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(&path)
                .map_err(io_error)?;
            if wait {
                file.lock().map_err(io_error)?;
            } else {
                match file.try_lock() {
                    Ok(()) => {}
                    Err(std::fs::TryLockError::WouldBlock) => {
                        return Err(Error::DeviceLock(format!(
                            "GPU reserved by another process ({})",
                            path.display()
                        )));
                    }
                    Err(std::fs::TryLockError::Error(e)) => return Err(io_error(e)),
                }
            }
            *locked = Some(file);
        }
        drop(locked);
        Ok(owner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_threads_share_until_last_owner_drops() {
        let path = std::env::temp_dir().join(format!("clumsy-lock-unit-{}", std::process::id()));
        let first = DeviceReservation::acquire(path.clone(), false).unwrap();
        let second = std::thread::spawn({
            let path = path.clone();
            move || DeviceReservation::acquire(path, false).unwrap()
        })
        .join()
        .unwrap();
        drop(first);
        let probe = OpenOptions::new().read(true).write(true).open(&path).unwrap();
        assert!(matches!(probe.try_lock(), Err(std::fs::TryLockError::WouldBlock)));
        drop(second);
        probe.try_lock().unwrap();
        drop(probe);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn concurrent_local_handoffs_never_report_external_contention() {
        let path = std::env::temp_dir().join(format!("clumsy-handoff-unit-{}", std::process::id()));
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..2048 {
                        drop(DeviceReservation::acquire(path.clone(), false).unwrap());
                    }
                });
            }
        });
        std::fs::remove_file(path).unwrap();
    }
}
