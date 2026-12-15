//! Size compression pools by the actual payload, before loading the images.
use super::{
    ArchiveJob,
    Backend,
};
use anyhow::{
    Context,
    Result,
};
use std::{
    fs,
    path::Path,
    sync::{
        Condvar,
        Mutex,
    },
    thread,
};

const MIB: u64 = 1024 * 1024;
pub(super) const JOB_BYTES: u32 = 128 * 1024 * 1024;

fn size(path: &Path) -> Result<u64> {
    fs::metadata(path)
        .map(|metadata| metadata.len())
        .with_context(|| format!("measure {}", path.display()))
}

impl ArchiveJob<'_> {
    /// Count the payloads that go into the tar, not every file read for ABI validation.
    fn payload_bytes(&self) -> Result<u64> {
        let mut bytes = 0_u64;
        for input in &self.inputs {
            bytes = bytes.saturating_add(size(input.image.or(input.ptx).context("missing archive image")?)?);
        }
        // Only non-portable CUDA has an additional PTX member, for the highest numeric SM.
        if let Some(ptx) = self
            .inputs
            .iter()
            .filter(|input| input.image.is_some())
            .max_by_key(|input| input.target.strip_prefix("sm_").and_then(|sm| sm.parse::<u32>().ok()))
            .and_then(|input| input.ptx)
        {
            bytes = bytes.saturating_add(size(ptx)?);
        }
        Ok(bytes)
    }
}

fn workers(bytes: u64, capacity: usize) -> usize {
    if bytes < 200 * MIB {
        return 1;
    }
    let jobs = bytes.div_ceil(u64::from(JOB_BYTES)).min(8);
    capacity.min(jobs as usize)
}

#[cfg(feature = "spirv")]
impl super::Compression {
    /// SPIR-V and WGSL are separate streams and can differ greatly in size.
    pub(crate) fn for_files<'a>(self, paths: impl Iterator<Item = &'a Path>) -> Result<Self> {
        let Self::Distribution { workers: limit } = self else {
            return Ok(self);
        };
        let mut bytes = 0_u64;
        for path in paths {
            bytes = bytes.saturating_add(size(path)?);
        }
        Ok(Self::Distribution {
            workers: workers(bytes, limit as usize) as u32,
        })
    }
}

/// Start the largest family that fits. A single dispatcher reserves all slots
/// at once: no encoder can hold a partial allocation while waiting for more.
fn schedule<T: Send>(
    mut pending: Vec<(u64, T)>,
    capacity: usize,
    publish: impl Fn(T, u32) -> Result<()> + Sync,
) -> Result<()> {
    struct Reservation<'a> {
        count: usize,
        free: &'a Mutex<usize>,
        ready: &'a Condvar,
    }
    impl Drop for Reservation<'_> {
        fn drop(&mut self) {
            *self.free.lock().unwrap() += self.count;
            self.ready.notify_one();
        }
    }

    pending.sort_unstable_by_key(|(bytes, _)| *bytes);
    let free = Mutex::new(capacity);
    let ready = Condvar::new();
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(pending.len());
        let publish = &publish;
        while !pending.is_empty() {
            let mut available = free.lock().unwrap();
            let index = loop {
                if let Some(index) = pending
                    .iter()
                    .rposition(|(bytes, _)| workers(*bytes, capacity) <= *available)
                {
                    break index;
                }
                available = ready.wait(available).unwrap();
            };
            let (bytes, job) = pending.remove(index);
            let count = workers(bytes, capacity);
            *available -= count;
            drop(available);
            let reservation = Reservation {
                count,
                free: &free,
                ready: &ready,
            };
            handles.push(scope.spawn(move || {
                let _reservation = reservation;
                publish(job, count as u32)
            }));
        }
        for handle in handles {
            handle.join().unwrap()?;
        }
        Ok(())
    })
}

/// Publish one solid archive per module after the last target build.
pub fn publish_archives<'a>(backend: Backend, modules: impl IntoIterator<Item = ArchiveJob<'a>>) -> Result<()> {
    let pending = modules
        .into_iter()
        .map(|job| Ok((job.payload_bytes()?, job)))
        .collect::<Result<Vec<_>>>()?;
    let label = backend.constant();
    schedule(pending, crate::image_build::worker_limit()?, |job, workers| {
        let stored = job
            .publish(backend, workers)
            .with_context(|| format!("publish {label} archive for {}", job.module))?;
        println!(
            "{label}_DISTRIBUTION_PASS {} ({} targets) compression_slots={workers}",
            stored.path.display(),
            job.inputs.len()
        );
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workers_follow_payload_size_and_host_limit() {
        assert_eq!(workers(200 * MIB - 1, 32), 1);
        assert_eq!(workers(200 * MIB, 32), 2);
        assert_eq!(workers(256 * MIB, 32), 2);
        assert_eq!(workers(256 * MIB + 1, 32), 3);
        assert_eq!(workers(444 * MIB, 32), 4);
        assert_eq!(workers(1073 * MIB, 32), 8);
        assert_eq!(workers(1073 * MIB, 3), 3);
        assert_eq!(workers(1073 * MIB, 1), 1);
    }

    #[test]
    fn smaller_family_fills_the_gap_and_failure_returns_reserved_slots() {
        let jobs = vec![(444 * MIB, "medium"), (208 * MIB, "small"), (1073 * MIB, "large")];
        let (send, receive) = std::sync::mpsc::channel();
        let receive = Mutex::new(receive);
        let finished = Mutex::new(Vec::new());
        let error = schedule(jobs, 10, |name, slots| {
            if name == "large" {
                receive
                    .lock()
                    .unwrap()
                    .recv_timeout(std::time::Duration::from_secs(5))?;
            }
            finished.lock().unwrap().push((name, slots));
            if name == "small" {
                send.send(())?;
            }
            anyhow::ensure!(name != "large", "publication failed");
            Ok(())
        })
        .unwrap_err();
        assert_eq!(error.to_string(), "publication failed");
        assert_eq!(
            finished.into_inner().unwrap(),
            [("small", 2), ("large", 8), ("medium", 4)]
        );
    }
}
