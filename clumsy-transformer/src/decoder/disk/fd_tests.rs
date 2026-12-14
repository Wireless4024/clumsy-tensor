use super::*;

const CHILD: &str = "_CLUMSY_TEST_DISK_FDS";

fn nofile_limit() -> std::io::Result<libc::rlimit> {
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: getrlimit writes one valid, initialized rlimit value.
    if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) } == 0 {
        Ok(limit)
    } else {
        Err(std::io::Error::last_os_error())
    }
}

fn child_file_limit(count: libc::rlim_t) -> Result<()> {
    ensure!(
        std::env::var_os(CHILD).is_some(),
        "only the subprocess may change its file limit"
    );
    let mut limit = nofile_limit()?;
    limit.rlim_cur = count;
    // SAFETY: the pointer is valid; this test changes only its isolated child's
    // soft process limit and preserves the inherited hard limit.
    if unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &limit) } != 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(())
}

fn isolated(name: &str, run: impl FnOnce() -> Result<()>) -> Result<()> {
    if std::env::var(CHILD).as_deref() == Ok(name) {
        run()?;
        println!("FD_SUBPROCESS_OK {name}");
        return Ok(());
    }
    let before = nofile_limit()?;
    let output = std::process::Command::new(std::env::current_exe()?)
        .args(["--exact", name, "--nocapture", "--test-threads=1"])
        .env(CHILD, name)
        .output()?;
    let after = nofile_limit()?;
    assert_eq!((before.rlim_cur, before.rlim_max), (after.rlim_cur, after.rlim_max));
    eprintln!("FD_PARENT_UNCHANGED soft={} hard={}", after.rlim_cur, after.rlim_max);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    print!("{stdout}");
    eprint!("{stderr}");
    ensure!(
        output.status.success(),
        "descriptor subprocess failed: {}",
        output.status
    );
    ensure!(
        stdout.contains(&format!("FD_SUBPROCESS_OK {name}")),
        "descriptor subprocess ran no deciding check"
    );
    Ok(())
}

fn key(index: u32) -> Vec<U24> {
    (index * 16..(index + 1) * 16).map(U24::new).collect()
}

fn exhaust_descriptors() -> Result<Vec<std::fs::File>> {
    let mut files = Vec::new();
    loop {
        match std::fs::File::open("/dev/null") {
            Ok(file) => files.push(file),
            Err(error) if error.raw_os_error() == Some(libc::EMFILE) => return Ok(files),
            Err(error) => return Err(error.into()),
        }
    }
}

#[cfg(target_os = "linux")]
pub(super) fn payload_descriptors(fixture: &Fixture) -> Result<usize> {
    let directory = fixture.0.canonicalize()?;
    Ok(std::fs::read_dir("/proc/self/fd")?
        .filter_map(|entry| entry.ok())
        .filter_map(|entry| std::fs::read_link(entry.path()).ok())
        .filter(|path| {
            path.starts_with(&directory)
                && path.file_name().and_then(|name| name.to_str()).is_some_and(|name| {
                    // Linux retains this suffix for an unlinked but still-open
                    // descriptor; do not mistake unlinking for closing a handle.
                    let name = name.trim_end_matches(" (deleted)");
                    managed_name(name, "kv-", ".data") || managed_name(name, "kv-", ".data.partial")
                })
        })
        .count())
}

#[test]
fn disk_restart_low_descriptor_limit_keeps_store_usable() -> Result<()> {
    isolated(
        "decoder::disk::tests::fd_tests::disk_restart_low_descriptor_limit_keeps_store_usable",
        || {
            let fixture = Fixture::new("fd-restart");
            let config = fixture.config(32 * 1024 * 1024);
            let expected = clumsy_runtime::run(async {
                let store = BackingStore::disk(config.clone()).await?;
                let mut expected = Vec::new();
                for index in 0..32 {
                    let (_, snapshot, reference) = checkpoint(&store, &Device::Cpu, 16, 16).await?;
                    store.disk_backend().unwrap().remember(&key(index), &snapshot).await?;
                    expected = reference;
                }
                assert_eq!(fixture.indexes()?.len(), 32);
                assert_eq!(fixture.payload_files()?, 96);
                assert_eq!(fixture.payload_bytes()?, 131_840);
                eprintln!(
                    "FD_SEED indexes=32 payload_files=96 payload_bytes=131840 capacity_bytes={}",
                    config.capacity_bytes
                );
                Ok::<_, anyhow::Error>(expected)
            })?;
            child_file_limit(64)?;
            eprintln!(
                "FD_LIMIT soft={} hard={}",
                nofile_limit()?.rlim_cur,
                nofile_limit()?.rlim_max
            );
            clumsy_runtime::run(async {
                let store = BackingStore::disk(config)
                    .await
                    .context("reopen optional cache under 64 descriptors")?;
                let mut admitted = 0;
                for index in 0..32 {
                    if let Some(snapshot) = store.lookup_disk(&key(index)) {
                        restore(&Device::Cpu, &snapshot, 16, &expected).await?;
                        admitted += 1;
                    }
                }
                assert!(admitted > 0 && admitted < 32);
                assert_eq!(store.disk_status().unwrap()["files"]["capacity"], 32);
                assert_eq!(store.disk_status().unwrap()["files"]["used"], admitted * 3);
                #[cfg(target_os = "linux")]
                assert_eq!(payload_descriptors(&fixture)?, admitted * 3);
                assert_eq!(store.usage().retained_bytes, fixture.payload_bytes()?);
                eprintln!(
                    "FD_RESTART admitted={admitted} payload_files={} status={}",
                    fixture.payload_files()?,
                    store.disk_status().unwrap()
                );
                Ok(())
            })
        },
    )
}

#[clumsy_compute_macros::test]
async fn disk_directory_lock_tracks_intentional_owners_not_inherited_descriptors() -> Result<()> {
    let fixture = Fixture::new("inherited-lock");
    let config = fixture.config(8192);
    let store = BackingStore::disk(config.clone()).await?;
    let scan_owner = store.disk_backend().unwrap().directory._lock.clone();
    // dup and fork retain the same open-file-description lock on Unix. Keep
    // this descriptor open to make the spawn-to-exec window deterministic.
    let inherited = scan_owner.0.try_clone()?;
    drop(store);
    assert!(
        BackingStore::disk(config.clone()).await.is_err(),
        "an active scan still owns the directory"
    );
    drop(scan_owner);
    let _reopened = BackingStore::disk(config).await?;
    assert!(inherited.metadata()?.is_file());
    Ok(())
}

#[test]
fn disk_live_descriptor_exhaustion_preserves_accepted_state() -> Result<()> {
    isolated(
        "decoder::disk::tests::fd_tests::disk_live_descriptor_exhaustion_preserves_accepted_state",
        || {
            child_file_limit(64)?;
            clumsy_runtime::run(async {
                let fixture = Fixture::new("fd-live-pressure");
                let store = BackingStore::disk(fixture.config(32 * 1024 * 1024)).await?;
                let (_, snapshot, expected) = checkpoint(&store, &Device::Cpu, 16, 16).await?;
                let disk = store.disk_backend().unwrap();
                let reservation = disk.reserve_files(&store, 1)?;
                let pressure = exhaust_descriptors()?;
                let result = disk.create(reservation).await;
                drop(pressure);
                let error = result.err().expect("the OS has no free descriptors");
                assert!(descriptor_pressure(&error), "{error:#}");
                assert_eq!(store.disk_status().unwrap()["files"]["used"], 3);
                assert_eq!(store.disk_status().unwrap()["files"]["open_failures"], 1);
                restore(&Device::Cpu, &snapshot, 16, &expected).await?;
                let retry = disk.create(disk.reserve_files(&store, 1)?).await?;
                drop(retry);
                assert_eq!(store.usage().retained_bytes, fixture.payload_bytes()?);
                eprintln!("FD_LIVE_PRESSURE error={error:#} retained_files=3 retry=ok");
                Ok(())
            })
        },
    )
}

#[test]
fn disk_restart_os_pressure_rolls_back_tentative_files_and_keeps_shared_state() -> Result<()> {
    isolated(
        "decoder::disk::tests::fd_tests::disk_restart_os_pressure_rolls_back_tentative_files_and_keeps_shared_state",
        || {
            let fixture = Fixture::new("fd-restart-pressure");
            let config = fixture.config(32 * 1024 * 1024);
            let expected = clumsy_runtime::run(async {
                let store = BackingStore::disk(config.clone()).await?;
                let (_, first, expected) = checkpoint(&store, &Device::Cpu, 16, 16).await?;
                let (_, second, _) = checkpoint(&store, &Device::Cpu, 16, 16).await?;
                let disk = store.disk_backend().unwrap();
                disk.remember(&key(0), &first).await?;
                disk.remember(&key(1), &second).await?;
                disk.remember(&key(2), &first).await?;
                assert_eq!(fixture.payload_files()?, 6);
                Ok::<_, anyhow::Error>(expected)
            })?;
            child_file_limit(64)?;
            clumsy_runtime::run(async {
                let mut pressure = exhaust_descriptors()?;
                // One directory lock and five payload descriptors can fit. The
                // middle three-file record must roll back its first two opens;
                // the final record shares the first record's three handles.
                ensure!(pressure.len() >= 6, "fixture needs six spare descriptors");
                pressure.truncate(pressure.len() - 6);
                let opened = BackingStore::disk(config).await;
                drop(pressure);
                let store = opened?;
                assert!(store.lookup_disk(&key(1)).is_none());
                for index in [0, 2] {
                    let snapshot = store
                        .lookup_disk(&key(index))
                        .expect("accepted shared files survive pressure");
                    restore(&Device::Cpu, &snapshot, 16, &expected).await?;
                }
                assert_eq!(fixture.indexes()?.len(), 2);
                assert_eq!(fixture.payload_files()?, 3);
                assert_eq!(store.disk_status().unwrap()["files"]["used"], 3);
                assert_eq!(store.disk_status().unwrap()["files"]["open_failures"], 1);
                #[cfg(target_os = "linux")]
                assert_eq!(payload_descriptors(&fixture)?, 3);
                assert_eq!(store.usage().retained_bytes, fixture.payload_bytes()?);
                eprintln!(
                    "FD_RESTART_PRESSURE admitted=2 shared_files=3 rejected=1 status={}",
                    store.disk_status().unwrap()
                );
                Ok(())
            })
        },
    )
}
