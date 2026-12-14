use super::*;
use std::{
    io,
    time::{
        SystemTime,
        UNIX_EPOCH,
    },
};
struct Fixture {
    root: PathBuf,
    options: Options,
    request: Request,
    manifest: Manifest,
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}
impl Fixture {
    fn new() -> Self {
        let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/test-fixtures");
        fs::create_dir_all(&base).unwrap();
        let root = base.join(format!(
            "clumsy-vendor-test-{}-{}",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        let mut archive = tar::Builder::new(Vec::new());
        for (name, bytes) in [
            ("sdk/LICENSE", b"vendor license\n".as_slice()),
            ("sdk/include/api.h", b"header"),
            ("sdk/lib/libapi.so", b"library"),
        ] {
            let mut h = tar::Header::new_gnu();
            h.set_size(bytes.len() as u64);
            h.set_mode(0o644);
            h.set_cksum();
            archive.append_data(&mut h, name, bytes).unwrap();
        }
        let bytes = archive.into_inner().unwrap();
        let source = root.join("sdk.tar");
        fs::write(&source, &bytes).unwrap();
        let location = |p: &str| Location {
            archive: "sdk".into(),
            path: p.into(),
        };
        let sdk = Sdk {
            backend: "cuda".into(),
            release: "fixture".into(),
            target: "x86_64-unknown-linux-gnu".into(),
            gpu_targets: vec![],
            provenance: "test fixture".into(),
            archives: vec![Archive {
                id: "sdk".into(),
                version: "1".into(),
                url: format!("file:{}", source.display()),
                sha256: digest(&bytes),
                size: bytes.len() as u64,
                format: "tar".into(),
                license: "fixture terms".into(),
                terms: vec!["local fixture".into()],
                digest_origin: "test".into(),
            }],
            include_dirs: vec![location("sdk/include")],
            components: BTreeMap::from([(
                "cublaslt".into(),
                Component {
                    header: Some(location("sdk/include/api.h")),
                    library: Some(location("sdk/lib/libapi.so")),
                },
            )]),
        };
        let manifest = Manifest {
            schema: 1,
            sdks: vec![sdk],
        };
        let path = root.join("manifest.json");
        fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        Self {
            options: Options {
                cache: root.join("cache"),
                manifest: Some(path),
                cuda_version: None,
                rocm_version: None,
                rocm_arch: None,
                rocm_sha256: None,
                offline: true,
                accept_licenses: false,
            },
            request: Request {
                backend: "cuda".into(),
                target: "x86_64-unknown-linux-gnu".into(),
                components: vec!["cublaslt".into()],
            },
            root,
            manifest,
        }
    }
    fn save(&self) {
        fs::write(
            self.options.manifest.as_ref().unwrap(),
            serde_json::to_vec(&self.manifest).unwrap(),
        )
        .unwrap();
    }
}
#[test]
fn local_bundle_preserves_notices_and_reuses_without_source() {
    let f = Fixture::new();
    let first = resolve(&f.request, &f.options).unwrap();
    let sha = &f.manifest.sdks[0].archives[0].sha256;
    assert_eq!(
        fs::read(f.options.cache.join("artifacts").join(sha).join("notices/sdk/LICENSE")).unwrap(),
        b"vendor license\n"
    );
    fs::remove_file(f.root.join("sdk.tar")).unwrap();
    let modified = fs::metadata(&first.receipt).unwrap().modified().unwrap();
    let second = resolve(&f.request, &f.options).unwrap();
    assert_eq!(first.identity, second.identity);
    assert!(second.header("cublaslt").unwrap().is_file());
    assert!(second.receipt.is_file());
    assert_eq!(modified, fs::metadata(&second.receipt).unwrap().modified().unwrap());
}
#[test]
fn corrupt_archive_never_becomes_ready() {
    let f = Fixture::new();
    fs::write(f.root.join("sdk.tar"), b"wrong").unwrap();
    let error = resolve(&f.request, &f.options).unwrap_err();
    assert!(format!("{error:#}").contains("SHA256 mismatch"));
    assert!(
        !f.options
            .cache
            .join("artifacts")
            .join(&f.manifest.sdks[0].archives[0].sha256)
            .exists()
    );
}
#[test]
fn conflicting_version_and_wrong_target_fail_before_acquisition() {
    let mut f = Fixture::new();
    f.options.cuda_version = Some("other".into());
    assert!(format!("{:#}", resolve(&f.request, &f.options).unwrap_err()).contains("conflicts"));
    f.options.cuda_version = None;
    f.request.target = "aarch64-unknown-linux-gnu".into();
    assert!(format!("{:#}", resolve(&f.request, &f.options).unwrap_err()).contains("does not match"));
    assert!(!f.options.cache.join("archives").exists());
}
#[test]
fn changed_notice_or_missing_library_is_not_silently_reused() {
    let f = Fixture::new();
    let resolved = resolve(&f.request, &f.options).unwrap();
    fs::remove_file(resolved.root.join(&resolved.libraries["cublaslt"])).unwrap();
    assert!(format!("{:#}", resolve(&f.request, &f.options).unwrap_err()).contains("required SDK file is missing"));
    let sha = &f.manifest.sdks[0].archives[0].sha256;
    fs::write(
        f.options.cache.join("artifacts").join(sha).join("notices/sdk/LICENSE"),
        b"changed",
    )
    .unwrap();
    assert!(format!("{:#}", resolve(&f.request, &f.options).unwrap_err()).contains("retained notice changed"));
}
#[test]
fn paths_and_missing_components_fail_before_download() {
    let mut f = Fixture::new();
    f.manifest.sdks[0].include_dirs[0].path = "../outside".into();
    f.save();
    assert!(resolve(&f.request, &f.options).is_err());
    assert!(!f.options.cache.join("archives").exists());
    f.manifest.sdks[0].include_dirs[0].path = "sdk/include".into();
    f.save();
    f.request.components.push("nvtx".into());
    assert!(format!("{:#}", resolve(&f.request, &f.options).unwrap_err()).contains("no nvtx"));
}
#[test]
fn offline_and_unacknowledged_network_are_rejected() {
    let mut f = Fixture::new();
    assert!(
        format!(
            "{:#}",
            archive::fetch("https://example.invalid/sdk", &f.options, 1, io::sink()).unwrap_err()
        )
        .contains("offline cache miss")
    );
    f.options.offline = false;
    assert!(
        format!(
            "{:#}",
            archive::fetch("https://example.invalid/sdk", &f.options, 1, io::sink()).unwrap_err()
        )
        .contains("CLUMSY_VENDOR_ACCEPT_LICENSES")
    );
}

#[test]
fn incomplete_managed_components_never_fall_back_to_system_inputs() {
    for missing in 0..3 {
        let mut f = Fixture::new();
        match missing {
            0 => f.manifest.sdks[0].components.get_mut("cublaslt").unwrap().header = None,
            1 => f.manifest.sdks[0].components.get_mut("cublaslt").unwrap().library = None,
            _ => f.manifest.sdks[0].include_dirs.clear(),
        }
        f.save();
        assert!(format!("{:#}", resolve(&f.request, &f.options).unwrap_err()).contains("requires"));
        assert!(!f.options.cache.join("archives").exists());
    }
}
