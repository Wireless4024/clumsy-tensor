use crate::{
    Archive,
    Options,
    digest,
    relative,
};
use anyhow::{
    Context,
    Result,
    bail,
    ensure,
};
use serde::{
    Deserialize,
    Serialize,
};
use sha2::{
    Digest,
    Sha256,
};
use std::{
    collections::BTreeSet,
    fs::{
        self,
        File,
        OpenOptions,
    },
    io::{
        self,
        BufReader,
        Read,
        Write,
    },
    path::{
        Component,
        Path,
        PathBuf,
    },
    time::{
        Duration,
        SystemTime,
        UNIX_EPOCH,
    },
};

const MAX_ARCHIVE: u64 = 16 * 1024 * 1024 * 1024;
const MAX_UNPACKED: u64 = 48 * 1024 * 1024 * 1024;
#[derive(Serialize, Deserialize)]
struct Receipt {
    schema: u32,
    sha256: String,
    inventory_sha256: String,
    notices: Vec<(PathBuf, String)>,
}
#[derive(Serialize)]
struct Entry {
    path: PathBuf,
    kind: &'static str,
    bytes: u64,
    sha256: Option<String>,
    target: Option<PathBuf>,
}
struct Temporary(PathBuf);
impl Drop for Temporary {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn temporary(parent: &Path) -> Result<Temporary> {
    let name = format!(
        ".partial-{}-{}",
        std::process::id(),
        SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
    );
    let path = parent.join(name);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        fs::DirBuilder::new().mode(0o700).create(&path)?;
    }
    #[cfg(not(unix))]
    fs::create_dir(&path)?;
    Ok(Temporary(path))
}
pub(crate) fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    if fs::read(path).is_ok_and(|old| old == bytes) {
        return Ok(());
    }
    let temp = temporary(path.parent().context("file has no parent")?)?;
    let p = temp.0.join("new");
    let mut f = File::create(&p)?;
    f.write_all(bytes)?;
    f.sync_all()?;
    fs::rename(p, path)?;
    Ok(())
}
pub(crate) fn fetch(url: &str, options: &Options, limit: u64, mut output: impl Write) -> Result<(u64, String)> {
    if let Some(path) = url.strip_prefix("file:") {
        return copy_hash(
            File::open(path).with_context(|| format!("open local archive {path}"))?,
            &mut output,
            limit,
        );
    }
    ensure!(url.starts_with("https://"), "only HTTPS downloads are supported: {url}");
    ensure!(
        !options.offline,
        "offline cache miss for {url}; prefetch with CLUMSY_VENDOR_OFFLINE=0 or supply a local manifest/archive"
    );
    ensure!(
        options.accept_licenses,
        "vendor acquisition is opt-in. Review the selected components' license/EULA links, then set CLUMSY_VENDOR_ACCEPT_LICENSES=1 to permit downloading them. Clumsy's MIT/Apache license does not cover vendor payloads. NVIDIA: https://docs.nvidia.com/cuda/eula/ AMD: https://rocm.docs.amd.com/en/latest/about/license.html"
    );
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .https_only(true)
        .timeout_global(Some(Duration::from_secs(3600)))
        .timeout_connect(Some(Duration::from_secs(30)))
        .build()
        .into();
    let mut response = agent.get(url).call().with_context(|| {
        format!("HTTPS GET {url}; use a local manifest/archive or SDK root if this endpoint has moved")
    })?;
    copy_hash(response.body_mut().as_reader(), &mut output, limit)
}
fn copy_hash(mut input: impl Read, mut output: impl Write, limit: u64) -> Result<(u64, String)> {
    let mut hash = Sha256::new();
    let mut bytes = 0u64;
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = input.read(&mut buf)?;
        if n == 0 {
            break;
        }
        bytes = bytes.checked_add(n as u64).context("byte count overflow")?;
        ensure!(bytes <= limit, "payload exceeds allowed size {limit}");
        output.write_all(&buf[..n])?;
        hash.update(&buf[..n]);
    }
    Ok((bytes, crate::hex(&hash.finalize())))
}
pub(crate) fn acquire(archive: &Archive, options: &Options, cache: &Path) -> Result<()> {
    let artifacts = cache.join("artifacts");
    fs::create_dir_all(&artifacts)?;
    let dest = artifacts.join(&archive.sha256);
    if dest.exists() {
        return verify_receipt(&dest, archive).with_context(|| {
            format!(
                "invalid cached artifact {}; remove this artifact directory and retry",
                dest.display()
            )
        });
    }
    let downloads = cache.join("archives");
    fs::create_dir_all(&downloads)?;
    let compressed = downloads.join(&archive.sha256);
    if !compressed.exists() {
        eprintln!(
            "clumsy-vendor: download {} {} ({} bytes), license {}; terms {}",
            archive.id,
            archive.version,
            archive.size,
            archive.license,
            archive.terms.join(", ")
        );
        let temp = temporary(&downloads)?;
        let p = temp.0.join("archive");
        let mut f = File::create(&p)?;
        let (bytes, hash) = fetch(
            &archive.url,
            options,
            if archive.size > 0 {
                archive.size.min(MAX_ARCHIVE)
            } else {
                MAX_ARCHIVE
            },
            &mut f,
        )?;
        ensure!(
            hash == archive.sha256,
            "SHA256 mismatch: expected {}, received {hash}; nothing extracted",
            archive.sha256
        );
        ensure!(
            archive.size == 0 || archive.size == bytes,
            "archive size mismatch: expected {}, received {bytes}",
            archive.size
        );
        f.sync_all()?;
        fs::rename(p, &compressed)?;
    } else {
        let (bytes, hash) = copy_hash(BufReader::new(File::open(&compressed)?), io::sink(), MAX_ARCHIVE)?;
        ensure!(
            hash == archive.sha256 && (archive.size == 0 || bytes == archive.size),
            "cached archive {} is corrupt; remove that file and retry",
            compressed.display()
        );
    }
    eprintln!("clumsy-vendor: extract {} into {}", archive.id, dest.display());
    let temp = temporary(&artifacts)?;
    let payload = temp.0.join("payload");
    fs::create_dir(&payload)?;
    let file = BufReader::new(File::open(&compressed)?);
    let reader: Box<dyn Read> = match archive.format.as_str() {
        "tar" => Box::new(file),
        "tar.gz" => Box::new(flate2::read::MultiGzDecoder::new(file)),
        "tar.xz" => Box::new(lzma_rust2::XzReader::new_mem_limit(file, true, 512 * 1024)),
        other => bail!("unsupported archive format {other}"),
    };
    let entries = unpack(reader, &payload)?;
    let mut notices = Vec::new();
    for e in &entries {
        if e.kind == "file" && is_notice(&e.path) {
            let target = temp.0.join("notices").join(&e.path);
            fs::create_dir_all(target.parent().unwrap())?;
            fs::copy(payload.join(&e.path), &target)?;
            notices.push((e.path.clone(), e.sha256.clone().unwrap()));
        }
    }
    ensure!(
        !notices.is_empty(),
        "{} contains no recognized license/notice files; do not publish an un-attributed cache entry",
        archive.id
    );
    let inventory = serde_json::to_vec(&entries)?;
    fs::write(temp.0.join("inventory.json"), &inventory)?;
    let receipt = Receipt {
        schema: 1,
        sha256: archive.sha256.clone(),
        inventory_sha256: digest(&inventory),
        notices,
    };
    fs::write(temp.0.join("receipt.json"), serde_json::to_vec_pretty(&receipt)?)?;
    verify_receipt(&temp.0, archive)?;
    fs::rename(&temp.0, &dest)?;
    Ok(())
}
fn verify_receipt(dest: &Path, archive: &Archive) -> Result<()> {
    let r: Receipt = serde_json::from_slice(&fs::read(dest.join("receipt.json"))?)?;
    ensure!(
        r.schema == 1 && r.sha256 == archive.sha256,
        "cache receipt does not match selected archive"
    );
    ensure!(
        digest(&fs::read(dest.join("inventory.json"))?) == r.inventory_sha256,
        "cache inventory was modified"
    );
    ensure!(!r.notices.is_empty(), "cache is missing its vendor notices");
    for (p, hash) in &r.notices {
        relative(p)?;
        ensure!(
            digest(&fs::read(dest.join("notices").join(p))?) == *hash,
            "retained notice changed: {}",
            p.display()
        );
    }
    Ok(())
}
fn is_notice(path: &Path) -> bool {
    path.components().any(|p| {
        let s = p.as_os_str().to_string_lossy().to_ascii_lowercase();
        [
            "license",
            "licence",
            "notice",
            "copyright",
            "copying",
            "eula",
            "third_party",
            "third-party",
        ]
        .iter()
        .any(|n| s.contains(n))
    })
}
fn link_target(path: &Path, target: &Path, hard: bool) -> Result<PathBuf> {
    ensure!(!target.is_absolute(), "absolute link target: {}", target.display());
    let mut resolved = if hard {
        PathBuf::new()
    } else {
        path.parent().unwrap_or(Path::new("")).to_path_buf()
    };
    for c in target.components() {
        match c {
            Component::Normal(n) => resolved.push(n),
            Component::CurDir => {}
            Component::ParentDir => ensure!(
                resolved.pop(),
                "escaping archive link {} -> {}",
                path.display(),
                target.display()
            ),
            _ => bail!("invalid archive link target"),
        }
    }
    ensure!(!resolved.as_os_str().is_empty(), "archive link targets extraction root");
    Ok(resolved)
}
fn unpack(reader: impl Read, dest: &Path) -> Result<Vec<Entry>> {
    let mut archive = tar::Archive::new(reader);
    let mut files = BTreeSet::new();
    let mut links = Vec::new();
    let mut inventory = Vec::new();
    let mut total = 0u64;
    let mut count = 0usize;
    for item in archive.entries()? {
        count += 1;
        ensure!(count <= 500_000, "archive has too many entries");
        let mut item = item?;
        let path = item.path()?.into_owned();
        relative(&path)?;
        let kind = item.header().entry_type();
        if kind.is_dir() {
            fs::create_dir_all(dest.join(&path))?;
            continue;
        }
        ensure!(
            files.insert(path.clone()),
            "duplicate archive member {}",
            path.display()
        );
        ensure!(files.len() <= 500_000, "archive has too many files");
        let output = dest.join(&path);
        fs::create_dir_all(output.parent().unwrap())?;
        if kind.is_file() {
            let size = item.size();
            total = total.checked_add(size).context("unpacked size overflow")?;
            ensure!(
                total <= MAX_UNPACKED,
                "archive exceeds unpacked size limit {MAX_UNPACKED}"
            );
            let mut f = OpenOptions::new().write(true).create_new(true).open(&output)?;
            let (bytes, sha256) = copy_hash(&mut item, &mut f, size)?;
            ensure!(bytes == size, "truncated archive member {}", path.display());
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                f.set_permissions(fs::Permissions::from_mode(item.header().mode()? & 0o777))?;
            }
            inventory.push(Entry {
                path,
                kind: "file",
                bytes,
                sha256: Some(sha256),
                target: None,
            });
        } else if kind.is_symlink() || kind.is_hard_link() {
            let target = item.link_name()?.context("link without target")?.into_owned();
            let resolved = link_target(&path, &target, kind.is_hard_link())?;
            links.push((path, target, resolved, kind.is_hard_link()));
        } else {
            bail!("unsupported archive entry {:?}: {}", kind, path.display());
        }
    }
    // No extraction writes can traverse an archive-created symlink: create links last.
    for (path, target, resolved, hard) in links {
        let output = dest.join(&path);
        let parent = output.parent().unwrap().canonicalize()?;
        ensure!(parent.starts_with(dest.canonicalize()?), "link parent escapes archive");
        ensure!(
            !output.exists() && fs::symlink_metadata(&output).is_err(),
            "link replaces an existing path: {}",
            path.display()
        );
        if hard {
            let source = dest.join(resolved).canonicalize()?;
            ensure!(
                source.starts_with(dest.canonicalize()?) && source.is_file(),
                "invalid hard link target"
            );
            fs::hard_link(source, &output)?;
        } else {
            #[cfg(unix)]
            std::os::unix::fs::symlink(&target, &output)?;
            #[cfg(not(unix))]
            bail!("vendor archive symlinks require a Unix host");
        }
        inventory.push(Entry {
            path,
            kind: if hard { "hardlink" } else { "symlink" },
            bytes: 0,
            sha256: None,
            target: Some(target),
        });
    }
    let root = dest.canonicalize()?;
    for e in &inventory {
        if e.kind == "symlink" {
            let target = dest
                .join(&e.path)
                .canonicalize()
                .with_context(|| format!("dangling or cyclic archive link {}", e.path.display()))?;
            ensure!(
                target.starts_with(&root),
                "archive link escapes payload: {}",
                e.path.display()
            );
        }
    }
    inventory.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(inventory)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_escaping_and_absolute_links() {
        assert!(link_target(Path::new("lib/a"), Path::new("../../escape"), false).is_err());
        assert!(link_target(Path::new("lib/a"), Path::new("/etc/passwd"), false).is_err());
        assert_eq!(
            link_target(Path::new("lib/a"), Path::new("../share/b"), false).unwrap(),
            Path::new("share/b")
        );
    }
    #[test]
    fn limits_stream_before_writing_excess() {
        let mut bytes = Vec::new();
        assert!(copy_hash(&b"12345"[..], &mut bytes, 4).is_err());
        assert!(bytes.is_empty());
    }
    #[test]
    fn extraction_rejects_symlink_escape_and_link_parent_replacement() {
        let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/test-fixtures");
        fs::create_dir_all(&base).unwrap();
        for parent_replacement in [false, true] {
            let work = temporary(&base).unwrap();
            let dest = work.0.join("payload");
            fs::create_dir(&dest).unwrap();
            let mut tar = tar::Builder::new(Vec::new());
            let mut link = tar::Header::new_gnu();
            link.set_entry_type(tar::EntryType::Symlink);
            link.set_size(0);
            link.set_mode(0o777);
            link.set_cksum();
            tar.append_link(
                &mut link,
                "link",
                if parent_replacement { "inside" } else { "../outside" },
            )
            .unwrap();
            if parent_replacement {
                let mut file = tar::Header::new_gnu();
                file.set_size(1);
                file.set_mode(0o644);
                file.set_cksum();
                tar.append_data(&mut file, "link/child", &b"x"[..]).unwrap();
            }
            assert!(unpack(&tar.into_inner().unwrap()[..], &dest).is_err());
            assert!(!work.0.join("outside").exists());
        }
    }
    #[test]
    fn extraction_preserves_internal_soname_links() {
        let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/test-fixtures");
        fs::create_dir_all(&base).unwrap();
        let work = temporary(&base).unwrap();
        let dest = work.0.join("payload");
        fs::create_dir(&dest).unwrap();
        let mut tar = tar::Builder::new(Vec::new());
        let mut file = tar::Header::new_gnu();
        file.set_size(3);
        file.set_mode(0o644);
        file.set_cksum();
        tar.append_data(&mut file, "lib/liba.so.1", &b"abi"[..]).unwrap();
        let mut link = tar::Header::new_gnu();
        link.set_entry_type(tar::EntryType::Symlink);
        link.set_size(0);
        link.set_mode(0o777);
        link.set_cksum();
        tar.append_link(&mut link, "lib/liba.so", "liba.so.1").unwrap();
        unpack(&tar.into_inner().unwrap()[..], &dest).unwrap();
        assert_eq!(fs::read(dest.join("lib/liba.so")).unwrap(), b"abi");
    }
}
