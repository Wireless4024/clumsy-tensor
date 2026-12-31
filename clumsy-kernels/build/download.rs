//! Only the explicit download-kernels build policy may go to the network.
use clumsy_kernels_artifact::ImageStore;
use std::{
    env,
    fs,
    io,
    path::Path,
    process::Command,
};

const TAG: &str = concat!("v", env!("CARGO_PKG_VERSION"));
const RELEASE: &str = "https://github.com/Wireless4024/clumsy-tensor/releases/download";

pub fn store(out: &Path) -> io::Result<ImageStore> {
    println!("cargo::rerun-if-changed=build/release.sha256");
    println!("cargo::rerun-if-env-changed=CARGO_NET_OFFLINE");
    let cache = out.join("download-kernels").join(TAG);
    let images = cache.join("images");
    // Only the pinned tars are cache entries. Never merge stale extractions into a build.
    if images.try_exists()? {
        fs::remove_dir_all(&images)?;
    }
    fs::create_dir_all(&images)?;
    let store = ImageStore::new(images);
    let install = |name: &str| {
        let asset = format!("{TAG}/{name}");
        let hash = include_str!("release.sha256")
            .lines()
            .filter_map(|line| line.split_once("  "))
            .find_map(|(hash, path)| (path == asset).then_some(hash))
            .ok_or_else(|| io::Error::other(format!("no SHA-256 pinned for {asset}; supply CLUMSY_KERNEL_BUNDLE")))?;
        let path = cache.join(name);
        println!("cargo::rerun-if-changed={}", path.display());
        store.install_release(&path, hash, |part| download(&asset, part))
    };
    #[cfg(feature = "cuda")]
    install("cuda.tar")?;
    #[cfg(feature = "hip")]
    install("hip.tar")?;
    Ok(store)
}

fn download(asset: &str, part: &Path) -> io::Result<()> {
    if env::var_os("CARGO_NET_OFFLINE").is_some_and(|value| value != "false" && value != "0") {
        return Err(io::Error::other(format!(
            "offline cache miss for {asset}; supply CLUMSY_KERNEL_BUNDLE or build online once"
        )));
    }
    let url = format!("{RELEASE}/{asset}");
    println!("Downloading {url}");
    // Ignore curlrc and keep redirects to GitHub's asset host on HTTPS.
    let status = Command::new("curl")
        .args(["-q", "--proto", "=https", "-fsSL", "--output"])
        .arg(part)
        .arg(&url)
        .status()
        .map_err(|error| io::Error::other(format!("cannot run curl for {url}: {error}")))?;
    if !status.success() {
        return Err(io::Error::other(format!("curl failed for {url} ({status})")));
    }
    Ok(())
}
