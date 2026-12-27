"""Build a local inference image and four matching downloads. Never publish."""

import filecmp
import hashlib
import io
import json
import mmap
from pathlib import Path
import subprocess
import tarfile
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[2]
BINARY = "clumsy-inference"


def revision():
    """Name the checkout for the executable: the build context carries no Git directory."""
    def git(*arguments):
        return subprocess.check_output(["git", *arguments], cwd=ROOT, text=True).strip()
    # Untracked files are not part of a commit and do not make the tree differ from it.
    dirty = "-dirty" if git("--no-optional-locks", "status", "--porcelain", "--untracked-files=no") else ""
    return {
        "CLUMSY_BUILD_REVISION": git("rev-parse", "--short=12", "HEAD") + dirty,
        "CLUMSY_BUILD_DATE": git("show", "-s", "--format=%cs", "HEAD"),
    }


def build(work):
    # One Bake graph shares the installed binary, not just a source revision.
    common = {"context": ".", "dockerfile": "clumsy-inference/Dockerfile", "args": revision()}
    targets = {
        "image": {**common, "target": "server", "output": ["type=docker"]},
        "files": {**common, "target": "release-files", "output": [f"type=local,dest={work / 'files'}"]},
    }
    metadata = work / "build.json"
    subprocess.run(
        ["docker", "buildx", "bake", "-f", "-", "--metadata-file", metadata, *targets],
        cwd=ROOT, input=json.dumps({"target": targets}), text=True, check=True,
    )
    # The local image store can use the manifest index as the image ID.
    return json.loads(metadata.read_bytes())["image"]["containerimage.digest"]


def check_executable(image, work, download):
    restored = work / BINARY
    subprocess.run(["zstd", "-d", download, "-o", restored], check=True)
    if not filecmp.cmp(restored, work / "files" / BINARY, shallow=False):
        raise ValueError("the download does not restore the exported executable")

    container = subprocess.check_output(["docker", "create", "--pull=never", image], text=True).strip()
    try:
        installed = work / "installed"
        subprocess.run(["docker", "cp", f"{container}:/usr/local/bin/{BINARY}", installed], check=True)
        if not filecmp.cmp(installed, restored, shallow=False):
            raise ValueError("the image and download contain different executables")
    finally:
        subprocess.run(["docker", "rm", "-v", container], check=True, stdout=subprocess.DEVNULL)

    restored.chmod(0o755)
    subprocess.run([restored, "--version"], check=True)


def store_tar(path, members):
    """Write `(name, bytes)` members as a plain tar, so equal inputs give equal bytes."""
    with tarfile.open(path, "w", format=tarfile.USTAR_FORMAT) as archive:
        for name, data in sorted(members):
            # A new entry has no owner and a zero timestamp; only the mode is set.
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            entry.mode = 0o644
            archive.addfile(entry, io.BytesIO(data))


def store_zip(path, members):
    """Write `(name, bytes)` members uncompressed, so equal inputs give equal bytes."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
        for name, data in sorted(members):
            # The earliest ZIP timestamp and one mode stand in for the build's own.
            entry = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o644 << 16
            archive.writestr(entry, data)


def pack(files, output):
    binary = files / BINARY
    kernels = files / "kernels"
    notices = files / "notices"
    if not (notices / "THIRD_PARTY_NOTICES.md").is_file():
        raise ValueError("missing inference notices")
    # The bundle loader consumes per-family archives and matching receipts.
    # Preserve both, including the original compressed bytes.
    families = sorted(path.name.removesuffix(".cuda.tar.zst") for path in kernels.glob("*.cuda.tar.zst"))
    if not families or {p.name.removesuffix(".hip.tar.zst") for p in kernels.glob("*.hip.tar.zst")} != set(families):
        raise ValueError("expected matching CUDA and HIP kernel families")
    with binary.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as executable:
        for backend in ("cuda", "hip"):
            members = []
            for family in families:
                name = f"{family}.{backend}"
                archive, receipt = name + ".tar.zst", name + ".receipt.json"
                data = (kernels / archive).read_bytes()
                text = (kernels / receipt).read_bytes()
                record = json.loads(text)
                manifest = record["manifest"]
                if (manifest["backend"] != backend or manifest["module"] != family
                        or hashlib.sha256(data).hexdigest() != record["archive_sha256"]
                        or not data or executable.find(data) < 0):
                    raise ValueError(f"{archive} does not match its receipt and executable")
                members.extend(((archive, data), (receipt, text)))
            # The archives are already compressed, so the collection adds no second layer.
            store_tar(output / f"{backend}.tar", members)
    store_zip(output / "notice.zip",
              [(path.relative_to(notices).as_posix(), path.read_bytes())
               for path in notices.rglob("*") if path.is_file()])

    # Fix the encoder mode so the builder's CPU count cannot change the download.
    download = output / f"{BINARY}.zst"
    with download.open("wb") as handle:
        subprocess.run(["zstd", "--single-thread", "-19", "--long=27", "-c", binary], stdout=handle, check=True)
    return download


def main():
    # Record the encoder version and catch a missing CLI before the Docker build.
    subprocess.run(["zstd", "--version"], check=True)
    dist = ROOT / "target" / "dist"
    dist.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".inference-", dir=dist) as directory:
        work = Path(directory)
        image = build(work)
        staged = work / "assets"
        staged.mkdir()
        download = pack(work / "files", staged)
        check_executable(image, work, download)
        print(f"{download.name}: {download.stat().st_size} bytes")
        output = dist / work.name.removeprefix(".")
        staged.rename(output)
    print(f"Local image: {image}\nDownloads: {output}")
    for path in sorted(output.iterdir()):
        with path.open("rb") as handle:
            print(f"{hashlib.file_digest(handle, 'sha256').hexdigest()}  {path.name}")


if __name__ == "__main__":
    main()
