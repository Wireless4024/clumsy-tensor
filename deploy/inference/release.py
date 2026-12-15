"""Build a local inference image and four matching downloads. Never publish."""

import filecmp
import hashlib
import json
import mmap
from pathlib import Path
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[2]
BINARY = "clumsy-inference"


def build(work):
    # One Bake graph shares the installed binary, not just a source revision.
    common = {"context": ".", "dockerfile": "clumsy-inference/Dockerfile"}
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


def check_image(image, work):
    container = subprocess.check_output(["docker", "create", "--pull=never", image], text=True).strip()
    try:
        installed = work / "installed"
        subprocess.run(["docker", "cp", f"{container}:/usr/local/bin/{BINARY}", installed], check=True)
        if not filecmp.cmp(installed, work / "files" / BINARY, shallow=False):
            raise ValueError("the image and download contain different executables")
    finally:
        subprocess.run(["docker", "rm", "-v", container], check=True, stdout=subprocess.DEVNULL)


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
                record = json.loads((kernels / receipt).read_bytes())
                manifest = record["manifest"]
                if (manifest["backend"] != backend or manifest["module"] != family
                        or hashlib.sha256(data).hexdigest() != record["archive_sha256"]
                        or not data or executable.find(data) < 0):
                    raise ValueError(f"{archive} does not match its receipt and executable")
                members.extend((archive, receipt))
            subprocess.run(["cmake", "-E", "tar", "cf", output / f"{backend}.tar.zst", "--zstd", "--", *members],
                           cwd=kernels, check=True)
    shutil.make_archive(str(output / "notice"), "zip", notices)
    shutil.copy2(binary, output / BINARY)


def main():
    dist = ROOT / "target" / "dist"
    dist.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".inference-", dir=dist) as directory:
        work = Path(directory)
        image = build(work)
        check_image(image, work)
        staged = work / "assets"
        staged.mkdir()
        pack(work / "files", staged)
        output = dist / work.name.removeprefix(".")
        staged.rename(output)
    print(f"Local image: {image}\nDownloads: {output}")
    for path in sorted(output.iterdir()):
        with path.open("rb") as handle:
            print(f"{hashlib.file_digest(handle, 'sha256').hexdigest()}  {path.name}")


if __name__ == "__main__":
    main()
