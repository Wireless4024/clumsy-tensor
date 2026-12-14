#!/usr/bin/env python3
"""Prepare pinned Omniglot bytes and acquire the small PINNs cylinder dataset."""
import argparse
import hashlib
import io
import json
import pathlib
import stat
import struct
import tempfile
import urllib.request
import zipfile

OMNIGLOT_REVISION = "057f034baf2ecb8530bc5710e5a23584d2a519cc"
PINNS_REVISION = "932f50a2d8ef4e80d1456bbae6887a73ff5166ef"
ARCHIVES = {
    "images_background": ("68d2efa1b9178cc56df9314c21c6e718", 964),
    "images_evaluation": ("6b91aef0f799c5bb55b94e3f2daec811", 659),
}
PROTOCOL = "maml-class-1100-100-423-v1"
PREPROCESS = "gray-u8-lanczos28-invert-at-load-v1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def acquire(url, path, md5=None, blob=None, limit=64 * 1024 * 1024):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".download-", delete=False) as output:
            temporary = pathlib.Path(output.name)
            try:
                with urllib.request.urlopen(url, timeout=60) as response:
                    size = 0
                    while chunk := response.read(1024 * 1024):
                        size += len(chunk)
                        if size > limit:
                            raise ValueError(f"download exceeds {limit} bytes: {url}")
                        output.write(chunk)
                output.close()
                verify_archive(temporary, md5, blob, limit)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
    verify_archive(path, md5, blob, limit)
    return {"url": url, "bytes": path.stat().st_size, "sha256": digest(path),
            "published_md5": md5, "git_blob_sha1": blob}


def verify_archive(path, md5, blob, limit):
    if not 0 < path.stat().st_size <= limit:
        raise ValueError(f"invalid file size: {path}")
    data = path.read_bytes()
    if md5 and hashlib.md5(data).hexdigest() != md5:
        raise ValueError(f"published MD5 mismatch: {path}")
    if blob and hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != blob:
        raise ValueError(f"pinned Git blob mismatch: {path}")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def prepare_omniglot(root):
    from PIL import Image, __version__ as pillow_version
    if pillow_version != "13.0.0":
        raise ValueError(f"preprocessing requires Pillow 13.0.0, got {pillow_version}")
    destination = root / "omniglot"
    if destination.exists():
        manifest = json.loads((destination / "manifest.json").read_text())
        if (manifest["protocol"], manifest["preprocess"], manifest["revision"], manifest["pillow"]) != (PROTOCOL, PREPROCESS, OMNIGLOT_REVISION, pillow_version):
            raise ValueError("existing Omniglot preparation has a different contract")
        if digest(destination / "images.bin") != manifest["images_sha256"]:
            raise ValueError("existing Omniglot pixel checksum mismatch")
        if digest(destination / "manifest.json") != (destination / "manifest.sha256").read_text().strip():
            raise ValueError("existing Omniglot manifest checksum mismatch")
        print(json.dumps({"dataset": "omniglot", "status": "verified_existing", "manifest_sha256": digest(destination / "manifest.json")}))
        return
    archives = []
    for name, (md5, _) in ARCHIVES.items():
        url = f"https://raw.githubusercontent.com/brendenlake/omniglot/{OMNIGLOT_REVISION}/python/{name}.zip"
        info = acquire(url, root / "archives" / f"{name}.zip", md5=md5)
        archives.append({"name": name, **info})
        print(json.dumps({"archive": name, **info}), flush=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-omniglot-", dir=root) as directory:
        staging = pathlib.Path(directory) / "omniglot"
        staging.mkdir()
        classes = []
        with (staging / "images.bin").open("wb") as pixels:
            pixels.write(b"OMNI28V1" + struct.pack("<IIII", 1623, 20, 28, 28))
            for name, (_, class_count) in ARCHIVES.items():
                groups = {}
                with zipfile.ZipFile(root / "archives" / f"{name}.zip") as archive:
                    seen = set()
                    for member in archive.infolist():
                        path = pathlib.PurePosixPath(member.filename)
                        if (path.is_absolute() or ".." in path.parts or "\\" in member.filename
                                or member.filename in seen or stat.S_ISLNK(member.external_attr >> 16)):
                            raise ValueError(f"invalid ZIP member: {member.filename}")
                        seen.add(member.filename)
                        if member.is_dir():
                            continue
                        if path.suffix != ".png" or len(path.parts) != 4 or path.parts[0] != name:
                            raise ValueError(f"unexpected ZIP member: {member.filename}")
                        if not 0 < member.file_size <= 1024 * 1024:
                            raise ValueError(f"unexpected PNG size: {member.filename}")
                        groups.setdefault(str(path.parent), []).append(member.filename)
                    if len(groups) != class_count:
                        raise ValueError(f"expected {class_count} classes in {name}, got {len(groups)}")
                    for key in sorted(groups, key=lambda value: value.encode("utf-8")):
                        names = sorted(groups[key], key=lambda value: value.encode("utf-8"))
                        if len(names) != 20:
                            raise ValueError(f"expected 20 images: {key}")
                        class_id = len(classes)
                        classes.append({"id": class_id, "key": key, "images": names})
                        for filename in names:
                            with Image.open(io.BytesIO(archive.read(filename))) as image:
                                if image.size != (105, 105) or getattr(image, "n_frames", 1) != 1:
                                    raise ValueError(f"unexpected image geometry: {filename}")
                                prepared = image.convert("L").resize((28, 28), Image.Resampling.LANCZOS, reducing_gap=None)
                                pixels.write(prepared.tobytes())
                print(f"prepared {len(classes)} classes", flush=True)
        expected = 24 + 1623 * 20 * 28 * 28
        if (staging / "images.bin").stat().st_size != expected:
            raise ValueError("prepared byte count mismatch")
        order = sorted(range(len(classes)), key=lambda index: (
            hashlib.sha256((PROTOCOL + "\0seed=1\0" + classes[index]["key"]).encode()).digest(), classes[index]["key"]))
        for rank, index in enumerate(order):
            classes[index]["split"] = "train" if rank < 1100 else "validation" if rank < 1200 else "test"
        notice_url = f"https://raw.githubusercontent.com/brendenlake/omniglot/{OMNIGLOT_REVISION}/LICENSE"
        acquire(notice_url, staging / "LICENSE-Omniglot.txt", limit=16384)
        manifest = {"format": "OMNI28V1", "protocol": PROTOCOL, "preprocess": PREPROCESS,
                    "revision": OMNIGLOT_REVISION, "pillow": pillow_version, "split_seed": 1,
                    "class_count": 1623, "images_per_class": 20, "height": 28, "width": 28,
                    "images_sha256": digest(staging / "images.bin"), "archives": archives, "classes": classes}
        write_json(staging / "manifest.json", manifest)
        (staging / "manifest.sha256").write_text(digest(staging / "manifest.json") + "\n")
        staging.rename(destination)
    print(json.dumps({"dataset": "omniglot", "status": "prepared", "payload_bytes": expected,
                      "manifest_sha256": digest(destination / "manifest.json")}))


def prepare_cylinder(root):
    destination = root / "cylinder"
    url = f"https://raw.githubusercontent.com/maziarraissi/PINNs/{PINNS_REVISION}/main/Data/cylinder_nektar_wake.mat"
    info = acquire(url, destination / "cylinder_nektar_wake.mat", blob="0098e4098c1df61b009137c60e3a506f8ccd27e2")
    write_json(destination / "provenance.json", {"revision": PINNS_REVISION, **info,
               "fields": "Author loader: X_star (N,2), t (T,1), U_star (N,2,T), p_star (N,T)",
               "status": "acquired; parsing and physics qualification belong to Group B"})
    acquire(f"https://raw.githubusercontent.com/maziarraissi/PINNs/{PINNS_REVISION}/LICENSE", destination / "LICENSE-PINNs.txt", limit=16384)
    print(json.dumps({"dataset": "cylinder", **info}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[1] / "data/higher-order")
    parser.add_argument("--dataset", choices=("all", "omniglot", "cylinder"), default="all")
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if args.dataset in ("all", "omniglot"):
        prepare_omniglot(args.root)
    if args.dataset in ("all", "cylinder"):
        prepare_cylinder(args.root)


if __name__ == "__main__":
    main()
