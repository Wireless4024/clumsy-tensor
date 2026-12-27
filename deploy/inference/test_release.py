"""Check local download selection with tiny exports, without building Docker images."""

import hashlib
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

import release


class Downloads(unittest.TestCase):
    def setUp(self):
        self.files = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output = self.files / "assets"
        self.output.mkdir()
        (self.files / "kernels").mkdir()
        (self.files / "notices").mkdir()
        (self.files / "notices" / "THIRD_PARTY_NOTICES.md").touch()

    def kernel(self, family, backend):
        name = f"{family}.{backend}"
        data = name.encode()
        kernels = self.files / "kernels"
        (kernels / f"{name}.tar.zst").write_bytes(data)
        (kernels / f"{name}.receipt.json").write_text(json.dumps({
            "manifest": {"backend": backend, "module": family},
            "archive_sha256": hashlib.sha256(data).hexdigest(),
        }))
        with (self.files / release.BINARY).open("ab") as binary:
            binary.write(data)

    def check_downloads(self, backends):
        for backend in backends:
            self.kernel("nn", backend)
        release.pack(self.files, self.output, backends)
        expected = {"clumsy-inference.zst", "notice.zip"} | {f"{b}.tar" for b in backends}
        self.assertEqual({p.name for p in self.output.iterdir()}, expected)
        for backend in backends:
            with tarfile.open(self.output / f"{backend}.tar") as archive:
                self.assertCountEqual(archive.getnames(), [f"nn.{backend}.tar.zst", f"nn.{backend}.receipt.json"])

    def test_cuda_only(self):
        self.check_downloads({"cuda"})

    def test_hip_only(self):
        self.check_downloads({"hip"})

    def test_combined(self):
        self.check_downloads({"cuda", "hip"})

    def test_combined_build_requires_both_backends_for_each_family(self):
        self.kernel("nn", "cuda")
        with self.assertRaisesRegex(ValueError, "matching kernel families"):
            release.pack(self.files, self.output, {"cuda", "hip"})
        self.kernel("nn", "hip")
        self.kernel("data", "hip")
        with self.assertRaisesRegex(ValueError, "matching kernel families"):
            release.pack(self.files, self.output, {"cuda", "hip"})


if __name__ == "__main__":
    unittest.main()
