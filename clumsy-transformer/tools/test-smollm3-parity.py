"""Check backend-specific model tolerances through the trace comparison interface."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location("parity", Path(__file__).with_name("smollm3-parity.py"))
parity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parity)


class ComparisonTests(unittest.TestCase):
    def test_hip_allowance_does_not_weaken_cuda_legacy_or_f32_checks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            actual, reference = root / "actual", root / "reference"
            actual.mkdir()
            reference.mkdir()
            np.save(actual / "logits.npy", np.array([[1.640625]], dtype=np.float32))
            np.save(reference / "logits.npy", np.array([[1.65625]], dtype=np.float32))
            manifest = {"version": 1, "checkpoint": "fixture", "tokens": [128000],
                        "attention": "bf16_flash", "points": [{"name": "logits", "file": "logits.npy"}]}
            args = SimpleNamespace(actual=actual, reference=reference, report=root / "report.json")
            for backend, framework, dtype, tolerance, status in [
                ("hip", "transformers", "bfloat16", 1e-2, 0),
                ("hip", "clumsy", "bfloat16", 1e-2, 0),
                ("cuda", "transformers", "bfloat16", 3e-5, 1),
                (None, "transformers", "bfloat16", 3e-5, 1),
                ("hip", "transformers", "float32", 3e-5, 1),
            ]:
                with self.subTest(backend=backend, framework=framework, dtype=dtype):
                    (actual / "manifest.json").write_text(json.dumps({
                        **manifest, "framework": "clumsy", "backend": backend, "dtype": dtype}))
                    (reference / "manifest.json").write_text(json.dumps({
                        **manifest, "framework": framework, "backend": "cuda", "dtype": dtype}))
                    with contextlib.redirect_stdout(io.StringIO()):
                        self.assertEqual(parity.compare(args), status)
                    summary = json.loads(args.report.read_text())["summary"]
                    self.assertAlmostEqual(summary["atol"], tolerance)
                    self.assertAlmostEqual(summary["rtol"], tolerance)
            self.assertEqual(parity.differences("operation", np.array([1.640625], dtype=np.float32),
                                              np.array([1.65625], dtype=np.float32))["failed"], 1)


if __name__ == "__main__":
    unittest.main()
