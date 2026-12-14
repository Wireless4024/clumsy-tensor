"""Offline contract tests; GPU execution is qualified by the real collector smoke."""
import contextlib
import copy
import importlib.util
import io
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest


spec = importlib.util.spec_from_file_location("baseline", Path(__file__).with_name("pytorch-kernel-baseline.py"))
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)


def write_rows(path, values):
    with path.open("w") as output:
        for value in values:
            baseline.emit(output, value)


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.timing, self.correctness = self.root / "timing", self.root / "correctness"
        self.reference_timing, self.reference_correctness = self.root / "reference-timing", self.root / "reference-correctness"
        native = {"schema_version": 1, "package": "clumsy-tensor-benchmark", "execution_id": "image-A",
                  "backend": "cuda", "execution": {"name": "test-GPU"}, "planned_cases": 2}
        baseline.new_run(self.timing, {**native, "mode": "timing"})
        baseline.new_run(self.correctness, {**native, "mode": "correctness"})
        assets = {name: baseline.save_asset(self.correctness, struct.pack("<2f", *values))
                  for name, values in {"lhs": (1, 2), "rhs": (3, 4), "output": (4, 6)}.items()}
        check = {"case_id": "case-0", "validation_key": "check-0", "module": "arity", "entrypoint": "variant-0",
                 "recipe": "add-v1", "status": "passed", "case": {"dtype": "f32", "role": "contiguous"},
                 "numerical_contract": "native_add", "output_shape": [2],
                 "inputs": [{"shape": [2], "strides": [1], "offset": 0}] * 2,
                 "correctness": {"lhs_backing_sha256": assets["lhs"]["sha256"],
                                 "rhs_backing_sha256": assets["rhs"]["sha256"],
                                 "output_sha256": assets["output"]["sha256"]},
                 "assets": {"format": "raw-le-v1", **assets}}
        other = copy.deepcopy(check)
        other.update(case_id="case-1", validation_key="check-1", entrypoint="variant-1")
        other["case"]["role"] = "strided"
        self.checks = [check, other]
        self.times = [{**row, "status": "measured", "timing": {
            "method": "cuda_graph_device_time", "repetitions": 4, "median_us": 4.0}} for row in self.checks]
        reference = {"schema_version": 1, "kind": baseline.KIND, "reference_id": "torch-A", "planned_results": 1,
                     "execution": {"backend": "cuda", "device": {"name": "test-GPU"}}}
        baseline.new_run(self.reference_timing, {**reference, "mode": "timing"})
        baseline.new_run(self.reference_correctness, {**reference, "mode": "correctness"})
        self.key = baseline.identity(baseline.workload(check))
        self.reference = {"workload_id": self.key, "status": "measured", "timing": {
            "method": "cuda_graph_device_time", "repetitions": 4, "median_us": 8.0}}
        write_rows(self.reference_timing / "timings.jsonl", [self.reference])
        write_rows(self.reference_correctness / "correctness.jsonl", [
            {"workload_id": self.key, "status": "generated", "output": assets["output"]}])

    def compare(self, name):
        write_rows(self.timing / "timings.jsonl", self.times)
        write_rows(self.correctness / "correctness.jsonl", self.checks)
        args = SimpleNamespace(timing=self.timing, correctness=self.correctness,
                               baseline=[self.reference_timing, self.reference_correctness], output=self.root / name)
        with contextlib.redirect_stdout(io.StringIO()):
            code = baseline.compare(args)
        return code, baseline.rows(args.output / "comparisons.jsonl")

    def test_variants_share_reference_but_each_needs_its_own_correctness(self):
        groups, excluded = baseline.source_groups(self.checks)
        self.assertEqual((len(groups), len(groups[0]["members"]), excluded), (1, 2, []))
        code, results = self.compare("first")
        self.assertEqual(code, 0)
        self.assertEqual([row["pytorch_over_clumsy"] for row in results], [2.0, 2.0])
        self.times[1]["validation_key"] = "another-binary"
        code, results = self.compare("missing-check")
        self.assertEqual(code, 1)
        self.assertEqual([row["status"] for row in results], ["compared", "unqualified"])
        self.assertNotIn("pytorch_over_clumsy", results[1])

    def test_input_output_and_timing_mismatches_never_get_a_ratio(self):
        original = copy.deepcopy(self.checks[0])
        for field, status in (("lhs_backing_sha256", "unqualified"), ("output_sha256", "parity_failed")):
            with self.subTest(field=field):
                self.checks[0] = copy.deepcopy(original)
                self.checks[0]["correctness"][field] = "changed"
                code, results = self.compare(field)
                self.assertEqual(code, 1)
                self.assertEqual(results[0]["status"], status)
                self.assertNotIn("pytorch_over_clumsy", results[0])
        self.checks[0] = original
        self.times[0]["timing"]["repetitions"] = 8
        code, results = self.compare("batch-size")
        self.assertEqual(code, 1)
        self.assertEqual(results[0]["status"], "unqualified")
        self.times[0]["timing"]["repetitions"] = 4
        manifest = baseline.read_json(self.timing / "run.json")
        manifest["execution"]["name"] = "another-GPU"
        write_rows(self.timing / "run.json", [manifest])
        code, results = self.compare("wrong-GPU")
        self.assertEqual(code, 1)
        self.assertTrue(all(row["status"] == "unqualified" for row in results))

    def test_assets_runs_and_incremental_indexes_fail_closed(self):
        asset = self.checks[0]["assets"]["lhs"]
        self.assertEqual(baseline.asset_bytes(self.correctness, asset), struct.pack("<2f", 1, 2))
        with self.assertRaises(ValueError):
            baseline.asset_bytes(self.correctness, {**asset, "sha256": "changed"})
        with self.assertRaises(FileExistsError):
            baseline.new_run(self.correctness, {})
        index = baseline.baseline_index([self.reference_timing, self.reference_correctness])
        self.assertEqual(set(key[2] for key in index), {"timing", "correctness"})
        with self.assertRaises(ValueError):
            baseline.baseline_index([self.reference_timing, self.reference_timing])
        write_rows(self.reference_timing / "timings.jsonl", [])
        with self.assertRaises(ValueError):
            baseline.baseline_index([self.reference_timing])


if __name__ == "__main__":
    unittest.main()
