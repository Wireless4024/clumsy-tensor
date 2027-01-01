#!/usr/bin/env python3
"""Exercise the offline inspector through its command-line interface."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TOOL = Path(__file__).with_name("inspect-trace.py")
EPOCH = 1_700_000_000_000_000_123


def record(name, id_, parent, start, duration, props=(), polls=(), trace=1):
    return dict(trace_id=f"{trace:032x}", span_id=f"{id_:016x}", parent_id=f"{parent:016x}", name=name,
                begin_time_unix_ns=EPOCH + start * 1_000_000, duration_ns=duration * 1_000_000,
                properties=list(props), links=[],
                events=[dict(name="lookahead.poll", timestamp_unix_ns=EPOCH + p * 1_000_000, properties=[])
                        for p in polls])


def upload(id_, parent, start, duration, props=(), trace=1):
    return record("gpu.completion", id_, parent, start, duration,
                  [("gpu.kind", "transfer"), ("gpu.direction", "h2d"), *props], trace=trace)


def worker(id_, parent, dispatch, started, ready, collected):
    r = record("runtime.blocking_job", id_, parent, dispatch, collected - dispatch)
    # Delivery order in the exported event array is not a clock.
    r["events"] = [dict(name=n, timestamp_unix_ns=EPOCH + t * 1_000_000, properties=[])
                   for n, t in [("runtime.collected", collected), ("worker.result_ready", ready),
                                ("worker.started", started)]]
    return r


def run(records, *options, suffix=""):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp, "attachment.jsonl")
        path.write_text("".join(json.dumps(r) + "\n" for r in records) + suffix, encoding="utf-8")
        return subprocess.run([sys.executable, TOOL, path, *options], text=True, capture_output=True)


class InspectTrace(unittest.TestCase):
    def test_first_read_and_poll_gap_in_host_order(self):
        result = run([
            upload(5, 2, 108, 20, [("gpu.status", "completed"), ("gpu.bytes", "256"), ("gpu.elapsed_ns", "2000000")]),
            record("storage.metadata", 4, 3, 2, 103, [("io.backend", "worker")]),
            record("load", 1, 0, 0, 120, polls=[0, 3, 103, 119]),
            record("gpu.counter", 6, 0, 100, 1, [("gpu.scope", "device"), ("gpu.detail", "v1:16:112")], trace=2),
            record("gpu.clock", 7, 0, 1000, 0, [("gpu.scope", "device"), ("gpu.clock_id", "2")], trace=2),
            record("storage.read_exact", 3, 2, 2, 104,
                   [("io.backend", "io_uring"), ("io.status", "completed"), ("io.completed_bytes", "256")]),
            record("placement.acquire_group", 2, 1, 1, 110, polls=[3, 70, 103]),
        ])
        self.assertEqual(result.returncode, 0, result.stderr)
        text = result.stdout
        milestones = ["+1.000 ms  placement.acquire_group", "begins (backend=io_uring)",
                      "ends (caller status=completed)", "+108.000 ms  gpu.completion"]
        self.assertEqual(sorted(text.index(label) for label in milestones), [text.index(label) for label in milestones])
        self.assertIn("backend=worker", text)
        self.assertIn("+3.000 ms to +103.000 ms (100.000 ms)", text)
        self.assertIn("WeightLoader::prepare", text)
        self.assertIn("timestamp readiness of the matching request", text)
        self.assertIn("whole gap is inside the caller wait for storage.metadata", text)
        self.assertIn("No worker handoff recorded", text)

    def test_same_poll_gap_distinguishes_early_and_late_worker_result(self):
        base = [record("placement.lookahead", 1, 0, 0, 120, polls=[3, 103]),
                record("storage.read_exact", 2, 1, 1, 110),
                record("storage.metadata", 3, 2, 1, 1), worker(4, 3, 1, 1, 1, 2),
                record("storage.metadata", 5, 2, 2, 104, [("io.status", "completed")]),
                record("placement.compute_poll", 7, 1, 4, 94),
                record("placement.compute_poll", 8, 2, 1, 105)]  # Not a sibling in this step.
        for ready, expected in [(5, "worker execution 1.000 ms; ready to runtime collection 97.000 ms"),
                                (101, "worker execution 97.000 ms; ready to runtime collection 1.000 ms")]:
            result = run([worker(6, 5, 2, 4, ready, 102), *base])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("runtime collected +102.000 ms", result.stdout)
            self.assertIn("Metadata result observed by caller +106.000 ms", result.stdout)
            self.assertIn("Within the recorded poll gap: dispatch to worker start 1.000 ms; " + expected
                          + "; collection to caller observation 1.000 ms", result.stdout)
            self.assertIn("compute polls cover 94.000 ms of that gap on the host", result.stdout)
            self.assertIn(f"compute polls cover {max(98 - ready, 0):.3f} ms of the {102 - ready:.3f} ms "
                          "from worker readiness", result.stdout)
            self.assertNotIn("backend readiness is unknown", result.stdout)

    def test_incomplete_job_and_cancelled_wait_are_not_caller_observations(self):
        meta = record("storage.metadata", 1, 0, 0, 2, [("io.status", "cancelled")])
        job = worker(2, 1, 0, 1, 5, 8)
        result = run([meta, job])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("worker result ready +5.000 ms", result.stdout)
        self.assertNotIn("observed by caller", result.stdout)
        job["events"].pop()
        partial = run([meta, job])
        self.assertEqual(partial.returncode, 0, partial.stderr)
        self.assertIn("no handoff breakdown", partial.stdout)
        self.assertNotIn("ready to runtime collection", partial.stdout)

    def test_phase_identity_late_completion_and_measurement_coverage(self):
        ok = [("gpu.status", "completed"), ("gpu.bytes", "16")]
        spans = [
            record("load", 1, 0, 0, 12), record("load", 1, 0, 0, 100, trace=2),
            upload(2, 1, 15, 240, [*ok, ("gpu.elapsed_ns", "4000000")]),
            upload(3, 1, 4, 5, [*ok, ("gpu.elapsed_ns", "1"), ("gpu.elapsed_ns", "2")]),
            upload(4, 1, 5, 6, [("gpu.status", "error"), ("gpu.bytes", "16")]),
            record("gpu.transfer.wait", 5, 1, 6, 3, [("io.direction", "h2d")]),
            record("gpu.completion", 6, 1, 7, 3, [("gpu.kind", "kernel"), ("gpu.operation", "copy"),
                                                    ("gpu.status", "completed"), ("gpu.elapsed_ns", "9000000")]),
            upload(7, 99, 0, 2, ok), upload(2, 1, 0, 1, ok, trace=2),
        ]
        selector = f"{1:032x}/{1:016x}"
        ambiguous = run(spans, "--phase", "load")
        self.assertNotEqual(ambiguous.returncode, 0)
        self.assertIn(selector, ambiguous.stderr)
        result = run(spans, "--phase", selector)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Incomplete ancestry: 1", result.stdout)
        self.assertIn("Storage read spans: 0; bytes on success: not observed", result.stdout)
        self.assertIn("H2D native completion spans: 3; bytes on success: 32 (2/3 records)", result.stdout)
        self.assertIn("Summed H2D device events: 4.000 ms (1/3 records)", result.stdout)
        self.assertIn("native streams to test overlap", result.stdout)

    def test_missing_markers_and_partial_file_are_not_measurements(self):
        spans = [record("storage.read_exact", 1, 0, 0, 100,
                        [("io.status", "cancelled"), ("io.completed_bytes", "9")])]
        result = run(spans)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("caller status=cancelled", result.stdout)
        self.assertIn("Storage read spans: 1; bytes on success: not observed", result.stdout)
        self.assertIn("polling delay is unknown", result.stdout)
        for result in [run(spans, suffix='{"trace_id":'), run(spans * 2)]:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("attachment.jsonl:2:", result.stderr)
            self.assertEqual(result.stdout, "")

    def test_group_preparation_and_direct_read_before_exact_read(self):
        result = run([record("load", 1, 0, 0, 12), record("placement.prepare_group", 2, 1, 1, 9),
                      record("storage.read_exact", 3, 2, 6, 2),
                      record("storage.read", 4, 2, 2, 1, [("io.status", "completed"), ("io.completed_bytes", "7")])])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("+1.000 ms  placement.prepare_group", result.stdout)
        self.assertIn("Runtime::prepare_group", result.stdout)
        self.assertIn("+2.000 ms  storage.read 0000000000000004 begins", result.stdout)
        self.assertIn("Storage read spans: 2; bytes on success: 7 (1/2 records)", result.stdout)

    def test_sibling_upload_observations_selected_separately(self):
        spans = [record("load", 1, 0, 0, 20),
                 record("gpu.transfer.wait", 2, 1, 3, 12,
                        [("io.direction", "h2d"), ("io.status", "completed"), ("io.completed_bytes", "64")]),
                 upload(3, 1, 2, 19, [("gpu.status", "completed"), ("gpu.bytes", "64"), ("gpu.elapsed_ns", "4000000")])]
        for phase, host, native, timing, emitter in [
            ("gpu.transfer.wait", "1; bytes on success: 64", "0; bytes on success: not observed",
             "not observed", "TransferWait::finish"),
            ("gpu.completion", "0; bytes on success: not observed", "1; bytes on success: 64",
             "4.000 ms", "profiling/gpu.rs, copy_span"),
        ]:
            with self.subTest(phase=phase):
                result = run(spans, "--phase", phase)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("H2D host ticket spans: " + host, result.stdout)
                self.assertIn("H2D native completion spans: " + native, result.stdout)
                self.assertIn("Summed H2D device events: " + timing, result.stdout)
                self.assertIn(emitter, result.stdout)


if __name__ == "__main__":
    unittest.main()
