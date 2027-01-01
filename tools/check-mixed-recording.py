#!/usr/bin/env python3
"""Follow both sides of gang::mixed_recording offline. Expects activity and counters on both cards."""

from collections import defaultdict
import json
from pathlib import Path
import sys


def interval(s):
    if s["name"] == "gang.receive":
        start = s["begin_time_unix_ns"]
        return start, start + s["duration_ns"]
    p = s["properties"]
    return int(p["gpu.start_unix_ns"]), int(p["gpu.end_unix_ns"])


def overlap(*spans):
    starts, ends = zip(*(interval(s) for s in spans))
    return max(0, min(ends) - max(starts))


def check(directory):
    children = defaultdict(list)
    samples = defaultdict(list)
    incarnations = []
    for path in directory.glob("*.jsonl"):
        with path.open() as file:
            for line in file:
                s = json.loads(line)
                p = s["properties"] = dict(s["properties"])
                s["path"] = path
                children[s["trace_id"], s["parent_id"]].append(s)
                if s["name"] == "gang.incarnation.begins":
                    incarnations.append(s)
                elif s["name"] == "gpu.counter":
                    assert p["gpu.scope"] == "device" and int(s["parent_id"], 16) == 0
                    samples[path, p["gpu.backend"], p["gpu.device"]].append(s)

    def below(s, name):
        return [c for c in children[s["trace_id"], s["span_id"]] if c["name"] == name]

    # This loopback job shares a host clock. Require an observed example
    # in both directions, not a particular scheduling order on every pass.
    examples = {}
    [incarnation] = incarnations
    announcements = below(incarnation, "gang.announce")
    assert sorted(int(s["properties"]["pass"]) for s in announcements) == list(range(1, 27))
    for announcement in announcements:
        number = int(announcement["properties"]["pass"])
        parts = below(announcement, "completion.pass")
        assert len(parts) == 2
        slot = number % 2
        members = {int(s["properties"]["slot"]): s for s in parts}
        sender, receiver = members[slot], members[1 - slot]
        assert sender["path"] != receiver["path"]
        for part in parts:
            for key in ("job", "gang", "epoch", "incarnation"):
                assert part["properties"][key] == incarnation["properties"][key]
        [send] = below(sender, "gang.send")
        [receive] = below(receiver, "gang.receive")
        assert receive["properties"]["there"] == send["properties"]["here"]
        kernels = []
        backend = ("CUDA", "HIP")[slot]
        for host in below(sender, "completion_work"):
            [completion] = below(host, "gpu.completion")
            [kernel] = below(host, "gpu.activity")
            assert sender["path"] == host["path"] == completion["path"] == kernel["path"]
            p = kernel["properties"]
            assert p["gpu.kind"] == "kernel" and p["gpu.backend"] == backend and p["gpu.device"] == "0"
            for key in ("gpu.device", "gpu.stream", "gpu.submission", "gpu.operation"):
                assert p[key] == completion["properties"][key]
            kernels.append(kernel)
        assert len(kernels) == len({k["properties"]["gpu.stream"] for k in kernels}) == 2
        device = samples[sender["path"], backend, "0"]
        wait = int(receive["properties"]["wait_ns"])
        shared = overlap(receive, *kernels)
        if number > 2 and shared:
            count = sum(overlap(s, receive, *kernels) > 0 for s in device)
            if count:
                examples[backend] = max(examples.get(backend, ()), (wait, number, shared, count))
    for backend in ("CUDA", "HIP"):
        assert backend in examples, f"no {backend} sample overlapping both streams and the peer's receive"
        wait, number, shared, count = examples[backend]
        print(f"pass {number}: peer waited {wait / 1e6:.3f} ms; both {backend} kernels ran during "
              f"{shared / 1e6:.3f} ms of gang.receive; {count} overlapping device samples")


if __name__ == "__main__":
    if len(sys.argv) != 2 or not __debug__:
        sys.exit("usage: python3 tools/check-mixed-recording.py COUNTERS_DIRECTORY (requires assertions)")
    check(Path(sys.argv[1]))
