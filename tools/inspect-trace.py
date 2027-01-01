#!/usr/bin/env python3
"""Inspect observed reads and uploads within one TraceProbe host phase, offline."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re


WORKER_MARKERS = ("worker.started", "worker.result_ready", "runtime.collected")


def uint(value):
    if type(value) is not int or not 0 <= value < 1 << 64:
        raise ValueError("expected an unsigned 64-bit timestamp or duration")
    return value


@dataclass
class Span:
    trace: str
    id: str
    parent: str
    name: str
    start: int
    duration: int
    props: dict
    markers: dict

    @property
    def ref(self):
        return f"{self.trace}/{self.id}"

    @classmethod
    def parse(cls, raw):
        trace, id_, parent = (raw[k] for k in ("trace_id", "span_id", "parent_id"))
        for value, width in ((trace, 32), (id_, 16), (parent, 16)):
            if not isinstance(value, str) or not re.fullmatch(f"[0-9a-f]{{{width}}}", value):
                raise ValueError("invalid trace/span identity")
        if not isinstance(raw["name"], str) or id_ == "0" * 16:
            raise ValueError("invalid span name or ID")
        props = {}
        if not isinstance(raw["properties"], list) or not isinstance(raw["events"], list):
            raise ValueError("expected property and event lists")
        for pair in raw["properties"]:
            if not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(x, str) for x in pair):
                raise ValueError("expected a [key, value] string pair")
            key, value = pair
            # Raw export preserves duplicates. A repeated key is not a unique measurement.
            props[key] = value if key not in props else None
        markers = defaultdict(list)
        for event in raw["events"]:
            if event["name"] in ("lookahead.poll", *WORKER_MARKERS):
                markers[event["name"]].append(uint(event["timestamp_unix_ns"]))
        return cls(trace, id_, parent, raw["name"], uint(raw["begin_time_unix_ns"]),
                   uint(raw["duration_ns"]), props, markers)


def load_phase(path, selector):
    spans, children = {}, defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            try:
                span = Span.parse(json.loads(line))
                key = (span.trace, span.id)
                if key in spans:
                    raise ValueError(f"duplicate span {span.ref}")
                spans[key] = span
                children[span.trace, span.parent].append(span)
            except (KeyError, TypeError, ValueError) as err:
                raise ValueError(f"{path}:{n}: {err}") from err
    # Independent device samples (and their losses) are not application phases.
    roots = [s for s in spans.values() if s.parent == "0" * 16 and s.props.get("gpu.scope") != "device"]
    matches = roots if selector is None else [s for s in spans.values() if selector in (s.name, s.ref)]
    if len(matches) != 1:
        choices = matches or roots or list(spans.values())
        examples = "; ".join(f"{s.name} ({s.ref})" for s in choices[:5])
        raise ValueError(f"{path}: {len(matches)} matching phases; select one with --phase NAME or "
                         f"TRACE_ID/SPAN_ID. {examples or 'No span records.'}")
    phase, = matches
    pending, scope, seen = [phase], [], set()
    while pending:
        s = pending.pop()
        if s.id in seen:
            raise ValueError(f"{path}: parent cycle at {s.ref}")
        seen.add(s.id)
        scope.append(s)
        pending.extend(children.get((s.trace, s.id), ()))
    missing = sum(1 for s in spans.values() if s.parent != "0" * 16 and (s.trace, s.parent) not in spans)
    return phase, sorted(scope, key=lambda s: (s.start, s.id)), missing


def ms(ns):
    return f"{ns / 1_000_000:.3f} ms"


def measured(spans, status, field, fmt=str):
    values = []
    for s in spans:
        value = s.props.get(field)
        if s.props.get(status) == "completed" and value and re.fullmatch(r"[0-9]{1,20}", value):
            number = int(value)
            if number < 1 << 64:
                values.append(number)
    total = fmt(sum(values)) if values else "not observed"
    return f"{total} ({len(values)}/{len(spans)} records)"


def compute_coverage(polls, start, end):
    """Wall time covered by the union of recorded same-step poll intervals (in start order)."""
    covered = 0
    for poll in polls:
        a, b = max(start, poll.start), min(end, poll.start + poll.duration)
        if a < b:
            covered += b - a
            start = b
    return covered


def worker_wait(call, jobs, offset, gap, compute):
    if not jobs:
        print(f"  No worker handoff recorded for {call.name} {call.id}; backend readiness is unknown.")
        return
    job = jobs[0]
    print(f"  First worker job of {call.name} {call.id}: {job.ref} (direct jobs observed: {len(jobs)}).")
    if any(len(job.markers[name]) != 1 for name in WORKER_MARKERS):
        print("  Incomplete or ambiguous worker markers; no handoff breakdown.")
        return
    started, ready, collected = (job.markers[name][0] for name in WORKER_MARKERS)
    if not call.start <= job.start <= started <= ready <= collected <= job.start + job.duration:
        print("  Inconsistent worker timestamps; no handoff breakdown.")
        return
    print(f"  Dispatch {offset(job.start)}; worker start {offset(started)}; "
          f"worker result ready {offset(ready)}; runtime collected {offset(collected)}.")
    intervals = [("before dispatch", call.start, job.start), ("dispatch to worker start", job.start, started),
                 ("worker execution", started, ready), ("ready to runtime collection", ready, collected)]
    end = call.start + call.duration
    # A single-job metadata call returns after its await. A cancellation or a later
    # job/retry in the same logical operation is not this job's caller observation.
    if (len(jobs) == 1 and call.name == "storage.metadata"
            and call.props.get("io.status") in ("completed", "error") and collected <= end):
        print(f"  Metadata result observed by caller {offset(end)}.")
        intervals.append(("collection to caller observation", collected, end))
    print("  Host wall time: " + "; ".join(f"{label} {ms(b - a)}" for label, a, b in intervals) + ".")
    if compute:
        print(f"  Same-step current-cluster compute polls cover {ms(compute_coverage(compute, ready, collected))} "
              f"of the {ms(collected - ready)} from worker readiness to runtime collection (host, not GPU time).")
    if gap and intervals[0][1] <= gap[1] < gap[2] <= intervals[-1][2]:
        _, a, b = gap
        print("  Within the recorded poll gap: " + "; ".join(
            f"{label} {ms(min(b, hi) - max(a, lo))}" for label, lo, hi in intervals if max(a, lo) < min(b, hi)
        ) + ".")


def inspect(path, selector):
    phase, spans, missing = load_phase(path, selector)

    def offset(timestamp):
        return f"{(timestamp - phase.start) / 1_000_000:+.3f} ms"

    print(f"{path}: {phase.name} ({phase.ref}); host lifetime {ms(phase.duration)}, "
          f"records in phase subtree: {len(spans)}")
    if missing:
        print(f"  Incomplete ancestry: {missing} records in the file have an unrecorded parent.")
    group_sources = {"placement.acquire_group": "clumsy-nn/src/placement/loading.rs, WeightLoader::prepare",
                     "placement.prepare_group": "clumsy-nn/src/placement/cache.rs, Runtime::prepare_group"}
    groups = {}
    for s in spans:
        if s.name in group_sources:
            groups.setdefault(s.name, s)
    reads = [s for s in spans if s.name in ("storage.read", "storage.read_exact")]
    read = reads[0] if reads else None
    compute = [s for s in spans if phase.name == "placement.lookahead" and s.parent == phase.id
               and s.name == "placement.compute_poll"]
    polls = sorted(phase.markers["lookahead.poll"])
    gap = max(((b - a, a, b) for a, b in zip(polls, polls[1:])
               if read and read.start <= a < b <= read.start + read.duration), default=None)
    metas = [s for s in spans if read and s.parent == read.id and s.name == "storage.metadata"]
    meta = next((s for s in metas if gap and s.start <= gap[1] and gap[2] <= s.start + s.duration),
                next(iter(metas), None))
    copies = [s for s in spans if s.name == "gpu.completion" and s.props.get("gpu.kind") == "transfer"
              and s.props.get("gpu.direction") == "h2d"]
    waits = [s for s in spans if s.name == "gpu.transfer.wait" and s.props.get("io.direction") == "h2d"]

    events = [(s.start, f"{s.name} {s.id} begins") for s in groups.values()]
    if read:
        events.extend([(read.start, f"{read.name} {read.id} begins (backend={read.props.get('io.backend') or '?'})"),
                       (read.start + read.duration, f"{read.name} {read.id} ends "
                        f"(caller status={read.props.get('io.status') or '?'})")])
        if meta:
            events.append((meta.start, f"nested {meta.name} {meta.id} (backend={meta.props.get('io.backend') or '?'})"))
    if copies:
        copy = copies[0]
        events.append((copy.start, f"{copy.name} {copy.id} H2D host span begins "
                       f"(stream={copy.props.get('gpu.stream') or '?'}, host lifetime {ms(copy.duration)})"))
    if waits:
        wait = waits[0]
        events.append((wait.start, f"{wait.name} {wait.id} begins (H2D ticket, "
                       f"caller status={wait.props.get('io.status') or '?'})"))
    for t, label in sorted(events):
        print(f"  {offset(t)}  {label}")

    print(f"  Storage read spans: {len(reads)}; bytes on success: {measured(reads, 'io.status', 'io.completed_bytes')}")
    print(f"  H2D host ticket spans: {len(waits)}; bytes on success: {measured(waits, 'io.status', 'io.completed_bytes')}")
    print(f"  H2D native completion spans: {len(copies)}; bytes on success: {measured(copies, 'gpu.status', 'gpu.bytes')}")
    print(f"  Summed H2D device events: {measured(copies, 'gpu.status', 'gpu.elapsed_ns', ms)}; "
          "not wall time or copy/compute overlap.")

    if groups:
        for name in groups:
            print(f"  Source lead ({name}): {group_sources[name]}.")
    elif read:
        print(f"  Source lead ({read.name}): clumsy-runtime/src/fs/tracing.rs, Call::poll.")
    elif copies:
        print("  Source lead (gpu.completion): clumsy-gpu-driver/src/profiling/gpu.rs, copy_span.")
    elif waits:
        print("  Source lead (gpu.transfer.wait): clumsy-gpu-driver/src/profiling/transfer.rs, TransferWait::finish.")
    if read or phase.name == "storage.metadata":
        if gap:
            duration, a, b = gap
            print(f"  Longest gap between recorded phase lookahead.poll events inside the first read: "
                  f"{offset(a)} to {offset(b)} ({ms(duration)}).")
            if compute:
                print(f"  Same-step current-cluster compute polls cover {ms(compute_coverage(compute, a, b))} "
                      "of that gap on the host.")
            if meta and meta.start <= a < b <= meta.start + meta.duration:
                print(f"  The whole gap is inside the caller wait for {meta.name} {meta.id}.")
            if "placement.acquire_group" in groups:
                print("  For rolling weights, inspect StreamingPlan::run in clumsy-nn/src/placement/streaming.rs; "
                      "it polls loading with compute.")
        elif read:
            print("  No adjacent phase lookahead.poll markers wholly inside the first read; polling delay is unknown.")
        call = meta or read or phase
        jobs = [s for s in spans if s.parent == call.id and s.name == "runtime.blocking_job"]
        worker_wait(call, jobs, offset, gap, compute)
        print("  Limit: caller and worker intervals are host wall time, not SSD service time. "
              "Metadata readiness is not payload readiness.")
        if not jobs:
            print("  Next probe: timestamp readiness of the matching request independently of the waiter. "
                  "For worker-backed metadata, record a fresh trace with runtime.blocking_job markers.")
    elif copies or waits:
        print("  Limit: no storage read observed; this does not establish the weight source or zero disk time.")
        print("  Next probe: capture copy and kernel start/end on their native streams to test overlap; "
              "host waits and device durations cannot place both on a timeline.")
    else:
        longest = max((s for s in spans if s is not phase), key=lambda s: s.duration, default=phase)
        print(f"  Longest observed {'phase' if longest is phase else 'descendant'}: {longest.name} {longest.id}, "
              f"{ms(longest.duration)} inclusive host time; not proof of a bottleneck.")
        print(f"  Next probe: inspect the emitter of {longest.name!r} and trace its immediate work or wait; "
              "no storage read or H2D was identified in this scope.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, nargs="+", help="one JSONL capture, optionally followed by a matched control")
    parser.add_argument("--phase", help="exact span name or TRACE_ID/SPAN_ID (default: the sole application root)")
    args = parser.parse_args()
    try:
        for path in args.trace:
            inspect(path, args.phase)
    except (OSError, ValueError) as err:
        parser.exit(1, f"{parser.prog}: {err}\n")


if __name__ == "__main__":
    main()
