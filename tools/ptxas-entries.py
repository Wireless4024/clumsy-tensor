#!/usr/bin/env python3
"""Assemble saved PTX one entry at a time, with per-entry time and peak RSS.

Linux only. Entries run serially; ptxas may use --split-compile threads internally.
Each completed result is flushed to results.jsonl before the next entry starts.
The output directory must be new. No Rust compilation or GPU execution occurs.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import select
import shutil
import signal
import subprocess
import sys
import time

ENTRY = re.compile(rb"^\s*(?:(?:\.visible|\.weak)\s+)?\.entry\s+([A-Za-z_$][A-Za-z0-9_$.]*)\s*\(")


def inspect_ptx(path):
    digest = hashlib.sha256()
    entries = []
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            match = ENTRY.match(line)
            if match:
                entries.append(match[1].decode("ascii"))
    if not entries or len(entries) != len(set(entries)):
        raise ValueError("expected nonempty, unique PTX entry definitions")
    return sorted(entries), digest.hexdigest()


def assemble(command, log, timeout):
    start = time.monotonic()
    proc = None
    fd = None
    timed_out = False
    try:
        with log.open("xb") as stream:
            proc = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            fd = os.pidfd_open(proc.pid)
            select.select([fd], [], [], max(0, timeout - (time.monotonic() - start)))
            pid, status, usage = os.wait4(proc.pid, os.WNOHANG)
            if not pid:
                timed_out = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                _, status, usage = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
    finally:
        if fd is not None:
            os.close(fd)
        if proc is not None and proc.returncode is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            _, status, _ = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
    return dict(exit_code=proc.returncode, seconds=time.monotonic() - start,
                peak_rss_kib=usage.ru_maxrss, timed_out=timed_out)


def compiled_entries(readelf, cubin, known):
    # Check defined function symbols in the cubin, not ptxas's progress messages.
    result = subprocess.run([readelf, "--wide", "--symbols", str(cubin)], check=True,
                            capture_output=True, text=True, timeout=10, env={**os.environ, "LC_ALL":"C"})
    return sorted({line.split()[-1] for line in result.stdout.splitlines()
                   if " FUNC " in line and " UND " not in line and line.split()[-1] in known})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ptx", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--arch", required=True, help="ptxas target, e.g. sm_89")
    parser.add_argument("--entry", action="append", help="exact entry name; repeat to select a pilot (default: all)")
    parser.add_argument("--timeout", type=float, default=60, help="seconds per entry (default: 60)")
    parser.add_argument("--split-compile", type=int, default=4)
    parser.add_argument("--ptxas", default="ptxas")
    args = parser.parse_args()
    if not sys.platform.startswith("linux") or not hasattr(os, "pidfd_open"):
        parser.error("Linux wait4 and pidfd support are required")
    if not math.isfinite(args.timeout) or args.timeout <= 0 or args.split_compile < 0:
        parser.error("timeout must be finite and positive; split-compile must be nonnegative")
    ptxas = shutil.which(args.ptxas)
    readelf = shutil.which("readelf")
    if ptxas is None or readelf is None:
        parser.error("ptxas and GNU readelf must be available")
    ptx = args.ptx.resolve(strict=True)
    entries, digest = inspect_ptx(ptx)
    selected = sorted(set(args.entry)) if args.entry else entries
    unknown = set(selected) - set(entries)
    if unknown:
        parser.error("unknown entries: " + ", ".join(sorted(unknown)))
    version = subprocess.check_output([ptxas, "--version"], text=True, timeout=10)
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    options = ["-O3", f"--split-compile={args.split_compile}", f"-arch={args.arch}", "-v"]
    manifest = dict(ptx=str(ptx), ptx_sha256=digest, ptx_bytes=ptx.stat().st_size,
                    ptxas=ptxas, ptxas_version=version, options=options, timeout_seconds=args.timeout,
                    input_entry_count=len(entries), selected_entries=selected,
                    memory_scope="Linux wait4 ru_maxrss for each direct ptxas child, in KiB")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Selected {len(selected)}/{len(entries)} entries; timeout {args.timeout:g}s each; output {out}", file=sys.stderr)
    rows = []
    start = time.monotonic()
    with (out / "results.jsonl").open("x") as results:
        for entry in selected:
            log, cubin = out / (entry + ".log"), out / (entry + ".cubin")
            command = [ptxas, *options, "--entry", entry, str(ptx), "-o", str(cubin)]
            row = dict(entry=entry, command=command, log=log.name, **assemble(command, log, args.timeout))
            row["status"] = "timeout" if row["timed_out"] else "error" if row["exit_code"] else "ok"
            if row["status"] == "ok":
                try:
                    actual = compiled_entries(readelf, cubin, set(entries))
                    if actual != [entry]:
                        raise ValueError(f"cubin entries {actual!r}, expected only {entry!r}")
                    row.update(cubin=cubin.name, cubin_bytes=cubin.stat().st_size, compiled_entries=actual)
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    row.update(status="isolation_error", error=str(error))
            if row["status"] != "ok":
                cubin.unlink(missing_ok=True)
            rows.append(row)
            text = json.dumps(row)
            results.write(text + "\n")
            results.flush()
            print(text, flush=True)
            if row["status"] == "isolation_error":
                break
    summary = dict(selected=len(selected), completed=len(rows), seconds=time.monotonic() - start,
                   counts={status:sum(row["status"] == status for row in rows)
                           for status in ("ok", "error", "timeout", "isolation_error")},
                   slowest=[{key:row[key] for key in ("entry", "status", "seconds", "peak_rss_kib")}
                            for row in sorted(rows, key=lambda row:row["seconds"], reverse=True)[:10]],
                   largest=[{key:row[key] for key in ("entry", "status", "seconds", "peak_rss_kib")}
                            for row in sorted(rows, key=lambda row:row["peak_rss_kib"], reverse=True)[:10]])
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), file=sys.stderr)
    return int(any(row["status"] != "ok" for row in rows))


def terminate(signum, _frame):
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminate)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
