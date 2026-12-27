"""Merge and render saved GPU samples with PTS. No GPU, NumPy or Cargo required."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import tempfile
from xml.etree import ElementTree as ET

from pts import PROFILE, element, invoke
from workloads import CASES, TITLES, label, ratios, validate, validate_standalone


def measurement(root, graphs, name, case, scope, value, samples=()):
    key = f"{case.key}-{scope}"
    if key not in graphs:
        title = {"tensor": "Tensor", "prepared": "Prepared BLAS", "ratio": "Tensor ratio",
                 "wall": "Tensor wall", "wall-ratio": "WGPU / native"}[scope]
        scale = {"ratio": "Time / PyTorch", "wall-ratio": "Time / native"}.get(scope, "Microseconds")
        graph = element(root, "Result", Identifier=PROFILE, Title=f"Clumsy {title} - {TITLES[case.op]}",
                        Arguments=key, Description=case.description, Scale=scale, Proportion="LIB", DisplayFormat="BAR_GRAPH")
        graphs[key] = element(graph, "Data")
    raw = ":".join(f"{v:.6f}" for v in samples)
    element(graphs[key], "Entry", Identifier=name, Value=f"{value:.3f}", RawString=raw)


def standalone(run, root, stamp, systems, graphs):
    validate_standalone(run)
    card = run["card"]
    native = run.get("native")
    route = f"{card['api']} {card['shader']}"
    if run["os"] == "macos" and card["api"] == "Vulkan":
        route = "MoltenVK " + route
    element(root, "Generated", Title="Clumsy Tensor - synchronized wall time", TestClient="Clumsy Tensor",
            LastModified=stamp, Description="Median wall time per resident Tensor call, including allocation, "
            "15 synchronized batches of 50 after 10 warmups. Checked against scalar FP64 before and after. "
            "Ratios compare WGPU to native within one run on the same physical card only.")
    software = (f"OS: {run['os']} {run['arch']}, Clumsy: {run['revision']}, debug assertions: {run['debug_assertions']}, "
                f"policy: {run['numerical_policy']}, fixture: {run['fixture']}, backends: {', '.join(run['backends'])}")
    hardware = f"Graphics: {card['name']} ({card['pci'] or 'PCI unavailable'})"
    for device in (card, native):
        if not device:
            continue
        is_wgpu = device is card
        path = route if is_wgpu else device["target"]
        name = f"{card['name']} ({device['backend'].upper()} {device['ordinal']}) - {path}"
        driver = f"{device['driver']} {device.get('driver_info', '')}".strip() or "not reported"
        notes = f"{run['scope']}; {run['clock']}; {path}; driver: {driver}"
        if is_wgpu:
            notes += (f"; timestamp query: {card['timestamp_query']}; max workgroup: {card['max_workgroup_invocations']}"
                      f"; max storage binding: {card['max_storage_binding_bytes']} bytes")
        for row in run["rows"]:
            result = row if is_wgpu else row["native"]
            case = CASES[row["case"]]
            if result["status"] == "unsupported":
                notes += f"; {case.key} unsupported: {result['reason']}"
                continue
            measurement(root, graphs, name, case, "wall", result["wall_us"], result["wall_samples_us"])
            if is_wgpu and "wgpu_over_native" in row:
                measurement(root, graphs, name, case, "wall-ratio", row["wgpu_over_native"])
        systems[name] = element(root, "System", Identifier=name, Hardware=hardware, Software=software,
                                User="", TimeStamp=stamp, TestClientVersion="", Notes=notes)


def composite(path, run=None):
    if run is None:
        run = json.loads(path.read_text())
    stamp = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    root = ET.Element("PhoronixTestSuite")
    systems, graphs = {}, {}
    if "format" in run:
        standalone(run, root, stamp, systems, graphs)
    else:
        events(run, root, stamp, systems, graphs)
    if not graphs:
        raise ValueError(f"no measurements: {path}")
    # PTS uses one system per series. Keep the native system and result sections together.
    root[:] = [root[0], *systems.values(), *root.findall("Result")]
    ET.indent(root)
    return ET.ElementTree(root)


def events(run, root, stamp, systems, graphs):
    card = run["card"]
    backend = card["backend"]
    gpu = card["name"].removeprefix("NVIDIA GeForce ").removeprefix("AMD Radeon ")
    device = f"{backend.upper()} {card['ordinal']}"
    element(root, "Generated", Title="Clumsy Tensor - GPU comparisons", TestClient="Clumsy Tensor",
            LastModified=stamp, Description="Median GPU event time per call, 15 batches of 50 after 10 warmups. "
            "Inputs resident. Tensor calls include output allocation; prepared BLAS uses preallocated buffers. "
            "Checked against NumPy FP64 before and after timing. Ratios use the same card's eager PyTorch time.")
    relative = {(r["case"], r["implementation"]): ratio for r, ratio in ratios(run["rows"])}
    for row in run["rows"]:
        case = validate(card, row)
        impl = row["implementation"]
        name = f"{gpu} ({device}) - {label(backend, impl, case)}"
        if name not in systems:
            software = (f"OS: Linux {run['kernel']}, Compiler: {run['compiler']}, "
                        f"Clumsy: {run['revision']}{'-dirty' if run['dirty'] else ''} {run['profile']}")
            if impl == "torch":
                software += f", PyTorch: {run['torch'].split()[0]}"
            notes = f"{run['machine']}; {row['scope']}; driver: {run['driver']}; SDK: {run['sdk']}"
            if run["skipped"]:
                notes += "; skipped: " + "; ".join(run["skipped"])
            systems[name] = element(root, "System", Identifier=name, Hardware=f"Graphics: {card['name']} ({card['target']})",
                                    Software=software, User="", TimeStamp=stamp, TestClientVersion="", Notes=notes)
        ratio = relative.get((case.key, impl))
        if row.get("time_ratio") != ratio:
            raise ValueError(f"inconsistent same-card ratio: {name} {case.key}")
        measurement(root, graphs, name, case, "prepared" if impl == "direct" else "tensor",
                    row["event_us"], row["event_samples_us"])
        if ratio is not None:
            measurement(root, graphs, name, case, "ratio", ratio)


def entries(trees):
    """A merge must not drop, coalesce, duplicate or split measurements."""
    data = {}
    for tree in trees:
        seen = set()
        for graph in tree.findall("Result"):
            key = graph.findtext("Arguments")
            if key in seen:
                raise ValueError(f"split graph: {key}")
            seen.add(key)
            for row in graph.findall("Data/Entry"):
                pair = key, row.findtext("Identifier")
                if pair in data:
                    raise ValueError(f"duplicate measurement: {pair}")
                data[pair] = graph.findtext("Scale"), float(row.findtext("Value"))
    return data


def export(pts, directories, dest):
    files = [file for directory in directories for file in sorted(directory.glob("*.json"))]
    if not files or any(not list(d.glob("*.json")) for d in directories):
        raise ValueError("each directory must contain saved GPU JSON files")
    runs = [json.loads(path.read_text()) for path in files]
    if len({(run.get("format"), run.get("debug_assertions")) for run in runs}) != 1:
        raise ValueError("report synchronized wall, GPU event and different build profiles separately")
    trees = [composite(path, run) for path, run in zip(files, runs)]
    expected = entries(trees)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        home = Path(tmp).resolve()
        sources = []
        for index, tree in enumerate(trees):
            source = home / "results" / f"card-{index}"
            source.mkdir(parents=True)
            tree.write(source / "composite.xml", encoding="utf-8", xml_declaration=True)
            sources.append(source.name)
        if len(sources) > 1:
            invoke(pts, home, "merge-results", *sources)
            [xml] = (home / "results").glob("merge-*/composite.xml")
            if entries([ET.parse(xml)]) != expected:
                raise ValueError("PTS merge changed measurements or series identifiers")
        else:
            xml = source / "composite.xml"
        html = home / "report.html"
        invoke(pts, home, "result-file-to-html", xml, OUTPUT_FILE=str(html))
        charts = [svg for svg in re.findall(r"<svg\b.*?</svg>", html.read_text(), re.DOTALL)
                  if "Microseconds" in svg or "Time / PyTorch" in svg or "Time / native" in svg]
        graphs = ET.parse(xml).findall("Result")
        if len(charts) != len(graphs):
            raise RuntimeError(f"expected {len(graphs)} graphs from PTS, got {len(charts)}")
        for graph, chart in zip(graphs, charts):
            key = graph.findtext("Arguments")
            (dest / f"{key}.svg").write_text(chart)
        xml.replace(dest / "composite.xml")
        html.replace(dest / "report.html")
    print(f"Report: {dest / 'report.html'} ({len(graphs)} graphs, {len(expected)} measurements and ratios)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, help="new directory (required when merging separate runs)")
    parser.add_argument("--pts", default="phoronix-test-suite")
    args = parser.parse_args()
    if args.output:
        args.output.mkdir(parents=True)
    elif len(args.directories) > 1:
        parser.error("use --output when merging separate runs")
    export(args.pts, args.directories, args.output or args.directories[0])


if __name__ == "__main__":
    main()
