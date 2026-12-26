"""Merge and render saved GPU samples with PTS. No GPU, NumPy or Cargo required."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import tempfile
from xml.etree import ElementTree as ET

from pts import PROFILE, element, invoke
from workloads import TITLES, label, ratios, validate


def composite(path):
    run = json.loads(path.read_text())
    card = run["card"]
    backend = card["backend"]
    gpu = card["name"].removeprefix("NVIDIA GeForce ").removeprefix("AMD Radeon ")
    device = f"{backend.upper()} {card['ordinal']}"
    stamp = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    root = ET.Element("PhoronixTestSuite")
    element(root, "Generated", Title="Clumsy Tensor - GPU comparisons", TestClient="Clumsy Tensor",
            LastModified=stamp, Description="Median GPU event time per call, 15 batches of 50 after 10 warmups. "
            "Inputs resident. Tensor calls include output allocation; prepared BLAS uses preallocated buffers. "
            "Checked against NumPy FP64 before and after timing. Ratios use the same card's eager PyTorch time.")
    systems, graphs = {}, {}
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
            raise ValueError(f"inconsistent same-card ratio: {path} {name} {case.key}")
        metrics = [("prepared" if impl == "direct" else "tensor", row["event_us"])]
        if ratio is not None:
            metrics.append(("ratio", ratio))
        for scope, value in metrics:
            key = f"{case.key}-{scope}"
            if key not in graphs:
                title = {"tensor": "Tensor", "prepared": "Prepared BLAS", "ratio": "Tensor ratio"}[scope]
                graph = element(root, "Result", Identifier=PROFILE, Title=f"Clumsy {title} - {TITLES[case.op]}",
                                Arguments=key, Description=case.description,
                                Scale="Time / PyTorch" if scope == "ratio" else "Microseconds",
                                Proportion="LIB", DisplayFormat="BAR_GRAPH")
                graphs[key] = element(graph, "Data")
            raw = "" if scope == "ratio" else ":".join(f"{v:.6f}" for v in row["event_samples_us"])
            element(graphs[key], "Entry", Identifier=name, Value=f"{value:.3f}", RawString=raw)
    if not graphs:
        raise ValueError(f"no measurements: {path}")
    # PTS uses one system per series. Keep the native system and result sections together.
    root[:] = [root[0], *systems.values(), *root.findall("Result")]
    ET.indent(root)
    return ET.ElementTree(root)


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
    trees = [composite(path) for path in files]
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
                  if "Microseconds" in svg or "Time / PyTorch" in svg]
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
