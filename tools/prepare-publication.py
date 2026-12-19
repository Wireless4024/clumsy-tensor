#!/usr/bin/env python3
"""Make an exported tree publishable and print the order to upload its packages in.

A checkout is not publishable as it stands:

- The workspace sets `publish = false`, so nothing is uploaded from a checkout
  by accident. The export gets `publish = true`.
- `clumsy-kernels` names the CUDA carrier, which a registry package cannot
  carry. `strip-cuda-carrier.py` removes it.
- A package may have a dev-dependency on a package that depends on it. A
  registry accepts an upload only when every dependency that carries a version
  is already there, dev-dependencies included, so neither of the two could go
  first. Those dev-dependencies are removed. The published package cannot build
  the tests that used them.

Run it on an export of the tree being published, never on a checkout, and name
the packages of the release:

    git archive TAG | tar -x -C EXPORT
    tools/prepare-publication.py EXPORT clumsy-tensor clumsy-nn ... > order.txt

Each printed package has its dependencies printed before it, dev-dependencies
included.
"""

import argparse
import graphlib
import pathlib
import re
import subprocess
import sys
import tomllib

KINDS = ("dependencies", "build-dependencies", "dev-dependencies")
DEV = "dev-dependencies"
SECTION = re.compile(r"(?m)^\[.*\]\s*(?:#.*)?$")


def tables(manifest: dict):
    """Every dependency table of a manifest with its kind, target-specific ones included."""
    for owner in (manifest, *manifest.get("target", {}).values()):
        for kind in KINDS:
            yield kind, owner.get(kind, {})


def enable_publication(root: pathlib.Path) -> dict:
    """Set the workspace's inherited `publish` to true and return the parsed manifest."""
    path = root / "Cargo.toml"
    text = path.read_text()
    expected = tomllib.loads(text)
    start = re.search(r"(?m)^\[workspace\.package\]\s*$", text)
    if expected["workspace"]["package"].get("publish") is not False or not start:
        sys.exit("the workspace manifest does not set `publish = false`: is this an untouched export?")
    end = SECTION.search(text, start.end())
    stop = end.start() if end else len(text)
    section, count = re.subn(r"(?m)^publish\s*=\s*false\s*$", "publish = true", text[start.end() : stop])
    text = text[: start.end()] + section + text[stop:]
    expected["workspace"]["package"]["publish"] = True
    if count != 1 or tomllib.loads(text) != expected:
        sys.exit("could not set `publish = true` in [workspace.package] alone")
    path.write_text(text)
    return expected


def members(root: pathlib.Path, workspace: dict) -> dict:
    """Manifest path of every workspace member, by package name."""
    found = {}
    for pattern in workspace["workspace"]["members"]:
        for directory in sorted(root.glob(pattern)):
            manifest = directory / "Cargo.toml"
            if manifest.is_file():
                found[tomllib.loads(manifest.read_text())["package"]["name"]] = manifest
    return found


def remove_dev_dependencies(path: pathlib.Path, keys: set) -> None:
    """Delete the named entries from every dev-dependency table of a manifest."""
    text = path.read_text()
    expected = tomllib.loads(text)
    for kind, table in tables(expected):
        if kind == DEV:
            for key in keys:
                table.pop(key, None)
    entry = re.compile(rf"(?m)^(?:{'|'.join(map(re.escape, sorted(keys)))})(?:\s*=|\.).*\n")
    headers = list(SECTION.finditer(text))
    pieces, position = [], 0
    for index, header in enumerate(headers):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        if header.group().split("]")[0].endswith(DEV):
            pieces += [text[position : header.end()], entry.sub("", text[header.end() : end])]
            position = end
    edited = "".join(pieces) + text[position:]
    if tomllib.loads(edited) != expected:
        sys.exit(f"{path}: could not remove {sorted(keys)} from its dev-dependencies alone")
    path.write_text(edited)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("export", type=pathlib.Path, help="root of the exported tree")
    parser.add_argument("packages", nargs="+", help="the packages being published")
    args = parser.parse_args()
    root, release = args.export, set(args.packages)
    if (root / ".git").exists():
        sys.exit(f"{root} is a checkout: run this on an export")

    workspace = enable_publication(root)
    if "clumsy-kernels" in release:
        strip = pathlib.Path(__file__).with_name("strip-cuda-carrier.py")
        subprocess.run([sys.executable, strip, root / "clumsy-kernels" / "Cargo.toml"], check=True, stdout=sys.stderr)
    manifests = members(root, workspace)
    if missing := sorted(release - manifests.keys()):
        sys.exit(f"not workspace members: {missing}")
    shared = workspace["workspace"].get("dependencies", {})

    # Edges between the packages of the release. A dev-dependency is kept apart
    # with the key that declares it, because only it can be given up.
    needs = {name: set() for name in release}
    tests = {name: {} for name in release}
    for name in sorted(release):
        manifest = tomllib.loads(manifests[name].read_text())
        if manifest["package"].get("publish") not in (None, True, {"workspace": True}):
            sys.exit(f"{name} sets its own `publish`")
        for kind, table in tables(manifest):
            for key, spec in table.items():
                spec = spec if isinstance(spec, dict) else {"version": spec}
                entry = shared.get(key, {}) if spec.get("workspace") else spec
                entry = entry if isinstance(entry, dict) else {"version": entry}
                target = spec.get("package") or entry.get("package") or key
                if target == name or target not in manifests:
                    continue
                if target in release and kind == DEV:
                    tests[name].setdefault(target, set()).add(key)
                elif target in release:
                    needs[name].add(target)
                elif "version" in entry:
                    # Cargo drops a dev-dependency without a version from the package; any other must be uploaded.
                    sys.exit(f"{name} has {target} in its {kind}, which is not in the release")

    def reaches(start: str, goal: str) -> bool:
        seen, pending = set(), [start]
        while pending:
            node = pending.pop()
            if node == goal:
                return True
            if node not in seen:
                seen.add(node)
                pending += needs[node] | tests[node].keys()
        return False

    cyclic = {name: {target for target in tests[name] if reaches(target, name)} for name in release}
    for name in sorted(release):
        if cyclic[name]:
            remove_dev_dependencies(manifests[name], {key for target in cyclic[name] for key in tests[name][target]})
            print(f"{name}: removed dev-dependencies on {sorted(cyclic[name])}", file=sys.stderr)
    order = graphlib.TopologicalSorter(
        {name: needs[name] | (tests[name].keys() - cyclic[name]) for name in sorted(release)}
    )
    try:
        print("\n".join(order.static_order()))
    except graphlib.CycleError as error:
        sys.exit(f"the release has a dependency cycle outside dev-dependencies: {error.args[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
