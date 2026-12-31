#!/usr/bin/env python3
"""Make an exported tree publishable and print the order to upload its packages in.

A checkout is not publishable as it stands:

- The workspace sets `publish = false` and its members inherit it, so nothing
  is uploaded from a checkout by accident. Each named package gets its own
  `publish = true`; the rest of the export stays unpublishable.
- `clumsy-kernels` names the CUDA carrier, which a registry package cannot
  carry. `strip-cuda-carrier.py` removes it. Pin the two complete kernel tars
  from the same release's `deploy/inference/release.py` output in the package.
- A package may have a dev-dependency that depends back on it, directly or
  through other packages. A registry accepts an upload only when every
  dependency that carries a version is already there, dev-dependencies
  included, so no package of such a loop could go first. Those dev-dependencies
  are removed. The published package cannot build the tests that used them.
- `Cargo.lock` records the development graph, where local forks stand in for
  some registry packages. Cargo derives each package's own lock from it, and a
  version chosen while a fork stood in can fail to build with the registry
  package. The export loses the file, so each package's lock is resolved afresh.

Run it on an export of the tree being published, never on a checkout, and name
the packages of the release:

    git archive TAG | tar -x -C EXPORT
    tools/prepare-publication.py --kernel-assets DOWNLOADS EXPORT clumsy-tensor clumsy-nn ... > order.txt

Each printed package has its dependencies printed before it, dev-dependencies
included. A second run with the same names changes no manifest and prints the
same order.
"""

import argparse
import graphlib
import hashlib
import pathlib
import re
import subprocess
import sys
import tomllib

KINDS = ("dependencies", "build-dependencies", "dev-dependencies")
DEV = "dev-dependencies"
SECTION = re.compile(r"(?m)^\[.*\][ \t]*(?:#.*)?$")


def tables(manifest: dict):
    """Every dependency table of a manifest with its kind, target-specific ones included."""
    for owner in (manifest, *manifest.get("target", {}).values()):
        for kind in KINDS:
            yield kind, owner.get(kind, {})


def enable_publication(path: pathlib.Path) -> None:
    """Give a package its own `publish = true` where it inherits the workspace's setting."""
    text = path.read_text()
    expected = tomllib.loads(text)
    if expected["package"].get("publish") in (None, True):
        return
    edited, count = re.subn(r"(?m)^publish\.workspace[ \t]*=[ \t]*true[ \t]*$", "publish = true", text)
    expected["package"]["publish"] = True
    if count != 1 or tomllib.loads(edited) != expected:
        sys.exit(f"{path}: could not set `publish = true` in [package] alone")
    path.write_text(edited)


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
    parser.add_argument("--kernel-assets", type=pathlib.Path, help="directory with the release's cuda.tar and hip.tar")
    args = parser.parse_args()
    root, release = args.export, set(args.packages)
    if (root / ".git").exists():
        sys.exit(f"{root} is a checkout: run this on an export")

    # Names and `publish` settings are checked before the first edit. The
    # dependency checks read the stripped manifest and come after it. A run they
    # stop has already marked its packages: repeat it with names added, or on a
    # fresh export when a name has to go.
    workspace = tomllib.loads((root / "Cargo.toml").read_text())
    manifests = members(root, workspace)
    if missing := sorted(release - manifests.keys()):
        sys.exit(f"not workspace members: {missing}")
    inherited = workspace["workspace"].get("package", {}).get("publish")
    for name in sorted(manifests):
        declared = tomllib.loads(manifests[name].read_text())["package"].get("publish")
        if name in release and declared not in (None, True, {"workspace": True}):
            sys.exit(f"{name} sets its own `publish`")
        if name not in release and (inherited if declared == {"workspace": True} else declared) is not False:
            sys.exit(f"{name} is publishable and not in the release")
    if "clumsy-kernels" in release:
        if not args.kernel_assets:
            parser.error("publishing clumsy-kernels requires --kernel-assets from the full release build")
        version = workspace["workspace"]["package"]["version"]
        pins = manifests["clumsy-kernels"].parent / "build" / "release.sha256"
        lines = []
        for name in ("cuda.tar", "hip.tar"):
            with (args.kernel_assets / name).open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            lines.append(f"{digest}  v{version}/{name}\n")
        pins.write_text("".join(lines))
    for name in sorted(release):
        enable_publication(manifests[name])
    (root / "Cargo.lock").unlink(missing_ok=True)
    if "clumsy-kernels" in release:
        strip = pathlib.Path(__file__).with_name("strip-cuda-carrier.py")
        subprocess.run([sys.executable, strip, manifests["clumsy-kernels"]], check=True, stdout=sys.stderr)
    shared = workspace["workspace"].get("dependencies", {})

    # Edges between the packages of the release. A dev-dependency is kept apart
    # with the key that declares it, because only it can be given up.
    needs = {name: set() for name in release}
    tests = {name: {} for name in release}
    for name in sorted(release):
        for kind, table in tables(tomllib.loads(manifests[name].read_text())):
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
                elif "version" in entry or kind != DEV:
                    # Cargo leaves a dev-dependency without a version out of the package; any other must be uploaded.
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
        {name: sorted(needs[name] | (tests[name].keys() - cyclic[name])) for name in sorted(release)}
    )
    try:
        print("\n".join(order.static_order()))
    except graphlib.CycleError as error:
        sys.exit(f"the release has a dependency cycle outside dev-dependencies: {error.args[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
