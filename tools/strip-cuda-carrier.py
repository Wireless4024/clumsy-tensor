#!/usr/bin/env python3
"""Remove the CUDA carrier from a clumsy-kernels manifest that is about to be published.

A registry package cannot carry `clumsy-kernels-builtin`: Cargo parses its
artifact dependencies only under `-Z bindeps`, and the default `built-in`
feature names it through weak dependency features, so every consumer would
need that flag. The published facade keeps `cuda`; without the carrier it
embeds CUDA archives from `download-kernels` or `CLUMSY_KERNEL_BUNDLE`,
or takes its images at run time.

Run this on an export of the tree being published. The development manifest
keeps the carrier.

    tools/strip-cuda-carrier.py EXPORT/clumsy-kernels/Cargo.toml
    tools/strip-cuda-carrier.py --check clumsy-kernels/Cargo.toml
"""

import argparse
import pathlib
import re
import sys
import tomllib

CARRIER = "clumsy-kernels-builtin"
FEATURE = "cuda-carrier"


def strip(text: str) -> str:
    # The dependency and the feature that owns it, each with the comment above it.
    text = re.sub(rf"(?m)(?:^#.*\n)*^{CARRIER}\s*=.*\n", "", text)
    text = re.sub(rf"(?m)(?:^#.*\n)*^{FEATURE}\s*=.*\n", "", text)
    # Every feature value that names either: the owner, `dep:` and `?/` forms.
    return re.sub(rf'\s*"(?:{FEATURE}|dep:{CARRIER}|{CARRIER}\??/[^"]*)",?', "", text)


def verify(text: str) -> dict:
    manifest = tomllib.loads(text)
    features = manifest["features"]
    optional = {
        name
        for table in ("dependencies", "build-dependencies")
        for name, spec in manifest.get(table, {}).items()
        if isinstance(spec, dict) and spec.get("optional")
    }
    for table in ("dependencies", "build-dependencies", "dev-dependencies"):
        assert CARRIER not in manifest.get(table, {}), f"{CARRIER} remains in [{table}]"
    assert FEATURE not in features, f"feature {FEATURE} remains"
    for name, values in features.items():
        for value in values:
            assert CARRIER not in value and value != FEATURE, f"{name} still names {value}"
            if "/" not in value and not value.startswith("dep:"):
                assert value in features or value in optional, f"{name} names unknown {value}"
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("manifest", type=pathlib.Path)
    parser.add_argument("--check", action="store_true", help="verify the result without writing it")
    args = parser.parse_args()
    if not __debug__:
        sys.exit("run without -O: the verification is written as assertions")

    original = args.manifest.read_text()
    assert tomllib.loads(original)["package"]["name"] == "clumsy-kernels", "not the clumsy-kernels manifest"
    stripped = strip(original)
    mentions = original.count(CARRIER) - stripped.count(CARRIER)
    manifest = verify(stripped)
    if not args.check:
        args.manifest.write_text(stripped)
    action = "would remove" if args.check else "removed"
    print(f"{action} {mentions} carrier mentions; cuda = {manifest['features']['cuda']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
