#!/usr/bin/env python3
"""Prepare pinned GGML encode/decode fixtures once (Python stdlib + C compiler).

An optional argument selects an existing llama.cpp checkout instead of downloading
its two pinned source files. No model weights are needed.
"""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen

from fixture_generators.ggml import HASHES, PIN

ROOT = Path(__file__).resolve().parent / "fixtures" / "generated"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", nargs="?", type=Path)
    args = parser.parse_args()
    outputs = [(ROOT / "ggml-reference.bin", []), (ROOT / "ggml-encode-reference.bin", ["--encode"])]
    missing = [(path, options) for path, options in outputs
               if not path.is_file() or path.read_bytes() != (ROOT.parent / path.name).read_bytes()]
    if not missing:
        print(f"Reusing GGML fixtures: {ROOT}")
        return
    upstream = args.upstream or ROOT / "llama.cpp"
    if args.upstream is None:
        source = upstream / "ggml" / "src"
        source.mkdir(parents=True, exist_ok=True)
        for name, expected in HASHES.items():
            path = source / name
            if not path.is_file():
                url = f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{PIN}/ggml/src/{name}"
                print(f"Downloading {url}", flush=True)
                with urlopen(url, timeout=60) as response:
                    data = response.read()
                if hashlib.sha256(data).hexdigest() != expected:
                    raise RuntimeError(f"unexpected pinned GGML source: {name}")
                path.write_bytes(data)
    for output, options in missing:
        pending = output.with_suffix(".pending")
        subprocess.run([sys.executable, str(Path(__file__).parent / "fixture_generators/ggml.py"),
                        "--upstream", str(upstream), "--work", str(ROOT / "build"),
                        "--output", str(pending), *options], check=True)
        pending.replace(output)
    print(f"GGML fixtures ready: {ROOT}")


if __name__ == "__main__":
    main()
