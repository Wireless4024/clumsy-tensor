#!/usr/bin/env python3
"""Prepare NumPy fixtures, or select fp8, gguf-names, the GSQ/RCO Hub URL, or a local GGUF directory."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent / "fixtures" / "generated"
GGUF_REPO = "ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF"
GGUF_FILES = [f"Qwen3.8-27B-GSQ-RCO-{kind}.gguf" for kind in ("IQ2_S", "IQ3_S")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", help="fp8, gguf-names, https://huggingface.co/" + GGUF_REPO + ", or local directory")
    source = parser.parse_args().source
    if source == "gguf-names":
        output = ROOT / source
        subprocess.run([sys.executable, str(Path(__file__).parent / "fixture_generators/gguf_names.py"),
                        str(output)], check=True)
    elif source == "fp8":
        output = ROOT / "mxfp8"
        if output.is_dir():
            print(f"Reusing MXFP8 fixtures: {output}")
            return
        pending = output.with_name("mxfp8.pending")
        if pending.exists():
            shutil.rmtree(pending)
        subprocess.run([sys.executable, str(Path(__file__).parent / "fixture_generators/mxfp8.py"),
                        "--output", str(pending)], check=True)
        pending.rename(output)
    elif source:
        output = ROOT / GGUF_REPO
        local = Path(source).expanduser()
        if local.is_dir():
            local = local.resolve()
            if not all((local / name).is_file() for name in GGUF_FILES):
                parser.error("local directory must contain " + ", ".join(GGUF_FILES))
            output.parent.mkdir(parents=True, exist_ok=True)
            if not output.exists():
                output.symlink_to(local, target_is_directory=True)
            elif output.resolve() != local:
                parser.error(f"{output} already selects another source; remove that generated path to replace it")
        elif source.removeprefix("https://huggingface.co/").rstrip("/") == GGUF_REPO:
            if not all((output / name).is_file() for name in GGUF_FILES):
                from huggingface_hub import snapshot_download
                snapshot_download(GGUF_REPO, local_dir=output, allow_patterns=GGUF_FILES)
        else:
            parser.error("expected the GSQ/RCO Hub URL or an existing local directory")
        print(f"GGUF fixtures ready: {output}")
    else:
        output = ROOT / "npy"
        if (output / "numpy.json").is_file():
            print(f"Reusing NumPy fixtures: {output}")
            return
        import numpy as np
        output.mkdir(parents=True, exist_ok=True)
        values = [[1.25, -2.5, 3.75], [4.5, 5.5, -6.25]]
        for name, dtype, order, version in [
            ("npy-c-f32.npy", "<f4", "C", (1, 0)),
            ("npy-fortran-be-f64.npy", ">f8", "F", (3, 0)),
        ]:
            with (output / name).open("wb") as stream:
                np.lib.format.write_array(stream, np.array(values, dtype=dtype, order=order),
                                          version=version, allow_pickle=False)
        (output / "numpy.json").write_text(json.dumps({"numpy": np.__version__, "python": sys.version}) + "\n")
        print(f"NumPy fixtures ready: {output}")


if __name__ == "__main__":
    main()
