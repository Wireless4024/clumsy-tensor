#!/usr/bin/env python3
"""Prepare CUDA FP8 tensor/block references once; pass fp8 for the optional HF tensorwide kernel reference."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent / "fixtures" / "generated"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extra", nargs="?", choices=["fp8"])
    args = parser.parse_args()
    names = ["fp8", "fp8_block"] + (["fp8_tensorwide"] if args.extra else [])
    missing = [name for name in names if not (ROOT / name).is_dir()]
    if not missing:
        print(f"Reusing FP8 fixtures: {ROOT}")
        return
    import torch
    if not torch.cuda.is_available():
        if args.extra:
            parser.error("the HF FP8 reference requires CUDA PyTorch and an NVIDIA GPU")
        print("FP8 references not generated: setup needs CUDA PyTorch and an NVIDIA GPU; ordinary tests do not.")
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    for name in missing:
        output = ROOT / name
        pending = ROOT / f"{name}.pending"
        if pending.exists():
            shutil.rmtree(pending)
        subprocess.run([sys.executable, str(Path(__file__).parent / "fixture_generators" / f"{name}.py"),
                        "--output", str(pending)], check=True)
        pending.rename(output)
    print(f"FP8 fixtures ready: {ROOT}")


if __name__ == "__main__":
    main()
