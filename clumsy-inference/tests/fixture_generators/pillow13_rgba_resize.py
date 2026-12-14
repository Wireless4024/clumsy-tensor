"""Save small RGBA LANCZOS goldens from the actual Pillow 13.0.0 API.

No resampling or alpha arithmetic is reimplemented. Alternative pass-order
probes ensure the anisotropic cases can detect a wrong intermediate axis.
"""
import argparse
import json
from pathlib import Path

import PIL
from PIL import Image

REVISION = "293218ad059d994baf1777d882911bed6a49704a"


def pattern(height, width, opaque=False):
    alpha = [0, 1, 2, 7, 31, 63, 127, 128, 193, 254, 255]
    return bytes(channel for y in range(height) for x in range(width) for channel in (
        (29 * x + 67 * y + 13 * x * y + 11) % 256,
        (211 * x + 17 * y + 37) % 256,
        (97 * x + 73 * y + 19 * x * y + 5) % 256,
        255 if opaque else alpha[(x + 3 * y + 2 * x * y) % len(alpha)]))


def generate(path):
    if PIL.__version__ != "13.0.0":
        raise RuntimeError(f"expected Pillow 13.0.0, got {PIL.__version__}")
    edges = bytes([255, 0, 0, 0, 0, 255, 0, 1, 0, 0, 255, 128, 255, 255, 0, 255,
                   7, 99, 231, 0, 250, 3, 128, 2, 120, 200, 10, 254, 255, 255, 255, 255])
    cases = [
        ("alpha_edges", [2, 4], [5, 9], edges),
        ("noninteger_downscale", [7, 11], [4, 6], pattern(7, 11)),
        ("noninteger_upscale", [3, 5], [8, 11], pattern(3, 5)),
        ("anisotropic_vertical_first", [11, 7], [3, 5], pattern(11, 7)),
        ("anisotropic_horizontal_first", [7, 11], [5, 3], pattern(7, 11)),
        ("mixed_down_up", [9, 4], [4, 9], pattern(9, 4)),
        ("vertical_only", [7, 4], [3, 4], pattern(7, 4)),
        ("horizontal_only", [4, 7], [4, 3], pattern(4, 7)),
        ("opaque_edges", [5, 7], [9, 4], pattern(5, 7, opaque=True)),
        ("one_low_alpha_pixel", [1, 1], [3, 5], bytes([13, 127, 249, 1])),
        ("collapse_to_pixel", [7, 11], [1, 1], pattern(7, 11)),
        ("noop_hidden_rgb", [2, 4], [2, 4], edges),
    ]
    records, order_sensitive = [], {"horizontal_first": [], "vertical_first": []}
    for name, source, target, pixels in cases:
        source_h, source_w = source
        target_h, target_w = target
        image = Image.frombytes("RGBA", (source_w, source_h), pixels)
        expected = image.resize((target_w, target_h), Image.Resampling.LANCZOS).tobytes()
        if source == target:
            assert expected == pixels, "same-size resize must preserve hidden RGB"
        elif source_h != target_h and source_w != target_w:
            premultiplied = image.convert("RGBa")
            horizontal = premultiplied.resize((target_w, source_h), Image.Resampling.LANCZOS)
            horizontal = horizontal.resize((target_w, target_h), Image.Resampling.LANCZOS).convert("RGBA").tobytes()
            vertical = premultiplied.resize((source_w, target_h), Image.Resampling.LANCZOS)
            vertical = vertical.resize((target_w, target_h), Image.Resampling.LANCZOS).convert("RGBA").tobytes()
            first = "vertical_first" if source_h - target_h > 0 and source_h - target_h > 2 * (source_w - target_w) else "horizontal_first"
            assert expected == (vertical if first == "vertical_first" else horizontal), name
            if horizontal != vertical:
                order_sensitive[first].append(name)
        records.append({"name": name, "source": source, "target": target,
                        "input": list(pixels), "expected": list(expected)})
        print(f"PILLOW13_RGBA_RESIZE {name} {source}->{target} bytes={len(expected)}", flush=True)
    assert order_sensitive["horizontal_first"], "need a case sensitive to horizontal-first clipping"
    assert order_sensitive["vertical_first"], "need a case sensitive to vertical-first clipping"
    payload = {"recipe": 1, "pillow": PIL.__version__, "revision": REVISION,
               "axis_order_sensitive": order_sensitive, "cases": records}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path,
                        default=Path(__file__).resolve().parents[1] / "fixtures/pillow13_rgba_resize.json")
    generate(parser.parse_args().output)


if __name__ == "__main__":
    main()
