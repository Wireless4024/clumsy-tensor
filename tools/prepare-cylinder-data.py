#!/usr/bin/env python3
"""Convert the pinned PINNs cylinder MAT file into an offline little-endian F64 pack."""
import argparse
import hashlib
import json
import pathlib
import struct
import tempfile

SOURCE_SHA256 = "99d9e1f9da7d2dff113ff2723373237b455e2de6c6747ac681846fe86fbba3d0"
REVISION = "932f50a2d8ef4e80d1456bbae6887a73ff5166ef"
PROTOCOL = "cylinder-time-block-140-30-30-v1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    import numpy as np
    import scipy
    from scipy.io import loadmat
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[1] / "data/higher-order/cylinder")
    args = parser.parse_args()
    if (np.__version__, scipy.__version__) != ("2.5.4", "1.18.1"):
        raise ValueError("conversion requires NumPy 2.5.4 and SciPy 1.18.1")
    source = args.root / "cylinder_nektar_wake.mat"
    if sha(source) != SOURCE_SHA256:
        raise ValueError("cylinder source checksum mismatch")
    destination = args.root / "prepared"
    if destination.exists():
        manifest = json.loads((destination / "manifest.json").read_text())
        if (manifest["protocol"], manifest["source_sha256"], manifest["numpy"], manifest["scipy"]) != (PROTOCOL, SOURCE_SHA256, np.__version__, scipy.__version__):
            raise ValueError("existing cylinder pack has a different contract")
        if sha(destination / "fields.bin") != manifest["pack_sha256"]:
            raise ValueError("existing cylinder pack checksum mismatch")
        if sha(destination / "manifest.json") != (destination / "manifest.sha256").read_text().strip():
            raise ValueError("existing cylinder manifest checksum mismatch")
        print(json.dumps({"status": "verified_existing", "manifest_sha256": sha(destination / "manifest.json")}))
        return
    data = loadmat(source, variable_names=["X_star", "t", "U_star", "p_star"],
                   squeeze_me=False, verify_compressed_data_integrity=True, spmatrix=False)
    expected = {"X_star": (5000, 2), "t": (200, 1), "U_star": (5000, 2, 200), "p_star": (5000, 200)}
    for name, shape in expected.items():
        value = data[name]
        if value.shape != shape or value.dtype != np.dtype("float64") or not np.isfinite(value).all():
            raise ValueError(f"invalid cylinder field {name}: {value.shape}, {value.dtype}")
    coordinates, times = data["X_star"], data["t"][:, 0]
    if np.unique(coordinates, axis=0).shape[0] != 5000 or not np.all(np.diff(times) > 0):
        raise ValueError("duplicate coordinates or nonincreasing times")
    fields = np.concatenate((data["U_star"].transpose(2, 0, 1), data["p_star"].T[:, :, None]), axis=2)
    splits = {"train": list(range(140)), "validation": list(range(140, 170)), "test": list(range(170, 200))}
    witnesses = []
    for frame, point in [(0, 0), (37, 83), (199, 4999)]:
        witnesses.append({"frame": frame, "point": point, "txy": [float(times[frame]), *coordinates[point].tolist()],
                          "uvp": [float(data["U_star"][point, 0, frame]), float(data["U_star"][point, 1, frame]), float(data["p_star"][point, frame])]})
    with tempfile.TemporaryDirectory(prefix=".prepare-cylinder-", dir=args.root) as directory:
        staging = pathlib.Path(directory) / "prepared"
        staging.mkdir()
        pack = staging / "fields.bin"
        with pack.open("wb") as output:
            output.write(b"CYLWKF64" + struct.pack("<IIII", 5000, 200, 2, 3))
            for values in [coordinates, times, fields]:
                output.write(np.asarray(values, dtype="<f8", order="C").tobytes(order="C"))
        if pack.stat().st_size != 24081624:
            raise ValueError("cylinder packed size mismatch")
        # Check the written layout against the original MAT indexing, not only the interleaved array.
        packed = np.frombuffer(pack.read_bytes(), dtype="<f8", offset=24)
        for sample in witnesses:
            frame, point = sample["frame"], sample["point"]
            row = packed[10200 + (frame * 5000 + point) * 3:10200 + (frame * 5000 + point) * 3 + 3]
            if not np.array_equal(row, np.asarray(sample["uvp"])):
                raise ValueError("cylinder round-trip witness mismatch")
        manifest = {"format": "CYLWKF64", "protocol": PROTOCOL, "revision": REVISION,
                    "source_sha256": SOURCE_SHA256, "source_file": source.name,
                    "numpy": np.__version__, "scipy": scipy.__version__,
                    "points": 5000, "frames": 200, "dtype": "little-endian-f64",
                    "layout": ["xy[point,2]", "time[frame]", "uvp[frame,point,3]"],
                    "coordinate_columns": ["t", "x", "y"], "field_columns": ["u", "v", "p"],
                    "splits": splits, "pressure": "upstream gauge retained without centering",
                    "convection": 1.0, "viscosity": 0.01, "reynolds_number": 100,
                    "xy_min": coordinates.min(axis=0).tolist(), "xy_max": coordinates.max(axis=0).tolist(),
                    "time_min": float(times[0]), "time_max": float(times[-1]),
                    "pack_sha256": sha(pack), "pack_bytes": pack.stat().st_size, "witnesses": witnesses,
                    "physical_source": f"https://github.com/maziarraissi/PINNs/blob/{REVISION}/main/continuous_time_identification%20(Navier-Stokes)/NavierStokes.py"}
        manifest_path = staging / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
        (staging / "manifest.sha256").write_text(sha(manifest_path) + "\n")
        staging.rename(destination)
    print(json.dumps({"status": "prepared", "points": 5000, "frames": 200,
                      "payload_bytes": 24081624, "manifest_sha256": sha(destination / "manifest.json")}))


if __name__ == "__main__":
    main()
