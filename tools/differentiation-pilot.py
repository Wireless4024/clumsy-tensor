#!/usr/bin/env python3
"""Small saved-input AD correctness pilot, not a speed benchmark."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def prepare(directory):
    import numpy as np
    root = Path(directory)
    root.mkdir()
    cases = []
    for dtype in ("f32", "f64"):
        dt = np.dtype("<f4" if dtype == "f32" else "<f8")
        for recipe, shapes, output in (
            ("cube", [()], ()),
            ("broadcast_polynomial", [(2, 3), (3,)], (2, 3)),
            ("smooth_matmul", [(3, 2), (3, 2), (2,)], (2,)),
        ):
            ident = f"{recipe}-{dtype}"

            def asset(name, shape, values, permute=None):
                data = np.asarray(values, dtype=dt).reshape(shape).tobytes()
                file = f"{ident}-{name}.bin"
                (root / file).write_bytes(data)
                return {"file": file, "sha256": digest(data), "shape": shape, "permute": permute}

            inputs, coefficients = [], []
            for i, shape in enumerate(shapes):
                n = math.prod(shape)
                # Powers of two preserve exact input identity in both dtypes.
                base = [2.] if recipe == "cube" else [((j * 3 + i) % 11 - 5) / 16 for j in range(n)]
                permute = [1, 0] if recipe == "smooth_matmul" and i == 0 else None
                inputs.append(asset(f"x{i}", shape, base, permute))
                coefficients.append([
                    asset(f"a{i}-{k}", shape,
                          [[3., 5., 7., 0.][k - 1]] if recipe == "cube" else
                          [((j + 2 * i + k) % 7 - 3) / (8 * 2 ** k) for j in range(n)], permute)
                    for k in range(1, 5)
                ])
            seed = asset("cotangent", output, [((i * 3) % 7 - 2) / 4 for i in range(math.prod(output))])
            cases.append({"id": ident, "recipe": recipe, "dtype": dtype,
                          "inputs": inputs, "coefficients": coefficients, "cotangent": seed})
    write_json(root / "inputs.json", {"schema": 1, "coefficient_convention": "ordinary", "cases": cases})


def recipe(name, xp):
    if name == "cube":
        return lambda x: x * x * x
    if name == "broadcast_polynomial":
        return lambda x, y: x * x * y + y * y
    if name == "smooth_matmul":
        def function(x, w, b):
            z = x @ w + b
            return xp.sum(xp.sin(z) + xp.exp(z), axis=0)
        return function
    raise ValueError(name)


def reference(args):
    import numpy as np
    if args.engine == "jax":
        os.environ["JAX_PLATFORMS"] = "cpu"
        import jax as ad
        import jax.numpy as xp
        import jaxlib
        from jax.experimental.jet import jet
        ad.config.update("jax_enable_x64", True)
        assert args.backend == "cpu", "this pilot's JAX installation is CPU-only"
        convert = xp.asarray
        host = np.asarray
        version = {"jax": ad.__version__, "jaxlib": jaxlib.__version__}
    else:
        import torch as xp
        ad = xp.func
        xp.set_num_threads(1)
        convert = lambda a: xp.from_numpy(a.copy()).to(args.backend)
        host = lambda a: a.detach().cpu().numpy()
        version = {"torch": xp.__version__, "git": xp.version.git_version}
    raw = Path(args.inputs).read_bytes()
    suite = json.loads(raw)
    assert suite["schema"] == 1 and suite["coefficient_convention"] == "ordinary"
    root = Path(args.inputs).parent
    cases = {}
    for case in suite["cases"]:
        print(case["id"], flush=True)
        dt = np.dtype("<f4" if case["dtype"] == "f32" else "<f8")

        def load(spec):
            data = (root / spec["file"]).read_bytes()
            assert digest(data) == spec["sha256"], "input hash mismatch"
            a = np.frombuffer(data, dtype=dt).reshape(spec["shape"])
            if spec["permute"] is not None:
                a = a.transpose(spec["permute"])
            return convert(a)

        xs = tuple(map(load, case["inputs"]))
        coefficients = tuple(tuple(map(load, row)) for row in case["coefficients"])
        seed = load(case["cotangent"])
        n = len(xs)
        assert len(coefficients) == n and all(len(c) == 4 for c in coefficients)
        directions = tuple(row[0] for row in coefficients)
        f = recipe(case["recipe"], xp)
        rows = {}

        def save(key, value):
            a = host(value)
            assert a.dtype == dt and np.isfinite(a).all(), f"invalid output {key}"
            assert key not in rows
            rows[key] = {"shape": list(a.shape), "values": a.reshape(-1).tolist()}

        def save_many(key, values):
            for i, value in enumerate(values):
                save(f"{key}/{i}", value)

        def gradient(fun, values):
            return ad.grad(fun, argnums=tuple(range(len(values))))(*values)

        def reverse(*values):
            return ad.vjp(f, *values[:n])[1](values[n])

        def tangent(*values):
            return ad.jvp(f, tuple(values[:n]), tuple(values[n:]))[1]

        save("primal", f(*xs))
        for key in ("vjp", "vjp_graph"):
            save_many(key, reverse(*xs, seed))
        save_many("vjp_graph_grad", gradient(lambda *v: sum(a.sum() for a in reverse(*v)), xs + (seed,)))
        for key in ("jvp", "jvp_graph"):
            save(key, tangent(*xs, *directions))
        save_many("jvp_graph_grad", gradient(lambda *v: tangent(*v).sum(), xs + directions))

        for order in range(1, 5):
            values = xs + tuple(c for row in coefficients for c in row[:order])

            def series(*values):
                primals = values[:n]
                cs = tuple(tuple(values[n + i * order:n + (i + 1) * order]) for i in range(n))
                if args.engine == "jax":
                    primal, terms = jet(f, primals, cs, factorial_scaled=False)
                    return (primal, *terms)
                # Independent PyTorch forward AD on a scalar polynomial path.
                # Divide at each step to return ordinary coefficients, not d^k/dt^k.
                def path(t):
                    paths = []
                    for x, row in zip(primals, cs):
                        value = row[-1]
                        for c in reversed(row[:-1]):
                            value = value * t + c
                        paths.append(value * t + x)
                    return f(*paths)
                t = primals[0].new_zeros(())
                terms = [path(t)]
                for k in range(1, order + 1):
                    previous = path
                    path = lambda t, previous=previous, k=k: ad.jvp(previous, (t,), (xp.ones_like(t),))[1] / k
                    terms.append(path(t))
                return tuple(terms)

            terms = series(*values)
            nested = gradient(lambda *v: series(*v)[-1].sum(), values)
            for key in ("jet", "jet_graph", "taylor", "taylor_graph"):
                for k, value in enumerate(terms):
                    save(f"{key}/{order}/{k}", value)
                if key.endswith("_graph"):
                    save_many(f"{key}_grad/{order}", nested)
        cases[case["id"]] = rows
    write_json(args.output, {"schema": 1, "engine": args.engine, "backend": args.backend,
                            "version": version, "input_sha256": digest(raw), "cases": cases})


def compare(args):
    import numpy as np
    raw = Path(args.inputs).read_bytes()
    suite = json.loads(raw)
    actual = json.loads(Path(args.actual).read_bytes())
    references = [json.loads(Path(path).read_bytes()) for path in args.reference]
    assert actual["engine"] == "clumsy"
    expected_cases = {case["id"] for case in suite["cases"]}
    for run in [actual, *references]:
        assert run["schema"] == 1 and run["input_sha256"] == digest(raw), "input identity mismatch"
        assert run["backend"] == actual["backend"], "cross-backend results are not parity evidence"
        assert set(run["cases"]) == expected_cases, "missing or extra cases"
    comparisons = []
    for case in suite["cases"]:
        ident, dtype = case["id"], case["dtype"]
        for ref in references:
            left, right = actual["cases"][ident], ref["cases"][ident]
            assert set(left) == set(right), "missing or extra derivative outputs"
            for key, result in left.items():
                expected = right[key]
                assert result["shape"] == expected["shape"], f"shape mismatch: {ident}/{key}"
                a, b = np.array(result["values"]), np.array(expected["values"])
                assert a.shape == b.shape and a.size == math.prod(result["shape"])
                # Existing owner gates: functional_autograd.rs, jvp.rs and jet.rs.
                # Taylor is checked at the stricter jet gate, not a relaxed threshold.
                tolerance = 3e-5 if dtype == "f32" else (1e-11 if key.startswith("vjp") else 2e-10)
                finite = np.isfinite(a) & np.isfinite(b)
                error = np.abs(a - b)
                failed = ~finite | (error > tolerance * np.maximum(np.abs(b), 1.))
                comparisons.append({"case": ident, "output": key, "reference": ref["engine"],
                                    "backend": actual["backend"], "tolerance": tolerance,
                                    "elements": a.size, "failed_elements": int(failed.sum()),
                                    "max_abs_error": float(error.max(initial=0))})
        # An exact known polynomial guards the coefficient/factorial convention.
        if case["recipe"] == "cube":
            for key in ("jet", "jet_graph", "taylor", "taylor_graph"):
                for k, expected in enumerate([8., 36., 114., 291., 537.]):
                    got = actual["cases"][ident][f"{key}/4/{k}"]["values"][0]
                    assert abs(got - expected) <= (3e-5 if dtype == "f32" else 2e-10) * max(abs(expected), 1.)
    failures = sum(row["failed_elements"] for row in comparisons)
    report = {"input_sha256": digest(raw), "actual": args.actual, "references": args.reference,
              "cases": len(expected_cases), "tensor_comparisons": len(comparisons),
              "failed_elements": failures, "comparisons": comparisons}
    write_json(args.output, report)
    print(json.dumps({k: v for k, v in report.items() if k != "comparisons"}))
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("directory")
    p = commands.add_parser("reference")
    p.add_argument("--engine", choices=("jax", "torch"), required=True)
    p.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--inputs", required=True)
    p.add_argument("--output", required=True)
    p = commands.add_parser("compare")
    p.add_argument("--inputs", required=True)
    p.add_argument("--actual", required=True)
    p.add_argument("--reference", action="append", required=True)
    p.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.directory)
    elif args.command == "reference":
        reference(args)
    else:
        return compare(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
